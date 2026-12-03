"""Tests for StokesOptimizer. Skipped when JAX is not installed."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from galerkin_stokes import StokesObject  # noqa: E402
from galerkin_stokes.optimization.invariants import covariant, norm, trace  # noqa: E402
from galerkin_stokes.solver.problem import center_of_reaction, shift_origin  # noqa: E402
from galerkin_stokes.optimization.optimizer import (  # noqa: E402
    MaxExtension, MinGap, Proximal, StokesOptimizer)
from galerkin_stokes.geometry.shapes import (  # noqa: E402
    Composite, Ellipsoid, Helix, RadialHarmonic, Rod, Sphere, Surface, rotation)

FAST = dict(source_cache_bytes=0, use_numba=False)
DRAG = covariant(lambda A: trace(A))
AXES_DIRECTION = np.array([1.0, 1.3, 0.8]) / np.linalg.norm([1.0, 1.3, 0.8])


def test_center_of_reaction_symmetrizes_b_and_is_covariant():
    resistance = StokesObject(geometry=Helix(0.6, 1.2, 1.0, 0.2), response_L=3, **FAST).solve()
    center = center_of_reaction(resistance)
    coupling = shift_origin(resistance, center)[3:6, :3]
    assert np.allclose(coupling, coupling.T, atol=1e-12 * np.abs(coupling).max())
    offset = np.array([0.3, 0.1, -0.2])
    assert np.allclose(center_of_reaction(shift_origin(resistance, offset)) + offset, center,
                       atol=1e-12)


def test_minimum_drag_ellipsoid_becomes_a_sphere():
    optimizer = StokesOptimizer(Ellipsoid([1.0, 1.3, 0.8]), DRAG, response_L=3,
                                solver_options=FAST)
    analytic, difference = optimizer.check_gradient(step=1e-5)
    assert np.allclose(analytic, difference, rtol=1e-6)
    result = optimizer.run(maxiter=20)
    axes = np.asarray(result.params.axes)
    assert result.success and np.ptp(axes) < 1e-2 * axes.mean()
    # Uniform scaling of the axes is a dilation, which fixed volume makes gauge.
    assert len(result.gauge) == 1 and np.allclose(np.abs(result.gauge[0]),
                                                  AXES_DIRECTION, atol=1e-6)
    radius = (1.3 * 0.8) ** (1 / 3)
    assert np.isclose(result.objective, 18 * np.pi * radius, rtol=1e-4)
    assert result.resolution_change < 1e-8
    assert "gauge direction" in repr(result)



def test_relabeling_parameters_are_detected_as_gauge():
    relabel = Surface(
        lambda d, p: p.axes * (d + p.shift) / jnp.linalg.norm(d + p.shift, axis=1, keepdims=True),
        {"axes": [1.0, 1.3, 0.8], "shift": [0.1, 0.0, 0.0]}, degree=4)
    fractions, _, gauge = StokesOptimizer(relabel, DRAG, response_L=2,
                                          solver_options=FAST).gauge_report()
    assert len(gauge) == 4 and fractions[4] > 0.1


def test_penalties_have_exact_gradients():
    two = Composite({"rod1": Rod(3.0, 0.3), "rod2": Rod(2.0, 0.3)},
                    params={"separation": [0.8, 0.0, 2.5], "angle": 0.6},
                    place=lambda p: {"rod2": (rotation([1, 0, 0], p.angle), p.separation)})
    optimizer = StokesOptimizer(two, DRAG, response_L=2, solver_options=FAST,
                                penalties=[MinGap(0.9, 5.0), MaxExtension(2.0), Proximal(0.1)])
    optimizer.params0 = two.parameters(None)
    penalty = optimizer._penalty_function()
    p = jnp.asarray(two.parameters(None)) + 0.01
    value, gradient = penalty(p)
    assert value > 0
    step = 1e-6
    for k in range(len(p)):
        e = jnp.zeros_like(p).at[k].set(step)
        fd = (penalty(p + e)[0] - penalty(p - e)[0]) / (2 * step)
        assert np.isclose(gradient[k], fd, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("kind", ["radial", "composite"])
def test_adjoint_gradient_matches_full_jacobian(kind):
    from galerkin_stokes import RadialHarmonicGeometry

    rng = np.random.default_rng(0)
    if kind == "radial":
        geometry = RadialHarmonicGeometry(2)
        params = 0.05 * rng.standard_normal(geometry.parameter_count)
    else:
        geometry = Composite({"a": Rod(2.0, 0.4), "b": Ellipsoid([0.5, 0.4, 0.3])},
                             params={"d": [1.5, 0.2, 0.3]},
                             place=lambda p: {"b": (jnp.eye(3), p.d)})
        params = None
    solver = StokesObject(geometry=geometry, response_L=3, **FAST)
    _, jacobian = solver.solve(params, jacobian=True)
    weights = rng.standard_normal((3, 11, 11))
    weights[1] = np.outer(rng.standard_normal(11), rng.standard_normal(11))
    weights[2] = 0
    weights[2, 0, 0] = 1
    state = solver.forward(params)
    expected = np.einsum("fij,ijh->fh", weights, jacobian)
    assert np.allclose(solver.adjoint_gradient(state, weights), expected,
                       atol=1e-12 * np.abs(expected).max())


def test_solver_tensors_match_what_objectives_see():
    rod = Rod(3.0, 0.4)
    solver = StokesObject(geometry=rod, response_L=3, viscosity=2.0, **FAST)
    tensors = solver.tensors()
    R = solver.solve()
    center = center_of_reaction(R)
    assert np.allclose(tensors["origin_point"], center)
    assert np.allclose(tensors["R"], shift_origin(R, center) / 2.0)
    assert np.allclose(tensors["B"], tensors["B"].T, atol=1e-12)
    assert tensors["scale"] == 1.0
    problem_quantities = StokesOptimizer(rod, DRAG, response_L=3, volume=1.0,
                                         solver_options={"viscosity": 2.0, **FAST}).quantities()
    rescaled = solver.tensors(volume=1.0)
    for name in ("A", "B", "M", "shape_metric", "volume"):
        assert np.allclose(rescaled[name], problem_quantities[name]), name


def test_objective_errors_name_the_function_and_its_arguments():
    def broken(A, G):
        return jnp.sum(A @ jnp.ones(4)) + jnp.sum(G)  # shapes do not match

    with pytest.raises(Exception, match=r"(?s)broken raised .*called with A \(3, 3\), G"):
        StokesOptimizer(Ellipsoid([1.0, 1.2, 0.8]), broken, response_L=2,
                        solver_options=FAST).evaluate()

    def vector(A):
        return jnp.diag(A)

    with pytest.raises(ValueError, match="must return a scalar"):
        StokesOptimizer(Ellipsoid([1.0, 1.2, 0.8]), vector, response_L=2,
                        solver_options=FAST).evaluate()


def test_run_rejects_invalid_shapes_before_solving():
    with pytest.raises(ValueError, match="impossible"):      # caught when it is built
        Helix(1.0, 0.5, 2.0, 0.4)
    pair = Sphere(1.0).named("a") + Sphere(1.0).named("b").moved([0.0, 0.0, 1.5])
    with pytest.raises(ValueError, match="overlap"):
        StokesOptimizer(pair, DRAG, response_L=2, solver_options=FAST).run(maxiter=1)


def test_line_search_backs_off_from_impossible_trial_points(capsys):
    # SLSQP's first step here is several units long, so its trial point has
    # negative radius somewhere and a Galerkin matrix that is not positive
    # definite. The run must back off from it instead of failing in Cholesky.
    coefficients = 0.05 * np.random.default_rng(0).standard_normal(15)
    # The radius floor would keep it feasible, so turn it off to test the
    # back-off itself, which stays as the safety net.
    blob = RadialHarmonic(shape_L=3, coefficients=coefficients).fix("radius")
    objective = covariant(lambda A, G: norm(G) / trace(A))
    optimizer = StokesOptimizer(blob, objective, maximize=True, response_L=3,
                                penalties=[MaxExtension(2.0)], solver_options=FAST,
                                radius_floor=None)
    result = optimizer.run(maxiter=3)
    assert "rejected as impossible or unsolvable" in capsys.readouterr().out
    assert all(margin > 0 for _, margin in blob.validity(result.params))
    assert np.isfinite(result.objective) and np.all(np.isfinite(result.history))


def test_radius_floor_keeps_every_trial_point_star_shaped(capsys):
    # Same run as above with the default floor: r >= 0.05 R is linear in the
    # coefficients, so SLSQP's trial points satisfy it and none is rejected.
    coefficients = 0.05 * np.random.default_rng(0).standard_normal(15)
    blob = RadialHarmonic(shape_L=3, coefficients=coefficients).fix("radius")
    objective = covariant(lambda A, G: norm(G) / trace(A))
    optimizer = StokesOptimizer(blob, objective, maximize=True, response_L=3,
                                penalties=[MaxExtension(2.0)], solver_options=FAST)
    matrix, offset, linear, _ = optimizer.radius_constraint()
    assert linear and matrix.shape == (len(optimizer.radius_directions()), 15)
    tried = []
    value = optimizer.problem.value
    optimizer.problem.value = lambda p, *args: (tried.append(np.array(p)), value(p, *args))[1]
    result = optimizer.run(maxiter=8)
    out = capsys.readouterr().out
    assert "linear constraint" in out and "rejected" not in out
    assert len(tried) > 8
    # Every point SLSQP tried, accepted or not, meets the floor.
    assert min(np.min(matrix @ p + offset) for p in tried) >= -1e-10
    assert min(margin for _, margin in blob.validity(result.params)) >= 0.05 - 1e-8


def test_radius_floor_options():
    blob = RadialHarmonic(shape_L=2)
    optimizer = StokesOptimizer(blob, DRAG, response_L=2, solver_options=FAST,
                                radius_grid=50)
    assert optimizer.radius_directions().shape == (56, 3)       # plus the six axis points
    matrix, offset, linear, _ = optimizer.radius_constraint()
    # r - 0.05 R with r = R + sum c Y: the radius column is 0.95 everywhere.
    column = blob.free_names.index("radius")
    assert linear and np.allclose(matrix[:, column], 0.95) and np.allclose(offset, 0)
    quadrature = StokesOptimizer(blob, DRAG, response_L=2, solver_options=FAST,
                                 radius_grid="quadrature")
    assert np.allclose(quadrature.radius_directions(), quadrature.solver.targets)
    assert StokesOptimizer(blob, DRAG, response_L=2, solver_options=FAST,
                           radius_floor=None).radius_constraint() is None
    assert StokesOptimizer(Ellipsoid([1.0, 1.2, 0.8]), DRAG, response_L=2,
                           solver_options=FAST).radius_constraint() is None
    with pytest.raises(ValueError, match="radius_floor"):
        StokesOptimizer(blob, DRAG, response_L=2, solver_options=FAST, radius_floor=1.5)
    # Composite: one block of rows per star-shaped part, named by the part.
    pair = RadialHarmonic(1).named("a") + Sphere(0.5).named("b").moved([0, 0, 3])
    rows = pair.radial_margins(pair.full(None), np.eye(3), 0.1)
    assert [name for name, _ in rows] == ["a"] and np.allclose(rows[0][1], 0.9)


def test_result_save_load_and_history_plot(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    shape = Ellipsoid([1.0, 1.3, 0.8])
    result = StokesOptimizer(shape, DRAG, response_L=2, solver_options=FAST,
                             verbose=False).run(maxiter=3)
    result.save(tmp_path / "run.npz")
    loaded = type(result).load(tmp_path / "run.npz", shape)
    assert np.allclose(loaded.flat, result.flat) and loaded.history == result.history
    assert np.allclose(loaded.quantities["A"], result.quantities["A"])
    assert np.allclose(np.asarray(loaded.params.axes), np.asarray(result.params.axes))
    result.plot_history().figure.savefig(tmp_path / "history.png")
    with pytest.raises(ValueError, match="parameters"):
        type(result).load(tmp_path / "run.npz", Rod(2.0, 0.3))


def test_legacy_keywords_warn_and_jacobian_alias():
    with pytest.warns(DeprecationWarning, match="geometry="):
        solver = StokesObject(shape_L=1, response_L=2, **FAST)
    _, jacobian = solver.solve(np.zeros(3), jacobian=True)
    assert solver.jacobian is jacobian and solver.harmonic_jacobian is jacobian
