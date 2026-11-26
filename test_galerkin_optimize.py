"""Tests for the resistance shape optimizer. Skipped when JAX is not installed."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from galerkin_stokes import RadialHarmonicGeometry, StokesObject, kim_karrila_tensors  # noqa: E402
from galerkin_stokes.jax_geometry import JaxGeometry  # noqa: E402
from galerkin_stokes.optimize import (  # noqa: E402
    ResistanceProblem, VolumeMoments, kim_karrila_tensors_jax, optimize_shape,
    scale_resistance, shift_origin)

AXES = np.array([1.0, 1.2, 0.8])


def _radial(shape_L=3, response_L=4, seed=2, size=0.08):
    geometry = RadialHarmonicGeometry(shape_L)
    params = size * np.random.default_rng(seed).standard_normal(geometry.parameter_count)
    return StokesObject(geometry=geometry, response_L=response_L, use_numba=False), params


def _skew_coupling(A, B, G, C):
    # Origin-dependent couplings normalized by the translation and rotation scales.
    return (jnp.sum((B - B.T) ** 2) + jnp.sum(G ** 2)) / (jnp.trace(A) * jnp.trace(C))


def test_jax_unpacking_matches_numpy():
    resistance, _ = _radial()[0].solve(_radial()[1], jacobian=True)
    expected = kim_karrila_tensors(resistance, viscosity=2.0)
    found = kim_karrila_tensors_jax(jnp.asarray(resistance), 2.0)
    for name, value in expected.items():
        assert np.allclose(found[name], value, atol=1e-14), name


def test_scaling_law_matches_scaled_solve():
    solver, params = _radial()
    big = StokesObject(geometry=RadialHarmonicGeometry(3, radius=1.7), response_L=4,
                       use_numba=False)
    assert np.allclose(scale_resistance(solver.solve(params), 1.7), big.solve(1.7 * params),
                       rtol=1e-10, atol=1e-10)


def test_shift_to_centroid_recovers_centered_sphere():
    offset = np.array([0.3, -0.2, 0.1])
    shifted = JaxGeometry(lambda d, c: d + c, offset)
    centered = StokesObject(shape_L=1, response_L=3, use_numba=False).solve()
    resistance = StokesObject(geometry=shifted, response_L=3, use_numba=False).solve()
    assert not np.allclose(resistance, centered, atol=1e-6)
    assert np.allclose(shift_origin(resistance, offset), centered, atol=1e-8)
    # The problem finds the centroid from the volume moments.
    problem = ResistanceProblem(StokesObject(geometry=shifted, response_L=3, use_numba=False),
                                lambda R: R[0, 0], volume=False)
    found = problem.quantities(offset)
    assert np.allclose(found["centroid"], offset, atol=1e-12)
    assert np.allclose(found["R"], centered, atol=1e-8)


def test_ellipsoid_volume_moments_are_exact():
    geometry = JaxGeometry(lambda d, axes: d * axes + jnp.array([0.1, 0, -0.2]), AXES)
    volume, first, second = VolumeMoments(geometry)(AXES)
    exact = 4 * np.pi / 3 * np.prod(AXES)
    center = np.array([0.1, 0, -0.2])
    assert np.isclose(volume, exact, rtol=1e-12)
    assert np.allclose(first, exact * center, atol=1e-12)
    assert np.allclose(second, exact * (np.diag(AXES**2) / 5 + np.outer(center, center)),
                       atol=1e-12)


def test_radial_volume_moments_match_jax_surface():
    solver, params = _radial()
    modes = solver.geometry.shape_modes
    from galerkin_stokes import harmonics
    surface = JaxGeometry(lambda d, c: (1 + harmonics(d, modes, xp=jnp) @ c)[:, None] * d,
                          params, degree=3)
    (radial, radial_jacobian) = VolumeMoments(solver.geometry)(params, jacobian=True)
    (generic, generic_jacobian) = VolumeMoments(surface, order=40)(params, jacobian=True)
    for a, b in zip(radial + radial_jacobian, generic + generic_jacobian):
        assert np.allclose(a, b, atol=1e-11)


@pytest.mark.parametrize("origin", ["centroid", "solver"])
def test_radial_gradients_match_finite_differences(origin):
    solver, params = _radial()

    def regularized(A, C, volume, second_moment, params):
        return A[0, 0] / volume ** (1 / 3) + jnp.trace(second_moment) * C[2, 2] \
            + 0.1 * jnp.sum(params ** 2)

    problem = ResistanceProblem(solver, _skew_coupling, constraints=[regularized],
                                volume=4 * np.pi / 3, origin=origin)
    for index in (0, 1):
        analytic, difference = problem.check_gradient(params, index, step=1e-5)
        assert np.allclose(analytic, difference, rtol=1e-6,
                           atol=1e-7 * np.abs(difference).max()), index


def test_jax_gradients_match_finite_differences():
    geometry = JaxGeometry(lambda d, p: d * p[:3] + p[3:], np.r_[AXES, 0.1, 0.0, -0.1])
    solver = StokesObject(geometry=geometry, response_L=3, use_numba=False)
    problem = ResistanceProblem(solver, lambda H, M, A: jnp.sum(H ** 2) + M[0, 1, 0, 1] / A[1, 1])
    analytic, difference = problem.check_gradient(geometry.default_params, step=1e-5)
    assert np.allclose(analytic, difference, rtol=1e-6, atol=1e-7 * np.abs(difference).max())


def test_fixed_volume_objective_is_scale_invariant():
    solver, params = _radial()
    big = StokesObject(geometry=RadialHarmonicGeometry(3, radius=1.7), response_L=4,
                       use_numba=False)
    small_value = ResistanceProblem(solver, _skew_coupling, volume=2.0).quantities(params)
    big_value = ResistanceProblem(big, _skew_coupling, volume=2.0).quantities(1.7 * params)
    for name in ("A", "B", "G", "M", "second_moment"):
        assert np.allclose(small_value[name], big_value[name], rtol=1e-9, atol=1e-10), name
    assert np.isclose(big_value["volume"], 2.0)


def test_minimizing_drag_at_fixed_volume_elongates_the_body():
    solver, params = _radial(shape_L=2, response_L=3, size=0.01)
    sphere_drag = 6 * np.pi * (3 / (4 * np.pi)) ** (1 / 3)
    result = optimize_shape(solver, lambda A: A[0, 0], params, volume=1.0,
                            bounds=(-0.3, 0.3), options={"maxiter": 15})
    assert result.objective < 0.98 * sphere_drag
    assert np.isclose(result.quantities["volume"], 1.0)
    # Drag along x is lowest, so the body has stretched along x.
    second = result.quantities["second_moment"]
    assert second[0, 0] > second[1, 1] and second[0, 0] > second[2, 2]
    assert result.history[-1] <= result.history[0]


def test_constraints_are_respected():
    solver, params = _radial(shape_L=2, response_L=3, size=0.01)
    result = optimize_shape(
        solver, lambda A: A[0, 0], params, volume=1.0, bounds=(-0.3, 0.3),
        constraints=[(lambda A: A[0, 0] - 0.95 * A[1, 1], "ineq")], options={"maxiter": 30})
    A = result.quantities["A"]
    assert result.success
    assert A[0, 0] >= 0.95 * A[1, 1] - 1e-6


def test_unknown_quantity_names_are_rejected():
    solver, _ = _radial()
    with pytest.raises(ValueError, match="Unknown quantities"):
        ResistanceProblem(solver, lambda A, D: A[0, 0])
