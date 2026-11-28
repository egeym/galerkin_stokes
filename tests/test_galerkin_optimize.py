"""Tests for the resistance shape optimizer. Skipped when JAX is not installed."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from galerkin_stokes import RadialHarmonicGeometry, StokesObject, kim_karrila_tensors  # noqa: E402
from galerkin_stokes.geometry.jax_geometry import JaxGeometry  # noqa: E402
from galerkin_stokes.solver.problem import (  # noqa: E402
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
    from galerkin_stokes.core import harmonics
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


# Gauge: covariant objectives, symmetry checks, and the parameter actions.

from scipy.linalg import expm  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from galerkin_stokes.geometry.gauge import (  # noqa: E402
    radial_parity, relabeling_directions, rotate_radial, rotation_generators)
from galerkin_stokes.optimization.invariants import (  # noqa: E402
    EPS, affine_rotation, contract, covariant, det, eigenvalues, norm, trace)
from galerkin_stokes import affine_modes  # noqa: E402
from galerkin_stokes.solver.problem import force_free_tensors  # noqa: E402

# These tests also cover the deprecated shape_L / surface keywords.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ROTATION = Rotation.from_rotvec([0.4, -0.7, 0.3]).as_matrix()


@pytest.mark.parametrize("matrix", [ROTATION, np.diag([1.0, 1.0, -1.0])])
def test_affine_rotation_matches_moved_body(matrix):
    body = StokesObject(geometry=JaxGeometry(lambda d, a: d * a, AXES), response_L=4,
                        use_numba=False).solve()
    moved = StokesObject(geometry=JaxGeometry(lambda d, a: (d * a) @ matrix.T, AXES),
                         response_L=4, use_numba=False).solve()
    transform = affine_rotation(matrix)
    assert np.allclose(moved, transform @ body @ transform.T, atol=1e-12 * np.abs(body).max())


def test_radial_rotation_generators_are_exact():
    solver, params = _radial()
    geometry = solver.geometry
    generators = rotation_generators(geometry)
    assert np.allclose(generators, -generators.transpose(0, 2, 1), atol=1e-13)
    rotation = Rotation.from_rotvec(0.3 * np.eye(3)[1]).as_matrix()
    assert np.allclose(expm(0.3 * generators[1]) @ params,
                       rotate_radial(geometry, params, rotation), atol=1e-13)
    transform = affine_rotation(ROTATION)
    expected = transform @ solver.solve(params) @ transform.T
    assert np.allclose(solver.solve(rotate_radial(geometry, params, ROTATION)), expected,
                       atol=1e-7 * np.abs(expected).max())
    inverted = affine_rotation(-np.eye(3))
    assert np.allclose(solver.solve(radial_parity(geometry) * params),
                       inverted @ solver.solve(params) @ inverted.T, atol=1e-10)


def test_covariant_objectives_are_invariant_with_parity():
    solver, params = _radial()
    functionals = [
        covariant(lambda A, B, C: (contract("ij,ij", B, B) - contract("ij,ji", B, B))
                  / (trace(A) * trace(C))),
        covariant(lambda B, G: contract("ii", B) + contract("ijk,ijk", EPS, G)),
        covariant(lambda G, M: norm(G) + norm(M)),
        covariant(lambda C, shape_metric: det(C) + jnp.max(eigenvalues(C))
                  + norm(shape_metric)),
        covariant(lambda connection_U, connection_Omega: norm(connection_U)
                  + norm(connection_Omega)),
        lambda B: jnp.sqrt(jnp.sum(B ** 2)),
        lambda C: jnp.max(jnp.diag(C)),
    ]
    problem = ResistanceProblem(solver, functionals[0], constraints=functionals[1:],
                                volume=4 * np.pi / 3)
    report = problem.symmetry(params)
    assert [item["rotation"] for item in report] == [True] * 6 + [False]
    assert all(item["translation"] for item in report)
    assert [item["mirror"] for item in report] == ["even", "odd"] + ["even"] * 5
    for index in range(len(functionals)):
        analytic, difference = problem.check_gradient(params, index, step=1e-5)
        assert np.allclose(analytic, difference, rtol=1e-6,
                           atol=1e-6 * np.abs(difference).max()), index


def test_covariant_objectives_reject_frames_and_free_indices():
    solver, params = _radial()
    with pytest.raises(TypeError, match="pick a frame"):
        ResistanceProblem(solver, covariant(lambda A: A[0, 0])).value(params)
    with pytest.raises(ValueError, match="exactly twice"):
        ResistanceProblem(solver, covariant(lambda A: contract("ij,jk", A, A))).value(params)
    with pytest.raises(ValueError, match="not covariant"):
        ResistanceProblem(solver, covariant(lambda R: R[0, 0]))


def test_force_free_tensors_balance_and_metric():
    resistance = _radial()[0].solve(_radial()[1])
    tensors = force_free_tensors(resistance)
    strains = affine_modes()[1][6:]
    rate = 0.3 * strains[0] - 0.2 * strains[3]
    coordinates = np.einsum("aij,ij->a", strains, rate)
    # The compensating rigid motion leaves no net force or torque.
    rigid = -np.r_[np.einsum("kij,ij->k", tensors["connection_U"], rate),
                   np.einsum("kij,ij->k", tensors["connection_Omega"], rate)]
    assert np.allclose(resistance[:6] @ np.r_[rigid, coordinates], 0, atol=1e-12)
    work = np.r_[rigid, coordinates] @ resistance @ np.r_[rigid, coordinates]
    assert np.isclose(np.einsum("ij,ijkl,kl->", rate, tensors["shape_metric"], rate), work)
    sphere = force_free_tensors(StokesObject(shape_L=1, response_L=3, use_numba=False).solve())
    assert np.allclose(sphere["connection_U"], 0, atol=1e-10)


def test_rotation_slice_and_centroid_constraints_hold():
    solver, params = _radial(shape_L=2, response_L=3, size=0.05)
    objective = covariant(lambda A, C: trace(A) / trace(C))
    result = optimize_shape(solver, objective, params, volume=1.0, bounds=(-0.3, 0.3),
                            options={"maxiter": 20})
    assert result.symmetry[0]["rotation"]
    generators = rotation_generators(solver.geometry)
    slice_rows = np.einsum("kpq,q->kp", generators, params)
    assert np.abs(slice_rows @ (result.params - params)).max() < 1e-6
    assert np.abs(result.quantities["centroid"]).max() < 1e-6
    second = ResistanceProblem(solver, objective, volume=1.0).quantities(
        result.canonical_params)["second_moment"]
    assert np.allclose(second, np.diag(np.diag(second)), atol=1e-10)
    assert second[0, 0] >= second[1, 1] >= second[2, 2]


def test_relabeling_directions_are_flagged():
    geometry = JaxGeometry(
        lambda d, q: q[:3] * (d + q[3:]) / jnp.linalg.norm(d + q[3:], axis=1, keepdims=True),
        np.r_[AXES, 0.1, 0.0, 0.0])
    fractions, _, flagged = relabeling_directions(geometry)
    assert len(flagged) == 3 and fractions[2] < 1e-12 and fractions[3] > 0.2
    solver = StokesObject(geometry=geometry, response_L=2, use_numba=False)
    with pytest.warns(UserWarning, match="slide points along"):
        optimize_shape(solver, lambda A: A[0, 0], options={"maxiter": 1})
