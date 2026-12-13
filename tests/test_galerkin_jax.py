"""Tests for JAX surface maps on the NumPy solver path. Skipped without JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from galerkin_stokes.core import AffineConfiguration, harmonics  # noqa: E402
from galerkin_stokes.geometry import Helix, RadialHarmonicGeometry, Surface  # noqa: E402
from galerkin_stokes.solver import StokesObject  # noqa: E402

CONFIGURATION = AffineConfiguration().step(
    np.r_[0.2, 0, 0.1, 0, 0.3, 0, 0, 0.1, 0, 0, 0.05], 1.0)


def _flat_surface(fn, params, degree=0):
    """A Surface whose one parameter x is the vector fn(directions, x) takes."""
    return Surface(lambda d, p: fn(d, p.x), {"x": np.asarray(params, dtype=float)},
                   degree=degree, validate=False)


def _check_finite_differences(solver, params, configuration, step=1e-6, tolerance=1e-6):
    _, jacobian = solver.solve(params, jacobian=True, configuration=configuration)
    for mode in range(len(params)):
        shift = np.zeros_like(params)
        shift[mode] = step
        difference = (solver.solve(params + shift, configuration=configuration)
                      - solver.solve(params - shift, configuration=configuration)) / (2 * step)
        error = np.abs(difference - jacobian[:, :, mode]).max()
        assert error <= tolerance * np.abs(difference).max(), (mode, error)


@pytest.mark.parametrize("configuration", [None, CONFIGURATION])
def test_jax_radial_matches_analytic_radial(configuration):
    radial = RadialHarmonicGeometry(3)
    coefficients = 0.05 * np.random.default_rng(6).standard_normal(radial.parameter_count)
    modes = radial.shape_modes

    def surface(directions, c):
        return (1 + harmonics(directions, modes, xp=jnp) @ c)[:, None] * directions

    automatic = _flat_surface(surface, coefficients, degree=3)
    expected = StokesObject(geometry=radial, response_L=4, use_numba=False).solve(
        coefficients, jacobian=True, configuration=configuration)
    found = StokesObject(geometry=automatic, response_L=4, backend="numpy").solve(
        jacobian=True, configuration=configuration)
    # Same shape, but generic quadrature gauge and right-hand side.
    for a, b in zip(expected, found):
        assert np.allclose(a, b, rtol=1e-6, atol=1e-6 * np.abs(a).max())


def test_jax_tangents_match_radial_tangents():
    radial = RadialHarmonicGeometry(4)
    modes = radial.shape_modes
    automatic = _flat_surface(
        lambda d, c: (1 + harmonics(d, modes, xp=jnp) @ c)[:, None] * d,
        np.zeros(radial.parameter_count))
    solver = StokesObject(geometry=radial, response_L=2, use_numba=False)
    values = solver.target_geometry_values
    assert np.allclose(
        automatic.point_tangents(solver.targets, None, automatic.parameters(None)),
        radial.point_tangents(solver.targets, values, None), atol=1e-13)


@pytest.mark.parametrize("configuration", [None, CONFIGURATION])
def test_jax_ellipsoid_jacobian_matches_finite_differences(configuration):
    geometry = _flat_surface(lambda d, axes: d * axes, [1.0, 1.2, 0.8])
    solver = StokesObject(geometry=geometry, response_L=3, backend="numpy")
    _check_finite_differences(solver, geometry.parameters(None), configuration)


def test_helix_jacobian_matches_finite_differences():
    geometry = Helix(helix_radius=1.0, pitch=3.0, turns=1.0, tube_radius=0.3)
    solver = StokesObject(geometry=geometry, response_L=4, backend="numpy")
    _check_finite_differences(solver, geometry.parameters(None), None)


def _covector_and_reference(solver, params, weights):
    state = solver.forward(params)
    solver.covector_gradients = False
    reference = solver.adjoint_gradient(state, weights)
    solver.covector_gradients = True
    return solver.adjoint_gradient(state, weights), reference


@pytest.mark.parametrize("rank", [1, 3, 11])
def test_covector_adjoint_matches_parameter_contraction(rank):
    from galerkin_stokes.geometry.shapes import Helix, RadialHarmonic

    rng = np.random.default_rng(rank)
    left = rng.standard_normal((2, 11, rank))
    weights = left @ left.swapaxes(1, 2) - 0.5 * np.eye(11)     # symmetric, mixed signs
    for geometry, L in ((Helix(1.0, 3.0, 1.0, 0.3), 4), (RadialHarmonic(5), 5)):
        solver = StokesObject(geometry, response_L=L)
        assert solver.backend == "jax"
        params = geometry.parameters(None)
        gradient, reference = _covector_and_reference(solver, params, weights)
        assert np.abs(gradient - reference).max() < 1e-12 * np.abs(reference).max()


def test_covector_adjoint_matches_finite_differences_on_composite():
    from galerkin_stokes.geometry.shapes import Composite, Rod, Sphere, rotation

    pair = Composite({"a": Sphere(1.0), "b": Rod(2.0, 0.4)},
                     params={"d": [0.3, 0.1, 2.6], "angle": 0.4},
                     place=lambda p: {"b": (rotation([1, 0, 0], p.angle), p.d)})
    solver = StokesObject(pair, response_L=3)
    params = pair.parameters(None)
    weights = np.random.default_rng(5).standard_normal((11, 11))
    weights = weights + weights.T
    gradient, reference = _covector_and_reference(solver, params, weights)
    assert np.abs(gradient - reference).max() < 1e-12 * np.abs(reference).max()
    step = 1e-5
    for k in range(len(params)):
        shift = np.zeros_like(params)
        shift[k] = step
        difference = np.sum(weights * (solver.solve(params + shift)
                                       - solver.solve(params - shift))) / (2 * step)
        assert abs(difference - gradient[k]) < 1e-7 * np.abs(gradient).max()
