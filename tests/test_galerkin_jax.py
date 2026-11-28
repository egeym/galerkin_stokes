"""Tests for the JAX geometry. Skipped when JAX is not installed."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from galerkin_stokes import (  # noqa: E402
    AffineConfiguration, RadialHarmonicGeometry, StokesObject, harmonics)
from galerkin_stokes.geometry.jax_geometry import JaxGeometry  # noqa: E402
from galerkin_stokes.legacy.harmonic_helix import helix_surface  # noqa: E402

CONFIGURATION = AffineConfiguration().step(
    np.r_[0.2, 0, 0.1, 0, 0.3, 0, 0, 0.1, 0, 0, 0.05], 1.0)


def _jax_helix(directions, params):
    """The helix with differentiable (L, alpha, a) and one turn."""
    return helix_surface(directions, L=params[0], turns=1, alpha=params[1], a=params[2],
                         xp=jnp)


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

    automatic = JaxGeometry(surface, coefficients, degree=3)
    expected = StokesObject(geometry=radial, response_L=4, use_numba=False).solve(
        coefficients, jacobian=True, configuration=configuration)
    found = StokesObject(geometry=automatic, response_L=4, use_numba=False).solve(
        jacobian=True, configuration=configuration)
    # Same shape, but generic quadrature gauge and right-hand side.
    for a, b in zip(expected, found):
        assert np.allclose(a, b, rtol=1e-6, atol=1e-6 * np.abs(a).max())


def test_jax_tangents_match_radial_tangents():
    radial = RadialHarmonicGeometry(4)
    modes = radial.shape_modes
    automatic = JaxGeometry(
        lambda d, c: (1 + harmonics(d, modes, xp=jnp) @ c)[:, None] * d,
        np.zeros(radial.parameter_count))
    solver = StokesObject(geometry=radial, response_L=2, use_numba=False)
    values = solver.target_geometry_values
    assert np.allclose(
        automatic.point_tangents(solver.targets, None, automatic.default_params),
        radial.point_tangents(solver.targets, values, None), atol=1e-13)


@pytest.mark.parametrize("configuration", [None, CONFIGURATION])
def test_jax_ellipsoid_jacobian_matches_finite_differences(configuration):
    geometry = JaxGeometry(lambda d, axes: d * axes, np.array([1.0, 1.2, 0.8]))
    solver = StokesObject(geometry=geometry, response_L=3, use_numba=False)
    _check_finite_differences(solver, geometry.default_params, configuration)


def test_jax_helix_matches_numpy_helix():
    directions = np.random.default_rng(0).standard_normal((400, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    params = np.array([3.0, 1.0, 0.3])
    expected = helix_surface(directions, L=3.0, turns=1, alpha=1.0, a=0.3)
    assert np.allclose(_jax_helix(jnp.asarray(directions), jnp.asarray(params)), expected,
                       atol=1e-12)


def test_jax_helix_jacobian_matches_finite_differences():
    geometry = JaxGeometry(_jax_helix, np.array([3.0, 1.0, 0.3]), degree=6)
    solver = StokesObject(geometry=geometry, response_L=4, use_numba=False)
    _check_finite_differences(solver, geometry.default_params, None)
