"""Regression tests for galerkin_stokes. Run with `pytest -q` in this folder."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import sph_harm_y

from galerkin_stokes import (
    AffineConfiguration,
    Geometry,
    RadialHarmonicGeometry,
    SurfaceMapGeometry,
    StokesObject,
    affine_modes,
    available_memory_bytes,
    harmonics,
    kim_karrila_tensors,
    njit,
    product_sphere_rule,
)

# These tests also cover the deprecated shape_L / surface keywords.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

AXES = np.array([1.0, 1.2, 0.8])


def _random_directions(count, seed=0):
    points = np.random.default_rng(seed).standard_normal((count, 3))
    points = np.vstack((points, [[0, 0, 1], [0, 0, -1], [1, 0, 0]]))
    return points / np.linalg.norm(points, axis=1)[:, None]


def _reference_harmonics(points, modes):
    polar = np.arccos(np.clip(points[:, 2], -1, 1))
    azimuth = np.arctan2(points[:, 1], points[:, 0])
    values = np.empty((len(points), len(modes)))
    for index, (ell, m) in enumerate(modes):
        y = sph_harm_y(ell, abs(m), polar, azimuth)
        values[:, index] = (np.sqrt(2) * y.imag if m < 0
                            else np.sqrt(2) * y.real if m > 0 else y.real)
    return values


def _ellipsoid_translation(axes):
    """Exact translational resistance diagonal of an ellipsoid, divided by mu."""
    delta = lambda lam: np.sqrt(np.prod(axes**2 + lam))
    chi = quad(lambda lam: 1 / delta(lam), 0, np.inf)[0]
    alpha = [quad(lambda lam, a=a: 1 / ((a * a + lam) * delta(lam)), 0, np.inf)[0]
             for a in axes]
    return np.array([16 * np.pi / (chi + al * a * a) for a, al in zip(axes, alpha)])


def test_harmonics_match_scipy():
    modes = [(ell, m) for ell in range(16) for m in range(-ell, ell + 1)]
    points = _random_directions(500)
    assert np.allclose(harmonics(points, modes), _reference_harmonics(points, modes),
                       atol=1e-12)


def test_harmonics_orthonormal():
    modes = [(ell, m) for ell in range(9) for m in range(-ell, ell + 1)]
    directions, weights = product_sphere_rule(20)
    values = harmonics(directions, modes)
    assert np.allclose(values.T @ (weights[:, None] * values), np.eye(len(modes)),
                       atol=1e-12)


@pytest.mark.parametrize("radius,viscosity", [(1.0, 1.0), (1.7, 0.3)])
def test_sphere_resistance(radius, viscosity):
    solver = StokesObject(viscosity=viscosity, shape_L=2, response_L=3,
                          radius=radius, use_numba=False)
    resistance = solver.solve()
    expected = np.diag(np.r_[np.full(3, 6 * np.pi * radius),
                             np.full(3, 8 * np.pi * radius**3),
                             np.full(5, 20 / 3 * np.pi * radius**3)]) * viscosity
    assert np.allclose(resistance, expected, rtol=1e-10, atol=1e-10)


def test_ellipsoid_surface_map_matches_exact():
    solver = StokesObject(response_L=2, surface=lambda d: d * AXES, use_numba=False)
    resistance = solver.solve()
    assert np.allclose(np.diag(resistance)[:3], _ellipsoid_translation(AXES), rtol=1e-5)
    assert np.allclose(resistance, resistance.T, atol=1e-10)


def test_radial_fit_converges_to_surface_map():
    projector = StokesObject(shape_L=6)
    radius, coefficients = projector.project_harmonics(
        lambda d: 1 / np.linalg.norm(d / AXES, axis=1)
    )
    radial = StokesObject(shape_L=6, response_L=6, radius=radius,
                          use_numba=False).solve(coefficients)
    exact = StokesObject(response_L=2, surface=lambda d: d * AXES,
                         use_numba=False).solve()
    assert np.allclose(np.diag(radial)[:6], np.diag(exact)[:6], rtol=5e-4)  # L=6 radial truncation


def test_resistance_is_symmetric_positive_definite():
    solver = StokesObject(shape_L=3, response_L=4, use_numba=False)
    coefficients = 0.05 * np.random.default_rng(1).standard_normal(len(solver.shape_modes))
    resistance = solver.solve(coefficients)
    assert np.allclose(resistance, resistance.T, atol=1e-10)
    assert np.all(np.linalg.eigvalsh(resistance) > 0)


@pytest.mark.parametrize("configured", [False, True])
def test_jacobian_matches_finite_differences(configured):
    configuration = None
    if configured:
        configuration = AffineConfiguration().step(
            np.r_[0.3, 0, 0, 0, 0, 0.2, 0.1, 0, 0, 0, 0], 1.0
        )
    solver = StokesObject(shape_L=3, response_L=4, use_numba=False)
    coefficients = 0.05 * np.random.default_rng(0).standard_normal(len(solver.shape_modes))
    _, jacobian = solver.solve(coefficients, jacobian=True, configuration=configuration)
    step = 1e-6
    for mode in (0, 2, 9):
        shift = np.zeros_like(coefficients)
        shift[mode] = step
        difference = (solver.solve(coefficients + shift, configuration=configuration)
                      - solver.solve(coefficients - shift, configuration=configuration))
        difference /= 2 * step
        assert np.abs(difference - jacobian[:, :, mode]).max() <= 1e-7 * np.abs(difference).max()


@pytest.mark.skipif(njit is None, reason="numba is not installed")
def test_numba_matches_numpy():
    coefficients = 0.05 * np.random.default_rng(2).standard_normal(15)
    results = [StokesObject(shape_L=3, response_L=4, use_numba=flag).solve(
        coefficients, jacobian=True) for flag in (False, True)]
    for numpy_value, numba_value in zip(*results):
        assert np.allclose(numpy_value, numba_value, atol=1e-12)
    surfaces = [StokesObject(response_L=3, surface=lambda d: d * AXES,
                             use_numba=flag).solve() for flag in (False, True)]
    assert np.allclose(*surfaces, atol=1e-12)


def test_source_cache_does_not_change_result():
    coefficients = 0.05 * np.random.default_rng(3).standard_normal(8)
    full = StokesObject(shape_L=2, response_L=3, use_numba=False).solve(coefficients)
    streamed = StokesObject(shape_L=2, response_L=3, use_numba=False,
                            source_cache_bytes=0).solve(coefficients)
    assert np.allclose(full, streamed, atol=1e-13)


def test_affine_step_preserves_volume():
    configuration = AffineConfiguration().step(np.arange(1, 12) / 10, 0.7)
    assert np.isclose(np.linalg.det(configuration.matrix[:3, :3]), 1)


def test_kim_karrila_unpacking_of_sphere():
    resistance = StokesObject(shape_L=1, response_L=2, use_numba=False).solve()
    blocks = kim_karrila_tensors(resistance, viscosity=1)
    assert np.allclose(blocks["A"], 6 * np.pi * np.eye(3))
    assert np.allclose(blocks["C"], 8 * np.pi * np.eye(3))
    strains = affine_modes()[1][6:]
    # M acting on any unit strain returns 20 pi / 3 times that strain.
    assert np.allclose(np.einsum("ijkl,kl->ij", blocks["M"], strains[2]),
                       20 / 3 * np.pi * strains[2])


def test_auto_cache_is_capped_at_full_size(monkeypatch):
    import weakref

    import galerkin_stokes.core.memory as memory
    # A fresh pool: solvers other tests keep alive must not hold grants here.
    monkeypatch.setattr(memory, "_GRANTS", weakref.WeakKeyDictionary())
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: 10 * 1024**4)
    solver = StokesObject(shape_L=2, response_L=3, use_numba=False)
    assert solver.source_cache_bytes == solver.source_cache_full_bytes
    assert solver._cached_targets == len(solver.targets)


def test_auto_cache_uses_half_of_available_memory(monkeypatch):
    import weakref

    import galerkin_stokes.core.memory as memory
    # A fresh pool: solvers other tests keep alive must not hold grants here.
    monkeypatch.setattr(memory, "_GRANTS", weakref.WeakKeyDictionary())
    probe = StokesObject(shape_L=2, response_L=3, use_numba=False, source_cache_bytes=0)
    available = probe.source_cache_full_bytes  # half of this fits half the targets
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: available)
    solver = StokesObject(shape_L=2, response_L=3, use_numba=False)
    assert solver.source_cache_bytes == available // 2
    assert 0 < solver._cached_targets < len(solver.targets)
    coefficients = 0.05 * np.random.default_rng(4).standard_normal(8)
    assert np.allclose(solver.solve(coefficients), probe.solve(coefficients), atol=1e-13)


def test_auto_cache_falls_back_when_memory_unknown(monkeypatch):
    import weakref

    import galerkin_stokes.core.memory as memory
    # A fresh pool: solvers other tests keep alive must not hold grants here.
    monkeypatch.setattr(memory, "_GRANTS", weakref.WeakKeyDictionary())
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: None)
    solver = StokesObject(shape_L=8, response_L=10, use_numba=False)
    assert solver.source_cache_bytes == min(memory.FALLBACK_CACHE_BYTES,
                                            solver.source_cache_full_bytes)


def test_explicit_cache_budget_overrides_auto(monkeypatch):
    import weakref

    import galerkin_stokes.core.memory as memory
    # A fresh pool: solvers other tests keep alive must not hold grants here.
    monkeypatch.setattr(memory, "_GRANTS", weakref.WeakKeyDictionary())
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: 10 * 1024**4)
    solver = StokesObject(shape_L=2, response_L=3, use_numba=False, source_cache_bytes=0)
    assert solver.source_cache_bytes == 0 and solver._cached_targets == 0
    for bad in (-1, 1.5, "big", True):
        with pytest.raises(ValueError):
            StokesObject(shape_L=1, response_L=1, source_cache_bytes=bad)


def test_available_memory_is_positive_or_unknown():
    available = available_memory_bytes()
    assert available is None or available > 0


def test_parse_vm_stat():
    from galerkin_stokes.core.memory import _parse_vm_stat
    sample = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               10.\n"
        "Pages active:                            999.\n"
        "Pages inactive:                           20.\n"
        "Pages speculative:                         3.\n"
        "Pages purgeable:                           2.\n"
    )
    assert _parse_vm_stat(sample) == 35 * 16384
    assert _parse_vm_stat("garbage") is None


class _Ellipsoid(Geometry):
    """A user geometry implementing only points()."""

    def points(self, directions, values, params):
        return directions * AXES


def test_custom_geometry_uses_generic_rhs_and_gauge():
    custom = StokesObject(geometry=_Ellipsoid(), response_L=2, use_numba=False).solve()
    mapped = StokesObject(geometry=SurfaceMapGeometry(lambda d: d * AXES), response_L=2,
                          use_numba=False).solve()
    assert np.array_equal(custom, mapped)
    assert np.allclose(np.diag(custom)[:3], _ellipsoid_translation(AXES), rtol=1e-5)


def test_geometry_argument_matches_legacy_keywords():
    coefficients = 0.05 * np.random.default_rng(5).standard_normal(15)
    legacy = StokesObject(shape_L=3, response_L=4, radius=1.3, use_numba=False)
    explicit = StokesObject(geometry=RadialHarmonicGeometry(3, radius=1.3), response_L=4,
                            use_numba=False)
    for a, b in zip(legacy.solve(coefficients, jacobian=True),
                    explicit.solve(coefficients, jacobian=True)):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("configured", [False, True])
def test_radial_analytic_path_matches_generic_quadrature(configured):
    """The same star shape through the analytic radial path and a surface map."""
    configuration = AffineConfiguration().step(
        np.r_[0.2, 0, 0.1, 0, 0.3, 0, 0, 0.1, 0, 0, 0.05], 1.0) if configured else None
    radial = RadialHarmonicGeometry(3)
    coefficients = 0.05 * np.random.default_rng(6).standard_normal(radial.parameter_count)
    mapped = SurfaceMapGeometry(
        lambda d: (1 + harmonics(d, radial.shape_modes) @ coefficients)[:, None] * d)
    analytic = StokesObject(geometry=radial, response_L=4, use_numba=False).solve(
        coefficients, configuration=configuration)
    generic = StokesObject(geometry=mapped, response_L=4, use_numba=False).solve(
        configuration=configuration)
    # The paths differ in gauge and right-hand side quadrature, so they
    # agree to the discretization error rather than to rounding.
    assert np.allclose(analytic, generic, rtol=1e-6, atol=1e-6)


def test_one_geometry_can_serve_several_solvers():
    geometry = RadialHarmonicGeometry(2)
    coefficients = 0.05 * np.random.default_rng(8).standard_normal(geometry.parameter_count)
    for response_L in (2, 4, 2):
        shared = StokesObject(geometry=geometry, response_L=response_L,
                              use_numba=False).solve(coefficients)
        fresh = StokesObject(shape_L=2, response_L=response_L,
                             use_numba=False).solve(coefficients)
        assert np.array_equal(shared, fresh)


def test_geometry_argument_errors():
    with pytest.raises(ValueError):
        StokesObject(geometry=RadialHarmonicGeometry(2), shape_L=2)
    with pytest.raises(ValueError):
        StokesObject(surface=lambda d: d, radius=2)
    with pytest.raises(TypeError):
        StokesObject(geometry=lambda d: d)
    solver = StokesObject(surface=lambda d: d, response_L=1, use_numba=False)
    with pytest.raises(ValueError):
        solver.solve(jacobian=True)
    with pytest.raises(ValueError):
        solver.solve(np.zeros(3))
    with pytest.raises(ValueError):
        solver.project_harmonics(lambda d: 1.0)


class _UnfactoredRadial(RadialHarmonicGeometry):
    """Radial geometry forced through the general tangent contraction."""

    def separable_tangents(self, directions, values):
        return None


class _GenericRadial(_UnfactoredRadial):
    """Radial points and tangents with the generic quadrature RHS and gauge."""

    rhs = Geometry.rhs
    gauge = Geometry.gauge
    gauge_vector = Geometry.gauge_vector
    rhs_derivative = Geometry.rhs_derivative
    gauge_vector_derivative = Geometry.gauge_vector_derivative


@pytest.mark.parametrize("use_numba", [False, pytest.param(True, marks=pytest.mark.skipif(
    njit is None, reason="numba is not installed"))])
def test_general_contraction_matches_separable(use_numba):
    coefficients = 0.05 * np.random.default_rng(9).standard_normal(15)
    configuration = AffineConfiguration().step(np.r_[0, 0, 0, 0.2, 0, 0, 0.1, 0, 0, 0.3, 0], 1.0)
    for config in (None, configuration):
        fast = StokesObject(geometry=RadialHarmonicGeometry(3), response_L=4,
                            use_numba=use_numba).solve(coefficients, jacobian=True,
                                                       configuration=config)
        general = StokesObject(geometry=_UnfactoredRadial(3), response_L=4,
                               use_numba=use_numba).solve(coefficients, jacobian=True,
                                                          configuration=config)
        # Batch sizes differ between the paths, so sums round differently.
        assert np.allclose(fast[0], general[0], rtol=1e-13, atol=1e-13)
        assert np.allclose(fast[1], general[1], rtol=1e-12, atol=1e-12)


def test_generic_rhs_and_gauge_derivatives_match_finite_differences():
    solver = StokesObject(geometry=_GenericRadial(3), response_L=4, use_numba=False)
    coefficients = 0.05 * np.random.default_rng(10).standard_normal(15)
    _, jacobian = solver.solve(coefficients, jacobian=True)
    step = 1e-6
    for mode in (0, 4, 11):
        shift = np.zeros_like(coefficients)
        shift[mode] = step
        difference = (solver.solve(coefficients + shift)
                      - solver.solve(coefficients - shift)) / (2 * step)
        assert np.abs(difference - jacobian[:, :, mode]).max() <= 1e-7 * np.abs(difference).max()


def test_auto_cache_budgets_share_one_pool(monkeypatch):
    import gc

    import weakref

    import galerkin_stokes.core.memory as memory
    # A fresh pool: solvers other tests keep alive must not hold grants here.
    monkeypatch.setattr(memory, "_GRANTS", weakref.WeakKeyDictionary())
    gc.collect()
    probe = StokesObject(shape_L=2, response_L=3, use_numba=False, source_cache_bytes=0)
    available = 3 * probe.source_cache_full_bytes // 2  # the pool holds 3/4 of one cache
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: available)
    held = memory.outstanding_auto_cache_bytes()
    first = StokesObject(shape_L=2, response_L=3, use_numba=False)
    second = StokesObject(shape_L=2, response_L=3, use_numba=False)
    pool = max(0, available // 2 - held)
    assert first.source_cache_bytes + second.source_cache_bytes <= pool
    assert second.source_cache_bytes == max(0, pool - first.source_cache_bytes)
    del first, second
    gc.collect()
    assert memory.outstanding_auto_cache_bytes() == held
