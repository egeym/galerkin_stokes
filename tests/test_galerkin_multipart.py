"""Tests for multi-part (Composite) solves. Skipped when JAX is not installed."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from galerkin_stokes.solver import StokesObject  # noqa: E402
from galerkin_stokes.geometry.shapes import Composite, Rod, Sphere, rotation  # noqa: E402

FAST = dict(source_cache_bytes=0, use_numba=False)


def _stimson_jeffery(distance, terms=80):
    """Drag factor of each of two unit spheres translating along their line of centres."""
    alpha = np.arccosh(distance / 2)
    total = 0.0
    for n in range(1, terms):
        total += n * (n + 1) / ((2 * n - 1) * (2 * n + 3)) * (
            1 - (4 * np.sinh((n + 0.5) * alpha) ** 2 - (2 * n + 1) ** 2 * np.sinh(alpha) ** 2)
            / (2 * np.sinh((2 * n + 1) * alpha) + (2 * n + 1) * np.sinh(2 * alpha)))
    return 4 / 3 * np.sinh(alpha) * total


def _pair(distance):
    return Composite({"a": Sphere(1.0), "b": Sphere(1.0)}, params={"d": [0.0, 0.0, distance]},
                     place=lambda p: {"b": (jnp.eye(3), p.d)})


def test_single_part_composite_matches_single_solve():
    composite = StokesObject(geometry=Composite({"a": Sphere(1.0)}), response_L=3, **FAST)
    single = StokesObject(geometry=Sphere(1.0), response_L=3, **FAST)
    assert np.allclose(composite.solve(), single.solve(), atol=1e-12)


@pytest.mark.parametrize("distance", [4.0, 6.0])
def test_two_spheres_match_stimson_jeffery(distance):
    resistance = StokesObject(geometry=_pair(distance), response_L=4, **FAST).solve()
    assert np.isclose(resistance[2, 2] / (12 * np.pi), _stimson_jeffery(distance), rtol=1e-5)
    assert np.allclose(resistance, resistance.T, atol=1e-10)


def test_two_rod_jacobian_matches_finite_differences():
    two = Composite({"rod1": Rod(3.0, 0.3), "rod2": Rod(2.0, 0.3)},
                    params={"separation": [0.0, 0.2, 3.5], "angle": 0.6},
                    place=lambda p: {"rod2": (rotation([1, 0, 0], p.angle), p.separation)})
    two = two.fix("rod1.radius", "rod2.radius")
    solver = StokesObject(geometry=two, response_L=3, **FAST)
    params = two.parameters(None)
    _, jacobian = solver.solve(params, jacobian=True)
    step = 1e-5
    for k, name in enumerate(two.free_names):
        shift = np.zeros_like(params)
        shift[k] = step
        difference = (solver.solve(params + shift) - solver.solve(params - shift)) / (2 * step)
        assert np.abs(difference - jacobian[:, :, k]).max() < 1e-7 * np.abs(difference).max(), \
            name


def test_near_contact_warns():
    solver = StokesObject(geometry=_pair(2.05), response_L=3, **FAST)
    with pytest.warns(UserWarning, match="near contact"):
        solver.solve()


def test_minimum_gap_matches_all_pairs():
    three = Composite([Sphere(1.0), Rod(3.0, 0.3).moved([0.4, 0.2, 3.1]),
                       Sphere(0.5).moved([2.5, -1.0, 0.3])])
    solver = StokesObject(geometry=three, response_L=3, **FAST)
    multipart = solver._multipart
    params = three.parameters(None)
    gap, _ = multipart.minimum_gap(params)
    points = [np.asarray(v.points(multipart.targets, None, params)) for v in multipart.views]
    brute = min(np.linalg.norm(points[i][:, None] - points[j][None], axis=-1).min()
                for i in range(len(points)) for j in range(i + 1, len(points)))
    assert gap == pytest.approx(brute, rel=0, abs=1e-14)
