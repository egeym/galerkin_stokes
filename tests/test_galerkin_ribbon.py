"""Tests for the HelicalRibbon shape. Skipped when JAX is not installed."""

import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from galerkin_stokes.geometry import HelicalRibbon, Helix  # noqa: E402
from galerkin_stokes.solver import StokesObject  # noqa: E402
from galerkin_stokes.optimizer.objectives import covariant, trace  # noqa: E402
from galerkin_stokes.optimizer import StokesOptimizer  # noqa: E402
from galerkin_stokes.geometry.shapes import _fibonacci, _signed_volume  # noqa: E402

FAST = dict(source_cache_bytes=0, use_numba=False)
DIRECTIONS = jnp.asarray(_fibonacci(400))


def test_parameters_are_named_and_fixable():
    ribbon = HelicalRibbon()
    assert set(ribbon.free_names) == {"helix_radius", "pitch", "turns", "width", "thickness",
                                      "angle", "twist"}
    fixed = ribbon.fix("angle", twist=0.5)
    assert "angle" not in fixed.free_names and "twist" not in fixed.free_names
    assert float(fixed.full().twist) == 0.5
    assert len(fixed.parameters({"width": 0.5})) == 5


@pytest.mark.parametrize("handedness", [1, -1])
def test_square_elliptic_ribbon_is_exactly_the_helix(handedness):
    # n = 1 makes the cross-section an ellipse; equal sides make it the tube.
    ribbon = HelicalRibbon(0.8, 1.5, 1.5, 0.3, 0.3, handedness=handedness, n=1, m=7)
    helix = Helix(0.8, 1.5, 1.5, 0.15, handedness=handedness, m=7)
    # Same surface; the ribbon's section is the helix's turned a quarter.
    turned = DIRECTIONS[:, jnp.array([1, 0, 2])] * jnp.array([-1.0, 1.0, 1.0])
    assert np.allclose(ribbon.fn(DIRECTIONS, ribbon.full()),
                       helix.fn(turned, helix.full()), atol=1e-13)


def test_cross_section_is_the_superellipse_and_the_body_is_closed():
    width, thickness, n = 0.6, 0.2, 3
    ribbon = HelicalRibbon(1.0, 2.0, 1.0, width, thickness, n=n)
    # Midway along the ribbon (u = 0) the section is |2x/h|^2n + |2y/w|^2n = 1,
    # width out from the axis (-normal), thickness along the binormal.
    angle = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    d = jnp.stack([jnp.cos(angle), jnp.sin(angle), jnp.zeros_like(angle)], axis=1)
    points = np.asarray(ribbon.fn(d, ribbon.full()))
    offset = points - np.array([1.0, 0.0, 0.0])
    b = 2.0 / (2 * np.pi)
    tangent = np.array([0.0, 1.0, b]) / math.hypot(1.0, b)
    normal = np.array([-1.0, 0.0, 0.0])
    binormal = np.cross(tangent, normal)
    x, y = offset @ binormal, offset @ -normal
    assert np.allclose(offset @ tangent, 0, atol=1e-12)
    assert np.allclose((2 * x / thickness) ** (2 * n) + (2 * y / width) ** (2 * n), 1)
    # A closed, outward mesh with about the volume of the swept superellipse.
    vertices, faces = ribbon.mesh(resolution=80)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
                    axis=1)
    assert set(np.unique(edges, axis=0, return_counts=True)[1]) == {2}
    area = width * thickness * math.gamma(1 + 1 / (2 * n)) ** 2 / math.gamma(1 + 1 / n)
    arc = math.hypot(2 * math.pi, 2.0)
    assert 0.9 * area * arc < _signed_volume(vertices, faces) < area * arc


def test_width_points_out_from_the_axis_and_twist_turns_it():
    flat = HelicalRibbon(1.0, 2.0, 1.0, 0.6, 0.1)
    d = jnp.array([[0.0, 1.0, 0.0]])          # tip of the width axis, mid-ribbon
    centre = np.array([1.0, 0.0, 0.0])
    on_edge = np.asarray(flat.fn(d, flat.full()))[0] - centre
    lying = np.asarray(flat.fn(d, flat.full({"angle": np.pi / 2})))[0] - centre
    assert np.allclose(on_edge, [0.3, 0.0, 0.0])        # radially outward by width / 2
    assert abs(lying[0]) < 1e-12 and np.isclose(np.linalg.norm(lying), 0.3)
    # orientation="flat" is the same as angle = pi / 2, and validity follows it.
    lay = HelicalRibbon(1.0, 2.0, 1.0, 0.6, 0.1, orientation="flat")
    assert np.allclose(lay.fn(DIRECTIONS, lay.full()),
                       flat.fn(DIRECTIONS, flat.full({"angle": np.pi / 2})), atol=1e-13)
    assert np.allclose([m for _, m in lay.validity()],
                       [m for _, m in flat.validity({"angle": np.pi / 2})])
    with pytest.raises(ValueError, match="orientation"):
        HelicalRibbon(orientation="sideways")
    # The section angle is angle + twist u / 2, so the two ends differ by twist.
    twisted = flat.full({"twist": 1.0})
    shifted = flat.full({"angle": 0.4})             # at u = 0.8
    end = jnp.array([[0.0, 0.6, 0.8]])
    assert np.allclose(flat.fn(end, twisted), flat.fn(end, shifted), atol=1e-12)


@pytest.mark.parametrize("params, words", [
    ({"width": -0.1}, "width"),
    ({"thickness": 0.0}, "thickness"),
    ({"orientation": "flat", "width": 2.2}, "next turn"),   # wider than the gap
    ({"thickness": 2.2}, "next turn"),
    ({"width": 3.0}, "curvature"),                       # reaches past the axis
])
def test_impossible_ribbons_raise(params, words):
    with pytest.raises(ValueError, match=words):
        HelicalRibbon(**{"thickness": 0.05, **params})


def test_check_accepts_wide_and_edge_on_ribbons():
    ribbon = HelicalRibbon(thickness=0.1)
    assert ribbon.check() and ribbon.check({"width": 1.5})
    lying = HelicalRibbon(thickness=0.1, orientation="flat")
    assert lying.check({"width": 1.6})
    report = lying.check({"width": 2.4})
    assert not report and "impossible" in report.problems[0]


def test_solve_is_chiral_and_its_jacobian_matches_differences():
    common = dict(response_L=3, **FAST)
    right = HelicalRibbon(0.6, 1.2, 1.0, 0.4, 0.15, m=8)
    left = HelicalRibbon(0.6, 1.2, 1.0, 0.4, 0.15, m=8, handedness=-1)
    R_right = StokesObject(geometry=right, **common).solve()
    R_left = StokesObject(geometry=left, **common).solve()
    assert abs(R_right[5, 2]) > 1e-3 * abs(R_right[2, 2])
    assert np.isclose(R_right[5, 2], -R_left[5, 2], rtol=1e-3)

    solver = StokesObject(geometry=right, **common)
    at = {"angle": 0.2, "twist": 0.4}
    _, jacobian = solver.solve(at, jacobian=True)
    step = 1e-5
    for k, name in enumerate(right.free_names):
        up = solver.solve({**at, name: float(right.full(at)[name]) + step})
        down = solver.solve({**at, name: float(right.full(at)[name]) - step})
        assert np.allclose(jacobian[:, :, k], (up - down) / (2 * step), atol=2e-5), name


def test_optimizer_gradient_is_exact():
    ribbon = HelicalRibbon(0.6, 1.2, 1.0, 0.4, 0.15, m=8).fix("turns", "pitch")
    optimizer = StokesOptimizer(ribbon, covariant(lambda A: trace(A)), response_L=2,
                                solver_options=FAST)
    analytic, difference = optimizer.check_gradient(step=1e-5)
    assert np.allclose(analytic, difference, rtol=1e-5, atol=1e-8)
