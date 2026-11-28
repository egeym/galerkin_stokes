"""Tests for the named-parameter shapes. Skipped when JAX is not installed."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from galerkin_stokes import StokesObject  # noqa: E402
from galerkin_stokes.geometry.jax_geometry import JaxGeometry  # noqa: E402
from galerkin_stokes.solver.problem import VolumeMoments  # noqa: E402
from galerkin_stokes.geometry.shapes import (  # noqa: E402
    Composite, Ellipsoid, Helix, Params, RadialHarmonic, Rod, Sphere, rotation,
    _signed_volume)


def _volume(shape):
    flat = JaxGeometry(lambda d, q: shape._flat_fn(d, q),
                       np.asarray(shape.flatten(shape.full())), degree=shape.degree)
    return float(VolumeMoments(flat, order=64)(flat.default_params)[0])


def test_params_access_fix_and_flatten():
    rod = Rod(4.0, 0.5)
    assert rod.free_names == ["length", "radius"]
    assert float(rod.full({"length": 5}).length) == 5
    fixed = rod.fix(radius=0.4)
    assert fixed.free_names == ["length"] and float(fixed.full().radius) == 0.4
    assert np.allclose(fixed.parameters({"length": 3.0}), [3.0])
    with pytest.raises(ValueError, match="is fixed"):
        fixed.full({"radius": 0.3})
    with pytest.raises(KeyError, match="no parameter"):
        rod.full({"lenght": 3})
    vector = rod.flatten(rod.full())
    assert rod.unflatten(vector) == rod.full()
    assert isinstance(rod.full(), Params)


@pytest.mark.parametrize("shape, exact", [
    (Sphere(1.3), 4 / 3 * np.pi * 1.3**3),
    (Ellipsoid([1.0, 1.2, 0.8]), 4 / 3 * np.pi * 0.96),
    (Rod(4.0, 0.5), np.pi * 0.25 * 4 * (1 - 1 / 9)),
])
def test_primitive_volumes_and_closed_meshes(shape, exact):
    assert np.isclose(_volume(shape), exact, rtol=1e-10)
    vertices, faces = shape.mesh(resolution=40)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
                    axis=1)
    assert set(np.unique(edges, axis=0, return_counts=True)[1]) == {2}
    assert np.isclose(_signed_volume(vertices, faces), exact, rtol=0.01)


def test_helix_and_radial_meshes_are_closed_and_outward():
    for shape in (Helix(1.0, 2.0, 2.0, 0.2), RadialHarmonic(3, coefficients=0.05 * np.ones(15))):
        vertices, faces = shape.mesh(resolution=40)
        assert _signed_volume(vertices, faces) > 0


def test_rod_solve_converges_spectrally_and_takes_named_params():
    rod = Rod(4.0, 0.5)
    results = [StokesObject(geometry=rod, response_L=L, source_cache_bytes=0,
                            use_numba=False).solve() for L in (4, 6)]
    assert abs(results[1][0, 0] - results[0][0, 0]) < 1e-5 * results[1][0, 0]
    solver = StokesObject(geometry=rod, response_L=3, source_cache_bytes=0, use_numba=False)
    resistance, jacobian = solver.solve({"length": 5.0}, jacobian=True)
    step = 1e-5
    difference = (solver.solve({"length": 5.0 + step}) - solver.solve({"length": 5.0 - step}))
    assert np.allclose(jacobian[:, :, 0], difference / (2 * step), atol=1e-5)


def test_helix_handedness_flips_chirality():
    common = dict(source_cache_bytes=0, use_numba=False, response_L=3)
    right = StokesObject(geometry=Helix(0.6, 1.2, 1.0, 0.2), **common).solve()
    left = StokesObject(geometry=Helix(0.6, 1.2, 1.0, 0.2, handedness=-1), **common).solve()
    # Translation-rotation coupling along the axis is chiral.
    assert abs(right[5, 2]) > 1e-3 * abs(right[2, 2])
    assert np.isclose(right[5, 2], -left[5, 2], rtol=1e-3)


def test_composite_placement_names_and_plot(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    two = Composite({"rod1": Rod(4, 0.3), "rod2": Rod(3, 0.3)},
                    params={"separation": [0.0, 0.0, 4.0], "angle": 0.5},
                    place=lambda p: {"rod2": (rotation([1, 0, 0], p.angle), p.separation)})
    assert "rod2.length" in two.free_names and "separation[2]" in two.free_names
    assert "rod1.radius" not in two.fix("rod1.radius").free_names
    directions = jnp.array([[0.0, 0.0, 1.0]])
    tip = two.part_points(directions, two.full())["rod2"][0]
    assert np.allclose(tip, np.asarray(rotation([1, 0, 0], 0.5)) @ np.array([0, 0, 1.5]) + np.array([0, 0, 4.0]))
    two.plot().figure.savefig(tmp_path / "two.png")
    two.save_stl(tmp_path / "two.stl")
    assert (tmp_path / "two.stl").read_text().startswith("solid")


def test_check_finds_self_intersection_and_overlap():
    assert Rod(4.0, 0.3).check() and Helix(1.0, 2.0, 2.0, 0.2).check()
    assert Rod(20.0, 0.1).check()
    report = Helix(1.0, 2.0, 2.0, 0.2).check({"pitch": 0.5, "tube_radius": 0.4})
    assert not report and "impossible" in report.problems[0]
    assert any("passes through itself" in text for text in report.problems)
    pair = Composite({"a": Sphere(1.0), "b": Sphere(1.0)}, params={"d": [0.0, 0.0, 2.5]},
                     place=lambda p: {"b": (jnp.eye(3), p.d)})
    assert pair.check() and np.isclose(pair.check().gaps[("a", "b")], 0.5, atol=0.01)
    with pytest.raises(ValueError, match="overlap"):
        pair.check({"d": [0.0, 0.0, 1.5]}, raise_error=True)
