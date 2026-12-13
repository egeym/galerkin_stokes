import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from galerkin_stokes.geometry import Composite, Helix, Rod, rotation  # noqa: E402
from galerkin_stokes.optimizer import OptimizationResult  # noqa: E402
from galerkin_stokes.solver import StokesObject  # noqa: E402
from galerkin_stokes.viz.bodyview import _changes, _rotation_angle_axis, _Scene  # noqa: E402


@pytest.fixture
def two_rods():
    return Composite({"rod1": Rod(3.0, 0.3), "rod2": Rod(2.0, 0.3)},
                     params={"separation": [0.8, 0.0, 2.5], "angle": 0.6},
                     place=lambda p: {"rod2": (rotation([1, 0, 0], p.angle), p.separation)},
                     ).fix("rod1.radius", "rod2.radius")


def test_show_3d_and_ortho(two_rods):
    ax = two_rods.show()
    assert ax.name == "3d" and ax.get_title() == "Composite"
    texts = " ".join(t.get_text() for t in ax.texts)
    assert "rod1" in texts and "rod2 at (0.8, 0, 2.5)" in texts
    assert "34.4° about (1, 0, 0)" in texts
    figure_text = " ".join(t.get_text() for t in ax.figure.texts)
    assert "separation = [0.8 0.  2.5]" in figure_text and "check: ok" in figure_text
    fig = two_rods.show(views="ortho", mesh=True)
    assert len(fig.axes) == 4
    with pytest.raises(ValueError):
        two_rods.show(views="iso")
    with pytest.raises(ValueError):
        two_rods.show(views="ortho", ax=ax)
    plt.close("all")


def test_preview_leaves_shape_unchanged(two_rods):
    before = two_rods.describe()
    ax = two_rods.show(angle=1.2)
    assert two_rods.describe() == before
    assert "(preview)" in ax.get_title()
    assert "angle = 1.2  (preview)" in " ".join(t.get_text() for t in ax.figure.texts)
    ax = two_rods.show({"rod2.length": 2.5})
    assert "rod2.length = 2.5" in " ".join(t.get_text() for t in ax.figure.texts)
    with pytest.raises(KeyError):
        two_rods.show(radius=0.2)    # composites have no top-level radius
    plt.close("all")


def test_check_drawn_in_place(two_rods):
    scene = _Scene(two_rods, {"separation": [0.3, 0.0, 1.2]}, 24, True, False, None, 3)
    assert not scene.check.ok
    assert any("overlap" in text for _, text in scene.check.locations)
    a, b = scene.check.closest[("rod1", "rod2")]
    assert np.isclose(np.linalg.norm(a - b), scene.check.gaps[("rod1", "rod2")])
    assert scene.contact > 0
    ax = two_rods.show({"separation": [0.3, 0.0, 1.2]})
    assert "check: PROBLEMS" in " ".join(t.get_text() for t in ax.figure.texts)
    # An impossible helix cannot be built, but check() still diagnoses the values.
    helix = Helix(helix_radius=1.0, pitch=2.0, turns=2, tube_radius=0.2)
    result = helix.check({"helix_radius": 0.5, "pitch": 0.5, "tube_radius": 0.4})
    assert not result.ok and result.locations
    plt.close("all")


def test_markers_nodes_and_reaction(two_rods):
    solver = StokesObject(geometry=two_rods, response_L=2)
    scene = _Scene(two_rods, None, 16, False, True, solver, 2)
    assert scene.reaction is None                  # nothing solved yet
    assert sum(len(p) for p in scene.nodes.values()) == 2 * len(solver.targets)
    solver.solve()
    scene = _Scene(two_rods, None, 16, False, False, solver, 2)
    reaction = solver.tensors()["origin_point"]
    assert np.allclose(scene.reaction, reaction, atol=1e-8)
    assert _Scene(two_rods, {"angle": 0.7}, 16, False, False, solver, 2).reaction is None
    ax = two_rods.show(solver=solver, nodes=True)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "center of reaction" in labels and "quadrature nodes" in labels
    plt.close("all")


def test_centroid_of_single_rod():
    scene = _Scene(Rod(4.0, 0.4), None, 32, True, False, None, 5)
    assert np.allclose(scene.centroid, 0, atol=1e-12)
    text, start, end, _ = next(d for d in scene.dims if d[0].startswith("length"))
    assert text == "length = 4" and np.linalg.norm(end - start) == pytest.approx(4.0)
    assert scene.check.ok and not scene.placements


def test_rotation_angle_axis():
    for axis, angle in (([1.0, 2.0, 0.5], 0.7), ([0.0, 0.0, 1.0], np.pi), ([1.0, 0, 0], 0.0)):
        found, direction = _rotation_angle_axis(np.asarray(rotation(axis, angle)))
        assert found == pytest.approx(angle, abs=1e-7)
        if angle > 0:
            unit = np.asarray(axis) / np.linalg.norm(axis)
            assert abs(abs(direction @ unit) - 1) < 1e-7


def test_compare(two_rods):
    changes = _changes(two_rods, two_rods.full(), two_rods.full({"angle": 1.0}))
    assert changes == ["angle: 0.6 -> 1"]
    for options in ({}, {"mode": "side"}, {"views": "ortho"}):
        fig = two_rods.compare(None, {"angle": 1.0}, labels=("a", "b"), **options)
        assert "angle: 0.6 -> 1" in " ".join(t.get_text() for t in fig.texts)
    with pytest.raises(ValueError):
        two_rods.compare(None, None, mode="blend")
    plt.close("all")


def test_result_plot_compares(two_rods, tmp_path):
    flat = np.asarray(two_rods.flatten(two_rods.full()))
    start = two_rods.unflatten(flat)
    end = two_rods.unflatten(flat + 0.1)
    result = OptimizationResult(
        geometry=two_rods, params=end, flat=flat + 0.1, start=start, objective=1.0,
        penalty=0.0, history=[2.0, 1.0], success=True, message="ok", iterations=1, solves=2,
        scipy_result=None, gauge=np.zeros((0, len(flat))), names=two_rods.free_names,
        symmetry=[{}], response_L=3, resolution_change=0.0, quantities={"A": np.eye(3)},
        scale=1.0, constraints=[])
    fig = result.plot()
    assert "start -> optimized" in " ".join(t.get_text() for t in fig.texts)
    assert result.show().name == "3d"
    result.save(tmp_path / "run.npz")
    loaded = OptimizationResult.load(tmp_path / "run.npz", two_rods)
    assert np.allclose(two_rods.flatten(loaded.start), flat)
    plt.close("all")


def test_pyvista_backend(two_rods):
    pytest.importorskip("pyvista")
    import pyvista

    pyvista.OFF_SCREEN = True
    assert two_rods.show(backend="pyvista", nodes=True)
    assert two_rods.compare(None, {"angle": 1.0}, backend="pyvista")
    assert two_rods.compare(None, {"angle": 1.0}, mode="side", backend="pyvista")
