"""Impossible shapes raise, show() labels free parameters, interact() keeps bodies valid."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from galerkin_stokes.geometry import Ellipsoid, Helix, RadialHarmonic, Rod, Sphere  # noqa: E402
from galerkin_stokes.solver import StokesObject  # noqa: E402
from galerkin_stokes.geometry.assembly import Param  # noqa: E402
from galerkin_stokes.viz.bodyview import _Scene  # noqa: E402


@pytest.mark.parametrize("make, words", [
    (lambda: Sphere(0.0), "radius"),
    (lambda: Sphere(-1.0), "radius"),
    (lambda: Ellipsoid((1.0, 0.0, 1.0)), "semi-axis"),
    (lambda: Rod(-1.0, 0.3), "length"),
    (lambda: Rod(1.0, 0.0), "radius"),
    (lambda: Helix(1.0, 2.0, 2, -0.1), "tube_radius"),
    (lambda: Helix(0.5, 0.5, 2, 0.4), "turn"),           # the tube passes through itself
])
def test_impossible_primitives_raise(make, words):
    with pytest.raises(ValueError, match=words):
        make()


def test_helix_curvature_condition():
    # Tight coil: the tube is wider than the centerline's radius of curvature.
    with pytest.raises(ValueError, match="curvature"):
        Helix(0.3, 0.05, 1.0, 0.5)


def test_radial_harmonic_must_stay_positive():
    shape = RadialHarmonic(2)
    shape.validate(None)
    with pytest.raises(ValueError, match="impossible"):
        shape.validate(np.zeros(shape.parameter_count))   # nothing left of the surface


def test_changed_values_are_rechecked():
    helix = Helix(1.0, 2.0, 2, 0.2)
    with pytest.raises(ValueError, match="impossible"):
        helix.fix(tube_radius=1.2)
    problems = helix.check({"tube_radius": 1.2}).problems
    assert any("impossible" in text for text in problems)
    solver = StokesObject(geometry=helix, response_L=2)
    with pytest.raises(ValueError, match="impossible"):
        solver.solve({"tube_radius": 1.2})


def test_composite_conditions_name_the_part():
    body = Rod(2.0, 0.3).named("a") + Sphere(0.5).named("b").moved([0, 0, 2])
    texts = [text for text, _ in body.validity(body.full(None))]
    assert any(text.startswith("a:") for text in texts)
    assert any(text.startswith("b:") for text in texts)
    with pytest.raises(ValueError, match="b"):
        body.validate({"b.radius": -0.1})


def test_rotated_takes_axis_first():
    with pytest.raises(ValueError, match="axis first"):
        Rod(2.0, 0.3).rotated(0.3, "x")


@pytest.fixture
def pair():
    gap, tilt = Param("gap", 1.0), Param("tilt", 0.4)
    return Rod(2.0, 0.3).named("a") + Rod(2.0, 0.3).named("b").rotated("x", tilt).moved(
        [0, gap, 0])


def test_show_labels_free_parameters_only(pair):
    fixed = pair.fix("a.length", "a.radius", "b.length", "b.radius")
    scene = _Scene(fixed, None, 16, False, False, None, 2)
    labels = [d[0] for d in scene.dims]
    assert labels == ["gap = 1"]
    (text, center, axis, _), = scene.gimbals
    assert text == "tilt = 22.9°" and np.allclose(np.abs(axis), [1, 0, 0])
    every = _Scene(fixed, None, 16, False, False, None, 2, all_params=True)
    assert {"a.length = 2", "b.radius = 0.3"} <= {d[0] for d in every.dims}
    ax = fixed.show(check=False)
    texts = " ".join(t.get_text() for t in ax.figure.texts)
    assert "4 fixed hidden" in texts and "a.length" not in texts
    assert "a.length" in " ".join(t.get_text() for t in
                                  fixed.show(check=False, all_params=True).figure.texts)
    plt.close("all")


def test_gap_dimension_spans_the_move(pair):
    scene = _Scene(pair, None, 16, False, False, None, 2)
    _, start, end, _ = next(d for d in scene.dims if d[0].startswith("gap"))
    assert np.allclose(end - start, [0, 1.0, 0])


def test_interact_refuses_impossible_values():
    pytest.importorskip("ipywidgets")
    ui = Helix(1.0, 2.0, 2, 0.2).interact(check=False)
    assert set(ui.sliders) == {"helix_radius", "pitch", "tube_radius", "turns"}
    assert ui.set("tube_radius", 0.3)
    assert not ui.set("tube_radius", 1.5)
    assert ui.values[ui.names.index("tube_radius")] == pytest.approx(0.3)
    assert ui.sliders["tube_radius"].value == pytest.approx(0.3)
    assert "refused" in ui.status.value
    ui.sliders["pitch"].value = 3.0                 # a slider move goes through set()
    assert ui.values[ui.names.index("pitch")] == pytest.approx(3.0)
    plt.close("all")


def test_interact_bounds_and_angles(pair):
    pytest.importorskip("ipywidgets")
    ui = pair.interact(bounds={"gap": (0.6, 3.0)}, check=False)
    assert (ui.sliders["gap"].min, ui.sliders["gap"].max) == (0.6, 3.0)
    assert ui.sliders["tilt"].max == pytest.approx(np.pi)
    with pytest.raises(KeyError):
        pair.interact(bounds={"nope": (0, 1)})
    plt.close("all")
