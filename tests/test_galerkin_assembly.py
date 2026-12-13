import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from galerkin_stokes.geometry import (  # noqa: E402
    Composite, Helix, Param, Rod, Sphere, array, chain, mirror, ring, rotation)
from galerkin_stokes.solver import StokesObject  # noqa: E402
from galerkin_stokes.optimizer import StokesOptimizer, covariant, trace  # noqa: E402

DIRECTIONS = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.6, 0.0, 0.8], [0.0, -0.6, 0.8]])


def placed_two_rods():
    return Composite({"rod1": Rod(3.0, 0.3), "rod2": Rod(2.0, 0.3)},
                     params={"separation": [0.8, 0.0, 2.5], "angle": 0.6},
                     place=lambda p: {"rod2": (rotation([1, 0, 0], p.angle), p.separation)})


def test_placement_matches_place_function():
    new = Composite({"rod1": Rod(3.0, 0.3),
                     "rod2": Rod(2.0, 0.3).rotated("x", Param("angle", 0.6))
                     .moved(Param("separation", [0.8, 0.0, 2.5]))})
    old = placed_two_rods()
    assert sorted(new.free_names) == sorted(old.free_names)
    a, b = new.part_points(DIRECTIONS, None), old.part_points(DIRECTIONS, None)
    for key in a:
        assert np.allclose(a[key], b[key])
    R_new = StokesObject(geometry=new, response_L=2).solve({"angle": 0.9})
    R_old = StokesObject(geometry=old, response_L=2).solve({"angle": 0.9})
    assert np.allclose(R_new, R_old, rtol=1e-10, atol=1e-10)


def test_shared_param_and_gradient():
    tilt = Param("tilt", 0.6)
    arm = Rod(2.0, 0.3)
    body = (Rod(3.0, 0.3) + arm.rotated("x", tilt).moved([0.8, 0, 2.5])
            + arm.rotated("x", -tilt).moved([-0.8, 0, -2.5]))
    body = body.fix("part0.length", "part0.radius", "part1.radius", "part2.radius")
    assert body.free_names == ["part1.length", "part2.length", "tilt"]
    assert "tilt = 0.6  used by part1, part2" in str(body)
    solver = StokesObject(geometry=body, response_L=2)
    p0 = np.asarray(body.parameters(None))
    _, dR = solver.solve(jacobian=True)
    k = body.free_names.index("tilt")
    step = np.zeros_like(p0)
    step[k] = 1e-5
    fd = (solver.solve(p0 + step) - solver.solve(p0 - step)) / 2e-5
    assert np.abs(fd - dR[:, :, k]).max() < 1e-5 * np.abs(dR[:, :, k]).max()


def test_names_and_flattening():
    a, b, c = Rod(2.0, 0.3), Sphere(0.5).moved([2, 0, 0]), Sphere(0.4).moved([-2, 0, 0])
    assert list(((a + b) + c).parts) == ["part0", "part1", "part2"]
    assert list((a + (b + c)).parts) == ["part0", "part1", "part2"]
    assert list(Composite([a, b, c]).parts) == ["part0", "part1", "part2"]
    assert list(Composite({"left": a + b, "right": c}).parts) == [
        "left_part0", "left_part1", "right"]
    assert list((a.named("body") + b).parts) == ["body", "part0"]
    assert list(sum([Sphere(0.3).moved([k, 0, 0]) for k in range(3)]).parts) == [
        "part0", "part1", "part2"]
    assert len(Composite([Sphere(0.3).moved([2 * k, 0, 0]) for k in range(4)]).parts) == 4
    with pytest.raises(ValueError):
        Composite({"x": a + b, "y": c}) + a.named("x_part0")
    with pytest.raises(ValueError):
        placed_two_rods() + a
    with pytest.raises(TypeError):
        Composite([a, 3.0])


def test_unnamed_params_and_expressions():
    body = Rod(3.0, 0.3) + Rod(2.0, 0.3).rotated("x", Param(0.4)).rotated("y", Param(0.1))
    assert "part1.angle" in body.free_names and "part1.angle2" in body.free_names
    L = Param("L", 2.0)
    shifted = Rod(L, 0.3).moved([0, 0, L / 2]) + Sphere(0.3).moved([0, 0, -1.0])
    top = shifted.part_points(np.array([[0.0, 0.0, 1.0]]), {"L": 3.0})["part0"]
    assert np.allclose(top, [[0, 0, 3.0]])
    assert shifted.free_names.count("L") == 1 and "part0.length" not in shifted.free_names


def test_shared_shape_param_fix_and_bounds():
    L = Param("L", 2.0)
    body = Rod(L, 0.3) + Rod(L, 0.3).moved([1.5, 0, 0])
    assert body.free_names == ["L", "part0.radius", "part1.radius"]
    points = body.part_points(DIRECTIONS[:1], {"L": 3.0})
    assert np.allclose(points["part0"][0, 2], 1.5) and np.allclose(points["part1"][0, 2], 1.5)
    fixed = body.fix(L=2.5)
    assert "L" not in fixed.free_names and np.isclose(fixed.full().L, 2.5)

    @covariant
    def drag(A):
        return trace(A)

    opt = StokesOptimizer(body.fix("part0.radius", "part1.radius"), drag, response_L=2,
                          bounds={"L": (1.0, 3.0)}, verbose=False)
    analytic, finite = opt.check_gradient()
    assert np.allclose(analytic, finite, rtol=1e-4)


def test_ring_array_chain():
    wheel = ring(Sphere(0.2), 5, radius=Param("r", 1.5))
    assert len(wheel.parts) == 5 and wheel.free_names.count("r") == 1
    sphere = wheel.part_points(np.vstack([np.eye(3), -np.eye(3)]), {"r": 2.0})
    middles = np.array([np.asarray(p).mean(axis=0) for p in sphere.values()])
    assert np.allclose(np.linalg.norm(middles[:, :2], axis=1), 2.0)
    assert np.allclose(middles[:, 2], 0)

    row = array(Sphere(0.3), 4, Param("s", 1.0))
    middles = np.array([np.asarray(p).mean(axis=0) for p in
                        row.part_points(np.vstack([np.eye(3), -np.eye(3)]), {"s": 2.0}).values()])
    assert np.allclose(middles[:, 0], [-3, -1, 1, 3])

    L = Param("L", 2.0)
    linked = chain([Rod(L, 0.3), Sphere(0.5), Rod(L, 0.3)], gap=Param("gap", 0.4))
    for values in ({}, {"L": 3.0, "gap": 0.6}):
        full = linked.full(values)
        tips = linked.part_points(np.array([[0.0, 0, 1.0], [0.0, 0, -1.0]]), full)
        gap = float(full.gap)
        assert np.isclose(tips["part1"][1, 2] - tips["part0"][0, 2], gap)
        assert np.isclose(tips["part2"][1, 2] - tips["part1"][0, 2], gap)
        assert np.isclose(tips["part0"][1, 2], -tips["part2"][0, 2])     # centered
    assert "chained: link 2 of 3" in str(linked)


def test_mirror_reverses_chirality(capsys):
    helix = Helix(0.6, 1.5, 1.0, 0.15).moved([1.5, 0, 0])
    pair = mirror(helix, "yz")
    assert "opposite chirality" in capsys.readouterr().out
    assert pair.check().ok
    assert "mirrored, so its chirality is reversed" in str(pair)
    single = StokesObject(geometry=Helix(0.6, 1.5, 1.0, 0.15), response_L=3).tensors()
    both = StokesObject(geometry=pair, response_L=3).tensors()
    assert abs(np.trace(single["B"])) > 1e-3
    assert abs(np.trace(both["B"])) < 1e-10
    # The image is the reflection of the original, point for point.
    original = helix.part_points(DIRECTIONS, None)["part0"]
    image = helix.mirrored("yz").part_points(DIRECTIONS * [1, 1, -1], None)["part0"]
    assert np.allclose(image, np.asarray(original) * np.array([-1.0, 1.0, 1.0]))


def test_moving_an_old_composite():
    old = placed_two_rods()
    moved = old.moved([0, 0, 1.0])
    a, b = old.part_points(DIRECTIONS, None), moved.part_points(DIRECTIONS, None)
    for key in a:
        assert np.allclose(np.asarray(b[key]) - np.asarray(a[key]), [0, 0, 1.0])
    assert moved.free_names == old.free_names


def test_sweep_and_show():
    wheel = ring(Sphere(0.3), 4, radius=Param("r", 1.0))
    fig = wheel.sweep("r", [0.25, 1.0, 1.5])
    assert len(fig.axes) == 3
    assert fig.axes[0].title.get_color() == "tab:red"         # overlapping at r = 0.25
    assert fig.axes[1].title.get_color() == "black"
    with pytest.raises(KeyError):
        wheel.sweep("radius", [1.0])
    ax = wheel.show()
    assert "nearest neighbors of 4 parts" in " ".join(t.get_text() for t in ax.figure.texts)
    plt.close("all")
