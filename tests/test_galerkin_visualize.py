import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from galerkin_stokes.geometry import Composite, Rod, Sphere, rotation  # noqa: E402
from galerkin_stokes.solver import StokesObject  # noqa: E402
from galerkin_stokes.viz import irreducible_parts, plot_glyph  # noqa: E402
from galerkin_stokes.core.affine import affine_modes  # noqa: E402
from galerkin_stokes.viz.physics import boundary_velocity, directional, motion_weights  # noqa: E402

RADIUS = 1.3


@pytest.fixture(scope="module")
def sphere_flow():
    return StokesObject(geometry=Sphere(RADIUS), response_L=4).flow()


@pytest.fixture(scope="module")
def two_rods():
    shape = Composite({"rod1": Rod(3.0, 0.3), "rod2": Rod(2.0, 0.3)},
                      params={"separation": [0.8, 0.0, 2.5], "angle": 0.6},
                      place=lambda p: {"rod2": (rotation([1, 0, 0], p.angle), p.separation)})
    return StokesObject(geometry=shape, response_L=3)


def stokes_sphere(x, U):
    r = np.linalg.norm(x, axis=1)[:, None]
    xu = (x @ U)[:, None]
    return (0.75 * RADIUS * (U / r + x * xu / r**3)
            + 0.25 * RADIUS**3 * (U / r**3 - 3 * x * xu / r**5))


def test_motion_weights():
    assert motion_weights("Uz")[2] == 1 and motion_weights("Uz").sum() == 1
    assert motion_weights("Omega_x")[3] == 1
    strain = np.diag([1.0, -1.0, 0.0]) / np.sqrt(2)
    weights = motion_weights({"U": [1, 2, 3], "E": strain})
    assert np.allclose(weights[:3], [1, 2, 3]) and np.isclose(weights[6], 1)
    points = np.random.default_rng(0).standard_normal((5, 3))
    assert np.allclose(boundary_velocity(points, weights), [1, 2, 3] + points @ strain)
    with pytest.raises(ValueError):
        motion_weights("Q")
    with pytest.raises(ValueError):
        motion_weights({"E": np.eye(3)})


def test_sphere_traction_is_exact(sphere_flow):
    data = sphere_flow.traction("Uz", resolution=12)
    assert np.allclose(data["traction"], [0, 0, -1.5 / RADIUS], atol=1e-9)
    data = sphere_flow.traction("Ox", resolution=12)
    expected = -3 * np.cross([1.0, 0.0, 0.0], data["normals"])
    assert np.allclose(data["traction"], expected, atol=1e-8)
    assert np.allclose(data["normal"], 0, atol=1e-8)


def test_sphere_force_and_torque(sphere_flow):
    force, _ = sphere_flow.force("Uz")
    assert np.allclose(force, [0, 0, -6 * np.pi * RADIUS])
    _, torque = sphere_flow.force("Oy")
    assert np.allclose(torque, [0, -8 * np.pi * RADIUS**3, 0])


def test_sphere_velocity(sphere_flow):
    rng = np.random.default_rng(1)
    U = np.array([0.0, 0.0, 1.0])
    for scale, tolerance in ((1.01, 5e-3), (1.05, 5e-3), (1.3, 1e-10), (3.0, 1e-12)):
        x = rng.standard_normal((60, 3))
        x *= scale * RADIUS / np.linalg.norm(x, axis=1)[:, None]
        assert np.abs(sphere_flow.velocity(x, "Uz") - stokes_sphere(x, U)).max() < tolerance
    x = np.array([[0.4, 0.8, 0.1], [0.0, 0.3, -0.5]])
    assert sphere_flow.inside(x).all()
    assert np.allclose(sphere_flow.velocity(x, "Ox"), np.cross([1.0, 0, 0], x))
    far = np.array([[0.0, 2.5 * RADIUS, 0.0]])
    rotlet = RADIUS**3 * np.cross([1.0, 0, 0], far) / np.linalg.norm(far) ** 3
    assert np.allclose(sphere_flow.velocity(far, "Ox"), rotlet)
    assert sphere_flow.pressure(far, "Uz")[0] == pytest.approx(0.0, abs=1e-12)
    above = np.array([[0.0, 0.0, 2 * RADIUS]])
    expected = 1.5 * RADIUS * (2 * RADIUS) / (2 * RADIUS) ** 3
    assert sphere_flow.pressure(above, "Uz")[0] == pytest.approx(expected, rel=1e-8)


def test_rod_traction_reproduces_resistance():
    solver = StokesObject(geometry=Rod(4.0, 0.4), response_L=4)
    flow = solver.flow()
    R = solver.solve()
    for mode in range(11):
        force, torque = flow.force(mode)
        assert np.allclose(np.concatenate([force, torque]), -R[:6, mode], atol=1e-8)
    assert solver.flow() is flow


def test_composite_flow(two_rods):
    flow = two_rods.flow()
    R = two_rods.solve()
    force, torque = flow.force({"U": [0.0, 0.0, 1.0], "Omega": [0.0, 1.0, 0.0]})
    assert np.allclose(np.concatenate([force, torque]), -(R[:6, 2] + R[:6, 4]), atol=1e-8)
    assert len(flow.parts) == 2
    data = flow.traction("Uz", resolution=8, part="rod2")
    assert len(data["points"]) == len(flow.traction("Uz", resolution=8)["points"]) // 2


def random_pair_tensor(seed):
    rng = np.random.default_rng(seed)
    T = rng.standard_normal((3, 3, 3))
    T = (T + T.transpose(1, 0, 2)) / 2
    return T - np.einsum("ij,k->ijk", np.eye(3), np.einsum("iik->k", T)) / 3


def test_irreducible_parts():
    T = random_pair_tensor(0)
    parts = irreducible_parts(T)
    pieces = [parts["vector_part"], parts["deviator_part"], parts["septor_part"]]
    assert np.allclose(sum(pieces), T)
    for i in range(3):
        for j in range(i + 1, 3):
            assert abs(np.sum(pieces[i] * pieces[j])) < 1e-12
    norms = parts["norms"]
    assert np.isclose(norms["vector"] ** 2 + norms["deviator"] ** 2 + norms["septor"] ** 2,
                      norms["total"] ** 2)
    # Each part is pure: decomposing it again returns only itself.
    for name, piece in zip(("vector", "deviator", "septor"), pieces):
        again = irreducible_parts(piece)["norms"]
        assert np.isclose(again[name], again["total"])
    assert np.isclose(np.trace(parts["deviator"]), 0)
    # Norms are rotation invariant.
    Q = np.asarray(rotation([1.0, 2.0, 0.5], 0.7))
    rotated = irreducible_parts(np.einsum("ia,jb,kc,abc->ijk", Q, Q, Q, T))["norms"]
    assert all(np.isclose(rotated[k], norms[k]) for k in norms)
    with pytest.raises(ValueError):
        irreducible_parts(np.random.default_rng(2).standard_normal((3, 3, 3)))


def test_directional():
    n = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    A = np.diag([1.0, 2.0, 3.0])
    assert np.allclose(directional(A, n), [3.0, 1.0])
    assert np.allclose(directional(np.array([1.0, 0, 0]), n), [0.0, 1.0])


def test_strain_modes_follow_affine_basis(sphere_flow):
    _, gradients = affine_modes()
    x = np.array([[0.0, 0.0, 0.0]])
    for k in range(6, 11):
        assert np.allclose(sphere_flow.velocity(x, k), 0)
    E = gradients[7]
    far = np.array([[3.0 * RADIUS, 0.0, 0.0]])
    assert np.linalg.norm(sphere_flow.velocity(far, {"E": E})) < np.linalg.norm(E @ far[0])


def test_plots_run(sphere_flow, two_rods):
    rod = StokesObject(geometry=Rod(4.0, 0.4), response_L=3)
    rod.plot_traction("Uz", resolution=12)
    rod.plot_traction("Ox", style="arrows", resolution=12, arrows=6)
    rod.plot_traction("Ux", style="both", component="normal", resolution=12, arrows=6)
    rod.plot_flow("Ux", plane="xz", n=24)
    rod.plot_flow("Oz", plane="xy", n=20, color="pressure", frame="body")
    rod.plot_flow("E1", plane="yz", n=20, color=None)
    rod.plot_resistance()
    rod.plot_resistance(rigid_only=True, dimensionless=False)
    rod.plot_principal_axes()
    two_rods.plot_principal_axes(tensors=("B",))
    two_rods.plot_third_rank("G")
    two_rods.plot_third_rank("H_tilde")
    plot_glyph(np.diag([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        rod.plot_flow("Uz", plane="ab")
    with pytest.raises(ValueError):
        rod.plot_traction("Uz", component="spin")
    plt.close("all")


def test_pyvista_backend():
    pytest.importorskip("pyvista")
    import pyvista

    pyvista.OFF_SCREEN = True
    solver = StokesObject(geometry=Rod(4.0, 0.4), response_L=3)
    assert solver.plot_traction("Uz", style="both", resolution=12, backend="pyvista")
    assert plot_glyph(np.diag([1.0, 2.0, 3.0]), backend="pyvista")
