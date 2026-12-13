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


def test_near_contact_warns_without_near_quadrature():
    solver = StokesObject(geometry=_pair(2.05), response_L=3, multipart={"near_distance": 0},
                          **FAST)
    with pytest.warns(UserWarning, match="near contact"):
        solver.solve()


def test_unknown_multipart_option_raises():
    with pytest.raises(ValueError, match="Unknown multipart options"):
        StokesObject(geometry=_pair(4.0), response_L=2, multipart={"near": 1}, **FAST)
    with pytest.raises(ValueError, match="Composite"):
        StokesObject(geometry=Sphere(1.0), response_L=2, multipart={}, **FAST)


@pytest.mark.parametrize("distance", [2.02, 2.01])
def test_near_quadrature_matches_stimson_jeffery_near_contact(distance):
    # Without the near quadrature K is not even positive definite at these
    # gaps; with it the error is the density truncation of response_L.
    exact = _stimson_jeffery(distance, terms=400)
    resistance = StokesObject(geometry=_pair(distance), response_L=10).solve()
    assert np.isclose(resistance[2, 2] / (12 * np.pi), exact, rtol=2e-6)
    assert np.allclose(resistance, resistance.T, atol=1e-10)


def _sphere_and_rod():
    return Composite({"a": Sphere(1.0), "b": Rod(2.0, 0.4)},
                     params={"d": [0.3, 0.1, 2.03], "angle": 0.4},
                     place=lambda p: {"b": (rotation([1, 0, 0], p.angle), p.d)})


def test_near_quadrature_jacobian_matches_finite_differences():
    pair = _sphere_and_rod()
    solver = StokesObject(geometry=pair, response_L=4)
    params = pair.parameters(None)
    points = [np.asarray(v.points(solver._multipart.targets, None, params))
              for v in solver._multipart.views]
    assert solver._multipart.near_rules(params, points)        # the correction is active
    _, jacobian = solver.solve(params, jacobian=True)
    step = 1e-5
    for k in range(len(params)):
        shift = np.zeros_like(params)
        shift[k] = step
        difference = (solver.solve(params + shift) - solver.solve(params - shift)) / (2 * step)
        assert np.abs(difference - jacobian[:, :, k]).max() < 1e-8 * np.abs(difference).max()
    weights = np.random.default_rng(1).standard_normal((2, 11, 11))
    gradient = solver.adjoint_gradient(solver.forward(params), weights)
    expected = np.einsum("fij,ijh->fh", (weights + weights.swapaxes(1, 2)) / 2, jacobian)
    assert np.allclose(gradient, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


def _ring_of_rods():
    def place(p):
        out = {}
        for k in range(6):
            turn = rotation([0, 0, 1], k * np.pi / 3)
            out[f"r{k}"] = (turn @ rotation([1, 0, 0], p.tilt),
                            p.r * jnp.array([np.cos(k * np.pi / 3), np.sin(k * np.pi / 3), 0.0]))
        return out

    return Composite({f"r{k}": Rod(1.5, 0.25) for k in range(6)},
                     params={"r": 1.4, "tilt": 0.3}, place=place)


def _engine_available(engine):
    from galerkin_stokes.solver import matrix_free

    return {"cuda": matrix_free.cuda_available, "fmm3d": matrix_free.fmm3d_available,
            "jax": lambda: True}[engine]()


@pytest.mark.parametrize("engine", ["cuda", "jax", "fmm3d"])
def test_matrix_free_matches_dense(engine):
    if not _engine_available(engine):
        pytest.skip(f"{engine} engine not available")
    ring = _ring_of_rods()
    dense = StokesObject(geometry=ring, response_L=3, multipart={"cross": "dense"})
    fast = StokesObject(geometry=ring, response_L=3,
                        multipart={"cross": "matrix_free", "engine": engine})
    assert fast._multipart.matrix_free.engine == engine
    resistance, jacobian = dense.solve(jacobian=True)
    fast_resistance, fast_jacobian = fast.solve(jacobian=True)
    assert np.abs(fast_resistance - resistance).max() < 1e-9 * np.abs(resistance).max()
    assert np.abs(fast_jacobian - jacobian).max() < 1e-9 * np.abs(jacobian).max()
    weights = np.random.default_rng(2).standard_normal((3, 11, 11))
    gradient = fast.adjoint_gradient(fast.forward(None), weights)
    expected = np.einsum("fij,ijh->fh", (weights + weights.swapaxes(1, 2)) / 2, fast_jacobian)
    assert np.allclose(gradient, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


def test_cuda_direct_sum_matches_jax():
    from galerkin_stokes.solver import cuda_direct, matrix_free

    if not cuda_direct.available():
        pytest.skip("CuPy with a GPU not available")
    rng = np.random.default_rng(0)
    points = jnp.asarray(rng.uniform(-3, 3, (700, 3)))
    ids = jnp.repeat(jnp.arange(7), 100)
    forces = jnp.asarray(rng.standard_normal((700, 3, 5)))
    for gradient in (False, True):
        expected = matrix_free.direct_field(points, ids, forces, gradient=gradient, tile=128)
        result = cuda_direct.direct_field(points, ids, forces, gradient=gradient)
        for a, b in zip(result, expected):
            if b is not None:
                assert np.abs(np.asarray(a) - np.asarray(b)).max() < 1e-12 * np.abs(b).max()


def test_direct_sum_matches_pairwise_formula():
    from galerkin_stokes.solver import matrix_free

    rng = np.random.default_rng(3)
    points = rng.uniform(-2, 2, (60, 3))
    ids = np.repeat(np.arange(3), 20)
    forces = rng.standard_normal((60, 3, 2))
    velocity, grad = matrix_free.direct_field(jnp.asarray(points), jnp.asarray(ids),
                                              jnp.asarray(forces), gradient=True, tile=16)

    def field(x, t):
        z = x - points
        r = np.linalg.norm(z, axis=1)
        keep = ids != ids[t]
        kernel = (np.eye(3) / r[:, None, None]
                  + z[:, :, None] * z[:, None, :] / r[:, None, None] ** 3)
        return np.einsum("sij,sjk->ik", kernel[keep], forces[keep])

    step = 1e-6
    for t in (0, 25, 59):
        assert np.allclose(velocity[t], field(points[t], t), rtol=1e-12, atol=1e-12)
        numeric = np.stack([(field(points[t] + step * e, t) - field(points[t] - step * e, t))
                            / (2 * step) for e in np.eye(3)], axis=1)   # (i, l, k)
        assert np.allclose(grad[t], numeric, rtol=1e-6, atol=1e-6 * np.abs(numeric).max())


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
