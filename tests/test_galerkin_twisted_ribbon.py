"""TwistedRibbon, the BLAS thread cap and the slenderness-aware default quadrature."""

import math

import numpy as np
import pytest

from galerkin_stokes.geometry import Helix, Sphere, TwistedRibbon
from galerkin_stokes.solver import StokesObject
from galerkin_stokes.solver.stokes import _elongation_order, default_quadrature_order

# A 7.5 x 4 x 1 mm ribbon with a 3 pi / 4 twist, wide axis along y at z = 0.
RIBBON = dict(length=7.5, width=4.0, thickness=1.0, twist=0.75 * math.pi, angle=math.pi / 2)


def _surface_points(shape, count=200_000, seed=0):
    d = np.random.default_rng(seed).standard_normal((count, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    return np.asarray(shape.points(d, None, shape.parameters(None)))


def test_twisted_ribbon_sections_turn_with_height():
    points = _surface_points(TwistedRibbon(**RIBBON, n=8, m=24))
    for z, expected in ((-3.0, 36.0), (0.0, 90.0), (3.0, 144.0)):
        section = points[np.abs(points[:, 2] - z) < 0.05][:, :2]
        _, vectors = np.linalg.eigh(section.T @ section)
        wide = vectors[:, 1]
        angle = np.degrees(np.arctan2(wide[1], wide[0])) % 180
        assert abs(angle - expected) < 1.5          # 18 degrees per mm, counter-clockwise
        assert abs(np.ptp(section @ wide) - 4.0) < 0.1
        assert abs(np.ptp(section @ vectors[:, 0]) - 1.0) < 0.1
    shape = TwistedRibbon(**RIBBON, n=8, m=24)
    poles = np.asarray(shape.points(np.array([[0, 0, 1.0], [0, 0, -1.0]]), None,
                                    shape.parameters(None)))
    assert np.allclose(poles[:, 2], [3.75, -3.75], atol=1e-12)


def test_twisted_ribbon_is_outward_and_fills_the_slab_as_edges_sharpen():
    volumes = []
    for n, m in ((3, 8), (8, 24)):
        solver = StokesObject(geometry=TwistedRibbon(**RIBBON, n=n, m=m), response_L=6)
        volumes.append(float(solver.tensors(origin="solver")["volume"]))
    assert 0 < volumes[0] < volumes[1] < 30.0       # positive: outward; slab volume 30
    assert volumes[1] > 29.0


def test_twisted_ribbon_chirality_sign_pattern():
    tensors = StokesObject(geometry=TwistedRibbon(**RIBBON, n=3, m=8),
                           response_L=8).tensors(origin="solver")
    B = np.diag(np.asarray(tensors["B"]))
    # Same signs as an independent boundary-element solve: (-6.07, +12.75, -7.43).
    assert B[0] < 0 < B[1] and B[2] < 0
    mirrored = StokesObject(geometry=TwistedRibbon(**{**RIBBON, "twist": -RIBBON["twist"]},
                                                   n=3, m=8), response_L=8).tensors(origin="solver")
    assert np.allclose(np.trace(np.asarray(mirrored["B"])), -np.trace(np.asarray(tensors["B"])),
                       rtol=1e-6, atol=1e-8)


def test_blas_threads_are_capped_on_import():
    import galerkin_stokes  # noqa: F401
    from threadpoolctl import threadpool_info

    from galerkin_stokes.core.threads import DEFAULT_BLAS_THREADS

    pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
    assert pools and all(p["num_threads"] <= DEFAULT_BLAS_THREADS for p in pools)


def test_default_quadrature_unchanged_for_compact_shapes():
    for shape in (Sphere(1.0), TwistedRibbon(**RIBBON)):
        assert default_quadrature_order(shape, 8) == max(12, 2 * max(shape.degree, 8) + 4)


def test_slender_helix_solves_at_the_default_quadrature():
    # A helical tube 100 radii long: the degree rule alone gave order 36, and the
    # Galerkin matrix was not positive definite.
    tube = Helix(1.0, 10 / 3, 1.434, 0.1)
    assert _elongation_order(tube) > 2 * max(tube.degree, 12) + 4
    R = StokesObject(geometry=tube, response_L=12).solve()
    assert np.all(np.isfinite(R)) and np.all(np.linalg.eigvalsh((R + R.T) / 2) > 0)


def test_unresolved_quadrature_error_says_what_to_do():
    tube = Helix(1.0, 10 / 3, 1.434, 0.1)
    with pytest.raises(np.linalg.LinAlgError, match="quadrature_order"):
        StokesObject(geometry=tube, response_L=12, quadrature_order=24).solve()


def test_cross_block_chunking_is_exact():
    """Cross blocks built a chunk of targets at a time match the one-shot block."""
    import jax

    from galerkin_stokes.geometry import Composite, Rod, Sphere
    from galerkin_stokes.solver import StokesObject

    shape = Composite([Sphere(0.5), Rod(1.0, 0.2).moved([1.6, 0.3, 0])])
    whole = StokesObject(geometry=shape, response_L=4).tensors(origin="solver")
    solver = StokesObject(geometry=shape, response_L=4)
    solver._multipart.cross_pairs = 1000               # forces many chunks
    solver._multipart._cross = jax.jit(solver._multipart._cross_block)
    chunked = solver.tensors(origin="solver")
    for name in ("A", "B", "C", "G", "H", "M"):
        np.testing.assert_allclose(chunked[name], whole[name], rtol=1e-12,
                                   atol=1e-12 * np.abs(whole[name]).max())
