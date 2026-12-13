"""The JAX backend (StokesObject backend="auto"/"jax") against the Numba/NumPy kernels."""

import numpy as np
import pytest

import galerkin_stokes as gs
from galerkin_stokes.geometry import Composite, Param, RadialHarmonic, Rod, Sphere
from galerkin_stokes.solver.jax_backend import JaxBackend, supports


def _relative(a, b):
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)


def _radial_shape():
    shape = RadialHarmonic(shape_L=3)
    coefficients = 0.08 * np.random.default_rng(1).standard_normal(len(shape.shape_modes))
    return shape, {"coefficients": coefficients}


def _two_rods():
    return Composite({
        "rod1": Rod(3.0, 0.3),
        "rod2": Rod(2.0, 0.3).rotated("x", Param("angle", 0.6))
                             .moved(Param("separation", [0.8, 0.0, 2.5])),
    })


@pytest.mark.parametrize("make", [_radial_shape, lambda: (Sphere(1.2), None),
                                  lambda: (_two_rods(), None)],
                         ids=["radial", "sphere", "two-rods"])
def test_jax_matches_numba_resistance_and_jacobian(make):
    shape, params = make()
    jax_solver = gs.solver.StokesObject(geometry=shape, response_L=3)
    reference = gs.solver.StokesObject(geometry=shape, response_L=3, backend="numba")
    assert jax_solver.backend == "jax" and reference.backend == "numba"
    R, dR = jax_solver.solve(params, jacobian=True)
    R_ref, dR_ref = reference.solve(params, jacobian=True)
    assert _relative(R, R_ref) < 1e-12
    assert _relative(dR, dR_ref) < 1e-12


def test_jax_adjoint_gradient_matches_numba():
    shape, params = _radial_shape()
    flat = shape.parameters(params)
    weights = np.random.default_rng(2).standard_normal((3, 11, 11))
    weights[:, 6:, :] = weights[:, :, 6:] = 0            # low rank, as objectives usually are
    gradients = [s.adjoint_gradient(s.forward(flat), weights) for s in (
        gs.solver.StokesObject(geometry=shape, response_L=3),
        gs.solver.StokesObject(geometry=shape, response_L=3, backend="numba"))]
    assert _relative(*gradients) < 1e-12


def test_jax_batches_and_cache_sizes_agree():
    """Padded batches and an empty, partial or full table cache give the same answer."""
    shape, params = _radial_shape()
    solver = gs.solver.StokesObject(geometry=shape, response_L=3)
    reference = solver.solve(params, jacobian=True)
    M, S, T, _ = solver._jax.sizes
    table = solver._jax._per_target()[0]                   # bytes per target
    for batch, cached in ((7, 0), (7, 5), (50, 2), (T, 1)):
        solver._jax = JaxBackend(solver, cache_bytes=cached * batch * table, batch=batch)
        backend = solver._jax
        assert backend.padded % batch == 0 and backend.cached_targets % batch == 0
        assert backend.cached_targets == min(cached * batch, backend.padded)
        R, dR = solver.solve(params, jacobian=True)
        assert _relative(R, reference[0]) < 1e-12
        assert _relative(dR, reference[1]) < 1e-12


def test_jax_recovers_from_out_of_memory():
    """An out-of-memory error drops the cache, halves the batches and retries."""
    shape, params = _radial_shape()
    solver = gs.solver.StokesObject(geometry=shape, response_L=3)
    reference = solver.solve(params)
    backend = solver._jax
    first = backend.contraction_batch

    def out_of_memory(*args):
        raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory (simulated)")

    backend._assemble = out_of_memory          # _shrink() installs fresh programs
    assert _relative(solver.solve(params), reference) < 1e-12
    assert backend.cached_targets == 0 and backend.contraction_batch == max(1, first // 2)


def test_backend_selection():
    from galerkin_stokes.geometry import RadialHarmonicGeometry

    assert supports(Sphere(1.0)) and not supports(_two_rods())
    # Geometries without a JAX surface map fall back to Numba (or NumPy).
    radial = gs.solver.StokesObject(geometry=RadialHarmonicGeometry(2, 1.0), response_L=2)
    assert radial.backend in ("numba", "numpy") and radial._jax is None
    with pytest.raises(ValueError, match="needs JAX"):
        gs.solver.StokesObject(geometry=RadialHarmonicGeometry(2, 1.0), response_L=2,
                               backend="jax")
    with pytest.raises(ValueError, match="backend is"):
        gs.solver.StokesObject(geometry=Sphere(1.0), response_L=2, backend="cuda")
    assert gs.solver.StokesObject(geometry=Sphere(1.0), response_L=2,
                                  backend="numpy").backend == "numpy"


def test_jacobian_without_free_parameters_raises():
    shape = gs.geometry.Rod(length=4.0, radius=0.5).fix("length", "radius")
    solver = gs.solver.StokesObject(geometry=shape, response_L=2)
    assert solver.solve().shape == (11, 11)
    with pytest.raises(ValueError, match="at least one free parameter"):
        solver.solve(jacobian=True)


def test_precompile_and_shared_programs():
    """Precompiled executables give the same answers; equal solvers share programs."""
    shape, params = _radial_shape()
    solver = gs.solver.StokesObject(geometry=shape, response_L=3)
    futures = solver.precompile(wait=True)
    assert futures and all(f.done() for f in futures)
    R, dR = solver.solve(params, jacobian=True)
    other = gs.solver.StokesObject(geometry=shape, response_L=3)
    assert other._jax._program is solver._jax._program
    R2, dR2 = other.solve(params, jacobian=True)
    assert _relative(R2, R) < 1e-13 and _relative(dR2, dR) < 1e-13
