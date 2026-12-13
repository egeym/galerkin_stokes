"""Float32 JAX backend and the optimizer's mixed-precision search."""

import numpy as np
import pytest

from galerkin_stokes.geometry import Helix, RadialHarmonic, Rod
from galerkin_stokes.optimizer import StokesOptimizer
from galerkin_stokes.optimizer.objectives import contract, covariant, trace
from galerkin_stokes.solver import StokesObject


@covariant
def chirality(B, A, C):
    return contract("ii", B) ** 2 / (trace(A) * trace(C))


@pytest.mark.parametrize("geometry", [Rod(4.0, 0.3), RadialHarmonic(3)])
def test_float32_close_and_switch_back_exact(geometry):
    solver = StokesObject(geometry=geometry, response_L=6)
    assert solver.precision == "float64" and solver.supports_float32
    R64, dR64 = solver.solve(jacobian=True)
    solver.set_precision("float32")
    assert solver.precision == "float32"
    R32, dR32 = solver.solve(jacobian=True)
    assert R32.dtype == np.float64
    assert np.linalg.norm(R32 - R64) / np.linalg.norm(R64) < 1e-3
    assert np.linalg.norm(dR32 - dR64) / np.linalg.norm(dR64) < 1e-2
    assert np.linalg.norm(R32 - R64) > 0            # really ran in single precision
    solver.set_precision("float64")
    np.testing.assert_array_equal(solver.solve(), R64)


def test_set_precision_rejects_unknown_and_non_jax():
    solver = StokesObject(geometry=Rod(4.0, 0.3), response_L=4)
    with pytest.raises(ValueError):
        solver.set_precision("float16")
    numba = StokesObject(geometry=Rod(4.0, 0.3), response_L=4, backend="numpy")
    assert not numba.supports_float32
    with pytest.raises(ValueError):
        numba.set_precision("float32")


def test_mixed_optimizer_matches_float64():
    # Chirality is scale invariant, so with helix_radius free the run is held
    # at the corner of the dilation gauge slice and the radius bounds. SLSQP
    # stalls there and the two precisions stop at slightly different points.
    # Fixing the radius removes the gauge, so both runs converge.
    bounds = {"pitch": (1.5, 6), "tube_radius": (0.1, 0.3), "turns": (1, 3)}
    results = {}
    for precision in ("float64", "mixed"):
        opt = StokesOptimizer(Helix().fix("helix_radius"), chirality, maximize=True,
                              response_L=6, precision=precision, bounds=bounds, verbose=False)
        results[precision] = opt.run(maxiter=40)
    plain, mixed = results["float64"], results["mixed"]
    assert plain.success and mixed.success
    assert [s["precision"] for s in mixed.stages][:2] == ["float32", "float64"]
    assert mixed.stages[-1]["precision"] == "float64"
    assert abs(mixed.objective - plain.objective) <= 1e-4 * abs(plain.objective)
    assert opt.solver.precision == "float64"         # final report in float64


def test_precision_argument_checked():
    with pytest.raises(ValueError):
        StokesOptimizer(Rod(4.0, 0.3), chirality, precision="half", verbose=False)
