"""Shape optimization (JAX).

    core        StokesOptimizer, OptimizationResult
    penalties   Penalty, MaxExtension, MinGap, Sobolev, Proximal, ParameterPenalty
    objectives  covariant objectives: covariant, contract, norm, trace, det, eigenvalues
    gauge       gauge_directions, the automatic gauge detection

    import galerkin_stokes as gs
    from galerkin_stokes.optimizer.objectives import covariant, trace

    @covariant
    def chirality(B, A, C):
        return trace(B) ** 2 / (trace(A) * trace(C))

    opt = gs.optimizer.StokesOptimizer(shape, chirality, maximize=True,
                                       penalties=[gs.optimizer.penalties.MinGap(0.3)])

Importing this package is cheap; JAX loads with the first name you use.
"""

from typing import TYPE_CHECKING

from galerkin_stokes._lazy import lazy

if TYPE_CHECKING:   # static imports so editors see the names and their docstrings
    from galerkin_stokes.optimizer import core, gauge, objectives, penalties
    from galerkin_stokes.optimizer.core import OptimizationResult, StokesOptimizer
    from galerkin_stokes.optimizer.gauge import gauge_directions
    from galerkin_stokes.optimizer.objectives import (DELTA, EPS, Covariant, contract,
                                                      covariant, det, eigenvalues, norm,
                                                      trace)
    from galerkin_stokes.optimizer.penalties import (MaxExtension, MinGap,
                                                     ParameterPenalty, Penalty, Proximal,
                                                     Roughness, Sobolev)

__getattr__, __dir__, __all__ = lazy(__name__, {
    "core": ("OptimizationResult", "StokesOptimizer"),
    "penalties": ("MaxExtension", "MinGap", "ParameterPenalty", "Penalty", "Proximal",
                  "Roughness", "Sobolev"),
    "objectives": ("DELTA", "EPS", "Covariant", "contract", "covariant", "det",
                   "eigenvalues", "norm", "trace"),
    "gauge": ("gauge_directions",),
}, submodules=("core", "gauge", "objectives", "penalties"), hidden=("Roughness",))
