"""Shape optimization (JAX).

    optimizer   StokesOptimizer, OptimizationResult, penalties, automatic gauge detection
    invariants  covariant objectives: contract, norm, trace, det, eigenvalues
"""

from galerkin_stokes._lazy import lazy

__getattr__, __dir__, __all__ = lazy(__name__, {
    "optimizer": ("MaxExtension", "MinGap", "OptimizationResult", "ParameterPenalty",
                  "Penalty", "Proximal", "Roughness", "StokesOptimizer"),
    "invariants": ("DELTA", "EPS", "Covariant", "contract", "covariant", "det",
                   "eigenvalues", "norm", "trace"),
})
