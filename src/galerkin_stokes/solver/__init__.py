"""The Galerkin single-layer solver and the resistance problem around it.

    stokes     StokesObject: assembly, solve, Jacobian, forward/adjoint gradients (NumPy)
    multipart  block solve for Composite shapes (JAX)
    problem    ResistanceProblem: quantities, symmetry checks, volume moments (JAX)
"""

from galerkin_stokes._lazy import lazy
from galerkin_stokes.solver.stokes import StokesObject

_EAGER = ["StokesObject"]
__getattr__, __dir__, _LAZY_NAMES = lazy(__name__, {
    "problem": ("ResistanceProblem", "center_of_reaction", "resistance_tensors",
                "shift_origin"),
    "multipart": ("MultiPartSystem",),
}, _EAGER)
__all__ = _EAGER + _LAZY_NAMES
