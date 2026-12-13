"""The Galerkin single-layer solver and the resistance problem around it.

    stokes     StokesObject: assembly, solve, Jacobian, forward/adjoint gradients (NumPy)
    multipart  block solve for Composite shapes (JAX), dense or matrix-free
    nearfield  near-singular quadrature between nearly touching parts
    matrix_free  CG solve and cross-interaction engines (CUDA, JAX, FMM3D)
    cuda_direct  CUDA Stokeslet direct sums through CuPy
    problem    ResistanceProblem: quantities, symmetry checks, volume moments (JAX)
"""

from typing import TYPE_CHECKING

from galerkin_stokes._lazy import lazy
from galerkin_stokes.solver.stokes import StokesObject

if TYPE_CHECKING:   # static imports so editors see the names and their docstrings
    from galerkin_stokes.solver import multipart, problem, stokes
    from galerkin_stokes.solver.multipart import MultiPartSystem
    from galerkin_stokes.solver.problem import (ResistanceProblem, center_of_reaction,
                                                resistance_tensors, shift_origin)

_EAGER = ["StokesObject"]
__getattr__, __dir__, _LAZY_NAMES = lazy(__name__, {
    "problem": ("ResistanceProblem", "center_of_reaction", "resistance_tensors",
                "shift_origin"),
    "multipart": ("MultiPartSystem",),
}, _EAGER, submodules=("cuda_direct", "matrix_free", "multipart", "nearfield", "problem",
                       "stokes"))
__all__ = _EAGER + _LAZY_NAMES
