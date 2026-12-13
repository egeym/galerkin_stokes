"""Galerkin Stokes resistance solver and shape optimizer.

Import the package once and reach everything through its subpackages:

    import galerkin_stokes as gs
    from galerkin_stokes.optimizer.objectives import covariant, trace

    rod = gs.geometry.Rod(length=4.0, radius=0.3)
    R = gs.solver.StokesObject(geometry=rod, response_L=6).solve()

    @covariant
    def chirality(B, A, C):
        return trace(B) ** 2 / (trace(A) * trace(C))

    opt = gs.optimizer.StokesOptimizer(rod, chirality, maximize=True,
                                       penalties=[gs.optimizer.penalties.Sobolev(1e-3)])

Subpackages:
    core       spherical harmonics and quadrature, affine modes, Numba kernels, memory
    geometry   the shape parameterizations: Sphere, Ellipsoid, Rod, Helix, HelicalRibbon,
               RadialHarmonic, Surface, Composite; Param and the ring, array, chain,
               mirror patterns; the Geometry interface
    solver     StokesObject; ResistanceProblem; the multipart block solve
    optimizer  StokesOptimizer; optimizer.penalties; optimizer.objectives; optimizer.gauge
    viz        show, compare, sweep, interact; StokesFlow; traction, flow and resistance plots

The NumPy core (core, geometry.Geometry, solver.StokesObject) loads on
import. Everything that needs JAX (shapes, optimizer, ResistanceProblem)
or matplotlib (viz) loads the first time you use it, so the core works
without them installed.
"""

from typing import TYPE_CHECKING

from galerkin_stokes import core, geometry, solver
from galerkin_stokes._lazy import lazy
from galerkin_stokes._version import __version__

if TYPE_CHECKING:   # static imports so editors see the subpackages and their docstrings
    from galerkin_stokes import optimizer, viz

# BLAS thread pools: next to JAX, one OpenBLAS thread per core runs several
# times slower than a few (see core/threads.py; GALERKIN_BLAS_THREADS=0 opts out).
from galerkin_stokes.core.threads import limit_blas_threads  # noqa: E402

limit_blas_threads()

SUBPACKAGES = ("core", "geometry", "optimizer", "solver", "viz")
__getattr__, __dir__, _PUBLIC = lazy(__name__, {}, eager=("__version__",),
                                     submodules=SUBPACKAGES)

__all__ = ["__version__", *_PUBLIC]
