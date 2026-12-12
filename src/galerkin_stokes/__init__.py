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
    legacy     earlier interfaces: optimize_shape, JaxGeometry, harmonic_helix

The NumPy core (core, geometry.Geometry, solver.StokesObject) loads on
import. Everything that needs JAX (shapes, optimizer, ResistanceProblem)
or matplotlib (viz) loads the first time you use it, so the core works
without them installed.

Older scripts keep working: the flat names (from galerkin_stokes import
Rod, StokesOptimizer, ...) and the old module paths (galerkin_stokes.shapes,
galerkin_stokes.optimization, ...) still resolve; see _compat.py. They are
just no longer listed by dir() or tab completion.
"""

from typing import TYPE_CHECKING

from galerkin_stokes import _compat, core, geometry, solver
from galerkin_stokes._lazy import lazy
from galerkin_stokes._version import __version__
from galerkin_stokes.core import (FALLBACK_CACHE_BYTES, AffineConfiguration, affine_modes,
                                  auto_cache_bytes, available_memory_bytes,
                                  coordinate_products, harmonics, kim_karrila_tensors, njit,
                                  product_sphere_rule)
from galerkin_stokes.geometry import Geometry, RadialHarmonicGeometry, SurfaceMapGeometry
from galerkin_stokes.solver import StokesObject

if TYPE_CHECKING:   # static imports so editors see the subpackages and their docstrings
    from galerkin_stokes import legacy, optimizer, viz

_compat.install()

# BLAS thread pools: next to JAX, one OpenBLAS thread per core runs several
# times slower than a few (see core/threads.py; GALERKIN_BLAS_THREADS=0 opts out).
from galerkin_stokes.core.threads import limit_blas_threads  # noqa: E402

limit_blas_threads()

# Flat names from before the subpackages: they resolve, but dir() lists only
# the subpackages so tab completion stays short.
_FLAT = {
    "geometry.shapes": ("Composite", "Ellipsoid", "HelicalRibbon", "Helix", "Params",
                        "RadialHarmonic", "Rod", "Sphere", "Surface", "rotation"),
    "geometry.assembly": ("Param", "array", "chain", "mirror", "ring"),
    "optimizer.core": ("OptimizationResult", "StokesOptimizer"),
    "optimizer.penalties": ("MaxExtension", "MinGap", "ParameterPenalty", "Penalty",
                            "Proximal", "Roughness", "Sobolev"),
    "optimizer.objectives": ("DELTA", "EPS", "Covariant", "contract", "covariant", "det",
                             "eigenvalues", "norm", "trace"),
    "solver.problem": ("ResistanceProblem",),
    "viz.physics": ("StokesFlow", "irreducible_parts", "plot_glyph"),
    "viz.interactive": ("interact",),
}
SUBPACKAGES = ("core", "geometry", "legacy", "optimizer", "solver", "viz")
_lazy_getattr, _lazy_dir, _PUBLIC = lazy(
    __name__, _FLAT, eager=("__version__",), submodules=SUBPACKAGES,
    hidden=[name for names in _FLAT.values() for name in names])


def __getattr__(name):
    module = _compat.old_module(name)      # galerkin_stokes.memory and friends
    if module is not None:
        return module
    return _lazy_getattr(name)


def __dir__():
    return _lazy_dir()


__all__ = ["__version__", *_PUBLIC]
