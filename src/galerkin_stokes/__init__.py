"""Galerkin Stokes resistance solver and shape optimizer.

Everything a typical script needs is importable from here:

    from galerkin_stokes import Rod, Composite, rotation, StokesObject
    from galerkin_stokes import StokesOptimizer, MinGap, covariant, contract, trace

    rod = Rod(length=4.0, radius=0.3)
    R = StokesObject(geometry=rod, response_L=6).solve()

The NumPy core (StokesObject, RadialHarmonicGeometry, affine tools) loads
on import. Names that need JAX (shapes, optimizer, invariants) or
matplotlib (plots) load the first time you use them, so the core works
without them installed.

Subpackages:
    core          spherical harmonics and quadrature, affine modes, Numba kernels, memory
    geometry      Geometry interface; Sphere, Rod, Helix, ..., Composite, Param, patterns
    solver        StokesObject; multipart block solve; ResistanceProblem
    optimization  StokesOptimizer, penalties; covariant objectives
    viz           show/compare/sweep, interact, traction/flow/resistance plots
    legacy        earlier interfaces: optimize_shape, JaxGeometry, harmonic_helix

Module paths from before the subpackages (galerkin_stokes.shapes,
galerkin_stokes.optimizer, ...) still import; see _compat.py.
"""

from galerkin_stokes import _compat
from galerkin_stokes._lazy import lazy
from galerkin_stokes._version import __version__
from galerkin_stokes.core import (FALLBACK_CACHE_BYTES, AffineConfiguration, affine_modes,
                                  auto_cache_bytes, available_memory_bytes,
                                  coordinate_products, harmonics, kim_karrila_tensors, njit,
                                  product_sphere_rule)
from galerkin_stokes.geometry import Geometry, RadialHarmonicGeometry, SurfaceMapGeometry
from galerkin_stokes.solver import StokesObject

_compat.install()

_EAGER = [
    "AffineConfiguration", "FALLBACK_CACHE_BYTES", "Geometry", "RadialHarmonicGeometry",
    "StokesObject", "SurfaceMapGeometry", "affine_modes", "auto_cache_bytes",
    "available_memory_bytes", "coordinate_products", "harmonics", "kim_karrila_tensors",
    "njit", "product_sphere_rule",
]
_lazy_getattr, _lazy_dir, _LAZY_NAMES = lazy(__name__, {
    "geometry.shapes": ("Composite", "Ellipsoid", "HelicalRibbon", "Helix", "Params",
                        "RadialHarmonic", "Rod", "Sphere", "Surface", "rotation"),
    "geometry.assembly": ("Param", "array", "chain", "mirror", "ring"),
    "optimization.optimizer": ("MaxExtension", "MinGap", "OptimizationResult",
                               "ParameterPenalty", "Penalty", "Proximal", "Roughness",
                               "StokesOptimizer"),
    "optimization.invariants": ("DELTA", "EPS", "Covariant", "contract", "covariant", "det",
                                "eigenvalues", "norm", "trace"),
    "solver.problem": ("ResistanceProblem",),
    "viz.physics": ("StokesFlow", "irreducible_parts", "plot_glyph"),
    "viz.interactive": ("interact",),
}, _EAGER)


def __getattr__(name):
    module = _compat.old_module(name)      # galerkin_stokes.memory and friends
    if module is not None:
        return module
    return _lazy_getattr(name)


def __dir__():
    return _lazy_dir()


__all__ = ["__version__", *_EAGER, *_LAZY_NAMES]
