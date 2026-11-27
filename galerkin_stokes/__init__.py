"""Galerkin Stokes resistance solver and shape optimizer.

Everything a typical script needs is importable from here:

    from galerkin_stokes import Rod, Composite, rotation, StokesObject
    from galerkin_stokes import StokesOptimizer, MinGap, covariant, contract, trace

    rod = Rod(length=4.0, radius=0.3)
    R = StokesObject(geometry=rod, response_L=6).solve()

The NumPy core (StokesObject, RadialHarmonicGeometry, affine tools) loads
on import. Names that need JAX (shapes, optimizer, invariants) load the
first time you use them, so the core works without JAX installed.

Modules:
    solver      StokesObject: assembly, solve, Jacobian, forward/adjoint_gradient
    shapes      Sphere, Ellipsoid, Rod, Helix, RadialHarmonic, Surface, Composite (JAX)
    optimizer   StokesOptimizer, penalties, automatic gauge detection (JAX)
    invariants  covariant objectives: contract, norm, trace, det, eigenvalues (JAX)
    problem     ResistanceProblem: quantities, symmetry checks, volume moments (JAX)
    multipart   block solve for Composite shapes, used by StokesObject (JAX)
    gauge       rotations, parity and relabelings acting on shape parameters (JAX)
    geometry    Geometry interface, RadialHarmonicGeometry, SurfaceMapGeometry
    affine      affine modes, AffineConfiguration, Kim-Karrila unpacking
    harmonics   real spherical harmonics and sphere quadrature
    legacy      earlier interfaces: optimize_shape, JaxGeometry, SurfaceMapGeometry
    kernels, memory  optional Numba kernels; memory probing for cache sizing
"""

import importlib

from .affine import AffineConfiguration, affine_modes, kim_karrila_tensors
from .geometry import Geometry, RadialHarmonicGeometry, SurfaceMapGeometry
from .harmonics import coordinate_products, harmonics, product_sphere_rule
from .kernels import njit
from .memory import FALLBACK_CACHE_BYTES, auto_cache_bytes, available_memory_bytes
from .solver import StokesObject

# Names that import JAX, loaded on first use.
_LAZY = {
    "shapes": ("Composite", "Ellipsoid", "Helix", "Params", "RadialHarmonic", "Rod",
               "Sphere", "Surface", "rotation"),
    "optimizer": ("MaxExtension", "MinGap", "OptimizationResult", "ParameterPenalty",
                  "Penalty", "Proximal", "Roughness", "StokesOptimizer"),
    "invariants": ("DELTA", "EPS", "Covariant", "contract", "covariant", "det",
                   "eigenvalues", "norm", "trace"),
    "problem": ("ResistanceProblem",),
    "visualize": ("StokesFlow", "irreducible_parts", "plot_glyph"),
    "assembly": ("Param", "array", "chain", "mirror", "ring"),
    "interactive": ("interact",),
}
_LAZY_NAMES = {name: module for module, names in _LAZY.items() for name in names}


def __getattr__(name):
    module = _LAZY_NAMES.get(name)
    if module is None:
        raise AttributeError(f"module 'galerkin_stokes' has no attribute {name!r}")
    try:
        value = getattr(importlib.import_module(f".{module}", __name__), name)
    except ImportError as error:
        raise ImportError(f"galerkin_stokes.{name} needs JAX: pip install jax") from error
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_NAMES))


__all__ = [
    "AffineConfiguration", "FALLBACK_CACHE_BYTES", "Geometry", "RadialHarmonicGeometry",
    "StokesObject", "SurfaceMapGeometry", "affine_modes", "auto_cache_bytes",
    "available_memory_bytes", "coordinate_products", "harmonics", "kim_karrila_tensors",
    "njit", "product_sphere_rule", *sorted(_LAZY_NAMES),
]
