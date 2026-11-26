"""Stokes single-layer Galerkin resistance solver on sphere-parameterized surfaces.

Modules:
    solver      StokesObject, the geometry-agnostic Galerkin solver
    geometry    Geometry interface, RadialHarmonicGeometry, SurfaceMapGeometry
    harmonics   real spherical harmonics and sphere quadrature
    affine      affine modes, AffineConfiguration, Kim-Karrila unpacking
    kernels     optional Numba kernels
    memory      free-memory probing for automatic cache sizing
    jax_geometry  JaxGeometry (imports JAX; not loaded by this package)
    optimize    optimize_shape, ResistanceProblem: fixed-volume optimization of
                Kim-Karrila functionals (imports JAX; not loaded by this package)
    invariants  covariant objectives: contract, norm, trace, det, eigenvalues (JAX)
    shapes      Sphere, Ellipsoid, Rod, Helix, RadialHarmonic, Surface, Composite
                with named parameters, plot, mesh and STL export (JAX)
    optimizer   StokesOptimizer: gauge-aware optimization of any shape, with
                penalties and resolution checks (JAX)
    multipart   block solve for Composite shapes, used by StokesObject (JAX)
    gauge       rotations, parity and relabelings acting on shape parameters (JAX)
"""

from .affine import AffineConfiguration, affine_modes, kim_karrila_tensors
from .geometry import Geometry, RadialHarmonicGeometry, SurfaceMapGeometry
from .harmonics import coordinate_products, harmonics, product_sphere_rule
from .kernels import njit
from .memory import FALLBACK_CACHE_BYTES, auto_cache_bytes, available_memory_bytes
from .solver import StokesObject

__all__ = [
    "AffineConfiguration", "FALLBACK_CACHE_BYTES", "Geometry", "RadialHarmonicGeometry",
    "StokesObject", "SurfaceMapGeometry", "affine_modes", "auto_cache_bytes",
    "available_memory_bytes", "coordinate_products", "harmonics", "kim_karrila_tensors",
    "njit", "product_sphere_rule",
]
