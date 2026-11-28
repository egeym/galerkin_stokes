"""NumPy core: spherical harmonics and quadrature, affine modes, optional Numba kernels,
memory probing for cache sizing."""

from galerkin_stokes.core.affine import AffineConfiguration, affine_modes, kim_karrila_tensors
from galerkin_stokes.core.harmonics import coordinate_products, harmonics, product_sphere_rule
from galerkin_stokes.core.kernels import njit
from galerkin_stokes.core.memory import (FALLBACK_CACHE_BYTES, auto_cache_bytes,
                                         available_memory_bytes)

__all__ = ["AffineConfiguration", "FALLBACK_CACHE_BYTES", "affine_modes", "auto_cache_bytes",
           "available_memory_bytes", "coordinate_products", "harmonics",
           "kim_karrila_tensors", "njit", "product_sphere_rule"]
