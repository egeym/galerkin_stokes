"""Compatibility alias: this module was renamed to galerkin_stokes.problem.

The old optimize_shape interface lives on in galerkin_stokes.legacy.
"""

from .problem import *  # noqa: F401,F403
from .problem import (  # noqa: F401
    _sphere_coordinates, _surface_maps, kim_karrila_tensors_jax, optimize_shape,
    ShapeOptimizationResult)
