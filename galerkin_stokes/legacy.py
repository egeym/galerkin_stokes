"""Earlier interfaces, kept working for existing scripts.

New code should use the shapes (Rod, Surface, Composite, ...) with
StokesObject and StokesOptimizer, all importable from galerkin_stokes.

* optimize_shape and ShapeOptimizationResult: the first, radial-focused
  optimizer. StokesOptimizer supersedes it.
* JaxGeometry: a JAX map with a flat parameter vector. shapes.Surface does
  the same with named parameters, plotting and meshing.
* SurfaceMapGeometry: a fixed NumPy surface map without parameters.
"""

from .geometry import SurfaceMapGeometry
from .jax_geometry import JaxGeometry
from .problem import ShapeOptimizationResult, optimize_shape

__all__ = ["JaxGeometry", "ShapeOptimizationResult", "SurfaceMapGeometry", "optimize_shape"]
