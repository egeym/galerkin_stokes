"""Earlier interfaces, kept working for existing scripts.

New code should use the shapes in galerkin_stokes.geometry (Rod, Surface,
Composite, ...) with solver.StokesObject and optimizer.StokesOptimizer.

* optimize_shape and ShapeOptimizationResult: the first, radial-focused
  optimizer. StokesOptimizer supersedes it.
* JaxGeometry: a JAX map with a flat parameter vector. shapes.Surface does
  the same with named parameters, plotting and meshing.
* SurfaceMapGeometry: a fixed NumPy surface map without parameters.
* harmonic_helix: Cartesian harmonics of the continuous circular helix;
  run it with python -m galerkin_stokes.legacy.harmonic_helix out.npz.
"""

from galerkin_stokes.geometry.base import SurfaceMapGeometry
from galerkin_stokes.geometry.jax_geometry import JaxGeometry
from galerkin_stokes.solver.problem import ShapeOptimizationResult, optimize_shape

__all__ = ["JaxGeometry", "ShapeOptimizationResult", "SurfaceMapGeometry", "optimize_shape"]
