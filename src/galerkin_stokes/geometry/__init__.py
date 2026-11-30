"""Surfaces: the Geometry interface (NumPy), and the JAX shapes, assemblies and gauge maps.

    base          Geometry, RadialHarmonicGeometry, SurfaceMapGeometry
    shapes        Sphere, Ellipsoid, Rod, Helix, HelicalRibbon, RadialHarmonic, Surface,
                  Composite (JAX)
    assembly      Param and the ring, array, chain, mirror patterns (JAX)
    gauge         rotations, parity and relabelings acting on shape parameters (JAX)
    jax_geometry  JaxGeometry, the earlier flat-vector JAX map (JAX)
"""

from galerkin_stokes._lazy import lazy
from galerkin_stokes.geometry.base import Geometry, RadialHarmonicGeometry, SurfaceMapGeometry

_EAGER = ["Geometry", "RadialHarmonicGeometry", "SurfaceMapGeometry"]
__getattr__, __dir__, _LAZY_NAMES = lazy(__name__, {
    "shapes": ("Composite", "Ellipsoid", "HelicalRibbon", "Helix", "Params", "RadialHarmonic",
               "Rod", "Sphere", "Surface", "rotation"),
    "assembly": ("Param", "array", "chain", "mirror", "ring"),
    "jax_geometry": ("JaxGeometry",),
}, _EAGER)
__all__ = _EAGER + _LAZY_NAMES
