"""Surfaces: the Geometry interface (NumPy), and the JAX shapes, assemblies and gauge maps.

    base          Geometry, RadialHarmonicGeometry, SurfaceMapGeometry
    shapes        Sphere, Ellipsoid, Rod, Helix, HelicalRibbon, TwistedRibbon, RadialHarmonic, Surface,
                  Composite (JAX)
    assembly      Param and the ring, array, chain, mirror patterns (JAX)
    gauge         rotations, parity and relabelings acting on shape parameters (JAX)
    jax_geometry  JaxGeometry, the earlier flat-vector JAX map (JAX)
    symmetry      detect_symmetry, SymmetryReport, and the SymmetryGroup interface
"""

from typing import TYPE_CHECKING

from galerkin_stokes._lazy import lazy
from galerkin_stokes.geometry.base import Geometry, RadialHarmonicGeometry, SurfaceMapGeometry

if TYPE_CHECKING:   # static imports so editors see the names and their docstrings
    from galerkin_stokes.geometry import assembly, base, gauge, jax_geometry, shapes, symmetry
    from galerkin_stokes.geometry.assembly import Param, array, chain, mirror, ring
    from galerkin_stokes.geometry.jax_geometry import JaxGeometry
    from galerkin_stokes.geometry.shapes import (Composite, Ellipsoid, HelicalRibbon, Helix,
                                                 Params, RadialHarmonic, Rod, Sphere,
                                                 Surface, TwistedRibbon, rotation)
    from galerkin_stokes.geometry.symmetry import (SymmetryGroup, SymmetryReport,
                                                   detect_symmetry)

_EAGER = ["Geometry", "RadialHarmonicGeometry", "SurfaceMapGeometry"]
__getattr__, __dir__, _LAZY_NAMES = lazy(__name__, {
    "shapes": ("Composite", "Ellipsoid", "HelicalRibbon", "Helix", "Params", "RadialHarmonic",
               "Rod", "Sphere", "Surface", "TwistedRibbon", "rotation"),
    "assembly": ("Param", "array", "chain", "mirror", "ring"),
    "jax_geometry": ("JaxGeometry",),
    "symmetry": ("SymmetryGroup", "SymmetryReport", "detect_symmetry"),
}, _EAGER, submodules=("assembly", "base", "gauge", "jax_geometry", "shapes", "symmetry"))
__all__ = _EAGER + _LAZY_NAMES
