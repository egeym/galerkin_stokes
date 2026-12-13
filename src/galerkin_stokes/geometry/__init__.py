"""Surfaces: the Geometry interface (NumPy), and the JAX shapes, assemblies and gauge maps.

    base          Geometry, RadialHarmonicGeometry
    shapes        Sphere, Ellipsoid, Rod, Helix, HelicalRibbon, TwistedRibbon, RadialHarmonic, Surface,
                  Composite (JAX)
    assembly      Param and the ring, array, chain, mirror patterns (JAX)
    gauge         rotations, parity and relabelings acting on shape parameters (JAX)
    symmetry      detect_symmetry, SymmetryReport, and the SymmetryGroup interface
"""

from typing import TYPE_CHECKING

from galerkin_stokes._lazy import lazy
from galerkin_stokes.geometry.base import Geometry, RadialHarmonicGeometry

if TYPE_CHECKING:   # static imports so editors see the names and their docstrings
    from galerkin_stokes.geometry import assembly, base, gauge, shapes, symmetry
    from galerkin_stokes.geometry.assembly import Param, array, chain, mirror, ring
    from galerkin_stokes.geometry.shapes import (Composite, Ellipsoid, HelicalRibbon, Helix,
                                                 Params, RadialHarmonic, Rod, Sphere,
                                                 Surface, TwistedRibbon, rotation)
    from galerkin_stokes.geometry.symmetry import (SymmetryGroup, SymmetryReport,
                                                   detect_symmetry)

_EAGER = ["Geometry", "RadialHarmonicGeometry"]
__getattr__, __dir__, _LAZY_NAMES = lazy(__name__, {
    "shapes": ("Composite", "Ellipsoid", "HelicalRibbon", "Helix", "Params", "RadialHarmonic",
               "Rod", "Sphere", "Surface", "TwistedRibbon", "rotation"),
    "assembly": ("Param", "array", "chain", "mirror", "ring"),
    "symmetry": ("SymmetryGroup", "SymmetryReport", "detect_symmetry"),
}, _EAGER, submodules=("assembly", "base", "gauge", "shapes", "symmetry"))
__all__ = _EAGER + _LAZY_NAMES
