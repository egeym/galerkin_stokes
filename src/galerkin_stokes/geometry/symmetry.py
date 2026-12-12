"""Point symmetries of a shape: automatic detection, and the group interface.

detect_symmetry(surface, params) finds the rotation axes (and some mirror
planes) under which a Surface's map is equivariant,

    x(g d) = g x(d) + b      for every direction d,

with g a proper or improper orthogonal matrix and b a fixed vector (so the
symmetry element may sit about any point, not only the origin). This is the
property the Galerkin solver needs: with it the operator commutes with g
and splits into the group's irreducible representations. A surface can be
symmetric as a point set while its map is not equivariant (for example a
parameterization whose poles are off the symmetry axis); such symmetries are
not reported.

Candidate axes are the principal axes of the surface's second moment, which
contain every rotation axis of order 2 and every axis of order 3 or more
whose moment is non-degenerate. Shapes with isotropic second moments (cubic
or icosahedral groups, a sphere) have no distinguished axes; the report says
so, and the search then only tests the coordinate axes.

SymmetryGroup is the interface a future solver path will use to exploit a
detected group (charge classes of the density basis, a group-invariant
target rule and its fundamental domain). No concrete group is implemented
yet.
"""

import abc
import math
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from galerkin_stokes.core.harmonics import product_sphere_rule


class SymmetryGroup(abc.ABC):
    """A finite point group acting on a shape. Interface only, for now.

    Elements act on parameter directions and on space by the same
    orthogonal matrices, about a fixed point center. Implementations (cyclic
    C_N, dihedral D_N, ..., and SO(2) as the axisymmetric limit) will
    provide what the solver needs to block-diagonalize the Galerkin system.
    """

    @property
    @abc.abstractmethod
    def order(self):
        """Number of elements (math.inf for a continuous group)."""

    @property
    @abc.abstractmethod
    def center(self):
        """A fixed point of every element, shape (3,)."""

    @abc.abstractmethod
    def elements(self):
        """The group's orthogonal matrices, shape (order, 3, 3)."""

    @abc.abstractmethod
    def irreps(self):
        """Labels of the irreducible representations."""

    @abc.abstractmethod
    def characters(self):
        """Character table, shape (len(irreps()), order)."""

    @abc.abstractmethod
    def mode_classes(self, modes):
        """Change of basis of the vector density (Y_lm e_s for modes x 3) that
        sorts it by irrep: a list of (irrep, basis matrix) blocks."""

    @abc.abstractmethod
    def invariant_rule(self, order):
        """A target rule invariant under the group, as (directions, weights,
        representatives) with representatives indexing one point per orbit."""

    def contains(self, matrix, tolerance=1e-10):
        """True when matrix is one of the group's elements."""
        return bool(np.any(np.all(np.abs(self.elements() - matrix) < tolerance, axis=(1, 2))))


def rotation(axis, angle):
    """Rotation by angle about the unit vector axis (Rodrigues)."""
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def reflection(normal):
    """Reflection through the plane with the given normal."""
    normal = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    return np.eye(3) - 2 * np.outer(normal, normal)


@dataclass
class RotationAxis:
    """An N-fold axis (order math.inf: axisymmetric) through center."""
    axis: np.ndarray
    order: float
    center: np.ndarray
    residual: float

    def label(self):
        return "axisymmetric" if self.order == math.inf else f"C{int(self.order)}"


@dataclass
class SymmetryReport:
    """What detect_symmetry found. print() it for a summary."""
    axes: list = field(default_factory=list)
    mirrors: list = field(default_factory=list)       # plane normals
    inversion: bool = False
    isotropic_moments: bool = False
    tolerance: float = 0.0

    @property
    def symmetric(self):
        return bool(self.axes or self.mirrors or self.inversion)

    @property
    def chiral(self):
        """False when a mirror or the inversion was found. True only means
        none of the improper elements tested is a symmetry."""
        return not (self.mirrors or self.inversion)

    @property
    def principal(self):
        """The highest-order rotation axis found, or None."""
        return max(self.axes, key=lambda a: a.order, default=None)

    def group(self):
        """The detected group as a SymmetryGroup. Not implemented yet."""
        raise NotImplementedError("Symmetry groups are not implemented yet; "
                                  "the report lists the elements found.")

    def __str__(self):
        if not self.symmetric:
            text = "no symmetry found"
        else:
            parts = [f"{a.label()} about axis ({', '.join(f'{c:+.3f}' for c in a.axis)})"
                     for a in sorted(self.axes, key=lambda a: -a.order)]
            parts += [f"mirror normal to ({', '.join(f'{c:+.3f}' for c in n)})"
                      for n in self.mirrors]
            if self.inversion:
                parts.append("inversion")
            text = "; ".join(parts)
        if self.isotropic_moments:
            text += " (isotropic second moments: only coordinate axes were tested)"
        return text


def detect_symmetry(surface, params=None, *, max_order=12, samples=200, tolerance=1e-8,
                    seed=0):
    """Rotation axes of order 2..max_order (or continuous), mirrors through
    planes normal to the candidate axes, and inversion, under which the
    surface map is equivariant to within tolerance (relative to its size)."""
    fn = getattr(surface, "_flat_fn", None)
    if not callable(fn) or getattr(surface, "is_composite", False):
        raise TypeError("detect_symmetry needs a single Surface, not "
                        f"{type(surface).__name__}.")
    params = jnp.asarray(surface.parameters(params), dtype=float)

    def points(directions):
        return np.asarray(fn(jnp.asarray(directions), params))

    # Second moment over the parameter sphere, an invariant of every symmetry.
    order = max(16, 2 * int(getattr(surface, "degree", 4)) + 4)
    nodes, weights = product_sphere_rule(order)
    x = points(nodes)
    mean = weights @ x / weights.sum()
    moment = (weights[:, None] * (x - mean)).T @ (x - mean)
    values, vectors = np.linalg.eigh(moment)
    size = float(np.sqrt(max(values.sum(), 1e-300)))
    isotropic = bool(values[-1] - values[0] < 1e-6 * values[-1])
    candidates = np.eye(3) if isotropic else vectors.T

    rng = np.random.default_rng(seed)
    d = rng.standard_normal((samples, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    x = points(d)

    def residual(g):
        difference = points(d @ g.T) - x @ g.T                  # x(g d) - g x(d) = b
        offset = difference.mean(axis=0)
        return float(np.abs(difference - offset).max() / size), offset

    report = SymmetryReport(isotropic_moments=isotropic, tolerance=tolerance)
    for axis in candidates:
        axis = axis / np.linalg.norm(axis)
        axis = axis * (1 if axis[np.argmax(np.abs(axis))] > 0 else -1)
        found, worst = None, 0.0
        for n in range(max_order, 1, -1):
            error, offset = residual(rotation(axis, 2 * math.pi / n))
            if error < tolerance:
                found, worst = n, error
                break
        if found is not None:
            # Two incommensurate angles: continuous symmetry about the axis.
            errors = [residual(rotation(axis, angle))[0] for angle in (1.0, math.sqrt(2))]
            if max(errors) < tolerance:
                found, worst = math.inf, max(errors)
            g = rotation(axis, 2 * math.pi / found if found != math.inf else 1.0)
            # The fixed point solves (I - g) c = b on the plane normal to the axis.
            b = residual(g)[1]
            center = np.linalg.lstsq(np.eye(3) - g, b, rcond=None)[0]
            center = center + (mean - center) @ axis * axis         # nearest to the mean
            report.axes.append(RotationAxis(axis, found, center, worst))
        error, _ = residual(reflection(axis))
        if error < tolerance:
            report.mirrors.append(axis)
    report.inversion = residual(-np.eye(3))[0] < tolerance
    return report
