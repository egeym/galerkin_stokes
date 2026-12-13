"""Building bodies like CSG: placed shapes, assemblies, patterns and shared parameters.

An assembly is a rigid body made of disjoint parts. Parts are not merged
into one surface: each keeps its own surface and density, and the solver
couples them hydrodynamically. Overlapping parts are an error, which
check() and show() report.

    from galerkin_stokes.geometry import Rod, Param, ring, rotation

    tilt = Param("tilt", 0.6)                     # one optimizable parameter
    arm = Rod(2.0, 0.3)
    body = Rod(3.0, 0.3) + arm.rotated("x", tilt).moved([0.8, 0, 2.5])
    body = body + arm.rotated("x", -tilt).moved([-0.8, 0, -2.5])   # tilt is shared
    print(body)                                   # tree of parts and parameters

    wheel = ring(Rod(1.0, 0.2), 6, radius=Param("r", 1.5))
    body.show(); wheel.sweep("r", [1.0, 1.5, 2.0])

Placement arguments are numbers, arrays, Params or arithmetic of Params
(Param("L", 3) / 2, [0, 0, gap + 1.0]). A Param named in its constructor is
one top-level parameter wherever it is used. An unnamed Param, Param(0.6),
gets the name of its first use, such as part1.angle. Plain numbers are
constants and are not optimized.
"""

import itertools

import jax.numpy as jnp
import numpy as np

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
_PLANES = {"yz": "x", "xz": "y", "zx": "y", "xy": "z"}
_uids = itertools.count()


# ---------------------------------------------------------------- expressions


class Expr:
    """A value computed from Params when the body is evaluated.

    Arithmetic with numbers, arrays and other expressions builds new
    expressions. Indexing picks a component.
    """

    __array_ufunc__ = None   # make NumPy defer to the reflected operators below

    def __init__(self, fn, params, text="expr"):
        self._fn = fn
        self.params = tuple(params)
        self.text = text

    def value(self, context):
        return self._fn(context)

    def _binary(self, other, op, symbol, reverse=False):
        params = _merge(self.params, params_of(other))
        left, right = (other, self) if reverse else (self, other)
        return Expr(lambda c: op(evaluate(left, c), evaluate(right, c)), params,
                    f"({_text(left)} {symbol} {_text(right)})")

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b, "+")

    def __radd__(self, other):
        return self._binary(other, lambda a, b: a + b, "+", True)

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b, "-")

    def __rsub__(self, other):
        return self._binary(other, lambda a, b: a - b, "-", True)

    def __mul__(self, other):
        return self._binary(other, lambda a, b: a * b, "*")

    def __rmul__(self, other):
        return self._binary(other, lambda a, b: a * b, "*", True)

    def __truediv__(self, other):
        return self._binary(other, lambda a, b: a / b, "/")

    def __rtruediv__(self, other):
        return self._binary(other, lambda a, b: a / b, "/", True)

    def __neg__(self):
        return Expr(lambda c: -evaluate(self, c), self.params, f"-{_text(self)}")

    def __getitem__(self, index):
        return Expr(lambda c: evaluate(self, c)[index], self.params, f"{_text(self)}[{index}]")

    def __repr__(self):
        return self.text


class Param(Expr):
    """An optimizable placement (or shape) parameter.

    Param("tilt", 0.6) is a named parameter: every use of this object is
    the same parameter, called tilt. Param(0.6) is unnamed and takes the
    name of its first use, such as part1.angle. Vector values work too:
    Param("offset", [0, 0, 2.5]). Shape constructors accept Params:
    Rod(Param("L", 3.0), 0.3) used in several parts shares one length.
    """

    def __init__(self, name_or_value, value=None):
        if value is None and not isinstance(name_or_value, str):
            name, value = None, name_or_value
        else:
            name = name_or_value
        if name is not None and ("." in name or not name):
            raise ValueError(f"A Param name must be non-empty without dots, got {name!r}.")
        self.name = name
        self.init = np.asarray(value, dtype=float)
        self.uid = next(_uids)
        super().__init__(lambda c: c.param(self), (self,), name or "Param")

    def __float__(self):
        return float(self.init)

    def __hash__(self):
        return hash(self.uid)

    def __eq__(self, other):
        return self is other

    def __repr__(self):
        return f"Param({self.name!r}, {self.init.tolist()})" if self.name else \
            f"Param({self.init.tolist()})"


def _text(x):
    return x.text if isinstance(x, Expr) else np.array2string(np.asarray(x), precision=3) \
        if np.ndim(x) else f"{float(x):g}"


def _merge(a, b):
    seen, out = set(), []
    for p in tuple(a) + tuple(b):
        if p.uid not in seen:
            seen.add(p.uid)
            out.append(p)
    return tuple(out)


def params_of(value):
    """Every Param inside a value (an Expr, or a list mixing numbers and Exprs)."""
    if isinstance(value, Expr):
        return value.params
    if isinstance(value, (list, tuple)):
        out = ()
        for item in value:
            out = _merge(out, params_of(item))
        return out
    return ()


def evaluate(value, context):
    """The value of an Expr, number, array or list of them, as a JAX array."""
    if isinstance(value, Expr):
        return jnp.asarray(value.value(context), dtype=float)
    if isinstance(value, (list, tuple)) and any(isinstance(v, Expr) or isinstance(v, (list, tuple))
                                                for v in value):
        return jnp.stack([evaluate(v, context) for v in value])
    return jnp.asarray(value, dtype=float)


def constant_value(value):
    """Evaluate with every Param at its initial value (for previews and checks)."""
    class _Initial:
        def param(self, p):
            return jnp.asarray(p.init)

        def extent(self, uid, axis, side, count):
            raise ValueError("Extents need the assembled body.")

    return evaluate(value, _Initial())


def axis_vector(axis):
    """"x", "y", "z", "-z" or a 3-vector (possibly with Params) to a direction value."""
    if isinstance(axis, str):
        sign = -1.0 if axis.startswith("-") else 1.0
        key = axis.lstrip("+-")
        if key not in _AXES:
            raise ValueError(f'An axis is "x", "y", "z" or a 3-vector, got {axis!r}.')
        return sign * np.array(_AXES[key])
    if isinstance(axis, Expr) or any(isinstance(a, Expr) for a in np.ravel(np.asarray(
            axis, dtype=object))):
        return axis
    vector = np.asarray(axis, dtype=float)
    if vector.shape != (3,) or not np.linalg.norm(vector):
        raise ValueError("An axis must be a nonzero 3-vector.")
    return vector / np.linalg.norm(vector)


def plane_normal(plane):
    if isinstance(plane, str):
        if plane not in _PLANES:
            raise ValueError(f'A plane is "xy", "xz", "yz" or a normal vector, got {plane!r}.')
        return np.array(_AXES[_PLANES[plane]])
    return axis_vector(plane)


# ---------------------------------------------------------------- operations on parts


class Op:
    """One placement step: rotate, move or mirror."""

    def __init__(self, kind, role, note=None, **args):
        self.kind, self.role, self.args, self.note = kind, role, args, note

    @property
    def params(self):
        return params_of(list(self.args.values()))

    def apply(self, matrix, shift, context):
        """Compose this step after (matrix, shift)."""
        from galerkin_stokes.geometry.shapes import rotation

        if self.kind == "rotate":
            axis = evaluate(self.args["axis"], context)
            step = rotation(axis, evaluate(self.args["angle"], context))
            return step @ matrix, step @ shift
        if self.kind == "move":
            return matrix, shift + evaluate(self.args["offset"], context)
        if self.kind == "mirror":
            normal = evaluate(self.args["normal"], context)
            normal = normal / jnp.linalg.norm(normal)
            step = jnp.eye(3) - 2 * jnp.outer(normal, normal)
            return step @ matrix, step @ shift
        raise ValueError(self.kind)

    def describe(self, paths):
        if self.note:
            return self.note

        def show(value):
            if isinstance(value, Param):
                return paths.get(value.uid, value.name or "Param")
            if isinstance(value, Expr):
                text = value.text
                for p in value.params:
                    text = text.replace(p.name or "Param", paths.get(p.uid, p.name or "Param"))
                return text
            if isinstance(value, (list, tuple)):
                return "[" + ", ".join(show(v) for v in value) + "]"
            return _text(value)

        if self.kind == "rotate":
            return f"rotated by {show(self.args['angle'])} about {show(self.args['axis'])}"
        if self.kind == "move":
            return f"moved by {show(self.args['offset'])}"
        if self.kind == "mirror":
            return (f"mirrored across the plane with normal {show(self.args['normal'])} "
                    "(opposite chirality)")
        return self.kind


class Entry:
    """A part of an assembly: a surface, its placement steps and its name."""

    def __init__(self, surface, ops=(), name=None, auto=True, uid=None, parity=0):
        self.surface = surface
        self.ops = list(ops)
        self.name = name
        self.auto = auto
        self.uid = next(_uids) if uid is None else uid
        self.parity = parity

    def with_ops(self, ops, parity=0):
        return Entry(self.surface, self.ops + list(ops), self.name, self.auto, self.uid,
                     (self.parity + parity) % 2)

    def renamed(self, name, auto):
        return Entry(self.surface, self.ops, name, auto, self.uid, self.parity)


def extent(entry, axis, side):
    """Expr for the low or high edge of a part along axis, with its placement so far."""
    count = len(entry.ops)
    return Expr(lambda c: c.extent(entry.uid, axis, side, count), (), f"{side} edge")


# ---------------------------------------------------------------- patterns


def _as_composite(shape):
    from galerkin_stokes.geometry.shapes import Composite

    return shape if getattr(shape, "is_composite", False) else Composite([shape])


def ring(shape, n, radius, *, axis="z", phase=0.0):
    """n copies around a circle of radius about axis, each turned to face outward.

    radius and phase can be Params; a Param radius is one shared parameter.
    Copy k is moved out along the first perpendicular direction and then
    rotated by phase + 2 pi k / n about axis.
    """
    from galerkin_stokes.geometry.shapes import Composite

    if n < 1:
        raise ValueError("A ring needs at least one copy.")
    direction = np.asarray(axis_vector(axis), dtype=float)
    out = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
    out /= np.linalg.norm(out)
    copies = [shape.moved(radius * out).rotated(direction, phase + 2 * np.pi * k / n)
              for k in range(n)]
    return Composite(copies)


def array(shape, n, spacing, *, axis="x"):
    """n copies spaced along axis, centered on the origin. spacing can be a Param."""
    from galerkin_stokes.geometry.shapes import Composite

    if n < 1:
        raise ValueError("An array needs at least one copy.")
    direction = np.asarray(axis_vector(axis), dtype=float)
    return Composite([shape.moved((k - (n - 1) / 2) * spacing * direction) for k in range(n)])


def chain(shapes, gap=0.0, *, axis="z"):
    """Shapes end to end along axis with gap between neighbors, centered on the origin.

    Edges follow the shapes' own parameters, so lengthening one part keeps
    the gaps. gap can be a Param. Each shape is used with its current
    orientation; rotate it first to change which way it points.
    """
    from galerkin_stokes.geometry.shapes import Composite

    shapes = list(shapes)
    if not shapes:
        raise ValueError("A chain needs at least one shape.")
    direction = np.asarray(axis_vector(axis), dtype=float)
    parts = [_as_composite(s) for s in shapes]
    for part in parts:
        if len(part._entries) != 1:
            raise ValueError("chain() links single shapes; use + for assemblies.")
    entries = [part._entries[0] for part in parts]
    lows = [extent(e, direction, "low") for e in entries]
    highs = [extent(e, direction, "high") for e in entries]
    count = len(entries)
    total = sum((h - lo for h, lo in zip(highs, lows)), start=0.0) + (count - 1) * gap
    gap_text = gap.name if isinstance(gap, Param) and gap.name else _text(gap) \
        if not isinstance(gap, Expr) else gap.text
    placed, start = [], -total / 2
    for k, part in enumerate(parts):
        note = f"chained: link {k + 1} of {count} along {_text(direction)}, gap = {gap_text}"
        placed.append(part._derive([Op("move", "offset", note=note,
                                       offset=(start - lows[k]) * direction)]))
        start = start + (highs[k] - lows[k]) + gap
    return Composite(placed)


def mirror(shape, plane="xy"):
    """The shape together with its mirror image across a plane through the origin.

    plane is "xy", "xz", "yz" or a normal vector. The image has the opposite
    chirality, so a mirror-symmetric pair has no net chirality.
    """
    return shape + shape.mirrored(plane)


__all__ = ["Param", "Expr", "ring", "array", "chain", "mirror"]
