"""User-facing smooth shapes with named parameters, built on JAX.

A shape is a smooth map from unit directions on S^2 to points on a closed
surface. Its parameters are named, may be nested, and may be scalars or
vectors:

    rod = Rod(length=4.0, radius=0.3)
    rod.params                  # Params(length=4.0, radius=0.3)
    StokesObject(geometry=rod, response_L=6).solve({"length": 5.0})

Primitives are Sphere, Ellipsoid, Rod, Helix, HelicalRibbon, TwistedRibbon and
RadialHarmonic. Surface
wraps your own map fn(directions, p), where p is a Params with attribute
access (p.length). Each primitive is a Geometry, so StokesObject solves it
directly, with the shape Jacobian from JAX. Composite places several
parts rigidly, with placements that may depend on parameters; the
multi-part solver comes in a later phase.

Every shape has plot(params), mesh(params) and save_stl(path, params).
Parameters can be fixed with fix("radius") or fix("rod1.radius"), which
removes them from the solver's (and optimizer's) parameter vector.

Every primitive map is analytic in the direction, including the rod and
helix end caps, so the Galerkin solve converges spectrally. The Rod
profile is rho**2 / radius**2 + (2 z / length)**(2 m) = 1, which is
written as rho = radius * sqrt(sum_{k<m} u**(2k)) * sin(polar) with
u = cos(polar). m is chosen so the end caps have length comparable to the
radius.

Importing this module imports JAX and enables 64-bit floats.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

from galerkin_stokes.geometry.base import Geometry
from galerkin_stokes.core.harmonics import harmonics
from galerkin_stokes.core.jax_config import configure

jax.config.update("jax_enable_x64", True)
configure()      # also turns on the persistent compilation cache (see core.jax_config)

# Default quadrature grows as 2 * degree + 4. Long, thin shapes need more
# resolution than this cap gives; pass quadrature_order and response_L to
# StokesObject and check convergence by raising both.
MAX_DEGREE_HINT = 12


# ---------------------------------------------------------------- parameters


@jax.tree_util.register_pytree_node_class
class Params(dict):
    """A dict of named parameters with attribute access, usable as a JAX pytree.

    Values are floats, arrays or nested Params.
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"No parameter {name!r}. Parameters are {sorted(self)}.") \
                from None

    def tree_flatten(self):
        keys = sorted(self)
        return [self[k] for k in keys], keys

    @classmethod
    def tree_unflatten(cls, keys, values):
        return cls(zip(keys, values))

    def __repr__(self):
        items = ", ".join(f"{k}={_format(v)}" for k, v in sorted(self.items()))
        return f"Params({items})"


def _format(value):
    if isinstance(value, Params):
        return repr(value)
    array = np.asarray(value)
    return f"{float(array):.6g}" if array.ndim == 0 else np.array2string(array, precision=4)


def _as_params(values):
    """Convert a nested dict to Params of float arrays."""
    out = Params()
    for key, value in values.items():
        if "." in key:
            raise ValueError(f"Parameter names cannot contain '.', got {key!r}.")
        out[key] = _as_params(value) if isinstance(value, dict) else jnp.asarray(
            value, dtype=float)
    return out


def _leaves(params, prefix=""):
    """Yield (dotted path, value) for every leaf, in sorted order."""
    for key in sorted(params):
        value = params[key]
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from _leaves(value, path + ".")
        else:
            yield path, value


def _set(params, path, value):
    keys = path.split(".")
    node = params
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value


def _get(params, path):
    node = params
    for key in path.split("."):
        node = node[key]
    return node


def _copy(params):
    return Params({k: _copy(v) if isinstance(v, dict) else v for k, v in params.items()})


def _extract_links(params, prefix=""):
    """Replace Params in shape constructor values by their initial values.

    Returns (plain values, {dotted path: Param}). In an assembly, every
    part that links the same Param shares one parameter.
    """
    from galerkin_stokes.geometry.assembly import Expr, Param

    plain, links = {}, {}
    for key, value in dict(params).items():
        path = f"{prefix}{key}"
        if isinstance(value, Param):
            links[path] = value
            plain[key] = value.init
        elif isinstance(value, Expr):
            raise TypeError(f"{path}: shape parameters take a Param, not an expression.")
        elif isinstance(value, dict):
            plain[key], inner = _extract_links(value, path + ".")
            links.update(inner)
        else:
            plain[key] = value
    return plain, links


# ---------------------------------------------------------------- base class


class Shape:
    """Named parameters, free/fixed bookkeeping, meshing and plotting."""

    def __init__(self, params, name=None):
        params, links = _extract_links(params)
        if links:
            self.links = links
        self.defaults = _as_params(params)
        self.name = name or type(self).__name__
        self.fixed = frozenset()
        self._layout()

    def _layout(self):
        self.free = [(path, np.shape(value)) for path, value in _leaves(self.defaults)
                     if path not in self.fixed]
        self.parameter_count = int(sum(math.prod(shape) for _, shape in self.free))

    @property
    def params(self):
        """The default parameters, as Params."""
        return _copy(self.defaults)

    @property
    def free_names(self):
        """One dotted name per entry of the flat parameter vector."""
        names = []
        for path, shape in self.free:
            size = math.prod(shape)
            names += [path] if shape == () else [f"{path}[{i}]" for i in range(size)]
        return names

    def fix(self, *paths, **values):
        """Return a copy with these parameters fixed, optionally at new values.

        shape.fix("radius") keeps the default; shape.fix(radius=0.2) sets it.
        Nested names use dots: composite.fix("rod1.radius").
        """
        shape = self._clone()
        for path in paths + tuple(values):
            _get(shape.defaults, path)  # raises KeyError for unknown names
        for path, value in values.items():
            _set(shape.defaults, path, jnp.asarray(value, dtype=float))
        shape.fixed = self.fixed | set(paths) | set(values)
        shape._layout()
        if values:
            shape.validate()
        return shape

    def free_all(self):
        """Return a copy with every parameter free."""
        shape = self._clone()
        shape.fixed = frozenset()
        shape._layout()
        return shape

    def _clone(self):
        shape = object.__new__(type(self))
        shape.__dict__.update(self.__dict__)
        shape.defaults = _copy(self.defaults)
        return shape

    # Validity.

    def conditions(self, p):
        """[(description, margin)] for full Params p; valid when every margin > 0."""
        return []

    def radial_margins(self, p, directions, floor):
        """[(part name, margins)] for star-shaped parts, else [].

        Each margin is r(direction) - floor * mean radius at the given unit
        directions, a JAX array that is affine in the shape's parameters.
        StokesOptimizer keeps every margin >= 0 as an inequality
        constraint, so SLSQP's trial points stay star-shaped.
        """
        return []

    def touch_ratio(self, p):
        """check() flags points closer in space than this times their distance along the surface.

        A quarter suits round cross-sections; flat shapes override it.
        """
        return 0.25

    def _touch_ratios(self, full):
        return {self.name: self.touch_ratio(full)}

    def validity(self, params=None):
        """[(description, margin)] at params, as floats. Every margin must be positive."""
        return [(text, float(margin)) for text, margin in self.conditions(self.full(params))]

    def validate(self, params=None):
        """Raise ValueError naming every condition params violate; return the full Params."""
        full = self.full(params)
        broken = [text for text, margin in self.validity(full) if not margin > 0]
        if broken:
            raise ValueError(f"{self.name} is impossible with these parameters: "
                             + "; ".join(broken) + ".")
        return full

    # Building assemblies; see galerkin_stokes.geometry.assembly.

    def _assembly(self):
        return self if getattr(self, "is_composite", False) else Composite([self])

    def moved(self, offset):
        """A copy moved by offset: a 3-vector of numbers or Params, or a vector Param."""
        from galerkin_stokes.geometry.assembly import Op

        return self._assembly()._derive([Op("move", "offset", offset=offset)])

    def rotated(self, axis, angle):
        """A copy rotated about axis ("x", "y", "z" or a vector) through the origin."""
        from galerkin_stokes.geometry.assembly import Op, axis_vector

        if isinstance(angle, str):
            raise ValueError(f"rotated(axis, angle) takes the axis first; got angle {angle!r}.")
        return self._assembly()._derive(
            [Op("rotate", "angle", axis=axis_vector(axis), angle=angle)])

    def at(self, position, axis=None, angle=0.0):
        """A copy rotated about axis by angle (if given), then moved to position."""
        shape = self if axis is None else self.rotated(axis, angle)
        return shape.moved(position)

    def mirrored(self, plane="xy"):
        """The mirror image across a plane through the origin ("xy", "xz", "yz" or a normal).

        The image has the opposite chirality; print(body) notes it.
        """
        from galerkin_stokes.geometry.assembly import Op, plane_normal

        print("note: a mirror image has the opposite chirality.")
        return self._assembly()._derive(
            [Op("mirror", "normal", normal=plane_normal(plane))], parity=1)

    def named(self, name):
        """This shape as a part called name, for use in an assembly."""
        assembly = self._assembly()
        if len(assembly._entries) != 1:
            raise ValueError("named() names a single part; for an assembly use "
                             "Composite({name: part, ...}).")
        return Composite({name: assembly})

    def __add__(self, other):
        if not isinstance(other, Shape):
            return NotImplemented
        return Composite([self, other])

    def __radd__(self, other):
        if isinstance(other, (int, float)) and other == 0:   # sum() starts from 0
            return self._assembly()
        return NotImplemented

    def sweep(self, name, values, params=None, **options):
        """A strip of thumbnails as one parameter takes each value; see bodyview.sweep."""
        from galerkin_stokes.viz.bodyview import sweep

        return sweep(self, name, values, params, **options)

    # Conversions between the flat solver vector and named parameters.

    def flatten(self, params):
        """Flat vector of the free parameters, in free_names order."""
        full = self.full(params)
        return jnp.concatenate([jnp.ravel(_get(full, path)) for path, _ in self.free]) \
            if self.free else jnp.zeros(0)

    def unflatten(self, vector):
        """Params from a flat vector of free parameters, with fixed ones at defaults."""
        params = _copy(self.defaults)
        offset = 0
        for path, shape in self.free:
            size = math.prod(shape)
            _set(params, path, jnp.reshape(vector[offset:offset + size], shape))
            offset += size
        return params

    def full(self, params=None):
        """Complete Params from None, a partial dict, Params, or a flat vector."""
        if params is None:
            return _copy(self.defaults)
        if isinstance(params, dict):
            out = _copy(self.defaults)
            for path, value in _leaves(params):
                try:
                    old = _get(out, path)
                except KeyError:
                    raise KeyError(f"{self.name} has no parameter {path!r}. "
                                   f"Free parameters: {self.free_names}.") from None
                value = jnp.asarray(value, dtype=float)
                if value.shape != np.shape(old):
                    raise ValueError(f"{path} has shape {np.shape(old)}, got {value.shape}.")
                if path in self.fixed and not np.array_equal(np.asarray(value), np.asarray(old)):
                    raise ValueError(f"{path} is fixed. Use free_all() or fix({path}=...).")
                _set(out, path, value)
            return out
        vector = jnp.asarray(params, dtype=float)
        if vector.shape != (self.parameter_count,):
            raise ValueError(f"{self.name} has {self.parameter_count} free parameters "
                             f"({self.free_names}), got shape {vector.shape}.")
        return self.unflatten(vector)

    def describe(self, params=None):
        """A readable table of parameters, marking fixed ones."""
        lines = [f"{self.name}:"]
        for path, value in _leaves(self.full(params)):
            flag = " (fixed)" if path in self.fixed else ""
            lines.append(f"  {path:24s} {_format(value)}{flag}")
        return "\n".join(lines)

    # Surface sampling, overridden by subclasses.

    def part_points(self, directions, params):
        """Return {part name: (n, 3) points} for unit directions and full Params."""
        raise NotImplementedError

    def mesh(self, params=None, resolution=32):
        """Triangulate the surface: returns (vertices, faces) as NumPy arrays.

        resolution is the number of latitude rings. Faces are outward
        oriented. A composite returns all parts in one mesh.
        """
        directions, faces = _sphere_mesh(resolution)
        parts = self.part_points(jnp.asarray(directions), self.full(params))
        vertices, all_faces, offset = [], [], 0
        for points in parts.values():
            points = np.asarray(points)
            part_faces = faces
            if _signed_volume(points, faces) < 0:
                part_faces = faces[:, ::-1]
            vertices.append(points)
            all_faces.append(part_faces + offset)
            offset += len(points)
        return np.vstack(vertices), np.vstack(all_faces)

    def check(self, params=None, *, resolution=24, raise_error=False):
        """Check the surface is a valid input before solving.

        Looks for non-finite points, inward orientation, a surface touching
        itself (points far apart on the sphere that land within half a mesh
        spacing of each other, as when a helix tube meets the next turn),
        and, for composites, parts that overlap or touch. Returns a
        ShapeCheck; with raise_error=True a failed check raises ValueError.
        """
        directions, faces = _sphere_mesh(resolution)
        full = self.full(params)
        broken = [text for text, margin in self.validity(full) if not margin > 0]
        parts = {name: np.asarray(points) for name, points in
                 self.part_points(jnp.asarray(directions), full).items()}
        problems, gaps = [f"{self.name}: impossible, {text}." for text in broken], {}
        ratios = self._touch_ratios(full)
        meshes, locations, closest = {}, [], {}
        for name, points in parts.items():
            if not np.all(np.isfinite(points)):
                problems.append(f"{name}: the map returns non-finite points.")
                continue
            volume = _signed_volume(points, faces)
            if volume == 0:
                problems.append(f"{name}: the surface encloses no volume.")
                continue
            part_faces = faces if volume > 0 else faces[:, ::-1]
            meshes[name] = (points, part_faces)
            spacing = _node_spacing(points, part_faces)
            # Points that are close in space but far apart along the surface
            # mean the surface meets itself. Across a thin tube the ratio is
            # 2 / pi, so a quarter is safely below any valid surface; flat
            # parts such as a ribbon lower it (touch_ratio). Only pairs closer
            # than a mesh spacing are candidates.
            ratio = ratios.get(name, 0.25)
            pairs, distance, along = _close_pairs(points, part_faces, spacing, ratio)
            touching = distance < ratio * along
            # Self-overlap: just inside the surface, a simple body has winding
            # number one; where the surface passes through itself it has two.
            normals = np.zeros_like(points)
            face_normals = np.cross(points[part_faces[:, 1]] - points[part_faces[:, 0]],
                                    points[part_faces[:, 2]] - points[part_faces[:, 0]])
            for k in range(3):
                np.add.at(normals, part_faces[:, k], face_normals)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            inner = points - 0.1 * spacing[:, None] * normals
            winding = _winding(inner, points, part_faces)
            if np.any(winding > 1.5):
                k = int(np.argmax(winding))
                problems.append(f"{name}: the surface passes through itself near "
                                f"{points[k].round(3)}.")
                locations.append((points[k], f"{name} passes through itself"))
            elif np.any(touching):
                k = int(np.flatnonzero(touching)[0])
                i, j = pairs[k]
                problems.append(f"{name}: the surface touches itself near {points[i].round(3)}"
                                f" (sphere directions {directions[i].round(2)} and "
                                f"{directions[j].round(2)} map {distance[k]:.2g} apart).")
                locations.append((points[i], f"{name} touches itself"))
        names = list(meshes)
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                pa, fa = meshes[names[a]]
                pb, fb = meshes[names[b]]
                separation = np.linalg.norm(pa[:, None] - pb[None], axis=-1)
                i, j = np.unravel_index(int(np.argmin(separation)), separation.shape)
                gap = float(separation[i, j])
                gaps[(names[a], names[b])] = gap
                closest[(names[a], names[b])] = (pa[i], pb[j])
                inside = (_winding(pa, pb, fb) > 0.5).any() or (_winding(pb, pa, fa) > 0.5).any()
                if inside:
                    problems.append(f"Parts {names[a]} and {names[b]} overlap.")
                    locations.append(((pa[i] + pb[j]) / 2, f"{names[a]} and {names[b]} overlap"))
        result = ShapeCheck(problems, gaps, locations, closest)
        if raise_error and problems:
            raise ValueError(f"{self.name} is not a valid surface:\n  " + "\n  ".join(problems))
        return result

    def save_stl(self, path, params=None, resolution=48):
        """Write an ASCII STL of the surface."""
        vertices, faces = self.mesh(params, resolution)
        with open(path, "w") as handle:
            handle.write(f"solid {self.name}\n")
            for face in faces:
                a, b, c = vertices[face]
                normal = np.cross(b - a, c - a)
                normal = normal / (np.linalg.norm(normal) or 1)
                handle.write(f"facet normal {normal[0]:.9g} {normal[1]:.9g} {normal[2]:.9g}\n"
                             " outer loop\n")
                for vertex in (a, b, c):
                    handle.write(f"  vertex {vertex[0]:.9g} {vertex[1]:.9g} {vertex[2]:.9g}\n")
                handle.write(" endloop\nendfacet\n")
            handle.write(f"endsolid {self.name}\n")

    def show(self, params=None, **options):
        """Draw the shape with its parts, parameters and check() results.

        Solve-free and quick. shape.show(angle=1.2) previews other values;
        views="ortho" adds front, side and top views; nodes=True overlays
        the quadrature nodes; mesh=True draws triangle edges; solver=
        marks the center of reaction when that solver last solved these
        parameters. See galerkin_stokes.viz.bodyview.show for every option.
        """
        from galerkin_stokes.viz.bodyview import show

        return show(self, params, **options)

    def plot(self, params=None, *, show_labels=False, **options):
        """Alias of show(). show_labels=True is the older name for mesh=True."""
        if show_labels:
            options["mesh"] = True
        return self.show(params, **options)

    def interact(self, params=None, **options):
        """Notebook sliders for the free parameters, redrawing show(); see interactive.py."""
        from galerkin_stokes.viz.interactive import interact

        return interact(self, params, **options)

    def compare(self, first=None, second=None, **options):
        """Overlay (or mode="side") two parameter sets, listing what changed.

        See galerkin_stokes.viz.bodyview.compare for every option.
        """
        from galerkin_stokes.viz.bodyview import compare

        return compare(self, first, second, **options)

    def _draw(self, params=None, *, ax=None, resolution=32, backend="matplotlib",
              color=None, alpha=1.0, show_labels=False):
        """Plain surface drawing used inside other plots. Returns axes or plotter."""
        vertices, faces = self.mesh(params, resolution)
        if backend == "pyvista":
            import pyvista

            cells = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
            plotter = pyvista.Plotter()
            plotter.add_mesh(pyvista.PolyData(vertices, cells), color=color or "tan",
                             opacity=alpha, show_edges=show_labels)
            return plotter
        if backend != "matplotlib":
            raise ValueError('backend must be "matplotlib" or "pyvista".')
        import matplotlib.pyplot as plt

        if ax is None:
            ax = plt.figure().add_subplot(projection="3d")
        ax.plot_trisurf(vertices[:, 0], vertices[:, 1], vertices[:, 2], triangles=faces,
                        color=color or "tan", alpha=alpha, linewidth=0.2 if show_labels else 0,
                        edgecolor="k" if show_labels else None, shade=True)
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        center, half = (low + high) / 2, (high - low).max() / 2
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
        ax.set_title(self.name)
        return ax

    def __repr__(self):
        return f"{self.name}({self.full()!r})"


def _sphere_mesh(rings):
    """Latitude-longitude triangulation of S^2 with poles: (directions, faces)."""
    polar = np.pi * np.arange(1, rings) / rings
    azimuth = 2 * np.pi * np.arange(2 * rings) / (2 * rings)
    count = len(azimuth)
    grid = np.stack([np.outer(np.sin(polar), np.cos(azimuth)),
                     np.outer(np.sin(polar), np.sin(azimuth)),
                     np.outer(np.cos(polar), np.ones(count))], axis=-1).reshape(-1, 3)
    directions = np.vstack([[0, 0, 1], grid, [0, 0, -1]])
    south = len(directions) - 1
    index = lambda ring, j: 1 + ring * count + j % count
    faces = [[0, index(0, j), index(0, j + 1)] for j in range(count)]
    for ring in range(rings - 2):
        for j in range(count):
            a, b = index(ring, j), index(ring, j + 1)
            c, d = index(ring + 1, j), index(ring + 1, j + 1)
            faces += [[a, c, b], [b, c, d]]
    faces += [[south, index(rings - 2, j + 1), index(rings - 2, j)] for j in range(count)]
    return directions, np.array(faces)


class ShapeCheck:
    """Result of Shape.check(): ok, problems (list of str), gaps between parts.

    locations lists (point, text) for each problem that has a place, and
    closest maps each pair of parts to their nearest points. show() draws
    both.
    """

    def __init__(self, problems, gaps, locations=(), closest=None):
        self.problems = list(problems)
        self.gaps = dict(gaps)
        self.locations = list(locations)
        self.closest = dict(closest or {})
        self.ok = not self.problems

    def __bool__(self):
        return self.ok

    def __repr__(self):
        lines = ["ShapeCheck: ok" if self.ok else "ShapeCheck: problems found"]
        lines += [f"  {problem}" for problem in self.problems]
        lines += [f"  gap {a}-{b}: {gap:.3g}" for (a, b), gap in self.gaps.items()]
        return "\n".join(lines)


def _node_spacing(points, faces):
    """Longest edge touching each node."""
    spacing = np.zeros(len(points))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        length = np.linalg.norm(points[faces[:, a]] - points[faces[:, b]], axis=1)
        np.maximum.at(spacing, faces[:, a], length)
        np.maximum.at(spacing, faces[:, b], length)
    return spacing


def _close_pairs(points, faces, spacing, ratio=0.25):
    """Node pairs closer than both spacings: (pairs, distance, distance along the mesh).

    The mesh distance is only searched up to the largest candidate distance
    over ratio, which is all the touching test needs; farther pairs get
    infinity.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    pairs = np.array(sorted(cKDTree(points).query_pairs(spacing.max())), dtype=int)
    if len(pairs) == 0:
        return np.zeros((0, 2), dtype=int), np.zeros(0), np.zeros(0)
    distance = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    keep = distance < np.minimum(spacing[pairs[:, 0]], spacing[pairs[:, 1]])
    pairs, distance = pairs[keep], distance[keep]
    if len(pairs) == 0:
        return pairs, distance, distance
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    graph = coo_matrix((length, (edges[:, 0], edges[:, 1])), shape=(len(points),) * 2).tocsr()
    sources, row = np.unique(pairs[:, 0], return_inverse=True)
    table = dijkstra(graph, directed=False, indices=sources,
                     limit=1.0001 * distance.max() / ratio)
    return pairs, distance, table[row, pairs[:, 1]]


def _surface_distance(points, faces):
    """All-pairs shortest path along mesh edges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    graph = coo_matrix((length, (edges[:, 0], edges[:, 1])), shape=(len(points),) * 2)
    return shortest_path(graph.tocsr(), directed=False)


def _winding(queries, points, faces, chunk=64):
    """Winding number of a closed outward mesh around each query point.

    Queries outside the mesh's bounding box have winding zero and are
    skipped; the rest run in chunks, reusing per-vertex differences.
    """
    queries = np.asarray(queries, dtype=float)
    out = np.zeros(len(queries))
    low, high = points.min(axis=0), points.max(axis=0)
    rows = np.flatnonzero(np.all((queries >= low) & (queries <= high), axis=1))
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    for start in range(0, len(rows), chunk):
        index = rows[start:start + chunk]
        d = points[None] - queries[index, None]                 # (q, vertices, 3)
        length = np.sqrt(np.einsum("qvi,qvi->qv", d, d))
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        ax_, ay, az, la = x[:, f0], y[:, f0], z[:, f0], length[:, f0]
        bx, by, bz, lb = x[:, f1], y[:, f1], z[:, f1], length[:, f1]
        cx, cy, cz, lc = x[:, f2], y[:, f2], z[:, f2], length[:, f2]
        numerator = (ax_ * (by * cz - bz * cy) + ay * (bz * cx - bx * cz)
                     + az * (bx * cy - by * cx))
        denominator = (la * lb * lc + (ax_ * bx + ay * by + az * bz) * lc
                       + (bx * cx + by * cy + bz * cz) * la + (cx * ax_ + cy * ay + cz * az) * lb)
        out[index] = np.arctan2(numerator, denominator).sum(axis=1) / (2 * np.pi)
    return out


def _signed_volume(vertices, faces):
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return np.einsum("ij,ij->", a, np.cross(b, c)) / 6


# ---------------------------------------------------------------- single surfaces


class Surface(Shape, Geometry):
    """A smooth closed surface x = fn(directions, p) with named parameters.

    fn takes unit directions of shape (n, 3) and Params p, uses jax.numpy,
    and returns points of shape (n, 3). It should be smooth in the
    direction (a smooth function of the Cartesian components) for spectral
    convergence, and one-to-one onto a simple closed surface. degree is a
    harmonic degree hint for the solver's default quadrature order.

    A Surface is a Geometry: pass it to StokesObject and call
    solve(params) with None, a partial dict such as {"length": 5.0}, or a
    flat vector in free_names order.

    Example, a peanut whose waist is a parameter:

        peanut = Surface(lambda d, p: d * (1 + p.bulge * d[:, 2:3] ** 2),
                         {"bulge": 0.4}, degree=4)
        peanut.check(); peanut.plot()
        StokesObject(geometry=peanut, response_L=6).solve({"bulge": 0.6})
    """

    supports_jacobian = True

    def __init__(self, fn, params, *, degree=4, name=None, conditions=None, validate=True,
                 dimensions=None):
        if not callable(fn):
            raise TypeError("fn must be callable as fn(directions, params).")
        Shape.__init__(self, params, name)
        self.fn = fn
        self.degree = int(degree)
        self._conditions = conditions
        self._dimensions = dimensions
        self._compile()
        if validate:
            self.validate()
            if conditions is None:
                # A custom surface has no formulas, so check its mesh once.
                self.check(resolution=12, raise_error=True)

    def conditions(self, p):
        """[(description, margin)] for full Params p; the shape is valid when every margin > 0.

        Margins are JAX expressions, so the optimizer can use them as
        constraints. Pass conditions= to Surface to add your own.
        """
        return list(self._conditions(p)) if self._conditions else []

    def dimensions(self, p):
        """[(parameter path, start, end)] in the shape's own frame, for show().

        Each is drawn as a dimension line; end None means a label at start.
        Pass dimensions= to Surface to add your own.
        """
        return list(self._dimensions(p)) if self._dimensions else []

    def _layout(self):
        Shape._layout(self)
        self._compile()

    def _compile(self):
        if not hasattr(self, "fn"):
            return
        flat = lambda d, v: self.fn(d, self.unflatten(v))
        self._flat_fn = flat
        self._points = jax.jit(flat)
        self._tangents = jax.jit(
            lambda d, v: jnp.swapaxes(jax.jacfwd(flat, argnums=1)(d, v), 1, 2))

    def symmetry(self, params=None, **options):
        """Rotation axes, mirrors and inversion the surface map respects at params.

        Returns a SymmetryReport (print it); options go to
        galerkin_stokes.geometry.symmetry.detect_symmetry.
        """
        from galerkin_stokes.geometry.symmetry import detect_symmetry
        return detect_symmetry(self, params, **options)

    # Geometry interface used by StokesObject.

    def parameters(self, params):
        return np.asarray(self.flatten(self.full(params)), dtype=float)

    def points(self, directions, values, params):
        flat = np.asarray(directions, dtype=float).reshape(-1, 3)
        points = np.asarray(self._points(flat, params))
        if points.shape != flat.shape or not np.all(np.isfinite(points)):
            raise ValueError(f"{self.name} must return one finite point per direction.")
        return points.reshape(np.shape(directions))

    def point_tangents(self, directions, values, params):
        shape = np.shape(directions)
        flat = np.asarray(directions, dtype=float).reshape(-1, 3)
        tangents = np.asarray(self._tangents(flat, params))
        if not np.all(np.isfinite(tangents)):
            raise ValueError(f"{self.name} has a non-finite parameter derivative.")
        return tangents.reshape(*shape[:-1], self.parameter_count, 3)

    def part_points(self, directions, params):
        return {self.name: self.fn(directions, params)}


def _function_key(fn):
    """A key equal for two functions that compute the same thing: same code,
    globals and captured objects (two Sphere maps, lambda d, p: p.radius * d,
    are equal). None for bound methods and other callables, which may read
    instance state."""
    code = getattr(fn, "__code__", None)
    if code is None or hasattr(fn, "__self__"):
        return None
    cells = tuple(id(cell.cell_contents) for cell in (fn.__closure__ or ()))
    defaults = tuple(id(value) for value in (fn.__defaults__ or ()))
    return code, id(fn.__globals__), cells, defaults


class _SharedPartMap:
    """x = M fn(d, p) + s for every part with the same surface function fn,
    with the part's parameters p, placement M and shift s passed in as one
    vector w. Programs compiled for it are shared by all those parts."""

    def __init__(self, fn, skeleton, shapes, parity):
        self.size = sum(math.prod(shape) for _, shape in shapes) + 12

        def flat(directions, w):
            params, offset = _copy(skeleton), 0
            for path, shape in shapes:
                size = math.prod(shape)
                _set(params, path, jnp.reshape(w[offset:offset + size], shape))
                offset += size
            matrix, shift = w[offset:offset + 9].reshape(3, 3), w[offset + 9:offset + 12]
            if parity:
                directions = directions * jnp.array([1.0, 1.0, -1.0])
            return fn(directions, params) @ matrix.T + shift

        self.fn = flat
        self.points = jax.jit(flat)
        self.tangents = jax.jit(lambda d, w: jnp.swapaxes(jax.jacfwd(flat, argnums=1)(d, w), 1, 2))


class _PartTemplate:
    """A part's shared map and its own local(vector) -> w."""

    def __init__(self, shared, local):
        self.shared, self.local = shared, local
        self.fn, self.size = shared.fn, shared.size
        self.points, self.tangents = shared.points, shared.tangents


class Sphere(Surface):
    """Sphere of the given radius centred at the origin."""

    def __init__(self, radius=1.0, *, name=None):
        super().__init__(lambda d, p: p.radius * d, {"radius": radius}, degree=1, name=name,
                         conditions=lambda p: [("radius > 0", p.radius)],
                         dimensions=lambda p: [("radius", np.zeros(3),
                                                np.array([float(p.radius), 0, 0]))])


class Ellipsoid(Surface):
    """Ellipsoid with semi-axes along x, y and z."""

    def __init__(self, axes=(1.0, 1.0, 1.0), *, name=None):
        if np.shape(axes) != (3,):
            raise ValueError("An ellipsoid has three semi-axes.")
        super().__init__(lambda d, p: p.axes * d, {"axes": axes}, degree=2, name=name,
                         conditions=lambda p: [("every semi-axis > 0", jnp.min(p.axes))],
                         dimensions=lambda p: [("axes", np.zeros(3),
                                                np.array([float(p.axes[0]), 0, 0])),
                                               ("axes", np.zeros(3),
                                                np.array([0, float(p.axes[1]), 0])),
                                               ("axes", np.zeros(3),
                                                np.array([0, 0, float(p.axes[2])]))])


def _rod_profile(u, m):
    """sqrt(sum_{k<m} u**(2k)), so radius * profile * sin(polar) is the rod radius."""
    total = jnp.ones_like(u)
    power = jnp.ones_like(u)
    for _ in range(1, m):
        power = power * u * u
        total = total + power
    return jnp.sqrt(total)


def _auto_m(length, radius):
    return max(2, int(round(float(length) / (2 * float(radius)))))


def _rod_dimensions(p):
    L, r = float(p.length), float(p.radius)
    return [("length", np.array([1.8 * r, 0, -L / 2]), np.array([1.8 * r, 0, L / 2])),
            ("radius", np.zeros(3), np.array([r, 0, 0]))]


class Rod(Surface):
    """Smooth rod along z with the given tip-to-tip length and radius.

    The profile rho**2 / radius**2 + (2 z / length)**(2 m) = 1 is analytic,
    unlike a capsule, so the solve converges spectrally. m sets how flat
    the sides are. "auto" picks m near length / (2 radius) from the
    defaults, which gives end caps about one radius long.
    """

    def __init__(self, length=4.0, radius=0.5, *, m="auto", name=None):
        if float(length) <= 0 or float(radius) <= 0:
            raise ValueError(f"A rod needs length > 0 and radius > 0, got length {float(length):g}"
                             f" and radius {float(radius):g}.")
        m = _auto_m(length, radius) if m == "auto" else int(m)
        if m < 1:
            raise ValueError("m must be a positive integer.")
        self.m = m

        def fn(d, p):
            scale = p.radius * _rod_profile(d[:, 2], m)
            return jnp.stack([scale * d[:, 0], scale * d[:, 1], p.length / 2 * d[:, 2]],
                             axis=1)

        super().__init__(fn, {"length": length, "radius": radius},
                         degree=min(2 * m + 2, MAX_DEGREE_HINT), name=name,
                         conditions=lambda p: [("length > 0", p.length),
                                               ("radius > 0", p.radius)],
                         dimensions=_rod_dimensions)


def _fibonacci(count):
    k = np.arange(count) + 0.5
    z = 1 - 2 * k / count
    phi = np.pi * (1 + 5**0.5) * k
    r = np.sqrt(1 - z**2)
    return np.vstack([np.stack([r * np.cos(phi), r * np.sin(phi), z], 1), np.eye(3), -np.eye(3)])


_HELIX_OFFSETS = jnp.linspace(-jnp.pi, jnp.pi, 129)


def _helix_frame(u, p, handedness):
    """Centerline point, normal and binormal at u in [-1, 1] along a helix of p.turns turns.

    The centerline is (helix_radius cos t, helix_radius sin t, pitch t / 2 pi) with
    t = handedness pi turns u, so z grows with u for either handedness.
    """
    t = handedness * jnp.pi * p.turns * u
    b = p.pitch / (2 * jnp.pi)
    center = jnp.stack([p.helix_radius * jnp.cos(t), p.helix_radius * jnp.sin(t),
                        handedness * b * t], axis=1)
    speed = jnp.sqrt(p.helix_radius**2 + b**2)
    tangent = jnp.stack([-p.helix_radius * jnp.sin(t), p.helix_radius * jnp.cos(t),
                         jnp.full_like(t, b * handedness)], axis=1) / speed
    normal = jnp.stack([-jnp.cos(t), -jnp.sin(t), jnp.zeros_like(t)], axis=1)
    return center, normal, jnp.cross(tangent, normal)


def _helix_conditions(p):
    """The tube must stay inside its centerline's curvature and clear the next turn."""
    b = p.pitch / (2 * jnp.pi)
    curvature_radius = (p.helix_radius**2 + b**2) / p.helix_radius
    # Closest approach between centerline points one turn apart.
    step = 2 * jnp.pi + _HELIX_OFFSETS
    apart = jnp.sqrt(2 * p.helix_radius**2 * (1 - jnp.cos(_HELIX_OFFSETS)) + (b * step) ** 2)
    clearance = 1 - 2 * p.tube_radius / jnp.min(apart)
    return [("helix_radius > 0", p.helix_radius), ("pitch > 0", p.pitch),
            ("turns > 0", p.turns), ("tube_radius > 0", p.tube_radius),
            ("tube_radius < centerline radius of curvature",
             1 - p.tube_radius / curvature_radius),
            ("tube clears the next turn (tube_radius < half the turn spacing)",
             jnp.where(p.turns > 1, clearance, 1.0))]


def _helix_dimensions(p):
    R, pitch, tube = float(p.helix_radius), float(p.pitch), float(p.tube_radius)
    turns = float(p.turns)
    out = [("helix_radius", np.zeros(3), np.array([R, 0, 0])),
           ("tube_radius", np.array([R, 0, 0]), np.array([R + tube, 0, 0])),
           ("turns", np.array([0, 0, pitch * turns / 2 + 2 * tube]), None)]
    if turns >= 1:
        x = R + 2.5 * tube
        out.append(("pitch", np.array([x, 0, 0]), np.array([x, 0, pitch])))
    return out


class Helix(Surface):
    """Smooth helical tube with rounded ends, its axis along z.

    The centerline is (helix_radius cos t, helix_radius sin t, pitch t / 2 pi)
    for |t| <= pi turns. The tube has radius tube_radius and closes with
    the same analytic end profile as Rod, so caps are about one tube radius
    long. handedness is +1 (right) or -1 (left). The tube must not touch
    itself: keep tube_radius below half the pitch and below the
    centerline's radius of curvature.
    """

    def __init__(self, helix_radius=1.0, pitch=2.0, turns=2.0, tube_radius=0.2, *,
                 handedness=1, m="auto", name=None):
        if handedness not in (1, -1):
            raise ValueError("handedness must be +1 or -1.")
        if min(float(helix_radius), float(pitch), float(turns), float(tube_radius)) <= 0:
            raise ValueError("A helix needs helix_radius, pitch, turns and tube_radius > 0.")
        arc = float(turns) * math.hypot(2 * math.pi * float(helix_radius), float(pitch))
        m = _auto_m(arc, tube_radius) if m == "auto" else int(m)
        self.m, self.handedness = m, handedness

        def fn(d, p):
            u = d[:, 2]
            center, normal, binormal = _helix_frame(u, p, handedness)
            scale = (p.tube_radius * _rod_profile(u, m))[:, None]
            return center + scale * (d[:, :1] * normal + d[:, 1:2] * binormal)

        super().__init__(fn, {"helix_radius": helix_radius, "pitch": pitch, "turns": turns,
                              "tube_radius": tube_radius},
                         degree=min(2 * m + 2, MAX_DEGREE_HINT), name=name,
                         conditions=_helix_conditions, dimensions=_helix_dimensions)


_RIBBON_ORIENTATIONS = {"radial": 0.0, "flat": math.pi / 2}
_RIBBON_TWIST_SAMPLES = jnp.linspace(-1.0, 1.0, 17)


def _section_extent(p, along, across, offset):
    """Largest reach of the ribbon's rectangle along a direction (along, across).

    along and across are its components on the centerline normal and binormal.
    The rectangle's axes are those of HelicalRibbon at section angles phi from
    offset + angle - twist / 2 to offset + angle + twist / 2.
    """
    phi = offset + p.angle + p.twist * _RIBBON_TWIST_SAMPLES[:, None] / 2
    thick = jnp.abs(-along * jnp.sin(phi) + across * jnp.cos(phi))
    wide = jnp.abs(along * jnp.cos(phi) + across * jnp.sin(phi))
    return p.thickness / 2 * thick + p.width / 2 * wide


def _ribbon_conditions(p, offset):
    """The rectangle must stay inside the centerline's curvature and clear the next turn."""
    b = p.pitch / (2 * jnp.pi)
    curvature_radius = (p.helix_radius**2 + b**2) / p.helix_radius
    # Reach toward the axis, over every cross-section orientation along the ribbon.
    reach = jnp.max(_section_extent(p, jnp.ones(1), jnp.zeros(1), offset))
    # Closest approach to the next turn: the gap between centerline points one turn
    # apart, less what each rectangle reaches along the line joining them. Distances
    # do not depend on where along the helix or on handedness, so use t = 0.
    step = 2 * jnp.pi + _HELIX_OFFSETS
    speed = jnp.sqrt(p.helix_radius**2 + b**2)
    gap = jnp.stack([p.helix_radius * (jnp.cos(step) - 1), p.helix_radius * jnp.sin(step),
                     b * step], axis=1)
    apart = jnp.linalg.norm(gap, axis=1)
    unit = gap / apart[:, None]

    def frame(t):
        tangent = jnp.stack([-p.helix_radius * jnp.sin(t), p.helix_radius * jnp.cos(t),
                             jnp.full_like(t, b)], axis=1) / speed
        normal = jnp.stack([-jnp.cos(t), -jnp.sin(t), jnp.zeros_like(t)], axis=1)
        return normal, jnp.cross(tangent, normal)

    here = frame(jnp.zeros_like(step))
    there = frame(step)
    reach_here = _section_extent(p, jnp.sum(unit * here[0], 1), jnp.sum(unit * here[1], 1),
                                 offset)
    reach_there = _section_extent(p, jnp.sum(unit * there[0], 1),
                                  jnp.sum(unit * there[1], 1), offset)
    clearance = jnp.min(1 - (reach_here + reach_there) / apart)
    return [("helix_radius > 0", p.helix_radius), ("pitch > 0", p.pitch),
            ("turns > 0", p.turns), ("width > 0", p.width), ("thickness > 0", p.thickness),
            ("ribbon stays inside the centerline radius of curvature",
             1 - reach / curvature_radius),
            ("ribbon clears the next turn (width or thickness too large for the pitch)",
             jnp.where(p.turns > 1, clearance, 1.0))]


def _ribbon_dimensions(p, offset):
    R, pitch, turns = float(p.helix_radius), float(p.pitch), float(p.turns)
    w, h = float(p.width), float(p.thickness)
    # Section at the middle of the ribbon, drawn as if angle = 0: one side runs
    # radially across the centerline, the other runs along z.
    radial, axial = ("thickness", "width") if offset else ("width", "thickness")
    across, up = (h, w) if offset else (w, h)
    out = [("helix_radius", np.zeros(3), np.array([R, 0, 0])),
           (radial, np.array([R - across / 2, 0, up]), np.array([R + across / 2, 0, up])),
           (axial, np.array([R + across / 2 + h, 0, -up / 2]),
            np.array([R + across / 2 + h, 0, up / 2])),
           ("turns", np.array([0, 0, pitch * turns / 2 + up + w]), None)]
    if turns >= 1:
        x = R + across / 2 + 2.5 * h
        out.append(("pitch", np.array([x, 0, 0]), np.array([x, 0, pitch])))
    return out


class HelicalRibbon(Surface):
    """Flat strip of rectangular cross-section wound along a helix, with flat-cut ends.

    The centerline is the same as Helix: (helix_radius cos t, helix_radius sin t,
    pitch t / 2 pi) for |t| <= pi turns, axis along z, handedness +1 (right) or
    -1 (left). The surface is a loft: a width x thickness rectangle with rounded
    edges, swept along the centerline and carried smoothly by its Frenet frame.
    orientation picks which way the wide face looks:

        "radial"  the width points straight out from the helix axis (along
                  minus the centerline normal), so the wide faces look along
                  the axis: a helicoidal band, like a flat-wire spring.
        "flat"    the width lies on the cylinder (along the binormal), so the
                  wide faces look toward and away from the axis: a coiled strip.

    angle is a further rotation of the rectangle about the tangent from that
    orientation (angle = pi / 2 turns one into the other), and twist adds
    twist * u / 2 at u in [-1, 1], so twist radians from one end to the other.
    angle and twist are parameters, so the optimizer can turn the section.

    The map is analytic in the direction, so the solve converges spectrally.
    With u = d_z along the ribbon and v = q_m(u) (d_x, d_y) as in Rod, so that
    |v|**2 = 1 - u**(2 m), the point on the cross-section is

        (thickness / 2, width / 2) * v / S,   S**(2 n) = v_x**(2 n) + v_y**(2 n) + u**(2 m).

    Along the ribbon u**(2 m) is negligible and the cross-section is the
    superellipse |2 x / thickness|**(2 n) + |2 y / width|**(2 n) = 1, so n
    sets how square the edges are (n = 1 is an ellipse). Near the ends the
    cross-section shrinks with the Rod profile 1 - u**(2 m), which gives a
    flat cut across the width whose rim is rounded over about
    arc length / (2 m); m = "auto" makes that about one thickness. The
    u**(2 m) term keeps S positive at the end faces, where the last sliver of
    the cross-section turns elliptic. With n = 1 and width = thickness the
    ribbon is exactly Helix with tube_radius = width / 2. Larger n and m
    give sharper edges and flatter ends; thin ribbons and large n or m need
    a higher quadrature_order and response_L.
    """

    def __init__(self, helix_radius=1.0, pitch=2.0, turns=2.0, width=0.6, thickness=0.2,
                 angle=0.0, twist=0.0, *, orientation="radial", handedness=1, n=3,
                 m="auto", name=None):
        if handedness not in (1, -1):
            raise ValueError("handedness must be +1 or -1.")
        if orientation not in _RIBBON_ORIENTATIONS:
            raise ValueError(f"orientation must be one of {sorted(_RIBBON_ORIENTATIONS)}, "
                             f"got {orientation!r}.")
        offset = _RIBBON_ORIENTATIONS[orientation]
        sizes = (helix_radius, pitch, turns, width, thickness)
        if min(float(value) for value in sizes) <= 0:
            raise ValueError("A helical ribbon needs helix_radius, pitch, turns, width and"
                             " thickness > 0.")
        arc = float(turns) * math.hypot(2 * math.pi * float(helix_radius), float(pitch))
        m = _auto_m(arc, thickness) if m == "auto" else int(m)
        n = int(n)
        if m < 1 or n < 1:
            raise ValueError("m and n must be positive integers.")
        self.m, self.n, self.handedness, self.orientation = m, n, handedness, orientation

        def fn(d, p):
            u = d[:, 2]
            center, normal, binormal = _helix_frame(u, p, handedness)
            q = _rod_profile(u, m)
            vx, vy = q * d[:, 0], q * d[:, 1]
            S = (vx ** (2 * n) + vy ** (2 * n) + u ** (2 * m)) ** (1 / (2 * n))
            phi = (offset + p.angle + p.twist * u / 2)[:, None]
            # phi = 0 ("radial"): width points out from the axis (-normal), thickness
            # along the binormal. The pair turns rigidly about the tangent by phi.
            wide_axis = -jnp.cos(phi) * normal - jnp.sin(phi) * binormal
            thick_axis = -jnp.sin(phi) * normal + jnp.cos(phi) * binormal
            return (center + (p.thickness / 2 * vx / S)[:, None] * thick_axis
                    + (p.width / 2 * vy / S)[:, None] * wide_axis)

        super().__init__(fn, {"helix_radius": helix_radius, "pitch": pitch, "turns": turns,
                              "width": width, "thickness": thickness, "angle": angle,
                              "twist": twist},
                         degree=min(max(2 * m + 2, 2 * n), MAX_DEGREE_HINT), name=name,
                         conditions=lambda p: _ribbon_conditions(p, offset),
                         dimensions=lambda p: _ribbon_dimensions(p, offset))

    def touch_ratio(self, p):
        # Across a flat strip the two faces are thickness apart in space but up to
        # width + thickness apart along the surface (or the other way round on edge).
        width, thickness = float(p.width), float(p.thickness)
        return min(0.25, 0.5 * min(width, thickness) / (width + thickness))


def _twisted_ribbon_dimensions(p):
    L, w, h = float(p.length), float(p.width), float(p.thickness)
    phi = float(p.angle)
    wide = np.array([np.cos(phi), np.sin(phi), 0.0])
    thick = np.array([np.sin(phi), -np.cos(phi), 0.0])
    x = 0.5 * max(w, h) + h
    return [("length", np.array([x, 0, -L / 2]), np.array([x, 0, L / 2])),
            ("width", -w / 2 * wide, w / 2 * wide),
            ("thickness", -h / 2 * thick, h / 2 * thick),
            ("twist", np.array([0, 0, L / 2 + h]), None)]


class TwistedRibbon(Surface):
    """Straight slab of rectangular cross-section twisted about its long axis.

    A length x width x thickness slab along z, centred at the origin, whose
    cross-section turns about z linearly with height: at height z the wide
    axis points along (cos phi, sin phi, 0) with

        phi = angle + twist * z / length,

    so twist radians from one end to the other (a twisted strip of paper,
    held and turned at its ends). twist > 0 turns the section counter-clockwise
    going up z, a right-handed twist. angle is the section's direction at the
    middle.

    The map is the Rod and HelicalRibbon construction on a straight axis, so it
    is analytic and the solve converges spectrally. With u = d_z and
    v = q_m(u) (d_x, d_y), |v|**2 = 1 - u**(2 m),

        x = R(phi) ((thickness / 2) v_x / S, (width / 2) v_y / S),   z = length u / 2,
        S**(2 n) = v_x**(2 n) + v_y**(2 n) + u**(2 m),

    so the cross-section is the superellipse |2 x / thickness|**(2 n) +
    |2 y / width|**(2 n) = 1, rotated by phi, and the ends are flat cuts with
    rims rounded over about length / (2 m). n sets how square the edges are
    (larger is sharper, n = 1 an ellipse); m = "auto" rounds the ends over about
    half a thickness. Sharp edges and thin slabs need a higher response_L and
    quadrature_order.
    """

    def __init__(self, length=7.5, width=4.0, thickness=1.0, twist=0.75 * math.pi,
                 angle=0.0, *, n=3, m="auto", name=None):
        if min(float(length), float(width), float(thickness)) <= 0:
            raise ValueError("A twisted ribbon needs length, width and thickness > 0.")
        m = _auto_m(length, float(thickness) / 2) if m == "auto" else int(m)
        n = int(n)
        if m < 1 or n < 1:
            raise ValueError("m and n must be positive integers.")
        self.m, self.n = m, n

        def fn(d, p):
            u = d[:, 2]
            q = _rod_profile(u, m)
            vx, vy = q * d[:, 0], q * d[:, 1]
            S = (vx ** (2 * n) + vy ** (2 * n) + u ** (2 * m)) ** (1 / (2 * n))
            thick, wide = p.thickness / 2 * vx / S, p.width / 2 * vy / S
            phi = p.angle + p.twist * u / 2
            c, s = jnp.cos(phi), jnp.sin(phi)
            # Wide axis (c, s), thickness axis (s, -c): (thickness, width, z) is then a
            # right-handed frame, so the surface is outward-oriented.
            return jnp.stack([wide * c + thick * s, wide * s - thick * c, p.length / 2 * u],
                             axis=1)

        super().__init__(fn, {"length": length, "width": width, "thickness": thickness,
                              "twist": twist, "angle": angle},
                         degree=min(max(2 * m + 2, 2 * n), MAX_DEGREE_HINT), name=name,
                         conditions=lambda p: [("length > 0", p.length),
                                               ("width > 0", p.width),
                                               ("thickness > 0", p.thickness)],
                         dimensions=_twisted_ribbon_dimensions)

    def touch_ratio(self, p):
        width, thickness = float(p.width), float(p.thickness)
        return min(0.25, 0.5 * min(width, thickness) / (width + thickness))


class RadialHarmonic(Surface):
    """Star-shaped surface (radius + sum_lm c_lm Y_lm(omega)) omega, 1 <= ell <= shape_L.

    Unlike RadialHarmonicGeometry, the mean radius is a free parameter.
    Coefficients are ordered as in shape_modes.
    """

    def __init__(self, shape_L=4, radius=1.0, coefficients=None, *, name=None):
        self.shape_modes = [(l, m) for l in range(1, shape_L + 1) for m in range(-l, l + 1)]
        if coefficients is None:
            coefficients = np.zeros(len(self.shape_modes))
        modes = self.shape_modes
        samples = _fibonacci(600)
        basis = jnp.asarray(harmonics(samples, modes))
        super().__init__(
            lambda d, p: (p.radius + harmonics(d, modes, xp=jnp) @ p.coefficients)[:, None] * d,
            {"radius": radius, "coefficients": coefficients}, degree=shape_L, name=name,
            conditions=lambda p: [("radius(direction) > 0 everywhere",
                                   jnp.min(p.radius + basis @ p.coefficients) / p.radius)],
            dimensions=lambda p: [("radius", np.zeros(3), np.array([float(p.radius), 0, 0])),
                                  ("coefficients", np.array([0, 0, float(p.radius)]), None)])

    def radial_margins(self, p, directions, floor):
        """r(direction) - floor * radius, affine in radius and coefficients."""
        basis = harmonics(np.asarray(directions, dtype=float), self.shape_modes, xp=jnp)
        return [(self.name, (1 - floor) * p.radius + basis @ p.coefficients)]


# ---------------------------------------------------------------- rigid aggregates


def rotation(axis, angle):
    """Rotation matrix about axis by angle (Rodrigues), differentiable in both."""
    axis = jnp.asarray(axis, dtype=float)
    axis = axis / jnp.linalg.norm(axis)
    cross = jnp.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                       [-axis[1], axis[0], 0]])
    return jnp.eye(3) + jnp.sin(angle) * cross + (1 - jnp.cos(angle)) * cross @ cross


class Composite(Shape, Geometry):
    """A rigid assembly of disjoint parts, each a Surface placed by rotations and moves.

    Build one from shapes with + and placement methods (see
    galerkin_stokes.geometry.assembly), or pass the parts directly:

        Rod(3, 0.3) + Rod(2, 0.3).rotated("x", Param("angle", 0.6)).moved([0.8, 0, 2.5])
        Composite([shape, other.moved([2, 0, 0])])        # parts named part0, part1
        Composite({"body": shape, "arm": other.moved(...)})   # parts named by the keys

    Nested assemblies flatten into one list of parts. Each part's own
    parameters sit under its name (p.part1.length); Params get their own
    names (see assembly.Param). Parts are not merged: they must not overlap.

    The original interface still works: parts maps names to Surfaces,
    params holds extra parameters, and place(p) returns {part name:
    (rotation matrix, translation)}, applied after each part's own
    placement steps:

        two_rods = Composite(
            {"rod1": Rod(4, 0.3), "rod2": Rod(3, 0.3)},
            params={"separation": [0.0, 0.0, 4.0], "angle": 0.5},
            place=lambda p: {"rod2": (rotation([1, 0, 0], p.angle), p.separation)})
    """

    is_composite = True
    supports_jacobian = True

    def __init__(self, parts, params=None, place=None, *, name=None):
        if isinstance(parts, dict):
            sources = list(parts.items())
        elif isinstance(parts, (list, tuple)):
            sources = [(None, item) for item in parts]
        else:
            sources = [(None, parts)]
        if not sources:
            raise ValueError("A composite needs at least one part.")
        self._build(sources, dict(params or {}), place, [], name)

    def _build(self, sources, top, place, post, name, entry_map=None, parity=0):
        from galerkin_stokes.geometry.assembly import Entry

        entries, part_values, carried, carried_fixed = [], {}, {}, set()
        custom = place
        for key, item in sources:
            if isinstance(item, Composite):
                if item._custom_place is not None:
                    if len(sources) > 1:
                        raise ValueError(
                            "A composite with a place function cannot join an assembly; "
                            "rebuild it with moved() and rotated().")
                    custom = custom or item._custom_place
                    post = list(item._post) + list(post)
                    for path in item._top:
                        top.setdefault(path, _get(item.defaults, path))
                single = len(item._entries) == 1
                for entry in item._entries:
                    if key is None:
                        renamed = entry
                    elif single:
                        renamed = entry.renamed(key, False)
                    else:
                        renamed = entry.renamed(f"{key}_{entry.name}", False)
                    entries.append(renamed)
                    own = {path[len(entry.name) + 1:] for path in item._param_paths()
                           if path.startswith(entry.name + ".")}
                    values = _drop(item.defaults[entry.name], own)
                    fixed = {path[len(entry.name) + 1:] for path in item.fixed
                             if path.startswith(entry.name + ".")} - own
                    part_values[entry.uid] = (values, fixed)
                for uid, path in item._paths.items():
                    carried[uid] = _get(item.defaults, path)
                    if path in item.fixed:
                        carried_fixed.add(uid)
            elif isinstance(item, Surface):
                entry = Entry(item, name=key, auto=key is None)
                entries.append(entry)
                links = set(getattr(item, "links", {}))
                part_values[entry.uid] = (_drop(item.full(), links), set(item.fixed) - links)
            else:
                raise TypeError(f"Parts must be shapes, got {type(item).__name__}.")
        if entry_map is not None:
            entries = [entry_map(entry) for entry in entries]
        # Name the parts: explicit names stay, automatic ones count up.
        names = [e.name for e in entries if not e.auto]
        duplicate = {n for n in names if names.count(n) > 1}
        if duplicate:
            raise ValueError(f"Part names {sorted(duplicate)} are used twice.")
        used, counter, named = set(names), 0, []
        for entry in entries:
            if entry.auto:
                while f"part{counter}" in used:
                    counter += 1
                entry = entry.renamed(f"part{counter}", True)
                used.add(entry.name)
            named.append(entry)
        entries = named
        clash = {e.name for e in entries} & set(top)
        if clash:
            raise ValueError(f"Names {sorted(clash)} are used for both parts and parameters.")
        for entry in entries:
            if not isinstance(entry.surface, Surface):
                raise TypeError(f"Part {entry.name!r} must be a Surface.")
        if parity:
            entries = [e.with_ops([], parity) for e in entries]

        # Every Param gets one path: its own name, or its first use.
        defaults = {key: value for key, value in top.items()}
        for entry in entries:
            defaults[entry.name] = _copy(part_values[entry.uid][0])
        paths, params_by_uid, fixed = {}, {}, set()
        for entry in entries:
            values, part_fixed = part_values[entry.uid]
            fixed |= {f"{entry.name}.{path}" for path in part_fixed}
            uses = [(path, p) for path, p in getattr(entry.surface, "links", {}).items()]
            roles = {}
            for op in entry.ops:
                for p in op.params:
                    uses.append((op.role, p))
            for role, p in uses:
                if p.uid in paths:
                    continue
                if p.name is not None:
                    if p.name in {e.name for e in entries}:
                        raise ValueError(f"Param {p.name!r} has the name of a part.")
                    if p.name in top:
                        raise ValueError(f"Param {p.name!r} clashes with a parameter.")
                    path = p.name
                else:
                    count = roles.get(role, 0)
                    roles[role] = count + 1
                    local = role if count == 0 else f"{role}{count + 1}"
                    while local in defaults[entry.name]:
                        count += 1
                        local = f"{role}{count + 1}"
                    path = f"{entry.name}.{local}"
                paths[p.uid] = path
                params_by_uid[p.uid] = p
                value = carried.get(p.uid, p.init)
                _set(defaults, path, value) if "." in path else defaults.__setitem__(path, value)
                if p.uid in carried_fixed:
                    fixed.add(path)
        for op in post:
            for p in op.params:
                if p.uid not in paths:
                    path = p.name or op.role
                    paths[p.uid] = path
                    params_by_uid[p.uid] = p
                    defaults[path] = carried.get(p.uid, p.init)
                    if p.uid in carried_fixed:
                        fixed.add(path)

        self._entries = entries
        self._by_uid = {e.uid: e for e in entries}
        self._paths = paths
        self._params_by_uid = params_by_uid
        self._top = [key for key in top]
        self._custom_place = custom
        self._post = list(post)
        self.parts = {e.name: e.surface for e in entries}
        self.place = custom or (lambda p: {})
        Shape.__init__(self, _plain(defaults), name)
        self.fixed = frozenset(fixed)
        self._layout()
        self.degree = max(e.surface.degree for e in entries)

    def _param_paths(self):
        return set(self._paths.values())

    def conditions(self, p):
        """Every part's conditions, at its placed parameters, prefixed by its name."""
        context = self._context(p)
        out = []
        for entry in self._entries:
            values = self._part_params(entry, p, context)
            out += [(f"{entry.name}: {text}", margin)
                    for text, margin in entry.surface.conditions(values)]
        return out

    def radial_margins(self, p, directions, floor):
        """Every star-shaped part's margins at its placed parameters, named by part."""
        context = self._context(p)
        out = []
        for entry in self._entries:
            values = self._part_params(entry, p, context)
            out += [(entry.name, margin) for _, margin in
                    entry.surface.radial_margins(values, directions, floor)]
        return out

    def _touch_ratios(self, full):
        context = self._context(full)
        return {entry.name: entry.surface.touch_ratio(self._part_params(entry, full, context))
                for entry in self._entries}

    def _derive(self, ops=(), parity=0):
        """A new assembly with ops appended to every part's placement."""
        new = object.__new__(Composite)
        if self._custom_place is not None:
            new._build([(None, self)], {}, None, list(ops), self.name, parity=parity)
        else:
            new._build([(None, self)], {}, None, [], self.name,
                       entry_map=lambda e: e.with_ops(ops, parity))
        return new

    # Geometry interface.

    def parameters(self, params):
        return np.asarray(self.flatten(self.full(params)), dtype=float)

    def points(self, directions, values, params):
        raise TypeError("A Composite has one surface per part; use part_points(), or solve "
                        "it with StokesObject, which assembles the parts together.")

    def part_geometry(self, name):
        """The placed part name as a Surface over the composite's parameters."""
        if name not in self.parts:
            raise KeyError(f"No part {name!r}. Parts are {list(self.parts)}.")
        view = Surface(lambda d, p: self.part_points(d, p, only=name)[name], self.defaults,
                       degree=self.parts[name].degree, name=f"{self.name}.{name}",
                       validate=False)
        view.fixed = self.fixed
        view._layout()
        template = self._part_template(name)
        if template is not None:
            # Same map, but through a function shared by every part with the
            # same surface: compiled once, not once per part.
            view._template = template
            local = template.local
            view._points = lambda d, v: template.points(d, local(v))
            view._tangents = lambda d, v: jnp.einsum(
                "nwk,wp->npk", template.tangents(d, local(v)), jax.jacfwd(local)(v))
        return view

    def _part_template(self, name):
        """A _PartTemplate for part name, shared with parts that have the same
        surface function, or None when the function cannot be compared."""
        entry = next(e for e in self._entries if e.name == name)
        key = _function_key(entry.surface.fn)
        if key is None:
            return None
        # The part's parameters as its surface sees them, with links to shared
        # parameters filled in (they are not stored under the part's name).
        defaults = self.full(None)
        skeleton = _copy(self._part_params(entry, defaults, self._context(defaults)))
        shapes = tuple((path, tuple(np.shape(value))) for path, value in _leaves(skeleton))
        key = (key, bool(entry.parity), shapes)
        templates = self.__dict__.setdefault("_templates", {})
        if key not in templates:
            templates[key] = _SharedPartMap(entry.surface.fn, skeleton, shapes,
                                            bool(entry.parity))
        return _PartTemplate(templates[key], self._part_local(entry))

    def _part_local(self, entry):
        """Composite flat vector -> (part params, placement matrix, shift) as one vector."""

        def local(vector):
            params = self.unflatten(vector)
            context = self._context(params)
            matrix, shift = self._placement(entry, self._placed(params), context)
            values = self._part_params(entry, params, context)
            return jnp.concatenate([jnp.ravel(jnp.asarray(v, dtype=float))
                                    for _, v in _leaves(values)]
                                   + [jnp.ravel(matrix), jnp.ravel(shift)])

        return local

    def _context(self, params):
        return _AssemblyContext(self, params)

    def placements(self, params=None):
        """Return {part name: (matrix, translation)} for every part.

        The matrix is a rotation, or an improper one for mirrored parts.
        """
        params = self.full(params)
        context = self._context(params)
        placed = self._placed(params)
        return {entry.name: self._placement(entry, placed, context) for entry in self._entries}

    def _placed(self, params):
        placed = self.place(params)
        unknown = set(placed) - set(self.parts)
        if unknown:
            raise KeyError(f"place() returned unknown parts {sorted(unknown)}.")
        return placed

    def _placement(self, entry, placed, context):
        matrix, shift = jnp.eye(3), jnp.zeros(3)
        for op in entry.ops:
            matrix, shift = op.apply(matrix, shift, context)
        extra, offset = placed.get(entry.name, (jnp.eye(3), jnp.zeros(3)))
        extra, offset = jnp.asarray(extra, dtype=float), jnp.asarray(offset, dtype=float)
        matrix, shift = extra @ matrix, extra @ shift + offset
        for op in self._post:
            matrix, shift = op.apply(matrix, shift, context)
        return matrix, shift

    def _part_params(self, entry, params, context):
        values = params[entry.name]
        links = getattr(entry.surface, "links", {})
        if not links:
            return values
        values = _copy(values)
        for path, p in links.items():
            _set(values, path, context.param(p))
        return values

    def _raw_points(self, entry, directions, params, context):
        if entry.parity:
            # A mirror reverses orientation; reflecting the sphere restores it.
            directions = directions * jnp.array([1.0, 1.0, -1.0])
        return entry.surface.fn(directions, self._part_params(entry, params, context))

    def part_points(self, directions, params, only=None):
        params = self.full(params)
        context = self._context(params)
        placed = self._placed(params)
        out = {}
        for entry in self._entries:
            if only is not None and entry.name != only:
                continue
            matrix, shift = self._placement(entry, placed, context)
            out[entry.name] = self._raw_points(entry, directions, params, context) @ matrix.T \
                + shift
        return out

    # Reading the assembly.

    def __str__(self):
        names = {uid: path for uid, path in self._paths.items()}
        full = self.full()
        lines = [f"{self.name}: {len(self._entries)} part{'s' if len(self._entries) > 1 else ''}"
                 " (a rigid assembly; parts must not overlap)"]
        for k, entry in enumerate(self._entries):
            last = k == len(self._entries) - 1
            branch, stem = ("└─ ", "   ") if last else ("├─ ", "│  ")
            own = []
            for path, value in _leaves(full[entry.name]):
                full_path = f"{entry.name}.{path}"
                if full_path in self._param_paths():
                    continue
                flag = " (fixed)" if full_path in self.fixed else ""
                own.append(f"{path}={_format(value)}{flag}")
            for path, p in getattr(entry.surface, "links", {}).items():
                own.append(f"{path}=<{names[p.uid]}>")
            lines.append(f"{branch}{entry.name}: {entry.surface.name}({', '.join(own)})")
            for op in entry.ops:
                lines.append(f"{stem}   {op.describe(names)}")
            if entry.parity:
                lines.append(f"{stem}   note: mirrored, so its chirality is reversed")
        shared = [(path, self._params_by_uid[uid]) for uid, path in self._paths.items()]
        if shared or self._top:
            lines.append("parameters:")
            for path, p in shared:
                users = [e.name for e in self._entries
                         if any(p.uid == q.uid for op in e.ops for q in op.params)
                         or any(p.uid == q.uid for q in getattr(e.surface, "links", {}).values())]
                flag = " (fixed)" if path in self.fixed else ""
                lines.append(f"  {path} = {_format(_get(full, path))}{flag}  "
                             f"used by {', '.join(users) or 'the assembly'}")
            for key in self._top:
                flag = " (fixed)" if key in self.fixed else ""
                lines.append(f"  {key} = {_format(full[key])}{flag}  (place function)")
        return "\n".join(lines)


class _AssemblyContext:
    """Evaluates placement expressions against one set of parameter values."""

    _directions = None

    def __init__(self, composite, params):
        self.composite, self.params = composite, params

    def param(self, p):
        try:
            path = self.composite._paths[p.uid]
        except KeyError:
            return jnp.asarray(p.init)
        return jnp.asarray(_get(self.params, path), dtype=float)

    def extent(self, uid, axis, side, count):
        entry = self.composite._by_uid[uid]
        if _AssemblyContext._directions is None:
            k = np.arange(400) + 0.5
            z = 1 - 2 * k / 400
            phi = np.pi * (1 + 5**0.5) * k
            r = np.sqrt(1 - z**2)
            # Include the six axis directions, where shape maps put their tips.
            _AssemblyContext._directions = np.vstack([
                np.stack([r * np.cos(phi), r * np.sin(phi), z], 1), np.eye(3), -np.eye(3)])
        points = self.composite._raw_points(entry, jnp.asarray(_AssemblyContext._directions),
                                            self.params, self)
        matrix, shift = jnp.eye(3), jnp.zeros(3)
        for op in entry.ops[:count]:
            matrix, shift = op.apply(matrix, shift, self)
        along = (points @ matrix.T + shift) @ jnp.asarray(axis, dtype=float)
        return jnp.max(along) if side == "high" else jnp.min(along)


def _drop(params, paths):
    """A copy of params without these dotted leaves."""
    out = _copy(params)
    for path in paths:
        keys = path.split(".")
        node = out
        for key in keys[:-1]:
            node = node[key]
        node.pop(keys[-1], None)
    return out


def _plain(params):
    return {k: _plain(v) if isinstance(v, dict) else v for k, v in params.items()}
