"""See what a shape is before solving it: Shape.show() and Shape.compare().

show() draws each part in its own color with its name, an equal-aspect
frame and axes, the coordinate origin, the volume centroid and, when a
solver has already solved these parameters, the center of reaction. It
labels the live parameters: each part's length along its main axis, the
translation that places each part as an arrow, and each part's rotation
as an arc. It runs check() and draws the result in place: problems as
red markers, the closest points of each pair of parts joined by a line
that turns red near contact. Nothing here solves.

    two_rods.show()                      # 3D view with annotations
    two_rods.show(views="ortho")         # front, side and top, plus 3D
    two_rods.show(angle=1.2)             # preview other values, body unchanged
    two_rods.show(nodes=True)            # overlay the solver's quadrature nodes
    two_rods.compare(start, end)         # overlay two parameter sets

Matplotlib is the default and works in notebooks: the figure displays when
it is the cell's result. backend="pyvista" returns an interactive pyvista
plotter instead; call .show() on it.
"""

import numpy as np

PART_COLORS = ("#4C72B0", "#DD8452", "#55A868", "#8172B3", "#937860", "#DA8BC3",
               "#8C8C8C", "#CCB974", "#64B5CD", "#C44E52")
SINGLE_COLOR = "#D2B48C"
_VIEWS = {"front": ((0, 2), 1, "front (x, z)"), "side": ((1, 2), 0, "side (y, z)"),
          "top": ((0, 1), 2, "top (x, y)")}


# ---------------------------------------------------------------- geometry of the picture


class _Scene:
    """Everything show() draws, computed once for one parameter set."""

    def __init__(self, shape, params, resolution, check, nodes, solver, response_L):
        from .shapes import _signed_volume, _sphere_mesh

        self.shape = shape
        self.params = shape.full(params)
        directions, faces = _sphere_mesh(resolution)
        raw = shape.part_points(directions, self.params)
        composite = getattr(shape, "is_composite", False)
        self.parts = []
        volume, moment = 0.0, np.zeros(3)
        for k, (name, points) in enumerate(raw.items()):
            points = np.asarray(points, dtype=float)
            part_faces = faces if _signed_volume(points, faces) >= 0 else faces[:, ::-1]
            color = PART_COLORS[k % len(PART_COLORS)] if composite else SINGLE_COLOR
            self.parts.append({"name": name, "points": points, "faces": part_faces,
                               "color": color})
            a, b, c = (points[part_faces[:, i]] for i in range(3))
            tetra = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
            volume += tetra.sum()
            moment += (tetra[:, None] * (a + b + c) / 4).sum(axis=0)
        self.volume = volume
        self.centroid = moment / volume if volume else np.zeros(3)
        every = np.vstack([part["points"] for part in self.parts])
        self.low, self.high = every.min(axis=0), every.max(axis=0)
        self.size = float((self.high - self.low).max())
        self.check = shape.check(self.params) if check else None
        self.placements = []
        if composite:
            for name, (matrix, shift) in shape.placements(self.params).items():
                matrix, shift = np.asarray(matrix), np.asarray(shift)
                mirrored = np.linalg.det(matrix) < 0
                # A mirror is a reflection after a rotation; show the rotation part.
                angle, axis = _rotation_angle_axis(-matrix if mirrored else matrix)
                if mirrored:
                    angle = 0.0
                if np.linalg.norm(shift) > 1e-12 or angle > 1e-9 or mirrored:
                    self.placements.append({"name": name, "shift": shift, "angle": angle,
                                            "axis": axis, "mirrored": mirrored})
        self.reaction = _cached_reaction(solver, shape, self.params)
        self.nodes = None
        self.contact = None
        if nodes or (composite and len(self.parts) > 1 and check):
            self._quadrature(solver, response_L, nodes)

    def _quadrature(self, solver, response_L, keep_nodes):
        """Quadrature nodes the solver uses, and its near-contact distance."""
        from .solver import StokesObject

        if solver is None:
            solver = StokesObject(geometry=self.shape, response_L=response_L,
                                  source_cache_bytes=0)
        targets = solver.targets
        mapped = self.shape.part_points(targets, self.params)
        spacing = np.sqrt(4 * np.pi / len(targets))
        size = max(np.ptp(np.asarray(p), axis=0).max() for p in mapped.values()) / 2
        # The same rule as the solver's contact warning: two node spacings.
        self.contact = 2.0 * spacing * size
        if keep_nodes:
            self.nodes = {name: np.asarray(points) for name, points in mapped.items()}

    def measures(self):
        """Each part's main axis and its extent along it, for dimension lines."""
        out = []
        for part in self.parts:
            points = part["points"]
            center = points.mean(axis=0)
            _, _, vectors = np.linalg.svd(points - center, full_matrices=False)
            axis = vectors[0]
            along = (points - center) @ axis
            out.append({"name": part["name"], "start": center + along.min() * axis,
                        "end": center + along.max() * axis,
                        "length": float(along.max() - along.min()), "color": part["color"]})
        return out


def _rotation_angle_axis(matrix):
    angle = float(np.arccos(np.clip((np.trace(matrix) - 1) / 2, -1, 1)))
    axis = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0],
                     matrix[1, 0] - matrix[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        if angle < 1e-9:
            return 0.0, np.array([0.0, 0.0, 1.0])
        # A half turn: the axis is the eigenvector with eigenvalue one.
        values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
        return angle, vectors[:, np.argmax(values)]
    return angle, axis / norm


def _cached_reaction(solver, shape, params):
    """Center of reaction from the solver's last solve, if it was at these parameters."""
    if solver is None:
        return None
    last = getattr(solver, "_last_solve", None)
    if last is None:
        return None
    key, resistance = last
    flat = np.asarray(shape.parameters(params), dtype=float)
    if key != flat.tobytes():
        return None
    from .problem import center_of_reaction

    return np.asarray(center_of_reaction(np.asarray(resistance)))


def _format_vector(vector):
    return "(" + ", ".join(f"{v:.3g}" for v in vector) + ")"


def _parameter_text(shape, params, overrides):
    from .shapes import _format, _leaves

    lines = []
    for path, value in _leaves(params):
        flags = []
        if path in shape.fixed:
            flags.append("fixed")
        if any(path == key or path.startswith(key + ".") for key in overrides):
            flags.append("preview")
        lines.append(f"{path} = {_format(value)}" + (f"  ({', '.join(flags)})" if flags else ""))
    return "\n".join(lines)


def _shown_pairs(scene):
    """Pairs whose gap is drawn: all of them for up to three parts, else each nearest pair."""
    gaps = scene.check.gaps
    if len(scene.parts) <= 3:
        return list(gaps)
    keep = set()
    for part in scene.parts:
        mine = [pair for pair in gaps if part["name"] in pair]
        if mine:
            keep.add(min(mine, key=gaps.get))
    keep |= {pair for pair, gap in gaps.items()
             if scene.contact is not None and gap < scene.contact}
    return [pair for pair in gaps if pair in keep]


def _check_text(scene):
    if scene.check is None:
        return None, "black"
    lines = ["check: ok" if scene.check.ok else "check: PROBLEMS"]
    lines += [f"  {problem}" for problem in scene.check.problems]
    pairs = _shown_pairs(scene)
    if len(pairs) < len(scene.check.gaps):
        lines.append(f"  nearest neighbors of {len(scene.parts)} parts:")
    for (a, b) in pairs:
        gap = scene.check.gaps[(a, b)]
        near = scene.contact is not None and gap < scene.contact
        lines.append(f"  gap {a}-{b}: {gap:.3g}" + ("  (near contact)" if near else ""))
    bad = not scene.check.ok or any(
        scene.contact is not None and gap < scene.contact for gap in scene.check.gaps.values())
    return "\n".join(lines), "tab:red" if bad else "tab:green"


# ---------------------------------------------------------------- matplotlib drawing


def _draw_parts_3d(ax, scene, *, alpha=1.0, color=None, mesh=False, label=True):
    import matplotlib.colors as mcolors
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    light = np.array([0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    for part in scene.parts:
        points, faces = part["points"], part["faces"]
        triangles = points[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
        shade = 0.55 + 0.45 * np.clip(normals @ light, 0, 1)
        base = np.array(mcolors.to_rgb(color or part["color"]))
        colors = np.clip(base[None] * shade[:, None], 0, 1)
        collection = Poly3DCollection(
            triangles, facecolors=np.column_stack([colors, np.full(len(colors), alpha)]),
            edgecolors=(0, 0, 0, 0.25) if mesh else "none", linewidths=0.3 if mesh else 0)
        ax.add_collection3d(collection)
        if label and len(scene.parts) > 1:
            top = points[np.argmax(points[:, 2])]
            ax.text(*(top + 0.04 * scene.size * np.array([0, 0, 1])), part["name"],
                    color=part["color"], fontsize=9, fontweight="bold", ha="center")


def _frame_3d(ax, low, high):
    center, half = (low + high) / 2, max((high - low).max() / 2, 1e-9) * 1.1
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")


def _arc(axis, angle, center, radius, start=None):
    axis = axis / np.linalg.norm(axis)
    if start is None:
        helper = np.eye(3)[np.argmin(np.abs(axis))]
        start = np.cross(axis, helper)
    start = start - (start @ axis) * axis
    start /= np.linalg.norm(start)
    other = np.cross(axis, start)
    t = np.linspace(0, angle, 32)
    return center + radius * (np.cos(t)[:, None] * start + np.sin(t)[:, None] * other)


def _annotate_3d(ax, scene, annotate):
    size = scene.size
    marks = [(np.zeros(3), "origin", "k", "+")]
    marks.append((scene.centroid, "centroid", "tab:gray", "o"))
    if scene.reaction is not None:
        marks.append((scene.reaction, "center of reaction", "tab:purple", "*"))
    for point, text, color, marker in marks:
        ax.scatter(*point, color=color, marker=marker, s=60 if marker != "o" else 25,
                   depthshade=False, label=text)
    if annotate:
        for measure in scene.measures():
            segment = np.stack([measure["start"], measure["end"]])
            ax.plot(*segment.T, color=measure["color"] if len(scene.parts) > 1 else "k",
                    linestyle=":", linewidth=1.2)
            middle = segment.mean(axis=0)
            ax.text(*middle, f"  {measure['length']:.3g}", fontsize=8,
                    color=measure["color"] if len(scene.parts) > 1 else "k")
        # With many parts, draw placements without their labels to stay readable.
        quiet = len(scene.parts) > 3
        for placed in scene.placements:
            color = next(p["color"] for p in scene.parts if p["name"] == placed["name"])
            shift = placed["shift"]
            if np.linalg.norm(shift) > 1e-12:
                ax.quiver(0, 0, 0, *shift, color=color, linewidth=1.8, arrow_length_ratio=0.08)
                if not quiet:
                    ax.text(*(shift / 2), f" {placed['name']} at {_format_vector(shift)}",
                            fontsize=8, color=color)
            if placed.get("mirrored"):
                ax.text(*shift, f" {placed['name']}: mirrored (opposite chirality)",
                        fontsize=8, color=color, style="italic")
            if placed["angle"] > 1e-9 and not quiet:
                arc = _arc(placed["axis"], placed["angle"], shift, 0.18 * size)
                ax.plot(*arc.T, color=color, linewidth=1.8)
                ax.plot(*np.stack([shift, shift + 0.25 * size * placed["axis"]]).T,
                        color=color, linewidth=0.8, linestyle="--")
                ax.text(*arc[-1], f" {np.degrees(placed['angle']):.1f}° about "
                        f"{_format_vector(placed['axis'])}", fontsize=8, color=color)
    if scene.check is not None:
        for point, text in scene.check.locations:
            ax.scatter(*point, color="red", marker="x", s=120, linewidths=3, depthshade=False)
            ax.text(*point, f"  {text}", color="red", fontsize=8, fontweight="bold")
        many = len(scene.parts) > 3
        for pair in _shown_pairs(scene):
            a, b = scene.check.closest[pair]
            gap = scene.check.gaps[pair]
            near = scene.contact is not None and gap < scene.contact
            color = "red" if near or not scene.check.ok else "0.3"
            ax.plot(*np.stack([a, b]).T, color=color, linestyle="--", linewidth=1.5)
            if not many or near:
                ax.text(*((a + b) / 2), f" gap {gap:.3g}", fontsize=8, color=color)
    if scene.nodes is not None:
        for k, points in enumerate(scene.nodes.values()):
            ax.scatter(*points.T, s=2, color="k", depthshade=False,
                       label="quadrature nodes" if k == 0 else None)


def _draw_projection(ax, scene, view, *, color=None, alpha=1.0, mesh=False):
    """Painter's-algorithm projection of the parts onto one coordinate plane."""
    import matplotlib.colors as mcolors
    from matplotlib.collections import PolyCollection

    (a, b), depth, title = _VIEWS[view]
    sign = 1.0 if view != "front" else -1.0   # front looks along +y, so nearer is smaller y
    polygons, colors, depths = [], [], []
    for part in scene.parts:
        triangles = part["points"][part["faces"]]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
        facing = sign * normals[:, depth]
        shade = 0.45 + 0.55 * np.clip(np.abs(facing), 0, 1)
        base = np.array(mcolors.to_rgb(color or part["color"]))
        polygons.append(triangles[:, :, [a, b]])
        colors.append(np.clip(base[None] * shade[:, None], 0, 1))
        depths.append(sign * triangles[:, :, depth].mean(axis=1))
    polygons, colors, depths = (np.concatenate(x) for x in (polygons, colors, depths))
    order = np.argsort(depths)
    ax.add_collection(PolyCollection(
        polygons[order], facecolors=np.column_stack([colors[order], np.full(len(order), alpha)]),
        edgecolors=(0, 0, 0, 0.2) if mesh else "face", linewidths=0.2 if mesh else 0.1))
    names = "xyz"
    ax.set_xlabel(names[a]), ax.set_ylabel(names[b])
    ax.set_title(title, fontsize=10)
    return a, b


def _annotate_projection(ax, scene, a, b, annotate):
    ax.scatter(0, 0, color="k", marker="+", s=60, zorder=5)
    ax.scatter(scene.centroid[a], scene.centroid[b], color="tab:gray", s=20, zorder=5)
    if scene.reaction is not None:
        ax.scatter(scene.reaction[a], scene.reaction[b], color="tab:purple", marker="*", s=80,
                   zorder=5)
    if annotate:
        for measure in scene.measures():
            segment = np.stack([measure["start"], measure["end"]])[:, [a, b]]
            if np.linalg.norm(segment[1] - segment[0]) > 0.2 * scene.size:
                ax.plot(*segment.T, color="k", linestyle=":", linewidth=1, zorder=4)
        for placed in scene.placements:
            shift = placed["shift"][[a, b]]
            if np.linalg.norm(shift) > 1e-9 * scene.size:
                color = next(p["color"] for p in scene.parts if p["name"] == placed["name"])
                ax.annotate("", xy=shift, xytext=(0, 0), zorder=6,
                            arrowprops=dict(arrowstyle="->", color=color, linewidth=1.5))
    if scene.check is not None:
        for point, _ in scene.check.locations:
            ax.scatter(point[a], point[b], color="red", marker="x", s=100, linewidths=3, zorder=7)
        for pair in _shown_pairs(scene):
            p, q = scene.check.closest[pair]
            gap = scene.check.gaps[pair]
            near = scene.contact is not None and gap < scene.contact
            ax.plot([p[a], q[a]], [p[b], q[b]], color="red" if near or not scene.check.ok
                    else "0.3", linestyle="--", linewidth=1.2, zorder=6)
    if scene.nodes is not None:
        for points in scene.nodes.values():
            ax.scatter(points[:, a], points[:, b], s=1, color="k", zorder=5)
    pad = 0.08 * scene.size
    ax.set_xlim(scene.low[a] - pad, scene.high[a] + pad)
    ax.set_ylim(scene.low[b] - pad, scene.high[b] + pad)
    ax.set_aspect("equal")


def _side_text(fig, scene, overrides, x=0.01):
    text = _parameter_text(scene.shape, scene.params, overrides)
    fig.text(x, 0.98, f"{scene.shape.name}\n{text}", va="top", ha="left", fontsize=7,
             family="monospace")
    check, color = _check_text(scene)
    if check:
        fig.text(x, 0.02, check, va="bottom", ha="left", fontsize=7, color=color,
                 family="monospace")


def show(shape, params=None, *, views="3d", annotate=True, check=True, nodes=False,
         mesh=False, solver=None, response_L=5, ax=None, resolution=32, color=None,
         alpha=1.0, backend="matplotlib", title=None, **overrides):
    """Draw a shape with its parts, parameters and check results; see the module docstring.

    params      parameter values (None, a dict, Params or a flat vector).
    overrides   keyword parameter values layered on params, for previews:
                show(angle=1.2). The shape itself does not change. Use a
                params dict with dotted names for nested values:
                show({"rod2.length": 3.0}).
    views       "3d" (one panel) or "ortho" (front, side, top and 3D).
    annotate    label part lengths, placements and parameters.
    check       run check() and draw problems and gaps in place.
    nodes       overlay the solver's quadrature target nodes.
    mesh        draw the triangle edges.
    solver      a StokesObject for this shape: its nodes are used, and the
                center of reaction is marked if it last solved these
                parameters.
    ax          draw the 3D view into existing axes (views="3d" only).
    backend     "matplotlib" or "pyvista".

    Returns the 3D axes for views="3d", the figure for views="ortho", or a
    pyvista plotter.
    """
    merged = dict(params) if isinstance(params, dict) else (
        {} if params is None else None)
    if merged is None:
        if overrides:
            base = shape.full(params)
            from .shapes import _leaves

            merged = {path: value for path, value in _leaves(base)}
        else:
            merged = params
    if overrides:
        merged.update(overrides)
    scene = _Scene(shape, merged, resolution, check, nodes, solver, response_L)
    title = title or shape.name + (" (preview)" if overrides else "")
    if backend == "pyvista":
        return _show_pyvista(scene, annotate, mesh, overrides, title, color, alpha)
    if backend != "matplotlib":
        raise ValueError('backend must be "matplotlib" or "pyvista".')
    import matplotlib.pyplot as plt

    if views == "3d":
        if ax is None:
            fig = plt.figure(figsize=(8.5, 6.5))
            ax = fig.add_axes([0.25, 0.05, 0.72, 0.88], projection="3d")
            if annotate or check:
                _side_text(fig, scene, overrides)
        _draw_parts_3d(ax, scene, alpha=alpha, color=color, mesh=mesh)
        _annotate_3d(ax, scene, annotate)
        _frame_3d(ax, scene.low, scene.high)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=7)
        return ax
    if views != "ortho":
        raise ValueError('views must be "3d" or "ortho".')
    if ax is not None:
        raise ValueError('ax works only with views="3d".')
    fig = plt.figure(figsize=(13, 9))
    grid = fig.add_gridspec(2, 2, left=0.22, right=0.98, top=0.93, bottom=0.05)
    for k, view in enumerate(("front", "side", "top")):
        panel = fig.add_subplot(grid[k // 2, k % 2])
        a, b = _draw_projection(panel, scene, view, color=color, alpha=alpha, mesh=mesh)
        _annotate_projection(panel, scene, a, b, annotate)
    panel = fig.add_subplot(grid[1, 1], projection="3d")
    _draw_parts_3d(panel, scene, alpha=alpha, color=color, mesh=mesh)
    _annotate_3d(panel, scene, annotate)
    _frame_3d(panel, scene.low, scene.high)
    panel.legend(loc="upper right", fontsize=6)
    if annotate or check:
        _side_text(fig, scene, overrides)
    fig.suptitle(title)
    return fig


def sweep(shape, name, values, params=None, *, check=True, resolution=20, columns=None,
          backend="matplotlib"):
    """A strip of 3D thumbnails, one per value of the parameter name, on one scale.

    name is a parameter path such as "angle", "rod2.length" or a shared
    Param's name; vector parameters take vector values. Each title shows
    the value, in red with the first problem when check() fails. Returns
    the figure. Nothing is solved.
    """
    import matplotlib.pyplot as plt

    from .shapes import _leaves

    if backend != "matplotlib":
        raise ValueError('sweep draws with matplotlib only.')
    base = shape.full(params)
    known = dict(_leaves(base))
    if name not in known:
        raise KeyError(f"{shape.name} has no parameter {name!r}. Parameters: {sorted(known)}.")
    values = list(values)
    if not values:
        raise ValueError("sweep needs at least one value.")
    scenes = []
    for value in values:
        merged = dict(known)
        merged[name] = value
        scenes.append(_Scene(shape, merged, resolution, check, False, None, 5))
    low = np.min([s.low for s in scenes], axis=0)
    high = np.max([s.high for s in scenes], axis=0)
    columns = columns or min(len(values), 5)
    rows = -(-len(values) // columns)
    fig = plt.figure(figsize=(3.2 * columns, 3.4 * rows))
    for k, (value, scene) in enumerate(zip(values, scenes)):
        ax = fig.add_subplot(rows, columns, k + 1, projection="3d")
        _draw_parts_3d(ax, scene, label=False)
        _frame_3d(ax, low, high)
        ax.set_xticklabels([]), ax.set_yticklabels([]), ax.set_zticklabels([])
        ax.set_xlabel(""), ax.set_ylabel(""), ax.set_zlabel("")
        text = np.array2string(np.asarray(value, dtype=float), precision=3) \
            if np.ndim(value) else f"{float(value):.4g}"
        bad = scene.check is not None and not scene.check.ok
        title = f"{name} = {text}" + ("\n" + scene.check.problems[0][:48] if bad else "")
        ax.set_title(title, fontsize=8, color="tab:red" if bad else "black")
    fig.suptitle(f"{shape.name}: sweep of {name}")
    fig.tight_layout()
    return fig


def compare(shape, first=None, second=None, *, mode="overlay", labels=("first", "second"),
            views="3d", resolution=32, backend="matplotlib", check=False):
    """Compare two parameter sets of one shape.

    mode="overlay" draws first as a translucent gray ghost under second;
    mode="side" draws them side by side on the same scale. The parameters
    that differ are listed with their change. views="ortho" adds front,
    side and top projections (overlay mode). Returns the figure, or a
    pyvista plotter.
    """
    one = _Scene(shape, first, resolution, check, False, None, 5)
    two = _Scene(shape, second, resolution, check, False, None, 5)
    changes = _changes(shape, one.params, two.params)
    low, high = np.minimum(one.low, two.low), np.maximum(one.high, two.high)
    if backend == "pyvista":
        return _compare_pyvista(one, two, mode, labels, changes)
    if backend != "matplotlib":
        raise ValueError('backend must be "matplotlib" or "pyvista".')
    if mode not in ("overlay", "side"):
        raise ValueError('mode must be "overlay" or "side".')
    if views not in ("3d", "ortho"):
        raise ValueError('views must be "3d" or "ortho".')
    import matplotlib.pyplot as plt

    if mode == "side":
        fig = plt.figure(figsize=(13, 6))
        for k, (scene, label) in enumerate(((one, labels[0]), (two, labels[1]))):
            ax = fig.add_axes([0.2 + 0.4 * k, 0.05, 0.4, 0.85], projection="3d")
            _draw_parts_3d(ax, scene)
            _annotate_3d(ax, scene, True)
            _frame_3d(ax, low, high)
            ax.set_title(label)
    elif views == "3d":
        fig = plt.figure(figsize=(9, 6.5))
        ax = fig.add_axes([0.25, 0.05, 0.72, 0.88], projection="3d")
        _draw_parts_3d(ax, one, color="0.6", alpha=0.25, label=False)
        _draw_parts_3d(ax, two, alpha=0.9)
        _frame_3d(ax, low, high)
        ax.set_title(f"{labels[1]} over {labels[0]} (gray)")
    else:
        fig = plt.figure(figsize=(13, 9))
        grid = fig.add_gridspec(2, 2, left=0.22, right=0.98, top=0.93, bottom=0.05)
        for k, view in enumerate(("front", "side", "top")):
            ax = fig.add_subplot(grid[k // 2, k % 2])
            _draw_projection(ax, one, view, color="0.75", alpha=0.6)
            a, b = _draw_projection(ax, two, view, alpha=0.75)
            pad = 0.08 * max(one.size, two.size)
            ax.set_xlim(low[a] - pad, high[a] + pad)
            ax.set_ylim(low[b] - pad, high[b] + pad)
            ax.set_aspect("equal")
        ax = fig.add_subplot(grid[1, 1], projection="3d")
        _draw_parts_3d(ax, one, color="0.6", alpha=0.25, label=False)
        _draw_parts_3d(ax, two, alpha=0.9)
        _frame_3d(ax, low, high)
        fig.suptitle(f"{labels[1]} over {labels[0]} (gray)")
    fig.text(0.01, 0.98, f"{shape.name}: {labels[0]} -> {labels[1]}\n" + (
        "\n".join(changes) if changes else "no parameter changes"),
        va="top", ha="left", fontsize=7, family="monospace")
    return fig


def _changes(shape, first, second):
    from .shapes import _format, _leaves

    old = dict(_leaves(first))
    lines = []
    for path, value in _leaves(second):
        before = np.asarray(old[path])
        after = np.asarray(value)
        if not np.allclose(before, after, rtol=1e-12, atol=1e-14):
            lines.append(f"{path}: {_format(before)} -> {_format(after)}")
    return lines


# ---------------------------------------------------------------- pyvista


def _polydata(part):
    import pyvista

    faces = part["faces"]
    cells = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
    return pyvista.PolyData(part["points"], cells)


def _show_pyvista(scene, annotate, mesh, overrides, title, color, alpha):
    import pyvista

    plotter = pyvista.Plotter()
    for part in scene.parts:
        plotter.add_mesh(_polydata(part), color=color or part["color"], opacity=alpha,
                         show_edges=mesh, smooth_shading=True)
    points = [np.zeros(3), scene.centroid]
    names = ["origin", "centroid"]
    if scene.reaction is not None:
        points.append(scene.reaction)
        names.append("center of reaction")
    if len(scene.parts) > 1:
        for part in scene.parts:
            points.append(part["points"][np.argmax(part["points"][:, 2])])
            names.append(part["name"])
    plotter.add_point_labels(np.array(points), names, point_size=8, font_size=12)
    if annotate:
        for measure in scene.measures():
            plotter.add_mesh(pyvista.Line(measure["start"], measure["end"]), color="black",
                             line_width=2)
        for placed in scene.placements:
            if np.linalg.norm(placed["shift"]) > 1e-12:
                plotter.add_mesh(pyvista.Arrow(start=(0, 0, 0), direction=placed["shift"],
                                               scale=float(np.linalg.norm(placed["shift"]))),
                                 color="black")
            if placed["angle"] > 1e-9:
                arc = _arc(placed["axis"], placed["angle"], placed["shift"], 0.18 * scene.size)
                plotter.add_lines(np.repeat(arc, 2, axis=0)[1:-1], color="black", width=3)
    if scene.check is not None:
        for point, text in scene.check.locations:
            plotter.add_point_labels(point[None], [text], text_color="red", point_color="red",
                                     point_size=14)
        for pair, (a, b) in scene.check.closest.items():
            gap = scene.check.gaps[pair]
            near = scene.contact is not None and gap < scene.contact
            plotter.add_mesh(pyvista.Line(a, b), color="red" if near else "gray", line_width=3)
    if scene.nodes is not None:
        for nodes in scene.nodes.values():
            plotter.add_points(nodes, color="black", point_size=3)
    text = _parameter_text(scene.shape, scene.params, overrides)
    check, _ = _check_text(scene)
    plotter.add_text(f"{title}\n{text}" + (f"\n{check}" if check else ""), font_size=8,
                     position="upper_left")
    plotter.show_axes()
    return plotter


def _compare_pyvista(one, two, mode, labels, changes):
    import pyvista

    shape = (1, 2) if mode == "side" else (1, 1)
    plotter = pyvista.Plotter(shape=shape)
    if mode == "side":
        for k, scene in enumerate((one, two)):
            plotter.subplot(0, k)
            for part in scene.parts:
                plotter.add_mesh(_polydata(part), color=part["color"], smooth_shading=True)
            plotter.add_text(labels[k], font_size=10)
        plotter.link_views()
    else:
        for part in one.parts:
            plotter.add_mesh(_polydata(part), color="gray", opacity=0.25)
        for part in two.parts:
            plotter.add_mesh(_polydata(part), color=part["color"], smooth_shading=True)
        plotter.add_text(f"{labels[1]} over {labels[0]} (gray)\n" + "\n".join(changes),
                         font_size=8)
    return plotter
