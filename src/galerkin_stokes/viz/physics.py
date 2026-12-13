"""Plots of the physics behind a solve: tractions, flow fields and tensor structure.

Get a StokesFlow from a solver and plot from it, or call the solver's
plot methods, which make one for you:

    from galerkin_stokes.geometry import Rod
    from galerkin_stokes.solver import StokesObject
    solver = StokesObject(geometry=Rod(4.0, 0.4), response_L=6)
    flow = solver.flow()                      # one solve, reused by every plot
    flow.plot_traction("Uz")                  # color map of |t| on the surface
    flow.plot_traction("Ox", style="arrows")  # traction arrows for rotation about x
    flow.plot_flow("Uz", plane="xz")          # velocity slice with streamlines
    solver.plot_resistance()                  # heatmap of the 11x11 blocks
    solver.plot_principal_axes()              # A, B and C axes on the shape
    solver.plot_third_rank("G")               # G's vector, deviator and septor parts

Motions
    A motion is the body's velocity in fluid at rest. Give it as a name,
    "Ux", "Uy", "Uz" (translation), "Ox", "Oy", "Oz" (rotation about the
    solver origin), "E1" to "E5" (the five orthonormal strains of
    affine_modes), an index 0 to 10, an 11-vector of mode weights, or a
    dict with any of "U", "Omega" (3-vectors) and "E" (a symmetric 3x3
    rate of strain). For a body held still in an ambient flow, the
    disturbance is minus the flow of the matching motion.

Conventions
    traction() returns the traction the fluid exerts on the body, sigma . n,
    with n outward and the pressure vanishing at infinity. It integrates
    to the hydrodynamic force -R[:3] @ w, as in Kim and Karrila, F = -A . U.
    Velocities are those of the fluid; inside the body they equal the
    rigid or affine motion of the surface.

Everything here needs matplotlib; backend="pyvista" uses pyvista instead
for the 3D surface plots.
"""

import numpy as np

from galerkin_stokes.core.affine import affine_modes
from galerkin_stokes.core.harmonics import harmonics, product_sphere_rule

MODE_NAMES = ("Ux", "Uy", "Uz", "Ox", "Oy", "Oz", "E1", "E2", "E3", "E4", "E5")
_ALIASES = {"Omega_x": "Ox", "Omega_y": "Oy", "Omega_z": "Oz", "Wx": "Ox", "Wy": "Oy",
            "Wz": "Oz"}
FORCE_LABELS = ("Fx", "Fy", "Fz", "Lx", "Ly", "Lz", "S1", "S2", "S3", "S4", "S5")
_TRANSLATIONS, _GRADIENTS = affine_modes()


# ---------------------------------------------------------------- motions


def motion_weights(motion):
    """Convert a motion (name, index, 11-vector or dict) to 11 mode weights."""
    if isinstance(motion, str):
        name = _ALIASES.get(motion, motion)
        if name not in MODE_NAMES:
            raise ValueError(f"Unknown motion {motion!r}. Use one of {MODE_NAMES}, an index, "
                             "an 11-vector or a dict with U, Omega and E.")
        motion = MODE_NAMES.index(name)
    if isinstance(motion, (int, np.integer)):
        if not 0 <= motion < 11:
            raise ValueError("A motion index runs from 0 to 10.")
        weights = np.zeros(11)
        weights[motion] = 1.0
        return weights
    if isinstance(motion, dict):
        unknown = set(motion) - {"U", "Omega", "E"}
        if unknown:
            raise ValueError(f"Unknown motion keys {sorted(unknown)}; use U, Omega and E.")
        weights = np.zeros(11)
        weights[:3] = np.asarray(motion.get("U", np.zeros(3)), dtype=float)
        weights[3:6] = np.asarray(motion.get("Omega", np.zeros(3)), dtype=float)
        strain = np.asarray(motion.get("E", np.zeros((3, 3))), dtype=float)
        if not np.allclose(strain, strain.T) or abs(np.trace(strain)) > 1e-12 * (
                1 + np.abs(strain).max()):
            raise ValueError("E must be symmetric and trace-free.")
        weights[6:] = np.einsum("aij,ij->a", _GRADIENTS[6:], strain)
        return weights
    weights = np.asarray(motion, dtype=float)
    if weights.shape != (11,):
        raise ValueError("A motion vector has 11 entries: U, Omega and five strains.")
    return weights


def motion_label(motion):
    if isinstance(motion, str):
        return _ALIASES.get(motion, motion)
    if isinstance(motion, (int, np.integer)):
        return MODE_NAMES[motion]
    return "motion"


def boundary_velocity(points, weights):
    """Velocity of the affine motion with these mode weights at points."""
    gradient = np.einsum("a,aij->ij", weights, _GRADIENTS)
    return weights @ _TRANSLATIONS + points @ gradient.T


# ---------------------------------------------------------------- surface evaluation


def _tangent_frame(directions):
    axes = np.eye(3)[np.argmin(np.abs(directions), axis=1)]
    first = np.cross(directions, axes)
    first /= np.linalg.norm(first, axis=1)[:, None]
    return first, np.cross(directions, first)


class _Part:
    """One surface: its geometry, density coefficients and orientation."""

    def __init__(self, name, geometry, coefficients, params):
        self.name, self.geometry, self.params = name, geometry, params
        self.coefficients = coefficients              # (3 * modes, 11)
        modes = coefficients.shape[0] // 3
        self.response_L = int(round(np.sqrt(modes))) - 1
        self.response_modes = [(l, m) for l in range(self.response_L + 1)
                               for m in range(-l, l + 1)]
        directions, weights = product_sphere_rule(32)
        points, area = self.surface(directions)[:2]
        # Orient normals outward: the enclosed volume must be positive.
        self.sign = 1.0 if np.sum(weights * np.einsum("ij,ij->i", points, area)) > 0 else -1.0

    def points(self, directions):
        modes = list(self.geometry.harmonic_modes)
        values = harmonics(directions, modes) if modes else np.zeros((len(directions), 0))
        return np.asarray(self.geometry.points(directions, values, self.params), dtype=float)

    def surface(self, directions, step=1e-5):
        """Points, area vectors per solid angle (J n, outward) and unit normals."""
        first, second = _tangent_frame(directions)

        def at(offset):
            moved = directions + offset
            return self.points(moved / np.linalg.norm(moved, axis=1)[:, None])

        points = self.points(directions)
        d1 = (at(step * first) - at(-step * first)) / (2 * step)
        d2 = (at(step * second) - at(-step * second)) / (2 * step)
        area = np.cross(d1, d2) * getattr(self, "sign", 1.0)
        normals = area / np.linalg.norm(area, axis=1)[:, None]
        return points, area, normals

    def density(self, directions, weights):
        """Force per solid angle that the body exerts on the fluid."""
        basis = harmonics(directions, self.response_modes)
        coefficients = (self.coefficients @ weights).reshape(-1, 3)
        return basis @ coefficients


class StokesFlow:
    """Traction and flow field of one solve; see the module docstring.

    Make one with StokesObject.flow(params). quadrature_order sets the
    rule for field evaluation (default: about four times the solver's
    density degree, at least 48).
    """

    def __init__(self, solver, params=None, *, quadrature_order=None):
        geometry = solver.geometry
        state = solver.forward(params)
        self.solver, self.geometry = solver, geometry
        self.params = state["params"]
        self.resistance = state["resistance"]
        self.viscosity = solver.viscosity
        density = state["density"]
        if solver._multipart is not None:
            system = solver._multipart
            size = 3 * system.modes
            self.parts = [_Part(name, view, density[i * size:(i + 1) * size], self.params)
                          for i, (name, view) in enumerate(zip(system.names, system.views))]
        else:
            self.parts = [_Part(getattr(geometry, "name", "body"), geometry, density,
                                self.params)]
        response_L = self.parts[0].response_L
        self.quadrature_order = int(quadrature_order or max(48, 4 * response_L + 8))
        directions, weights = product_sphere_rule(self.quadrature_order)
        self._rule = []
        for part in self.parts:
            points, area, normals = part.surface(directions)
            self._rule.append((directions, weights, points, area, normals))
        every = np.vstack([rule[2] for rule in self._rule])
        self.center = (every.min(axis=0) + every.max(axis=0)) / 2
        self.size = float(np.ptp(every, axis=0).max())
        # Typical spacing of the field rule on the physical surface.
        self.spacing = float(max(
            np.sqrt(4 * np.pi * np.median(np.linalg.norm(area, axis=1)))
            for _, _, _, area, _ in self._rule) / self.quadrature_order * np.sqrt(2))
        self._interior = {}

    # Interior pressure fixes the traction's normal part. The single layer
    # carries a free multiple of J n per part (the pressure null density),
    # which changes only the pressure inside that part.

    def _interior_pressure(self, part_index, weights):
        key = (part_index, weights.tobytes())
        if key not in self._interior:
            directions, rule, points, area, normals = self._rule[part_index]
            inside = self._deep_point(part_index)
            q = self.parts[part_index].density(directions, weights)
            r = inside - points
            distance = np.linalg.norm(r, axis=1)
            self._interior[key] = float(np.sum(rule * np.einsum("ij,ij->i", r, q)
                                               / distance**3) / (4 * np.pi))
        return self._interior[key]

    def _deep_point(self, part_index):
        if ("deep", part_index) not in self._interior:
            from scipy.spatial import cKDTree

            _, _, points, _, normals = self._rule[part_index]
            tree = cKDTree(points)
            sample = np.linspace(0, len(points) - 1, 400).astype(int)
            best, best_depth = None, -1.0
            for scale in np.geomspace(1e-3, 1, 24) * self.size:
                candidates = points[sample] - scale * normals[sample]
                depth, _ = tree.query(candidates)
                inside = self._inside_part(part_index, candidates)
                depth = np.where(inside, depth, -1)
                k = int(np.argmax(depth))
                if depth[k] > best_depth:
                    best, best_depth = candidates[k], depth[k]
            self._interior[("deep", part_index)] = best
        return self._interior[("deep", part_index)]

    def _inside_part(self, part_index, queries):
        """Winding number of the part around each query point, thresholded at 1/2.

        The smooth rule is exact away from the surface. Within two node
        spacings the side of the nearest node's tangent plane decides.
        """
        from scipy.spatial import cKDTree

        _, rule, points, area, normals = self._rule[part_index]
        queries = np.asarray(queries, dtype=float).reshape(-1, 3)
        out = np.zeros(len(queries), dtype=bool)
        distance, nearest = cKDTree(points).query(queries)
        close = distance < 2 * self.spacing
        far = np.flatnonzero(~close)
        for start in range(0, len(far), 256):
            rows = far[start:start + 256]
            r = points[None] - queries[rows, None]
            solid = np.einsum("s,qsi,si,qs->q", rule, r, area,
                              1 / np.linalg.norm(r, axis=-1) ** 3) / (4 * np.pi)
            out[rows] = solid > 0.5
        side = np.einsum("ij,ij->i", queries[close] - points[nearest[close]],
                         normals[nearest[close]])
        out[close] = side < 0
        return out

    # Public evaluation.

    def traction(self, motion, resolution=32, part=None):
        """Traction on the body for a motion, on a surface mesh.

        Returns a dict with points, faces, traction (sigma . n per area),
        normals, normal (t . n), tangential (|t - (t . n) n|) and magnitude,
        all parts stacked. part selects one composite part by name.
        """
        from galerkin_stokes.geometry.shapes import _sphere_mesh

        weights = motion_weights(motion)
        directions, faces = _sphere_mesh(resolution)
        out = {key: [] for key in ("points", "faces", "traction", "normals")}
        offset = 0
        for index, item in enumerate(self.parts):
            if part is not None and item.name != part:
                continue
            points, area, normals = item.surface(directions)
            jacobian = np.linalg.norm(area, axis=1)
            q = item.density(directions, weights)
            pressure = self._interior_pressure(index, weights)
            traction = -q / jacobian[:, None] - pressure * normals
            # Orient faces outward like Shape.mesh.
            part_faces = faces if item.sign > 0 else faces[:, ::-1]
            out["points"].append(points)
            out["faces"].append(part_faces + offset)
            out["traction"].append(traction)
            out["normals"].append(normals)
            offset += len(points)
        if not out["points"]:
            raise KeyError(f"No part {part!r}. Parts are {[p.name for p in self.parts]}.")
        out = {key: np.vstack(value) for key, value in out.items()}
        t, n = out["traction"], out["normals"]
        out["normal"] = np.einsum("ij,ij->i", t, n)
        out["tangential"] = np.linalg.norm(t - out["normal"][:, None] * n, axis=1)
        out["magnitude"] = np.linalg.norm(t, axis=1)
        return out

    def force(self, motion):
        """Hydrodynamic force and torque about the solver origin, from the traction."""
        weights = motion_weights(motion)
        force, torque = np.zeros(3), np.zeros(3)
        for index, (directions, rule, points, area, normals) in enumerate(self._rule):
            q = self.parts[index].density(directions, weights)
            p = self._interior_pressure(index, weights)
            density = -q - p * area
            force += rule @ density
            torque += rule @ np.cross(points, density)
        return force, torque

    def inside(self, points):
        """True for points inside the body (any part)."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        result = np.zeros(len(points), dtype=bool)
        for index in range(len(self.parts)):
            result |= self._inside_part(index, points)
        return result

    def velocity(self, points, motion, *, near=2.0):
        """Fluid velocity at points for a motion.

        Inside the body the velocity is the body's own motion. Within
        near node spacings of the surface the smooth quadrature loses
        accuracy, so the velocity there is interpolated along the normal
        between the exact surface velocity and a point near spacings out.
        """
        from scipy.spatial import cKDTree

        points = np.asarray(points, dtype=float)
        shape = points.shape
        points = points.reshape(-1, 3)
        weights = motion_weights(motion)
        result = np.zeros_like(points)
        inside = self.inside(points)
        result[inside] = boundary_velocity(points[inside], weights)
        surface = np.vstack([rule[2] for rule in self._rule])
        normals = np.vstack([rule[4] for rule in self._rule])
        distance, _ = cKDTree(surface).query(points)
        # Far points use the field rule; points within 2 near spacings use a
        # rule three times finer, and the last near / 3 spacings blend to
        # the exact wall velocity.
        middle = (distance < 2 * near * self.spacing) & ~inside
        far = ~middle & ~inside
        result[far] = self._far_velocity(points[far], weights)
        if np.any(middle):
            fine = self._fine_rule()
            fine_surface = np.vstack([rule[2] for rule in fine])
            fine_normals = np.vstack([rule[4] for rule in fine])
            threshold = near * self.spacing / 3
            distance, nearest = cKDTree(fine_surface).query(points[middle])
            rows = np.flatnonzero(middle)
            close = distance < threshold
            result[rows[~close]] = self._far_velocity(points[rows[~close]], weights, fine)
            if np.any(close):
                base, normal = fine_surface[nearest[close]], fine_normals[nearest[close]]
                height = np.einsum("ij,ij->i", points[rows[close]] - base,
                                   normal).clip(0, None)
                wall = boundary_velocity(base, weights)
                outer = self._far_velocity(base + threshold * normal, weights, fine)
                fraction = (height / threshold)[:, None]
                result[rows[close]] = wall + fraction * (outer - wall)
        return result.reshape(shape)

    def _fine_rule(self):
        if not hasattr(self, "_fine"):
            directions, weights = product_sphere_rule(3 * self.quadrature_order)
            self._fine = [(directions, weights, *part.surface(directions))
                          for part in self.parts]
        return self._fine

    def pressure(self, points, motion, *, near=2.0):
        """Fluid pressure at points outside the body, vanishing at infinity.

        Points within 2 near node spacings of the surface use a rule three
        times finer. Points within near / 3 spacings, and inside the body,
        are NaN.
        """
        from scipy.spatial import cKDTree

        points = np.asarray(points, dtype=float).reshape(-1, 3)
        weights = motion_weights(motion)
        surface = np.vstack([rule[2] for rule in self._rule])
        distance, _ = cKDTree(surface).query(points)
        inside = self.inside(points)
        middle = (distance < 2 * near * self.spacing) & ~inside
        result = np.full(len(points), np.nan)
        far = ~middle & ~inside
        result[far] = self._pressure(points[far], weights, self._rule)
        if np.any(middle):
            fine = self._fine_rule()
            fine_surface = np.vstack([rule[2] for rule in fine])
            distance, _ = cKDTree(fine_surface).query(points[middle])
            rows = np.flatnonzero(middle)[distance >= near * self.spacing / 3]
            result[rows] = self._pressure(points[rows], weights, fine)
        return result

    def _pressure(self, points, weights, rules):
        total = np.zeros(len(points))
        for index, (directions, rule, surface, area, normals) in enumerate(rules):
            q = self.parts[index].density(directions, weights)
            for start in range(0, len(points), 256):
                r = points[start:start + 256, None] - surface[None]
                distance = np.linalg.norm(r, axis=-1)
                total[start:start + 256] += np.einsum(
                    "s,qsi,si,qs->q", rule, r, q, 1 / distance**3) / (4 * np.pi)
        return total

    def _far_velocity(self, points, weights, rules=None):
        prefactor = 1 / (8 * np.pi * self.viscosity)
        total = np.zeros((len(points), 3))
        for index, (directions, rule, surface, area, normals) in enumerate(rules or self._rule):
            q = rule[:, None] * self.parts[index].density(directions, weights)
            for start in range(0, len(points), 256):
                r = points[start:start + 256, None] - surface[None]
                distance = np.linalg.norm(r, axis=-1)
                distance = np.maximum(distance, 1e-12)
                inverse = 1 / distance
                along = np.einsum("qsi,si->qs", r, q)
                total[start:start + 256] += prefactor * (
                    np.einsum("qs,si->qi", inverse, q)
                    + np.einsum("qs,qsi->qi", along * inverse**3, r))
        return total

    # Plots.

    def plot_traction(self, motion="Uz", *, style="color", component="magnitude",
                      ax=None, resolution=32, arrows=8, arrow_scale=None, cmap=None,
                      backend="matplotlib", colorbar=True):
        """Traction on the surface for a motion.

        style "color" colors the surface by component ("magnitude",
        "normal", "tangential", "x", "y" or "z"); "arrows" draws traction
        vectors on a plain surface; "both" does both. arrows sets the
        arrow grid (latitude rings). Returns the axes (or pyvista plotter).
        """
        if style not in ("color", "arrows", "both"):
            raise ValueError('style must be "color", "arrows" or "both".')
        data = self.traction(motion, resolution)
        values = _component(data, component)
        signed = component in ("normal", "x", "y", "z")
        cmap = cmap or ("RdBu_r" if signed else "viridis")
        label = f"{motion_label(motion)}: traction {component}"
        arrow_data = self.traction(motion, arrows) if style != "color" else None
        if arrow_data is not None:
            arrow_data = _drop_poles(arrow_data, arrows, len(self.parts))
        if backend == "pyvista":
            return _pyvista_traction(data, values if style != "arrows" else None, arrow_data,
                                     cmap, label, signed, arrow_scale, self.size)
        _check_backend(backend)
        import matplotlib.pyplot as plt

        if ax is None:
            ax = plt.figure().add_subplot(projection="3d")
        if style == "arrows":
            _trisurf(ax, data["points"], data["faces"], color="0.85", alpha=0.5)
        else:
            mappable = _trisurf(ax, data["points"], data["faces"], values=values, cmap=cmap,
                                signed=signed)
            if colorbar:
                plt.colorbar(mappable, ax=ax, shrink=0.6, label=f"traction {component}")
        if arrow_data is not None:
            vectors = arrow_data["traction"]
            scale = arrow_scale or 0.15 * self.size / max(np.abs(vectors).max(), 1e-300)
            p = arrow_data["points"]
            ax.quiver(p[:, 0], p[:, 1], p[:, 2], *(scale * vectors).T, color="k",
                      linewidth=0.7, arrow_length_ratio=0.3)
        _equal_3d(ax, data["points"])
        ax.set_title(label)
        return ax

    def plot_flow(self, motion="Uz", *, plane="xz", offset=0.0, extent=None, n=80,
                  streamlines=True, color="speed", ax=None, near=2.0, cmap="viridis",
                  colorbar=True, frame="lab"):
        """Velocity on a plane slice for a motion, with streamlines.

        plane is "xy", "xz" or "yz", at the given offset along the third
        axis. extent is (low, high) along both plane axes, by default
        twice the body size around its center. color is "speed" or
        "pressure", or None for streamlines alone. frame="body" subtracts
        the body's own rigid velocity, which shows the flow as seen
        riding on the body. Returns the matplotlib axes.
        """
        import matplotlib.pyplot as plt

        axes = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
        if plane not in axes:
            raise ValueError('plane must be "xy", "xz" or "yz".')
        a, b, c = axes[plane]
        if extent is None:
            half = self.size
            extent = ((self.center[a] - half, self.center[a] + half),
                      (self.center[b] - half, self.center[b] + half))
        elif np.ndim(extent) == 1:
            extent = (tuple(extent), tuple(extent))
        u = np.linspace(*extent[0], n)
        v = np.linspace(*extent[1], n)
        U, V = np.meshgrid(u, v)
        points = np.zeros((n * n, 3))
        points[:, a], points[:, b], points[:, c] = U.ravel(), V.ravel(), offset
        weights = motion_weights(motion)
        velocity = self.velocity(points, weights, near=near)
        if frame == "body":
            velocity = velocity - boundary_velocity(points, weights)
        elif frame != "lab":
            raise ValueError('frame must be "lab" or "body".')
        inside = self.inside(points).reshape(n, n)
        ua = np.ma.masked_array(velocity[:, a].reshape(n, n), inside)
        ub = np.ma.masked_array(velocity[:, b].reshape(n, n), inside)
        if ax is None:
            ax = plt.figure().add_subplot()
        if color is not None:
            if color == "speed":
                field = np.linalg.norm(velocity, axis=1).reshape(n, n)
                label = "speed"
            elif color == "pressure":
                field = self.pressure(points, weights, near=near).reshape(n, n)
                label = "pressure / (viscosity x rate)"
            else:
                raise ValueError('color must be "speed", "pressure" or None.')
            field = np.ma.masked_invalid(np.ma.masked_array(field, inside))
            mesh = ax.pcolormesh(U, V, field, cmap=cmap, shading="nearest")
            if colorbar:
                plt.colorbar(mesh, ax=ax, label=label)
        if streamlines:
            ax.streamplot(u, v, ua, ub, color="w" if color else "k", linewidth=0.7,
                          density=1.2, arrowsize=0.8)
        for segment in self._section(plane, offset):
            ax.plot(segment[:, 0], segment[:, 1], color="k", linewidth=1.2)
        ax.set_aspect("equal")
        ax.set_xlim(*extent[0]), ax.set_ylim(*extent[1])
        names = "xyz"
        ax.set_xlabel(names[a]), ax.set_ylabel(names[b])
        ax.set_title(f"{motion_label(motion)}: flow in the {plane} plane at "
                     f"{names[c]} = {offset:g}" + (" (body frame)" if frame == "body" else ""))
        return ax

    def _section(self, plane, offset, resolution=64):
        """Line segments where the surface crosses the plane."""
        from galerkin_stokes.geometry.shapes import _sphere_mesh

        a, b, c = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}[plane]
        directions, faces = _sphere_mesh(resolution)
        segments = []
        for part in self.parts:
            points = part.points(directions)
            height = points[:, c] - offset
            for face in faces:
                h = height[face]
                if h.min() > 0 or h.max() < 0:
                    continue
                crossings = []
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    hi, hj = h[i], h[j]
                    if (hi > 0) != (hj > 0) and hi != hj:
                        s = hi / (hi - hj)
                        p = points[face[i]] + s * (points[face[j]] - points[face[i]])
                        crossings.append(p[[a, b]])
                if len(crossings) == 2:
                    segments.append(np.array(crossings))
        return segments


def _component(data, component):
    if component in ("magnitude", "normal", "tangential"):
        return data[component]
    if component in ("x", "y", "z"):
        return data["traction"][:, "xyz".index(component)]
    raise ValueError('component is "magnitude", "normal", "tangential", "x", "y" or "z".')


def _drop_poles(data, rings, parts):
    """Keep one arrow per latitude-longitude node, without the crowded poles."""
    count = len(data["points"]) // parts
    keep = np.ones(len(data["points"]), dtype=bool)
    for k in range(parts):
        keep[k * count] = keep[(k + 1) * count - 1] = False
    return {key: value[keep] for key, value in data.items() if key != "faces"}


# ---------------------------------------------------------------- drawing helpers


def _check_backend(backend):
    if backend != "matplotlib":
        raise ValueError('backend must be "matplotlib" or "pyvista".')


def _trisurf(ax, points, faces, *, values=None, cmap="viridis", color="tan", alpha=1.0,
             signed=False):
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors

    surface = ax.plot_trisurf(points[:, 0], points[:, 1], points[:, 2], triangles=faces,
                              color=color, alpha=alpha, linewidth=0, shade=values is None)
    if values is None:
        return surface
    face_values = values[faces].mean(axis=1)
    if signed:
        bound = np.abs(face_values).max() or 1.0
        norm = mcolors.Normalize(-bound, bound)
    else:
        norm = mcolors.Normalize(face_values.min(), face_values.max())
    surface.set_array(face_values)
    surface.set_cmap(cmap)
    surface.set_norm(norm)
    return plt.cm.ScalarMappable(norm=norm, cmap=cmap)


def _equal_3d(ax, points):
    low, high = points.min(axis=0), points.max(axis=0)
    center, half = (low + high) / 2, (high - low).max() / 2
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")


def _pyvista_traction(data, values, arrows, cmap, label, signed, arrow_scale, size):
    import pyvista

    cells = np.hstack([np.full((len(data["faces"]), 1), 3), data["faces"]]).ravel()
    mesh = pyvista.PolyData(data["points"], cells)
    plotter = pyvista.Plotter()
    if values is None:
        plotter.add_mesh(mesh, color="lightgray", opacity=0.6)
    else:
        mesh.point_data[label] = values
        limits = (-np.abs(values).max(), np.abs(values).max()) if signed else None
        plotter.add_mesh(mesh, scalars=label, cmap=cmap, clim=limits)
    if arrows is not None:
        vectors = arrows["traction"]
        scale = arrow_scale or 0.15 * size / max(np.abs(vectors).max(), 1e-300)
        cloud = pyvista.PolyData(arrows["points"])
        cloud["traction"] = vectors * scale
        plotter.add_mesh(cloud.glyph(orient="traction", scale="traction", factor=1.0),
                         color="black")
    plotter.add_title(label)
    return plotter


# ---------------------------------------------------------------- tensor structure


def irreducible_parts(tensor):
    """Split a rank-3 tensor T_ijk, symmetric trace-free in ij, into SO(3) parts.

    G and H (and G_tilde, H_tilde after moving the pair first) have this
    form, a 5 x 3 = 15 dimensional space that splits as 3 + 5 + 7:

        vector     v_i = T_ijj                          (ell = 1)
        deviator   D_il = sym(eps_ljk T_ijk)            (ell = 2)
        septor     S = symmetric trace-free part of T   (ell = 3)

    Returns a dict with those, the three parts of T itself ("vector_part",
    "deviator_part", "septor_part", which sum to T and are orthogonal), and
    "norms" with the Frobenius norm of each part. The deviator of a true
    tensor is a pseudotensor and vice versa.
    """
    from galerkin_stokes.optimizer.objectives import EPS

    eps = np.asarray(EPS._array)
    T = np.asarray(tensor, dtype=float)
    if T.shape != (3, 3, 3):
        raise ValueError("Expected a 3x3x3 tensor.")
    if not np.allclose(T, T.swapaxes(0, 1), atol=1e-10 * (1 + np.abs(T).max())):
        raise ValueError("The first two indices must be symmetric; move the pair first "
                         "(G_tilde.transpose(1, 2, 0)).")
    delta = np.eye(3)
    vector = np.einsum("ijj->i", T)
    vector_part = 0.3 * (np.einsum("ik,j->ijk", delta, vector)
                         + np.einsum("jk,i->ijk", delta, vector)
                         - 2 / 3 * np.einsum("ij,k->ijk", delta, vector))
    symmetric = (T + T.transpose(0, 2, 1) + T.transpose(1, 0, 2) + T.transpose(1, 2, 0)
                 + T.transpose(2, 0, 1) + T.transpose(2, 1, 0)) / 6
    trace = np.einsum("iik->k", symmetric)
    septor = symmetric - (np.einsum("ij,k->ijk", delta, trace)
                          + np.einsum("ik,j->ijk", delta, trace)
                          + np.einsum("jk,i->ijk", delta, trace)) / 5
    deviator_part = T - vector_part - septor
    deviator = np.einsum("ljk,ijk->il", eps, T)
    deviator = (deviator + deviator.T) / 2
    return {"vector": vector, "deviator": deviator, "septor": septor,
            "vector_part": vector_part, "deviator_part": deviator_part, "septor_part": septor,
            "norms": {"vector": float(np.linalg.norm(vector_part)),
                      "deviator": float(np.linalg.norm(deviator_part)),
                      "septor": float(np.linalg.norm(septor)),
                      "total": float(np.linalg.norm(T))}}


def directional(tensor, directions):
    """T contracted with n on every index, for each unit direction n."""
    T = np.asarray(tensor, dtype=float)
    if not 1 <= T.ndim <= 4 or any(n != 3 for n in T.shape):
        raise ValueError("Expected a Cartesian tensor of rank 1 to 4.")
    letters = "ijkl"[:T.ndim]
    signature = letters + "," + ",".join(f"n{c}" for c in letters) + "->n"
    return np.einsum(signature, T, *([directions] * T.ndim))


def plot_glyph(tensor, *, ax=None, center=(0.0, 0.0, 0.0), size=1.0, resolution=40,
               title=None, backend="matplotlib"):
    """Directional glyph of a tensor of rank 1 to 4.

    The glyph is the surface r(n) = |f(n)| n with f(n) = T contracted with
    n on every index, colored red where f > 0 and blue where f < 0,
    scaled so its largest radius is size. For a rank-3 coupling such as G,
    f(n) = G_ijk n_i n_j n_k is the normal stresslet along n caused by
    translating along n. Returns the axes (or pyvista plotter).
    """
    from galerkin_stokes.geometry.shapes import _sphere_mesh

    directions, faces = _sphere_mesh(resolution)
    values = directional(tensor, directions)
    largest = np.abs(values).max()
    radius = np.abs(values) / largest * size if largest > 0 else np.zeros(len(values))
    points = np.asarray(center) + radius[:, None] * directions
    if backend == "pyvista":
        import pyvista

        cells = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
        mesh = pyvista.PolyData(points, cells)
        mesh.point_data["f(n)"] = values
        plotter = pyvista.Plotter()
        plotter.add_mesh(mesh, scalars="f(n)", cmap="RdBu_r", clim=(-largest, largest))
        if title:
            plotter.add_title(title)
        return plotter
    _check_backend(backend)
    import matplotlib.pyplot as plt

    if ax is None:
        ax = plt.figure().add_subplot(projection="3d")
    _trisurf(ax, points, faces, values=values, cmap="RdBu_r", signed=True)
    _equal_3d(ax, np.vstack([points, np.asarray(center) + size * np.eye(3),
                             np.asarray(center) - size * np.eye(3)]))
    if title:
        ax.set_title(title)
    return ax


def _axes_on_shape(ax, geometry, params, origin, vectors, values, colors, labels, length):
    geometry._draw(params, ax=ax, alpha=0.25, color="0.7")
    largest = np.abs(values).max() or 1.0
    for vector, value, color, label in zip(vectors, values, colors, labels):
        half = length * abs(value) / largest * np.asarray(vector)
        start, end = origin - half, origin + half
        ax.plot(*np.stack([start, end]).T, color=color, linewidth=2.5, label=label)
    ax.scatter(*origin, color="k", s=12)
    ax.legend(loc="upper left", fontsize=7)


def _principal(matrix):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return values, vectors.T


def plot_principal_axes(solver, params=None, tensors=("A", "B", "C"), *, fig=None,
                        origin="reaction"):
    """Principal axes of A, B and C on the shape, one 3D panel each.

    Axes pass through the tensor origin (the center of reaction by
    default) with half-lengths proportional to the eigenvalues. A and C
    axes are the directions of least and most drag. B is symmetric about
    the center of reaction: its eigenvectors are screw axes, along which
    rotation produces force along the same axis. Red marks a positive
    eigenvalue (right-handed coupling) and blue a negative one.
    Returns the figure.
    """
    import matplotlib.pyplot as plt

    named = solver.tensors(params, origin=origin)
    params = solver.geometry.full(params) if hasattr(solver.geometry, "full") else params
    fig = fig or plt.figure(figsize=(4.5 * len(tensors), 4.5))
    length = 0.6 * _extent(solver.geometry, params)
    for k, name in enumerate(tensors):
        ax = fig.add_subplot(1, len(tensors), k + 1, projection="3d")
        values, vectors = _principal(named[name])
        scale = np.abs(np.asarray(named["A"])).max() * length
        if name in ("B", "B_tilde") and np.abs(values).max() < 1e-8 * scale:
            solver.geometry._draw(params, ax=ax, alpha=0.25, color="0.7")
            ax.set_title(f"{name} = 0: no translation-rotation coupling")
            continue
        if name in ("B", "B_tilde"):
            colors = ["tab:red" if v > 0 else "tab:blue" for v in values]
        else:
            colors = ["tab:orange", "tab:green", "tab:purple"]
        labels = [f"{value:+.3g} ({_axis_text(vector)})" for value, vector in zip(values, vectors)]
        _axes_on_shape(ax, solver.geometry, params, named["origin_point"], vectors, values,
                       colors, labels, length)
        ax.set_title(f"{name}: {'screw' if name.startswith('B') else 'principal'} axes")
    fig.tight_layout()
    return fig


def _axis_text(vector):
    vector = vector * np.sign(vector[np.argmax(np.abs(vector))])
    return " ".join(f"{c:+.2f}" for c in vector)


def _extent(geometry, params):
    vertices, _ = geometry.mesh(params, 16)
    return float(np.ptp(vertices, axis=0).max()) / 2


def plot_third_rank(solver, name="G", params=None, *, fig=None, origin="reaction"):
    """Irreducible structure of G, H (or the tilde blocks): glyph, axes and norms.

    Three panels: the directional glyph of the tensor (only its vector
    and septor parts contribute), the vector part as an arrow with the
    deviator's principal axes on the shape, and the share of each part
    in the squared norm. Returns the figure.
    """
    import matplotlib.pyplot as plt

    if name not in ("G", "H", "G_tilde", "H_tilde"):
        raise ValueError('name is "G", "H", "G_tilde" or "H_tilde".')
    named = solver.tensors(params, origin=origin)
    tensor = np.asarray(named[name])
    if name.endswith("tilde"):
        tensor = tensor.transpose(1, 2, 0)        # move the strain pair first
    parts = irreducible_parts(tensor)
    params = solver.geometry.full(params) if hasattr(solver.geometry, "full") else params
    fig = fig or plt.figure(figsize=(14, 4.5))
    length = 0.6 * _extent(solver.geometry, params)
    center = named["origin_point"]

    ax = fig.add_subplot(1, 3, 1, projection="3d")
    plot_glyph(tensor, ax=ax, title=f"{name}: f(n) = {name}_ijk n_i n_j n_k")

    ax = fig.add_subplot(1, 3, 2, projection="3d")
    values, vectors = _principal(parts["deviator"])
    labels = [f"deviator {value:+.3g}" for value in values]
    _axes_on_shape(ax, solver.geometry, params, center, vectors, values,
                   ["tab:red" if v > 0 else "tab:blue" for v in values], labels, length)
    vector = parts["vector"]
    if np.linalg.norm(vector) > 0:
        arrow = length * vector / np.linalg.norm(vector)
        ax.quiver(*center, *arrow, color="k", linewidth=2, arrow_length_ratio=0.15)
    ax.set_title(f"{name}: vector |v| = {np.linalg.norm(vector):.3g} and deviator axes")

    ax = fig.add_subplot(1, 3, 3)
    norms = parts["norms"]
    total = norms["total"] ** 2 or 1.0
    keys = ("vector", "deviator", "septor")
    ax.bar(["vector (l=1)", "deviator (l=2)", "septor (l=3)"],
           [norms[k] ** 2 / total for k in keys], color=["0.3", "tab:purple", "tab:orange"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of |T|^2")
    ax.set_title(f"{name}: |T| = {norms['total']:.3g}")
    fig.tight_layout()
    return fig


def plot_resistance(solver, params=None, *, ax=None, origin="reaction", dimensionless=True,
                    rigid_only=False, annotate=True, cmap="RdBu_r"):
    """Heatmap of the 11x11 resistance matrix with its Kim-Karrila blocks labeled.

    The matrix is divided by viscosity and taken about the center of
    reaction (or origin). dimensionless divides each entry by a**(k_i +
    k_j - 1), where a is the equal-volume radius and k counts rotation
    or strain indices, so blocks of different units share one color
    scale. rigid_only shows the 6x6 rigid block. Returns the axes.
    """
    import matplotlib.pyplot as plt

    named = solver.tensors(params, origin=origin)
    matrix = np.asarray(named["R"])
    title = "R / viscosity"
    if dimensionless:
        radius = (3 * named["volume"] / (4 * np.pi)) ** (1 / 3)
        k = np.array([0] * 3 + [1] * 8)
        matrix = matrix / radius ** (k[:, None] + k[None, :] - 1)
        title = "R / (viscosity a^(k_i + k_j - 1)), a = equal-volume radius"
    size = 6 if rigid_only else 11
    matrix = matrix[:size, :size]
    if ax is None:
        ax = plt.figure(figsize=(6.5, 5.5)).add_subplot()
    bound = np.abs(matrix).max() or 1.0
    image = ax.imshow(matrix, cmap=cmap, vmin=-bound, vmax=bound)
    plt.colorbar(image, ax=ax, shrink=0.8)
    ax.set_xticks(range(size), MODE_NAMES[:size], rotation=90)
    ax.set_yticks(range(size), FORCE_LABELS[:size])
    ax.set_xlabel("motion")
    ax.set_ylabel("force, torque, stresslet")
    for edge in (2.5, 5.5):
        if edge < size - 1:
            ax.axhline(edge, color="k", linewidth=1)
            ax.axvline(edge, color="k", linewidth=1)
    blocks = {"A": (0, 0), "B_tilde": (0, 3), "G_tilde": (0, 6), "B": (3, 0), "C": (3, 3),
              "H_tilde": (3, 6), "G": (6, 0), "H": (6, 3), "M": (6, 6)}
    for label, (row, column) in blocks.items():
        if row < size and column < size:
            ax.text(column - 0.4, row - 0.15, label.replace("_tilde", "~"), fontsize=8,
                    fontweight="bold", va="top")
    if annotate and size <= 6:
        for i in range(size):
            for j in range(size):
                ax.text(j, i + 0.25, f"{matrix[i, j]:.2g}", ha="center", fontsize=6)
    ax.set_title(title, fontsize=9)
    return ax


__all__ = ["StokesFlow", "MODE_NAMES", "motion_weights", "boundary_velocity",
           "irreducible_parts", "directional", "plot_glyph", "plot_principal_axes",
           "plot_third_rank", "plot_resistance"]
