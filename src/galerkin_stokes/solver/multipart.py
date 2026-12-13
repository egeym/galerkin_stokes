"""Galerkin solve for rigidly connected parts (a shapes.Composite).

Each part has its own density expansion on its own copy of the sphere.
K is block structured. Diagonal blocks are each part's singular self
interaction, assembled by an ordinary StokesObject on that part. The
off-diagonal blocks couple distinct surfaces, so their kernel is smooth
and the outer product rule integrates it directly. The parts move as one
rigid body, so the eleven affine modes and the 11x11 resistance are those
of the whole aggregate. Each part keeps its own pressure null density,
because the single layer of J n vanishes everywhere, so the gauge is
block diagonal.

Targets within a few node spacings of another part see a nearly singular
integrand there, which the smooth rule resolves poorly; near contact
the matrix even loses positive definiteness. Their inner integrals are
recomputed with a graded polar rule about the closest point (see
nearfield.py), so parts can nearly touch.

With many parts the cross blocks are never formed: conjugate gradients
solve the system, and a GPU direct sum (CUDA or JAX) or FMM3D's fast
multipole method applies the cross interactions (see matrix_free.py). Choose with the multipart options of
StokesObject:

    cross            "auto", "dense" or "matrix_free". "auto" is dense
                     while the dense matrices fit in memory: dense is
                     faster at moderate sizes (27 spheres at response_L 4:
                     2.6 s vs 3.4 s; 64: 11 s vs 16 s), matrix-free
                     needs memory linear in the part count
    engine           matrix-free field engine: "auto", "cuda" (a CUDA
                     direct sum through CuPy), "jax" (the same in JAX) or
                     "fmm3d" (FMM3D's fast multipole method); "auto" takes
                     cuda, then jax on a GPU, then fmm3d, then jax on CPU
    matrix_free_parts  part count from which "auto" is matrix-free; None
                     (default) decides by memory: matrix-free once the
                     dense matrices would take over half the available
                     memory or 4 GB
    fmm_eps          FMM3D precision (1e-10)
    cuda_real        cuda engine arithmetic: "double" (default), "float"
                     (double sums), or "compensated" (float arithmetic and
                     TwoSum-compensated float sums: 22-26x faster on a
                     laptop GPU, about 1e-7 relative, so pair it with a
                     tolerance near 1e-6)
    tolerance        relative CG residual (1e-10)
    max_iterations   CG iteration limit (500)
    near_distance    near-target radius in node spacings of the source
                     part; 0 turns the near quadrature off (4)
    near_points      polar rule size, radial and azimuthal (48)

The shape Jacobian follows the single-body formula
dR = C^T dD + dD^T C - C^T dK C. Self blocks use each part solver's
kernel contraction; dense cross blocks and the near corrections are
differentiated by JAX, the matrix-free cross term by velocity gradients
from the same engine.
The near rules are held fixed under differentiation, so the Jacobian is
exact for the corrected quadrature at the current shape.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_solve

jax.config.update("jax_enable_x64", True)


class MultiPartSystem:
    """Block Galerkin system for a Composite. Built by StokesObject."""

    defaults = dict(cross="auto", engine="auto", matrix_free_parts=None, fmm_eps=1e-10,
                    cuda_real="double",
                    tolerance=1e-10, max_iterations=500, near_distance=4.0, near_points=48)

    def __init__(self, owner, solver_kwargs, gap_warning=2.0, options=None):
        from galerkin_stokes.solver.stokes import StokesObject

        composite = owner.geometry
        self.owner = owner
        self.composite = composite
        self.names = list(composite.parts)
        self.views = [composite.part_geometry(name) for name in self.names]
        self.solvers = [StokesObject(geometry=view, **solver_kwargs) for view in self.views]
        self.gap_warning = gap_warning
        first = self.solvers[0]
        self.weights = first.weights
        self.tests = first.tests
        self.targets = first.targets
        self.prefactor = first.prefactor
        self.modes = len(first.response_modes)
        # Typical node spacing on the unit sphere, scaled by part size later.
        self._unit_spacing = np.sqrt(4 * np.pi / len(self.targets))
        self._cross = jax.jit(self._cross_block)
        options = dict(options or {})
        unknown = set(options) - set(self.defaults)
        if unknown:
            raise ValueError(f"Unknown multipart options {sorted(unknown)}; "
                             f"use {sorted(self.defaults)}.")
        self.options = {**self.defaults, **options}
        # Each part's surface as fn(directions, w) with its own small vector
        # w = local(params): parts with the same surface function share fn,
        # so programs keyed on fn compile once for all of them, not per pair.
        self._maps, self._locals = [], []
        for view in self.views:
            template = getattr(view, "_template", None)
            if template is not None:
                self._maps.append(template.fn)
                self._locals.append(template.local)
            else:
                self._maps.append(view._flat_fn)
                self._locals.append(lambda vector: vector)
        self._local_values = jax.jit(lambda v: tuple(local(v) for local in self._locals))
        self._local_jacobians = jax.jit(
            lambda v: tuple(jax.jacfwd(local)(v) for local in self._locals))
        self._near_jit = jax.jit(self._near_value, static_argnums=(0, 1))
        self._near_pairing = jax.jit(self._near_pairing_jacobian, static_argnums=(0, 1))
        self._near_weighted = jax.jit(self._near_weighted_gradient, static_argnums=(0, 1))
        from galerkin_stokes.solver import matrix_free

        cross = self.options["cross"]
        if cross not in ("auto", "dense", "matrix_free"):
            raise ValueError(f'cross is "auto", "dense" or "matrix_free", got {cross!r}.')
        use_matrix_free = cross == "matrix_free" or (
            cross == "auto" and len(self.solvers) > 1 and self._dense_too_large())
        self.matrix_free = matrix_free.CrossOperator(
            self, engine=self.options["engine"], eps=self.options["fmm_eps"],
            cuda_real=self.options["cuda_real"],
            tolerance=self.options["tolerance"],
            max_iterations=self.options["max_iterations"]) if use_matrix_free else None
        # Each part's smooth sum over its own node pairs, which FMM3D includes.
        self._own = jax.jit(lambda points: jax.lax.map(
            lambda p: self._cross_block(p, p), points))
        self._cross_pairing = jax.jit(self._cross_pairing_jacobian, static_argnums=(0, 1))
        self._cross_weighted = jax.jit(self._cross_weighted_gradient, static_argnums=(0, 1))

    def _dense_too_large(self):
        parts = len(self.solvers)
        if self.options["matrix_free_parts"] is not None:
            return parts >= self.options["matrix_free_parts"]
        # The full matrix, the gauge-reduced one and a working copy.
        need = 3 * (parts * 3 * self.modes) ** 2 * 8
        try:
            import psutil

            available = psutil.virtual_memory().available
        except ImportError:
            import os

            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        return need > min(available / 2, 4e9)

    # Smooth cross interaction between two parts.

    # Target-source pairs per chunk of a cross block (9 doubles each: ~300 MB).
    cross_pairs = 1 << 22

    def _cross_block(self, source_points, target_points):
        """K block with test modes on target_points and densities on source_points.

        The (targets, sources, 3, 3) kernel is formed a chunk of targets at a
        time and contracted at once, so the block never needs the full kernel
        in memory (3+ GB for long tubes at response_L 20, which a GPU already
        holding other buffers cannot always grant).
        """
        weighted = self.weights[:, None] * self.tests
        targets, sources = target_points.shape[0], source_points.shape[0]
        chunk = int(max(1, min(targets, self.cross_pairs // max(sources, 1))))
        count = -(-targets // chunk)
        pad = count * chunk - targets
        # Padding targets repeat a real point with zero weight: finite, no effect.
        points = jnp.concatenate([target_points, jnp.repeat(target_points[:1], pad, axis=0)])
        tests = jnp.concatenate([weighted, jnp.zeros((pad, weighted.shape[1]), weighted.dtype)])
        points = points.reshape(count, chunk, 3)
        tests = tests.reshape(count, chunk, -1)

        def step(total, item):
            chunk_points, chunk_tests = item
            z = chunk_points[:, None, :] - source_points[None, :, :]
            # Coincident nodes (a part paired with itself) contribute nothing.
            squared = jnp.sum(z * z, axis=-1)
            apart = squared > 0
            distance = jnp.sqrt(jnp.where(apart, squared, 1.0))
            unit = z / distance[..., None]
            kernel = jnp.where(apart[..., None, None],
                               (jnp.eye(3) + unit[..., :, None] * unit[..., None, :])
                               / distance[..., None, None], 0.0)
            return total + jnp.einsum("sa,tb,stcd->acbd", chunk_tests, weighted, kernel), None

        modes = weighted.shape[1]
        start = jnp.zeros((modes, 3, modes, 3), dtype=weighted.dtype)
        block, _ = jax.lax.scan(step, start, (points, tests))
        return (self.prefactor * block).reshape(3 * self.modes, 3 * self.modes)

    # Derivatives with respect to the parts' local vectors w_i, w_j. The
    # callers pull them back to the composite's parameters with dw/dp.

    def _cross_pairing_value(self, fn_i, fn_j, w_i, w_j, left, right):
        points_i = fn_i(self.targets, w_i)
        points_j = fn_j(self.targets, w_j)
        return left.T @ self._cross_block(points_j, points_i) @ right

    def _cross_pairing_jacobian(self, fn_i, fn_j, w_i, w_j, basis_i, basis_j, left, right):
        # Forward mode along w = w0 + basis t: see _tangent_basis.
        return jax.jacfwd(lambda t: self._cross_pairing_value(
            fn_i, fn_j, w_i + basis_i @ t, w_j + basis_j @ t, left, right))(
            jnp.zeros(basis_i.shape[1]))

    def _cross_weighted_gradient(self, fn_i, fn_j, w_i, w_j, left, right, reduced):
        return jax.jacrev(lambda a, b: jnp.einsum(
            "fkl,kl->f", reduced, self._cross_pairing_value(fn_i, fn_j, a, b, left, right)),
            argnums=(0, 1))(w_i, w_j)

    def _near_value(self, fn_i, fn_j, w_i, w_j, target_directions, target_tests,
                    rule_directions, rule_weights):
        from galerkin_stokes.solver.nearfield import correction_block

        return correction_block(fn_i, fn_j, w_i, w_j, target_directions, target_tests,
                                self.targets, self.weights[:, None] * self.tests,
                                rule_directions, rule_weights, self.solvers[0].response_modes,
                                self.prefactor)

    def _near_pairing_value(self, fn_i, fn_j, w_i, w_j, rule, left, right):
        # d^T K d with K's near part: the correction computed from part i's
        # side enters K_ij and K_ji^T at half weight. left and right are the
        # same density's blocks on parts i and j.
        pairing = left.T @ self._near_value(fn_i, fn_j, w_i, w_j, *rule) @ right
        return (pairing + pairing.T) / 2

    def _near_pairing_jacobian(self, fn_i, fn_j, w_i, w_j, basis_i, basis_j, rule, left,
                               right):
        return jax.jacfwd(lambda t: self._near_pairing_value(
            fn_i, fn_j, w_i + basis_i @ t, w_j + basis_j @ t, rule, left, right))(
            jnp.zeros(basis_i.shape[1]))

    def _near_weighted_gradient(self, fn_i, fn_j, w_i, w_j, rule, left, right, reduced):
        return jax.jacrev(lambda a, b: jnp.einsum(
            "fkl,kl->f", reduced, self._near_pairing_value(fn_i, fn_j, a, b, rule, left, right)),
            argnums=(0, 1))(w_i, w_j)

    def _pair_jacobian(self, local_jacobians, i, j, parts):
        """Pull (d/dw_i, d/dw_j) back to d/dp."""
        return (jnp.tensordot(parts[0], local_jacobians[i], axes=1)
                + jnp.tensordot(parts[1], local_jacobians[j], axes=1))

    def _forward_pair(self, function, local, jacobians, i, j, *args):
        """d/dp of a pair function by forward mode along the fewer tangents:
        the parameters (basis dw/dp) or the two local vectors (unit basis,
        pulled back after). Forward-mode memory grows with the tangent count."""
        size_i, size_j = local[i].shape[0], local[j].shape[0]
        count = jacobians[i].shape[1]
        if count <= size_i + size_j:
            return function(self._maps[i], self._maps[j], local[i], local[j],
                            jacobians[i], jacobians[j], *args)
        eye = jnp.eye(size_i + size_j)
        result = function(self._maps[i], self._maps[j], local[i], local[j],
                          eye[:size_i], eye[size_i:], *args)
        return self._pair_jacobian(jacobians, i, j, (result[..., :size_i], result[..., size_i:]))

    def near_rules(self, params, points):
        """Near targets and their polar rules, per ordered pair of parts.

        Returns {(i, j): rule}, rule = (directions, tests, rule_directions,
        rule_weights): the outer-rule directions and weighted test functions
        of part i's nodes within near_distance node spacings of part j, and
        each one's polar rule for its inner integral over part j. Padded to a
        power of two targets (repeats with a zero test function), so a handful
        of shapes compile. Empty when near_distance is 0.
        """
        from scipy.spatial import cKDTree
        from galerkin_stokes.solver.nearfield import closest_points, polar_rule

        rules = {}
        radius, count = self.options["near_distance"], self.options["near_points"]
        if radius <= 0 or len(points) < 2:
            return rules
        local = self._local_values(jnp.asarray(params))
        weighted = self.weights[:, None] * self.tests
        for j in range(len(points)):
            spacing = self._unit_spacing * np.ptp(points[j], axis=0).max() / 2
            tree = cKDTree(points[j])
            for i in range(len(points)):
                if i == j:
                    continue
                distance, nearest = tree.query(points[i], k=1,
                                               distance_upper_bound=radius * spacing)
                indices = np.flatnonzero(np.isfinite(distance))
                if not len(indices):
                    continue
                padded = 1 << (len(indices) - 1).bit_length()
                take = np.r_[indices, np.repeat(indices[:1], padded - len(indices))]
                centers, gaps, stretch = closest_points(
                    self._maps[j], local[j], jnp.asarray(points[i][take]),
                    jnp.asarray(self.targets[nearest[take]]))
                directions, weights = polar_rule(centers, gaps / stretch, count, count)
                tests = weighted[take].copy()
                tests[len(indices):] = 0
                rules[i, j] = (jnp.asarray(self.targets[take]), jnp.asarray(tests),
                               directions, weights)
        return rules

    def near_blocks(self, params, rules):
        """Near corrections {(i, j): block} for i < j, added to K_ij (and
        transposed to K_ji). Each is the mean of the corrections computed
        from either side, so K stays symmetric."""
        local = self._local_values(jnp.asarray(params))
        raw = {(i, j): np.asarray(self._near_jit(self._maps[i], self._maps[j], local[i],
                                                 local[j], *rule))
               for (i, j), rule in rules.items()}
        size = 3 * self.modes
        blocks = {}
        for i, j in {tuple(sorted(key)) for key in raw}:
            upper = raw.get((i, j), np.zeros((size, size)))
            lower = raw.get((j, i), np.zeros((size, size)))
            blocks[i, j] = (upper + lower.T) / 2
        return blocks

    def minimum_gap(self, params):
        """Smallest distance between nodes of different parts, and the node spacing."""
        from scipy.spatial import cKDTree

        # A k-d tree per part: all-pairs differences need memory quadratic in the
        # node count (30 GB for two parts of 36k nodes, a sphere and a helix at
        # response_L 24); nearest-neighbour queries give the same minimum exactly.
        points = [np.asarray(view.points(self.targets, None, params), dtype=float)
                  for view in self.views]
        gap = np.inf
        for j in range(1, len(points)):
            tree = cKDTree(points[j])
            for i in range(j):
                gap = min(gap, float(tree.query(points[i], k=1)[0].min()))
        size = max(np.ptp(p, axis=0).max() for p in points) / 2
        return gap, self._unit_spacing * size

    def forward(self, params):
        resistance, _, state = self._solve_state(params)
        return state

    def _part_tangents(self, params):
        return [solver.geometry.point_tangents(solver.targets, solver.target_geometry_values,
                                               params) for solver in self.solvers]

    def adjoint_gradient(self, state, weights):
        """Weighted shape gradient; see StokesObject.adjoint_gradient."""
        from galerkin_stokes.solver.stokes import _weight_span

        params, density = state["params"], state["density"]
        size = 3 * self.modes
        basis, reduced = _weight_span(weights)
        reduced_density = density @ basis
        gradient = np.zeros((len(weights), self.composite.parameter_count))
        residual = state["residual"]
        tangents_list = self._part_tangents(params)
        for i, solver in enumerate(self.solvers):
            rows = slice(i * size, (i + 1) * size)
            part_density = density[rows]
            tangents = tangents_list[i]
            rhs_derivative = solver.geometry.rhs_derivative(solver, params, None, tangents)
            data = np.einsum("ai,ajh->ijh", part_density, rhs_derivative)
            gradient += 2 * np.einsum("fij,ijh->fh", weights, data)
            if basis.shape[1]:
                gradient -= solver._contract_weighted(
                    params, np.eye(3), reduced_density[rows], reduced, state["points"][i],
                    tangents)
            if self.modes > 1:
                gauge_derivative = solver.geometry.gauge_vector_derivative(
                    solver, params, None, tangents)
                if gauge_derivative is not None:
                    g = solver.geometry.gauge_vector(solver, params, None, state["points"][i])
                    multipliers = g @ residual[rows] / (g @ g)
                    pairing = np.einsum("ah,ai->ih", gauge_derivative, part_density)
                    gradient -= 2 * np.einsum("fij,ih,j->fh", weights, pairing, multipliers)
        if not basis.shape[1] or len(self.solvers) < 2:
            return gradient
        blocks = reduced_density.reshape(len(self.solvers), size, -1)
        vector = jnp.asarray(params)
        local, jacobians = self._local_values(vector), self._local_jacobians(vector)
        reduced_jax = jnp.asarray(reduced)
        if self.matrix_free is not None:
            cross = np.asarray(self.matrix_free.pairing_derivative(
                jnp.asarray(np.stack(state["points"])), jnp.asarray(blocks),
                jnp.asarray(blocks), tangents_list))
            gradient -= np.einsum("fkl,klh->fh", reduced, cross)
        else:
            # Cross blocks: one reverse pass of the weighted pairing per functional.
            for i in range(len(self.solvers)):
                for j in range(len(self.solvers)):
                    if i != j:
                        gradient -= np.asarray(self._pair_jacobian(jacobians, i, j,
                            self._cross_weighted(self._maps[i], self._maps[j], local[i],
                                                 local[j], jnp.asarray(blocks[i]),
                                                 jnp.asarray(blocks[j]), reduced_jax)))
        for (i, j), rule in state["rules"].items():
            gradient -= np.asarray(self._pair_jacobian(jacobians, i, j, self._near_weighted(
                self._maps[i], self._maps[j], local[i], local[j], rule,
                jnp.asarray(blocks[i]), jnp.asarray(blocks[j]), reduced_jax)))
        return gradient

    def solve(self, params, jacobian):
        resistance, parts, state = self._solve_state(params)
        if not jacobian:
            return resistance, None
        return resistance, self._full_jacobian(state)

    def _solve_state(self, params):
        parts = len(self.solvers)
        gap, spacing = self.minimum_gap(params)
        if parts > 1 and self.options["near_distance"] <= 0 and gap < self.gap_warning * spacing:
            warnings.warn(f"Parts are {gap:.3g} apart, under {self.gap_warning} node spacings "
                          f"({spacing:.3g}). Cross blocks lose accuracy near contact; turn on "
                          "the near quadrature (near_distance > 0), raise response_L, or keep "
                          "a larger gap.", stacklevel=3)
        blocks, rhs, points, gauges = [], [], [], []
        for solver in self.solvers:
            matrix, part_rhs, part_points = solver._assemble(params, None)
            blocks.append(matrix)
            rhs.append(part_rhs)
            points.append(part_points)
            gauges.append(np.eye(3) if self.modes == 1 else
                          solver.geometry.gauge(solver, params, None, part_points))
        rules = self.near_rules(params, points)
        near = self.near_blocks(params, rules)
        if self.matrix_free is not None:
            density, residual = self._solve_matrix_free(blocks, rhs, points, gauges, near)
        else:
            density, residual = self._solve_dense(blocks, rhs, points, gauges, near)
        rhs = np.vstack(rhs)
        resistance = rhs.T @ density
        state = {"params": params, "residual": residual, "rhs": rhs, "density": density,
                 "points": points, "resistance": resistance, "rules": rules}
        return resistance, parts, state

    def _solve_matrix_free(self, blocks, rhs, points, gauges, near):
        stacked = jnp.asarray(np.stack(points))
        own = self._own(stacked) if self.matrix_free.engine == "fmm3d" else None
        if near:
            keys = sorted(near)
            near = (jnp.asarray([i for i, _ in keys]), jnp.asarray([j for _, j in keys]),
                    jnp.asarray(np.stack([near[key] for key in keys])))
        else:
            near = None
        density, product = self.matrix_free.solve(jnp.asarray(np.stack(blocks)),
                                          jnp.asarray(np.stack(rhs)), gauges, stacked, own, near)
        density = np.asarray(density).reshape(-1, density.shape[2])
        return density, np.vstack(rhs) - np.asarray(product).reshape(density.shape)

    def _solve_dense(self, blocks, rhs, points, gauges, near):
        parts = len(blocks)
        size = 3 * self.modes
        matrix = np.zeros((parts * size, parts * size))
        for i in range(parts):
            matrix[i * size:(i + 1) * size, i * size:(i + 1) * size] = blocks[i]
            for j in range(i + 1, parts):
                cross = np.asarray(self._cross(points[j], points[i]))
                matrix[i * size:(i + 1) * size, j * size:(j + 1) * size] = cross
                matrix[j * size:(j + 1) * size, i * size:(i + 1) * size] = cross.T
        for (i, j), block in near.items():
            matrix[i * size:(i + 1) * size, j * size:(j + 1) * size] += block
            matrix[j * size:(j + 1) * size, i * size:(i + 1) * size] += block.T
        rhs = np.vstack(rhs)
        from galerkin_stokes.solver.stokes import _cho_factor   # lazy: stokes imports this module

        # The gauge is block diagonal (one block per part), so project block by
        # block, g_i^T M_ij g_j, straight into the reduced matrix. Forming the
        # dense gauge and gauge^T M gauge would take three more matrices the
        # size of M (10+ GB for 164 spheres at response_L 5).
        reduced_rows = np.cumsum([0] + [g.shape[1] for g in gauges])
        reduced = np.empty((reduced_rows[-1], reduced_rows[-1]))
        for i in range(parts):
            left = gauges[i].T @ matrix[i * size:(i + 1) * size]          # (r_i, parts * size)
            for j in range(parts):
                reduced[reduced_rows[i]:reduced_rows[i + 1],
                        reduced_rows[j]:reduced_rows[j + 1]] = \
                    left[:, j * size:(j + 1) * size] @ gauges[j]
        projected_rhs = np.vstack([gauges[i].T @ rhs[i * size:(i + 1) * size]
                                   for i in range(parts)])
        # reduced is symmetric: its transpose is a Fortran-ordered view of the
        # same matrix, which LAPACK factors in place (a C-ordered one is copied).
        solution = cho_solve(_cho_factor(reduced.T, overwrite=True), projected_rhs)
        del reduced
        density = np.vstack([gauges[i] @ solution[reduced_rows[i]:reduced_rows[i + 1]]
                             for i in range(parts)])
        # The derivatives need the matrix only through this residual: keep it,
        # not the matrix (2.5 GB for 164 spheres at response_L 5).
        residual = rhs - matrix @ density
        return density, residual

    def _full_jacobian(self, state):
        params, residual, density, points = (state["params"], state["residual"],
                                             state["density"], state["points"])
        parts, size = len(self.solvers), 3 * self.modes
        count = self.composite.parameter_count
        data_term = np.zeros((11, 11, count))
        kernel_term = np.zeros((11, 11, count))
        correction = np.zeros((11, 11, count))
        tangents_list = self._part_tangents(params)
        vector = jnp.asarray(params)
        local, jacobians = self._local_values(vector), self._local_jacobians(vector)
        blocks = density.reshape(parts, size, 11)
        for i, solver in enumerate(self.solvers):
            part_density = blocks[i]
            tangents = tangents_list[i]
            rows = slice(i * size, (i + 1) * size)
            rhs_derivative = solver.geometry.rhs_derivative(solver, params, None, tangents)
            data_term += np.einsum("ai,ajh->ijh", part_density, rhs_derivative)
            kernel_term += solver._contract_kernel_derivative(
                params, np.eye(3), part_density, points[i], tangents)
            if self.modes > 1:
                gauge_derivative = solver.geometry.gauge_vector_derivative(
                    solver, params, None, tangents)
                if gauge_derivative is not None:
                    g = solver.geometry.gauge_vector(solver, params, None, points[i])
                    multipliers = g @ residual[rows] / (g @ g)
                    pairing = np.einsum("ah,ai->ih", gauge_derivative, part_density)
                    correction += (pairing[:, None, :] * multipliers[None, :, None]
                                   + multipliers[:, None, None] * pairing[None, :, :])
            if self.matrix_free is None:
                for j in range(parts):
                    if j != i:
                        kernel_term += np.asarray(self._forward_pair(
                            self._cross_pairing, local, jacobians, i, j,
                            jnp.asarray(part_density), jnp.asarray(blocks[j])))
        if self.matrix_free is not None and parts > 1:
            kernel_term += np.asarray(self.matrix_free.pairing_derivative(
                jnp.asarray(np.stack(points)), jnp.asarray(blocks), jnp.asarray(blocks),
                tangents_list))
        for (i, j), rule in state["rules"].items():
            kernel_term += np.asarray(self._forward_pair(
                self._near_pairing, local, jacobians, i, j, rule,
                jnp.asarray(blocks[i]), jnp.asarray(blocks[j])))
        return (data_term + data_term.swapaxes(0, 1)
                - (kernel_term + kernel_term.swapaxes(0, 1)) / 2 - correction)
