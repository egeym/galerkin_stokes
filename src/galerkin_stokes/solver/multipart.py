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

The shape Jacobian follows the single-body formula
dR = C^T dD + dD^T C - C^T dK C. Self blocks use each part solver's
kernel contraction; cross blocks are differentiated by JAX.

Off-diagonal blocks lose accuracy as parts approach contact, once the
gap is comparable to the quadrature spacing. minimum_gap() reports the
gap, and the solve warns when it falls below gap_warning times the
spacing.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_solve

jax.config.update("jax_enable_x64", True)


class MultiPartSystem:
    """Block Galerkin system for a Composite. Built by StokesObject."""

    def __init__(self, owner, solver_kwargs, gap_warning=2.0):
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
        self._cross_pairing = jax.jit(jax.jacfwd(self._cross_pairing_value, argnums=0),
                                     static_argnums=(1, 2))
        self._cross_weighted = jax.jit(jax.jacrev(self._cross_weighted_value, argnums=0),
                                       static_argnums=(1, 2))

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
            distance = jnp.linalg.norm(z, axis=-1)
            unit = z / distance[..., None]
            kernel = (jnp.eye(3) + unit[..., :, None] * unit[..., None, :]) \
                / distance[..., None, None]
            return total + jnp.einsum("sa,tb,stcd->acbd", chunk_tests, weighted, kernel), None

        modes = weighted.shape[1]
        start = jnp.zeros((modes, 3, modes, 3), dtype=weighted.dtype)
        block, _ = jax.lax.scan(step, start, (points, tests))
        return (self.prefactor * block).reshape(3 * self.modes, 3 * self.modes)

    def _cross_pairing_value(self, vector, i, j, left, right):
        points_i = self.views[i]._flat_fn(self.targets, vector)
        points_j = self.views[j]._flat_fn(self.targets, vector)
        return left.T @ self._cross_block(points_j, points_i) @ right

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

    def adjoint_gradient(self, state, weights):
        """Weighted shape gradient; see StokesObject.adjoint_gradient."""
        from galerkin_stokes.solver.stokes import _weight_span

        params, density = state["params"], state["density"]
        size = 3 * self.modes
        basis, reduced = _weight_span(weights)
        reduced_density = density @ basis
        gradient = np.zeros((len(weights), self.composite.parameter_count))
        residual = state["residual"]
        for i, solver in enumerate(self.solvers):
            rows = slice(i * size, (i + 1) * size)
            part_density = density[rows]
            tangents = solver.geometry.point_tangents(
                solver.targets, solver.target_geometry_values, params)
            rhs_derivative = solver.geometry.rhs_derivative(solver, params, None, tangents)
            data = np.einsum("ai,ajh->ijh", part_density, rhs_derivative)
            gradient += 2 * np.einsum("fij,ijh->fh", weights, data)
            if basis.shape[1]:
                kernel = solver._contract_kernel_derivative(
                    params, np.eye(3), reduced_density[rows], state["points"][i], tangents)
                gradient -= np.einsum("fkl,klh->fh", reduced, kernel)
            if self.modes > 1:
                gauge_derivative = solver.geometry.gauge_vector_derivative(
                    solver, params, None, tangents)
                if gauge_derivative is not None:
                    g = solver.geometry.gauge_vector(solver, params, None, state["points"][i])
                    multipliers = g @ residual[rows] / (g @ g)
                    pairing = np.einsum("ah,ai->ih", gauge_derivative, part_density)
                    gradient -= 2 * np.einsum("fij,ih,j->fh", weights, pairing, multipliers)
        if basis.shape[1]:
            # Cross blocks: one reverse pass of the weighted pairing per functional.
            for i in range(len(self.solvers)):
                for j in range(len(self.solvers)):
                    if i != j:
                        gradient -= np.asarray(self._cross_weighted(
                            jnp.asarray(params), i, j,
                            jnp.asarray(reduced_density[i * size:(i + 1) * size]),
                            jnp.asarray(reduced_density[j * size:(j + 1) * size]),
                            jnp.asarray(reduced)))
        return gradient

    def _cross_weighted_value(self, vector, i, j, left, right, reduced):
        return jnp.einsum("fkl,kl->f", reduced,
                          self._cross_pairing_value(vector, i, j, left, right))

    def solve(self, params, jacobian):
        resistance, parts, state = self._solve_state(params)
        if not jacobian:
            return resistance, None
        residual, rhs, density, points = (state["residual"], state["rhs"], state["density"],
                                          state["points"])
        size = 3 * self.modes
        return resistance, self._full_jacobian(params, parts, size, residual, rhs, density,
                                               points)

    def _solve_state(self, params):
        parts = len(self.solvers)
        gap, spacing = self.minimum_gap(params)
        if parts > 1 and gap < self.gap_warning * spacing:
            warnings.warn(f"Parts are {gap:.3g} apart, under {self.gap_warning} node spacings "
                          f"({spacing:.3g}). Cross blocks lose accuracy near contact; raise "
                          "response_L or quadrature_order, or keep a larger gap.", stacklevel=3)
        blocks, rhs, points, gauges = [], [], [], []
        for solver in self.solvers:
            matrix, part_rhs, part_points = solver._assemble(params, None)
            blocks.append(matrix)
            rhs.append(part_rhs)
            points.append(part_points)
            gauges.append(np.eye(3) if self.modes == 1 else
                          solver.geometry.gauge(solver, params, None, part_points))
        size = 3 * self.modes
        matrix = np.zeros((parts * size, parts * size))
        for i in range(parts):
            matrix[i * size:(i + 1) * size, i * size:(i + 1) * size] = blocks[i]
            for j in range(i + 1, parts):
                cross = np.asarray(self._cross(points[j], points[i]))
                matrix[i * size:(i + 1) * size, j * size:(j + 1) * size] = cross
                matrix[j * size:(j + 1) * size, i * size:(i + 1) * size] = cross.T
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
        resistance = rhs.T @ density
        # The derivatives need the matrix only through this residual: keep it,
        # not the matrix (2.5 GB for 164 spheres at response_L 5).
        residual = rhs - matrix @ density
        del matrix
        state = {"params": params, "residual": residual, "rhs": rhs, "density": density,
                 "points": points, "resistance": resistance}
        return resistance, parts, state

    def _full_jacobian(self, params, parts, size, residual, rhs, density, points):
        count = self.composite.parameter_count
        data_term = np.zeros((11, 11, count))
        kernel_term = np.zeros((11, 11, count))
        correction = np.zeros((11, 11, count))
        for i, solver in enumerate(self.solvers):
            rows = slice(i * size, (i + 1) * size)
            part_density = density[rows]
            tangents = solver.geometry.point_tangents(
                solver.targets, solver.target_geometry_values, params)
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
            for j in range(parts):
                if j != i:
                    cross = self._cross_pairing(jnp.asarray(params), i, j,
                                                jnp.asarray(part_density),
                                                jnp.asarray(density[j * size:(j + 1) * size]))
                    kernel_term += np.asarray(cross)
        harmonic_jacobian = (data_term + data_term.swapaxes(0, 1)
                             - (kernel_term + kernel_term.swapaxes(0, 1)) / 2 - correction)
        return harmonic_jacobian
