"""Geometry-agnostic Stokes single-layer Galerkin resistance solver."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import cho_factor, cho_solve

from galerkin_stokes.core.affine import affine_modes
from galerkin_stokes.geometry.base import Geometry, RadialHarmonicGeometry, _linear_part
from galerkin_stokes.core.harmonics import harmonics, product_sphere_rule
from galerkin_stokes.core.kernels import njit
from galerkin_stokes.core.kernels import _contract_motion_batch, _inner_stokeslet  # noqa: F401  (None without Numba)
from galerkin_stokes.core.memory import reserve_auto_cache

def _jax_supports(geometry):
    """True when JAX is importable and can run this geometry's kernels."""
    try:
        from galerkin_stokes.solver.jax_backend import supports
    except ImportError:
        return False
    return supports(geometry)


# Quadrature nodes per girth along a slender part: the inner rule must place
# nodes closer than the part's diameter along its length, or the Galerkin
# matrix loses positive definiteness (a helical tube 100 radii long fails at
# the degree-based default and is converged at this spacing).
ELONGATION_NODES = 1.25


def _elongation_order(geometry):
    """Smallest inner quadrature order that resolves the geometry's slenderest part.

    The surface map sends polar angle along the body for elongated shapes
    (Rod, Helix, ribbons). The order must exceed ELONGATION_NODES times the
    pole-to-pole arc length over the part's typical diameter (its median
    ring perimeter / pi). Returns 0 when the geometry has no part map.
    """
    part_points, full = getattr(geometry, "part_points", None), getattr(geometry, "full", None)
    if part_points is None or full is None:
        return 0
    polar = np.linspace(0, np.pi, 257)
    azimuth = 2 * np.pi * np.arange(16) / 16
    directions = np.stack(np.broadcast_arrays(
        np.sin(polar)[:, None] * np.cos(azimuth), np.sin(polar)[:, None] * np.sin(azimuth),
        np.cos(polar)[:, None]), axis=-1).reshape(-1, 3)
    try:
        parts = part_points(directions, full(None))
    except Exception:                       # maps that need explicit parameters
        return 0
    need = 0
    for points in parts.values():
        points = np.asarray(points, dtype=float).reshape(len(polar), len(azimuth), 3)
        meridian = np.linalg.norm(np.diff(points, axis=0), axis=2).sum(axis=0).mean()
        girth = np.linalg.norm(points - np.roll(points, 1, axis=1), axis=2).sum(axis=1)
        diameter = np.median(girth[64:193]) / np.pi
        if diameter > 0:
            need = max(need, int(np.ceil(ELONGATION_NODES * meridian / diameter)))
    return need


def default_quadrature_order(geometry, response_L):
    """The inner quadrature order StokesObject uses when none is given.

    The larger of the degree rule max(12, 2 max(degree, response_L) + 4) and
    the elongation rule (_elongation_order), so slender parts stay resolved.
    """
    return max(12, 2 * max(geometry.degree, response_L) + 4, _elongation_order(geometry))


def _cho_factor(matrix, overwrite=False):
    try:
        return cho_factor(matrix, overwrite_a=overwrite)
    except np.linalg.LinAlgError as error:
        raise _not_positive_definite(error) from None


def _not_positive_definite(error):
    """A LinAlgError that says what to do when the reduced Galerkin matrix is not SPD."""
    return np.linalg.LinAlgError(
        "The Galerkin matrix is not positive definite: the quadrature does not resolve "
        "the surface (raise quadrature_order), or the surface touches itself. "
        f"({error})")


# Working memory per batch of targets. Larger batches mean fewer geometry
# calls, which matters for JAX geometries, whose every call has a fixed
# dispatch cost. Results do not depend on it.
BATCH_BYTES = 128 * 1024**2


class StokesObject:
    """Geometry-agnostic Stokes single-layer Galerkin resistance solver.

    The surface comes from a Geometry: a shape from
    galerkin_stokes.geometry (Sphere, Rod, Helix, Surface, Composite, ...),
    RadialHarmonicGeometry for star-shaped radial coefficients with an
    analytic shape Jacobian, or your own subclass. solve() takes the
    geometry's shape parameters,
    if any, and stores the last results in resistance_tensor and jacobian.
    The density basis is set independently by response_L.

    Example:

        from galerkin_stokes.geometry import Rod
        from galerkin_stokes.solver import StokesObject
        solver = StokesObject(geometry=Rod(4.0, 0.3), response_L=6)
        R = solver.solve({"length": 5.0})        # 11x11 grand resistance
        R, dR = solver.solve(jacobian=True)      # dR: (11, 11, parameters)
        tensors = solver.tensors()               # Kim-Karrila blocks / viscosity

    backend chooses who runs the two expensive steps, the Stokeslet assembly
    and the adjoint contraction of the shape derivative. "auto" (the
    default) uses JAX (solver.jax_backend) for any Surface, including the
    parts of a Composite, on the default JAX device: a GPU when JAX sees
    one, otherwise the CPU. It falls back to Numba, then NumPy, for other
    geometries. "jax" requires JAX and raises for geometries it cannot run;
    "numba" and "numpy" select the Numba or NumPy kernels. The backends agree to
    rounding. solver.backend reports the choice.

    multipart takes options for a Composite's block solve (a dict; see
    solver.multipart for all of them). The cross interactions between parts
    are dense blocks and a Cholesky solve while the dense matrices fit in
    memory. Beyond that the matrix is never formed: a conjugate-gradient
    solve applies them with a CUDA direct sum (CuPy), a JAX direct sum or
    FMM3D's fast multipole method ({"cross": "matrix_free"} or "dense", and
    {"engine": "cuda"}, "jax" or "fmm3d", force a choice). Nodes close to another part get a near-singular
    quadrature, so parts may nearly touch ({"near_distance": 0} turns it
    off).

    If Numba is installed, use_numba defaults to True. Set it to False to use
    NumPy kernels or to True to require Numba explicitly. It applies to the
    Numba/NumPy path: whenever that path runs (backend="numba", or a
    geometry JAX cannot run), and to flow fields and other diagnostics.
    Set cache_surface=True for a geometry without shape parameters to cache
    mapped source points within source_cache_bytes. Call
    clear_surface_cache() after changing the map or anything it closes over.
    source_cache_bytes="auto" (the default) budgets half of the memory
    available when the solver is built, minus what other live "auto"
    solvers already hold, capped at what the full cache needs;
    source_cache_full_bytes and source_cache_bytes report both. Because
    the pool is shared, many solvers alive at once (composite parts,
    resolution checks) cannot overcommit memory. Pass an integer to fix
    the budget, or 0 to stream every target. With the JAX backend the same
    budget holds the device-side tables instead (on a GPU, "auto" means
    half of the free GPU memory, shared by the solvers on it).
    """

    def __init__(self, geometry, response_L=5, *, viscosity=1, quadrature_order=None,
                 outer_lebedev_order="auto", source_cache_bytes="auto",
                 use_numba=None, cache_surface=False, backend="auto", multipart=None):
        if not isinstance(geometry, Geometry):
            raise TypeError("geometry must be a Geometry instance.")
        if response_L < 0 or viscosity <= 0:
            raise ValueError("Use a nonnegative response degree and positive viscosity.")
        self.geometry = geometry
        self.viscosity = viscosity
        self.cache_surface = cache_surface
        if use_numba and njit is None:
            raise ImportError("Install numba to use the compiled Galerkin kernels.")
        self.use_numba = njit is not None if use_numba is None else use_numba
        if backend not in ("auto", "jax", "numba", "numpy"):
            raise ValueError(f'backend is "auto", "jax", "numba" or "numpy", got {backend!r}.')
        if backend == "numba" and njit is None:
            raise ImportError("Install numba to use backend='numba'.")
        if backend == "numba":
            self.use_numba = True
        elif backend == "numpy":
            self.use_numba = False
        composite = getattr(geometry, "is_composite", False)
        if multipart is not None and not composite:
            raise ValueError("multipart options apply to a Composite geometry only.")
        use_jax = backend in ("auto", "jax") and not composite and _jax_supports(geometry)
        if backend == "jax" and not composite and not use_jax:
            raise ValueError("backend='jax' needs JAX and a Surface (Sphere, Rod, "
                             "RadialHarmonic, a Composite's parts, ...) with a JAX surface map.")
        self.prefactor = 1 / (8 * np.pi * viscosity)
        self.translations, self.gradients = affine_modes()
        self._setup_quadrature(response_L, quadrature_order, outer_lebedev_order)
        self._jax = None
        if use_jax:
            from galerkin_stokes.solver.jax_backend import JaxBackend

            # The JAX tables take the cache budget; the NumPy path (flow fields
            # and other diagnostics) then streams instead of caching.
            self._jax = JaxBackend(self, source_cache_bytes)
            self._setup_source_cache(0)
        elif composite and backend != "numba" and backend != "numpy":
            self._setup_source_cache(0)      # the parts hold the tables
        else:
            self._setup_source_cache(source_cache_bytes)
        self.backend = "jax" if use_jax else ("numba" if self.use_numba else "numpy")
        self._multipart = None
        if composite:
            # Rigid aggregates solve a block system with one solver per part.
            from galerkin_stokes.solver.multipart import MultiPartSystem

            if backend in ("numba", "numpy"):
                share = int(self.source_cache_bytes // len(geometry.parts))
            elif isinstance(source_cache_bytes, str):
                share = "auto"               # parts draw from the shared pools
            else:
                share = int(source_cache_bytes // len(geometry.parts))
            self._multipart = MultiPartSystem(self, dict(
                viscosity=viscosity, response_L=response_L,
                # Every part shares one quadrature so cross blocks pair nodes.
                quadrature_order=quadrature_order or default_quadrature_order(
                    geometry, response_L),
                outer_lebedev_order=outer_lebedev_order, source_cache_bytes=share,
                use_numba=use_numba, backend=backend), options=multipart)
            self.backend = self._multipart.solvers[0].backend
        self.resistance_tensor = None
        self.jacobian = None

    def _separable_jacobian(self):
        return self.geometry.separable_tangents(
            self.targets[:1], self.target_geometry_values[:1]) is not None

    @property
    def shape_modes(self):
        """The radial geometry's shape modes, or an empty list for other geometries."""
        return getattr(self.geometry, "shape_modes", [])

    def _setup_quadrature(self, response_L, quadrature_order, outer_lebedev_order):
        """Set up the reference sphere rules and harmonics shared by all shapes."""
        self.response_modes = [(l, m) for l in range(response_L + 1)
                               for m in range(-l, l + 1)]
        order = quadrature_order or default_quadrature_order(self.geometry, response_L)
        if order < 2:
            raise ValueError("Use an inner quadrature order of at least two.")
        # Outer sphere measure is d(cos polar) d(azimuth).
        z, weight = leggauss(order)
        phi = np.pi * np.arange(2 * order) / order
        if outer_lebedev_order == "auto":
            supported = (3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29,
                         31, 35, 41, 47, 53, 59, 65, 71, 77, 83, 89, 95, 101,
                         107, 113, 119, 125, 131)
            outer_lebedev_order = next(
                (degree for degree in supported if degree >= 2 * order - 1), None
            )
        if outer_lebedev_order is None:
            self.targets, self.weights = product_sphere_rule(order)
        else:
            from scipy.integrate import lebedev_rule

            directions, self.weights = lebedev_rule(outer_lebedev_order)
            self.targets = directions.T

        # Inner rule centered at each target. With t = sin(gamma/2),
        # the sphere measure is 4t dt d(azimuth). The factor t cancels
        # the leading 1/t singularity of the Stokeslet.
        t = (z + 1) / 2
        self.sine = 2 * t * np.sqrt(1 - t**2)
        self.cosine = 1 - 2 * t**2
        self.source_weights = np.repeat(2 * t * weight * np.pi / order, 2 * order)
        self.azimuth_cosine = np.cos(phi)[:, None]
        self.azimuth_sine = np.sin(phi)[:, None]

        # The density and geometry bases overlap. Evaluate each scalar
        # harmonic once per node and give each basis its columns.
        self._source_modes = list(self.response_modes)
        index = {mode: i for i, mode in enumerate(self._source_modes)}
        for mode in self.geometry.harmonic_modes:
            if mode not in index:
                index[mode] = len(self._source_modes)
                self._source_modes.append(mode)
        self._response_columns = slice(0, len(self.response_modes))
        self._geometry_columns = _as_slice([index[mode] for mode in self.geometry.harmonic_modes])
        values = harmonics(self.targets, self._source_modes)
        self.tests = values[:, self._response_columns]
        self.target_geometry_values = values[:, self._geometry_columns]

    def _setup_source_cache(self, source_cache_bytes):
        """Allocate slots for geometry-independent source tables."""
        automatic = isinstance(source_cache_bytes, str) and source_cache_bytes == "auto"
        if not automatic and (
            isinstance(source_cache_bytes, (bool, np.bool_))
            or not isinstance(source_cache_bytes, (int, np.integer))
            or source_cache_bytes < 0
        ):
            raise ValueError('source_cache_bytes must be "auto" or a nonnegative integer.')
        self._source_table_bytes = (
            len(self.source_weights) * (3 + len(self._source_modes))
            * np.dtype(float).itemsize
        )
        # Mapped positions share the same cache budget as the harmonic tables.
        self._cache_points = self.cache_surface and self.geometry.parameter_count == 0
        if self._cache_points:
            self._source_table_bytes += len(self.source_weights) * 3 * np.dtype(float).itemsize
        self.source_cache_full_bytes = len(self.targets) * self._source_table_bytes
        if automatic:
            # One pool shared by every live automatic solver, so several
            # solvers (composite parts, resolution checks) cannot overcommit.
            source_cache_bytes = reserve_auto_cache(self, self.source_cache_full_bytes)
        # The budget actually used never exceeds the full cache.
        self.source_cache_bytes = int(min(source_cache_bytes, self.source_cache_full_bytes))
        self._cached_targets = min(
            len(self.targets), self.source_cache_bytes // self._source_table_bytes
        )
        self._source_cache = {}
        self.clear_surface_cache()
        # The derivative batch holds up to 121 contracted components per pair.
        # Use the same boundaries in both passes so cached arrays can be reused.
        if not self.geometry.supports_jacobian:
            work_columns = 16
        elif self.use_numba and self._separable_jacobian():
            work_columns = 170
        else:
            # The general contraction holds several 11x11 and 11xP pair arrays.
            work_columns = 400 + 30 * self.geometry.parameter_count
        bytes_per_target = self._source_table_bytes + 8 * len(self.source_weights) * work_columns
        self._source_batch_size = max(1, BATCH_BYTES // bytes_per_target)

    def project_harmonics(self, radius_function, *, quadrature_order=None):
        """Delegate to RadialHarmonicGeometry.project_harmonics."""
        if not isinstance(self.geometry, RadialHarmonicGeometry):
            raise ValueError("Radial harmonic projection requires a radial geometry.")
        return self.geometry.project_harmonics(radius_function, quadrature_order=quadrature_order)

    @property
    def source_cache_nbytes(self):
        """Bytes occupied by cached directions, harmonics, and mapped points."""
        return (
            sum(directions.nbytes + values.nbytes
                for directions, values in self._source_cache.values())
            + sum(points.nbytes for points in self._mapped_source_cache.values())
        )

    def clear_surface_cache(self):
        """Discard mapped source points while retaining reference harmonics."""
        self._mapped_source_cache = {}

    def _build_source_batch(self, targets):
        # Use the least aligned Cartesian axis for a stable tangent frame.
        axes = np.eye(3)[np.argmin(np.abs(targets), axis=1)]
        tangent = np.cross(targets, axes)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        circle = (
            self.azimuth_cosine * tangent[:, None, :]
            + self.azimuth_sine * np.cross(targets, tangent)[:, None, :]
        )
        directions = (
            self.cosine[None, :, None, None] * targets[:, None, None, :]
            + self.sine[None, :, None, None] * circle[:, None, :, :]
        ).reshape(len(targets), -1, 3)
        values = harmonics(directions.reshape(-1, 3), self._source_modes)
        return directions, values.reshape(len(targets), len(self.source_weights), -1)

    def _source_batches(self):
        # Split at the cache boundary so a retained array never owns
        # uncached rows through a view.
        bounds = (0, self._cached_targets, len(self.targets))
        for first, last in zip(bounds[:-1], bounds[1:]):
            for start in range(first, last, self._source_batch_size):
                stop = min(start + self._source_batch_size, last)
                table = self._source_cache.get(start)
                if table is None:
                    table = self._build_source_batch(self.targets[start:stop])
                    if stop <= self._cached_targets:
                        self._source_cache[start] = table
                yield slice(start, stop), *table

    def _target_points(self, params):
        return self.geometry.points(self.targets, self.target_geometry_values, params)

    def _displacement_batches(self, params, linear, target_points):
        for rows, sources, values in self._source_batches():
            geometry_values = values[..., self._geometry_columns]
            response = values[..., self._response_columns]
            points = self._mapped_source_cache.get(rows.start) if self._cache_points else None
            if points is None:
                points = self.geometry.points(sources, geometry_values, params)
                if self._cache_points and rows.stop <= self._cached_targets:
                    self._mapped_source_cache[rows.start] = points.copy()
            # Translation cancels in the physical displacements.
            displacement = (target_points[rows, None, :] - points) @ linear.T
            yield rows, sources, geometry_values, response, displacement

    def _pair_batches(self, params, linear, target_points):
        for rows, sources, geometry_values, response, displacement in self._displacement_batches(
            params, linear, target_points
        ):
            distance = np.linalg.norm(displacement, axis=-1)
            if np.any(distance == 0):
                raise ValueError("Distinct quadrature nodes map to coincident surface points.")
            yield (rows, sources, geometry_values, response,
                   displacement / distance[..., None], distance)

    def _pairs(self, params, linear, target_points):
        for _, sources, geometry_values, response, unit, distance in self._pair_batches(
            params, linear, target_points
        ):
            yield from zip(sources, geometry_values, response, unit, distance)

    def _assemble_numba(self, params, linear, target_points):
        count = len(self.response_modes)
        weights = self.prefactor * self.source_weights
        tests = self.weights[:, None] * self.tests
        matrix = np.zeros((count, 9 * count))
        for rows, _, _, basis, points in self._displacement_batches(
            params, linear, target_points
        ):
            inner, coincident = _inner_stokeslet(points, basis, weights)
            if np.any(coincident):
                raise ValueError("Distinct quadrature nodes map to coincident surface points.")
            matrix += tests[rows].T @ inner.reshape(len(inner), -1)
        return matrix.reshape(3 * count, 3 * count)

    def _assemble_numpy(self, params, linear, target_points):
        count = len(self.response_modes)
        matrix = np.zeros((3 * count, 3 * count))
        # Integrate the velocity of every source mode at each target. Then
        # project those velocities onto the test modes in the outer integral.
        for target, (_, _, source_basis, unit, distance) in enumerate(
            self._pairs(params, linear, target_points)
        ):
            kernel = (np.eye(3) + unit[:, :, None] * unit[:, None, :])
            kernel *= (self.prefactor * self.source_weights / distance)[:, None, None]
            # Inner Stokeslet integral: sum over source nodes s.
            # kernel[s, i, j] already includes the source quadrature weight.
            # The result is velocity component i from source harmonic b
            # with its force directed along Cartesian component j.
            source_velocity = np.einsum(
                "sij,sb->ibj", kernel, source_basis, optimize=True
            )

            # Outer Galerkin integral: weight by test harmonic a and the
            # target quadrature weight, then sum targets in the enclosing loop.
            # Flatten the test (a, i) and trial (b, j) axes into matrix indices.
            target_test = self.weights[target] * self.tests[target]
            matrix += (
                target_test[:, None, None, None] * source_velocity[None, :, :, :]
            ).reshape(matrix.shape)
        return matrix

    def _assemble(self, params, configuration):
        target_points = self._target_points(params)
        linear = _linear_part(configuration)
        if self._jax is not None:
            matrix = self._jax.assemble(params, linear)
        elif self.use_numba:
            matrix = self._assemble_numba(params, linear, target_points)
        else:
            matrix = self._assemble_numpy(params, linear, target_points)
        rhs = self.geometry.rhs(self, params, configuration, target_points)
        # Reciprocity holds for the exact integral. Average the two quadrature entries.
        return (matrix + matrix.T) / 2, rhs, target_points

    def assemble_system(self, params=None, *, configuration=None):
        """Assemble the full harmonic matrices K and D before gauge reduction."""
        matrix, rhs, _ = self._assemble(self.geometry.parameters(params), configuration)
        return matrix, rhs

    @property
    def precision(self):
        """"float64", or "float32" while the JAX backend runs in single precision."""
        solvers = self._multipart.solvers if self._multipart is not None else [self]
        dtypes = {str(s._jax.dtype) for s in solvers if s._jax is not None}
        return "float32" if "float32" in dtypes else "float64"

    @property
    def supports_float32(self):
        """True when the expensive steps run on the JAX backend, which can use float32."""
        solvers = self._multipart.solvers if self._multipart is not None else [self]
        return all(s._jax is not None for s in solvers)

    def set_precision(self, precision):
        """Run the Stokeslet assembly and the adjoint contraction in "float32"
        or "float64" (the default). Needs the JAX backend for "float32".

        The gauge projection, Cholesky solve and everything after it stay in
        float64. In float32 the resistance and its Jacobian are good to about
        1e-5 relative: use it to search, and float64 to confirm a result.
        """
        if precision not in ("float32", "float64"):
            raise ValueError(f'precision is "float32" or "float64", got {precision!r}.')
        if precision == "float32" and not self.supports_float32:
            raise ValueError("float32 needs the JAX backend (backend='auto' or 'jax' "
                             "with a JAX surface map).")
        solvers = self._multipart.solvers if self._multipart is not None else [self]
        for solver in solvers:
            if solver._jax is not None:
                solver._jax.set_precision(precision)
            solver._last_solve = None
        self._last_solve = None

    def precompile(self, *, jacobian=True, wait=False):
        """Compile the JAX assembly (and, with jacobian, the gradient
        contraction for the full Jacobian) in a background thread.

        Call it on a solver you will need soon, for example the next
        response_L of a convergence study, while the current one works; its
        first solve then finds the programs ready. wait=True blocks until
        compiled. Returns the futures (empty without the JAX backend).
        """
        solvers = self._multipart.solvers if self._multipart is not None else [self]
        futures = []
        for solver in solvers:
            if solver._jax is not None:
                futures += solver._jax.precompile(columns=(11,) if jacobian else (), wait=wait)
        return futures

    def solve(self, params=None, *, jacobian=False, configuration=None):
        """Return resistance and, if requested, its shape Jacobian.

        params are the geometry's shape parameters: radial coefficients for
        RadialHarmonicGeometry, or None for a geometry without parameters.
        """
        if jacobian and not self.geometry.supports_jacobian:
            raise ValueError("This geometry does not provide a shape Jacobian.")
        if jacobian and self.geometry.parameter_count == 0:
            raise ValueError("jacobian=True needs at least one free parameter; "
                             "this shape has none.")
        if hasattr(self.geometry, "validate"):
            self.geometry.validate(params)      # impossible shapes raise ValueError
        params = self.geometry.parameters(params)
        if self._multipart is not None:
            if configuration is not None:
                raise ValueError("Affine configurations are not supported for composites yet.")
            self.resistance_tensor, self.jacobian = self._multipart.solve(
                params, jacobian)
            self._last_solve = (np.asarray(params, dtype=float).tobytes(),
                                self.resistance_tensor)
            if not jacobian:
                return self.resistance_tensor
            return self.resistance_tensor, self.jacobian
        matrix, rhs, target_points = self._assemble(params, configuration)
        if len(self.response_modes) == 1:
            gauge_basis = np.eye(3)
        else:
            gauge_basis = self.geometry.gauge(self, params, configuration, target_points)
        # Write C = P C_reduced with columns of P spanning the gauge subspace.
        # Factor P.T K P once and apply it to all eleven columns of P.T D.
        factor = _cho_factor(gauge_basis.T @ matrix @ gauge_basis)
        reduced_density = cho_solve(factor, gauge_basis.T @ rhs)
        density_coefficients = gauge_basis @ reduced_density

        # D.T C pairs the affine test velocity with the solved force density.
        self.resistance_tensor = rhs.T @ density_coefficients
        self._last_solve = (None if configuration is not None else (
            np.asarray(params, dtype=float).tobytes(), self.resistance_tensor))
        self.jacobian = None
        if not jacobian:
            return self.resistance_tensor

        # Differentiating KC = D in the gauge space and using symmetry
        # eliminates dC. The forward densities already supply the adjoints.
        target_tangents = self.geometry.point_tangents(
            self.targets, self.target_geometry_values, params)
        rhs_derivative = self.geometry.rhs_derivative(
            self, params, configuration, target_tangents)
        data_term = np.einsum("ai,ajh->ijh", density_coefficients, rhs_derivative)
        kernel_term = self._contract_kernel_derivative(
            params, _linear_part(configuration), density_coefficients, target_points,
            target_tangents
        )
        # dR = C.T dD + dD.T C - C.T dK C.
        # Symmetrize the kernel contribution just as in assemble_system.
        self.jacobian = (
            data_term + data_term.swapaxes(0, 1)
            - (kernel_term + kernel_term.swapaxes(0, 1)) / 2
        )
        if len(self.response_modes) > 1:
            gauge_derivative = self.geometry.gauge_vector_derivative(
                self, params, configuration, target_tangents)
            if gauge_derivative is not None:
                # As a saddle system K C + g lambda = D, g . C = 0, a
                # shape-dependent gauge adds -(dg.C_i lambda_j + lambda_i dg.C_j).
                gauge = self.geometry.gauge_vector(self, params, configuration, target_points)
                multipliers = gauge @ (rhs - matrix @ density_coefficients) / (gauge @ gauge)
                pairing = np.einsum("ah,ai->ih", gauge_derivative, density_coefficients)
                self.jacobian -= (
                    pairing[:, None, :] * multipliers[None, :, None]
                    + multipliers[:, None, None] * pairing[None, :, :]
                )
        return self.resistance_tensor, self.jacobian

    def tensors(self, params=None, *, origin="reaction", volume=None):
        """Solve and return named tensors exactly as optimizer objectives see them.

        Keys are A, B, B_tilde, C, G, G_tilde, H, H_tilde, M (divided by
        viscosity), shape_metric, connection_U, connection_Omega, R (the
        11x11 matrix divided by viscosity, about the origin), volume,
        centroid, second_moment, origin_point and scale. origin defaults
        to the center of reaction, where B is symmetric; "centroid",
        "solver" or a point are the alternatives. volume=None keeps the
        shape's own size; a number rescales it to that volume first. Needs
        JAX and a geometry with volume moments (any shape, radial or JAX).
        """
        from galerkin_stokes.solver.problem import resistance_tensors

        return resistance_tensors(self, params, origin=origin, volume=volume)

    # Plots of the physics; see galerkin_stokes.viz.physics.

    def flow(self, params=None, *, quadrature_order=None):
        """Solve once and return a StokesFlow for tractions, velocities and plots.

        The last flow is cached, so the plot methods below reuse one solve
        for the same parameters.
        """
        from galerkin_stokes.viz.physics import StokesFlow

        if hasattr(self.geometry, "validate"):
            self.geometry.validate(params)
        flat = np.asarray(self.geometry.parameters(params), dtype=float)
        key = (flat.tobytes(), quadrature_order)
        cached = getattr(self, "_flow_cache", None)
        if cached is None or cached[0] != key:
            self._flow_cache = (key, StokesFlow(self, flat, quadrature_order=quadrature_order))
        return self._flow_cache[1]

    def plot_traction(self, motion="Uz", params=None, **options):
        """Traction on the surface for a motion such as "Uz" or "Ox"; see StokesFlow."""
        return self.flow(params).plot_traction(motion, **options)

    def plot_flow(self, motion="Uz", params=None, **options):
        """Velocity slice with streamlines for a motion; see StokesFlow.plot_flow."""
        return self.flow(params).plot_flow(motion, **options)

    def plot_resistance(self, params=None, **options):
        """Heatmap of the 11x11 resistance with its Kim-Karrila blocks labeled."""
        from galerkin_stokes.viz.physics import plot_resistance

        return plot_resistance(self, params, **options)

    def plot_principal_axes(self, params=None, tensors=("A", "B", "C"), **options):
        """Principal axes of A and C, and the screw axes of B, drawn on the shape."""
        from galerkin_stokes.viz.physics import plot_principal_axes

        return plot_principal_axes(self, params, tensors, **options)

    def plot_third_rank(self, name="G", params=None, **options):
        """Glyph, vector, deviator and septor parts of G, H, G_tilde or H_tilde."""
        from galerkin_stokes.viz.physics import plot_third_rank

        return plot_third_rank(self, name, params, **options)

    def forward(self, params=None):
        """Solve once and keep what adjoint_gradient needs. Returns a state dict.

        state["resistance"] is the 11x11 resistance, identical to solve().
        """
        params = self.geometry.parameters(params)
        if self._multipart is not None:
            state = self._multipart.forward(params)
            self._last_solve = (np.asarray(params, dtype=float).tobytes(), state["resistance"])
            return state
        matrix, rhs, target_points = self._assemble(params, None)
        gauge_basis = (np.eye(3) if len(self.response_modes) == 1
                       else self.geometry.gauge(self, params, None, target_points))
        factor = _cho_factor(gauge_basis.T @ matrix @ gauge_basis)
        density = gauge_basis @ cho_solve(factor, gauge_basis.T @ rhs)
        resistance = rhs.T @ density
        self._last_solve = (np.asarray(params, dtype=float).tobytes(), resistance)
        return {"params": params, "matrix": matrix, "rhs": rhs, "points": target_points,
                "density": density, "resistance": resistance}

    def adjoint_gradient(self, state, weights):
        """Return sum_ij W_ij dR_ij/dp for each weight matrix, without forming dR/dp.

        weights has shape (11, 11) or (F, 11, 11), typically df/dR for F
        functionals. The kernel derivative is contracted only on the span
        of the weights, so a weight of rank r costs about (r / 11)**2 of
        the full Jacobian's kernel contraction. Returns shape (P,) or (F, P).
        """
        weights = np.asarray(weights, dtype=float)
        single = weights.ndim == 2
        weights = weights.reshape(-1, 11, 11)
        weights = (weights + weights.swapaxes(1, 2)) / 2
        if self._multipart is not None:
            gradient = self._multipart.adjoint_gradient(state, weights)
            return gradient[0] if single else gradient
        params, density = state["params"], state["density"]
        tangents = self.geometry.point_tangents(self.targets, self.target_geometry_values, params)
        rhs_derivative = self.geometry.rhs_derivative(self, params, None, tangents)
        data = np.einsum("ai,ajh->ijh", density, rhs_derivative)
        gradient = 2 * np.einsum("fij,ijh->fh", weights, data)
        basis, reduced = _weight_span(weights)
        if basis.shape[1]:
            gradient -= self._contract_weighted(params, np.eye(3), density @ basis, reduced,
                                                state["points"], tangents)
        if len(self.response_modes) > 1:
            gauge_derivative = self.geometry.gauge_vector_derivative(self, params, None, tangents)
            if gauge_derivative is not None:
                gauge = self.geometry.gauge_vector(self, params, None, state["points"])
                multipliers = gauge @ (state["rhs"] - state["matrix"] @ density) / (gauge @ gauge)
                pairing = np.einsum("ah,ai->ih", gauge_derivative, density)
                gradient -= 2 * np.einsum("fij,ih,j->fh", weights, pairing, multipliers)
        return gradient[0] if single else gradient

    # Adjoint gradients contract C^T dK C with the objective weights by
    # geometry covectors on the JAX backend (pair work independent of the
    # parameter count). False uses the per-parameter contraction instead,
    # kept as the reference implementation.
    covector_gradients = True

    def _contract_weighted(self, params, linear, density, reduced, target_points,
                           target_tangents):
        """sum_kl reduced_fkl (C^T dK C)_kl for each functional, shape (F, P)."""
        if self._jax is not None and self.covector_gradients:
            return self._jax.contract_weighted(params, linear, density, reduced, target_tangents)
        kernel = self._contract_kernel_derivative(params, linear, density, target_points,
                                                  target_tangents)
        return np.einsum("fkl,klh->fh", reduced, kernel)

    def _contract_kernel_derivative(self, params, linear, density_coefficients, target_points,
                                    target_tangents):
        """Compute C.T dK C for all shape parameters without assembling dK."""
        if self._jax is not None:
            return self._jax.contract(params, linear, density_coefficients, target_tangents)
        if self.use_numba and self._separable_jacobian():
            return self._contract_separable(params, linear, density_coefficients, target_points)
        return self._contract_general(params, linear, density_coefficients, target_points,
                                      target_tangents)

    def _contract_general(self, params, linear, density_coefficients, target_points,
                          target_tangents):
        """Contract dK for arbitrary point tangents dx/dp_h in R^3.

        The pair derivative is linear in the relative motion
        m = F (t_h(target) - t_h(source)). Writing f, g for the target and
        source densities and u for the unit displacement, it is
        (m.f) (u.g) + (u.f) (m.g) - (u.m) (f.g + 3 (u.f) (u.g)).
        """
        count = self.geometry.parameter_count
        columns = density_coefficients.shape[1]
        derivative = np.zeros((columns, columns, count))
        if not count:
            return derivative
        density_modes = density_coefficients.reshape(len(self.response_modes), 3, columns)
        target_densities = np.einsum("qa,acj->qcj", self.tests, density_modes)
        flat_modes = density_coefficients.reshape(len(self.response_modes), -1)
        target_motions = target_tangents @ linear.T
        for rows, sources, values, basis, unit, distance in self._pair_batches(
            params, linear, target_points
        ):
            weights = (
                self.prefactor * self.weights[rows, None] * self.source_weights / distance**2
            )
            target_density = target_densities[rows]
            source_density = (basis @ flat_modes).reshape(*basis.shape[:2], 3, columns)
            motion = (target_motions[rows, None]
                      - self.geometry.point_tangents(sources, values, params) @ linear.T)
            # Batched small products and tensordot keep every step a BLAS call.
            target_pair = unit @ target_density
            source_pair = (unit[..., None, :] @ source_density)[..., 0, :]
            pair_terms = np.swapaxes(target_density, 1, 2)[:, None] @ source_density
            pair_terms += 3 * target_pair[..., :, None] * source_pair[..., None, :]
            pair_terms *= weights[..., None, None]
            batch, sources_per_target = weights.shape
            # (m.f)(u.g): sum the motion against the weighted source pairing first.
            motion_source = (
                np.swapaxes(motion.reshape(batch, sources_per_target, -1), 1, 2)
                @ (weights[..., None] * source_pair)
            ).reshape(batch, count, 3, columns)
            derivative += np.tensordot(
                target_density, motion_source, axes=([0, 1], [0, 2])).transpose(0, 2, 1)
            # (u.f)(m.g)
            derivative += np.tensordot(
                weights[..., None] * target_pair, motion @ source_density,
                axes=([0, 1], [0, 1])).transpose(0, 2, 1)
            # (u.m)(f.g + 3 (u.f)(u.g))
            derivative -= np.tensordot(
                pair_terms, (motion @ unit[..., :, None])[..., 0], axes=([0, 1], [0, 1]))
        return derivative

    def _contract_separable(self, params, linear, density_coefficients, target_points):
        """Contract dK in Numba for tangents of the form w_h(omega) d(omega)."""
        geometry = self.geometry
        columns = density_coefficients.shape[1]
        # Evaluate the Galerkin densities at targets and sources.
        # Both density arrays use Cartesian components in the spatial frame.
        density_modes = density_coefficients.reshape(len(self.response_modes), 3, columns)
        target_densities = np.einsum("qa,acj->qcj", self.tests, density_modes)
        derivative = np.zeros((columns, columns, geometry.parameter_count))
        if not geometry.parameter_count:
            return derivative
        target_weights, target_directions = geometry.separable_tangents(
            self.targets, self.target_geometry_values)
        target_motions = target_directions @ linear.T
        density_columns = density_coefficients.shape[1]
        flat_modes = density_coefficients.reshape(len(self.response_modes), -1)
        for rows, sources, values, basis, unit, distance in self._pair_batches(
            params, linear, target_points
        ):
            source_weights, source_directions = geometry.separable_tangents(sources, values)
            source_motions = source_directions @ linear.T
            source_density = (basis @ flat_modes).reshape(*basis.shape[:2], 3, density_columns)
            weights = (
                self.prefactor * self.weights[rows, None]
                * self.source_weights / distance**2
            )
            target_sums, source_terms = _contract_motion_batch(
                unit, np.ascontiguousarray(target_densities[rows]), source_density,
                np.ascontiguousarray(target_motions[rows]), source_motions, weights
            )
            derivative += np.einsum("tij,th->ijh", target_sums, target_weights[rows])
            # One matrix product contracts both the target and source indices.
            source_columns = source_terms.reshape(-1, density_columns**2)
            derivative -= (
                source_columns.T @ source_weights.reshape(-1, source_weights.shape[-1])
            ).reshape(derivative.shape)
        return derivative


def _as_slice(indices):
    """Use a slice for contiguous columns so batches index by view, not copy."""
    if not indices:
        return slice(0, 0)
    if indices == list(range(indices[0], indices[-1] + 1)):
        return slice(indices[0], indices[-1] + 1)
    return np.asarray(indices)


def _weight_span(weights):
    """Orthonormal basis Q of the weights' column space and Q.T W Q per weight."""
    stacked = weights.reshape(-1, weights.shape[-1])
    _, singular, vt = np.linalg.svd(stacked, full_matrices=False)
    keep = singular > 1e-12 * max(singular.max(initial=0), 1e-300)
    basis = vt[keep].T
    return basis, np.einsum("ak,fab,bl->fkl", basis, weights, basis)
