"""ResistanceProblem: values and exact shape gradients of resistance functionals.

This is the engine under StokesOptimizer. It also holds the earlier
radial-focused optimize_shape interface, which galerkin_stokes.legacy
re-exports; prefer StokesOptimizer for new work.

Objectives and constraints are plain JAX functions whose argument names
choose what they receive, in Kim-Karrila notation:

    def objective(A, C, G):
        return jnp.sum(G**2) / (jnp.trace(A) * jnp.trace(C))

Each solve supplies the resistance R and its exact shape Jacobian dR/dp.
JAX differentiates the functional with respect to R and the volume
moments, and the chain rule through dR/dp gives the shape gradient, so no
functional needs a hand derivative.

Volume is held fixed exactly by rescaling. Every trial shape is scaled
about the origin by s = (volume / V(p))**(1/3), and its resistance follows
from the Stokes scaling law, so no extra solve or constraint is needed.
This also works for RadialHarmonicGeometry, whose mean radius is fixed.
Origin-dependent blocks (B, G, H and their tilde partners) are by default
taken about the volume centroid, so a functional cannot change them by
moving the body.

Importing this module imports JAX and enables 64-bit floats, as
jax_geometry does. The rest of galerkin_stokes never imports JAX.
"""

import inspect
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize

from galerkin_stokes.core.affine import affine_modes
from galerkin_stokes.geometry.gauge import radial_parity, relabeling_directions, rotate_radial, rotation_generators
from galerkin_stokes.geometry.base import RadialHarmonicGeometry
from galerkin_stokes.core.harmonics import harmonics
from galerkin_stokes.optimization.invariants import affine_rotation, wrap
from galerkin_stokes.geometry.jax_geometry import JaxGeometry

jax.config.update("jax_enable_x64", True)

TENSOR_NAMES = ("A", "B", "B_tilde", "C", "G", "G_tilde", "H", "H_tilde", "M")
FORCE_FREE_NAMES = ("shape_metric", "connection_U", "connection_Omega")
QUANTITY_NAMES = TENSOR_NAMES + FORCE_FREE_NAMES + (
    "R", "volume", "centroid", "second_moment", "params")

_TRANSLATIONS, _GRADIENTS = affine_modes()
_STRAINS = _GRADIENTS[6:]
# A translation coefficient carries one power of length, a gradient two.
_LENGTH_POWERS = np.r_[np.ones(3), 2 * np.ones(8)]


def kim_karrila_tensors_jax(resistance, viscosity=1):
    """JAX version of affine.kim_karrila_tensors, differentiable in resistance."""
    blocks = resistance / viscosity
    return {
        "A": blocks[:3, :3],
        "B": blocks[3:6, :3],
        "B_tilde": blocks[:3, 3:6],
        "C": blocks[3:6, 3:6],
        "G": jnp.einsum("aij,ak->ijk", _STRAINS, blocks[6:, :3]),
        "G_tilde": jnp.einsum("ka,aij->kij", blocks[:3, 6:], _STRAINS),
        "H": jnp.einsum("aij,ak->ijk", _STRAINS, blocks[6:, 3:6]),
        "H_tilde": jnp.einsum("ka,aij->kij", blocks[3:6, 6:], _STRAINS),
        "M": jnp.einsum("aij,ab,bkl->ijkl", _STRAINS, blocks[6:, 6:], _STRAINS),
    }


def force_free_tensors(resistance, viscosity=1):
    """Connection and force-free shape metric of the strain modes.

    Split R into rigid (r: three translations, three rotations) and strain
    (s: five modes) blocks. With the slip convention of the solver, a body
    whose surface deforms with velocity gradient E_dot (surface velocity
    E_dot x about the tensor origin) is force and torque free when it also
    moves rigidly with

        U_k = -connection_U[k, i, j] E_dot[i, j]
        Omega_k = -connection_Omega[k, i, j] E_dot[i, j],

    where connection = R_rr^-1 R_rs, lifted to Cartesian strain indices.
    A rigid particle in an ambient strain u = E_inf x has the opposite
    slip, so it moves with U = +connection_U : E_inf (and likewise Omega).
    shape_metric = R_ss - R_sr R_rr^-1 R_rs, divided by viscosity and
    lifted like M, is the dissipation E_dot : shape_metric : E_dot of the
    force-free deformation. Both transform covariantly under rigid
    motions of the body. Works on NumPy or JAX arrays.
    """
    xp = jnp if isinstance(resistance, jax.Array) else np
    rigid, coupling = resistance[:6, :6], resistance[:6, 6:]
    connection = xp.linalg.solve(rigid, coupling)
    schur = (resistance[6:, 6:] - coupling.T @ connection) / viscosity
    lifted = xp.einsum("ka,aij->kij", connection, _STRAINS)
    return {
        "shape_metric": xp.einsum("aij,ab,bkl->ijkl", _STRAINS, schur, _STRAINS),
        "connection_U": lifted[:3],
        "connection_Omega": lifted[3:],
    }


def shift_origin(resistance, origin):
    """Return the resistance about a new affine origin.

    Mode j about origin c is mode j about zero plus the translation
    -G_j c, so the new resistance is T.T R T. Works on NumPy or JAX arrays.
    """
    xp = jnp if isinstance(resistance, jax.Array) or isinstance(origin, jax.Array) else np
    shift = -xp.einsum("jab,b->aj", _GRADIENTS, origin)
    transform = xp.eye(11) + xp.concatenate([shift, xp.zeros((8, 11))], axis=0)
    return transform.T @ resistance @ transform


def scale_resistance(resistance, scale):
    """Return the resistance after scaling the body about the origin by scale.

    Entry (i, j) scales as scale**(k_i + k_j - 1), with k = 1 for
    translations and k = 2 for rotations and strains.
    """
    factors = scale ** _LENGTH_POWERS
    return factors[:, None] * resistance * factors[None, :] / scale


class VolumeMoments:
    """Differentiable volume moments of a geometry's surface.

    Returns V, the first moment integral x dV and the second moment
    integral x x^T dV about the coordinate origin, with their parameter
    Jacobians. All three follow from the divergence theorem as surface
    integrals of x (x . n) dS with weights 1/3, 1/4 and 1/5.

    RadialHarmonicGeometry uses x . n dS = r**3 dOmega exactly. JaxGeometry
    differentiates its map along the sphere coordinates with JAX. order is
    the Gauss-Legendre order in cos(polar); azimuth uses twice as many
    points.
    """

    def __init__(self, geometry, order=None):
        if isinstance(geometry, RadialHarmonicGeometry):
            order = order or max(16, (5 * geometry.degree + 2) // 2 + 2)
            directions, weights = _sphere_coordinates(order)[:2]
            values = harmonics(directions, geometry.shape_modes)
            radius = geometry.radius

            def form(params):
                r = radius + values @ params
                return r[:, None] * directions, weights * r**3
        else:
            maps = _surface_maps(geometry)
            order = order or max(24, 2 * geometry.degree + 8)
            directions, weights, d_u, d_phi = _sphere_coordinates(order)

            def form(params):
                points, fluxes = [], []
                for fn in maps:
                    surface = lambda d, fn=fn: fn(d, params)
                    part, x_u = jax.jvp(surface, (directions,), (d_u,))
                    x_phi = jax.jvp(surface, (directions,), (d_phi,))[1]
                    # d_phi x d_u is the outward normal of the unit sphere.
                    normal = jnp.cross(x_phi, x_u)
                    points.append(part)
                    fluxes.append(weights * jnp.sum(part * normal, axis=1))
                return jnp.concatenate(points), jnp.concatenate(fluxes)
        self.order = order

        def moments(params):
            points, flux = form(params)
            return (jnp.sum(flux) / 3,
                    points.T @ flux / 4,
                    jnp.einsum("n,na,nb->ab", flux, points, points) / 5)

        self._moments = jax.jit(moments)
        self._jacobian = jax.jit(jax.jacfwd(moments))

    def __call__(self, params, jacobian=False):
        params = jnp.asarray(params, dtype=float)
        values = tuple(np.asarray(v) for v in self._moments(params))
        if not jacobian:
            return values
        return values, tuple(np.asarray(v) for v in self._jacobian(params))


def _surface_maps(geometry):
    """JAX maps fn(directions, flat params) for each closed surface of a geometry."""
    if isinstance(geometry, JaxGeometry):
        return [geometry.fn]
    if getattr(geometry, "is_composite", False):
        return [geometry.part_geometry(name)._flat_fn for name in geometry.parts]
    if hasattr(geometry, "_flat_fn"):
        return [geometry._flat_fn]
    raise TypeError("Volume moments need a RadialHarmonicGeometry, a JaxGeometry, or a "
                    "shape from galerkin_stokes.geometry.shapes.")


def center_of_reaction(resistance):
    """The point about which the rotation-translation coupling B is symmetric.

    Moving the origin to c changes B to B - E A with E_ja = eps_ajb c_b, so
    c solves the three linear equations eps_ijk (B - E A)_jk = 0. It
    exists and is unique for any body, and depends only on A and B.
    Works on NumPy or JAX arrays.
    """
    xp = jnp if isinstance(resistance, jax.Array) else np
    epsilon = np.zeros((3, 3, 3))
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        epsilon[i, j, k], epsilon[j, i, k] = 1, -1
    A, B = resistance[:3, :3], resistance[3:6, :3]
    matrix = xp.einsum("ijk,ajb,ak->ib", epsilon, epsilon, A)
    return xp.linalg.solve(matrix, xp.einsum("ijk,jk->i", epsilon, B))


def _sphere_coordinates(order):
    """Product rule nodes in (u = cos polar, azimuth) and coordinate tangents."""
    u, weight = leggauss(order)
    phi = np.pi * np.arange(2 * order) / order
    u, phi = np.repeat(u, 2 * order), np.tile(phi, order)
    rho = np.sqrt(1 - u**2)
    directions = np.stack([rho * np.cos(phi), rho * np.sin(phi), u], axis=1)
    d_u = np.stack([-u / rho * np.cos(phi), -u / rho * np.sin(phi), np.ones_like(u)], axis=1)
    d_phi = np.stack([-rho * np.sin(phi), rho * np.cos(phi), np.zeros_like(u)], axis=1)
    weights = np.repeat(weight * np.pi / order, 2 * order)
    return directions, weights, d_u, d_phi


class ResistanceFunctional:
    """A scalar function of named resistance and volume quantities.

    fn takes any of the keyword arguments below, chosen by its parameter
    names, and returns a scalar built from JAX operations:

    A, B, B_tilde, C, G, G_tilde, H, H_tilde, M
        Kim-Karrila tensors divided by viscosity, as kim_karrila_tensors
        returns them, for the volume-normalized shape about the origin.
    shape_metric, connection_U, connection_Omega
               force-free strain quantities; see force_free_tensors.
    R          the 11x11 work matrix divided by viscosity, same convention.
    volume     the fixed volume (the scaled shape's volume).
    centroid   the scaled shape's volume centroid in solver coordinates.
    second_moment  integral (x - o)(x - o)^T dV about the tensor origin o.
    params     the raw shape parameters, for example for a regularizer.

    A function marked with invariants.covariant receives Covariant
    wrappers instead, and can use only volume and the covariant tensors.
    It is then rotation invariant by construction.
    """

    def __init__(self, fn):
        if not callable(fn):
            raise TypeError("A functional must be callable.")
        names = list(inspect.signature(fn).parameters)
        unknown = [name for name in names if name not in QUANTITY_NAMES]
        if unknown:
            raise ValueError(f"Unknown quantities {unknown}. Use names from {QUANTITY_NAMES}.")
        self.fn = fn
        self.names = names
        self.covariant = bool(getattr(fn, "covariant", False))
        if self.covariant:
            wrap({name: jnp.zeros(()) for name in names}, names)  # rejects R, params, ...

    @property
    def label(self):
        return getattr(self.fn, "__name__", type(self.fn).__name__)

    def __call__(self, quantities):
        arguments = (wrap(quantities, self.names) if self.covariant
                     else {name: quantities[name] for name in self.names})
        try:
            value = self.fn(**arguments)
        except Exception as error:
            shapes = ", ".join(f"{name} {tuple(np.shape(getattr(v, '_array', v)))}"
                               for name, v in arguments.items())
            message = (f"{self.label} raised {type(error).__name__}: {error}\n"
                       f"  It was called with {shapes}"
                       + (" as Covariant wrappers; use contract(), norm(), trace(), det() "
                          "or eigenvalues() to form scalars." if self.covariant else "."))
            try:
                wrapped = type(error)(message)
            except Exception:
                wrapped = RuntimeError(message)
            raise wrapped from error
        if jnp.size(value) != 1:
            raise ValueError(f"{self.label} must return a scalar, but returned shape "
                             f"{jnp.shape(value)}.")
        return value


class ResistanceProblem:
    """Value and exact shape gradient of resistance functionals.

    solver is a StokesObject whose geometry supports the shape Jacobian
    and VolumeMoments. objective and each constraint are functions as
    described in ResistanceFunctional.

    volume sets the fixed volume; None uses the volume of the first shape
    evaluated, usually the initial guess. Pass volume=False to optimize the
    raw shape without rescaling. origin is "centroid", "reaction" (the
    center of reaction, where B is symmetric), "solver" (the coordinate
    origin of the geometry), or a fixed three-vector.
    """

    def __init__(self, solver, objective, *, constraints=(), volume=None,
                 origin="centroid", moment_order=None):
        if not solver.geometry.supports_jacobian:
            raise ValueError("The geometry must provide a shape Jacobian.")
        if isinstance(origin, str) and origin not in ("centroid", "reaction", "solver"):
            raise ValueError('origin must be "reaction", "centroid", "solver" or a three-vector.')
        self.solver = solver
        self.functionals = [ResistanceFunctional(objective)] + [
            ResistanceFunctional(c) for c in constraints]
        self.volume = volume
        self.origin = origin if isinstance(origin, str) else np.asarray(origin, dtype=float)
        self.moments = VolumeMoments(solver.geometry, moment_order)
        self.viscosity = solver.viscosity
        self.solves = 0
        self._cache = None

        def values(resistance, moment, params):
            quantities = self._quantities(resistance, moment, params)
            return jnp.stack([jnp.asarray(f(quantities), dtype=float).reshape(())
                              for f in self.functionals])

        self._values = jax.jit(values)
        self._gradients = jax.jit(jax.jacrev(values, argnums=(0, 1, 2)))

    def _quantities(self, resistance, moment, params):
        volume, first, second = moment
        centroid = first / volume
        if isinstance(self.origin, str):
            origin = {"centroid": centroid, "solver": jnp.zeros(3),
                      "reaction": None}[self.origin]
            if origin is None:
                origin = center_of_reaction(resistance)
        else:
            origin = jnp.asarray(self.origin)
        resistance = shift_origin(resistance, origin)
        second = second - jnp.outer(first, origin) - jnp.outer(origin, first) \
            + volume * jnp.outer(origin, origin)
        if self.volume is not False:
            # The origin moves with the body, which keeps a solver origin fixed.
            scale = (self._target_volume / volume) ** (1 / 3)
            resistance = scale_resistance(resistance, scale)
            volume, centroid, second = volume * scale**3, centroid * scale, second * scale**5
        quantities = kim_karrila_tensors_jax(resistance, self.viscosity)
        quantities.update(force_free_tensors(resistance, self.viscosity))
        quantities.update(R=resistance / self.viscosity, volume=volume, centroid=centroid,
                          second_moment=second, params=params)
        return quantities

    def _evaluate(self, params):
        params = np.asarray(params, dtype=float)
        if self._cache is not None and np.array_equal(self._cache[0], params):
            return self._cache[1]
        # Adjoint path: solve once, then contract the kernel derivative only
        # with each functional's df/dR instead of forming dR/dp.
        state = self.solver.forward(params)
        resistance = state["resistance"]
        self.solves += 1
        moment, moment_jacobian = self.moments(params, jacobian=True)
        if self.volume is None:
            self.volume = float(moment[0])
        if self.volume is not False:
            self._target_volume = self.volume
        values = np.asarray(self._values(resistance, moment, params))
        d_resistance, d_moment, d_params = (
            jax.tree_util.tree_map(np.asarray, g)
            for g in self._gradients(resistance, moment, params))
        gradients = self.solver.adjoint_gradient(state, d_resistance) + d_params
        for d_value, d_shape in zip(d_moment, moment_jacobian):
            gradients += np.tensordot(d_value, d_shape, axes=d_shape.ndim - 1)
        result = (values, gradients, resistance)
        self._cache = (params.copy(), result)
        return result

    def value(self, params, index=0):
        """Return functional index (0 is the objective) at params."""
        return float(self._evaluate(params)[0][index])

    def gradient(self, params, index=0):
        """Return the exact shape gradient of functional index at params."""
        return self._evaluate(params)[1][index].copy()

    def scale(self, params):
        """The factor that normalizes the shape at params to the fixed volume."""
        if self.volume is False:
            return 1.0
        self._evaluate(params)
        return float((self.volume / self.moments(params)[0]) ** (1 / 3))

    def quantities(self, params):
        """Return all named quantities at params as NumPy arrays."""
        resistance = self._evaluate(params)[2]
        moment = self.moments(params)
        quantities = self._quantities(resistance, moment, jnp.asarray(params, dtype=float))
        return {name: np.asarray(value) for name, value in quantities.items()}

    def symmetry(self, params, *, samples=3, seed=0, tolerance=1e-9):
        """Check each functional under rigid motions of the body, numerically.

        R, the volume moments and, for radial geometries, the parameters
        are transformed exactly as a rotated, mirrored or translated body
        would transform them, and every functional is re-evaluated.
        Returns one dict per functional with booleans "rotation" and
        "translation" and "mirror" set to "even", "odd" or "neither".
        Rotation is None when a functional uses params on a geometry
        whose parameters have no known rotation action.
        """
        params = np.asarray(params, dtype=float)
        resistance = self._evaluate(params)[2]
        moment = self.moments(params)
        base = np.asarray(self._values(resistance, moment, params))
        radial = isinstance(self.solver.geometry, RadialHarmonicGeometry)
        rng = np.random.default_rng(seed)

        def moved(matrix=np.eye(3), shift=np.zeros(3)):
            volume, first, second = moment
            transform = affine_rotation(matrix)
            r = transform @ resistance @ transform.T
            first, second = matrix @ first, matrix @ second @ matrix.T
            p = params
            if radial and not np.allclose(matrix, np.eye(3)):
                p = (radial_parity(self.solver.geometry) * params
                     if np.allclose(matrix, -np.eye(3))
                     else rotate_radial(self.solver.geometry, params, matrix))
            r = shift_origin(r, -shift)
            second = (second + np.outer(first, shift) + np.outer(shift, first)
                      + volume * np.outer(shift, shift))
            first = first + volume * shift
            return np.asarray(self._values(r, (volume, first, second), p))

        def same(values):
            return np.abs(values - base) <= tolerance * np.maximum(1, np.abs(base))

        rotations = [_random_rotation(rng) for _ in range(samples)]
        rotation = np.all([same(moved(q)) for q in rotations], axis=0)
        shift = 0.1 * np.cbrt(moment[0]) * rng.standard_normal((samples, 3))
        translation = np.all([same(moved(shift=c)) for c in shift], axis=0)
        inverted = moved(-np.eye(3))
        report = []
        for i, functional in enumerate(self.functionals):
            unknown = "params" in functional.names and not radial
            mirror = ("even" if same(inverted)[i]
                      else "odd" if abs(inverted[i] + base[i]) <= tolerance * max(1, abs(base[i]))
                      else "neither")
            report.append({"rotation": None if unknown else bool(rotation[i]),
                           "translation": bool(translation[i]), "mirror": mirror,
                           "covariant": functional.covariant})
        return report

    def check_gradient(self, params, index=0, step=1e-6, directions=None, seed=0):
        """Compare the gradient with centered differences along directions.

        Returns (analytic, finite_difference) directional derivatives.
        Random unit directions are used when none are given.
        """
        params = np.asarray(params, dtype=float)
        if directions is None:
            directions = np.random.default_rng(seed).standard_normal((3, len(params)))
        directions = np.atleast_2d(directions)
        directions = directions / np.linalg.norm(directions, axis=1)[:, None]
        gradient = self.gradient(params, index)
        analytic = directions @ gradient
        difference = np.array([
            (self.value(params + step * d, index) - self.value(params - step * d, index))
            / (2 * step) for d in directions])
        return analytic, difference


def _random_rotation(rng):
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def principal_rotation(second_moment):
    """Proper rotation taking the principal axes of a second moment to x, y, z.

    Axes are sorted by decreasing moment. Each axis sign makes its largest
    component positive, and the last axis is flipped if needed for det +1.
    The axes are not unique where moments are equal.
    """
    values, vectors = np.linalg.eigh(np.asarray(second_moment))
    vectors = vectors[:, ::-1]
    vectors *= np.sign(vectors[np.abs(vectors).argmax(axis=0), range(3)])
    if np.linalg.det(vectors) < 0:
        vectors[:, 2] *= -1
    return vectors.T


class ShapeOptimizationResult:
    """Optimized parameters, the volume scale and the final quantities."""

    def __init__(self, problem, scipy_result, history, symmetry=None):
        self.scipy_result = scipy_result
        self.params = np.asarray(scipy_result.x)
        self.success = bool(scipy_result.success)
        self.message = scipy_result.message
        self.objective = problem.value(self.params)
        self.constraints = [problem.value(self.params, i)
                            for i in range(1, len(problem.functionals))]
        self.scale = problem.scale(self.params)
        self.volume = problem.volume
        self.quantities = problem.quantities(self.params)
        self.history = history
        self.solves = problem.solves
        self.symmetry = symmetry
        self.canonical_params = None
        geometry = problem.solver.geometry
        if isinstance(geometry, RadialHarmonicGeometry):
            # Rotate the optimum into its principal axes so optima compare.
            self.canonical_rotation = principal_rotation(self.quantities["second_moment"])
            self.canonical_params = rotate_radial(geometry, self.params,
                                                  self.canonical_rotation)

    def scaled_radial(self, geometry):
        """Return (radius, params) for the volume-normalized radial shape."""
        return self.scale * geometry.radius, self.scale * self.params

    def __repr__(self):
        return (f"ShapeOptimizationResult(success={self.success}, objective={self.objective:.6g}, "
                f"scale={self.scale:.6g}, solves={self.solves}, message={self.message!r})")


def optimize_shape(solver, objective, params0=None, *, maximize=False, constraints=(),
                   volume=None, origin="centroid", bounds=None, method=None,
                   options=None, moment_order=None, callback=None, normalize=True,
                   min_radius="auto", center="auto", rotation_slice="auto"):
    """Minimize (or maximize) a resistance functional over shape parameters.

    objective and constraints are functions of Kim-Karrila quantities; see
    ResistanceFunctional. Each constraint is a pair (fn, kind) with kind
    "eq" (fn = 0) or "ineq" (fn >= 0). volume and origin are as in
    ResistanceProblem. bounds is a sequence of (low, high) per parameter
    or one pair for all. method defaults to L-BFGS-B without constraints
    and SLSQP with them; any gradient-based scipy.optimize.minimize method
    that accepts these arguments works. normalize divides the objective
    by its magnitude at params0 inside the optimizer, since SLSQP and
    L-BFGS-B use absolute tolerances; reported values are unscaled.

    For RadialHarmonicGeometry, min_radius adds the linear constraint
    radius + sum r_lm Y_lm >= min_radius on a dense set of directions,
    which keeps trial shapes valid. "auto" uses 0.2 * geometry.radius and
    None disables it. The constraint selects SLSQP by default.

    Gauge handling. center adds the equality constraint centroid = 0, so
    radial rays stay centred on the body; "auto" enables it for radial
    geometries. rotation_slice quotients out rotations, which leave every
    rotation-invariant functional unchanged: the linear constraints
    (G_k p0) . p = 0 pick, on each rotation orbit, the representative
    closest to the starting shape p0. Every orbit meets this slice. "auto"
    enables it for radial geometries when ResistanceProblem.symmetry()
    finds every functional rotation invariant. Generators that vanish at
    p0, for example on a sphere, are skipped. For JaxGeometry, parameter
    directions that only relabel the surface raise a warning.
    Returns ShapeOptimizationResult.
    """
    geometry = solver.geometry
    params0 = np.asarray(geometry.parameters(params0), dtype=float).copy()
    functions, kinds = [], []
    for item in constraints:
        fn, kind = item
        if kind not in ("eq", "ineq"):
            raise ValueError('Constraint kinds are "eq" or "ineq".')
        functions.append(fn)
        kinds.append(kind)
    problem = ResistanceProblem(solver, objective, constraints=functions, volume=volume,
                                origin=origin, moment_order=moment_order)
    if bounds is not None and np.ndim(bounds) == 1:
        bounds = [tuple(bounds)] * len(params0)
    scipy_constraints = []
    if isinstance(geometry, RadialHarmonicGeometry) and min_radius is not None:
        if isinstance(min_radius, str):
            if min_radius != "auto":
                raise ValueError('min_radius must be "auto", None or a length.')
            min_radius = 0.2 * geometry.radius
        directions = np.vstack([solver.targets, _sphere_coordinates(
            max(24, 2 * geometry.degree + 8))[0]])
        values = harmonics(directions, geometry.shape_modes)
        scipy_constraints.append({
            "type": "ineq",
            "fun": lambda p: geometry.radius - min_radius + values @ p,
            "jac": lambda p: values})
    symmetry = problem.symmetry(params0)
    radial = isinstance(geometry, RadialHarmonicGeometry)
    if center == "auto":
        center = radial
    if center:
        scipy_constraints.append({
            "type": "eq",
            "fun": lambda p: problem.moments(p)[1] / problem.moments(p)[0],
            "jac": lambda p: _centroid_jacobian(problem.moments, p)})
    if rotation_slice == "auto":
        rotation_slice = radial and all(item["rotation"] for item in symmetry)
    if rotation_slice:
        if not radial:
            raise ValueError("rotation_slice needs a RadialHarmonicGeometry.")
        tangents = np.einsum("kpq,q->kp", rotation_generators(geometry), params0)
        u, singular, _ = np.linalg.svd(tangents.T, full_matrices=False)
        rows = u[:, singular > 1e-8 * max(1.0, np.linalg.norm(params0))].T
        if len(rows):
            scipy_constraints.append({"type": "eq", "fun": lambda p: rows @ (p - params0),
                                      "jac": lambda p: rows})
    if isinstance(geometry, JaxGeometry):
        flagged = relabeling_directions(geometry, params0)[2]
        if len(flagged):
            warnings.warn(f"{len(flagged)} parameter direction(s) mostly slide points along "
                          "the surface. They are flat in the continuum, so the optimizer may "
                          "exploit quadrature error along them. See relabeling_directions().",
                          stacklevel=2)
    if method is None:
        method = "SLSQP" if constraints or scipy_constraints else "L-BFGS-B"
    scipy_constraints += [
        {"type": kind,
         "fun": lambda p, i=i: problem.value(p, i),
         "jac": lambda p, i=i: problem.gradient(p, i)}
        for i, kind in enumerate(kinds, start=1)]
    history = []

    def fun(p):
        return sign * problem.value(p), sign * problem.gradient(p)

    def record(p, *args):
        history.append(problem.value(p))
        if callback is not None:
            callback(p)

    # The first evaluation also fixes the default volume from the initial shape.
    initial = problem.value(params0)
    sign = -1.0 if maximize else 1.0
    if normalize and initial != 0 and np.isfinite(initial):
        sign /= abs(initial)
    record(params0)
    kwargs = {"bounds": bounds, "options": options or {}, "callback": record}
    if scipy_constraints:
        kwargs["constraints"] = scipy_constraints
    result = minimize(fun, params0, jac=True, method=method, **kwargs)
    return ShapeOptimizationResult(problem, result, history, symmetry)


def _centroid_jacobian(moments, params):
    (volume, first, _), (d_volume, d_first, _) = moments(params, jacobian=True)
    return d_first / volume - np.outer(first, d_volume) / volume**2


def resistance_tensors(solver, params=None, *, origin="reaction", volume=None):
    """Named tensors exactly as objectives see them, after one solve.

    Returns the dict of ResistanceFunctional quantities (Kim-Karrila blocks
    divided by viscosity, force-free tensors, moments) for the shape at
    params, about origin ("reaction", "centroid", "solver" or a point). With
    volume=None the shape keeps its own size; pass a volume to rescale it as
    StokesOptimizer does. Also returns "origin_point", the origin used in
    solver coordinates, and "scale", the rescaling factor.
    """
    flat = solver.geometry.parameters(params)
    problem = ResistanceProblem(solver, lambda R: R[0, 0],
                                volume=False if volume is None else volume, origin=origin)
    resistance = solver.solve(flat)
    moment = problem.moments(flat)
    if volume is not None:
        problem._target_volume = volume
    quantities = problem._quantities(resistance, moment, jnp.asarray(flat))
    out = {name: np.asarray(value) for name, value in quantities.items()}
    volume_now, first = float(moment[0]), np.asarray(moment[1])
    out["scale"] = 1.0 if volume is None else float((volume / volume_now) ** (1 / 3))
    if isinstance(origin, str):
        point = {"reaction": np.asarray(center_of_reaction(resistance)),
                 "centroid": first / volume_now, "solver": np.zeros(3)}[origin]
    else:
        point = np.asarray(origin, dtype=float)
    out["origin_point"] = out["scale"] * point
    return out
