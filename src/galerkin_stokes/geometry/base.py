"""Sphere-parameterized surfaces for the Galerkin solver."""

import numpy as np
from scipy.linalg import null_space

from galerkin_stokes.core.harmonics import coordinate_products, harmonics, product_sphere_rule


class Geometry:
    """A closed surface parameterized by directions on the unit sphere.

    StokesObject is written against this interface only. A geometry maps
    unit directions omega of shape (..., 3) to points x(omega; params) of
    the same shape on a closed, regular, nonintersecting surface. params
    are the geometry's own shape parameters, passed to every solve, so one
    solver can be reused across shape updates. Geometries without
    parameters take params=None.

    Subclasses must implement points(). They may also:

    * list scalar harmonics in harmonic_modes. The solver evaluates them at
      every quadrature node, sharing columns with the density basis, and
      passes them to points() as values. degree is their highest degree
      and sets the default quadrature order.
    * override rhs() and gauge() with analytic versions. The defaults use
      the outer quadrature and are valid for any geometry.
    * provide a shape Jacobian by setting supports_jacobian and implementing
      point_tangents(), which returns dx/dp at each node. The right-hand
      side and gauge derivatives then follow by quadrature. A geometry whose
      tangents factor as w_h(omega) d(omega) can also return that factored
      form from separable_tangents() to use the faster compiled contraction.
    """

    harmonic_modes = ()
    degree = 0
    parameter_count = 0
    supports_jacobian = False

    def parameters(self, params):
        """Validate and normalize shape parameters for one solve."""
        if params is not None:
            raise ValueError("This geometry takes no shape parameters.")
        return None

    def points(self, directions, values, params):
        """Return surface points for unit directions of shape (..., 3).

        values holds the geometry's harmonic_modes at the same directions,
        with shape (..., len(harmonic_modes)).
        """
        raise NotImplementedError

    def rhs(self, solver, params, configuration, points):
        """Project the eleven affine boundary velocities onto the test modes.

        points are this geometry's reference points at solver.targets.
        """
        if configuration is not None:
            points = configuration.transform(points)
        velocities = solver.translations.T + np.einsum("jcd,sd->scj", solver.gradients, points)
        return np.einsum(
            "s,sa,scj->acj", solver.weights, solver.tests, velocities
        ).reshape(-1, 11)

    def gauge_vector(self, solver, params, configuration, points):
        """Return g with the gauge g . C = 0 on density coefficients C.

        For q = J f, the pressure null density is J n. The gauge pairs q
        with X since integral_surface X dot n = 3 times volume. Centering
        removes arbitrary dependence on physical translation.
        """
        points = points @ _linear_part(configuration).T
        points = points - np.average(points, axis=0, weights=solver.weights)
        gauge = solver.tests.T @ (solver.weights[:, None] * points)
        if not np.any(gauge):
            raise ValueError("The surface has no resolved pressure gauge. Increase response_L.")
        return gauge.reshape(-1)

    def gauge(self, solver, params, configuration, points):
        """Columns spanning densities orthogonal to the pressure null density."""
        return null_space(self.gauge_vector(solver, params, configuration, points)[None, :])

    def point_tangents(self, directions, values, params):
        """Return dx/dp at unit directions, shape (..., parameter_count, 3).

        Tangents are in the reference frame, before any affine configuration.
        """
        raise NotImplementedError

    def separable_tangents(self, directions, values):
        """Optionally return (w, d) with dx/dp_h = w_h d, or None."""
        return None

    def rhs_derivative(self, solver, params, configuration, tangents):
        """Return dD/dp, shape (3 * len(response_modes), 11, parameter_count).

        tangents are point_tangents() at solver.targets.
        """
        motions = tangents @ _linear_part(configuration).T
        derivative = np.einsum("s,sa,jcd,shd->acjh", solver.weights, solver.tests,
                               solver.gradients, motions, optimize=True)
        return derivative.reshape(-1, 11, tangents.shape[-2])

    def gauge_vector_derivative(self, solver, params, configuration, tangents):
        """Return dg/dp, shape (3 * len(response_modes), parameter_count).

        Return None when the gauge does not depend on the shape parameters.
        """
        motions = tangents @ _linear_part(configuration).T
        motions = motions - np.einsum("s,shc->hc", solver.weights, motions) / solver.weights.sum()
        derivative = np.einsum("s,sa,shc->ach", solver.weights, solver.tests, motions,
                               optimize=True)
        return derivative.reshape(-1, tangents.shape[-2])


def _linear_part(configuration):
    return np.eye(3) if configuration is None else configuration.matrix[:3, :3]


class SurfaceMapGeometry(Geometry):
    """A fixed surface given by a callable from unit directions to points.

    surface takes unit directions of shape (n, 3) and returns physical
    points of shape (n, 3). Parameters belong to the callable, which can
    evaluate an analytic surface or a Cartesian harmonic expansion.
    """

    def __init__(self, surface):
        if not callable(surface):
            raise TypeError("surface must be callable.")
        self.surface = surface

    def points(self, directions, values, params):
        flat = np.asarray(directions).reshape(-1, 3)
        points = np.asarray(self.surface(flat), dtype=float)
        if points.shape != flat.shape or not np.all(np.isfinite(points)):
            raise ValueError("surface must return one finite Cartesian point per direction.")
        return points.reshape(np.shape(directions))


class RadialHarmonicGeometry(Geometry):
    """Star-shaped surface x = (radius + sum r_lm Y_lm(omega)) omega.

    Shape parameters are the additive radial coefficients r_lm for
    1 <= ell <= shape_L, in increasing (degree, order) order as listed in
    shape_modes. The mean radius is fixed. The right-hand side and gauge
    are analytic, and the analytic shape Jacobian is supported.
    """

    supports_jacobian = True

    def __init__(self, shape_L=5, radius=1):
        if shape_L < 0 or radius <= 0:
            raise ValueError("Use a nonnegative shape degree and a positive radius.")
        self.radius = radius
        # Degree zero is represented separately by the mean radius.
        self.shape_modes = [(l, m) for l in range(1, shape_L + 1)
                            for m in range(-l, l + 1)]
        self.harmonic_modes = self.shape_modes
        self.degree = shape_L
        self.parameter_count = len(self.shape_modes)
        self._invariants = {}

    def parameters(self, params):
        if params is None:
            return np.zeros(self.parameter_count)
        params = np.asarray(params, dtype=float)
        if params.shape != (self.parameter_count,):
            raise ValueError("Supply one coefficient per entry in shape_modes.")
        return params

    def points(self, directions, values, params):
        radii = self.radius + values @ params
        if np.any(radii <= 0):
            raise ValueError("Radius must be positive at every quadrature node.")
        return radii[..., None] * directions

    def project_harmonics(self, radius_function, *, quadrature_order=None):
        """Return (mean_radius, coefficients) for an analytic radial profile.

        radius_function takes an array of unit directions (n, 3) and returns
        one positive radius per direction, or a scalar for a constant radius.
        Coefficients are additive lengths ordered as in self.shape_modes.
        The projection does not change this geometry's fixed mean radius.
        """
        max_degree = self.degree
        if quadrature_order is None:
            quadrature_order = max(24, 2 * max_degree + 4)
        if not isinstance(quadrature_order, (int, np.integer)) or quadrature_order <= max_degree:
            raise ValueError("Projection quadrature order must exceed the shape degree.")
        directions, weights = product_sphere_rule(quadrature_order)
        radii = np.asarray(radius_function(directions), dtype=float)
        if radii.ndim == 0:
            radii = np.broadcast_to(radii, weights.shape)
        if radii.shape != weights.shape or not np.all(np.isfinite(radii) & (radii > 0)):
            raise ValueError("The profile must return a finite positive radius per direction.")

        # R is the spherical average. Project the remaining radial function
        # onto the real orthonormal modes with degree at least one.
        mean_radius = weights @ radii / (4 * np.pi)
        basis = harmonics(directions, self.shape_modes)
        coefficients = basis.T @ (weights * (radii - mean_radius))
        return mean_radius, coefficients

    def _bind(self, solver):
        """Build the shape-independent projections for one density basis."""
        key = (tuple(solver.response_modes), solver.gradients.tobytes(),
               solver.translations.tobytes())
        invariants = self._invariants.get(key)
        if invariants is None:
            # Multiplication by a Cartesian coordinate couples degrees ell ± 1.
            # Include Y00 to obtain the projection of omega itself.
            products = coordinate_products(solver.response_modes, [(0, 0)] + self.shape_modes)
            invariants = {
                "radial_projection": np.sqrt(4 * np.pi) * products[:, :, 0],
                "shape_projection": products[:, :, 1:],
            }
            invariants["gauge"] = self._gauge_for(invariants, np.eye(3))
            invariants["rhs_derivative"] = self._project_shape_derivative(
                invariants, solver.gradients)
            invariants["sphere_rhs"] = self._constant_rhs(
                invariants, solver.gradients, solver.translations)
            self._invariants[key] = invariants
        return invariants

    def rhs(self, solver, params, configuration, points):
        # The integrals are analytic: no quadrature is needed.
        invariants = self._bind(solver)
        if configuration is None:
            return invariants["sphere_rhs"] + invariants["rhs_derivative"] @ params
        gradients = solver.gradients @ configuration.matrix[:3, :3]
        translations = solver.translations + solver.gradients @ configuration.matrix[:3, 3]
        return (self._constant_rhs(invariants, gradients, translations)
                + self._project_shape_derivative(invariants, gradients) @ params)

    def gauge_vector(self, solver, params, configuration, points):
        # F omega pairs positively with the mapped pressure null density.
        projection = self._bind(solver)["radial_projection"]
        return (projection @ _linear_part(configuration).T).reshape(-1)

    def gauge(self, solver, params, configuration, points):
        invariants = self._bind(solver)
        if configuration is None:
            return invariants["gauge"]
        return self._gauge_for(invariants, configuration.matrix[:3, :3])

    def gauge_vector_derivative(self, solver, params, configuration, tangents):
        # The gauge uses the reference sphere, so it is shape independent.
        return None

    def point_tangents(self, directions, values, params):
        return values[..., :, None] * directions[..., None, :]

    def separable_tangents(self, directions, values):
        # dx/dr_h = Y_h(omega) omega, so the weights are the shape harmonics.
        return values, directions

    def rhs_derivative(self, solver, params, configuration, tangents):
        invariants = self._bind(solver)
        if configuration is None:
            return invariants["rhs_derivative"]
        return self._project_shape_derivative(
            invariants, solver.gradients @ configuration.matrix[:3, :3])

    @staticmethod
    def _gauge_for(invariants, linear):
        projection = invariants["radial_projection"]
        if len(projection) == 1:
            return np.eye(3)
        # F omega pairs positively with the mapped pressure null density.
        gauge = projection @ linear.T
        return null_space(gauge.reshape(1, -1))

    def _constant_rhs(self, invariants, gradients, translations):
        rhs = self.radius * np.einsum(
            "ad,jcd->acj", invariants["radial_projection"], gradients)
        rhs[0] += np.sqrt(4 * np.pi) * translations.T
        return rhs.reshape(-1, 11)

    def _project_shape_derivative(self, invariants, gradients):
        rhs = np.einsum("adh,jcd->acjh", invariants["shape_projection"], gradients)
        return rhs.reshape(-1, 11, self.parameter_count)
