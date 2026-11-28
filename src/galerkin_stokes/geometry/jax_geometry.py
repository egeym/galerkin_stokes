"""JAX-differentiated geometries for galerkin_stokes.

Importing this module imports JAX and turns on 64-bit floats for the whole
process (jax_enable_x64), which the Galerkin solve needs. The rest of
galerkin_stokes never imports JAX, so JAX stays an optional dependency.
"""

import jax
import jax.numpy as jnp
import numpy as np

from galerkin_stokes.geometry.base import Geometry

jax.config.update("jax_enable_x64", True)


class JaxGeometry(Geometry):
    """A surface x = fn(directions, params) differentiated by JAX.

    fn must be a pure JAX function taking unit directions of shape (n, 3)
    and a parameter vector of shape (P,), and returning points of shape
    (n, 3). params are the default parameters, used by solve() when none
    are passed; their length fixes parameter_count. jax.jacfwd supplies
    dx/dp for the shape Jacobian, and both are jit-compiled. Arrays are
    converted to NumPy at the boundary, so the solver never sees JAX.
    degree is a harmonic degree hint for the default quadrature order.
    """

    supports_jacobian = True

    def __init__(self, fn, params, *, degree=0):
        params = np.asarray(params, dtype=float)
        if params.ndim != 1:
            raise ValueError("params must be a one-dimensional parameter vector.")
        self.fn = fn
        self.default_params = params
        self.parameter_count = len(params)
        self.degree = degree
        self._points = jax.jit(fn)
        # jacfwd returns (n, 3, P); the solver wants (n, P, 3).
        self._tangents = jax.jit(
            lambda directions, p: jnp.swapaxes(jax.jacfwd(fn, argnums=1)(directions, p), 1, 2)
        )

    def parameters(self, params):
        if params is None:
            return self.default_params
        params = np.asarray(params, dtype=float)
        if params.shape != (self.parameter_count,):
            raise ValueError(f"Supply {self.parameter_count} geometry parameters.")
        return params

    def points(self, directions, values, params):
        flat = np.asarray(directions, dtype=float).reshape(-1, 3)
        points = np.asarray(self._points(flat, params))
        if points.shape != flat.shape or not np.all(np.isfinite(points)):
            raise ValueError("fn must return one finite Cartesian point per direction.")
        return points.reshape(np.shape(directions))

    def point_tangents(self, directions, values, params):
        shape = np.shape(directions)
        flat = np.asarray(directions, dtype=float).reshape(-1, 3)
        tangents = np.asarray(self._tangents(flat, params))
        if not np.all(np.isfinite(tangents)):
            raise ValueError("fn has a non-finite derivative at some quadrature node.")
        return tangents.reshape(*shape[:-1], self.parameter_count, 3)
