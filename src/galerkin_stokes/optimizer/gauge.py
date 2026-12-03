"""Automatic gauge detection: parameter directions that do not change the shape.

StokesOptimizer calls gauge_directions at the start point and freezes the
directions it finds with linear equality constraints.

Importing this module imports JAX and enables 64-bit floats.
"""

import jax
import jax.numpy as jnp
import numpy as np

from galerkin_stokes.solver.problem import _surface_maps

jax.config.update("jax_enable_x64", True)


def gauge_directions(geometry, solver, params, *, rigid=True, dilation=True,
                     tolerance=1e-3):
    """Find parameter directions that do not change the shape.

    A direction v moves the surface with velocity dx/dp v. Only its normal
    component changes the shape, and normal components matching a rigid
    motion (or a dilation) change it only by that motion. The normal
    fraction is the area integral of the remaining normal velocity
    squared over that of the full velocity squared. Directions with
    fraction below tolerance are gauge.

    Returns (fractions, directions, gauge) with directions as rows,
    sorted by fraction, and gauge the rows below tolerance.
    """
    maps = _surface_maps(geometry)
    params = jnp.asarray(params, dtype=float)
    nodes = solver.targets
    # Orthonormal tangent pair at each node of the unit sphere.
    axis = np.eye(3)[np.argmin(np.abs(nodes), axis=1)]
    first = np.cross(nodes, axis)
    first /= np.linalg.norm(first, axis=1)[:, None]
    second = np.cross(nodes, first)
    velocities, normals, measures, points = [], [], [], []
    for fn in maps:
        surface = lambda d, fn=fn: fn(d, params)
        x, x1 = jax.jvp(surface, (jnp.asarray(nodes),), (jnp.asarray(first),))
        x2 = jax.jvp(surface, (jnp.asarray(nodes),), (jnp.asarray(second),))[1]
        normal = np.array(jnp.cross(x1, x2))
        area = np.linalg.norm(normal, axis=1)
        normal /= area[:, None]
        # Orient outward with the divergence theorem's sign.
        if np.sum(np.asarray(x) * normal * area[:, None]) < 0:
            normal = -normal
        velocities.append(np.asarray(jax.jacfwd(fn, argnums=1)(jnp.asarray(nodes), params)))
        normals.append(normal)
        measures.append(solver.weights * area)
        points.append(np.asarray(x))
    velocity = np.concatenate(velocities)          # (n, 3, P)
    normal = np.concatenate(normals)
    measure = np.concatenate(measures)
    x = np.concatenate(points)
    root = np.sqrt(measure)
    normal_velocity = root[:, None] * np.einsum("nc,ncp->np", normal, velocity)
    fields = []
    if rigid:
        center = np.average(x, axis=0, weights=measure)
        for e in np.eye(3):
            fields.append(normal @ e)
            fields.append(np.einsum("nc,nc->n", normal, np.cross(e, x - center)))
    if dilation:
        fields.append(np.einsum("nc,nc->n", normal, x))
    if fields:
        basis = np.linalg.qr(root[:, None] * np.array(fields).T)[0]
        normal_velocity = normal_velocity - basis @ (basis.T @ normal_velocity)
    total = np.einsum("n,ncp,ncq->pq", measure, velocity, velocity)
    physical = normal_velocity.T @ normal_velocity
    factor = np.linalg.cholesky(total + 1e-14 * np.trace(total) * np.eye(len(total)))
    inverse = np.linalg.inv(factor)
    fractions, vectors = np.linalg.eigh(inverse @ physical @ inverse.T)
    vectors = (inverse.T @ vectors).T
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    return fractions, vectors, vectors[fractions < tolerance]


__all__ = ["gauge_directions"]
