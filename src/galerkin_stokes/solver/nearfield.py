"""Near-singular quadrature for the cross blocks of a Composite.

A cross block K_ij pairs test functions on part i with densities on part
j through the Stokeslet. The block integrates the inner (source) integral
over part j with the smooth outer product rule. That rule converges
exponentially, but at a rate set by the distance from the target to part
j over the node spacing: a target on part i within a few node spacings of
part j sees a nearly singular integrand that the rule resolves poorly.
Near contact this error grows until K loses positive definiteness.

For every such target this module replaces the smooth-rule inner
integral with an accurate one:

1. The closest point X_j(omega*) to the target is found by Gauss-Newton
   on the sphere, from the nearest source node.
2. The inner integral uses polar coordinates (theta, phi) about omega*.
   The Stokeslet behaves there like 1 / sqrt(d^2 + s^2 theta^2), d the
   distance and s the stretch of the map, so in theta it has complex
   singularities at +-i delta, delta = d / s. The substitution
   theta = delta sinh(u) removes them (its Jacobian delta cosh(u) ~
   sqrt(delta^2 + theta^2)), and Gauss-Legendre in u with a trapezoid
   rule in phi then converges quickly however small d is.

The correction is (accurate - smooth) for the near targets only, so the
cost scales with the number of near targets, and far parts are untouched.
The rule's nodes, centres and widths are constants; the surface maps and
the target points are evaluated inside JAX, so shape derivatives of the
corrected block are exact derivatives of the corrected quadrature.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss

from galerkin_stokes.core.harmonics import harmonics

jax.config.update("jax_enable_x64", True)

# Surface maps enter as fn(directions, w): a part's shared map and its small
# local parameter vector w, so one compiled program serves every part with
# the same surface function (see shapes._SharedPartMap).


def tangent_frames(centers):
    """Unit vectors e1, e2 completing each unit centre to a right-handed frame."""
    helper = jnp.where(jnp.abs(centers[:, :1]) < 0.9, jnp.array([[1.0, 0.0, 0.0]]),
                       jnp.array([[0.0, 1.0, 0.0]]))
    e1 = jnp.cross(centers, helper)
    e1 = e1 / jnp.linalg.norm(e1, axis=1, keepdims=True)
    return e1, jnp.cross(centers, e1)


@partial(jax.jit, static_argnames=("fn", "iterations"))
def closest_points(fn, w, targets, start, iterations=12):
    """Closest points of the surface x = fn(d, w) to each target.

    start holds unit directions to begin from (the nearest source nodes).
    Returns (directions, distances, stretch): the unit direction omega* of
    each closest point, its distance to the target, and the largest
    singular value of dX/d(omega) there (the map's stretch). Gauss-Newton
    in the tangent plane, steps capped at 0.5 rad.
    """

    def point(alpha, center, e1, e2):
        direction = center + alpha[0] * e1 + alpha[1] * e2
        return fn((direction / jnp.linalg.norm(direction))[None, :], w)[0]

    value = jax.vmap(point, in_axes=(None, 0, 0, 0))
    jacobian = jax.vmap(jax.jacfwd(point), in_axes=(None, 0, 0, 0))
    zero = jnp.zeros(2)

    def linearize(centers):
        e1, e2 = tangent_frames(centers)
        return e1, e2, value(zero, centers, e1, e2) - targets, jacobian(zero, centers, e1, e2)

    def body(_, centers):
        e1, e2, residual, J = linearize(centers)
        normal = jnp.einsum("nci,ncj->nij", J, J) + 1e-14 * jnp.eye(2)
        step = -jnp.linalg.solve(normal, jnp.einsum("nci,nc->ni", J, residual)[..., None])[..., 0]
        length = jnp.linalg.norm(step, axis=1, keepdims=True)
        step = step * jnp.minimum(1.0, 0.5 / jnp.maximum(length, 1e-300))
        centers = centers + step[:, :1] * e1 + step[:, 1:] * e2
        return centers / jnp.linalg.norm(centers, axis=1, keepdims=True)

    centers = jax.lax.fori_loop(0, iterations, body, start)
    _, _, residual, J = linearize(centers)
    stretch = jnp.linalg.svd(J, compute_uv=False)[:, 0]
    return centers, jnp.linalg.norm(residual, axis=1), stretch


@partial(jax.jit, static_argnames=("n_theta", "n_phi"))
def polar_rule(centers, deltas, n_theta, n_phi):
    """Graded polar rules on the sphere about each centre.

    Returns directions (n, n_theta * n_phi, 3) and weights (n, n_theta * n_phi)
    for the surface measure of the unit sphere, with theta = delta sinh(u).
    """
    deltas = jnp.maximum(deltas, 1e-12)
    e1, e2 = tangent_frames(centers)
    x, w = (jnp.asarray(a) for a in leggauss(n_theta))
    top = jnp.arcsinh(jnp.pi / deltas)                                   # u at theta = pi
    u = (x[None, :] + 1) / 2 * top[:, None]                              # (n, n_theta)
    theta = deltas[:, None] * jnp.sinh(u)
    d_theta = deltas[:, None] * jnp.cosh(u) * (w[None, :] * top[:, None] / 2)
    phi = 2 * jnp.pi * jnp.arange(n_phi) / n_phi
    sin_t, cos_t = jnp.sin(theta)[:, :, None], jnp.cos(theta)[:, :, None]
    ring = jnp.cos(phi)[None, None, :, None] * e1[:, None, None, :] \
        + jnp.sin(phi)[None, None, :, None] * e2[:, None, None, :]        # (n, 1, n_phi, 3)
    directions = cos_t[..., None] * centers[:, None, None, :] + sin_t[..., None] * ring
    weights = jnp.broadcast_to((sin_t * d_theta[:, :, None]) * (2 * jnp.pi / n_phi),
                               theta.shape + (n_phi,))
    count = n_theta * n_phi
    return directions.reshape(len(centers), count, 3), weights.reshape(len(centers), count)


def stokeslet(z):
    """(I + z z^T / |z|^2) / |z| for displacements z (..., 3)."""
    distance = jnp.linalg.norm(z, axis=-1)
    unit = z / distance[..., None]
    return (jnp.eye(3) + unit[..., :, None] * unit[..., None, :]) / distance[..., None, None]


def correction_block(fn_target, fn_source, w_target, w_source, target_directions,
                     target_tests, source_directions, source_tests, rule_directions,
                     rule_weights, modes, prefactor):
    """Near correction to a cross block, (3 modes, 3 modes), in JAX.

    fn_target and fn_source are the two parts' surface maps, with local
    parameter vectors w_target and w_source. target_directions (n, 3) and
    target_tests (n, modes) are the near targets' outer-rule directions and
    weighted test functions. source_directions (N, 3) and source_tests
    (N, modes) are the source part's outer-rule nodes and weighted
    harmonics, as the smooth block uses them. rule_directions (n, Q, 3) and
    rule_weights (n, Q) are each near target's polar rule.
    """
    targets = fn_target(target_directions, w_target)                    # (n, 3)
    sources = fn_source(source_directions, w_source)                    # (N, 3)
    count = rule_directions.shape[1]
    images = fn_source(rule_directions.reshape(-1, 3), w_source).reshape(-1, count, 3)

    def one(carry, item):
        target, tests, directions, weights, image = item
        accurate = jnp.einsum("q,qcd,qb->cbd", weights, stokeslet(target - image),
                              harmonics(directions, modes, xp=jnp))
        smooth = jnp.einsum("scd,sb->cbd", stokeslet(target - sources), source_tests)
        return carry + jnp.einsum("a,cbd->acbd", tests, accurate - smooth), None

    size = len(modes)
    start = jnp.zeros((size, 3, size, 3))
    block, _ = jax.lax.scan(one, start, (targets, target_tests, rule_directions, rule_weights,
                                         images))
    return (prefactor * block).reshape(3 * size, 3 * size)
