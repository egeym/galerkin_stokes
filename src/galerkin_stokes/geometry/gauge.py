"""How rigid motions and relabelings act on shape parameters.

The physical symmetry of a resistance functional is relabeling of the
sphere times rigid motions of the body. Shape parameters see less:

* RadialHarmonicGeometry fixes labels as ray directions, so it has no
  relabeling freedom. Rotations act exactly and linearly on each degree
  (Wigner-D blocks), and rotation_generators() returns their
  infinitesimal generators. Translations do not act on the parameters
  at finite degree, because moving the body moves the ray origin.
* Surface parameters can contain pure relabelings, which move points
  along the surface. They are flat in the continuum but not after
  discretization, so an optimizer can exploit quadrature error along
  them. relabeling_directions() finds them.

Importing this module imports JAX and enables 64-bit floats.
"""

import jax
import jax.numpy as jnp
import numpy as np

from galerkin_stokes.core.harmonics import harmonics, product_sphere_rule

jax.config.update("jax_enable_x64", True)


def rotate_radial(geometry, params, matrix):
    """Return radial coefficients of the body rotated by matrix.

    The new radius is r(matrix.T omega). matrix may be improper. The
    projection is exact, since rotations keep each harmonic degree, and
    the mean radius is unchanged.
    """
    params = geometry.parameters(params)
    matrix = np.asarray(matrix, dtype=float)
    order = 2 * geometry.degree + 4
    directions, weights = product_sphere_rule(order)
    basis = harmonics(directions, geometry.shape_modes)
    # Row directions @ matrix is matrix.T applied to each direction.
    rotated = harmonics(directions @ matrix, geometry.shape_modes) @ params
    return basis.T @ (weights * rotated)


def rotation_generators(geometry):
    """Return the (3, P, P) generators with d/dt rotate_radial(exp(t [e_k]x)) = G_k p.

    Each generator is antisymmetric and block diagonal by degree.
    """
    order = 2 * geometry.degree + 4
    directions, weights = product_sphere_rule(order)
    modes = geometry.shape_modes
    basis = harmonics(directions, modes)
    evaluate = lambda d: harmonics(d, modes, xp=jnp)
    generators = []
    for axis in np.eye(3):
        # r(exp(-t K) omega) moves the argument along -(axis x omega).
        motion = -np.cross(axis, directions)
        derivative = np.asarray(jax.jvp(evaluate, (jnp.asarray(directions),),
                                        (jnp.asarray(motion),))[1])
        generators.append(basis.T @ (weights[:, None] * derivative))
    return np.array(generators)


def radial_parity(geometry):
    """Signs (-1)**ell that implement inversion x -> -x on radial coefficients."""
    return np.array([(-1.0) ** ell for ell, _ in geometry.shape_modes])


def relabeling_directions(geometry, params=None, *, order=None, tolerance=0.05):
    """Find parameter directions of a Surface that mostly slide points along the surface.

    For each direction v, the normal fraction is the area integral of
    (dx/dp v . n)**2 divided by that of |dx/dp v|**2. It is one for
    purely normal motion and zero for a pure relabeling. Returns
    (fractions, directions), sorted ascending, with the directions as
    rows. Directions below tolerance are returned as the third value.
    """
    from galerkin_stokes.solver.problem import _sphere_coordinates

    params = jnp.asarray(geometry.parameters(params), dtype=float)
    order = order or max(24, 2 * geometry.degree + 8)
    directions, weights, d_u, d_phi = _sphere_coordinates(order)
    fn = geometry._flat_fn                      # fn(directions, flat params)
    surface = lambda d: fn(d, params)
    _, x_u = jax.jvp(surface, (directions,), (d_u,))
    x_phi = jax.jvp(surface, (directions,), (d_phi,))[1]
    normal = np.asarray(jnp.cross(x_phi, x_u))
    area = np.linalg.norm(normal, axis=1)
    unit = normal / area[:, None]
    tangents = np.asarray(jax.jacfwd(fn, argnums=1)(directions, params))  # (n, 3, P)
    normal_part = np.einsum("nc,ncp->np", unit, tangents)
    measure = weights * area
    total = np.einsum("n,ncp,ncq->pq", measure, tangents, tangents)
    normal_gram = np.einsum("n,np,nq->pq", measure, normal_part, normal_part)
    # Generalized eigenproblem normal_gram v = f total v, via a Cholesky whitening.
    factor = np.linalg.cholesky(total + 1e-14 * np.trace(total) * np.eye(len(total)))
    inverse = np.linalg.inv(factor)
    fractions, vectors = np.linalg.eigh(inverse @ normal_gram @ inverse.T)
    vectors = inverse.T @ vectors
    vectors /= np.linalg.norm(vectors, axis=0)
    flagged = vectors[:, fractions < tolerance].T
    return fractions, vectors.T, flagged
