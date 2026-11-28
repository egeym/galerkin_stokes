"""Cartesian spherical harmonics for a continuous circular helix.

Each harmonic coefficient is a three-vector in length units. The radial
geometry cannot take these coefficients; solve the helix through a
SurfaceMapGeometry, or a JaxGeometry built on helix_surface(..., xp=jnp).
"""

import argparse

import numpy as np
from numpy.polynomial.legendre import leggauss

from galerkin_stokes.core import harmonics

CAP_JOIN = 0.8


def helix_surface(directions, *, L=10, turns=3, alpha=1, a=0.1, handedness=1, xp=np):
    """Evaluate the exact circular tube and its hemispherical caps.

    Pass xp=jax.numpy to evaluate on JAX arrays, for example inside a
    JaxGeometry with L, alpha or a as differentiable parameters. Parameter
    checks run only for NumPy, since JAX tracers have no concrete values.
    """
    if xp is np:
        if L <= 0 or turns <= 0 or not 0 < a < alpha or handedness not in (-1, 1):
            raise ValueError("Use positive length and turns, 0 < a < alpha, and handedness ±1.")
        if L / turns <= 4 * a:
            raise ValueError("Pitch is too small for this tube construction's clearance bound.")

    u = directions[:, 2]
    phi = xp.arctan2(directions[:, 1], directions[:, 0])
    beta = L / (2 * np.pi * turns)
    cap_speed = a * np.pi / (2 * np.arccos(CAP_JOIN) * np.sqrt(1 - CAP_JOIN**2))
    tube_speed = np.pi * turns * xp.hypot(alpha, beta) / CAP_JOIN
    end_slope = xp.minimum(1, cap_speed / tube_speed)
    q = xp.clip((1 + u / CAP_JOIN) / 2, 0, 1)
    # Match the cap speed on the centerline to reduce projection error at the seams.
    t = 2 * np.pi * turns * (end_slope * q + (1 - end_slope) * q**2 * (3 - 2 * q))
    c, s = xp.cos(t), xp.sin(t)
    center = xp.stack((alpha * c, handedness * alpha * s, beta * t - L / 2), axis=1)
    tangent = xp.stack((-alpha * s, handedness * alpha * c, xp.full_like(t, beta)), axis=1)
    tangent = tangent / xp.hypot(alpha, beta)
    normal = xp.stack((c, handedness * s, xp.zeros_like(t)), axis=1)
    binormal = xp.cross(tangent, normal)
    cap_angle = np.pi / 2 * xp.clip(
        1 - xp.arccos(xp.clip(xp.abs(u), 0, 1)) / np.arccos(CAP_JOIN), 0, 1
    )
    cross_section = xp.cos(phi)[:, None] * normal + xp.sin(phi)[:, None] * binormal
    return center + a * (
        xp.cos(cap_angle)[:, None] * cross_section
        + (xp.sign(u) * xp.sin(cap_angle))[:, None] * tangent
    )


def spherical_projection(degree, **geometry):
    """Project the analytic surface onto its azimuthal orders 0 and ±1."""
    if degree < 1:
        raise ValueError("Use a positive spherical harmonic degree.")
    modes = [(ell, m) for ell in range(degree + 1)
             for m in range(-min(ell, 1), min(ell, 1) + 1)]
    nodes, weights = leggauss(max(64, 2 * degree + 8))
    phi = np.arange(4) * np.pi / 2
    coefficients = np.zeros((len(modes), 3))
    edges = (-1, -CAP_JOIN, CAP_JOIN, 1)
    for lower, upper in zip(edges[:-1], edges[1:]):
        z = (lower + upper + (upper - lower) * nodes) / 2
        radial = np.sqrt(1 - z**2)
        directions = np.stack(
            (radial[:, None] * np.cos(phi), radial[:, None] * np.sin(phi),
             np.broadcast_to(z[:, None], (len(z), len(phi)))), axis=-1
        ).reshape(-1, 3)
        solid_angle = np.repeat(weights * (upper - lower) * np.pi / 4, 4)
        coefficients += harmonics(directions, modes).T @ (
            solid_angle[:, None] * helix_surface(directions, **geometry)
        )
    return modes, coefficients


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="Output .npz file")
    parser.add_argument("--degree", type=int, default=128)
    parser.add_argument("--handedness", type=int, choices=(-1, 1), default=1)
    args = parser.parse_args()
    modes, coefficients = spherical_projection(args.degree, handedness=args.handedness)
    np.savez(args.output, modes=modes, coefficients=coefficients)
