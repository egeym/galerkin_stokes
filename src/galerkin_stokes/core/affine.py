"""Affine motions, affine configurations and Kim-Karrila tensor unpacking."""

import numpy as np
from scipy.linalg import expm


def affine_modes():
    """Translations, rotations about Cartesian axes, then orthonormal strains."""
    axes = np.eye(3)
    translations = np.zeros((11, 3))
    translations[:3] = axes
    gradients = np.zeros((11, 3, 3))
    # Column k of the rotation matrix is axis cross e_k.
    for i, axis in enumerate(axes):
        gradients[3 + i] = np.cross(axis, axes).T
    # These five symmetric matrices are trace-free and Frobenius-orthonormal.
    gradients[6] = np.diag([1, -1, 0]) / np.sqrt(2)
    gradients[7] = np.diag([1, 1, -2]) / np.sqrt(6)
    for j, (a, b) in enumerate(((0, 1), (0, 2), (1, 2)), start=8):
        gradients[j, a, b] = gradients[j, b, a] = 1 / np.sqrt(2)
    return translations, gradients


def kim_karrila_tensors(resistance, *, viscosity):
    """Unpack the dimensional 11x11 work matrix into Kim–Karrila tensors.

    The tensors have the factor of viscosity removed. G and H have their
    symmetric trace-free pair first, and G_tilde and H_tilde have it last.
    Use the viscosity and affine origin from the resistance solve.
    """
    resistance = np.asarray(resistance)
    if resistance.shape != (11, 11):
        raise ValueError("Expected an 11-by-11 resistance matrix.")
    if not np.isfinite(viscosity) or viscosity <= 0:
        raise ValueError("Viscosity must be finite and positive.")

    blocks = resistance / viscosity
    _, gradients = affine_modes()
    # A strain coordinate is E_alpha:E. Lift the five coordinates to the
    # full Cartesian symmetric trace-free tensor with the same basis.
    strains = gradients[6:]
    return {
        "A": blocks[:3, :3],
        "B": blocks[3:6, :3],
        "B_tilde": blocks[:3, 3:6],
        "C": blocks[3:6, 3:6],
        "G": np.einsum("aij,ak->ijk", strains, blocks[6:, :3]),
        "G_tilde": np.einsum("ka,aij->kij", blocks[:3, 6:], strains),
        "H": np.einsum("aij,ak->ijk", strains, blocks[6:, 3:6]),
        "H_tilde": np.einsum("ka,aij->kij", blocks[3:6, 6:], strains),
        "M": np.einsum("aij,ab,bkl->ijkl", strains, blocks[6:, 6:], strains),
    }


class AffineConfiguration:
    """Volume-preserving map from reference points to current points."""

    def __init__(self):
        self.matrix = np.eye(4)

    def step(self, rates, dt, *, frame="spatial"):
        """Advance with eleven rates held constant over dt."""
        rates = np.asarray(rates, dtype=float)
        if rates.shape != (11,) or not np.all(np.isfinite(rates)):
            raise ValueError("Supply eleven finite affine rates.")
        if frame not in ("spatial", "body"):
            raise ValueError("frame must be 'spatial' or 'body'.")
        if not np.isfinite(dt):
            raise ValueError("dt must be finite.")
        translations, gradients = affine_modes()
        # The homogeneous generator acts on [x, 1] as [A x + U, 0].
        generator = np.zeros((4, 4))
        generator[:3, :3] = np.einsum("j,jab->ab", rates, gradients)
        generator[:3, 3] = rates @ translations
        # A trace-free A gives det(exp(dt A)) = 1 for either composition order.
        increment = expm(dt * generator)
        if frame == "spatial":
            self.matrix = increment @ self.matrix
        else:
            self.matrix = self.matrix @ increment
        return self

    def transform(self, points):
        """Map row vectors of reference coordinates to spatial coordinates."""
        return np.asarray(points) @ self.matrix[:3, :3].T + self.matrix[:3, 3]
