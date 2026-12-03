"""Objectives: rotation-invariant functionals of covariant Cartesian tensors.

Write an objective with the covariant decorator, and it receives each
Kim-Karrila tensor as a Covariant wrapper instead of an array. A wrapper
cannot be indexed or converted to an array. The only way to get a number
out is contract(), which accepts a fully contracted einsum signature
whose operands are wrappers, DELTA or EPS:

    @covariant
    def objective(A, B, C):
        skew_b = contract("ij,ij", B, B) - contract("ij,ji", B, B)
        return skew_b / (contract("ii", A) * contract("jj", C))

norm, trace, det and eigenvalues give other invariants, for example
norm(G) for the Frobenius norm of a block. Any function of these scalars
(sqrt, log, ratios, max of eigenvalues) is still invariant.

Every index must appear exactly twice, and nothing is left free. Such a
contraction is invariant under proper rotations by construction. By the
first fundamental theorem of invariant theory for SO(3), the delta and
epsilon contractions span every polynomial invariant, so no polynomial
objective is lost. Under a mirror the result picks up (-1)**k, where k
counts pseudotensor operands, EPS included. ResistanceProblem.symmetry()
reports that parity, and also checks translation invariance numerically.

Importing this module imports JAX and enables 64-bit floats.
"""

import jax
import jax.numpy as jnp
import numpy as np

from galerkin_stokes.core.affine import affine_modes

jax.config.update("jax_enable_x64", True)

# Mirror parity of each covariant quantity. Rotations enter as
# pseudovectors, so a block with an odd number of rotation slots is a
# pseudotensor.
PARITIES = {
    "A": 0, "B": 1, "B_tilde": 1, "C": 0, "G": 0, "G_tilde": 0, "H": 1, "H_tilde": 1,
    "M": 0, "shape_metric": 0, "connection_U": 0, "connection_Omega": 1,
    "second_moment": 0,
}


class Covariant:
    """A Cartesian tensor that can only leave through contract().

    Wrappers of equal rank and parity can be added and subtracted, scaled
    by scalars and transposed, and the results stay covariant.
    """

    __slots__ = ("_array", "parity", "name")
    __array_priority__ = 1000

    def __init__(self, array, parity, name="tensor"):
        self._array = array
        self.parity = int(parity) % 2
        self.name = name

    @property
    def rank(self):
        return self._array.ndim

    def _check(self, other, operation):
        if not isinstance(other, Covariant):
            raise TypeError(f"Cannot {operation} {self.name} and a non-covariant value. "
                            "Contract it to a scalar first.")
        if other.rank != self.rank or other.parity != self.parity:
            raise TypeError(f"Cannot {operation} {self.name} (rank {self.rank}, parity "
                            f"{self.parity}) and {other.name} (rank {other.rank}, parity "
                            f"{other.parity}).")

    def __add__(self, other):
        self._check(other, "add")
        return Covariant(self._array + other._array, self.parity, f"({self.name}+{other.name})")

    def __sub__(self, other):
        self._check(other, "subtract")
        return Covariant(self._array - other._array, self.parity, f"({self.name}-{other.name})")

    def __neg__(self):
        return Covariant(-self._array, self.parity, f"-{self.name}")

    def __mul__(self, scalar):
        if isinstance(scalar, Covariant) or jnp.ndim(scalar) != 0:
            raise TypeError("Multiply covariant tensors with contract(), not *.")
        return Covariant(self._array * scalar, self.parity, self.name)

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        return self * (1 / scalar)

    def transpose(self, *axes):
        """Permute the tensor's indices, which keeps it covariant."""
        axes = axes or tuple(reversed(range(self.rank)))
        return Covariant(jnp.transpose(self._array, axes), self.parity, f"{self.name}.T")

    @property
    def T(self):
        return self.transpose()

    def __getitem__(self, _):
        raise TypeError(f"Indexing {self.name} would pick a frame. Use contract().")

    def __array__(self, *args, **kwargs):
        raise TypeError(f"{self.name} is covariant. Use contract() to form a scalar.")

    def __jax_array__(self):
        raise TypeError(f"{self.name} is covariant. Use contract() to form a scalar.")

    def __repr__(self):
        return f"Covariant({self.name}, rank={self.rank}, parity={self.parity})"


DELTA = Covariant(jnp.eye(3), 0, "DELTA")
_epsilon = np.zeros((3, 3, 3))
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    _epsilon[_i, _j, _k], _epsilon[_j, _i, _k] = 1, -1
EPS = Covariant(jnp.asarray(_epsilon), 1, "EPS")


def contract(signature, *operands):
    """Fully contract covariant tensors with an einsum signature.

    signature lists one index string per operand, separated by commas,
    with an optional trailing "->" and nothing after it. Each index letter
    must appear exactly twice. Returns a JAX scalar.
    """
    inputs, arrow, output = signature.replace(" ", "").partition("->")
    if arrow and output:
        raise ValueError(f"contract leaves no free indices, but {signature!r} keeps {output!r}.")
    subscripts = inputs.split(",")
    if len(subscripts) != len(operands):
        raise ValueError(f"{signature!r} names {len(subscripts)} operands, "
                         f"but {len(operands)} were given.")
    for operand, sub in zip(operands, subscripts):
        if not isinstance(operand, Covariant):
            raise TypeError("contract takes covariant tensors, DELTA or EPS. "
                            f"Got {type(operand).__name__}.")
        if len(sub) != operand.rank or not sub.isalpha():
            raise ValueError(f"{operand.name} has rank {operand.rank}, but its indices "
                             f"are {sub!r}.")
    counts = {}
    for letter in inputs.replace(",", ""):
        counts[letter] = counts.get(letter, 0) + 1
    unpaired = sorted(letter for letter, count in counts.items() if count != 2)
    if unpaired:
        raise ValueError(f"Indices {unpaired} in {signature!r} do not appear exactly twice. "
                         "Every index must be contracted with delta or epsilon.")
    return jnp.einsum(inputs + "->", *(operand._array for operand in operands))


def contraction_parity(*operands):
    """Mirror parity (0 even, 1 odd) of contracting these operands."""
    return sum(operand.parity for operand in operands) % 2


def eigenvalues(tensor):
    """Sorted eigenvalues of the symmetric part of a rank-2 covariant tensor.

    They are rotation invariant, but not smooth where two of them meet,
    for example near a sphere. Prefer contractions where you can.
    """
    if not isinstance(tensor, Covariant) or tensor.rank != 2:
        raise TypeError("eigenvalues takes a rank-2 covariant tensor.")
    matrix = tensor._array
    return jnp.linalg.eigvalsh((matrix + matrix.T) / 2)


def norm(tensor):
    """Frobenius norm of a covariant tensor of any rank. Always mirror even."""
    if not isinstance(tensor, Covariant):
        raise TypeError("norm takes a covariant tensor.")
    letters = "abcdefgh"[:tensor.rank]
    return jnp.sqrt(contract(f"{letters},{letters}", tensor, tensor))


def _square(tensor, operation):
    if not isinstance(tensor, Covariant) or tensor.rank != 2:
        raise TypeError(f"{operation} takes a rank-2 covariant tensor.")
    return tensor._array


def trace(tensor, power=1):
    """tr(T**power) for a rank-2 covariant tensor, a conjugation invariant."""
    matrix = _square(tensor, "trace")
    return jnp.trace(jnp.linalg.matrix_power(matrix, power))


def det(tensor):
    """Determinant of a rank-2 covariant tensor, a conjugation invariant."""
    return jnp.linalg.det(_square(tensor, "det"))


def covariant(fn):
    """Mark fn to receive covariant wrappers. Returns fn itself."""
    fn.covariant = True
    return fn


def wrap(quantities, names):
    """Wrap the named quantities; scalars such as volume pass through."""
    wrapped = {}
    for name in names:
        if name == "volume":
            wrapped[name] = quantities[name]
        elif name in PARITIES:
            wrapped[name] = Covariant(quantities[name], PARITIES[name], name)
        else:
            raise ValueError(f"{name} is not covariant. Covariant objectives can use "
                             f"volume and {sorted(PARITIES)}.")
    return wrapped


_TRANSLATIONS, _GRADIENTS = affine_modes()
_MODE_VECTORS = np.concatenate([_TRANSLATIONS, _GRADIENTS.reshape(11, 9)], axis=1)


def affine_rotation(matrix):
    """The 11x11 matrix L with R' = L R L.T when the body moves by matrix.

    matrix is any orthogonal 3x3 matrix, proper or improper. Translations
    transform as vectors, the velocity gradients by conjugation, which
    makes rotations pseudovectors and strains a five-dimensional
    representation.
    """
    matrix = np.asarray(matrix, dtype=float)
    moved = np.concatenate([
        _TRANSLATIONS @ matrix.T,
        np.einsum("ab,jbc,dc->jad", matrix, _GRADIENTS, matrix).reshape(11, 9)], axis=1)
    # The 12-dimensional mode vectors are orthogonal, so projection is exact.
    gram = np.einsum("ia,ia->i", _MODE_VECTORS, _MODE_VECTORS)
    return (_MODE_VECTORS @ moved.T) / gram[:, None]
