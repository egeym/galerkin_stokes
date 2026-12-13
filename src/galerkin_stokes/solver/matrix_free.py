"""Matrix-free cross interactions for Composites with many parts.

The dense multipart solve forms every cross block K_ij and factors the
whole matrix: memory grows with the square of the part count and time
with its cube. Here the matrix is never formed. The gauge-reduced system
is solved by conjugate gradients, block-Jacobi preconditioned by each
part's own reduced self block, and each product applies

    K y = blockdiag(K_ii) y_i + (cross interactions) + (near corrections).

The cross interactions use the same outer product rule as the dense cross
blocks: the density coefficients of part j become point forces
F(s) = w_s sum_b Y_b(s) y_jb at its outer nodes, and K_ij y_j projects the
Stokeslet velocity of those forces onto part i's test functions. So
the result equals the dense solve to the engine's precision.

Three engines evaluate the velocities of all forces at all nodes:

    "cuda"    a direct sum in a CUDA kernel (cuda_direct.py, through
              CuPy), O(N^2) on the GPU, own-part pairs masked out exactly.
    "jax"     the same direct sum tiled in JAX, on JAX's default device.
    "fmm3d"   FMM3D's Stokes fast multipole method (pip install fmm3dpy),
              O(N) on the CPU. Its sum includes each part's own node
              pairs, which the self block already integrates with its
              singular rule; they are removed with a small precomputed
              matrix per part (the same smooth sum, coincident node out).

"auto" takes cuda when CuPy sees a GPU, else jax when JAX has one, else
fmm3d when installed, else jax on the CPU. The direct sums win on a GPU
far into the range a workstation can hold. Measured on an RTX 5070
Laptop GPU against the fmm3dpy 2.1 wheel at eps 1e-10, 11 force columns
(the CG's right-hand sides): 20k nodes 0.54 s (cuda) / 3.2 s (jax) /
21 s (fmm3d); 80k nodes 8.2 s / - / 133 s. FMM3D's linear cost catches
the quadratic one only near a million nodes. Every engine beats the
dense path, whose block assembly does about (modes / columns) times
more pair work per solve than all CG iterations together, and which
needs the dense matrix and its Cholesky factor in memory.

The shape Jacobian needs d/dp of sum_{i != j} left_i^T K_ij right_j. Its
gradient at node n is F_left(n)^T grad u_right(n) + F_right(n)^T
grad u_left(n) (the kernel is even and its gradient odd), which one
engine call with velocity gradients gives for all nodes at once, then
contracted with each part's node tangents dx/dp.

Everything but the FMM3D call itself runs in JAX.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# FMM3D's Stokeslet is G / (8 pi), with G = I/r + z z^T/r^3 the kernel used here.
FMM_SCALE = 8 * np.pi


def cuda_available():
    from galerkin_stokes.solver import cuda_direct

    return cuda_direct.available()


def jax_on_gpu():
    return jax.default_backend() == "gpu"


def fmm3d_available():
    try:
        import fmm3dpy  # noqa: F401
    except ImportError:
        return False
    return True


# Direct pair sums in JAX.

def _tile_sum(targets, target_ids, sources, source_ids, forces, gradient):
    """Velocity (T, 3, k) and optionally gradient (T, 3 (i), 3 (l), k) at
    targets from forces (S, 3, k) at sources, skipping pairs with equal ids
    (for "cross" sums) and coincident points."""
    z = targets[:, None, :] - sources[None, :, :]                       # (T, S, 3)
    squared = jnp.sum(z * z, axis=-1)
    keep = (squared > 0) & (target_ids[:, None] != source_ids[None, :])
    inverse = jnp.where(keep, jax.lax.rsqrt(jnp.where(keep, squared, 1.0)), 0.0)
    inverse3 = inverse ** 3
    zf = jnp.einsum("tsc,sck->tsk", z, forces)                          # z . F
    velocity = (jnp.einsum("ts,sik->tik", inverse, forces)
                + jnp.einsum("tsi,tsk->tik", z, zf * inverse3[..., None]))
    if not gradient:
        return velocity, None
    # d_l G_ij F_j = (d_il z.F + z_i F_l - F_i z_l) / r^3 - 3 z_i z_l z.F / r^5
    weighted = z * inverse3[..., None]
    grad = (jnp.einsum("il,tk->tilk", jnp.eye(3), jnp.einsum("tsk,ts->tk", zf, inverse3))
            + jnp.einsum("tsi,slk->tilk", weighted, forces)
            - jnp.einsum("tsl,sik->tilk", weighted, forces)
            - 3 * jnp.einsum("tsi,tsl,tsk->tilk", z, z, zf * (inverse3 * inverse ** 2)[..., None]))
    return velocity, grad


def _pad(array, multiple, value=0):
    extra = -array.shape[0] % multiple
    if not extra:
        return array
    fill = jnp.full((extra,) + array.shape[1:], value, array.dtype)
    return jnp.concatenate([array, fill])


def direct_field(points, ids, forces, gradient=False, tile=1024):
    """Sum over all pairs with different ids, tiled so memory stays O(tile^2 k).

    points (N, 3), ids (N,), forces (N, 3, k). Returns velocity (N, 3, k)
    and gradient (N, 3, 3, k) or None.
    """
    count, k = points.shape[0], forces.shape[2]
    tile = int(min(tile, max(8, count)))
    # Padding sources carry no force and padding targets are dropped.
    sources = _pad(points, tile).reshape(-1, tile, 3)
    source_ids = _pad(ids, tile, -1).reshape(-1, tile)
    source_forces = _pad(forces, tile).reshape(-1, tile, 3, k)

    def one_target_tile(item):
        target, target_id = item

        def step(total, source):
            velocity, grad = _tile_sum(target, target_id, *source, gradient)
            if gradient:
                return (total[0] + velocity, total[1] + grad), None
            return (total[0] + velocity, total[1]), None

        start = (jnp.zeros((tile, 3, k), forces.dtype),
                 jnp.zeros((tile, 3, 3, k) if gradient else (), forces.dtype))
        total, _ = jax.lax.scan(step, start, (sources, source_ids, source_forces))
        return total

    velocity, grad = jax.lax.map(one_target_tile, (sources, _pad(ids, tile, -2).reshape(-1, tile)))
    velocity = velocity.reshape(-1, 3, k)[:count]
    return velocity, (grad.reshape(-1, 3, 3, k)[:count] if gradient else None)


_direct = jax.jit(direct_field, static_argnames=("gradient", "tile"))


class CrossOperator:
    """Matrix-free cross interactions and the CG solve. Built by MultiPartSystem."""

    # FMM3D's memory grows with the number of densities: pass a few at a time.
    fmm3d_columns = 4

    def __init__(self, system, engine="auto", eps=1e-10, tolerance=1e-10, max_iterations=500,
                 tile=1024, cuda_real="double"):
        if engine == "auto":
            engine = ("cuda" if cuda_available() else "jax" if jax_on_gpu()
                      else "fmm3d" if fmm3d_available() else "jax")
        if engine not in ("cuda", "jax", "fmm3d"):
            raise ValueError(f'engine is "auto", "cuda", "jax" or "fmm3d", got {engine!r}.')
        if engine == "fmm3d" and not fmm3d_available():
            raise ImportError("The fmm3d engine needs fmm3dpy: pip install fmm3dpy.")
        if engine == "cuda" and not cuda_available():
            raise ImportError("The cuda engine needs CuPy and a GPU: pip install cupy-cuda12x.")
        self.engine = engine
        if cuda_real not in ("double", "float", "compensated"):
            raise ValueError(f'cuda_real is "double", "float" or "compensated", got {cuda_real!r}.')
        self.cuda_real = cuda_real
        self.system = system
        self.eps = eps
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.tile = tile
        self.weighted = jnp.asarray(system.weights[:, None] * system.tests)    # (n, modes)
        self.prefactor = system.prefactor
        self.modes = system.modes
        self.iterations = None
        self._forces = jax.jit(self._forces_value)
        self._project = jax.jit(self._project_value)

    # Fields.

    def _forces_value(self, density):
        parts, _, k = density.shape
        return jnp.einsum("sb,pbdk->psdk", self.weighted, density.reshape(parts, self.modes, 3, k))

    def _project_value(self, velocity):
        parts, n, _, k = velocity.shape
        return self.prefactor * jnp.einsum("ta,ptck->pack", self.weighted,
                                           velocity).reshape(parts, 3 * self.modes, k)

    def _fmm3d(self, points, forces, gradient):
        """All-pairs field from FMM3D (own parts included), as JAX arrays."""
        import fmm3dpy

        parts, n, _, k = forces.shape
        sources = np.ascontiguousarray(np.asarray(points).reshape(-1, 3).T)
        charges = np.asarray(forces).reshape(-1, 3, k).transpose(2, 1, 0)
        velocity, grad = [], []
        for start in range(0, k, self.fmm3d_columns):
            chunk = np.ascontiguousarray(charges[start:start + self.fmm3d_columns])
            out = fmm3dpy.stfmm3d(eps=self.eps, sources=sources, stoklet=chunk,
                                  ifppreg=3 if gradient else 1, nd=len(chunk))
            velocity.append(np.asarray(out.pot).reshape(len(chunk), 3, parts, n))
            if gradient:
                grad.append(np.asarray(out.grad).reshape(len(chunk), 3, 3, parts, n))
        velocity = FMM_SCALE * jnp.asarray(np.concatenate(velocity)).transpose(2, 3, 1, 0)
        if not gradient:
            return velocity, None
        grad = FMM_SCALE * jnp.asarray(np.concatenate(grad))                   # (k, l, i, p, n)
        return velocity, grad.transpose(3, 4, 2, 1, 0)

    def _direct_sum(self, points, forces, gradient):
        """Cross-part field by the direct engines, (parts, n, 3, k) and gradient."""
        parts, n, _, k = forces.shape
        args = (points.reshape(-1, 3), self._ids(parts, n), forces.reshape(-1, 3, k))
        if self.engine == "cuda":
            from galerkin_stokes.solver import cuda_direct

            velocity, grad = cuda_direct.direct_field(*args, gradient=gradient,
                                                      real=self.cuda_real)
        else:
            velocity, grad = _direct(*args, gradient=gradient, tile=self.tile)
        velocity = velocity.reshape(parts, n, 3, k)
        return velocity, (grad.reshape(parts, n, 3, 3, k) if gradient else None)

    def _ids(self, parts, n):
        return jnp.repeat(jnp.arange(parts), n)

    def cross_gradient(self, points, forces):
        """Gradient (parts, n, 3, 3, k) of the velocity from the other parts' forces."""
        if self.engine != "fmm3d":
            return self._direct_sum(points, forces, True)[1]
        _, grad = self._fmm3d(points, forces, True)
        # Remove each part's own pairs: the same direct sum, one part at a time.
        return grad - self._own_gradients(points, forces)

    @staticmethod
    @jax.jit
    def _own_gradients(points, forces):
        # Distinct ids per node, so only the coincident point is skipped.
        def one(item):
            part_points, part_forces = item
            n = part_points.shape[0]
            return direct_field(part_points, jnp.arange(n), part_forces, gradient=True)[1]

        return jax.lax.map(one, (points, forces))

    def cross_apply(self, density, points, own, near):
        """Cross and near terms of K y for stacked densities (parts, 3 modes, k)."""
        forces = self._forces(density)
        if self.engine != "fmm3d":
            out = self._project(self._direct_sum(points, forces, False)[0])
        else:
            velocity, _ = self._fmm3d(points, forces, False)
            out = self._project(velocity) - jnp.einsum("pij,pjk->pik", own, density)
        if near is not None:
            first, second, blocks = near
            out = out.at[first].add(jnp.einsum("mij,mjk->mik", blocks, density[second]))
            out = out.at[second].add(jnp.einsum("mji,mjk->mik", blocks, density[first]))
        return out

    # Solve.

    def solve(self, blocks, rhs, gauges, points, own, near):
        """Densities (parts, 3 modes, 11) of the gauge-reduced system, by PCG.

        blocks (parts, s, s) are the parts' self blocks, rhs (parts, s, 11),
        gauges each part's gauge basis, points (parts, n, 3), own the
        per-part smooth self sums the fmm3d engine removes (None for jax),
        near (first, second, blocks) the near corrections or None.
        Returns (density, K density).
        """
        parts, size, columns = rhs.shape
        rank = max(g.shape[1] for g in gauges)
        # Pad every gauge to one width with zero columns: their unknowns see
        # an identity diagonal and a zero right-hand side, so they stay zero.
        basis = np.zeros((parts, size, rank))
        for p, g in enumerate(gauges):
            basis[p, :, :g.shape[1]] = g
        basis = jnp.asarray(basis)
        padding = jnp.asarray(np.stack([np.diag(np.r_[np.zeros(g.shape[1]),
                                                       np.ones(rank - g.shape[1])])
                                        for g in gauges]))
        diagonal = jnp.einsum("psr,pst,ptq->prq", basis, blocks, basis) + padding
        factor = jnp.linalg.cholesky(diagonal)

        def precondition(r):
            return jax.scipy.linalg.cho_solve((factor, True), r)

        def operator(x):
            density = jnp.einsum("psr,prk->psk", basis, x)
            cross = self.cross_apply(density, points, own, near)
            return (jnp.einsum("prq,pqk->prk", diagonal, x)
                    + jnp.einsum("psr,psk->prk", basis, cross))

        def dot(a, b):
            return jnp.einsum("prk,prk->k", a, b)

        b = jnp.einsum("psr,psk->prk", basis, rhs)
        target = self.tolerance * jnp.sqrt(dot(b, b))
        x = precondition(b)
        residual = b - operator(x)
        z = precondition(residual)
        direction = z
        rz = dot(residual, z)
        converged = False
        for self.iterations in range(1, self.max_iterations + 1):
            active = jnp.sqrt(dot(residual, residual)) > target
            if not bool(active.any()):
                converged = True
                break
            product = operator(direction)
            curvature = dot(direction, product)
            alpha = jnp.where(active, rz / jnp.where(active, curvature, 1.0), 0.0)
            x = x + alpha * direction
            residual = residual - alpha * product
            z = precondition(residual)
            rz_new = dot(residual, z)
            beta = jnp.where(active, rz_new / jnp.where(rz == 0, 1.0, rz), 0.0)
            direction = z + beta * direction
            rz = rz_new
        if not converged and bool((jnp.sqrt(dot(residual, residual)) > target).any()):
            warnings.warn(f"Multipart CG did not reach tolerance {self.tolerance} in "
                          f"{self.max_iterations} iterations.", stacklevel=4)
        density = jnp.einsum("psr,prk->psk", basis, x)
        product = (self.cross_apply(density, points, own, near)
                   + jnp.einsum("pst,ptk->psk", blocks, density))
        return density, product

    # Shape derivative.

    def pairing_derivative(self, points, left, right, tangents):
        """d/dp of the smooth cross pairing sum_{i != j} left_i^T K_ij right_j.

        left (parts, 3 modes, a), right (parts, 3 modes, b), tangents per
        part (n, P, 3). Returns (a, b, P).
        """
        a = left.shape[2]
        forces = jnp.concatenate([self._forces(left), self._forces(right)], axis=3)
        grad = self.cross_gradient(points, forces)
        node = (jnp.einsum("pnia,pnilb->pabnl", forces[..., :a], grad[..., a:])
                + jnp.einsum("pnib,pnila->pabnl", forces[..., a:], grad[..., :a]))
        total = sum(jnp.einsum("abnl,nhl->abh", node[p], jnp.asarray(tangent))
                    for p, tangent in enumerate(tangents))
        return self.prefactor * total
