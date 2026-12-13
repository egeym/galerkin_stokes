"""JAX backend for the two expensive steps of a Galerkin solve.

StokesObject(backend="auto") uses it for any Surface (Sphere, Rod,
RadialHarmonic, ..., and the parts of a Composite). It replaces

* the Stokeslet assembly (the numba kernel _inner_stokeslet), and
* the adjoint contraction C^T dK C over all shape parameters
  (StokesObject._contract_general),

and leaves everything else (right-hand side, gauge, Cholesky, data terms) to
the solver. Results agree with the numba path to rounding (about 1e-15).

Precision. dtype="float32" (set_precision) runs both steps in single
precision: on consumer GPUs float64 runs at a small fraction of the float32
rate. The solver still symmetrizes, projects and factors in float64, but the
resistance and its Jacobian are then only good to about 1e-5 relative, which is
enough to search for an optimum, not to confirm one. StokesOptimizer's
precision="mixed" uses it that way.

Inner integrals. Every target's source grid is one local grid (rings at a
fixed angle from the target, uniform in azimuth) rotated by the target's
frame. In that frame each harmonic Y_lm has the single azimuthal frequency
|m|, so a ring's contribution is one FFT coefficient of the kernel; a
Wigner rotation D_l(R_t) per target then returns to the global harmonics.
The density at the sources (for the gradient) is synthesized the same way
with an inverse FFT. Compared with a dense harmonic table per target, this
is 2.5-6x faster for the assembly at response_L 18 on a GPU and needs about
5x less cache.

The adjoint contraction
    W = prefactor w_t w_s / r^2,  u the unit displacement,  m_h = dx_t/dp_h - dx_s/dp_h,
    f, g the density at the target and the source,
        sum_{t,s} W [(m_h.f_i)(u.g_j) + (u.f_i)(m_h.g_j) - (u.m_h)(f_i.g_j + 3 (u.f_i)(u.g_j))]
is evaluated term by term as multi-operand einsums over the sources s
(opt_einsum picks the order; it beat hand-regrouped products). With many
shape parameters these terms, not the inner integrals, dominate.

Memory. The rotation blocks depend only on the quadrature, so they are
cached on the device (source_cache_bytes; "auto" is a share of the
device's memory, or of the host's on the CPU, shared by every live solver
there); targets beyond the budget recompute them per call. Assembly and
contraction run over target batches sized from the free memory. If the
device still runs out of memory, the backend drops its cache, halves its
batches and retries.
"""

import gc
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

from galerkin_stokes.core.harmonics import harmonics, product_sphere_rule
from galerkin_stokes.core.jax_config import configure
from galerkin_stokes.core.memory import available_memory_bytes, reserve_auto_cache

configure()

_PAIRS = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
_COMPONENT = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
_MAX_COLUMNS = 11              # densities per solve: 11 resistance columns at most
_WORK_FRACTION = 0.25          # of the memory left after the cache, for one batch
_WORK_CAP = 6 * 1024**3        # never more than this per batch
_GPU_CACHE_FRACTION = 0.3      # of the device limit, shared; leaves room for XLA's autotuner
_SLACK = 1.5                   # XLA temporaries beyond the arrays counted below
_RETRIES = 4                   # halvings after an out-of-memory error
_MAX_PADDING = 1.125           # padded targets / targets when batch sizes are rounded
_MAX_PROGRAMS = 32             # compiled configurations kept in memory

# Device-side cache budgets granted to live backends (GPU pools are separate
# from host memory, which core.memory accounts for).
_DEVICE_GRANTS = weakref.WeakKeyDictionary()


def _check_dtype(dtype):
    dtype = jnp.dtype(dtype)
    if dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise ValueError(f'precision is "float32" or "float64", got {dtype}.')
    return dtype


def _cast(tree, dtype):
    """Real and complex arrays of a pytree in dtype's precision; index arrays unchanged."""
    complex_dtype = jnp.result_type(dtype, jnp.complex64)

    def cast(a):
        if jnp.issubdtype(a.dtype, jnp.complexfloating):
            return a.astype(complex_dtype)
        return a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a

    return jax.tree_util.tree_map(cast, tree)


def _power_of_two(n):
    """Largest power of two <= n (n >= 1)."""
    return 1 << (int(n).bit_length() - 1)


def _round_batch(size, total):
    """A batch size from a short list, so compiled programs (and the disk cache)
    are reused when free memory varies: all targets in one batch if that fits,
    else the largest power of two <= size that pads the targets by at most 12.5%."""
    if size >= total:
        return total
    size = _power_of_two(max(1, size))
    while size > 1 and -(-total // size) * size > _MAX_PADDING * total:
        size //= 2
    return size


def supports(geometry):
    """True when geometry has a pure-JAX surface map this backend can call."""
    return callable(getattr(geometry, "_flat_fn", None)) and \
        not getattr(geometry, "is_composite", False)


def _device_memory(device):
    """(limit, free) bytes on a non-CPU device, or (None, None) if unknown."""
    try:
        stats = device.memory_stats() or {}
    except Exception:          # some runtimes do not report
        stats = {}
    if "bytes_limit" not in stats:
        return None, None
    limit = int(stats["bytes_limit"])
    return limit, limit - int(stats.get("bytes_in_use", 0))


def _out_of_memory(error):
    return "RESOURCE_EXHAUSTED" in str(error) or "out of memory" in str(error).lower()


class _Program:
    """Assembly and contraction programs for one configuration: a surface map
    and the sizes that shape the arrays. Every backend with the same
    configuration shares one _Program, so a second solver (the optimizer's
    finer check, a solver recreated in a loop) reuses its compiled code. All
    tables are arguments (consts), not constants baked into the program.

    Ring transforms. Every target's source grid is the same local grid (rings
    of constant angle gamma from the target, uniform in azimuth phi) rotated
    by the target's frame R_t = [tangent, binormal, t]. With Y(R d) = D(R) Y(d)
    blockwise in degree,
        sum_s w_s k(s) Y(d_s) = D(R_t) sum_s w_s k(s) Y(d_local,s),
    and in the local frame Y_lm has the single azimuthal frequency |m|, so the
    sum over a ring is one Fourier coefficient of the kernel.
    """

    def __init__(self, fn, L, rings, n_phi, P, assembly_batch, contraction_batch, padded,
                 cached, dtype="float64", chained=False):
        # chained: fn takes a part's own vector w, and the contraction gets
        # chain = dw/dp to return derivatives in the P composite parameters.
        self.fn = fn
        self.chained = chained
        self.dtype = jnp.dtype(dtype)
        self.L, self.rings, self.n_phi, self.P = L, rings, n_phi, P
        self.modes = [(l, m) for l in range(L + 1) for m in range(-l, l + 1)]
        self.assembly_batch, self.contraction_batch = assembly_batch, contraction_batch
        self.padded, self.cached = padded, cached
        self.assemble = jax.jit(self._assemble_impl)
        self.contract = jax.jit(self._contract_impl)
        self.contract_weighted = jax.jit(self._contract_weighted_impl)
        self.rotate = jax.jit(self._rotations)
        self.compiled = {}            # "assemble" / ("contract", columns) -> Future

    # Degree blocks and ring transforms.

    def _pad(self, values, consts, axis=-1):
        """Modes along axis -> (L+1, 2L+1) degree blocks, zeros elsewhere."""
        values = jnp.moveaxis(values, axis, -1)
        values = jnp.concatenate([values, jnp.zeros(values.shape[:-1] + (1,), values.dtype)],
                                 axis=-1)
        return jnp.moveaxis(values[..., consts["pad_index"]], (-2, -1),
                            (axis - 1, axis) if axis < 0 else (axis, axis + 1))

    def _unpad(self, blocks, consts):
        """(..., L+1, 2L+1) degree blocks -> modes along the last axis."""
        return blocks.reshape(*blocks.shape[:-2], -1)[..., consts["flat_index"]]

    def _frame(self, t):
        axes = jnp.eye(3, dtype=t.dtype)[jnp.argmin(jnp.abs(t), axis=1)]
        tangent = jnp.cross(t, axes)
        tangent = tangent / jnp.linalg.norm(tangent, axis=1, keepdims=True)
        return tangent, jnp.cross(t, tangent)

    def _directions(self, t, rule):
        cosine, sine, a_cos, a_sin, _ = rule
        tangent, binormal = self._frame(t)
        circle = (a_cos[None, :, None] * tangent[:, None, :]
                  + a_sin[None, :, None] * binormal[:, None, :])
        return (cosine[None, :, None, None] * t[:, None, None, :]
                + sine[None, :, None, None] * circle[:, None, :, :]).reshape(len(t), -1, 3)

    def _rotations(self, t, consts):
        """Blocks D_l(R_t) with Y(R_t d) = D Y(d), shape (b, L+1, 2L+1, 2L+1)."""
        tangent, binormal = self._frame(t)
        frame = jnp.stack([tangent, binormal, t], axis=-1)            # columns
        points, weighted = consts["rotation_points"], consts["rotation_weights"]
        rotated = jnp.einsum("bij,qj->bqi", frame, points)
        values = harmonics(rotated.reshape(-1, 3), self.modes, xp=jnp)
        values = self._pad(values.reshape(len(t), points.shape[0], -1), consts)
        return jnp.einsum("bqlm,qln->blmn", values, weighted)

    def _analyze(self, values, consts):
        """sum over each target's sources of values * Y_local, (b, c, S) -> (b, c, M)."""
        spectrum = jnp.fft.rfft(values.reshape(*values.shape[:-1], self.rings, self.n_phi),
                                axis=-1)
        picked = spectrum[..., consts["frequency"]]                    # (b, c, rings, M)
        return (jnp.einsum("bcgm,gm->bcm", picked.real, consts["analysis_real"])
                + jnp.einsum("bcgm,gm->bcm", picked.imag, consts["analysis_imag"]))

    def _synthesize(self, blocks, consts):
        """Local coefficients in degree blocks (b, L+1, 2L+1, c) -> values at
        each target's sources (b, S, c)."""
        L = self.L
        spectrum = (jnp.einsum("glk,blkc->bgkc", consts["synthesis_positive"], blocks[:, :, L:])
                    + jnp.einsum("glk,blkc->bgkc", consts["synthesis_negative"],
                                 blocks[:, :, L::-1]))
        values = jnp.fft.irfft(spectrum, n=self.n_phi, axis=2)
        return values.reshape(values.shape[0], self.rings * self.n_phi, -1)

    # Geometry-independent tables: the rotation blocks of each target.

    def _table(self, t, consts):
        # harmonics() may compute in float64; keep the working precision.
        return (self._rotations(t, consts).astype(t.dtype),)

    # Per-batch kernels.

    def _geometry(self, params, linear, t, directions):
        batch, per_target = directions.shape[:2]
        # Surface maps may compute in float64 internally; keep the working precision.
        sources = self.fn(directions.reshape(-1, 3), params).astype(t.dtype).reshape(
            batch, per_target, 3)
        displacement = (self.fn(t, params).astype(t.dtype)[:, None, :] - sources) @ linear.T
        r = jnp.linalg.norm(displacement, axis=-1)
        return displacement / r[..., None], r

    def _assembly_batch(self, params, linear, consts, t, test, table):
        rule = consts["rule"]
        u, r = self._geometry(params, linear, t, self._directions(t, rule))
        w = rule[4][None, :] / r
        uu = jnp.stack([w * u[..., i] * u[..., j] for i, j in _PAIRS], axis=1)
        local = self._analyze(jnp.concatenate([w[:, None], uu], axis=1), consts)
        moments = self._unpad(jnp.einsum("blmn,bcln->bclm", table[0],
                                         self._pad(local, consts)), consts)
        iso, aniso = moments[:, 0], moments[:, 1:]
        inner = (aniso[:, _COMPONENT, :]
                 + jnp.eye(3, dtype=iso.dtype)[None, :, :, None] * iso[:, None, None, :])
        inner = jnp.transpose(inner, (0, 1, 3, 2))                 # (b, i, m, j)
        return test.T @ inner.reshape(inner.shape[0], -1), jnp.min(r)

    def _source_density(self, modes, consts, table):
        """Density at each target's sources, (b, S, 3, columns)."""
        M, _, columns = modes.shape
        flat = self._pad(modes.reshape(M, -1), consts, axis=0)        # (L+1, 2L+1, 3C)
        values = self._synthesize(jnp.einsum("blmn,lmc->blnc", table[0], flat), consts)
        return values.reshape(values.shape[0], values.shape[1], 3, columns)

    def _contraction_batch(self, params, linear, consts, modes, t, test, w_t, motion, table,
                           chain=None):
        rule = consts["rule"]
        directions = self._directions(t, rule)
        u, r = self._geometry(params, linear, t, directions)
        batch, per_target = r.shape
        W = w_t[:, None] * rule[4][None, :] / r**2
        f = jnp.einsum("ba,akc->bkc", test, modes)                 # target density
        g = self._source_density(modes, consts, table)             # source density
        jacobian = jax.jacfwd(self.fn, argnums=1)(directions.reshape(-1, 3), params)
        if chain is not None:
            jacobian = jacobian @ chain
        tangents = jnp.swapaxes(jacobian, 1, 2).astype(t.dtype)
        m = (motion[:, None] - tangents.reshape(batch, per_target, -1, 3)) @ linear.T
        uf = jnp.einsum("bsk,bkc->bsc", u, f)
        ug = jnp.einsum("bsk,bskc->bsc", u, g)
        um = jnp.einsum("bshk,bsk->bsh", m, u)
        # Each term as one multi-operand einsum: opt_einsum's contraction order
        # beat hand-regrouped versions (by 1.6-1.8x on the CPU; even on the GPU).
        total = (jnp.einsum("bs,bshk,bki,bsj->ijh", W, m, f, ug)
                 + jnp.einsum("bs,bsi,bshk,bskj->ijh", W, uf, m, g)
                 - jnp.einsum("bs,bsh,bki,bskj->ijh", W, um, f, g)
                 - 3 * jnp.einsum("bs,bsh,bsi,bsj->ijh", W, um, uf, ug))
        return total, jnp.min(r)

    def _covector_batch(self, params, linear, consts, modes, t, test, w_t, motion, table,
                        reduced, chain=None):
        """Weighted contraction sum_ij R_fij (C^T dK C)_ij for one target batch,
        by geometry covectors (see contract_weighted). Returns (F, P)."""
        rule = consts["rule"]
        directions = self._directions(t, rule)
        u, r = self._geometry(params, linear, t, directions)
        W = w_t[:, None] * rule[4][None, :] / r**2
        f = jnp.einsum("ba,akc->bkc", test, modes)                 # target density
        g = self._source_density(modes, consts, table)             # source density
        uf = jnp.einsum("bsk,bkc->bsc", u, f)
        ug = jnp.einsum("bsk,bskc->bsc", u, g)
        # The pair term is linear in the relative motion m = L (dX_t - dX_s):
        # W [(m.f_i)(u.g_j) + (u.f_i)(m.g_j) - (u.m)(f_i.g_j + 3 (u.f_i)(u.g_j))].
        # Contract i, j with R first: one spatial covector a per pair and functional.
        a = (jnp.einsum("fij,bki,bsj->fbsk", reduced, f, ug)
             + jnp.einsum("fij,bsi,bskj->fbsk", reduced, uf, g)
             - u[None] * (jnp.einsum("fij,bki,bskj->fbs", reduced, f, g)
                          + 3 * jnp.einsum("fij,bsi,bsj->fbs", reduced, uf, ug))[..., None])
        a = (W[None, :, :, None] * a) @ linear                     # m.a = dX . (L^T a)
        # Targets: sum over sources, then the given target tangents.
        total = jnp.einsum("fbk,bhk->fh", a.sum(axis=2), motion)
        # Sources: pull -a back through the surface map at the inner nodes,
        # one reverse pass per functional (no parameter axis on any pair array).
        flat = directions.reshape(-1, 3)
        _, pullback = jax.vjp(lambda w: self.fn(flat, w).astype(t.dtype), params)
        source = jax.vmap(lambda c: pullback(c)[0])(-a.reshape(a.shape[0], -1, 3))
        if chain is not None:
            source = source @ chain
        return total + source, jnp.min(r)

    # Whole-solve programs: scan the cached targets, then the rest.

    def _scan(self, body, init, xs, tables, batch, consts):
        cached = self.cached

        def groups(array, start, stop):
            part = array[start:stop]
            return part.reshape(-1, batch, *part.shape[1:])

        def step(carry, value_rmin):
            value, rmin = value_rmin
            return (carry[0] + value, jnp.minimum(carry[1], rmin)), None

        def with_tables(carry, item):
            batch_xs, table = item
            return step(carry, body(*batch_xs, table))

        def without_tables(carry, batch_xs):
            return step(carry, body(*batch_xs, self._table(batch_xs[0], consts)))

        # Compile each loop only when it runs: the table code in particular is
        # left out entirely when every target is cached.
        carry = (init, jnp.asarray(jnp.inf, init.dtype))
        if cached:
            carry, _ = jax.lax.scan(with_tables, carry,
                                    (tuple(groups(x, 0, cached) for x in xs),
                                     tuple(groups(x, 0, cached) for x in tables)))
        if cached < self.padded:
            carry, _ = jax.lax.scan(without_tables, carry,
                                    tuple(groups(x, cached, self.padded) for x in xs))
        return carry

    def _assemble_impl(self, params, linear, consts, targets, tests, tables):
        M = len(self.modes)
        body = lambda t, test, table: self._assembly_batch(params, linear, consts, t, test,
                                                           table)
        total, rmin = self._scan(body, jnp.zeros((M, 9 * M), self.dtype), (targets, tests),
                                 tables,
                                 self.assembly_batch, consts)
        return total.reshape(3 * M, 3 * M), rmin

    def _contract_impl(self, params, linear, consts, targets, tests, outer, motions, density,
                       tables, chain=None):
        M = len(self.modes)
        columns = density.shape[1]
        modes = density.reshape(M, 3, columns)
        body = lambda t, test, w, mo, table: self._contraction_batch(
            params, linear, consts, modes, t, test, w, mo, table, chain)
        return self._scan(body, jnp.zeros((columns, columns, self.P), self.dtype),
                          (targets, tests, outer, motions), tables,
                          self.contraction_batch, consts)


    def _contract_weighted_impl(self, params, linear, consts, targets, tests, outer, motions,
                                density, reduced, tables, chain=None):
        M = len(self.modes)
        columns = density.shape[1]
        modes = density.reshape(M, 3, columns)
        body = lambda t, test, w, mo, table: self._covector_batch(
            params, linear, consts, modes, t, test, w, mo, table, reduced, chain)
        return self._scan(body, jnp.zeros((reduced.shape[0], self.P), self.dtype),
                          (targets, tests, outer, motions), tables,
                          self.contraction_batch, consts)


_PROGRAMS = OrderedDict()
_COMPILER = None


def _program(*key):
    """The shared _Program for a configuration (least recently used kept)."""
    program = _PROGRAMS.pop(key, None) or _Program(*key)
    _PROGRAMS[key] = program
    while len(_PROGRAMS) > _MAX_PROGRAMS:
        _PROGRAMS.popitem(last=False)
    return program


def _rotation_program(L):
    """The rotation-table builder depends only on the degree, so every shape
    with that response_L shares it (one compiled program per batch size)."""
    return _program(None, L, 0, 0, 0, 1, 1, 0, 0, "float64")


def _compiler():
    global _COMPILER
    if _COMPILER is None:
        _COMPILER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="galerkin-compile")
    return _COMPILER


class JaxBackend:
    """Assembly and adjoint contraction of one StokesObject in JAX."""

    def __init__(self, solver, cache_bytes="auto", batch=None, dtype="float64"):
        """cache_bytes: "auto" or a byte budget for the device tables.
        batch: targets per batch for both steps; None sizes them from free memory.
        dtype: "float64" (default) or "float32" for both steps; see set_precision."""
        self.geometry = geometry = solver.geometry
        self.device = jax.devices()[0]
        self.modes = list(solver.response_modes)
        M, S, T = len(self.modes), len(solver.source_weights), len(solver.targets)
        P = geometry.parameter_count
        self.sizes = (M, S, T, P)
        # A Composite's part shares a compiled program with the parts that have
        # the same surface function: it runs on the part's own vector w = local(p).
        template = getattr(geometry, "_template", None)
        self._fn = template.fn if template is not None else geometry._flat_fn
        self._local = template.local if template is not None else None
        self._local_size = template.size if template is not None else P
        self._solver_tables = (solver.targets, solver.tests, solver.weights)
        self.dtype = _check_dtype(dtype)
        self._consts64 = self._constants(solver)
        self._consts = _cast(self._consts64, self.dtype)
        self._request = (cache_bytes, batch)
        if self.device.platform != "cpu":
            # Dropped backends can hold device arrays through reference cycles;
            # free them before measuring free memory.
            gc.collect()
        self._layout(cache_bytes, batch)

    def _constants(self, solver):
        """Tables for the ring transforms and rotations, as device arrays."""
        M = len(self.modes)
        L = max(ell for ell, _ in self.modes)
        if self.modes != [(l, m) for l in range(L + 1) for m in range(-l, l + 1)]:
            raise ValueError("The JAX backend needs every mode up to the response degree.")
        cosine, sine = solver.cosine, solver.sine
        a_cos, a_sin = solver.azimuth_cosine[:, 0], solver.azimuth_sine[:, 0]
        rings, n_phi = len(cosine), len(a_cos)
        if n_phi <= 2 * L:
            raise ValueError("The JAX backend needs more than 2 L azimuth points per ring.")
        local = np.stack([sine[:, None] * a_cos[None, :], sine[:, None] * a_sin[None, :],
                          np.broadcast_to(cosine[:, None], (rings, n_phi))], axis=-1)
        spectrum = np.fft.rfft(harmonics(local.reshape(-1, 3), self.modes)
                               .reshape(rings, n_phi, M), axis=1)
        frequency = np.array([abs(m) for _, m in self.modes])
        single = spectrum[:, frequency, np.arange(M)]                 # (rings, M)
        leak = np.abs(spectrum).sum(axis=1) - np.abs(single)
        if leak.max() > 1e-10 * np.abs(single).max():
            raise RuntimeError("Local harmonics are not single-frequency rings; "
                               "check the source-grid frame convention.")
        # Forward: sum_j x_j y_j = (c_k / n) Re(X_k conj(Y_k)) for y of frequency k.
        scale = np.where(frequency == 0, 1.0, 2.0) / n_phi
        # Degree blocks padded to (L+1, 2L+1); slot M is a zero.
        index = {mode: i for i, mode in enumerate(self.modes)}
        pad_index = np.array([[index.get((l, m), M) for m in range(-L, L + 1)]
                              for l in range(L + 1)])

        def pad(values):
            return np.concatenate([values, np.zeros(values.shape[:-1] + (1,))],
                                  axis=-1)[..., pad_index]

        # Inverse: Y_local is the irfft of its single coefficient. In the padded
        # layout, frequency k collects the slots m = +k and m = -k of each degree.
        padded = pad(single)
        negative = padded[:, :, L::-1].copy()                          # m = 0..-L
        negative[:, :, 0] = 0                                          # m = 0 counted once
        # Product rule exact to degree 2L for projecting rotated harmonics.
        points, weights = product_sphere_rule(L + 1)
        self._ring_shape = (rings, n_phi, L)
        self._rotation_count = len(points)
        consts = {
            "rule": (solver.cosine, solver.sine, a_cos, a_sin,
                     solver.prefactor * solver.source_weights),
            "analysis_real": scale * single.real, "analysis_imag": scale * single.imag,
            "synthesis_positive": padded[:, :, L:], "synthesis_negative": negative,
            "frequency": frequency, "pad_index": pad_index,
            "flat_index": np.array([l * (2 * L + 1) + m + L for l, m in self.modes]),
            "rotation_points": points,
            "rotation_weights": weights[:, None, None] * pad(harmonics(points, self.modes)),
        }
        return jax.tree_util.tree_map(jnp.asarray, consts)

    def set_precision(self, dtype):
        """Run assembly and contraction in "float32" or "float64" from now on.

        Results are returned as float64 either way. Switching rebuilds the
        tables in the new precision and sizes the batches for it; compiled
        programs of both precisions are kept, so switching back is cheap.
        """
        dtype = _check_dtype(dtype)
        if dtype == self.dtype:
            return
        self.dtype = dtype
        self._consts = _cast(self._consts64, dtype)
        _DEVICE_GRANTS.pop(self, None)
        self._layout(*self._request)

    # Sizing.

    def _per_target(self):
        """Bytes per target of the cached table and of one batch of each step."""
        M, S, _, P = self.sizes
        C = _MAX_COLUMNS
        rings, n_phi, L = self._ring_shape
        blocks = (L + 1) * (2 * L + 1)
        size = jnp.dtype(self.dtype).itemsize
        table = size * blocks * (2 * L + 1)                  # D(R_t) blocks
        # Floats live at once per target.
        rotation = self._rotation_count * (M + 2 * blocks) + 7 * blocks
        assembly = S * 40 + 7 * rings * (n_phi + 4 * M) + rotation
        contraction = (S * (9 * C + 10 * P + 4 * P * C + 16)
                       + 2 * rings * (L + 1 + M) * 3 * C + rotation)
        return table, size * _SLACK * assembly, size * _SLACK * contraction

    def _layout(self, cache_bytes, batch):
        M, S, T, P = self.sizes
        table, assembly, contraction = self._per_target()
        full_cache = T * table
        if self.device.platform == "cpu":
            limit, free = None, available_memory_bytes()
        else:
            limit, free = _device_memory(self.device)
        free = 2 * 1024**3 if free is None else free

        # The geometry-independent cache first.
        automatic = cache_bytes == "auto"
        if automatic:
            if self.device.platform == "cpu":
                cache = reserve_auto_cache(self, full_cache)
            else:
                held = sum(b for owner, b in _DEVICE_GRANTS.items()
                           if owner is not self and owner.device == self.device)
                pool = _GPU_CACHE_FRACTION * (limit if limit else free) - held
                cache = int(max(0, min(full_cache, pool, 0.5 * free)))
                _DEVICE_GRANTS[self] = cache
        else:
            cache = int(min(max(0, cache_bytes), full_cache))

        # Then batches from what is left: contraction in small batches, assembly
        # in a multiple of them (it needs far less memory per target). Sizes are
        # rounded (_round_batch) so the same problem compiles to the same program
        # however much memory happens to be free.
        work = min(_WORK_CAP, _WORK_FRACTION * max(free - cache, 0))
        if batch is not None:
            small = large = int(min(max(1, batch), T))
        else:
            small = _round_batch(int(work // contraction), T)
            factor = max(1, int(work // (assembly * small)))
            large = small if small == T else _round_batch(small * factor, T)
            large = max(small, large - large % small)
        padded = -(-T // large) * large
        if cache >= full_cache:
            cached = padded
        else:
            count = int(cache // (large * table))
            cached = (_power_of_two(count) if automatic and count else count) * large
        self.contraction_batch, self.assembly_batch = small, large
        self.padded, self.cached_targets = padded, int(min(cached, padded))
        self.cache_bytes = self.cached_targets * table
        self._tables = None                                       # built on first use

        pad = padded - T
        targets, tests, weights = self._solver_tables

        def padded_array(array, repeat=False):
            extra = (np.repeat(array[:1], pad, 0) if repeat
                     else np.zeros((pad,) + array.shape[1:]))
            return jnp.asarray(np.concatenate([array, extra]), dtype=self.dtype)

        # Padded targets repeat a real one (finite geometry) and weigh zero.
        self._targets = padded_array(targets, repeat=True)
        self._tests = padded_array(tests)
        self._weighted_tests = padded_array(weights[:, None] * tests)
        self._outer = padded_array(weights)

        rings, n_phi, L = self._ring_shape
        self._program = _program(self._fn, L, rings, n_phi, P,
                                 large, small, padded, self.cached_targets, str(self.dtype),
                                 self._local is not None)
        self._assemble = self._dispatch("assemble")
        self._contract = self._dispatch("contract")

    def _dispatch(self, kind):
        """Call the precompiled executable when there is one, else the jitted program."""
        program = self._program

        def call(*args):
            key = kind if kind == "assemble" else (kind, args[7].shape[1])
            future = program.compiled.get(key)
            if future is not None:
                return future.result()(*args)
            return getattr(program, kind)(*args)

        return call

    def _shrink(self):
        """After running out of memory: no cache, half the batches."""
        _DEVICE_GRANTS.pop(self, None)
        self._tables = None
        self._layout(0, max(1, self.contraction_batch // 2))

    def _call(self, run):
        for attempt in range(_RETRIES + 1):
            try:
                return run()
            except Exception as error:                            # XLA runtime errors
                if not _out_of_memory(error) or attempt == _RETRIES:
                    raise
                self._shrink()

    def _cached_tables(self):
        if self._tables is None:
            L, batch = self._ring_shape[2], self.assembly_batch
            rotate = _rotation_program(L).rotate
            # The tables are built in float64 (one program for every shape of
            # this degree) and stored in the working precision.
            targets = jnp.asarray(self._targets, dtype=jnp.float64)
            chunks = [rotate(targets[i:i + batch], self._consts64).astype(self.dtype)
                      for i in range(0, self.cached_targets, batch)]
            self._tables = (jnp.concatenate(chunks) if chunks else
                            jnp.zeros((0, L + 1, 2 * L + 1, 2 * L + 1), self.dtype),)
        return self._tables

    def precompile(self, columns=(_MAX_COLUMNS,), wait=False):
        """Compile assembly and the contraction for each density column count
        in a background thread, so the first solve does not wait for it (or
        waits less). Returns the futures; wait=True blocks until done."""
        program, (M, S, T, P) = self._program, self.sizes
        L = self._ring_shape[2]
        tables = (jax.ShapeDtypeStruct((self.cached_targets, L + 1, 2 * L + 1, 2 * L + 1),
                                       self.dtype),)
        params = jax.ShapeDtypeStruct((self._local_size,), self.dtype)
        linear = jax.ShapeDtypeStruct((3, 3), self.dtype)
        chain = (jax.ShapeDtypeStruct((self._local_size, P), self.dtype),) \
            if self._local is not None else ()
        jobs = {"assemble": (program.assemble, (params, linear, self._consts, self._targets,
                                                self._weighted_tests, tables))}
        if self.cached_targets:
            batch = jax.ShapeDtypeStruct((self.assembly_batch, 3), jnp.float64)
            rotations = _rotation_program(L)
            jobs[("rotate", self.assembly_batch)] = (rotations.rotate, (batch, self._consts64))
        if P:
            motions = jax.ShapeDtypeStruct((self.padded, P, 3), self.dtype)
            for c in columns:
                density = jax.ShapeDtypeStruct((3 * M, c), self.dtype)
                jobs[("contract", c)] = (program.contract, (
                    params, linear, self._consts, self._targets, self._tests, self._outer,
                    motions, density, tables) + chain)
        futures = []
        for key, (function, args) in jobs.items():
            if key not in program.compiled:
                program.compiled[key] = _compiler().submit(
                    lambda f=function, a=args: f.lower(*a).compile())
            futures.append(program.compiled[key])
        if wait:
            for future in futures:
                future.result()
        return futures

    # Public interface used by StokesObject.

    def assemble(self, params, linear):
        """The (unsymmetrized) Galerkin matrix as a float64 NumPy array."""
        if self._local is not None:
            params = self._local(jnp.asarray(params, dtype=jnp.float64))
        params = jnp.asarray(params, dtype=self.dtype)
        linear = jnp.asarray(linear, dtype=self.dtype)
        matrix, rmin = self._call(lambda: jax.block_until_ready(self._assemble(
            params, linear, self._consts, self._targets, self._weighted_tests,
            self._cached_tables())))
        if not float(rmin) > 0:
            raise ValueError("Distinct quadrature nodes map to coincident surface points.")
        return np.asarray(matrix, dtype=np.float64)

    def contract(self, params, linear, density, target_tangents):
        """C^T dK C for every shape parameter, shape (columns, columns, P)."""
        M, S, T, P = self.sizes
        density = np.asarray(density, dtype=float)
        if not P:
            return np.zeros((density.shape[1], density.shape[1], 0))
        chain = ()
        if self._local is not None:
            vector = jnp.asarray(params, dtype=jnp.float64)
            chain = (jnp.asarray(jax.jacfwd(self._local)(vector), dtype=self.dtype),)
            params = self._local(vector)
        params = jnp.asarray(params, dtype=self.dtype)
        linear = jnp.asarray(linear, dtype=self.dtype)
        density = jnp.asarray(density, dtype=self.dtype)
        tangents = np.asarray(target_tangents, dtype=float)

        def run():
            motions = np.concatenate([tangents, np.zeros((self.padded - T, P, 3))])
            return jax.block_until_ready(self._contract(
                params, linear, self._consts, self._targets, self._tests, self._outer,
                jnp.asarray(motions, dtype=self.dtype), density, self._cached_tables(), *chain))

        total, rmin = self._call(run)
        if not float(rmin) > 0:
            raise ValueError("Distinct quadrature nodes map to coincident surface points.")
        return np.asarray(total, dtype=np.float64)

    def contract_weighted(self, params, linear, density, reduced, target_tangents):
        """sum_ij reduced_fij (C^T dK C)_ij for each functional f, shape (F, P).

        The same quantity as einsum(reduced, contract(...)), by geometry
        covectors: each pair's derivative is linear in the relative motion
        dX_t - dX_s, so the densities and weights are contracted first into
        one 3-vector per pair and functional. Target covectors meet the target
        tangents; source covectors are pulled back through the surface map
        with one vector-Jacobian product per functional. No pair array carries
        the parameter axis, so the pair work does not grow with P.
        """
        M, S, T, P = self.sizes
        if not P:
            return np.zeros((len(reduced), 0))
        chain = ()
        if self._local is not None:
            vector = jnp.asarray(params, dtype=jnp.float64)
            chain = (jnp.asarray(jax.jacfwd(self._local)(vector), dtype=self.dtype),)
            params = self._local(vector)
        params = jnp.asarray(params, dtype=self.dtype)
        linear = jnp.asarray(linear, dtype=self.dtype)
        density = jnp.asarray(np.asarray(density, dtype=float), dtype=self.dtype)
        reduced = jnp.asarray(np.asarray(reduced, dtype=float), dtype=self.dtype)
        tangents = np.asarray(target_tangents, dtype=float)

        def run():
            motions = np.concatenate([tangents, np.zeros((self.padded - T, P, 3))])
            return jax.block_until_ready(self._program.contract_weighted(
                params, linear, self._consts, self._targets, self._tests, self._outer,
                jnp.asarray(motions, dtype=self.dtype), density, reduced,
                self._cached_tables(), *chain))

        total, rmin = self._call(run)
        if not float(rmin) > 0:
            raise ValueError("Distinct quadrature nodes map to coincident surface points.")
        return np.asarray(total, dtype=np.float64)

    def describe(self):
        M, S, T, P = self.sizes
        return (f"JAX ({self.dtype}) on {self.device.platform}: {T} targets x {S} sources, "
                f"{M} modes; "
                f"batches of {self.assembly_batch} (assembly) / {self.contraction_batch} "
                f"(contraction); {self.cached_targets}/{self.padded} targets cached "
                f"({self.cache_bytes / 1e9:.2f} GB)")
