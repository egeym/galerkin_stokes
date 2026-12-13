"""CUDA direct Stokeslet sums for the matrix-free multipart solve (CuPy).

The same sums as fmm.direct_field: at each node, the Stokeslet velocity
(and optionally its gradient) of the point forces at all nodes of other
parts, coincident points skipped. One thread owns one target and walks
the sources in tiles staged through shared memory, accumulating a few
force columns in registers at a time (grid y runs over column groups).
In float64 this is limited by the GPU's double-precision rate, but it
avoids the O(tile^2 k) intermediates of the XLA version.

Arrays cross between JAX and CuPy by DLPack, without copies. Kernels are
compiled by NVRTC on first use and cached by CuPy.
"""

import functools

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

_SOURCE = r"""
extern "C" __global__ void stokes_KC_GRAD(
    const double* __restrict__ x, const int* __restrict__ id,
    const double* __restrict__ f, const int n, const int k,
    double* __restrict__ u, double* __restrict__ g)
{
    const int TILE = blockDim.x;
    extern __shared__ double shared[];
    double* sx = shared;                       // TILE * 3
    double* sf = shared + 3 * TILE;            // TILE * 3 * KC
    int* sid = (int*)(shared + (3 + 3 * KC) * TILE);
    const int t = blockIdx.x * TILE + threadIdx.x;
    const int c0 = blockIdx.y * KC;
    double x0 = 0, x1 = 0, x2 = 0;
    int it = -2;
    if (t < n) { x0 = x[3 * t]; x1 = x[3 * t + 1]; x2 = x[3 * t + 2]; it = id[t]; }
    double acc[3][KC];
#if GRAD
    double gacc[3][3][KC];
#endif
    #pragma unroll
    for (int c = 0; c < KC; ++c) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            acc[i][c] = 0;
#if GRAD
            #pragma unroll
            for (int l = 0; l < 3; ++l) gacc[i][l][c] = 0;
#endif
        }
    }
    for (int base = 0; base < n; base += TILE) {
        const int s = base + threadIdx.x;
        if (s < n) {
            sx[3 * threadIdx.x] = x[3 * s];
            sx[3 * threadIdx.x + 1] = x[3 * s + 1];
            sx[3 * threadIdx.x + 2] = x[3 * s + 2];
            sid[threadIdx.x] = id[s];
            #pragma unroll
            for (int d = 0; d < 3; ++d)
                #pragma unroll
                for (int c = 0; c < KC; ++c)
                    sf[(3 * threadIdx.x + d) * KC + c] =
                        (c0 + c < k) ? f[(3 * s + d) * k + c0 + c] : 0.0;
        } else {
            sx[3 * threadIdx.x] = sx[3 * threadIdx.x + 1] = sx[3 * threadIdx.x + 2] = 0;
            sid[threadIdx.x] = -3;
            #pragma unroll
            for (int d = 0; d < 3; ++d)
                #pragma unroll
                for (int c = 0; c < KC; ++c) sf[(3 * threadIdx.x + d) * KC + c] = 0;
        }
        __syncthreads();
        const int m = min(TILE, n - base);
        for (int j = 0; j < m; ++j) {
            // Differences in double; the pair arithmetic in REAL; sums in double.
            const REAL z[3] = {(REAL)(x0 - sx[3 * j]), (REAL)(x1 - sx[3 * j + 1]),
                               (REAL)(x2 - sx[3 * j + 2])};
            const REAL r2 = z[0] * z[0] + z[1] * z[1] + z[2] * z[2];
            if (r2 > 0 && sid[j] != it) {
                const REAL inv = rsqrt(r2);
                const REAL inv3 = inv * inv * inv;
#if GRAD
                const REAL inv5 = inv3 * inv * inv;
#endif
                #pragma unroll
                for (int c = 0; c < KC; ++c) {
                    const REAL F[3] = {(REAL)sf[(3 * j) * KC + c], (REAL)sf[(3 * j + 1) * KC + c],
                                       (REAL)sf[(3 * j + 2) * KC + c]};
                    const REAL zf = z[0] * F[0] + z[1] * F[1] + z[2] * F[2];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        acc[i][c] += inv * F[i] + z[i] * zf * inv3;
#if GRAD
                        #pragma unroll
                        for (int l = 0; l < 3; ++l)
                            gacc[i][l][c] += ((i == l ? zf : (REAL)0) + z[i] * F[l] - F[i] * z[l])
                                * inv3 - (REAL)3 * z[i] * z[l] * zf * inv5;
#endif
                    }
                }
            }
        }
        __syncthreads();
    }
    if (t < n) {
        #pragma unroll
        for (int c = 0; c < KC; ++c) {
            if (c0 + c >= k) break;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                u[(3 * t + i) * k + c0 + c] = acc[i][c];
#if GRAD
                #pragma unroll
                for (int l = 0; l < 3; ++l) g[((3 * t + i) * 3 + l) * k + c0 + c] = gacc[i][l][c];
#endif
            }
        }
    }
}
"""

_SOURCE_COMPENSATED = r"""
// All arithmetic in float. Coordinates arrive split as hi + lo floats, so
// z = (x_hi - s_hi) + (x_lo - s_lo) keeps the double difference's accuracy
// for nearby pairs. Every sum carries its rounding error exactly (Knuth's
// TwoSum, 6 flops), and the result is (double) sum + (double) error.
__device__ __forceinline__ void two_sum(float& sum, float& error, const float x)
{
    const float t = sum + x;
    const float bp = t - sum;
    error += (sum - (t - bp)) + (x - bp);
    sum = t;
}

extern "C" __global__ void stokes_KC_GRAD(
    const float* __restrict__ xh, const float* __restrict__ xl, const int* __restrict__ id,
    const float* __restrict__ f, const int n, const int k,
    double* __restrict__ u, double* __restrict__ g)
{
    const int TILE = blockDim.x;
    extern __shared__ float fshared[];
    float* sh = fshared;                       // TILE * 3 (hi)
    float* sl = fshared + 3 * TILE;            // TILE * 3 (lo)
    float* sf = fshared + 6 * TILE;            // TILE * 3 * KC
    int* sid = (int*)(fshared + (6 + 3 * KC) * TILE);
    const int t = blockIdx.x * TILE + threadIdx.x;
    const int c0 = blockIdx.y * KC;
    float h0 = 0, h1 = 0, h2 = 0, l0 = 0, l1 = 0, l2 = 0;
    int it = -2;
    if (t < n) {
        h0 = xh[3 * t]; h1 = xh[3 * t + 1]; h2 = xh[3 * t + 2];
        l0 = xl[3 * t]; l1 = xl[3 * t + 1]; l2 = xl[3 * t + 2];
        it = id[t];
    }
    float acc[3][KC], err[3][KC];
#if GRAD
    float gacc[3][3][KC], gerr[3][3][KC];
#endif
    #pragma unroll
    for (int c = 0; c < KC; ++c)
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            acc[i][c] = err[i][c] = 0;
#if GRAD
            #pragma unroll
            for (int l = 0; l < 3; ++l) gacc[i][l][c] = gerr[i][l][c] = 0;
#endif
        }
    for (int base = 0; base < n; base += TILE) {
        const int s = base + threadIdx.x;
        const bool real_source = s < n;
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            sh[3 * threadIdx.x + d] = real_source ? xh[3 * s + d] : 0.0f;
            sl[3 * threadIdx.x + d] = real_source ? xl[3 * s + d] : 0.0f;
            #pragma unroll
            for (int c = 0; c < KC; ++c)
                sf[(3 * threadIdx.x + d) * KC + c] =
                    (real_source && c0 + c < k) ? f[(3 * s + d) * k + c0 + c] : 0.0f;
        }
        sid[threadIdx.x] = real_source ? id[s] : -3;
        __syncthreads();
        const int m = min(TILE, n - base);
        for (int j = 0; j < m; ++j) {
            const float z[3] = {(h0 - sh[3 * j]) + (l0 - sl[3 * j]),
                                (h1 - sh[3 * j + 1]) + (l1 - sl[3 * j + 1]),
                                (h2 - sh[3 * j + 2]) + (l2 - sl[3 * j + 2])};
            const float r2 = z[0] * z[0] + z[1] * z[1] + z[2] * z[2];
            if (r2 > 0 && sid[j] != it) {
                const float inv = rsqrtf(r2);
                const float inv3 = inv * inv * inv;
#if GRAD
                const float inv5 = inv3 * inv * inv;
#endif
                #pragma unroll
                for (int c = 0; c < KC; ++c) {
                    const float F[3] = {sf[(3 * j) * KC + c], sf[(3 * j + 1) * KC + c],
                                        sf[(3 * j + 2) * KC + c]};
                    const float zf = z[0] * F[0] + z[1] * F[1] + z[2] * F[2];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        two_sum(acc[i][c], err[i][c], inv * F[i] + z[i] * zf * inv3);
#if GRAD
                        #pragma unroll
                        for (int l = 0; l < 3; ++l)
                            two_sum(gacc[i][l][c], gerr[i][l][c],
                                    ((i == l ? zf : 0.0f) + z[i] * F[l] - F[i] * z[l]) * inv3
                                    - 3.0f * z[i] * z[l] * zf * inv5);
#endif
                    }
                }
            }
        }
        __syncthreads();
    }
    if (t < n) {
        #pragma unroll
        for (int c = 0; c < KC; ++c) {
            if (c0 + c >= k) break;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                u[(3 * t + i) * k + c0 + c] = (double)acc[i][c] + (double)err[i][c];
#if GRAD
                #pragma unroll
                for (int l = 0; l < 3; ++l)
                    g[((3 * t + i) * 3 + l) * k + c0 + c] =
                        (double)gacc[i][l][c] + (double)gerr[i][l][c];
#endif
            }
        }
    }
}
"""

TILE = 128


def available():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@functools.lru_cache(maxsize=None)
def _kernel(columns, gradient, real="double"):
    import cupy

    name = f"stokes_{columns}_{int(gradient)}_{real}"
    template = _SOURCE_COMPENSATED if real == "compensated" else _SOURCE
    source = (f"#define KC {columns}\n#define GRAD {int(gradient)}\n#define REAL {real}\n"
              + template.replace("stokes_KC_GRAD", name))
    return cupy.RawKernel(source, name)


def direct_field(points, ids, forces, gradient=False, columns=None, tile=None, real="double"):
    """Velocity (N, 3, k) and gradient (N, 3, 3, k) or None, as JAX arrays.

    points (N, 3), ids (N,), forces (N, 3, k): JAX or CuPy arrays on the GPU.
    Pairs with equal ids, and coincident points, are skipped. columns
    (force columns per thread) and tile (threads per block) default to the
    fastest measured on an RTX 5070 Laptop GPU at 40k nodes: all columns up
    to 11 in one pass for velocities (1.68 s vs 2.08 s for 4 per pass), 4
    per pass in tiles of 64 for gradients (8.4 s vs 9.1 s). real="float"
    does the pair arithmetic in single precision (sums stay double): about
    1e-7 relative, and only 1.1x (velocity) to 2.3x (gradient) faster,
    because the double accumulations dominate. real="compensated" also sums
    in float, each sum carrying its exact rounding error (TwoSum), with the
    coordinates split hi + lo: the same 1e-7 (the float pair arithmetic sets
    it) at 22x (velocity) and 26x (gradient) the speed of "double".
    """
    import cupy

    def device(array, dtype):
        return cupy.ascontiguousarray(cupy.from_dlpack(jnp.asarray(array)), dtype=dtype)

    x, i, f = device(points, cupy.float64), device(ids, cupy.int32), device(forces, cupy.float64)
    if real not in ("double", "float", "compensated"):
        raise ValueError(f'real is "double", "float" or "compensated", got {real!r}.')
    n, k = x.shape[0], f.shape[2]
    columns = columns or (4 if gradient else min(k, 11))
    tile = tile or (64 if gradient else TILE)
    u = cupy.empty((n, 3, k))
    g = cupy.empty((n, 3, 3, k)) if gradient else cupy.empty(1)
    grid = (-(-n // tile), -(-k // columns))
    if real == "compensated":
        high = x.astype(cupy.float32)
        low = (x - high.astype(cupy.float64)).astype(cupy.float32)
        shared = tile * (6 + 3 * columns) * 4 + tile * 4
        arguments = (high, low, i, f.astype(cupy.float32), cupy.int32(n), cupy.int32(k), u, g)
    else:
        shared = tile * (3 + 3 * columns) * 8 + tile * 4
        arguments = (x, i, f, cupy.int32(n), cupy.int32(k), u, g)
    _kernel(columns, gradient, real)(grid, (tile,), arguments, shared_mem=shared)
    velocity = jnp.from_dlpack(u)
    return velocity, (jnp.from_dlpack(g) if gradient else None)
