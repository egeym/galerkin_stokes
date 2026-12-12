"""Cap the BLAS thread pools that NumPy and SciPy use.

OpenBLAS starts one thread per core. Next to JAX (whose own runtime threads
also want the cores) 32 OpenBLAS threads spin against each other: on a
32-core machine one forward solve took 0.35 s with 32 threads and 0.07 s with
4. The matrices here are small (a few thousand unknowns), so a few threads
already saturate them.

limit_blas_threads() runs when galerkin_stokes is imported. It loads NumPy's
and SciPy's BLAS (they are separate libraries) and caps both. Set
GALERKIN_BLAS_THREADS to choose the count (0 leaves the pools alone), or
call limit_blas_threads(n) yourself. Without threadpoolctl installed it
does nothing; set OPENBLAS_NUM_THREADS before starting Python instead.
"""

import os

DEFAULT_BLAS_THREADS = 4


def limit_blas_threads(threads=None):
    """Cap BLAS threads; returns the count applied, or None if nothing was done."""
    if threads is None:
        threads = int(os.environ.get("GALERKIN_BLAS_THREADS", DEFAULT_BLAS_THREADS))
    if threads <= 0:
        return None
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return None
    import numpy  # noqa: F401  (loads NumPy's BLAS)
    import scipy.linalg  # noqa: F401  (SciPy ships its own BLAS; load it too)

    threadpool_limits(limits=threads, user_api="blas")
    return threads
