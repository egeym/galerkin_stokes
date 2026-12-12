"""Process-wide JAX settings: 64-bit floats and a persistent compilation cache.

configure() is idempotent and cheap. Modules that use JAX call it on import.

The compilation cache stores compiled XLA programs on disk, so a new Python
process reuses kernels compiled by an earlier one instead of recompiling
(seconds on CPU, tens of seconds on GPU at high response_L). It goes to
$GALERKIN_STOKES_COMPILATION_CACHE if set, else
$XDG_CACHE_HOME/galerkin_stokes/jax (default ~/.cache/galerkin_stokes/jax).
Set GALERKIN_STOKES_COMPILATION_CACHE=off to disable it. A cache directory
configured through JAX itself (JAX_COMPILATION_CACHE_DIR or
jax.config.update("jax_compilation_cache_dir", ...)) is left alone.
"""

import os
from pathlib import Path

_configured = False


def compilation_cache_dir():
    """The directory galerkin_stokes would use, or None when disabled."""
    setting = os.environ.get("GALERKIN_STOKES_COMPILATION_CACHE", "")
    if setting.strip().lower() in ("0", "off", "false", "no", "none"):
        return None
    if setting:
        return Path(setting).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "galerkin_stokes" / "jax"


def configure():
    """Enable 64-bit floats and, unless disabled or set elsewhere, the disk cache."""
    global _configured
    if _configured:
        return
    import jax

    jax.config.update("jax_enable_x64", True)
    if not (os.environ.get("JAX_COMPILATION_CACHE_DIR")
            or jax.config.jax_compilation_cache_dir):
        directory = compilation_cache_dir()
        if directory is not None:
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError:
                directory = None
        if directory is not None:
            jax.config.update("jax_compilation_cache_dir", str(directory))
            # Cache every program: many small ones add up in a new process.
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    _configured = True
