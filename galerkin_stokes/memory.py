"""Free-memory probing for automatic cache sizing."""

import re
import subprocess
import sys
import weakref

FALLBACK_CACHE_BYTES = 128 * 1024**2


def available_memory_bytes():
    """Return memory the OS can hand out now, in bytes, or None if unknown.

    Uses psutil when installed, otherwise MemAvailable on Linux and the free,
    inactive, speculative and purgeable page counts from vm_stat on macOS.
    """
    try:
        import psutil
    except ImportError:
        pass
    else:
        return int(psutil.virtual_memory().available)
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo") as meminfo:
                for line in meminfo:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return None
    elif sys.platform == "darwin":
        try:
            output = subprocess.run(
                ["vm_stat"], capture_output=True, text=True, timeout=5, check=True
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        return _parse_vm_stat(output)
    return None


def _parse_vm_stat(output):
    page_size = re.search(r"page size of (\d+) bytes", output)
    if page_size is None:
        return None
    pages = 0
    for name in ("free", "inactive", "speculative", "purgeable"):
        match = re.search(rf"Pages {name}:\s+(\d+)", output)
        if match:
            pages += int(match.group(1))
    return pages * int(page_size.group(1)) if pages else None


def auto_cache_bytes(fraction=0.5):
    """Cache budget as a fraction of currently available memory."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1].")
    available = available_memory_bytes()
    return FALLBACK_CACHE_BYTES if available is None else int(fraction * available)


# Budgets granted to live solvers with source_cache_bytes="auto". Caches
# fill lazily, so free memory alone would let several solvers claim the same
# bytes; subtracting outstanding grants keeps them inside one shared pool.
_GRANTS = weakref.WeakKeyDictionary()


def reserve_auto_cache(owner, full_bytes):
    """Grant owner an automatic budget from the shared pool and record it.

    The pool is auto_cache_bytes() minus what other live automatic solvers
    already hold. The grant is released when owner is garbage collected.
    """
    outstanding = sum(_GRANTS.values())
    grant = int(max(0, min(full_bytes, auto_cache_bytes() - outstanding)))
    _GRANTS[owner] = grant
    return grant


def outstanding_auto_cache_bytes():
    """Total automatic cache budget held by live solvers."""
    return sum(_GRANTS.values())
