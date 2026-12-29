"""Per-node limits for native blocks sharing a file worker."""
from functools import lru_cache

from ..util.parallel import worker_count


def prefer_inline(denoise, features):
    mode = denoise["denoise_execution"]
    return mode == "inline" or (mode == "auto" and
                               (features["compute_threads"] != 1 or denoise["compute_threads"] != 1))


@lru_cache(maxsize=1)
def _cores():
    try:
        import psutil
        return psutil.cpu_count(logical=False) or worker_count(0)
    except ImportError:
        return worker_count(0)


def available_bytes():
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        return 0


def thread_limit(request, processes, *, tasks=None, bytes_per_thread=128 << 20, concurrent=0):
    """Automatic mode leaves room for the RAW reader and other active pipeline stages."""
    if request == 1 or tasks == 1:
        return 1
    logical = worker_count(0)
    cores = logical if request else min(logical, _cores())
    limit = min(cores // (processes + concurrent), request or 8)
    if not request and processes >= 2:
        limit = min(limit, cores // (2 * processes))
    if tasks is not None:
        limit = min(limit, tasks)
    limit = min(limit, available_bytes() // (2 * (processes + concurrent) * bytes_per_thread))
    return max(1, limit)


def denoise_threads(params, processes, ncols, rows, *, concurrent=0):
    width = params["feature_block_size"]
    if width < 1:
        raise ValueError("feature_block_size must be positive.")
    blocks = (ncols + width - 1) // width
    space = max(32 << 20, min(ncols, width) * rows * 24)
    return thread_limit(params.get("compute_threads", 0), processes, tasks=blocks,
                        bytes_per_thread=space, concurrent=concurrent)
