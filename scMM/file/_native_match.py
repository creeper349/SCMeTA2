"""Optional x64 C kernel for the run-local RAW centroid cache."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from ..util.parallel import ordered_map


@lru_cache(maxsize=1)
def _kernel():
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        return None
    try:
        fn = ct.CDLL(str(Path(__file__).resolve().with_suffix(".dll"))).native_match_v1
    except (OSError, AttributeError):
        return None
    fn.argtypes = (ct.c_char_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                   ct.c_void_p, ct.c_size_t, ct.c_double, ct.c_void_p)
    fn.restype = ct.c_int
    return fn


def align_cached(path, lengths, targets, ppm, x, workers, progress_callback):
    """Return False to use the NumPy path for unsupported input or builds."""
    if not len(lengths) or np.any(targets[1:] < targets[:-1]):
        return False
    kernel = _kernel()
    if kernel is None:
        return False
    targets = np.require(targets, dtype=np.float64, requirements=["C", "A"])
    sizes = np.ascontiguousarray(lengths, dtype=np.uintp)
    n = len(sizes)
    if (sizes.ndim != 1 or not sizes.size or not sizes.all() or targets.ndim != 1
            or x.shape != (n, targets.size) or x.dtype != np.float32
            or not x.flags.c_contiguous or not x.flags.aligned or not x.flags.writeable):
        return False

    def blocks(stream):
        for start in range(0, n, 24):
            stop = min(n, start + 24)
            length = int(sizes[start:stop].sum()) * 12
            raw = stream.read(length)
            if len(raw) != length:
                raise ValueError("Truncated native centroid cache")
            yield start, stop, raw

    def match(block):
        start, stop, raw = block
        valid = kernel(raw, len(raw), sizes[start:].ctypes.data, stop - start,
                       targets.ctypes.data, targets.size, ppm, x[start:].ctypes.data)
        return stop if valid else 0

    with path.open("rb", buffering=1024 * 1024) as stream:
        for end in ordered_map(match, blocks(stream), workers):
            if not end:
                return False
            if progress_callback is not None:
                progress_callback(end / n)
    return True

