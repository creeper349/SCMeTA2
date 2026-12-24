"""Optional Windows x64 acceleration for Orbitrap summation.

The regular NumPy implementation remains available for other platforms, inputs
requiring filtering/sorting, nonzero extrapolation, and lockmass processing.
"""
import ctypes as ct
import math
from pathlib import Path
import sys

import numpy as np


def _load():
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        return None
    try:
        lib = ct.CDLL(str(Path(__file__).with_name("_resample_native.dll").resolve()))
        vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
        output = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
        lib.orbitrap_grid.argtypes = (output, ct.c_ssize_t, ct.c_double, ct.c_double, ct.c_double, ct.c_double)
        lib.orbitrap_grid.restype = ct.c_ssize_t
        lib.resample_add.argtypes = (vector, ct.c_size_t, vector, vector, ct.c_size_t, output)
        lib.resample_add.restype = ct.c_int
        return lib
    except (OSError, AttributeError):
        return None


_lib = _load()


def make_grid(low, high, resolution, points):
    if (_lib is None or type(resolution) not in (float, int, np.float64)
            or type(points) not in (float, int, np.float64)
            or not (1.e-9 <= low < high <= 1.e9 and 0 < resolution <= 1.e9 and 0 < points <= 1.e5)):
        return None
    # Estimate by integrating 1 / step(x); rounding slightly increases the count.
    # The C loop still uses the original recursive step, not this approximation.
    count = 2.0 * resolution * points * (math.sqrt(200.0 / low) - math.sqrt(200.0 / high))
    capacity = min(2**23, int(count) + 128)
    while True:
        out = np.empty(capacity, dtype=np.float64)
        n = _lib.orbitrap_grid(out, capacity, low, high, resolution, points)
        if n == 0:
            return None
        if n > 0:
            return out[:n]
        capacity *= 2


def add_spectrum(grid, mz, intensity, output):
    """Return number of accepted scans (0/1), or -1 to select NumPy."""
    if _lib is None:
        return -1
    x = np.ascontiguousarray(mz, dtype=np.float64)
    y = np.ascontiguousarray(intensity, dtype=np.float64)
    if (x.ndim != 1 or x.shape != y.shape or output.shape != grid.shape
            or not x.flags.aligned or not y.flags.aligned):
        return -1
    return _lib.resample_add(grid, grid.size, x, y, x.size, output)

