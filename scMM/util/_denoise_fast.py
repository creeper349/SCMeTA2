"""Optional x64 feature denoising. SCMETA_DENOISE=asm (default), c, or off."""
import ctypes as ct
import os
from pathlib import Path
import sys

import numpy as np


def _load():
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        return None
    p, z = ct.c_void_p, ct.c_size_t
    try:
        dll = ct.CDLL(str(Path(__file__).resolve().with_name("_denoise_native.dll")))
        dll.has_avx2.argtypes = ()
        dll.has_avx2.restype = ct.c_int
        dll.subtract_baseline.argtypes = (p, z, z, z, z, p, p)
        dll.subtract_baseline.restype = ct.c_int
        dll.measure_windows.argtypes = (p, z, z, z, p, p, p, p, z, p, p, p, p, p, p, ct.c_int)
        dll.measure_windows.restype = None
        return dll
    except (OSError, AttributeError):
        return None


_lib = _load()


def _ptr(a):
    return None if a is None else a.ctypes.data


def prepare(x, mask, slices, counts, baseline_width, noise_width):
    mode = os.environ.get("SCMETA_DENOISE", "asm").lower()
    if (_lib is None or mode not in ("c", "asm") or x.dtype != np.float32
            or type(mask) is not np.ndarray or mask.dtype != np.bool_
            or mask.shape != (x.shape[0],) or counts.shape != (x.shape[0], 1)
            or not isinstance(baseline_width, (int, np.integer))
            or not 3 <= baseline_width <= min(255, x.shape[0]) or not baseline_width % 2
            or not isinstance(noise_width, (int, np.integer)) or not 2 <= noise_width <= 255):
        return None
    previous = -1
    for s in slices:
        if (not isinstance(s.start, (int, np.integer)) or not isinstance(s.stop, (int, np.integer))
                or not previous < s.start < s.stop <= x.shape[0]):
            return None
        previous = s.stop - 1
    bounds = np.array([(s.start, s.stop - 1) for s in slices], dtype=np.int64).reshape(-1, 2)
    return _Plan(bounds, np.require(mask, requirements=["C", "A"]),
                 np.require(counts, dtype=np.float64, requirements=["C", "A"]),
                 int(baseline_width), int(noise_width), mode == "asm")


class _Plan:
    def __init__(self, bounds, mask, count, baseline_width, noise_width, use_asm):
        self.bounds, self.mask, self.count = bounds, mask, count
        self.width, self.noise_width, self.use_asm = baseline_width, noise_width, use_asm

    def residual(self, block, keep_baseline):
        rows, cols = block.shape
        if (block.strides[1] != 4 or block.strides[0] < cols * 4 or block.strides[0] % 4
                or not block.flags.aligned):
            block = np.require(block, requirements=["C", "A"])
        res = np.empty((rows, cols), np.float32)
        baseline = np.empty_like(res) if keep_baseline else None
        ok = _lib.subtract_baseline(_ptr(block), block.strides[0] // 4, rows, cols,
                                    self.width, _ptr(res), _ptr(baseline))
        return (res, baseline) if ok else None

    def measure(self, res, fallback, diagnostics, apex_frames):
        rows, cols = res.shape
        shape = len(self.bounds), cols
        fallback = np.require(fallback, dtype=np.float64, requirements=["C", "A"])
        if fallback.shape != (cols,) or not np.isfinite(fallback).all():
            return None
        scratch = np.zeros(2*cols, np.float64)
        zero = np.zeros(cols, np.float32)
        intensity = np.empty(shape, np.float32)
        snr = np.empty(shape, np.float64)
        apex = np.empty(shape, np.int64) if apex_frames else None
        noise = np.empty((rows, cols), np.float64) if diagnostics else None
        _lib.measure_windows(_ptr(res), rows, cols, self.noise_width, _ptr(self.mask),
                             _ptr(self.count), _ptr(fallback), _ptr(self.bounds), len(self.bounds),
                             _ptr(scratch), _ptr(zero), _ptr(intensity), _ptr(snr), _ptr(apex),
                             _ptr(noise), self.use_asm)
        return intensity, snr, apex, noise

