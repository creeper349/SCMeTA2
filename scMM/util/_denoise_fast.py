"""Optional x64 feature denoising. SCMETA_DENOISE=asm (default), c, or off."""
from collections import Counter
import ctypes as ct
from threading import Lock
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
        if dll.denoise_abi() != 1:
            return None
        dll.has_avx2.argtypes = ()
        dll.has_avx2.restype = ct.c_int
        dll.subtract_baseline.argtypes = (p, z, z, z, z, p, p)
        dll.subtract_baseline.restype = ct.c_int
        dll.measure_windows.argtypes = (p, z, z, z, p, p, p, p, z, p, p, p, p, p, p, ct.c_int)
        dll.measure_windows.restype = None
        if hasattr(dll, "sum_positive_windows"):
            dll.sum_positive_windows.argtypes = (p, z, p, z, p, p)
            dll.sum_positive_windows.restype = None
        return dll
    except (OSError, AttributeError):
        return None


_lib = _load()
_avx2 = bool(_lib and _lib.has_avx2())
_blocks = Counter()
_lock = Lock()


def _mode(backend):
    if backend == "native":
        return "asm" if _avx2 else "c"
    if backend == "python":
        return "off"
    if os.environ.get("SCMM_V12", "1").lower() in {"0", "false", "off"}:
        return "off"
    return os.environ.get("SCMETA_DENOISE", "asm").lower()


def _record(kind, count=1):
    with _lock:
        _blocks[kind] += count


def status(*, reset=False, backend="auto"):
    """Report actual block execution in this process, including partial fallbacks."""
    with _lock:
        counts = _blocks.copy()
        if reset:
            _blocks.clear()
    c, asm = counts.pop("c", 0), counts.pop("asm", 0)
    mode = _mode(backend)
    return dict(available=_lib is not None, mode=mode, avx2=_avx2,
                enabled=_lib is not None and mode in ("c", "asm"),
                native_blocks=c + asm, c_blocks=c, asm_blocks=asm,
                fallback_blocks=sum(counts.values()), fallback_reasons=dict(counts))


def _ptr(a):
    return None if a is None else a.ctypes.data


def prepare(x, mask, ranges, counts, baseline_width, noise_width, block_size, default_filter, *, backend="auto"):
    mode = _mode(backend)
    nblocks = (x.shape[1] + block_size - 1) // block_size
    if mode not in ("c", "asm"):
        return _record("disabled", nblocks)
    if _lib is None:
        if backend == "native" and sys.platform == "win32":
            raise RuntimeError("The native denoising library is unavailable. Close SCMeTA and run setup_scmm.cmd, "
                               "or extract the complete updated portable package.")
        return _record("dll_unavailable", nblocks)
    if not default_filter:
        return _record("custom_filter", nblocks)
    if x.dtype != np.float32:
        return _record("dtype", nblocks)
    if (type(mask) is not np.ndarray or mask.dtype != np.bool_
            or mask.shape != (x.shape[0],) or counts.shape != (x.shape[0], 1)):
        return _record("mask", nblocks)
    if (not isinstance(baseline_width, (int, np.integer))
            or not 3 <= baseline_width <= min(255, x.shape[0]) or not baseline_width % 2
            or not isinstance(noise_width, (int, np.integer)) or not 2 <= noise_width <= 255):
        return _record("width", nblocks)
    bounds = np.ascontiguousarray(ranges, dtype=np.int64).reshape(-1, 2)
    if (np.any(bounds[:, 0] > bounds[:, 1]) or np.any(bounds[1:, 0] <= bounds[:-1, 1])
            or len(bounds) and (bounds[0, 0] < 0 or bounds[-1, 1] >= len(x))):
        return _record("ranges", nblocks)
    return _Plan(bounds, np.require(mask, requirements=["C", "A"]),
                 np.require(counts, dtype=np.float64, requirements=["C", "A"]),
                 int(baseline_width), int(noise_width), mode == "asm" and _avx2)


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
        if not ok:
            return _record("unsupported_values")
        return res, baseline

    def measure(self, res, fallback, diagnostics, apex_frames):
        rows, cols = res.shape
        shape = len(self.bounds), cols
        fallback = np.require(fallback, dtype=np.float64, requirements=["C", "A"])
        if fallback.shape != (cols,) or not np.isfinite(fallback).all():
            return _record("nonfinite_fallback")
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
        _record("asm" if self.use_asm and cols >= 4 else "c")
        return intensity, snr, apex, noise

    def sum_positive(self, res, intensity):
        # Older ABI 1 libraries only implement peak heights.
        if not hasattr(_lib, "sum_positive_windows"):
            return False
        totals = np.empty(res.shape[1], np.float64)
        _lib.sum_positive_windows(_ptr(res), res.shape[1], _ptr(self.bounds), len(self.bounds),
                                  _ptr(intensity), _ptr(totals))
        return True
