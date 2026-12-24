"""Experimental, per-fit UMAP 0.6.1 compatibility-layout accelerator.

This module does not import Numba or UMAP at startup, mutate their modules,
or change normal UMAP fits. Use only via explicit opt-in. Fall back to the
standard implementation on NativeUMAPUnavailable.
"""
import ctypes
from functools import lru_cache
from importlib.metadata import version
from numbers import Integral
from pathlib import Path
import sys
from types import FunctionType, MethodType

import numpy as np


class NativeUMAPUnavailable(RuntimeError):
    """The native layout is not safe for this platform, version or fit."""


@lru_cache(maxsize=1)
def _kernel():
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise NativeUMAPUnavailable("原生 UMAP 仅支持 Windows x64。")
    if version("umap-learn") != "0.6.1":
        raise NativeUMAPUnavailable("原生 UMAP 需要 umap-learn 0.6.1。")
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as cpu
    except ImportError as exc:
        raise NativeUMAPUnavailable("无法确认 CPU 指令集。") from exc
    if not (cpu.get("AVX2") and cpu.get("FMA3")):
        raise NativeUMAPUnavailable("原生 UMAP 需要 AVX2 和 FMA3。")
    try:
        dll = ctypes.CDLL(str(Path(__file__).with_name("_umap_native.dll")))
        kernel = dll.scmm_umap_epoch_v1
    except (OSError, AttributeError) as exc:
        raise NativeUMAPUnavailable("无法加载 UMAP 布局加速库。") from exc
    kernel.argtypes = ([ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32] +
                       [ctypes.c_void_p] * 7 + [ctypes.c_double] * 4 + [ctypes.c_int32])
    kernel.restype = None

    # rdist has its own fastmath flags. Its second square is fused on the
    # supported CPU/Numba configuration. Reject a differently compiled kernel.
    from umap.layouts import rdist
    sample = np.array([0.8637439012527466, 2.9130992889404297], np.float32)
    fused = np.float32(float(sample[0] * sample[0]) + float(sample[1]) ** 2)
    if rdist(sample, np.zeros_like(sample)) != fused:
        raise NativeUMAPUnavailable("当前 Numba 距离计算的浮点舍入方式不匹配。")
    return kernel


def _with_binding(fn, name, replacement):
    """Rebind one global for one call tree. Leave imported function objects alone."""
    if not isinstance(fn, FunctionType) or name not in fn.__code__.co_names or name not in fn.__globals__:
        raise NativeUMAPUnavailable("当前 UMAP 调用接口不兼容。")
    namespace = fn.__globals__.copy()
    namespace[name] = replacement
    local = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
    local.__kwdefaults__ = fn.__kwdefaults__
    return local


def _validate(arrays, vertices):
    x, head, tail, period, neg_period, next_pos, next_neg, rng = arrays
    edges = len(head)
    if not 0 < vertices < 2**31 or not 0 < edges < 2**31:
        raise NativeUMAPUnavailable("UMAP 图大小超出原生布局支持范围。")
    layouts = [(np.float32, (vertices, 2)), (np.int32, (edges,)), (np.int32, (edges,)),
               *[(np.float64, (edges,))] * 4, (np.int64, (vertices, 3))]
    for arr, (dtype, shape) in zip(arrays, layouts):
        if not (isinstance(arr, np.ndarray) and arr.dtype == dtype and arr.shape == shape
                and arr.flags.c_contiguous and arr.flags.aligned and arr.flags.writeable):
            raise NativeUMAPUnavailable("UMAP 数组类型、布局或形状不兼容。")
    if min(head.min(), tail.min()) < 0 or max(head.max(), tail.max()) >= vertices:
        raise NativeUMAPUnavailable("UMAP 图含越界顶点。")
    if (not all(np.isfinite(a).all() for a in (x, period, neg_period, next_pos, next_neg))
            or period.min() < .99 or neg_period.min() < .19):
        raise NativeUMAPUnavailable("UMAP 初始化或采样周期不兼容。")


class _Epoch:
    def __init__(self, kernel):
        self.kernel = kernel
        self.arrays = None

    def __call__(self, state, x, y, head, tail, vertices, period, a, b, gamma, dim,
                 move_other, alpha, neg_period, next_neg, next_pos, n, densmap, *_):
        if x is not y or dim != 2 or not move_other or densmap:
            raise NativeUMAPUnavailable("仅支持二维欧氏兼容布局。")
        arrays = (x, head, tail, period, neg_period, next_pos, next_neg, state["rng_state_per_sample"])
        if self.arrays is None:
            _validate(arrays, vertices)
            self.arrays = arrays
            self.args = (x.ctypes.data, vertices, len(head), *(arr.ctypes.data for arr in arrays[1:]))
        elif any(u is not v for u, v in zip(arrays, self.arrays)):
            raise NativeUMAPUnavailable("UMAP 工作数组已更换。")
        self.kernel(*self.args, a, b, gamma, alpha, n)


def run_native_umap(X, **params):
    """Fit UMAP and return active-row coordinates using the opt-in native epoch only."""
    options = dict(n_components=2, n_neighbors=30, min_dist=0.3, metric="euclidean", random_state=42)
    if params.keys() - options.keys():
        raise NativeUMAPUnavailable("包含不支持的 UMAP 参数。")
    options.update(params)
    seed = options["random_state"]
    if (options["n_components"] != 2 or options["metric"] != "euclidean"
            or not isinstance(seed, Integral) or isinstance(seed, bool)):
        raise NativeUMAPUnavailable("原生 UMAP 仅支持固定整数种子的二维欧氏布局。")
    epoch = _Epoch(_kernel())
    from umap import layouts, umap_

    layout = _with_binding(layouts.optimize_layout_euclidean, "_run_euclidean_compatibility_epoch", epoch)
    embed = _with_binding(umap_.simplicial_set_embedding, "optimize_layout_euclidean", layout)
    fit = _with_binding(umap_.UMAP._fit_embed_data, "simplicial_set_embedding", embed)
    model = umap_.UMAP(**options, compatibility_layout=True, n_jobs=1)
    model._fit_embed_data = MethodType(fit, model)
    try:
        result = model.fit_transform(X)
    finally:
        del model._fit_embed_data
    if epoch.arrays is None:
        raise NativeUMAPUnavailable("未进入受支持的 UMAP 兼容布局。")
    return result

