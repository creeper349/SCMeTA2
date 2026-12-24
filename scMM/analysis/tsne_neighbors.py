"""Deterministic Euclidean neighbors. CUDA is loaded only on explicit request."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
import operator
import os
from pathlib import Path
from threading import local

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits


@lru_cache(maxsize=1)
def _native():
    if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8:
        return None
    try:
        rank = ct.CDLL(str(Path(__file__).with_name("_tsne_neighbors.dll"))).rank_euclidean_v1
    except (OSError, AttributeError):
        return None
    ptr = ct.c_void_p
    rank.argtypes = [ptr] + [ct.c_int] * 5 + [ptr, ptr, ct.c_double, ptr, ptr]
    rank.restype = ct.c_int
    return rank


def _distances(x, row, columns):
    """Portable equivalent of the SSE2 kernel's four independent lanes."""
    d = x.shape[1]
    stop = d - d % 4
    diff = x[columns] - x[row]
    np.square(diff, out=diff)
    if stop:
        lanes = np.add.accumulate(diff[:, :stop].reshape(len(columns), -1, 4), axis=1)[:, -1, :]
        result = (lanes[:, 0] + lanes[:, 1]) + (lanes[:, 2] + lanes[:, 3])
    else:
        result = np.zeros(len(columns))
    for j in range(stop, d):
        result += diff[:, j]
    return result


def _rank(x, norm, k, offset, dots, margin, distance, index):
    native = _native()
    if native is not None:
        if not native(x.ctypes.data, *x.shape, k, offset, len(dots), norm.ctypes.data,
                      dots.ctypes.data, margin, distance.ctypes.data, index.ctypes.data):
            raise RuntimeError("精确近邻复核失败，请检查矩阵和原生计算模块。")
        return
    for row, dot in enumerate(dots, offset):
        scores = (norm[row] + norm) - 2. * dot
        scores[row] = np.inf
        cutoff = np.partition(scores, k - 1)[k - 1] + margin
        candidates = np.flatnonzero(scores <= cutoff)
        squared = _distances(x, row, candidates)
        ordered = np.lexsort((candidates, squared))[:k]
        distance[row] = np.sqrt(squared[ordered])
        index[row] = candidates[ordered]


def exact_neighbors(X, k, backend="cpu", threads=1):
    """Return a distance CSR with k nonself neighbors per row, stable on ties.

    Both backends screen by binary64 dot products. Final squared distances use
    the same CPU sum of squared differences, with original index as a tie break.
    The convention need not reproduce the last bits of sklearn's norm expansion.
    No CUDA probing, reduced precision or approximate neighbor search by default.
    """
    x = np.ascontiguousarray(X, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("近邻搜索要求二维矩阵，特征值必须是有限数值。")
    n, d = x.shape
    k, threads = operator.index(k), operator.index(threads)
    if not 0 < k < n or threads < 1 or max(d, n*k) >= 2**31:
        raise ValueError("近邻数必须大于 0 且小于行数，线程数必须为正，索引须在 32 位范围内。")
    if backend not in ("cpu", "cuda"):
        raise ValueError("近邻计算后端仅支持 cpu 或 cuda。")
    norm = np.einsum("ij,ij->i", x, x)
    bound = float(norm.max())
    if not bound < np.finfo(float).max / 16:
        raise ValueError("矩阵平方和过大，超出双精度距离筛选范围。")
    # With conventional IEEE binary64 dot products, sum(abs(x_i*y_i)) <=
    # max squared norm by Cauchy-Schwarz. A d-term product sum has relative
    # error factor gamma_d = d*u/(1-d*u), u=eps/2. Cover both norm errors,
    # dot, final arithmetic, direct distance and both sides of the kth cutoff,
    # with additional headroom for underflow and loss of a rounded comparison.
    fp = np.finfo(float)
    margin = 128. * (d + 8) * (fp.eps * bound + fp.tiny)
    distance = np.empty((n, k), dtype=np.float64)
    index = np.empty((n, k), dtype=np.int32)
    workers = min(n, threads, 32)
    # Reuse a bounded private workspace on each CPU thread. Smaller product
    # tiles keep the transposed input in cache for the next row group.
    chunk = min(128, max(1, (256 << 20) // (8 * n * workers)))
    scratch = local()

    def rank_block(first, dot):
        _rank(x, norm, k, first, dot, margin, distance, index)

    def cpu_block(first):
        query = x[first:first+chunk]
        if not hasattr(scratch, "dots"):
            scratch.dots = np.empty((min(chunk, n), n))
        dots = scratch.dots[:len(query)]
        for start in range(0, n, 384):
            section = slice(start, start+384)
            np.matmul(query, x[section].T, out=dots[:, section])
        rank_block(first, dots)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        if backend == "cpu":
            with threadpool_limits(limits=1, user_api="blas"):
                list(pool.map(cpu_block, range(0, n, chunk)))
        else:
            from ._tsne_cuda import cuda_dots
            for first, block in cuda_dots(x):
                step = (len(block) + workers - 1) // workers
                tasks = [pool.submit(rank_block, first + start, block[start:start+step])
                         for start in range(0, len(block), step)]
                for task in tasks:
                    task.result()
    ptr = np.arange(0, n*k + 1, k, dtype=np.int32)
    return csr_matrix((distance.ravel(), index.ravel(), ptr), shape=(n, n))
