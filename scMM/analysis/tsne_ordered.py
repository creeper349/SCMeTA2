"""2-D, ordered Barnes-Hut with a bounded private pool. Keeps sklearn's optimizer."""
from __future__ import annotations

import ctypes as C
from functools import lru_cache
from pathlib import Path
from types import FunctionType

import numpy as np


@lru_cache(maxsize=1)
def _library():
    import sklearn
    if sklearn.__version__ != "1.9.1":
        raise RuntimeError("原生 t-SNE 需要本版本指定的 scikit-learn 1.9.1。")
    from sklearn.neighbors._quad_tree import CELL_DTYPE
    expected = np.dtype([("parent","<i8"),("children","<i8",(8,)),("cell_id","<i8"),
        ("point_index","<i8"),("is_leaf","<i4"),("squared_max_width","<f4"),
        ("depth","<i8"),("cumulative_size","<i8"),("center","<f4",(3,)),
        ("barycenter","<f4",(3,)),("min_bounds","<f4",(3,)),("max_bounds","<f4",(3,))])
    if CELL_DTYPE != expected or expected.itemsize != 160:
        raise RuntimeError("不支持本机的四叉树数据布局。")
    lib = C.CDLL(str(Path(__file__).with_name("_tsne_ordered.dll")))
    p, i = C.c_void_p, C.c_int
    lib.sm_create.argtypes, lib.sm_create.restype = [i], p
    lib.sm_destroy.argtypes, lib.sm_destroy.restype = [p], None
    lib.sm_bh.argtypes = [p, i, p, p, i, p, p, p, p, C.c_float, p]
    lib.sm_bh.restype = i
    return lib


class Force:
    def __init__(self, threads):
        self.lib = _library()
        self.ctx = self.lib.sm_create(threads)
        if not self.ctx:
            raise RuntimeError("无法创建原生 t-SNE 计算线程。")
        self.step = 0
        self.probs = None

    def close(self):
        if self.ctx:
            self.lib.sm_destroy(self.ctx)
            self.ctx = None

    def __call__(self, params, P, degrees_of_freedom, n_samples, n_components, *, angle=.5,
                 verbose=False, compute_error=True, skip_num_points=0, num_threads=1):
        from sklearn.neighbors._quad_tree import _QuadTree
        if n_components != 2 or degrees_of_freedom != 1 or skip_num_points or not self.ctx:
            raise ValueError("原生加速仅适用于二维 Barnes-Hut t-SNE。")
        xy = np.ascontiguousarray(params, dtype=np.float32).reshape(n_samples, 2)
        if not np.isfinite(xy).all() or not (0 < n_samples < 2**30):
            raise ValueError("t-SNE 坐标异常。")
        # Refresh the values on each call; the optimizer scales P in place.
        if (self.probs is not P or self.source_ptr is not P.indptr
                or self.source_index is not P.indices):
            P.check_format(full_check=True)
            if P.shape != (n_samples,n_samples) or P.format != "csr":
                raise ValueError("t-SNE 近邻矩阵的格式不正确。")
            self.source_ptr, self.source_index = P.indptr, P.indices
            self.ptr = np.array(P.indptr,dtype=np.int64,copy=True)
            self.index = np.array(P.indices,dtype=np.int64,copy=True)
            self.ptr.flags.writeable = self.index.flags.writeable = False
            self.probs = P
        prob = np.ascontiguousarray(P.data,dtype=np.float32)
        if (P.shape != (n_samples,n_samples) or self.ptr.size != n_samples + 1
                or int(self.ptr[-1]) != prob.size or P.nnz != prob.size or self.index.size != prob.size):
            raise ValueError("近邻索引与概率数组长度不一致。")
        tree = _QuadTree(2,0)
        tree.build_tree(xy)
        cells = tree.__getstate__()["cells"]
        grad = np.empty_like(xy)
        err = C.c_float(np.nan)
        status = self.lib.sm_bh(self.ctx,n_samples,xy.ctypes.data,cells.ctypes.data,len(cells),
                                self.ptr.ctypes.data,self.index.ctypes.data,prob.ctypes.data,
                                grad.ctypes.data,angle,C.byref(err) if compute_error else None)
        if status:
            raise RuntimeError(f"t-SNE 原生计算失败（{status}），已停止以免产生不完整的坐标。")
        self.step += 1
        grad *= 4.
        return err.value, grad.ravel()


def _bind(fn, **overrides):
    """Give this one fit private call targets without monkey-patching any module."""
    if not set(overrides) <= set(fn.__code__.co_names):
        raise RuntimeError("scikit-learn 内部接口发生变化，无法启用该加速器。")
    result = FunctionType(fn.__code__, {**fn.__globals__, **overrides}, fn.__name__,
                          fn.__defaults__, fn.__closure__)
    result.__kwdefaults__ = fn.__kwdefaults__
    return result


def run_ordered_tsne(X, *, threads=8, neighbor_graph=None, progress=None, **params):
    from sklearn.manifold import TSNE
    model = TSNE(**params)
    if model.n_components != 2 or model.method != "barnes_hut":
        raise ValueError("多核版仅支持二维 Barnes-Hut t-SNE。")
    force = Force(int(threads))
    try:
        def objective(*args, **kwargs):
            y = force(*args, **kwargs)
            if progress and force.step % 50 == 0:
                progress(.34+.57*force.step/model.max_iter, f"t-SNE · 迭代 {force.step} / {model.max_iter}")
            return y
        model._tsne = _bind(TSNE._tsne, _kl_divergence_bh=objective).__get__(model)
        if neighbor_graph is not None:
            if model.metric != "euclidean":
                raise ValueError("自定义近邻图需要欧氏距离。")
            class Neighbors:
                def __init__(self, *, n_neighbors, **kwargs):
                    self.k = n_neighbors
                def fit(self, data):
                    self.X = data
                    return self
                def kneighbors_graph(self, *, mode):
                    if mode != "distance":
                        raise ValueError("需要距离图。")
                    return neighbor_graph(self.X, self.k)
            model._fit = _bind(TSNE._fit, NearestNeighbors=Neighbors).__get__(model)
        return model.fit_transform(X)
    finally:
        force.close()

