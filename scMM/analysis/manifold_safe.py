"""Memory-guarded manifold fits for the numerical worker.

Keep neighbour definitions, graph paths and spectral solvers unchanged. Only
the embedding is returned, so Isomap need not retain distances for transform().
"""
from __future__ import annotations

import os
from pathlib import Path
import warnings

import numpy as np


_MIB = 1024**2


def _available_memory():
    """Use free physical memory and the remaining commit/container budget."""
    if os.name == "nt":
        import ctypes as ct

        state = (ct.c_uint64 * 8)()
        state[0] = ct.sizeof(state)
        if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(state)):
            return min(state[2], state[4])
        return None
    limits = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
        base = Path("/sys/fs/cgroup")
        maximum = int((base / "memory.max").read_text())
        limits.append(max(0, maximum - int((base / "memory.current").read_text())))
    except (OSError, ValueError):
        pass
    if not limits:
        try:
            limits.append(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError, AttributeError):
            return None
    return min(limits)


def _neighbors(n, method, params):
    k = max(1, int(params.get("n_neighbors", 15)))
    if method == "lle":
        k = max(k, int(params.get("n_components", 2)) + 1)
    return min(k, n - 1)


def memory_estimate(n, method, **params):
    """Conservative working bytes for a fit. Sparse LU fill is data-dependent."""
    n = int(n)
    if n < 2 or method not in ("isomap", "lle"):
        raise ValueError("Isomap / LLE 需要至少两个参与拟合的细胞。")
    k = _neighbors(n, method, params)
    dims = int(params.get("n_components", 2))
    features = max(0, int(params.get("n_features", 0)))
    solver = params.get("eigen_solver", "auto")
    dense = solver == "dense" or (solver == "auto" and
                                  (n <= 200 or dims + int(method == "lle") >= 10))
    # Numeric input, neighbours, eigenvectors and library scratch space.
    common = 64 * _MIB + n * (8 * features + 64 * k + 32 * max(dims, 20))
    square = n * n * 8
    if method == "isomap":
        # Dijkstra and ARPACK use one full distance/Gram matrix. Dense LAPACK
        # and Floyd-Warshall may need additional full-size work arrays.
        copies = 3 if dense or params.get("path_method") == "FW" or 4 * k >= n else 1
        return common + copies * square
    # LLE may form up to k² nonzeros per row when multiplying sparse weights.
    # Reserve for sparse LU fill even though typical graphs cost much less.
    nz = min(n * n, n * (k + 1)**2)
    assembly = nz * (32 if params.get("lle_method", "standard") == "standard" else 112)
    return common + assembly + (3 if dense else 2) * square


def _check_memory(estimate, method):
    available = _available_memory()
    budget = available * 3 // 4 if available is not None else 512 * _MIB
    if estimate > budget:
        reason = ("无法检测可用内存" if available is None
                  else f"当前可用 {available / _MIB:.0f} MiB")
        raise MemoryError(f"{method.upper()} 估算需 {estimate / _MIB:.0f} MiB，{reason}，"
                          f"安全预算 {budget / _MIB:.0f} MiB。请释放内存或减少参与拟合的细胞数。")


def _isomap(X, *, n_components, n_neighbors, random_state, n_jobs, metric="minkowski",
            path_method="auto", eigen_solver="auto", neighbors_algorithm="auto",
            metric_params=None, p=2, tol=0., max_iter=None):
    from scipy.sparse.csgraph import connected_components, shortest_path
    from sklearn.decomposition import KernelPCA
    from sklearn.neighbors import NearestNeighbors, kneighbors_graph

    metric_options = dict(metric=metric, p=p, metric_params=metric_params, n_jobs=n_jobs)
    search = NearestNeighbors(n_neighbors=n_neighbors, algorithm=neighbors_algorithm,
                              **metric_options).fit(X)
    graph = kneighbors_graph(search, n_neighbors, mode="distance", **metric_options)
    count, labels = connected_components(graph)
    if count > 1:
        # Reuse the installed sklearn routine so component bridging and tie
        # handling are identical to its Isomap implementation.
        from sklearn.utils.graph import _fix_connected_components

        # Each pair of components adds two directed edges. A sparse input can
        # become dense at this step, before shortest_path selects its algorithm.
        n = len(X)
        after_bridging = graph.nnz + int(count) * (int(count) - 1)
        _check_memory(memory_estimate(
            n, "isomap", n_neighbors=(after_bridging + n - 1) // n,
            n_features=X.shape[1], n_components=n_components, eigen_solver=eigen_solver,
            path_method=path_method,
        ), "isomap")
        warnings.warn(f"Isomap 邻居图包含 {count} 个连通分量，将按最短距离补边。", stacklevel=2)
        graph = _fix_connected_components(
            X=X, graph=graph, n_connected_components=count, component_labels=labels,
            mode="distance", metric=search.effective_metric_, **search.effective_metric_params_)
    del search
    if graph.nnz > np.iinfo(np.int32).max:
        raise MemoryError("邻居图过大，无法使用 32 位稀疏索引。")
    graph.indices = graph.indices.astype(np.int32, copy=False)
    graph.indptr = graph.indptr.astype(np.int32, copy=False)
    gram = shortest_path(graph, directed=False, method=path_method)
    del graph
    # No second n-by-n allocation for distance**2 or KernelPCA's input copy.
    np.square(gram, out=gram)
    gram *= -.5
    model = KernelPCA(kernel="precomputed", copy_X=False, n_components=n_components,
                      eigen_solver=eigen_solver, tol=tol, max_iter=max_iter,
                      random_state=random_state, n_jobs=n_jobs)
    return model.fit_transform(gram)


def run_manifold(X, method, *, n_components, random_state, threads, **params):
    """Fit exactly the requested algorithm without changing process thread or RNG state."""
    X = np.asarray(X)
    if X.ndim != 2 or min(X.shape) < 1 or X.dtype.kind not in "iuf":
        raise ValueError("降维输入必须是非空二维数值矩阵。")
    n, features = X.shape
    dims = min(int(n_components), features, n - 1)
    if dims < 1:
        raise ValueError("至少需要两个细胞和一个输出维度。")
    options = dict(params, n_components=dims, n_features=features)
    estimate = memory_estimate(n, method, **options)
    _check_memory(estimate, method)
    k = _neighbors(n, method, options)
    params.update(n_neighbors=k, n_components=dims, n_jobs=max(1, int(threads)),
                  random_state=42 if random_state is None else int(random_state))
    matrix = np.asarray(X, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("降维输入包含非有限值。")
    if method == "isomap":
        return _isomap(matrix, **params)

    from sklearn.manifold import LocallyLinearEmbedding, locally_linear_embedding

    variant = params.pop("lle_method", "standard")
    if params.get("neighbors_algorithm", "auto") != "auto":
        return LocallyLinearEmbedding(method=variant, **params).fit_transform(matrix)
    # The functional API runs the same local solves / sparse alignment without
    # fitting and retaining an additional estimator-side neighbour index.
    params.pop("neighbors_algorithm", None)
    return locally_linear_embedding(matrix, method=variant, **params)[0]
