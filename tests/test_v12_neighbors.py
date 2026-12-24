"""Deterministic neighbor ordering, edge cases and optional device parity."""
import os
import sys

import numpy as np
import pytest
from scipy.sparse import isspmatrix_csr
from sklearn.neighbors import NearestNeighbors

from scMM.analysis import tsne_neighbors as nn


def _brute(x, k):
    """Order every pair after independent, fixed four-lane direct subtraction."""
    x = np.asarray(x, dtype=np.float64)
    n, d = x.shape
    squares = np.zeros((n, n, 4), dtype=np.float64)
    stop = d - d % 4
    for col in range(0, stop, 4):
        delta = x[:, None, col:col+4] - x[None, :, col:col+4]
        squares += delta * delta
    distance = ((squares[..., 0] + squares[..., 1]) + (squares[..., 2] + squares[..., 3]))
    for col in range(stop, d):
        delta = x[:, None, col] - x[None, :, col]
        distance += delta * delta
    np.fill_diagonal(distance, np.inf)
    index = np.argsort(distance, kind="stable")[:, :k]
    return index, np.sqrt(np.take_along_axis(distance, index, axis=1))


def _check(graph, expected):
    index, distances = expected
    n, k = index.shape
    assert isspmatrix_csr(graph) and graph.shape == (n, n)
    assert graph.data.dtype == np.float64 and graph.nnz == n*k
    np.testing.assert_array_equal(graph.indptr, np.arange(n+1)*k)
    np.testing.assert_array_equal(graph.indices, index.ravel())
    np.testing.assert_array_equal(graph.data, distances.ravel())


@pytest.mark.parametrize("d,k", [(1, 1), (2, 2), (3, 7), (4, 4), (5, 13), (16, 32), (395, 91)])
def test_thread_independent_against_direct_brute_force(d, k):
    x = np.random.default_rng(d).normal(size=(131, 2*d))[:, ::2]
    x.flags.writeable = False
    target = _brute(x, k)
    for threads in (1, 4):
        _check(nn.exact_neighbors(x, k, threads=threads), target)


def test_ties_at_cutoff_zero_pairs_and_no_self():
    x = np.array([[1., 0.], [1., 0.], [0., 1.], [0., -1.], [-1., 0.], [0., 0.], [1., 0.]])
    for k in (1, 2, 3, 6):
        _check(nn.exact_neighbors(x, k, threads=2), _brute(x, k))


def test_catastrophic_cancellation_and_portable_cpu(monkeypatch):
    # Norm expansion loses the small separations here. Boundary candidates
    # must survive screening, then be re-ranked by their direct differences.
    x = 1.e12 + np.random.default_rng(8).integers(0, 6, size=(93, 11)) * 0.001
    target = _brute(x, 8)
    _check(nn.exact_neighbors(x, 8), target)
    monkeypatch.setattr(nn, "_native", lambda: None)
    _check(nn.exact_neighbors(x, 8), target)


def test_sklearn_shape_and_no_cuda_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "scMM.analysis._tsne_cuda", None)
    x = np.random.default_rng(7).normal(size=(228, 13))
    actual = nn.exact_neighbors(x, 13)
    baseline = NearestNeighbors(n_neighbors=13).fit(x).kneighbors_graph(mode="distance")
    np.testing.assert_array_equal(actual.indptr, baseline.indptr)
    np.testing.assert_array_equal(actual.indices, baseline.indices)
    np.testing.assert_allclose(actual.data, baseline.data, rtol=1e-12)


@pytest.mark.parametrize("kwargs", [{"k": 0}, {"k": 4}, {"k": 1, "threads": -2}, {"k": 2, "backend": "auto"}])
def test_invalid_request(kwargs):
    with pytest.raises(ValueError):
        nn.exact_neighbors(np.ones((4, 5)), **kwargs)


def test_nonfinite_values_rejected():
    with pytest.raises(ValueError):
        nn.exact_neighbors([[1., np.nan], [1., 2.]], 1)


def test_explicit_cuda_failure_does_not_silently_change_backend(monkeypatch):
    from scMM.analysis import _tsne_cuda

    def fail(_):
        raise RuntimeError("测试设备不可用")

    monkeypatch.setattr(_tsne_cuda, "cuda_dots", fail)
    with pytest.raises(RuntimeError, match="设备不可用"):
        nn.exact_neighbors(np.ones((3, 3)), 1, backend="cuda")


@pytest.mark.skipif(os.getenv("SCMETA_TEST_CUDA") != "1", reason="requires explicit NVIDIA driver test")
def test_cuda_device_parity_with_partial_blocks():
    x = np.random.default_rng(42).normal(size=(531, 27))
    x[101:109] = x[0]
    x.flags.writeable = False
    target = _brute(x, 21)
    _check(nn.exact_neighbors(x, 21, backend="cuda", threads=4), target)
    _check(nn.exact_neighbors(x, 21, backend="cpu", threads=3), target)
