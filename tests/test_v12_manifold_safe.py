"""Small exact comparisons only. The 19k example is used for arithmetic, never fitted."""
from functools import partial
import os

import numpy as np
import pytest
from sklearn.decomposition import KernelPCA
from sklearn.manifold import Isomap, LocallyLinearEmbedding, _isomap

from scMM.analysis import manifold_safe as safe


def _run(x, method, **params):
    return safe.run_manifold(x, method, n_components=2, random_state=42, threads=1,
                             n_neighbors=12, **params)


@pytest.mark.parametrize("n,metric,path", [
    (64, "euclidean", "auto"), (64, "cosine", "D"),
    (64, "manhattan", "FW"), (240, "euclidean", "auto"),
])
def test_isomap_matches_installed_solver_with_the_same_arpack_seed(monkeypatch, n, metric, path):
    x = np.random.default_rng(4).normal(size=(n, 8))
    original = x.copy()
    # The original Isomap does not expose a random_state argument. Pass the
    # same ARPACK initial vector to the reference without changing global RNG.
    with monkeypatch.context() as patch:
        patch.setattr(_isomap, "KernelPCA", partial(KernelPCA, random_state=42))
        reference = Isomap(n_neighbors=12, metric=metric, path_method=path).fit_transform(x)
    actual = _run(x, "isomap", metric=metric, path_method=path)
    np.testing.assert_array_equal(actual, reference)
    np.testing.assert_array_equal(actual, _run(x, "isomap", metric=metric, path_method=path))
    np.testing.assert_array_equal(x, original)


def test_nonconnected_graph_uses_the_same_bridges():
    x = np.random.default_rng(48).normal(size=(90, 6))
    x[:45] += 100
    with pytest.warns(UserWarning, match="connected components"):
        reference = Isomap(n_neighbors=12).fit_transform(x)
    with pytest.warns(UserWarning, match="连通分量"):
        result = _run(x, "isomap")
    np.testing.assert_array_equal(result, reference)


def test_components_are_budgeted_before_adding_edges(monkeypatch):
    x = np.repeat(np.arange(20, dtype=float)[:, None], 2, axis=0)
    estimates = []

    def check(estimate, method):
        estimates.append(estimate)
        if len(estimates) > 1:
            raise MemoryError("budget after bridging")

    monkeypatch.setattr(safe, "_check_memory", check)
    with pytest.raises(MemoryError, match="after bridging"):
        safe.run_manifold(x, "isomap", n_neighbors=1, n_components=1, random_state=42, threads=1)
    assert len(estimates) == 2 and estimates[1] > estimates[0]


def test_isomap_reuses_the_distance_matrix_in_kernel_pca(monkeypatch):
    from scipy.sparse import csgraph

    original_path = csgraph.shortest_path
    original_fit = KernelPCA.fit_transform
    seen = {}

    def capture_path(*args, **kwargs):
        result = original_path(*args, **kwargs)
        seen["distance"] = result
        return result

    def capture_fit(self, x, *args, **kwargs):
        assert x is seen["distance"] and self.copy_X is False and self.random_state == 42
        embedding = original_fit(self, x, *args, **kwargs)
        assert np.shares_memory(x, self.X_fit_)
        seen["verified"] = True
        return embedding

    monkeypatch.setattr(csgraph, "shortest_path", capture_path)
    monkeypatch.setattr(KernelPCA, "fit_transform", capture_fit)
    _run(np.random.default_rng(32).normal(size=(60, 5)), "isomap")
    assert seen["verified"]


@pytest.mark.parametrize("n,variant", [(64, "standard"), (64, "modified"), (64, "hessian"),
                                        (64, "ltsa"), (240, "standard")])
def test_lle_variant_matches_original_and_preserves_input(n, variant):
    x = np.random.default_rng(4).normal(size=(n, 8))
    x.flags.writeable = False
    reference = LocallyLinearEmbedding(n_neighbors=12, method=variant, random_state=42).fit_transform(x)
    actual = _run(x, "lle", lle_method=variant)
    np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("method", ["lle", "isomap"])
def test_budget_prevents_the_fit_before_allocating(monkeypatch, method):
    monkeypatch.setattr(safe, "_available_memory", lambda: 32 * 1024**2)
    with pytest.raises(MemoryError, match="估算需.*可用.*预算"):
        _run(np.ones((70, 12)), method)
    n = 19658
    estimate = safe.memory_estimate(n, method, n_features=395, n_neighbors=15)
    assert isinstance(estimate, int) and estimate > n * n * 8
    assert estimate < safe.memory_estimate(n, method, n_features=395, eigen_solver="dense")
    if method == "isomap":
        assert estimate < n * n * 16


def test_no_thread_environment_or_global_numpy_rng_changes():
    x = np.random.default_rng(4).normal(size=(224, 7))
    settings = ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
    before = [os.getenv(k) for k in settings]
    old = np.random.get_state()
    for method in ("isomap", "lle"):
        safe.run_manifold(x, method, n_components=2, random_state=71, threads=2)
    now = np.random.get_state()
    np.testing.assert_array_equal(now[1], old[1])
    assert now[0] == old[0] and now[2:] == old[2:]
    assert [os.getenv(k) for k in settings] == before
