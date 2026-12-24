"""End-to-end reduction invariants, including the persisted H5AD and a fresh worker."""
import json
import sys

import anndata as ad
import numpy as np
import pytest
from scipy import sparse
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from scMM.analysis.embedding_cache import CacheError, save_cache, make_entry
from scMM.analysis.reduction import ReductionSession
from scMM.plot.engine import PlotEngine

TS = dict(perplexity=13., init="pca", learning_rate=200., early_exaggeration=12.,
          max_iter=300, metric="euclidean")
LLE = dict(n_neighbors=7, lle_method="standard", eigen_solver="dense")


def sample():
    a = ad.AnnData(np.random.default_rng(58).normal(size=(123, 11)))
    a.obs["cell_keep_test"] = np.arange(a.n_obs) % 8 != 2
    a.var["feature_keep_test"] = np.arange(a.n_vars) != 4
    a.uns["active_layer"] = "raw"
    return a


def native_windows():
    if sys.platform != "win32":
        pytest.skip("Windows DLL")
    from numpy._core._multiarray_umath import __cpu_features__ as f
    if not f["AVX2"] or not f["FMA3"]:
        pytest.skip("requires AVX2 and FMA3")
    import sklearn
    if sklearn.__version__ != "1.9.1":
        pytest.skip("requires V12 scikit-learn")


def test_ordered_kernel_matches_single_sklearn():
    native_windows()
    from scMM.analysis.tsne_ordered import run_ordered_tsne
    x = np.random.default_rng(52).normal(size=(267, 23))
    with threadpool_limits(limits=1):
        expected = TSNE(**TS, random_state=42).fit_transform(x)
        for threads in [1, 4]:
            y = run_ordered_tsne(x, random_state=42, threads=threads, **TS)
            assert y.tobytes() == expected.tobytes()


@pytest.mark.parametrize("fmt", [sparse.csr_matrix, sparse.csc_matrix])
def test_sparse_mask_order(fmt):
    a = sample()
    expected = PlotEngine(a)._get_X()
    a.X = fmt(a.X)
    np.testing.assert_array_equal(PlotEngine(a)._get_X(), expected)


def test_fresh_worker_refit_ignores_cache():
    native_windows()
    a = sample()
    s = ReductionSession(a)
    try:
        res = s.run("tsne", params=TS, threads=1)
        assert not res.info["knn_hit"]
        assert res.entry.environment["native_sha256"]["_tsne_ordered.dll"]
        assert s.run("tsne", params=TS, threads=4).info["kernel"] == "cache"
        assert s.run("tsne", params=dict(TS, learning_rate=220.), threads=2).info["knn_hit"]
        s.close()
        y = s.run("tsne", params=TS, threads=4, payload=save_cache(res.entry))
        assert y.info["verified"] and not y.info["knn_hit"]
        assert y.entry.coordinates.tobytes() == res.entry.coordinates.tobytes()
        assert json.loads(a.uns["X_tsne_reproducibility"])["verified"]
        with pytest.raises(ValueError, match="random_state"):
            s.run("tsne", params=TS, random_state=1, payload=save_cache(res.entry))
    finally:
        s.close()


def test_legacy_filter_h5ad_and_replay(tmp_path):
    a = sample()
    s = ReductionSession(a)
    fit = s.run("lle", mode="legacy", params=LLE)
    active = a.obs["cell_keep_test"].to_numpy()
    assert np.isnan(a.obsm["X_lle"][~active]).all()
    dest = tmp_path / "filtered.h5ad"
    a.write_h5ad(dest)
    other = ad.read_h5ad(dest)
    assert json.loads(other.uns["X_lle_reproducibility"])["method"] == "lle"
    snap = save_cache(fit.entry)
    other.obsm.clear()
    result = ReductionSession(other).run("lle", mode="replay", payload=snap)
    assert result.info["kernel"] == "replay"
    assert other.obsm["X_lle"].tobytes() == a.obsm["X_lle"].tobytes()
    with pytest.raises(ValueError, match="降维方法"):
        s.run("tsne", mode="replay", payload=snap)


@pytest.mark.parametrize("change", ["value", "row", "col", "filter", "layer"])
def test_mismatch_cannot_overwrite(change):
    a = sample()
    s = ReductionSession(a)
    snap = save_cache(s.run("lle", mode="legacy", params=LLE).entry)
    if change == "value":
        a.X[0,0] += 1.e-10
    elif change == "row":
        a.obs_names = a.obs_names[::-1]
    elif change == "col":
        a.var_names = a.var_names[::-1]
    elif change == "filter":
        a.obs["cell_keep_test"] = True
    else:
        a.uns["active_layer"] = "other"
    before = a.obsm["X_lle"].tobytes()
    with pytest.raises(CacheError, match="不匹配"):
        s.run("lle", mode="replay", payload=snap)
    assert before == a.obsm["X_lle"].tobytes()


def test_bad_refit_and_concurrent_edit_do_not_publish():
    a = sample()
    s = ReductionSession(a)
    model = s.run("lle", mode="legacy", params=LLE).entry
    before = a.obsm["X_lle"].tobytes()
    altered = model.coordinates.copy()
    altered[0,1] += .5
    bad = make_entry(model.data_digest, "lle", model.params, altered)
    s.cache.clear()
    with pytest.raises(ValueError, match="未覆盖"):
        s.run("lle", mode="legacy", params=LLE, payload=save_cache(bad))
    assert a.obsm["X_lle"].tobytes() == before and len(s.cache)==0
    def invalidate(progress, _):
        if progress > .9:
            a.X[0,0] += .1
    with pytest.raises(ValueError, match="发生变化"):
        s.run("lle", mode="legacy", params=LLE, random_state=99, progress=invalidate)
    assert a.obsm["X_lle"].tobytes() == before and len(s.cache)==0

def test_saved_result_follows_data_without_a_second_fit(tmp_path,monkeypatch):
    a = sample()
    s = ReductionSession(a)
    old = s.run("lle",mode="legacy",params=LLE)
    out = tmp_path / "result.h5ad"
    a.write_h5ad(out)
    b = ad.read_h5ad(out)
    t = ReductionSession(b)
    def no_fit(*args,**kwargs):
        raise AssertionError("existing verified embedding should not start a worker")
    monkeypatch.setattr(t, "_worker", no_fit)
    res = t.run("lle", mode="ordered", params=LLE, respect_saved=True)
    assert res.info["kernel"]=="saved"
    assert res.entry.coordinates.tobytes()==old.entry.coordinates.tobytes()
    assert b.uns["X_lle_reproducibility"]==a.uns["X_lle_reproducibility"]
    b.obsm["X_lle"][1,0] += .25
    with pytest.raises(ValueError,match="复现记录"):
        t.run("lle",mode="ordered",params=LLE,respect_saved=True)


def test_saved_changes_need_refit():
    a = sample()
    s = ReductionSession(a)
    opts = dict(mode="legacy", params=LLE, respect_saved=True)
    assert s.run("lle",**opts).info["kernel"]=="legacy"
    assert s.run("lle",**opts).info["kernel"]=="saved"
    assert s.run("lle",**opts,random_state=11).info["kernel"]=="legacy"
    a.X[0,0] += 1.e-8
    assert s.run("lle",**opts,random_state=11).info["kernel"]=="legacy"
    a.var["feature_keep_test"] = True
    assert s.run("lle",**opts,random_state=11).info["kernel"]=="legacy"

