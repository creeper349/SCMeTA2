"""Regression tests for paired, independent and cell-level population comparisons."""
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse, stats

from scMM.population_stats import population_tests


def _make(x, labels, *, storage=np.asarray, raw=True):
    x = np.asarray(x, dtype=np.float64)
    names = [f"f{i}" for i in range(x.shape[1])]
    data = AnnData(
        X=np.full_like(x, 500) if raw else storage(x),
        obs=pd.DataFrame({"source_file": labels}, index=[f"c{i}" for i in range(len(x))]),
        var=pd.DataFrame({"mz": np.arange(x.shape[1])[::-1] + 500.1}, index=names),
    )
    if raw:
        data.layers["raw"] = storage(x)
    return data


def _bh(values):
    # Independent definition, with the minimum taken over ranks at least as large.
    order = np.argsort(values)
    scaled = np.asarray(values)[order] * len(order) / np.arange(1, len(order) + 1)
    return np.minimum(1, np.minimum.accumulate(scaled[::-1])[::-1])[np.argsort(order)]


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_paired_shared_units_weighting_missing_and_pseudocount(storage):
    x = [[1, 0, 0, 2, 1], [5, 0, 0, 2, 1], [7, 0, 0, 2, 1], [300, 50, 1, 3, 8],
         [1, 1, 0, 0, 1], [2, 1, 0, 0, 1], [100, 100, 100, 100, 100], [20, 90, 1, 1, 1]]
    data = _make(x, ["a", "a", "b", "only_a", "a", "b", None, "  "], storage=storage)
    a, b = [2, 0, 0, 1, 3, 6], [4, 5, 7]
    table = population_tests(data, [a, b])
    assert table.attrs["skipped"] == []
    assert table["feature_id"].tolist() == data.var_names.tolist()
    np.testing.assert_array_equal(table["mz"], data.var.mz)
    np.testing.assert_array_equal(table["feature_index"], np.arange(5))
    assert (table["n_a"] == 2).all() and (table["n_b"] == 2).all()
    np.testing.assert_array_equal(table["mean_a"], [5, 0, 0, 2, 1])
    np.testing.assert_array_equal(table["mean_b"], [1.5, 1, 0, 0, 1])
    np.testing.assert_array_equal(table["pseudocount"], [0, .5, 0, .5, 0])
    np.testing.assert_allclose(table["log2fc"], [np.log2(5/1.5), -1, 0, 2, 0])
    np.testing.assert_array_equal(table["p_value"], [.5, .5, 1, .5, 1])
    reverse = population_tests(data, [a, b], pairs=[(1, 0)])
    np.testing.assert_array_equal(reverse.log2fc, -table.log2fc)
    np.testing.assert_array_equal(reverse.p_value, table.p_value)
    np.testing.assert_array_equal(reverse.fdr, table.fdr_global)


@pytest.mark.parametrize("n", [3, 13, 14, 21, 50, 51])
def test_signed_rank_scalar_reference_tied_and_untied(n):
    rng = np.random.default_rng(n)
    x = rng.integers(0, 6, size=(2 * n, 5)).astype(float)
    x[:, 0] = 7
    x[:, 1] = 0
    x[:, 2] = rng.random(2 * n)
    x[:n, 3] = x[n:, 3] + 1
    x[0, 4] = x[n, 4]
    data = _make(x, list(range(n)) * 2)
    table = population_tests(data, [np.arange(n), np.arange(n, 2 * n)])
    expected = [stats.wilcoxon(d, zero_method="wilcox", correction=False, alternative="two-sided").pvalue
                if np.any(d) else 1. for d in (x[:n] - x[n:]).T]
    np.testing.assert_allclose(table.p_value, expected, rtol=1e-13)
    np.testing.assert_allclose(table.fdr, _bh(expected), rtol=1e-13)


@pytest.mark.parametrize("method", ["cell", "unpaired"])
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_matrix])
def test_independent_scalar_reference_all_pairs_bh_and_normalization(method, normalize, storage):
    rng = np.random.default_rng(85)
    x = rng.random((15, 8))
    x[:, 1] = np.arange(15) % 3
    x[::2, 2] = 0
    x[:, 3] = 0
    x[0] = 0
    data = _make(x, list(range(len(x))), raw=False, storage=storage)
    groups = [np.arange(4), np.arange(4, 9), np.arange(9, 15)]
    if normalize:
        sums = x.sum(axis=1, keepdims=True)
        x = np.divide(x, sums, where=sums > 0, out=np.zeros_like(x)) * 1e6
    table = population_tests(data, groups, method=method, normalize=normalize)
    assert len(table) == 24
    for (i, j), pair in table.groupby(["a", "b"]):
        a, b = x[groups[i]], x[groups[j]]
        expected = [stats.mannwhitneyu(x1, x2, alternative="two-sided").pvalue for x1, x2 in zip(a.T, b.T)]
        np.testing.assert_allclose(pair.mean_a, a.mean(axis=0))
        np.testing.assert_allclose(pair.mean_b, b.mean(axis=0))
        np.testing.assert_allclose(pair.p_value, expected)
        np.testing.assert_allclose(pair.fdr, _bh(expected))
    np.testing.assert_allclose(table.fdr_global, _bh(table.p_value))
    assert (table.fdr_global != table.fdr).any()


def test_unpaired_averages_cells_within_independent_units_before_test():
    data = _make([[3], [5], [9], [2], [7], [8]], ["x", "x", "y", "u", "v", "v"])
    groups = [[0, 1, 2], [3, 4, 5]]
    table = population_tests(data, groups, method="unpaired")
    assert table.n_a.iloc[0] == table.n_b.iloc[0] == 2
    assert table.mean_a.iloc[0] == (4+9)/2
    assert table.mean_b.iloc[0] == (2+7.5)/2
    assert table.p_value.iloc[0] == stats.mannwhitneyu([4,9], [2,7.5]).pvalue


def test_skipped_pairs_do_not_enter_global_bh():
    data = _make(np.arange(8)[:, None], ["a", "b", "a", "b", "c", "d", "x", "z"])
    groups = [[0, 1], [2, 3], [0, 4], [4, 5]]
    table = population_tests(data, groups, pairs=[(0, 1), (0, 2), (0, 3)])
    assert list(zip(table.a, table.b)) == [(0, 1)]
    assert table.fdr.iloc[0] == table.fdr_global.iloc[0]
    skipped = table.attrs["skipped"]
    assert [(s["a"], s["b"]) for s in skipped] == [(0, 2), (0, 3)]
    assert "重叠" in skipped[0]["reason"]
    assert "配对" in skipped[1]["reason"]
    with pytest.raises(ValueError, match="共享样本"):
        population_tests(data, groups, pairs=[(0, 1)], method="unpaired")
    with pytest.raises(ValueError, match="重叠"):
        population_tests(data, groups, pairs=[(0, 2)], method="cell")


@pytest.mark.parametrize("pairs", [[], [0, 1], [[0]], [(1,1)], [(0,1), (1,0)], [(0,2)], [(-1,0)], [(True,0)]])
def test_invalid_pairs(pairs):
    data = _make(np.arange(4)[:, None], ["a", "b", "a", "b"])
    with pytest.raises(ValueError):
        population_tests(data, [[0, 1], [2, 3]], pairs=pairs)


def test_invalid_inputs_and_single_unit():
    data = _make(np.arange(4)[:, None], ["a", "a", "a", "a"])
    groups = [[0, 1], [2, 3]]
    for kwargs in ({}, {"unit": "unknown"}, {"normalize": 1}, {"method": "wrong"}):
        with pytest.raises(ValueError):
            population_tests(data, groups, **kwargs)
    for invalid in ([[1], [2, 3]], [[0, 1]], [[], [2, 3]], [[0, 4], [2, 3]], [[0.1, 1], [2, 3]]):
        with pytest.raises(ValueError):
            population_tests(data, invalid, method="cell")
    data.layers["raw"][1, 0] = np.nan
    with pytest.raises(ValueError, match="缺失"):
        population_tests(data, groups, method="cell")

def test_unmatched_rows_are_never_used_and_group_cache_respects_each_pair():
    data = _make([[2], [3], [4], [np.nan], [6], [7], [8], [9]], ["a","b","c","z","a","b","b","c"])
    groups = [[0, 1, 2, 3], [4, 5], [6, 7]]
    result = population_tests(data, groups)
    np.testing.assert_array_equal(result.mean_a, [2.5, 3.5])
    np.testing.assert_array_equal(result.mean_b, [6.5, 8.5])
    assert len(result.attrs["skipped"]) == 1


@pytest.mark.parametrize("method", ["paired", "cell"])
def test_wide_normalized_sparse_inputs_do_not_modify_source(method):
    rng = np.random.default_rng(33)
    x = rng.integers(0, 8, (8, 600)).astype(float)
    x[0] = 0
    data = _make(x, list(range(4)) * 2, storage=sparse.csr_matrix)
    table = population_tests(data, [np.arange(4), np.arange(4, 8)], normalize=True, method=method)
    np.testing.assert_array_equal(data.layers["raw"].toarray(), x)
    assert np.isfinite(table.p_value).all()
    assert len(table) == 600
    totals = x.sum(axis=1, keepdims=True)
    normalized = np.divide(x, totals, where=totals>0, out=np.zeros_like(x)) * 1e6
    np.testing.assert_allclose(table.mean_a, normalized[:4].mean(axis=0))
    np.testing.assert_allclose(table.mean_b, normalized[4:].mean(axis=0))

