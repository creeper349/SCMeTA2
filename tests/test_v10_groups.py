"""V10 multi-selection summaries retain original matrix coordinates and intensities."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import scMM.group_comparison as gc


def _data():
    matrix = np.array([[2, 4, 0], [5, 0, 6], [0, 0, 0], [2, 8, 1], [20, 4, 1]], dtype=float)
    return SimpleNamespace(
        X=np.full_like(matrix, 999),
        layers={"raw": matrix},
        var=pd.DataFrame({"mz": [690.4, 100.9, 590.1]}),
        cell_keep_mask=lambda: np.array([True, False, True, True, True]),
    )


@pytest.mark.parametrize("format", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("block", [4, 65536])
@pytest.mark.parametrize("statistic", ["mean", "median"])
@pytest.mark.parametrize("normalize", [False, True])
def test_summary_preserves_order_values_and_source(monkeypatch, format, block, statistic, normalize):
    monkeypatch.setattr(gc, "_BLOCK_SIZE", block)
    data = _data()
    raw = data.layers["raw"].copy()
    data.layers["raw"] = format(raw.copy())
    groups = [[3, 1, 1, 0], [1, 2], [4, 2, 0, 3], [2]]
    mz, intensity, detected, used = gc.summarize_groups(data, groups, statistic=statistic, normalize=normalize)
    np.testing.assert_array_equal(mz, [690.4, 100.9, 590.1])
    assert intensity.shape == detected.shape == (4, 3)
    assert intensity.dtype == detected.dtype == np.float64
    assert [r.tolist() for r in used] == [[0, 1, 3], [1, 2], [0, 2, 3, 4], [2]]
    for i, rows in enumerate(used):
        values = raw[rows]
        expected = values / np.maximum(values.sum(axis=1, keepdims=True), 1) * 1e6 if normalize else values
        np.testing.assert_allclose(intensity[i], getattr(np, statistic)(expected, axis=0), rtol=1e-14)
        np.testing.assert_array_equal(detected[i], (values > 0).mean(axis=0))
    source = data.layers["raw"]
    np.testing.assert_array_equal(source.toarray() if sparse.issparse(source) else source, raw)
    np.testing.assert_array_equal(data.X, np.full_like(raw, 999))


def test_active_filter_applies_to_original_positions_and_falls_back_to_x():
    data = _data()
    data.X = data.layers.pop("raw").astype("int32")
    _, intensity, detected, used = gc.summarize_groups(data, [[4, 1, 3], [1, 2, 3]], active_only=True)
    assert [r.tolist() for r in used] == [[3, 4], [2, 3]]
    np.testing.assert_array_equal(intensity, [[11, 6, 1], [1, 4, .5]])
    np.testing.assert_array_equal(detected, [[1, 1, 1], [.5, .5, .5]])
    with pytest.raises(ValueError, match="第 2 组"):
        gc.summarize_groups(data, [[0], [1]], active_only=True)


def test_sparse_duplicate_coordinates_and_explicit_zero():
    data = _data()
    data.layers["raw"] = sparse.csr_matrix(([2., 3., 0., 10.], [1, 1, 2, 0], [0, 3, 4]), shape=(2, 3))
    _, intensity, detected, _ = gc.summarize_groups(data, [[0, 1]], normalize=True)
    np.testing.assert_array_equal(intensity[0], [500000, 500000, 0])
    np.testing.assert_array_equal(detected[0], [.5, .5, 0])
    assert data.layers["raw"].nnz == 4


@pytest.mark.parametrize("groups", [None, [], [[]], [[-1]], [[5]], [[0.5]], [[False]], [[1, "2"]], [[[0]]]])
def test_invalid_selection(groups):
    with pytest.raises(ValueError, match="[一-龥]"):
        gc.summarize_groups(_data(), groups)


def test_invalid_parameters_and_data():
    data = _data()
    for kwargs in ({"statistic": "sum"}, {"normalize": 1}, {"active_only": "off"}):
        with pytest.raises(ValueError):
            gc.summarize_groups(data, [[0]], **kwargs)
    data.layers["raw"][0, 0] = -1
    with pytest.raises(ValueError, match="负数"):
        gc.summarize_groups(data, [[0]], normalize=True)
    data.layers["raw"][0, 0] = np.nan
    with pytest.raises(ValueError, match="缺失"):
        gc.summarize_groups(data, [[0]])
    del data.var["mz"]
    with pytest.raises(ValueError, match="mz"):
        gc.summarize_groups(data, [[0]])

@pytest.mark.parametrize("normalize", [False, True])
def test_float64_mean_matches_unsplit_reduction(monkeypatch, normalize):
    monkeypatch.setattr(gc, "_BLOCK_SIZE", 51)
    data = _data()
    raw = np.random.default_rng(13).random((117, 3))
    raw[2] = 0
    data.layers["raw"] = raw
    expected = raw.copy()
    if normalize:
        denom = expected.sum(1, keepdims=True)
        denom[denom == 0] = 1
        expected = expected / denom * 1e6
    _, intensity, _, _ = gc.summarize_groups(data, [np.arange(len(raw))], normalize=normalize)
    np.testing.assert_array_equal(intensity[0], expected.mean(axis=0))


def test_sparse_mean_never_materializes_dense_matrix(monkeypatch):
    data = _data()
    data.layers["raw"] = sparse.csr_matrix(data.layers["raw"])

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected sparse toarray() during mean reduction")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbidden)
    _, intensity, _, _ = gc.summarize_groups(data, [[0, 1, 2]], normalize=True)
    np.testing.assert_allclose(intensity.sum(), 2e6 / 3)

