import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scMM.eic_ui import eic_figure
from scMM.file.data import CyESIData
from scMM.file.eic import extraction_preview, select_preview_features


@pytest.mark.parametrize("separate_refs", [False, True])
@pytest.mark.parametrize("sparse_axis", [False, True])
@pytest.mark.parametrize("features", [[], ["109.0", "103.0"]])
def test_shared_preview_matches_full_then_select(separate_refs, sparse_axis, features):
    rt = np.array([0, 10, 1220, 1230, 1300, 1360, np.nan, 1500, 1600, 1720, 2440, 2450, 2460])
    mz = np.arange(100., 112.)
    # Make the retained subset have the opposite density to the full shared axis.
    values = np.full((len(rt), len(mz)), 0 if sparse_axis else 1, dtype=np.float32)
    values[:, [1, 3, 9]] = int(sparse_axis)
    values[4, 3] = 50
    data = pd.DataFrame(values, index=np.arange(len(rt)) + 30, columns=mz)
    reference = data.iloc[:, :4] * 2 if separate_refs else None
    detection = {
        "peak_frames": np.array([4, 8]), "reference_confirmed": np.array([True, False]),
        "reference_indices": np.array([3, 1, 3]), "cell_mask": rt == 1300,
        "kept_columns": pd.Series(mz == 103.),
    }
    kwargs = dict(shared_axis=True, tic=values.sum(axis=1), reference_trace=reference)
    full = extraction_preview(data, rt, detection, "example.raw", **kwargs)
    subset = extraction_preview(data, rt, detection, "example.raw", preview_features=features, **kwargs)
    assert subset["intensity"].shape[1] < full["intensity"].shape[1]
    feature_map = dict(zip(features, features))
    expected = select_preview_features(full, feature_map)
    actual = select_preview_features(subset, feature_map)
    assert actual.keys() == expected.keys()
    assert actual["frame_id"].tolist() == [34, 35, 37, 38, 39, 40]
    for key in actual.keys() - {"intensity"}:
        np.testing.assert_array_equal(actual[key], expected[key])
    a, b = actual["intensity"], expected["intensity"]
    assert type(a) is type(b) and a.dtype == b.dtype
    assert sparse.isspmatrix_csc(a) == sparse_axis
    if sparse_axis:
        for key in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    else:
        np.testing.assert_array_equal(a, b)


def test_aligned_frames_passes_shared_feature_ids_to_preview():
    data = pd.DataFrame(np.zeros((41, 4), dtype=np.float32), columns=[100., 200., 300., 400.])
    data.iloc[10, 0] = 80
    obs = pd.DataFrame({"frame_id": data.index})
    result = CyESIData._from_aligned_frames(
        data, obs, reference_mz=100., reference_mode="union", source_file="one.raw", file_meta={},
        dtype=np.float32, preview_rt=np.arange(len(data)), shared_preview=True,
        preview_features=["300.0", "100.0"], show_progress=False,
    )
    preview = result.uns["eic_preview"]
    assert preview["feature_ids"].tolist() == ["100.0", "300.0"]
    assert preview["reference_columns"].tolist() == [0]


@pytest.mark.parametrize("numbered", [False, True])
def test_adjacent_eic_windows_after_h5ad_reload(tmp_path, numbered):
    rt = np.array([0, 60, 120, 180, 240, 300, 420, 480, 540, 1500])
    data = pd.DataFrame({200.: [0, 100, 10, 80, 0, 75, 12, 90, 15, 70]}, index=np.arange(len(rt)) * 2)
    labels = np.array([0, 1, 1, 2, 0, 3, 4, 4, 4, 5])
    peaks = np.array([1, 3, 5, 7, 9])
    detection = dict(peak_frames=peaks, reference_confirmed=np.array([True, False, True, True, True]),
                     reference_indices=np.array([0]), cell_mask=labels > 0, kept_columns=pd.Series([True]))
    if numbered:
        detection["labeled_mask"] = labels
    preview = extraction_preview(data, rt, detection, "example.raw")
    preview = select_preview_features(preview, {"200.0": "feature"})
    result = CyESIData(X=data.to_numpy(dtype=np.float32)[peaks], uns={"eic_preview": preview})
    stored = CyESIData.read(result.save(tmp_path / "cells.h5ad")).uns["eic_preview"]
    np.testing.assert_array_equal(stored["cell_window"], labels[:-1] > 0)
    if numbered:
        np.testing.assert_array_equal(stored["cell_window_id"], labels[:-1])
    else:
        assert "cell_window_id" not in stored

    traces = [("Ion", stored["reference_columns"])]
    figure = eic_figure(stored, traces)
    expected = [[.5, 2.5], [2.5, 3.5], [4.5, 6], [6, 9]] if numbered else [[.5, 3.5], [4.5, 9]]
    np.testing.assert_allclose(figure.layout.meta["scmm_cell_windows"], expected)
    dividers = [shape.x0 for shape in figure.layout.shapes if shape.type == "line"]
    assert dividers == ([2.5, 6.] if numbered else [])
    np.testing.assert_array_equal(figure.data[1].customdata, [2, 10, 14])
    np.testing.assert_array_equal(figure.data[2].customdata, [6])
    unmarked = eic_figure(stored, traces, mark_cells=False)
    assert not unmarked.layout.shapes and not unmarked.layout.meta["scmm_cell_windows"]
