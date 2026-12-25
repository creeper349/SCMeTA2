import numpy as np
import pandas as pd
import pytest
from scipy import sparse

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
