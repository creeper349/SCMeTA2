import numpy as np
import pandas as pd
import pytest

from scMM.file.data import CyESIData
from scMM.file.graph_logic import combine_detections
from scMM.processing_graph import read_workflow, workflow_template
from scMM.util.peak import _feature_enrichment, denoise_cell_features, detect_cell_windows, quantify_cell_features
from scMM.workflows import ProcessingConfig


def test_signed_residuals_with_unequal_frame_counts_and_missing_values():
    r = np.array([[4, 0, 3, 5, 0], [-2, 0, 3, np.nan, 0],
                  [-3, 0, 0, 2, np.nan], [0, 0, 0, np.nan, np.nan], [0, 0, 0, 2, np.nan]])
    cell = np.arange(5) < 2
    score = _feature_enrichment(r, cell, has_missing=True)
    np.testing.assert_allclose(score, [.5, 0, 1, 3/7, np.nan])
    np.testing.assert_allclose(_feature_enrichment(2*r, ~cell, has_missing=True), -score)
    assert np.isnan(_feature_enrichment(r, np.zeros(5, bool), has_missing=True)).all()


@pytest.mark.parametrize("backend", ["python", "native"])
def test_reference_failure_is_only_a_diagnostic_row(backend):
    from scMM.util._denoise_fast import status
    if backend == "native" and not status(backend="native")["available"]:
        pytest.skip("native denoising library not built")
    frame = pd.DataFrame(np.zeros((51, 3), np.float32), columns=[200., 210., 220.])
    frame.iloc[10] = [100, 0, 50]
    frame.iloc[26] = [8, 100, 0]
    options = dict(baseline_window=9, noise_window=11, backend=backend)
    w = detect_cell_windows(frame, [200.], reference_snr_threshold=10, **options)
    assert w["reference_confirmed"].tolist() == [True, False]

    def quantify(windows):
        peaks = denoise_cell_features(frame, windows, reference_indices=[0], show_progress=False,
                                      parallel_workers=2, feature_block_size=2, **options)
        return quantify_cell_features(frame, windows, peaks)

    single = quantify(w)
    np.testing.assert_array_equal(single["cell_df"], [[100, 50], [8, 0]])
    np.testing.assert_array_equal(single["n_detected"], [1, 0, 1])
    np.testing.assert_array_equal(single["zero_fraction"], [0., 1., 0.])
    assert single["feature_enrichment"].iloc[1] == -1.
    for op in ("OR", "AND"):
        equivalent = quantify(combine_detections({"a": w, "b": w}, op))
        for key in ("n_detected", "feature_enrichment", "zero_fraction", "kept_columns"):
            np.testing.assert_array_equal(single[key], equivalent[key])
        np.testing.assert_array_equal(single["cell_df"].iloc[:1], equivalent["cell_df"])
        np.testing.assert_array_equal(single["feature_snr"][:1], equivalent["feature_snr"])


@pytest.mark.parametrize("backend", ["python", "native"])
def test_enrichment_uses_trimmed_frames_including_shoulders_in_the_complement(backend):
    from scMM.util._denoise_fast import status
    if backend == "native" and not status(backend="native")["available"]:
        pytest.skip("native denoising library not built")
    x = np.zeros((71, 8), dtype=np.float32)
    x[10] = [8, 2, 4, 1, 2, 6, 8, 12]
    x[20] = x[10] / 2
    x[9] = [3, 0, 2, 1, 22, 0, 1, 0]
    x[40, 4] = 50
    data = pd.DataFrame(x)
    w = dict(cell_mask=np.isin(data.index, [10, 20]),
             noise_exclusion_mask=np.isin(data.index, [9, 10, 20]),
             window_ranges=[(10, 10), (20, 20)], reference_noise_floor=1.)
    peaks = denoise_cell_features(data, w, baseline_window=9, noise_window=11, feature_block_size=4,
                                  show_progress=False, backend=backend, parallel_workers=2)
    a, b = x[w["cell_mask"]].mean(0, dtype=float), x[~w["cell_mask"]].mean(0, dtype=float)
    np.testing.assert_allclose(peaks["feature_enrichment"], (a-b)/(a+b))
    assert peaks["baseline"] is None
    all_cols = quantify_cell_features(data, w, peaks, 0, 1, feature_enrichment_min=-1)
    filtered = quantify_cell_features(data, w, peaks, 0, 1, feature_enrichment_min=1.)
    assert filtered["cell_df"].columns.tolist() == [1, 5, 7]
    pd.testing.assert_frame_equal(all_cols["cell_df"].loc[:, [1, 5, 7]], filtered["cell_df"])
    assert (all_cols["feature_enrichment"] == filtered["feature_enrichment"]).all()


def test_zero_fraction_and_score_are_independent_inclusive_filters():
    raw = pd.DataFrame(columns=[100., 100., 200., 300.])
    y = np.zeros((400, 4), dtype=np.float32)
    y[0, :] = 5
    y[1, 1:] = 5
    peaks = dict(intensity=y, snr=y, feature_enrichment=np.array([1., .1, .099, np.nan]),
                 baseline=None, feature_noise=None)
    d = quantify_cell_features(raw, {}, peaks)
    assert d["kept_columns"].tolist() == [False, True, False, False]
    off = quantify_cell_features(raw, {}, peaks, feature_enrichment_min=-1)
    assert off["kept_columns"].tolist() == [False, True, True, True]
    with pytest.raises(ValueError, match="feature_enrichment_min"):
        quantify_cell_features(raw, {}, peaks, feature_enrichment_min=1.1)


def test_old_workflow_round_trip_keeps_zero_only_filter():
    cfg = ProcessingConfig("a.raw", "b.h5ad", [760.5851])
    assert (cfg.max_zero_fraction, cfg.feature_enrichment_min) == (.995, .1)
    graph = workflow_template()
    out = next(n for n in graph["nodes"] if n["kind"] == "quantify")
    out["parameters"] = {"max_zero_fraction": .987}
    old = read_workflow(graph)
    settings = next(n["parameters"] for n in old["nodes"] if n["kind"] == "quantify")
    assert settings == {"max_zero_fraction": .987, "feature_enrichment_min": -1.}
    settings["feature_enrichment_min"] = .25
    assert next(n["parameters"] for n in read_workflow(old)["nodes"] if n["kind"] == "quantify") == settings


@pytest.mark.parametrize("value", [False, "x", None, 1.4, -1.2, np.nan])
def test_invalid_workflow_score_rejected_before_extraction(value):
    graph = workflow_template()
    out = next(n for n in graph["nodes"] if n["kind"] == "quantify")
    out["parameters"] = {"feature_enrichment_min": value}
    with pytest.raises(ValueError, match="feature_enrichment_min"):
        read_workflow(graph)


@pytest.mark.parametrize("independent", [False, True])
def test_merged_zero_fraction_uses_only_valid_confirmed_cells(tmp_path, independent):
    files = [tmp_path / "left.raw", tmp_path / "right.raw"]
    objects = []
    for path in files:
        x = np.zeros((61, 3), dtype=np.float32)
        x[[10, 30, 50]] = [[20., 10., 10.], [20., 0., np.nan], [7., 10., 0.]]
        obj = CyESIData._from_aligned_frames(
            pd.DataFrame(x, columns=[100., 200., 300.]), pd.DataFrame({"frame_id": np.arange(len(x))}),
            reference_mz=100., reference_mode="union", source_file=path, file_meta={}, dtype=np.float32,
            baseline_window=9, noise_window=7, reference_snr_threshold=10., feature_enrichment_min=-1.,
            max_zero_fraction=.5, show_progress=False)
        objects.append(obj)
    if independent:
        merged = CyESIData._merge_independent_objects(objects)
    else:
        merged = CyESIData._merge_shared_objects(
            objects, [(path, {}) for path in files], dataset=tmp_path, dtype=np.float32,
            reference_mz=[100.], reference_mode="union", ppm_tol=10., resolution=35000.,
            mz_range=(50., 500.), exclude_ms2=True, mz_list=[100., 200., 300.], spectrum_data=None)
    np.testing.assert_array_equal(merged.obs.cell_keep_reference_snr, [1, 1, 0] * 2)
    np.testing.assert_array_equal(merged.layers["eic_valid"][:, 2], [1, 0, 1] * 2)
    np.testing.assert_array_equal(merged.var.zero_fraction, [0., .5, 0.])


@pytest.mark.parametrize("independent", [False, True])
def test_scores_and_rejected_candidates_survive_merge_and_h5ad(tmp_path, independent):
    files = [tmp_path / "left.raw", tmp_path / "right.raw"]
    objects = []
    for i, path in enumerate(files):
        x = np.zeros((61, 3), dtype=np.float32)
        x[[10, 30]] = [20., 2., 4.]
        x[45] = [0., 0. if i else 5., 200. if i else 0.]
        data = CyESIData._from_aligned_frames(
            pd.DataFrame(x, columns=[100., 200., 300.]), pd.DataFrame({"frame_id": np.arange(len(x))}),
            reference_mz=100., reference_mode="union", source_file=path, file_meta={}, dtype=np.float32,
            baseline_window=9, noise_window=7, feature_snr_threshold=0., reference_snr_threshold=3.,
            show_progress=False)
        objects.append(data)
    if independent:
        obj = CyESIData._merge_independent_objects(objects)
    else:
        obj = CyESIData._merge_shared_objects(
            objects, [(path, {}) for path in files], dataset=tmp_path, dtype=np.float32,
            reference_mz=[100.], reference_mode="union", ppm_tol=10., resolution=35000.,
            mz_range=(50., 500.), exclude_ms2=True, mz_list=[100., 200., 300.], spectrum_data=None)
    obj = CyESIData.read(obj.save(tmp_path / "out.h5ad"))
    np.testing.assert_allclose(obj.var.feature_enrichment, [1., 1., 1.])
    np.testing.assert_array_equal(obj.X[:, 2], [4., 4., 0., 0.])
    r = obj.uns["feature_filter"]
    assert r["0"]["feature_enrichment"][1] < r["1"]["feature_enrichment"][1]
    assert r["1"]["kept"].tolist() == [True, True, False]
    assert r["1"]["n_detected"].tolist() == [2, 2, 2]
