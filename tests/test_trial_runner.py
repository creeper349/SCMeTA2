from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scMM.file.trial import run_trial
from scMM.processing_graph import workflow_template
from scMM.workflows import ProcessingConfig, run_processing
from test_lockmass_eic import acquisition


@pytest.fixture
def job(tmp_path):
    path = tmp_path / "signals.mzML"
    acquisition(path, drift=0)
    config = ProcessingConfig([str(path)], str(tmp_path / "formal.h5ad"), [200.],
                              mz_min=198., mz_max=212., cell_threshold=3.,
                              ms_peak_snr_threshold=0., prominence_ratio=.01, baseline_window=9, noise_window=11,
                              feature_snr=3., reference_snr_threshold=3., create_qc=False)
    return config, workflow_template("cells"), str(path)


@pytest.mark.parametrize("stage", ["frames", "reference_eic", "cells", "spectrum", "candidates",
                                   "features", "denoise", "output"])
def test_trial_stages_keep_original_indices_and_raw_peaks(job, stage):
    cfg, graph, path = job
    before = deepcopy(graph)
    result = run_trial(cfg, graph, stop_at=stage)
    assert graph == before and not Path(cfg.output_path).exists()
    assert list(result["_cache"])[-1] == stage
    row = result["files"][path]
    np.testing.assert_array_equal(row["frames"], np.arange(0, 64, 2))
    np.testing.assert_array_equal(row["rt"], np.arange(32)*60)
    assert np.argmax(row["tic"]) == 24
    assert row["mz_range"] == (198., 212.)
    if stage == "frames":
        assert "eic" not in row
        return
    assert row["ref_eic"].shape == (32, 1)
    if stage == "reference_eic":
        assert "cell_frames" not in row
        return
    np.testing.assert_array_equal(row["cell_frames"], [48])
    np.testing.assert_array_equal(row["ranges"], [[48, 48]])
    assert row["ref_noise"].shape == row["ref_baseline"].shape == row["ref_eic"].shape
    if stage == "cells":
        assert "spectrum_mz" not in row
        return
    assert row["spectrum_mz"].shape == row["spectrum_intensity"].shape
    if stage == "spectrum":
        assert "mz" not in row
        return
    np.testing.assert_allclose(row["mz"], [200., 210.], atol=.002)
    if stage == "candidates":
        assert "eic" not in row
        return
    assert row["eic"].shape == (32, 2)
    if stage == "features":
        assert "snr" not in row
        return
    assert row["intensity"].shape == row["snr"].shape == (1, 2)
    assert row["q_noise"].shape == row["q_baseline"].shape == (32, 1)
    np.testing.assert_allclose(row["score"], [1., 1.], atol=.1)


@pytest.mark.parametrize("template", ["all", "cells", "union", "independent"])
def test_trial_agrees_with_production(job, template):
    cfg, _, path = job
    graph = workflow_template(template)
    row = run_trial(cfg, graph)["files"][path]
    obj, _, _ = run_processing(cfg, workflow=graph)
    X = np.where(row["snr"] >= cfg.feature_snr, row["intensity"], 0.)
    keep = ((X == 0).mean(axis=0) <= cfg.max_zero_fraction) & (row["score"] >= cfg.feature_enrichment_min)
    np.testing.assert_array_equal(X[:, keep], obj.X)
    np.testing.assert_array_equal(row["cell_frames"], obj.obs.frame_id)
    np.testing.assert_allclose(row["score"][keep], obj.var.feature_enrichment)


def test_trial_and_graph_exclude_failed_reference_windows(tmp_path):
    import pyopenms as oms
    from scMM.trial_metrics import evaluate
    from test_lockmass_eic import spectrum
    from test_processing_graph import mz_workflow

    path = str(tmp_path / "events.mzML")
    exp = oms.MSExperiment()
    for i in range(51):
        heights = {10: [100, 0, 50], 26: [8, 100, 0]}.get(i, [0, 0, 0])
        exp.addSpectrum(spectrum([200., 210., 220.], heights, i))
    oms.MzMLFile().store(path, exp)
    cfg = ProcessingConfig([path], str(tmp_path / "out.h5ad"), [200.], mz_min=198., mz_max=222.,
                           baseline_window=9, noise_window=11, reference_snr_threshold=10., create_qc=False)
    assets = {"candidates": b"mz\n200\n210\n220\n"}
    graph = mz_workflow()
    row = run_trial(cfg, graph, assets)["files"][path]
    trial = evaluate(row, [], 10., (cfg.feature_snr, cfg.max_zero_fraction, cfg.feature_enrichment_min))
    obj, _, _ = run_processing(cfg, workflow=graph, workflow_assets=assets)
    np.testing.assert_array_equal(obj.obs.cell_keep_reference_snr, [1, 0])
    np.testing.assert_array_equal(obj.var.mz, [200., 220.])
    np.testing.assert_array_equal(obj.var.zero_fraction, [0., 0.])
    report = obj.uns["feature_filter"]["0"]
    assert report["n_cells"] == report["n_cell_frames"] == 1
    np.testing.assert_array_equal(report["n_detected"], [1, 0, 1])
    for key, column in (("n_detected", "confirmed_hits"), ("zero_fraction", "zero_fraction"),
                        ("feature_enrichment", "S"), ("kept", "kept")):
        np.testing.assert_array_equal(report[key], trial["features"][column])


def test_trial_reuse_and_input_changes(job):
    cfg, graph, path = job
    first = run_trial(cfg, graph)
    nodes = {n["id"]: n["parameters"] for n in graph["nodes"]}
    nodes["output"]["max_zero_fraction"] = .9
    nodes["denoise"]["feature_snr"] = 4.
    second = run_trial(cfg, graph, previous=first)
    assert "denoise" in second["reused"]
    assert second["files"][path]["feature_snr"] == 4.
    assert first["files"][path]["feature_snr"] == 3.
    nodes["cells"]["reference_snr_threshold"] = None
    third = run_trial(cfg, graph, previous=second)
    assert "reference_eic" in third["reused"]
    assert "cells" not in third["reused"]
    assert "spectrum" not in third["reused"]
    assert third["files"][path]["ref_snr_threshold"] == 4.
    cfg = replace(cfg, file_ranges={path: {"frame_range": (46, 50)}})
    partial = run_trial(cfg, graph, previous=third)
    assert not partial["reused"]
    row = partial["files"][path]
    np.testing.assert_array_equal(row["frames"], [46, 48, 50])
    np.testing.assert_array_equal(row["ref_baseline"], first["files"][path]["ref_baseline"][23:26])
    assert (row["score"] < 1.).all()
    np.testing.assert_array_equal(row["intensity"], first["files"][path]["intensity"])


def test_trial_subset_and_original_range(job):
    cfg, graph, path = job
    other = Path(path).with_name("second.mzML")
    acquisition(other, drift=0, apex=9)
    third = Path(path).with_name("third.mzML")
    graph["nodes"][0]["parameters"]["files"] = [path, str(third)]
    cfg = replace(cfg, input_path=[str(other), path],
                  file_ranges={path: {"rt_range": (1200, 1680), "source_frame_range": (42, 54)}})
    cells = run_trial(cfg, graph, stop_at="cells")
    assert list(cells["files"]) == [path]
    result = run_trial(cfg, graph, previous=cells)
    assert list(result["files"]) == [path]
    row = result["files"][path]
    np.testing.assert_array_equal(row["frames"], np.arange(42, 56, 2))
    assert len(result["_cache"]["reference_eic"][0].metadata[Path(path)]) == 7
    with pytest.raises(ValueError, match="frame node"):
        run_trial(replace(cfg, input_path=[str(other)]), graph)


def test_trial_lockmass_covers_noise_context(job):
    cfg, graph, path = job
    acquisition(Path(path), drift=9)
    cfg = replace(cfg, lockmass={"mz": [150.]}, ppm_tol=2.)
    full = run_trial(cfg, graph)["files"][path]
    cfg = replace(cfg, file_ranges={path: {"frame_range": (46, 50)}})
    result = run_trial(cfg, graph)
    calibration = next(iter(result["_calibrations"].values()))
    assert calibration["frame_id"][0] < 46
    np.testing.assert_array_equal(result["files"][path]["ref_baseline"], full["ref_baseline"][23:26])


def test_trial_minimum_quantile_uses_visible_interval(job):
    cfg, graph, path = job
    cfg = replace(cfg, file_ranges={path: {"frame_range": (46, 50)}})
    next(n for n in graph["nodes"] if n["kind"] == "cells")["parameters"]["reference_height"] = {
        "mode": "quantile", "quantile": .5}
    row = run_trial(cfg, graph, stop_at="cells")["files"][path]
    np.testing.assert_array_equal(row["ref_min_height"], np.full_like(row["ref_eic"], np.median(row["ref_eic"])))


@pytest.mark.parametrize("workers", [1, 2])
def test_multifile_trial_matches_both_traces(job, workers):
    cfg, graph, path = job
    other = Path(path).with_name("second.mzML")
    acquisition(other, drift=0, apex=9)
    cfg = replace(cfg, input_path=[str(other), path],
                  file_ranges={path: {"frame_range": [30, 55]}, str(other): {"rt_range": [60, 1200]}})
    for node in graph["nodes"]:
        if node["kind"] in {"eic", "sum_spectra", "denoise"}:
            node["parameters"]["file_workers"] = workers
    files = run_trial(cfg, graph)["files"]
    assert set(files) == {path, str(other)}
    for name, peak, n in [(path, 48, 13), (str(other), 18, 20)]:
        row = files[name]
        assert row["tic"].shape == (n,)
        assert row["eic"].shape == (n, 2)
        assert row["frames"][np.argmax(row["tic"])] == peak
        np.testing.assert_array_equal(row["cell_frames"], [peak])


def test_trial_empty_windows_still_show_reference(job):
    cfg, graph, path = job
    next(n for n in graph["nodes"] if n["kind"] == "cells")["parameters"]["reference_height"] = {
        "mode": "manual", "height": 1e5}
    result = run_trial(cfg, graph)
    assert result["warning"]
    rec = result["files"][path]
    assert not len(rec["cell_frames"])
    np.testing.assert_array_equal(rec["height_rejected"], [48])
    np.testing.assert_array_equal(rec["ref_min_height"], np.full_like(rec["ref_eic"], 1e5))


def test_trial_cancelled_does_not_publish(job):
    cfg, graph, _ = job
    def cancel(_, message):
        if "reference_eic" in message:
            raise CancelledError()
    with pytest.raises(CancelledError):
        run_trial(cfg, graph, progress_callback=cancel)
    assert not Path(cfg.output_path).exists()
