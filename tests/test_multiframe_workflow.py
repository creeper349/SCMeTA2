import json
from dataclasses import replace

import numpy as np
import pyopenms as oms
import pytest

from scMM.file.file_workers import FileWorkers
from scMM.file.trial import run_trial
from scMM.processing_graph import workflow_template
from scMM.trial_spectra import _frame_details, _signals
from scMM.workflows import ProcessingConfig, run_processing
from test_lockmass_eic import spectrum


def _file(path):
    exp = oms.MSExperiment()
    # The target peaks two MS1 frames before the reference, with a second
    # local maximum in the half-height interval. MS2 scans must be ignored.
    ref = [25., 60., 100., 70., 20.]
    target = [200., 50., 12., 75., 35.]
    for i in range(41):
        j = i - 18
        values = [2. + ref[j], 10. + target[j]] if 0 <= j < 5 else [2., 10.]
        exp.addSpectrum(spectrum([200., 210.], values, i))
        exp.addSpectrum(spectrum([200., 210.], [1e4, 1e4], i + .5, level=2))
    oms.MzMLFile().store(str(path), exp)
    return str(path)


@pytest.fixture
def job(tmp_path):
    path = _file(tmp_path / "events.mzML")
    config = ProcessingConfig(path, str(tmp_path / "cells.h5ad"), [200.], mz_min=198., mz_max=212.,
                              cell_threshold=3., feature_snr=3., ms_peak_snr_threshold=0., prominence_ratio=.01,
                              baseline_window=15, noise_window=17, feature_block_size=1, create_qc=False)
    graph = workflow_template("cells")
    settings = {n["id"]: n["parameters"] for n in graph["nodes"]}
    return config, graph, settings


@pytest.mark.parametrize("region,width,values", [
    ("full", 5, [200., 372., 12.]),
    ("half_height", 3, [75., 137., 12.]),
    ("apex", 1, [12., 12., 12.]),
])
def test_trial_and_formal_frame_modes(job, region, width, values):
    config, graph, settings = job
    settings["cells"]["cell_region"] = region
    previous = None
    for aggregation, expected in zip(("max", "sum", "reference"), values):
        settings["denoise"]["feature_aggregation"] = aggregation
        trial = run_trial(config, graph, previous=previous)
        if previous:
            assert "features" in trial["reused"] and "denoise" not in trial["reused"]
        row = trial["files"][config.input_path]
        data, _, _ = run_processing(config, workflow=graph)
        assert data.obs.cell_window_frames.tolist() == [width]
        assert data.obs.frame_id.tolist() == row["quantification_frames"].tolist() == [40]
        assert row["cell_region"] == region and row["feature_aggregation"] == aggregation
        effective = json.loads(data.uns["processing_workflow"])["effective_node_parameters"]
        assert effective["cells"]["cell_region"] == region
        assert effective["denoise"]["feature_aggregation"] == aggregation
        assert data.uns["processing"]["feature_aggregation"] == aggregation
        target = np.argmin(abs(row["mz"] - 210.))
        assert row["intensity"][0, target] == pytest.approx(expected)
        np.testing.assert_array_equal(row["intensity"], data.X)
        np.testing.assert_array_equal(row["snr"].astype(np.float32), data.layers["feature_snr"])
        selected = [f"f{target}"]
        table = _frame_details(row, _signals(row, selected), selected, 40)
        key = "参考帧 SNR" if aggregation == "reference" else "窗口峰顶 SNR"
        assert table[key].iloc[0] == row["snr"][0, target]
        if aggregation == "sum":
            np.testing.assert_array_equal(previous["files"][config.input_path]["snr"], row["snr"])
        previous = trial


def test_trial_and_formal_use_same_joint_reference_frame(job):
    config, graph, settings = job
    config = replace(config, reference_mz=[200., 210.])
    settings["cells"].update(cell_region="full", reference_mode="union")
    settings["denoise"]["feature_aggregation"] = "reference"
    trial = run_trial(config, graph)
    row = trial["files"][config.input_path]
    data, _, _ = run_processing(config, workflow=graph)
    # The ratio peaks at frame 40, while the two normalized references
    # have their strongest joint evidence at frame 36.
    np.testing.assert_array_equal(trial["previews"]["cells"]["confirmed_indices"], [20])
    assert data.obs.frame_id.tolist() == row["cell_frames"].tolist() == [36]
    np.testing.assert_allclose(row["intensity"], [[25., 200.]])
    np.testing.assert_array_equal(row["intensity"], data.X)

    # Frame 36 becomes padding. Recompute the joint maximum within the core.
    cropped = run_trial(replace(config, frame_range=(38, 42)), graph)["files"][config.input_path]
    np.testing.assert_array_equal(cropped["cell_frames"], [42])
    np.testing.assert_allclose(cropped["intensity"], [[70., 75.]])


def test_trial_padding_is_not_quantified_or_drawn(job):
    config, graph, settings = job
    settings["cells"]["trim_half_height"] = False
    config = replace(config, frame_range=(38, 42), feature_aggregation="sum")
    trial = run_trial(config, graph)
    row = trial["files"][config.input_path]
    np.testing.assert_array_equal(row["ranges"], [[38, 42]])
    assert row["intensity"][0, np.argmin(abs(row["mz"] - 210.))] == pytest.approx(137.)
    preview = trial["previews"]["cells"]
    np.testing.assert_array_equal(preview["frame_id"], [38, 40, 42])
    np.testing.assert_array_equal(preview["confirmed_ranges"], [[0, 2]])
    np.testing.assert_array_equal(preview["confirmed_indices"], [1])


@pytest.mark.parametrize("execution,aggregation,expected", [("inline", "sum", 372.), ("separate", "reference", 12.)])
def test_two_file_pipeline_preserves_aggregation(tmp_path, job, monkeypatch, execution, aggregation, expected):
    config, graph, settings = job
    config = replace(config, input_path=[config.input_path, _file(tmp_path / "second.mzML")], trim_half_height=False)
    settings["features"]["file_workers"] = 2
    settings["denoise"].update(file_workers=2, denoise_execution=execution, feature_aggregation=aggregation)
    monkeypatch.setenv("SCMM_V12", "1")
    if execution == "separate":
        # Exercise the numeric worker handoff on a portable mzML fixture.
        def prepare(pool, setting, files):
            if not pool.standby:
                pool._start(pool.standby, 2, numeric_only=True)
        monkeypatch.setattr(FileWorkers, "prepare_quantification", prepare)
    messages = []
    data, _, _ = run_processing(config, workflow=graph, progress_callback=lambda _, msg: messages.append(msg))
    assert any(("就地降噪" if execution == "inline" else "独立降噪") in msg for msg in messages)
    np.testing.assert_array_equal(data.obs.cell_window_frames, [5, 5])
    np.testing.assert_allclose(data.X[:, np.argmin(abs(data.var.mz.to_numpy() - 210.))], [expected, expected])
