import numpy as np
import pytest

from scMM.file.data import CyESIData
from scMM.file.graph_processing import FrameSource, MassAxis, ProcessingRun, _preview
from scMM.file.lockmass import LockMassConfig
from scMM.processing_graph import EIC_DEFAULTS
from scMM.workflow.reference import _window_value, extract_reference
from scMM.workflows import ProcessingConfig
from test_lockmass_eic import acquisition


PARAMS = dict(EIC_DEFAULTS, ppm_tol=5., compute_threads=1, file_workers=1, reference_mz=200.,
              range_min=199.99, range_max=200.01, cell_region="half_height", cell_threshold=1.5,
              reference_noise_floor=1., reference_snr_threshold=1., baseline_window=9, noise_window=11)


def report(*_):
    pass


@pytest.fixture
def signals(tmp_path):
    path = tmp_path / "signals.mzML"
    exp = acquisition(path, drift=8, apex=12)
    config = ProcessingConfig(input_path=str(path), output_path=tmp_path / "result.h5ad",
                              frame_range=(2, 60), reference_mz=[200.])
    run = ProcessingRun(config, {}, tmp_path, save_preview=True, metadata=None)
    frames = FrameSource([path], (198., 212.), 35000., True, LockMassConfig(mz=(150.,)))
    yield run, frames, path, exp
    run.release_source()
    run.workers.close()


def test_aggregate_has_inclusive_bounds_and_lockmass(signals):
    run, frames, path, exp = signals
    params = dict(PARAMS, signal_kind="range_eic", window_reduction="max",
                  range_min=199.9999, range_max=200.0001)
    traces = extract_reference(run, frames, "range", params, report)
    assert traces.axis.mz.size == 0
    assert traces.read(path).index.tolist() == list(range(2, 61, 2))
    assert traces.read(path).loc[24].iat[0] == 75
    assert _window_value(np.array([2., 1., 3.]), np.array([3., 4., 5.]),
                         dict(range_min=1., range_max=2., window_reduction="sum")) == 7.
    tic = extract_reference(run, frames, "tic", dict(PARAMS, signal_kind="tic"), report)
    np.testing.assert_allclose(tic.read(path).iloc[:, 0], [exp[i].calculateTIC() for i in range(2, 61, 2)])
    assert _preview(tic)["curves"]["0"]["label"] == "TIC"
    assert "mz" not in _preview(tic)["curves"]["0"]


def test_reference_and_pulse_plugins(signals):
    from scMM.plugins import Plugin, PluginRegistry

    run, frames, path, _ = signals
    plugin = Plugin("sample")
    registry = PluginRegistry()
    seen = []

    def trace(mz, intensity, *, gain, frame_id, rt_seconds):
        seen.append((frame_id, rt_seconds))
        return gain * intensity[np.argmin(abs(mz - 200.))]

    def pulses(signal, baseline, ratio, *, cell_signal_threshold, reference_mode):
        assert signal.shape == baseline.shape == ratio.shape
        return signal[:, 0] > cell_signal_threshold

    plugin.algorithm("reference_signal", "trace", trace, parameters={"gain": {"default": 1.}})
    plugin.algorithm("cell_detection", "pulses", pulses)
    registry.add(plugin)
    params = dict(PARAMS, signal_kind="tic", cell_threshold=100., algorithms={
        "reference_signal": {"id": "sample.trace", "parameters": {"gain": 2.}},
        "cell_detection": {"id": "sample.pulses"},
    })
    with registry.activate():
        traces = extract_reference(run, frames, "custom", params, report)
        detected = run.cells(traces, params, report)
    assert seen == [(i, i * 30.) for i in range(2, 61, 2)]
    assert detected.detected[path]["reference_confirmed"].tolist() == [True]
    assert traces.read(path).loc[24].iat[0] == 150


def test_parallel_file_signals_are_aligned(signals):
    run, frames, path, _ = signals
    other = path.with_name("second.mzML")
    acquisition(other, drift=8, apex=7)
    frames.files.append(other)
    for kind in ("tic", "range_eic"):
        params = dict(PARAMS, signal_kind=kind, file_workers=2)
        traces = extract_reference(run, frames, kind, params, report)
        assert list(traces.frames) == [path, other]
        assert [traces.read(p).iloc[:, 0].idxmax() for p in frames.files] == [24, 14]
        assert all(traces.metadata[p].index.equals(traces.read(p).index) for p in frames.files)


def test_nested_reference_workflow_trial_matches_saved_processing(tmp_path):
    from scMM.file.trial import run_trial
    from scMM.processing_graph import workflow_template
    from scMM.workflows import run_processing

    graph = workflow_template("cells", modern=True)
    for wire in graph["connections"]:
        if wire["source"] == "cells":
            wire["source"] = "joint"
    for key, kind, options in [
        ("range", "reference_signal", {"signal_kind": "range_eic", "range_min": 209., "range_max": 211.}),
        ("range_cells", "cells", {}),
        ("both", "cell_logic", {"logic_operation": "AND"}),
        ("tic", "reference_signal", {"signal_kind": "tic"}),
        ("tic_cells", "cells", {}),
        ("joint", "cell_logic", {"logic_operation": "OR"}),
    ]:
        graph["nodes"].append(dict(id=key, kind=kind, parameters=options, x=10, y=10))
    for src, dst, port in [
        ("frames", "range", "frames"), ("range", "range_cells", "eic"),
        ("cells", "both", "a"), ("range_cells", "both", "b"),
        ("frames", "tic", "frames"), ("tic", "tic_cells", "eic"),
        ("both", "joint", "a"), ("tic_cells", "joint", "b"),
    ]:
        graph["connections"].append(dict(source=src, target=dst, port=port))
    files = [str(tmp_path / f"{i}.mzML") for i in (0, 1)]
    for path, apex in zip(files, (12, 9)):
        acquisition(path, drift=0, apex=apex)
    config = ProcessingConfig(files, tmp_path / "nested.h5ad", [200.], mz_min=198., mz_max=212.,
                              cell_threshold=1.5, baseline_window=9, noise_window=11, feature_snr=0.,
                              ms_peak_snr_threshold=0., frame_range=(2, 46), create_qc=False)
    trial = run_trial(config, graph)
    _, output, _ = run_processing(config, workflow=graph)
    result = CyESIData.read(output)
    assert set(result.uns["reference_signals"]) == {"reference", "range", "tic"}
    assert result.obs["frame_id"].tolist() == [24, 18]
    for path, frame in zip(files, result.obs["frame_id"]):
        record = trial["files"][path]
        assert record["cell_frames"].tolist() == [frame]
        assert record["ref_labels"] == ["m/z 200", "EIC 209–211 (sum)", "TIC"]
        assert np.isfinite(record["ref_mz"]).tolist() == [True, False, False]


@pytest.mark.parametrize("kind", ["single_mz", "tic", "range_eic", "mixed"])
def test_quantification_and_preview_round_trip(signals, kind):
    run, frames, path, _ = signals
    windows = []
    kinds = ["single_mz", "range_eic", "tic"] if kind == "mixed" else [kind]
    for channel in kinds:
        params = dict(PARAMS, signal_kind=channel, reference_height={"mode": "quantile", "quantile": .2})
        traces = extract_reference(run, frames, channel, params, report)
        detected = run.cells(traces, params, report)
        assert detected.detected[path]["reference_confirmed"].sum() == 1
        windows.append(detected)
    combined = windows[0]
    for window, operation in zip(windows[1:], ("AND", "OR")):
        combined = run.combine_windows({"a": combined, "b": window}, {"a": "x", "b": "y"}, operation, report)
    assert len(_preview(combined)["curves"]) == len(kinds)
    features = run.eic(frames, MassAxis(np.array([200., 210.]), "uploaded_mz_list"), "features", PARAMS, report)
    params = dict(PARAMS, feature_aggregation="reference", feature_snr=0., feature_block_size=4,
                  feature_enrichment_min=-1., max_zero_fraction=1., frame_metadata=["rt", "native_id"])
    quant = run.denoise(features, combined, params, report, max_zero_fraction=1.)
    result = run.make_result(quant, params, feature_snr=0., feature_aggregation="reference",
                             batch=False, report=report)
    result.write_h5ad(run.config.output_path)
    restored = CyESIData.read(run.config.output_path)
    assert restored.obs["frame_id"].tolist() == [24]
    assert restored.var["mz"].tolist() == [200., 210.]
    assert set(restored.uns["reference_signals"]) == set(kinds)
    assert len(restored.uns["processing"]["reference_height_qc"]) == len(kinds)
    assert len(restored.obs.filter(regex="^reference_peak_snr_").columns) == len(kinds)
    preview = restored.uns["eic_preview"]
    assert len(preview["reference_labels"]) == len(kinds)
    masses = preview["local_mz"][preview["reference_columns"]]
    assert np.isfinite(masses).sum() == int("single_mz" in kinds)
    assert np.array_equal(restored.uns["processing"]["reference_mz_requested"], masses[np.isfinite(masses)])
