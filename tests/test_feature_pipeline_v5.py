"""Check the shared-axis pipeline against separate native replay and denoising."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scMM.file import _feature_pipeline as pipeline, _native_match
from scMM.file._native_frames import NativeFrames
from scMM.file.graph_processing import FrameSource, MassAxis, ProcessingRun, Traces, Windows, _preview
from scMM.processing_graph import PRESET_EIC_SETTINGS
from scMM.util.peak import quantify_cell_features


class _MemoryCache(NativeFrames):
    """Use the real replay kernel on synthetic float64/float32 centroid pairs."""

    def __init__(self, source, masses, signal):
        self.source = source
        self.lengths = [len(masses)] * len(signal)
        raw = b"".join(masses.tobytes() + row.tobytes() for row in signal)
        self.file = SimpleNamespace(open=lambda *args, **kwargs: BytesIO(raw))
        self.meta = pd.DataFrame(
            {"rt": np.arange(len(signal), dtype=float), "tic": signal.sum(axis=1)},
            index=pd.Index(np.arange(len(signal)) * 3 + 17, name="frame"),
        )

    def matches(self, source):
        return self.source is source


@pytest.fixture
def batch():
    # Non-lexicographic input, uneven file lengths, a partial row batch and
    # five columns in the final feature block. Include one unmatched reference.
    files = [Path(name + ".raw") for name in ("3", "1", "20", "4")]
    source = FrameSource(files, (100., 1200.), 30000., True, None)
    masses = np.arange(100., 361.)
    refs = np.array([172., 360., 777.])
    rng = np.random.default_rng(61)
    caches, detected = {}, {}
    for i, path in enumerate(files):
        signal = rng.integers(0, 60, size=(72 + i * 2, len(masses))).astype(np.float32)
        signal[:, ::3] = 0
        signal[[13, 26], 1::3] = 1024
        caches[path] = _MemoryCache(source, masses, signal)
        mask = np.zeros(len(signal), dtype=bool)
        mask[12:15] = mask[23:29] = True
        detected[path] = dict(cell_mask=mask, window_ranges=[(12, 14), (23, 28)],
                              reference_noise_floor=.02)
        if i % 2:
            excluded = mask.copy()
            excluded[40:45] = True
            detected[path]["noise_exclusion_mask"] = excluded
    run = SimpleNamespace(native_frames=caches, inner=16, trace_budget=2**26, save_preview=True,
                          current_path=files[0], experiment=object())
    ref_meta = {path: cache.meta for path, cache in caches.items()}
    reference = Traces(MassAxis(refs, "reference"), {}, ref_meta, 5., source)
    windows = Windows(reference, refs, "max", detected)
    traces = Traces(MassAxis(masses, "sum_cell_frames"), {}, {}, 5., source, dict(PRESET_EIC_SETTINGS))
    params = dict(baseline_window=51, noise_window=51, feature_block_size=256)
    return run, traces, windows, params


@pytest.mark.parametrize("preview", [True, False])
def test_pipeline_matches_separate_replay_and_denoise(batch, monkeypatch, preview):
    run, traces, windows, params = batch
    files = traces.source.files
    run.save_preview = preview
    if not preview:
        # Exercise installed native code when available, plus portable fallbacks.
        monkeypatch.setattr(_native_match, "_kernel", lambda: None)
        monkeypatch.setenv("SCMETA_DENOISE", "off")
        for cache in run.native_frames.values():
            cache.meta = cache.meta.drop(columns="tic")

    original = replace(traces, frames={}, metadata={})
    for i, path in enumerate(files):
        original.frames[path], original.metadata[path] = run.native_frames[path].align(
            traces.axis.mz, traces.ppm, collect_tic=preview and i == 0,
            progress_callback=None, parallel_workers=16,
        )
    _, _, expected = ProcessingRun.denoise(run, original, windows, params, lambda *args: None)
    progress = []

    def report(fraction, message):
        assert threading.current_thread() is threading.main_thread()
        progress.append(fraction)

    actual, win, peaks = pipeline.pipelined_denoise(run, traces, windows, params, report)
    assert progress == sorted(progress) and 0 <= progress[0] and progress[-1] == 1
    assert win is windows and actual is traces
    assert list(actual.frames) == list(actual.metadata) == list(peaks) == files
    pd.testing.assert_frame_equal(actual.read(files[0]), original.read(files[0]), check_exact=True)
    assert actual.read(files[0]).values.tobytes() == original.read(files[0]).values.tobytes()
    old_preview, new_preview = _preview(original), _preview(actual)
    assert old_preview["source"] == new_preview["source"] == files[0].name
    assert old_preview["curves"].keys() == new_preview["curves"].keys()
    for key, curve in old_preview["curves"].items():
        for field, values in curve.items():
            np.testing.assert_array_equal(new_preview["curves"][key][field], values)

    for path in files:
        data, full = actual.read(path), original.read(path)
        if path != files[0]:
            assert not hasattr(data, "to_numpy")
        assert data.shape == full.shape and len(data) == len(full)
        pd.testing.assert_index_equal(data.index, full.index)
        pd.testing.assert_index_equal(data.columns, full.columns)
        pd.testing.assert_frame_equal(actual.metadata[path], original.metadata[path], check_exact=True)
        assert expected[path].keys() == peaks[path].keys()
        for key, before in expected[path].items():
            after = peaks[path][key]
            if before is None:
                assert after is None
            else:
                assert (after.dtype, after.shape) == (before.dtype, before.shape)
                assert after.tobytes() == before.tobytes()

        # Normal SNR and prevalence filtering, then reject every column.
        for threshold in (3., np.inf):
            a = quantify_cell_features(data, windows.detected[path], peaks[path], threshold, .5)
            b = quantify_cell_features(full, windows.detected[path], expected[path], threshold, .5)
            pd.testing.assert_frame_equal(a["cell_df"], b["cell_df"], check_exact=True)
            for key in ("kept_columns", "zero_fraction"):
                pd.testing.assert_series_equal(a[key], b[key], check_exact=True)
            assert a["feature_snr"].tobytes() == b["feature_snr"].tobytes()
            if threshold == 3.:
                assert 0 < a["kept_columns"].sum() < len(data.columns)
            else:
                assert not a["kept_columns"].any()


@pytest.mark.parametrize("reason", [
    "serial", "single", "duplicate", "per_file", "other_axis", "logic", "self_reference",
    "lockmass", "bad_ppm", "profile", "legacy", "no_reuse", "non_raw", "missing_windows",
    "missing_cache", "stale_cache", "missing_tic", "budget",
])
def test_pipeline_falls_back_before_replay(batch, monkeypatch, reason):
    run, traces, windows, params = batch
    files = traces.source.files
    first, last = files[0], files[-1]
    if reason == "serial":
        run.inner = 1
    elif reason == "single":
        del files[1:]
    elif reason == "duplicate":
        files.append(first)
    elif reason == "per_file":
        traces.axis = dict.fromkeys(files, traces.axis)
    elif reason == "other_axis":
        traces.axis.source = "uploaded_mz_list"
    elif reason == "logic":
        windows.logic = {"operator": "AND"}
    elif reason == "self_reference":
        windows.eic = traces
    elif reason == "lockmass":
        traces.source.lockmass = object()
    elif reason == "bad_ppm":
        traces.ppm = np.nan
    elif reason == "profile":
        traces.settings["extraction_method"] = "linear"
    elif reason == "legacy":
        traces.settings["centroid_match"] = "legacy_max"
    elif reason == "no_reuse":
        traces.settings["reuse_file_centroids"] = False
    elif reason == "non_raw":
        files[-1] = last.with_suffix(".mzML")
        run.native_frames[files[-1]] = run.native_frames.pop(last)
        windows.detected[files[-1]] = windows.detected.pop(last)
    elif reason == "missing_windows":
        del windows.detected[last]
    elif reason == "missing_cache":
        del run.native_frames[last]
    elif reason == "stale_cache":
        run.native_frames[last].source = object()
    elif reason == "missing_tic":
        run.native_frames[first].meta = run.native_frames[first].meta.drop(columns="tic")
    elif reason == "budget":
        run.trace_budget = len(run.native_frames[last].meta) * len(traces.axis.mz) * 4 - 1

    monkeypatch.setattr(_MemoryCache, "align", lambda *a, **k: pytest.fail("Unexpected replay"))
    initial = run.current_path, run.experiment, run.trace_budget
    assert pipeline.pipelined_denoise(*batch, report=lambda *a: pytest.fail("Unexpected progress")) is None
    assert not traces.frames and not traces.metadata
    assert initial == (run.current_path, run.experiment, run.trace_budget)


def test_pipeline_rejects_mismatched_frames_without_publishing_partial_results(batch):
    run, traces, windows, params = batch
    second = traces.source.files[1]
    windows.eic.metadata[second] = windows.eic.metadata[second].iloc[1:]
    with pytest.raises(ValueError, match="different frames"):
        pipeline.pipelined_denoise(*batch, report=lambda *args: None)
    assert not traces.frames and not traces.metadata
