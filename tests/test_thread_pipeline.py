from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scMM.file import compute, graph_processing, raw_batch
from scMM.processing_graph import workflow_template
from scMM.workflows import ProcessingConfig, run_processing
from test_file_workers import inputs


def test_node_budget(monkeypatch):
    monkeypatch.setattr(compute, "_cores", lambda: 16)
    monkeypatch.setattr(compute, "worker_count", lambda _: 32)
    monkeypatch.setattr(compute, "available_bytes", lambda: 32 << 30)
    assert [compute.thread_limit(0, p) for p in (1, 2, 4, 8)] == [8, 4, 2, 1]
    assert compute.thread_limit(16, 4, concurrent=4) == 4
    assert compute.denoise_threads(dict(feature_block_size=256, compute_threads=8), 2, 512, 1000) == 2
    monkeypatch.setattr(compute, "available_bytes", lambda: 128 << 20)
    assert compute.thread_limit(6, 4) == 1


@pytest.mark.parametrize("workers,execution,inline", [(1, "inline", True), (2, "auto", True),
                                                       (2, "separate", False), (1, "low", False)])
def test_graph_quantification_matches_full_trace_path(tmp_path, workers, execution, inline, monkeypatch):
    options = inputs(tmp_path)
    graph = workflow_template("cells")
    expected = run_processing(ProcessingConfig(**options, output_path=tmp_path / "original.h5ad", parallel_workers=1),
                              workflow=graph)[0]
    for node in graph["nodes"]:
        params = node["parameters"]
        if node["kind"] in {"eic", "sum_spectra", "denoise"}:
            params["file_workers"] = workers
            params["compute_threads"] = 2
        if node["kind"] == "denoise":
            params["denoise_execution"] = execution if execution != "low" else "auto"
        if node["kind"] == "pick_mz":
            params["compute_threads"] = 2
    if execution == "low":
        monkeypatch.setattr(graph_processing, "available_bytes", lambda: 0)
    events = []
    actual = run_processing(ProcessingConfig(**options, output_path=tmp_path / "actual.h5ad"), workflow=graph,
                            progress_callback=lambda v, m: events.append((v, m)))[0]
    assert any("开始就地降噪" in m for _, m in events) == inline
    assert np.all(np.diff([v for v, _ in events]) >= -1e-8)
    pd.testing.assert_frame_equal(actual.obs, expected.obs, check_exact=True)
    pd.testing.assert_frame_equal(actual.var, expected.var, check_exact=True)
    np.testing.assert_array_equal(actual.X, expected.X, strict=True)
    for k in expected.layers:
        np.testing.assert_array_equal(actual.layers[k], expected.layers[k], strict=True)
    counts = actual.uns["processing"]["compute_threads"]
    assert set(counts) == {"reference_eic", "spectrum", "candidates", "features", "denoise"}
    assert all(1 <= n <= 2 for n in counts.values())


def test_compute_switches_override_legacy_worker_count(tmp_path, monkeypatch):
    from scMM.processing_graph import THREADED_NODES, uses_compute_threads

    options = inputs(tmp_path)
    options["input_path"] = options["input_path"][0]
    graph = workflow_template("cells")
    assert uses_compute_threads(graph["nodes"])
    monkeypatch.setattr(compute, "worker_count", lambda _: 8)
    monkeypatch.setattr(compute, "_cores", lambda: 8)
    monkeypatch.setattr(compute, "available_bytes", lambda: 8 << 30)
    for node in graph["nodes"]:
        if node["kind"] in THREADED_NODES:
            node["parameters"]["compute_threads"] = 1
    assert not uses_compute_threads(graph["nodes"])
    config = ProcessingConfig(**options, output_path=tmp_path / "switch.h5ad", parallel_workers=4)
    baseline = run_processing(config, workflow=graph)[0]
    assert set(baseline.uns["processing"]["compute_threads"].values()) == {1}

    for node in graph["nodes"]:
        if node["kind"] not in THREADED_NODES:
            continue
        node["parameters"]["compute_threads"] = 0
        actual = run_processing(config, workflow=graph)[0]
        counts = actual.uns["processing"]["compute_threads"]
        assert {k for k, v in counts.items() if v > 1} == {node["id"]}
        np.testing.assert_array_equal(actual.X, baseline.X, strict=True)
        np.testing.assert_array_equal(actual.layers["feature_snr"], baseline.layers["feature_snr"], strict=True)
        node["parameters"]["compute_threads"] = 1


def test_worker_exit_without_pipe_eof_reports_source(monkeypatch, tmp_path):
    from multiprocessing import Pipe
    from scMM.file import file_workers

    path = tmp_path / "lost.raw"
    pool = file_workers.FileWorkers(ProcessingConfig([path], "unused.h5ad", [200.]), tmp_path)
    proc = SimpleNamespace(is_alive=lambda: False, pid=42, exitcode=1)
    parent, peer = Pipe()
    with parent, peer:
        pool.slots = [(parent, proc)]
        monkeypatch.setattr(file_workers, "wait", lambda active, timeout: [])
        with pytest.raises(RuntimeError, match=r"lost\.raw .*PID 42, exit code 1"):
            pool.execute("_trace_file", {path: ()}, 1, None, SimpleNamespace())


def test_background_tic_reads_only_missing_selected_range(monkeypatch):
    calls = []

    class Reader:
        def ReadProfiles(self, scans, profile):
            calls.append((scans, profile))
            return SimpleNamespace(Numbers=scans, Tic=np.array(scans, dtype=np.float32))

        def Dispose(self):
            calls.append("closed")

    exp = object.__new__(raw_batch.RawExperiment)
    exp._v12, exp._pending_tic = True, None
    exp.numbers = np.arange(10, 20)
    exp.rt = np.arange(10.)
    exp.levels = np.ones(10, dtype=int)
    exp.levels[3] = 2
    exp.tic = np.full(10, np.nan)
    exp.tic[5] = 100
    exp.metadata = {"path": "test.raw"}
    monkeypatch.setattr(raw_batch, "_reader_type", lambda v12: lambda *args: Reader())
    assert exp.start_tic({1, 6}, 2, include_ms2=False, frame_range=(1, 7), rt_range=(2., 8.))
    exp.finish_tic()
    assert calls == [([12, 14, 17], False), "closed"]
    np.testing.assert_array_equal(exp.tic, [np.nan, np.nan, 12, np.nan, 14, 100, np.nan, 17, np.nan, np.nan])
