import json
from multiprocessing import active_children

import numpy as np
import pandas as pd
import pytest

from scMM.file.file_workers import FileWorkers
from scMM.file.graph_job import _start_workers
from scMM.processing_graph import execution_order, workflow_template
from scMM.workflows import ProcessingConfig, run_processing
from test_lockmass_eic import acquisition


def inputs(tmp_path):
    paths = [tmp_path / f"{stem}.mzML" for stem in ("z", "a", "b")]
    for i, path in enumerate(paths):
        acquisition(path, drift=8, extra=i > 0, apex=7 + 4*i)
    return dict(input_path=list(map(str, paths)), reference_mz=[200.], mz_min=198., mz_max=212.,
                cell_threshold=3., feature_snr=0., ms_peak_snr_threshold=0., baseline_window=9,
                noise_window=11, feature_block_size=1, create_qc=False,
                file_ranges={str(paths[1]): {"frame_range": [2, 60]}}, lockmass={"mz": [150.]})


@pytest.mark.parametrize("template", ["cells", "all", "independent", "union"])
def test_by_file_matches_serial_and_preserves_input_order(tmp_path, template):
    options = inputs(tmp_path)
    graph = workflow_template(template)
    serial, *_ = run_processing(ProcessingConfig(**options, output_path=tmp_path / "serial.h5ad"), workflow=graph)
    for node in graph["nodes"]:
        if node["kind"] in {"eic", "sum_file_spectra", "sum_spectra", "denoise"}:
            node["parameters"]["file_workers"] = 2
    calls = []
    data, *_ = run_processing(ProcessingConfig(**options, output_path=tmp_path / "parallel.h5ad"),
                              workflow=graph, progress_callback=lambda v, m: calls.append((v, m)))
    pd.testing.assert_frame_equal(data.obs, serial.obs)
    pd.testing.assert_frame_equal(data.var, serial.var)
    np.testing.assert_array_equal(data.X, serial.X)
    for key in serial.layers:
        np.testing.assert_array_equal(data.layers[key], serial.layers[key])
    for key, spectrum in serial.uns["summed_spectra"].items():
        np.testing.assert_array_equal(data.uns["summed_spectra"][key]["intensity"], spectrum["intensity"])
    for key, record in serial.uns["lockmass"]["files"].items():
        np.testing.assert_array_equal(data.uns["lockmass"]["files"][key]["shift_ppm"], record["shift_ppm"])
    assert np.all(np.diff([v for v, m in calls]) >= -1e-8)
    assert not [p for p in active_children() if p.name == "scmeta-file"]


def test_independent_worker_limits_cache_and_serial_fallback(tmp_path, monkeypatch):
    cfg = inputs(tmp_path)
    graph = workflow_template("cells")
    limits = {"reference_eic": 0, "spectrum": 3, "features": 3, "denoise": 1}
    monkeypatch.setattr("scMM.file.file_workers.automatic_limit", lambda files: 3)
    monkeypatch.setattr("scMM.file.file_workers.worker_count", lambda _: 3)
    for node in graph["nodes"]:
        if node["id"] in limits:
            node["parameters"]["file_workers"] = limits[node["id"]]
    messages = []
    data, *_ = run_processing(ProcessingConfig(**cfg, output_path=tmp_path / "mixed.h5ad"), workflow=graph,
                              progress_callback=lambda v, m: messages.append(m))
    assert data.uns["processing"]["file_workers"] == {**limits, "reference_eic": 3}
    settings = json.loads(data.uns["processing_workflow"])["effective_node_parameters"]
    assert {node: settings[node]["file_workers"] for node in limits} == limits
    assert sum("读取质谱文件" in m for m in messages) == 3
    assert FileWorkers(ProcessingConfig(**cfg, output_path="test.h5ad"), tmp_path).limit(4, ["one"]) == 1


def test_file_worker_failure_identifies_source_and_releases_workers(tmp_path):
    cfg = inputs(tmp_path)
    (tmp_path / "a.mzML").write_text("<not-xml", encoding="utf-8")
    graph = workflow_template("cells")
    next(n for n in graph["nodes"] if n["id"] == "reference_eic")["parameters"]["file_workers"] = 2
    output = tmp_path / "fail.h5ad"
    with pytest.raises(RuntimeError, match="a.mzML"):
        run_processing(ProcessingConfig(**cfg, output_path=output), workflow=graph)
    assert not output.exists()
    assert not [p for p in active_children() if p.name == "scmeta-file"]


@pytest.mark.parametrize("requested,selected,expected", [(1, 3, []), (4, 1, []), (4, 2, [2]), (0, 3, [2])])
def test_early_start_respects_first_node_and_selected_files(tmp_path, monkeypatch, requested, selected, expected):
    files = [tmp_path / f"{i}.raw" for i in range(3)]
    graph = workflow_template("cells")
    nodes = {node["id"]: node["parameters"] for node in graph["nodes"]}
    nodes["frames"]["files"] = list(map(str, files[:selected]))
    nodes["reference_eic"]["file_workers"] = requested
    nodes["features"]["file_workers"] = 4
    workers = FileWorkers(ProcessingConfig(files, "out.h5ad", [200.]), tmp_path)
    starts = []
    monkeypatch.setattr(workers, "resize", starts.append)
    monkeypatch.setattr("scMM.file.file_workers.worker_count", lambda _: 4)
    monkeypatch.setattr("scMM.file.file_workers.automatic_limit", lambda _: 2)
    _start_workers(workers, execution_order(graph), files, {}, batch=True)
    assert starts == expected


def test_worker_teardown_starts_before_saving_and_finishes_on_save_failure(tmp_path, monkeypatch):
    from scMM.file.data import CyESIData

    cfg = inputs(tmp_path)
    graph = workflow_template("cells")
    graph["nodes"] = [dict(n, parameters={**n["parameters"], "file_workers": 2})
                      if n["kind"] in {"eic", "sum_spectra", "denoise"} else n for n in graph["nodes"]]
    stopped = []
    stop = FileWorkers.request_stop

    def request_stop(pool):
        stop(pool)
        if pool.slots:
            stopped.append(all(channel.closed for channel, _ in pool.slots))

    def save(data, path):
        assert stopped == [True]
        raise OSError("test write error")

    monkeypatch.setattr(FileWorkers, "request_stop", request_stop)
    monkeypatch.setattr(CyESIData, "save", save)
    with pytest.raises(OSError, match="test write error"):
        run_processing(ProcessingConfig(**cfg, output_path=tmp_path / "fail.h5ad"), workflow=graph)
    assert not [p for p in active_children() if p.name == "scmeta-file"]
