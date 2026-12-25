from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
from time import monotonic, sleep

import numpy as np
import pytest

from scMM import _processing_job as worker
from scMM.background import BackgroundJob, WorkerError, run_processing_job
from scMM.file.data import CyESIData
from scMM.util.parallel import worker_count
from scMM.workflows import ProcessingConfig
from test_lockmass_eic import acquisition
from test_processing_graph import mz_workflow


@pytest.fixture(autouse=True)
def isolate_worker():
    worker._shutdown()
    yield
    worker._shutdown()


def submit(inputs, output, axis=210., threads=2):
    workflow = mz_workflow()
    for node in workflow["nodes"]:
        if node["kind"] in {"eic", "denoise"}:
            node["parameters"].update(file_workers=2, compute_threads=threads)
    config = ProcessingConfig(inputs, output, [200.], feature_snr=0., create_qc=False)
    assets = {"candidates": f"mz\n200\n{axis}\n".encode()}
    return BackgroundJob(lambda progress: run_processing_job(
        config, workflow=workflow, workflow_assets=assets, progress_callback=progress,
    )).start()


def finish(job):
    assert job.done.wait(60)
    assert job.error is None, job.traceback
    data, path, qc = job.result
    assert qc is None
    np.testing.assert_array_equal(data.X, CyESIData.read(path).X)
    return data


def test_reuses_worker_with_new_assets_and_files_then_discards_on_failure(tmp_path):
    psutil = pytest.importorskip("psutil")
    first = [tmp_path / f"first{i}.mzML" for i in range(2)]
    second = [tmp_path / f"next{i}.mzML" for i in range(2)]
    for path in first:
        acquisition(path, drift=0)
    for path in second:
        acquisition(path, drift=0, local_mz=212.)
    a = finish(submit(first, tmp_path / "a.h5ad"))
    service = worker._service
    process = psutil.Process(service.process.pid)
    readers = set(process.children())
    job = submit(second, tmp_path / "b.h5ad", axis=212., threads=0)
    b = finish(job)
    assert worker._service is service and service.process.poll() is None
    if worker_count(0) > 1:
        assert len(readers) >= 2 and readers == set(process.children())
    assert set(a.obs["source_file"]) == {p.name for p in first}
    assert set(b.obs["source_file"]) == {p.name for p in second}
    assert not a.var_names.equals(b.var_names)
    assert not any("first0.mzML" in message for _, message in job.events.queue)
    assert not list(service.root.glob("scmm-workflow-*"))
    output = tmp_path / "keep.h5ad"
    output.write_bytes(b"previous")
    failed = submit(tmp_path / "not-found.mzML", output)
    assert failed.done.wait(30)
    assert isinstance(failed.error, WorkerError) and "not-found.mzML" in failed.traceback, failed.traceback
    assert worker._service is None and service.process.poll() is not None
    assert not service.root.exists() and output.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".scmm-output-*"))


def test_interpreter_exit_releases_coordinator():
    script = """
from scMM import _processing_job as w
with w._runner({"nodes":[{"parameters":{"compute_threads":2}}]}):
    print(w._service.root)
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          timeout=20, check=True)
    root = Path(proc.stdout.strip())
    assert root.name.startswith("scmm-service-") and not root.exists()
    assert "Traceback" not in proc.stderr


def test_idle_worker_expires_and_serial_job_uses_original_runner(tmp_path, monkeypatch):
    with worker._runner({"nodes": [{"parameters": {"compute_threads": 1}}]}) as run:
        assert run is worker._run_worker and worker._service is None
    monkeypatch.setattr(worker, "_IDLE_SECONDS", .3)
    path = tmp_path / "single.mzML"
    acquisition(path, drift=0)
    finish(submit(path, tmp_path / "out.h5ad"))
    service = worker._service
    deadline = monotonic() + 10
    while service.root.exists() and monotonic() < deadline:
        sleep(.05)
    assert service.process.poll() is not None and not service.root.exists()
    assert worker._service is None


def test_cancel_isolated_service_tree_and_preserve_existing_output(tmp_path, monkeypatch):
    psutil = pytest.importorskip("psutil")
    script = """
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
work = Path(json.loads(sys.stdin.buffer.readline()))
request = json.loads((work / "request.json").read_bytes())
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(45)"])
Path(request["config"]["output_path"]).write_bytes(b"partial")
Path(tempfile.gettempdir(), "pending.npy").write_bytes(b"partial")
with (work / "progress.jsonl").open("a") as stream:
    stream.write(json.dumps([0.2, f"{os.getpid()} {child.pid}"]) + "\\n")
time.sleep(45)
"""
    popen = subprocess.Popen

    def launch(cmd, **kwargs):
        assert cmd[-1] == "--serve"
        return popen([sys.executable, "-c", script], **kwargs)

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(subprocess, "Popen", launch)
    output = tmp_path / "out.h5ad"
    output.write_bytes(b"previous")
    job = submit("x.mzML", output)
    try:
        pids = job.events.get(timeout=15)[1].split()
        processes = [psutil.Process(int(pid)) for pid in pids]
        with worker._runner({"nodes": [{"parameters": {"compute_threads": 2}}]}) as run:
            assert run is worker._run_worker
    finally:
        job.cancel()
        assert job.done.wait(10)
    assert job.cancelled and job.result is None and job.error is None
    assert all(not p.is_running() or p.status() == psutil.STATUS_ZOMBIE for p in processes)
    assert worker._service is None
    assert set(tmp_path.iterdir()) == {output} and output.read_bytes() == b"previous"


def test_cancel_during_readback_discards_service_before_publication(tmp_path, monkeypatch):
    source, output = tmp_path / "data.mzML", tmp_path / "out.h5ad"
    acquisition(source, drift=0)
    output.write_bytes(b"previous")
    reading, release = Event(), Event()

    def pause(_):
        reading.set()
        release.wait(5)

    monkeypatch.setattr(CyESIData, "read", pause)
    job = submit(source, output)
    try:
        assert reading.wait(30)
        assert job.cancel()
    finally:
        release.set()
    assert job.done.wait(10) and job.cancelled
    assert worker._service is None and output.read_bytes() == b"previous"
