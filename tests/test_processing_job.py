from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event

import numpy as np
import pytest

from scMM import _processing_job
from scMM.background import BackgroundJob, WorkerError, error_summary, run_processing_job
from scMM.file.data import CyESIData
from scMM.util.parallel import worker_count
from scMM.workflows import ProcessingConfig
from test_lockmass_eic import acquisition
from test_processing_graph import mz_workflow


def submit(config):
    workflow = mz_workflow()
    for node in workflow["nodes"]:
        if node["kind"] in {"eic", "denoise"}:
            # Exercise the one-shot runner. test_persistent_processing_job covers reuse.
            node["parameters"].update(file_workers=2, compute_threads=1)
    return BackgroundJob(lambda progress: run_processing_job(
        config, workflow=workflow, workflow_assets={"candidates": b"mz\n200\n210\n"},
        progress_callback=progress,
    )).start()


def test_extraction_job_loads_uploaded_axis_and_commits_after_success(tmp_path):
    sources = [tmp_path / "z.mzML", tmp_path / "a.mzML"]
    for source in sources:
        acquisition(source, drift=0)
    output = tmp_path / "单细胞 测试.h5ad"
    pdf = output.with_name(f"{output.stem}_quality.pdf")
    for p in (output, pdf):
        p.write_bytes(b"previous")
    job = submit(ProcessingConfig(list(map(str, sources)), output, [200.], feature_snr=0., create_qc=True))
    assert job.done.wait(60)
    assert job.error is None, job.traceback
    data, path, qc = job.result
    assert path == output and qc is None
    assert pdf.read_bytes() == b"previous"
    assert data.obs["source_file"].tolist() == ["z.mzML", "a.mzML"]
    assert data.uns["processing"]["file_workers"]["features"] == min(2, worker_count(0))
    np.testing.assert_array_equal(data.X, CyESIData.read(output).X)
    assert not job.cancel()
    messages = [text for _, text in job.events.queue]
    assert not any("PDF" in line for line in messages)
    assert any("[workflow:features]" in line for line in messages)
    assert not any(".scmm-output-" in line for line in messages)
    assert not list(tmp_path.glob(".scmm-output-*"))


def test_worker_failure_preserves_previous_outputs_and_traceback(tmp_path):
    source, output = tmp_path / "missing.mzML", tmp_path / "test.h5ad"
    output.write_bytes(b"previous")
    job = submit(ProcessingConfig(str(source), output, [200.]))
    assert job.done.wait(30)
    assert isinstance(job.error, WorkerError)
    assert "FileNotFoundError" in error_summary(job.error)
    assert "workflows.py" in job.traceback and "missing.mzML" in job.traceback
    assert output.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".scmm-output-*"))


def test_cancellation_stops_only_this_process_tree_and_cleans_scratch(tmp_path, monkeypatch):
    psutil = pytest.importorskip("psutil")
    script = """
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
request=json.load(sys.stdin.buffer)
work=Path(sys.argv[1])
assert Path(tempfile.gettempdir()).resolve() == work.resolve()
child=subprocess.Popen([sys.executable, "-c", "import time;time.sleep(45)"])
Path(request["config"]["output_path"]).write_bytes(b"partial")
(work / "pending.npy").write_bytes(b"partial")
with (work / "progress.jsonl").open("a") as stream:
    stream.write(json.dumps([0.2, f"{os.getpid()} {child.pid}"]) + "\\n")
time.sleep(45)
"""
    real_popen = subprocess.Popen
    def launch(cmd, **kwargs):
        assert cmd[1:3] == ["-m", "scMM._processing_job"]
        return real_popen([sys.executable, "-c", script, cmd[-1]], **kwargs)

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    output, qc = tmp_path / "out.h5ad", tmp_path / "out_quality.pdf"
    output.write_bytes(b"previous")
    qc.write_bytes(b"previous")
    job = None
    with real_popen([sys.executable, "-c", "import time;time.sleep(45)"]) as unrelated:
        try:
            monkeypatch.setattr(subprocess, "Popen", launch)
            job = submit(ProcessingConfig("x.mzML", output, [200.]))
            pids = job.events.get(timeout=15)[1].split()
            workers = [psutil.Process(int(pid)) for pid in pids]
            assert job.cancel()
            assert job.done.wait(10)
            assert job.cancelled and job.result is None and job.error is None
            assert not job.cancel()
            assert unrelated.poll() is None
            assert all(not p.is_running() or p.status() == psutil.STATUS_ZOMBIE for p in workers)
        finally:
            if job is not None and not job.done.is_set():
                job.cancel()
                job.done.wait(10)
            unrelated.kill()
    assert output.read_bytes() == qc.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {output, qc}


def test_cancellation_before_publishing_keeps_both_files(tmp_path, monkeypatch):
    reading, release = Event(), Event()
    def prepare(request, scratch, progress):
        staged = Path(request["config"]["output_path"])
        staged.write_bytes(b"replacement")
        staged.with_name("out_quality.pdf").write_bytes(b"replacement")

    def read(_):
        reading.set()
        release.wait(5)
        return object()

    monkeypatch.setattr(_processing_job, "_run_worker", prepare)
    monkeypatch.setattr(CyESIData, "read", read)
    output, qc = tmp_path / "out.h5ad", tmp_path / "out_quality.pdf"
    output.write_bytes(b"previous")
    qc.write_bytes(b"previous")
    job = submit(ProcessingConfig("x.mzML", output, [200.]))
    try:
        assert reading.wait(5)
        assert job.cancel()
    finally:
        release.set()
    assert job.done.wait(5) and job.cancelled
    assert job.error is None and job.result is None
    assert output.read_bytes() == qc.read_bytes() == b"previous"


def test_publication_leaves_existing_pdf_untouched_if_h5ad_cannot_be_replaced(tmp_path, monkeypatch):
    def prepare(request, scratch, progress):
        assert "create_qc" not in request["config"]
        Path(request["config"]["output_path"]).write_bytes(b"replacement")

    monkeypatch.setattr(_processing_job, "_run_worker", prepare)
    monkeypatch.setattr(CyESIData, "read", lambda _: object())
    target = tmp_path / "out.h5ad"
    target.mkdir()
    (tmp_path / "out_quality.pdf").write_bytes(b"previous")
    with pytest.raises(OSError):
        run_processing_job(ProcessingConfig("x.mzML", target, [200.], create_qc=True), workflow=None)
    assert (tmp_path / "out_quality.pdf").read_bytes() == b"previous"
    assert not list(tmp_path.glob(".scmm-output-*"))


@pytest.mark.parametrize("checkpoint", [True, False])
def test_cooperative_cancel_suppresses_results_even_without_another_progress_event(checkpoint):
    ready, release = Event(), Event()
    side_effects = []
    def calculate(progress):
        ready.set()
        release.wait(5)
        if checkpoint:
            progress(.75, "step")
            side_effects.append(True)
        return 42

    job = BackgroundJob(calculate).start()
    try:
        assert ready.wait(5)
        assert job.cancel()
    finally:
        release.set()
    assert job.done.wait(5)
    assert job.cancelled and job.result is None and job.error is None
    assert not side_effects


def test_stop_button_cancels_job_without_applying_result_or_completing_step():
    from streamlit.testing.v1 import AppTest

    release = Event()
    received = []

    def calculate(progress):
        progress(.2, "calculation")
        release.wait(60)
        progress(.7, "late update")
        return "new"

    job = BackgroundJob(calculate, on_success=received.append, completed_step="analysis", task_index=0).start()
    try:
        app = AppTest.from_file(Path(__file__).parents[1] / "scMM/webapp.py", default_timeout=30)
        app.session_state.background_job = job
        app.session_state.tasks = [dict(step="test", status="running", progress=0, message="running", substeps=[])]
        app.run()
        assert not app.exception and not app.button(key="scmm_stop_job").disabled
        app.button(key="scmm_stop_job").click().run()
        assert job.cancelled and app.button(key="scmm_stop_job").disabled
        release.set()
        assert job.done.wait(5)
        app.run()
        assert not app.exception and app.button(key="scmm_stop_idle").disabled
        assert not received and app.session_state.background_job is None
        assert "analysis" not in app.session_state.completed_steps
        assert app.session_state.tasks[0]["status"] == "cancelled"
        assert app.session_state.tasks[0]["progress"] == 20
    finally:
        release.set()
