from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from scMM.background import BackgroundJob
from scMM.webapp import Terminal, _execute


def _broken_scan(progress):
    progress(.35, "[workflow:ref_2] Reference EIC: 6/100 · sample.mzML")
    try:
        raise TypeError("unknown Polarity")
    except TypeError as cause:
        error = RuntimeError("scan failed")
        if hasattr(error, "add_note"):
            error.add_note("sample.mzML · frame 57")
        raise error from cause


def test_error_survives_monitor_rerun_and_is_copyable():
    job = BackgroundJob(_broken_scan, task_index=0).start()
    assert job.done.wait(5)
    app = AppTest.from_file(Path(__file__).parents[1] / "scMM/webapp.py", default_timeout=30)
    app.session_state.background_job = job
    app.session_state.tasks = [dict(step="extraction", status="running", progress=0,
                                    message="Starting", substeps=[], log_start=1)]
    app.session_state.logs = ["earlier task"]
    app.run().run()
    assert not app.exception
    assert len(app.main.error) == 1
    summary = app.main.error[0].value
    for text in ("extraction", "35%", "ref_2", "Reference EIC", "sample.mzML", "RuntimeError: scan failed",
                 "TypeError: unknown Polarity", "test_terminal_errors.py", "运行记录"):
        assert text in summary
    if hasattr(RuntimeError(), "add_note"):
        assert "frame 57" in summary
    assert "earlier task" not in app.session_state.last_error_report
    assert job.traceback in app.session_state.last_error_report
    assert "ERROR" in app.main.code[-1].value.splitlines()[0]
    log = AppTest.from_string("from scMM.webapp import page_terminal; page_terminal()")
    for key in ("tasks", "logs", "last_error_report", "last_error_traceback"):
        log.session_state[key] = app.session_state[key]
    log.run()
    assert not log.exception
    assert log.code[-1].value.strip() == job.traceback.strip()
    log.button[0].click().run()
    assert not log.exception and len(log.code) == 1
    assert "last_error_report" not in log.session_state


def test_error_while_applying_result_has_its_own_stage(caplog):
    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    state = State(tasks=[], logs=[], completed_steps=set())
    ui = SimpleNamespace(session_state=state, error=Mock())
    terminal = Terminal(ui, Mock(), Mock(), Mock())

    def apply(_):
        raise ValueError("invalid result shape")

    _execute(ui, terminal, "train", lambda progress: 5, "train", on_success=apply)
    assert not state.completed_steps and state.background_job is None
    assert "接收任务结果" in state.last_error_report
    assert "ValueError: invalid result shape" in ui.error.call_args.args[0]
    assert "ValueError: invalid result shape" in caplog.text


def test_worker_start_failure_can_be_collected():
    job = BackgroundJob(lambda progress: None)
    job.thread.start = Mock(side_effect=RuntimeError("cannot start thread"))
    job.start()
    assert job.done.is_set() and isinstance(job.error, RuntimeError)
    assert "cannot start thread" in job.traceback
