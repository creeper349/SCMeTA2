"""Session-owned work that continues across Streamlit page reruns."""

from concurrent.futures import CancelledError
from pathlib import Path
from queue import Queue
from threading import Event, Lock, Thread
import traceback


class WorkerError(RuntimeError):
    def __init__(self, summary, traceback_text):
        super().__init__(summary)
        self.traceback_text = traceback_text


def error_summary(error):
    """Keep the original exception, its notes and the source of a chained failure."""
    if isinstance(error, WorkerError):
        return str(error)
    cause = traceback.TracebackException.from_exception(error)
    lines, frame = [], None
    while cause is not None:
        message = "".join(cause.format_exception_only()).strip()
        if message not in lines:
            lines.append(message)
        if cause.stack:
            frame = cause.stack[-1]
        cause = cause.__cause__ or (None if cause.__suppress_context__ else cause.__context__)
    if frame is not None:
        lines.append(f"{Path(frame.filename).name}:{frame.lineno} · {frame.name}")
    return "\n".join(lines)


class _Progress:
    """Only one of cancellation and result publication can win."""

    def __init__(self, emit):
        self.emit = emit
        self.cancelled = False
        self._closed = False
        self._lock = Lock()

    def cancel(self):
        with self._lock:
            if self._closed or self.cancelled:
                return False
            self.cancelled = True
            return True

    def close(self):
        with self._lock:
            self._closed = True
            return not self.cancelled

    def check(self):
        if self.cancelled:
            raise CancelledError()

    def __call__(self, fraction, message):
        self.check()
        if self.emit is not None:
            self.emit(float(fraction), str(message))


class BackgroundJob:
    def __init__(self, function, *, on_success=None, completed_step=None, task_index=None, title="任务"):
        events = self.events = Queue()
        self._progress = _Progress(lambda fraction, message: events.put((fraction, message)))
        self.done = Event()
        self.result = None
        self.error = None
        self.traceback = ""
        self.on_success = on_success
        self.completed_step = completed_step
        self.task_index = task_index
        self.title = title
        self.applied = False
        self.result_applied = False
        from contextvars import copy_context
        self.thread = Thread(target=copy_context().run, args=(self._run, function), daemon=True, name="scmm-analysis")

    def start(self):
        try:
            self.thread.start()
        except RuntimeError as exc:
            self._progress.close()
            self.record_error(exc)
            self.done.set()
        return self

    @property
    def cancelled(self):
        return self._progress.cancelled

    def cancel(self):
        return self._progress.cancel()

    def record_error(self, exc):
        self.error = exc
        self.traceback = exc.traceback_text if isinstance(exc, WorkerError) else "".join(traceback.format_exception(exc))

    def _run(self, function):
        try:
            self._progress.check()
            result = function(self._progress)
            if self._progress.close():
                self.result = result
        except BaseException as exc:
            if self._progress.close():
                self.record_error(exc)
        finally:
            self.done.set()


def run_processing_job(config, *, workflow, workflow_assets=None, progress_callback=None):
    """Run GUI extraction in a dedicated interpreter, isolated from the web server."""
    from ._processing_job import extract

    progress = progress_callback if isinstance(progress_callback, _Progress) else _Progress(progress_callback)
    return extract(config, workflow, workflow_assets or {}, progress)
