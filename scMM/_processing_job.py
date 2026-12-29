"""Isolated GUI extraction with per-run staging and optional worker reuse."""
import atexit
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Timer, current_thread
from time import sleep
import traceback

from .background import WorkerError, error_summary


@contextmanager
def _worker_tree(process):
    if os.name == "nt":
        import ctypes
        from ctypes.wintypes import HANDLE

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = HANDLE
        job = HANDLE(kernel.CreateJobObjectW(None, None))
        try:
            if not job or not kernel.AssignProcessToJobObject(job, HANDLE(process._handle)):
                raise ctypes.WinError(ctypes.get_last_error())
            yield
        finally:
            if job:
                kernel.TerminateJobObject(job, 1)
                kernel.CloseHandle(job)
            if process.poll() is None:
                process.kill()
    else:
        try:
            yield
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)


@contextmanager
def _workspace(prefix, directory=None):
    work = TemporaryDirectory(prefix=prefix, dir=directory)
    try:
        yield Path(work.name)
    finally:
        # After TerminateJobObject, Windows may still be releasing inherited file handles.
        for attempt in range(101):
            try:
                work.cleanup()
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) != 32 or attempt == 100:
                    raise
                sleep(.01)


def _events(stream, progress):
    for line in iter(stream.readline, b""):
        if not line.endswith(b"\n"):
            stream.seek(-len(line), 1)
            break
        progress(*json.loads(line))


@contextmanager
def _launch(root, *, service=False):
    path = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[1]), os.getenv("PYTHONPATH"))))
    env = dict(os.environ, PYTHONPATH=path, PYTHONUTF8="1", TEMP=str(root), TMP=str(root), TMPDIR=str(root))
    env.pop("SCMM_RAW_READER", None)
    env.update(SCMM_SPECTRA_BACKEND="native", SCMM_V12="1", SCMETA_DENOISE="asm")
    cmd = [sys.executable, "-m", "scMM._processing_job", "--serve" if service else str(root)]
    windows = os.name == "nt"
    with (root / "console.log").open("wb") as log:
        with subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=not windows,
                              creationflags=subprocess.CREATE_NO_WINDOW if windows else 0) as process:
            with _worker_tree(process):
                yield process


def _run_worker(request, scratch, progress):
    progress.check()
    with _launch(scratch) as process:
        _execute(process, request, scratch, progress)


def _execute(process, request, scratch, progress, service_root=None):
    payload = json.dumps(request, default=os.fspath).encode("utf-8")
    done = scratch / "done"
    output = scratch / "console.log"
    start = 0
    if service_root is not None:
        (scratch / "request.json").write_bytes(payload)
        payload = json.dumps(str(scratch)).encode("utf-8") + b"\n"
        output = service_root / "console.log"
        start = output.stat().st_size
    progress.check()
    with (scratch / "progress.jsonl").open("w+b") as events:
        process.stdin.write(payload)
        if service_root is None:
            process.stdin.close()
        else:
            process.stdin.flush()
        while process.poll() is None and (service_root is None or not done.exists()):
            progress.check()
            _events(events, progress)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=.1)
        progress.check()
        _events(events, progress)
    error = scratch / "error.json"
    if error.exists():
        raise WorkerError(*json.loads(error.read_bytes()))
    if process.returncode or (service_root is not None and not done.exists()):
        with output.open("rb") as stream:
            stream.seek(max(start, output.stat().st_size - 4096))
            details = stream.read().decode("utf-8", errors="replace")
        message = f"Extraction process exited with code {process.returncode}"
        raise WorkerError(message, details or message)


class _Coordinator:
    def __init__(self):
        with ExitStack() as stack:
            self.root = stack.enter_context(_workspace("scmm-service-"))
            self.process = stack.enter_context(_launch(self.root, service=True))
            self.resources = stack.pop_all()

    def run(self, request, scratch, progress):
        _execute(self.process, request, scratch, progress, self.root)

    def close(self, graceful=False):
        if graceful:
            with suppress(OSError, subprocess.TimeoutExpired):
                self.process.stdin.close()
                self.process.wait(timeout=5)
        self.resources.close()


_IDLE_SECONDS = 60
_lease = Lock()
_service = None
_idle = None


def _shutdown(graceful=False):
    global _service, _idle
    if _idle is not None:
        _idle.cancel()
        _idle = None
    if _service is not None:
        service, _service = _service, None
        service.close(graceful)


def _expire():
    with _lease:
        if _idle is current_thread():
            _shutdown(graceful=True)


@contextmanager
def _runner(workflow, default=None):
    from .processing_graph import uses_compute_threads

    global _service, _idle
    threaded = isinstance(workflow, dict) and uses_compute_threads(workflow.get("nodes", ()), default)
    # A simultaneous GUI session gets its own tree, including its own stop button.
    if not threaded or not _lease.acquire(blocking=False):
        yield _run_worker
        return
    try:
        if _idle is not None:
            _idle.cancel()
            _idle = None
        if _service is not None and _service.process.poll() is not None:
            _shutdown()
        if _service is None:
            _service = _Coordinator()
            # Run before TemporaryDirectory's interpreter-exit finalizer.
            atexit.unregister(_shutdown)
            atexit.register(_shutdown)
        yield _service.run
        _idle = Timer(_IDLE_SECONDS, _expire)
        _idle.daemon = True
        _idle.start()
    except BaseException:
        _shutdown()
        raise
    finally:
        _lease.release()


def extract(config, workflow, assets, progress):
    from .workflow.registry import packages
    from .processing_graph import execution_order
    from contextlib import nullcontext
    from .file.data import CyESIData

    output = Path(config.output_path).expanduser()
    if output.suffix.lower() != ".h5ad":
        output = output.with_suffix(".h5ad")
    output.parent.mkdir(parents=True, exist_ok=True)
    with _workspace("scmm-job-") as scratch, _workspace(".scmm-output-", output.parent) as stage:
        staged = stage.resolve() / output.name
        for index, content in enumerate(assets.values()):
            (scratch / f"asset-{index}").write_bytes(content)
        request = dict(config=asdict(replace(config, output_path=str(staged))), workflow=workflow,
                       assets=list(assets), destination=str(output.parent.resolve()))
        archives = packages(n for n, _ in execution_order(workflow)) if workflow and workflow.get("nodes") else ()
        if archives:
            request["plugin_count"] = len(archives)
            for index, content in enumerate(archives):
                (scratch / f"plugin-{index}.zip").write_bytes(content)
        with nullcontext(_run_worker) if archives else _runner(workflow, config.parallel_workers) as run:
            run(request, scratch, progress)
            progress.check()
            data = CyESIData.read(staged)
            progress.close()
            progress.check()
            staged.replace(output)
    return data, output, None


def _main(scratch, *, service=False):
    try:
        request = json.loads((scratch / "request.json").read_bytes()) if service else json.load(sys.stdin.buffer)
        from .workflows import ProcessingConfig, run_processing

        config = ProcessingConfig(**request["config"])
        if count := request.get("plugin_count"):
            from .workflow.registry import restore
            restore((scratch / f"plugin-{i}.zip").read_bytes() for i in range(count))
        stage = str(Path(config.output_path).parent)
        assets = {key: (scratch / f"asset-{i}").read_bytes() for i, key in enumerate(request["assets"])}
        with (scratch / "progress.jsonl").open("a", encoding="utf-8", buffering=1) as events:
            def report(fraction, message):
                text = message.replace(stage, request["destination"])
                events.write(json.dumps((float(fraction), text)) + "\n")

            run_processing(config, workflow=request["workflow"], workflow_assets=assets, progress_callback=report)
    except BaseException as exc:
        details = [error_summary(exc), traceback.format_exc()]
        (scratch / "error.json").write_text(json.dumps(details), encoding="utf-8")
        return 1
    return 0


def _serve():
    from .file.file_workers import enable_reader_pool, shutdown_reader_pool

    enable_reader_pool()
    try:
        for line in sys.stdin.buffer:
            scratch = Path(json.loads(line))
            code = _main(scratch, service=True)
            sys.stdout.flush()
            sys.stderr.flush()
            (scratch / "done").touch()
            if code:
                return code
    finally:
        shutdown_reader_pool()
    return 0


if __name__ == "__main__":
    sys.exit(_serve() if sys.argv[1] == "--serve" else _main(Path(sys.argv[1])))
