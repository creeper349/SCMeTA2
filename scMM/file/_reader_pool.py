"""A small per-interpreter pool of Thermo readers, independent of the GUI entry point."""
import atexit
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock, Timer

import numpy as np

log = logging.getLogger(__name__)


def process_limit():
    setting = os.environ.get("SCMETA_RAW_PROCESSES", "4")
    return max(1, min(4, int(setting))) if setting in ("1", "2", "3", "4") else 4


def send(stream, message, arrays=()):
    # A private pipe. Never unpickle data or round floating point vectors via text.
    vectors = [np.ascontiguousarray(a) for a in arrays]
    message["vectors"] = [(a.dtype.str, a.size) for a in vectors]
    stream.write((json.dumps(message, ensure_ascii=True) + "\n").encode("ascii"))
    for array in vectors:
        stream.write(memoryview(array).cast("B"))
    stream.flush()


def receive(stream):
    header = stream.readline()
    if not header:
        raise EOFError("Thermo worker stopped")
    return json.loads(header)


def receive_vector(stream, dtype, size):
    if dtype not in ("<i4", "<i8", "<f4", "<f8") or size < 0:
        raise ValueError("Invalid RAW vector")
    vector = np.empty(size, dtype=dtype)
    if stream.readinto(vector) != vector.nbytes:
        raise EOFError("Truncated RAW vector")
    return vector


class _Worker:
    def __init__(self):
        # Do not re-execute the user's main module or the Streamlit script on Windows.
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-m", "scMM.file._reader_worker"],
            cwd=str(Path(__file__).resolve().parents[2]),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.broken = False

    def call(self, op, **args):
        if self.broken:
            raise RuntimeError("Reader unavailable")
        # One borrower per process, including during exceptions and timeouts.
        timer = Timer(600, self.process.kill)
        timer.daemon = True
        timer.start()
        try:
            send(self.process.stdin, dict(op=op, **args))
            header = receive(self.process.stdout)
            if "error" in header:
                raise RuntimeError(header["error"])
            arrays = [receive_vector(self.process.stdout, dtype, size)
                      for dtype, size in header["vectors"]]
            return header, arrays
        except BaseException:
            self.broken = True
            raise
        finally:
            timer.cancel()
            timer.join()

    def signal_stop(self):
        proc = self.process
        if self.broken and proc.poll() is None:
            proc.kill()
        try:
            proc.stdin.close()  # signals EOF even if no file is currently open
        except OSError:
            pass

    def stop(self):
        proc = self.process
        self.signal_stop()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        finally:
            proc.stdout.close()


class ReaderPool:
    def __init__(self):
        self.lock = Lock()
        self.idle = []
        self.busy = set()

    def warmup(self, count):
        """Start interpreters during CLI setup, before any file is handed to them."""
        with self.lock:
            try:
                while len(self.idle) + len(self.busy) < min(count, process_limit()):
                    self.idle.append(_Worker())
            except OSError:
                log.debug("RAW preloading unavailable", exc_info=True)

    def acquire(self):
        with self.lock:
            if len(self.busy) >= process_limit():
                return None  # another batch is active, use in-process processing
            while self.idle:
                worker = self.idle.pop()
                if worker.process.poll() is None:
                    break
                worker.stop()
            else:
                worker = _Worker()
            self.busy.add(worker)
            return worker

    def release(self, worker):
        with self.lock:
            self.busy.remove(worker)
            if not worker.broken and worker.process.poll() is None:
                self.idle.append(worker)
                return
        worker.stop()

    def shutdown(self):
        with self.lock:
            workers, self.idle = self.idle, []
        for worker in workers:
            worker.signal_stop()
        for worker in workers:
            worker.stop()


pool = ReaderPool()
atexit.register(pool.shutdown)


class ProcessReader:
    def __init__(self, worker, store, workers):
        self.worker, self.store, self.workers = worker, store, workers
        self.pid = worker.process.pid
        self.used_lite = False

    def read(self, targets, ppm):
        from ._shared_raw import make_tables
        store = self.store
        response, arrays = self.worker.call(
            "read", path=str(store.path.resolve()), dest=str(store.file.resolve()),
            workers=self.workers, version=store.version, target=float(targets[0]),
            ppm=float(ppm), mode=os.getenv("SCMETA_RAW_READER", "auto"),
            bounds=list(map(float, store.source.bounds)), resolution=float(store.source.resolution))
        self.used_lite = response["lite"]
        return make_tables(store, targets, response["info"], *arrays)

    def sum(self, selected, frames, points, include_tic):
        if not self.store.matches(frames):
            raise ValueError(f"RAW changed while processing {self.store.path.name}.")
        try:
            _, arrays = self.worker.call("sum", selected=list(map(int, selected)),
                                         points=float(points), tic=bool(include_tic))
            if arrays:
                return arrays[0], arrays[1], arrays[2] if include_tic else None
        except Exception:
            log.warning("Retrying profile sum locally for %s", self.store.path, exc_info=True)
        return None

    def close(self):
        worker, self.worker = self.worker, None
        if worker is None:
            return
        try:
            if not worker.broken:
                worker.call("close")
        except Exception:
            worker.broken = True
            log.debug("Worker shutdown after reader close error", exc_info=True)
        finally:
            pool.release(worker)

