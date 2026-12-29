"""File-affine, workflow-scoped workers for independent spectra and EIC calculations."""
from dataclasses import replace
from multiprocessing import get_context
from multiprocessing.connection import wait
import logging
import os
import traceback

from ..util.parallel import worker_count


# Only the isolated, single-request-at-a-time GUI service opts in.
_idle_readers = None


def enable_reader_pool():
    global _idle_readers
    if _idle_readers is None:
        _idle_readers = []


def shutdown_reader_pool():
    global _idle_readers
    idle, _idle_readers = _idle_readers or [], None
    for channel, proc in idle:
        try:
            channel.send(None)
        except OSError:
            pass
        channel.close()
    for _, proc in idle:
        proc.join(timeout=5)
        if proc.is_alive():
            proc.terminate()
            proc.join()
        proc.close()


def automatic_limit(files):
    """Leave headroom for the coordinator, the OS, and transient array allocations."""
    try:
        import psutil
    except ImportError:
        return 1

    gib = 2**30
    largest = max(path.stat().st_size for path in files)
    per_file = max(gib, 5 * largest + gib // 2)
    return max(1, int(psutil.virtual_memory().available * .8 / per_file))


def _worker(channel, config, directory, numeric_only, count, archives=()):
    if archives:
        from ..workflow.registry import restore
        restore(archives)
    def new_reader(settings, folder, size):
        from .graph_processing import ProcessingRun
        reader = ProcessingRun(settings, {}, folder, save_preview=False, metadata=None)
        reader.reader_threads = max(1, min(4, worker_count(0) // size))
        return reader

    if numeric_only:
        from .quantification import quantify_file
        run = None
    else:
        run = new_reader(config, directory, count)
    del config

    def progress(fraction, message):
        channel.send(("progress", fraction, message))

    try:
        while (job := channel.recv()) is not None:
            method, path, args, threads = job
            if method == "park":
                run.release_source()
                run = None
                from ..util.memory import _release_memory_to_os
                _release_memory_to_os()
                channel.send("idle")
                continue
            if method == "reset":
                run = new_reader(*args)
                del job, args
                continue
            if method == "prefetch_tic":
                # The coordinator is picking masses. Reuse its first idle file worker.
                if path == run.current_path and hasattr(run.experiment, "prefetch_tic"):
                    try:
                        run.experiment.prefetch_tic(args[0], **args[1])
                    except Exception:
                        logging.exception("TIC prefetch failed for %s. Will retry during EIC extraction.", path)
                continue
            try:
                if numeric_only:
                    result = quantify_file(path, *args, report=progress, parallel_workers=threads)
                    record, added = None, {}
                else:
                    run.compute_threads = threads
                    if path != run.current_path:
                        run.calibrations.clear()
                    previous = set(run.calibrations)
                    result = getattr(run, method)(path, *args, report=progress)
                    added = {k: v for k, v in run.calibrations.items() if k not in previous}
                    record = run.records.get(path)
                channel.send(("result", result, record, added))
                del result, args, job, added, record
            except Exception:
                channel.send(("error", traceback.format_exc()))
                return
    except (EOFError, BrokenPipeError):
        pass
    finally:
        if run is not None:
            run.release_source()
        channel.close()


class FileWorkers:
    """Each worker retains at most its most recent decoded experiment."""

    def __init__(self, config, directory):
        self.archives = ()
        self.config = replace(config, parallel_workers=1)
        self.directory = directory
        self.slots = []
        self.standby = []
        self.retiring = []
        self.auto_limits = {}
        self.started = {}
        self.parking = set()

    def limit(self, setting, files):
        if len(files) < 2 or setting == 1:
            return 1
        if setting == 0:
            group = tuple(files)
            if group not in self.auto_limits:
                self.auto_limits[group] = automatic_limit(files)
            setting = self.auto_limits[group]
        # multiprocessing.connection.wait uses a single Windows wait handle set.
        logical = worker_count(0)
        return min(setting, len(files), min(logical, 60) if os.name == "nt" else logical)

    def _stop(self, channel, proc):
        if channel.closed or channel in self.parking:
            return
        if proc.is_alive():
            try:
                if not self.archives and _idle_readers is not None and proc.name == "scmeta-file":
                    channel.send(("park", None, (), 1))
                    self.parking.add(channel)
                    return
                channel.send(None)
            except OSError:
                pass
        channel.close()

    def request_stop(self):
        """Release file handles while the coordinator assembles results."""
        for channel, proc in self.slots:
            self._stop(channel, proc)

    def close(self, *, abort=False):
        self.slots.extend(self.standby)
        self.slots.extend(self.retiring)
        self.standby.clear()
        self.retiring.clear()
        self.started.clear()
        if abort:
            for channel, proc in self.slots:
                if proc.is_alive():
                    proc.terminate()
                channel.close()
        else:
            self.request_stop()
        for channel, proc in self.slots:
            if not abort and channel in self.parking:
                if channel.recv() != "idle":
                    raise RuntimeError("Unexpected reader response during cleanup.")
                _idle_readers.append((channel, proc))
            else:
                proc.join()
                proc.close()
        self.slots.clear()
        self.parking.clear()

    def resize(self, count):
        if len(self.slots) == count and all(not ch.closed and ch not in self.parking for ch, _ in self.slots):
            return
        self.close()
        self._start(self.slots, count, numeric_only=False)

    def _start(self, slots, count, *, numeric_only):
        context = get_context("spawn")
        while not self.archives and not numeric_only and _idle_readers and len(slots) < count:
            channel, proc = _idle_readers.pop()
            if proc.is_alive():
                slots.append((channel, proc))
                channel.send(("reset", None, (self.config, self.directory, count), 1))
            else:
                channel.close()
                proc.join()
                proc.close()
        for _ in range(count - len(slots)):
            parent, child = context.Pipe()
            proc = context.Process(target=_worker, args=(child, self.config, self.directory, numeric_only, count, self.archives),
                                   name="scmeta-quant" if numeric_only else "scmeta-file", daemon=True)
            try:
                proc.start()
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            slots.append((parent, proc))

    def prepare_quantification(self, setting, files):
        """Warm up numerical workers during mass picking or the final EIC."""
        if self.standby or os.name != "nt" or not any(p.suffix.lower() == ".raw" for p in files):
            return
        count = self.limit(setting, files)
        if count <= 1:
            return
        try:
            import psutil
        except ImportError:
            return
        # Reserve memory for both groups until the CLR finishes shutting down.
        if psutil.virtual_memory().available >= (2**30 + count * 512 * 2**20):
            self._start(self.standby, count, numeric_only=True)

    def prefetch_tic(self, path, include_ms2, selection):
        if self.slots and path.suffix.lower() == ".raw":
            self.slots[0][0].send(("prefetch_tic", path, (include_ms2, selection), 1))

    def start_quantification(self, path, args, threads=1):
        """Use an idle numeric worker as soon as its EIC file has been flushed."""
        channel = self.standby[len(self.started)][0]
        channel.send(("_denoise_file", path, args, threads))
        self.started[path] = channel

    def execute(self, method, jobs, count, report, owner, on_result=None):
        if method == "_denoise_file" and len(self.standby) == count:
            self.request_stop()
            self.retiring, self.slots, self.standby = self.slots, self.standby, []
        self.resize(count)
        items = list(jobs.items())
        active, results = {}, {}
        progress = [0.] * len(items)

        processes = dict(self.slots)

        def submit(channel, index):
            path, args = items[index]
            active[channel] = index
            channel.send((method, path, args, getattr(owner, "compute_threads", 1)))

        if self.started:
            # Resume the first wave of quantification in completion order. Deliver
            # the final tables in input order, including files beyond that wave.
            order = {path: i for i, (path, _) in enumerate(items)}
            active.update((channel, order[path]) for path, channel in self.started.items())
            pending = iter([i for i, (path, _) in enumerate(items) if path not in self.started])
            self.started.clear()
        else:
            pending = None
            # The first reader may still be prefetching TIC. Send to it last.
            indices = range(count)
            for index in reversed(indices) if on_result is not None else indices:
                submit(self.slots[index][0], index)
        while active:
            ready = wait(active, timeout=1.)
            if not ready:
                for channel, index in active.items():
                    proc = processes[channel]
                    if not proc.is_alive() and not channel.poll():
                        path = items[index][0]
                        raise RuntimeError(f"File worker exited unexpectedly while processing {path.name} "
                                           f"(PID {proc.pid}, exit code {proc.exitcode}).")
            for channel in ready:
                index = active[channel]
                path = items[index][0]
                owner.active_path = path
                try:
                    kind, *payload = channel.recv()
                except (EOFError, OSError) as exc:
                    raise RuntimeError(f"File worker exited unexpectedly while processing {path.name}.") from exc
                if kind == "error":
                    raise RuntimeError(f"{path.name}\n{payload[0]}")
                if kind == "progress":
                    fraction, message = payload
                    progress[index] = fraction
                    report(sum(progress) / len(items), message)
                    continue
                value, record, calibrations = payload
                if record is not None:
                    owner.records[path] = record
                owner.calibrations.update(calibrations)
                results[index] = value
                progress[index] = 1.
                if on_result is not None and len(self.started) < len(self.standby):
                    on_result(path, value)
                    report(sum(progress) / len(items), f"{path.name} · EIC 已就绪，开始并行降噪")
                del active[channel]
                following = next(pending, len(items)) if pending is not None else index + count
                if following < len(items):
                    submit(channel, following)
                elif on_result is not None or method == "_trace_quantify_file":
                    self._stop(channel, processes[channel])
        return [(path, results[i]) for i, (path, _) in enumerate(items)]
