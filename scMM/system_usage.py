"""Nonblocking, per-session host and SCMM resource samples for the web app."""

import time


def _worker(name):
    # A browser launched by the web server can also be its descendant.
    name = name.casefold().removesuffix(".exe")
    return name.startswith(("python", "pypy", "scmm", "loky")) or name in {
        "msconvert", "xmlmethodchanger", "powershell", "pwsh",
    }


def _host_times(times):
    # Windows interrupt/DPC and Linux guest counters overlap system/user time.
    busy = times.user + times.system + sum(
        getattr(times, key, 0.) for key in ("nice", "irq", "softirq", "steal")
    )
    return busy, times.idle + getattr(times, "iowait", 0.)


class UsageSampler:
    """CPU percentages use all logical CPUs. Memory values are bytes.

    Both used totals include SCMM. The app memory estimate sums the resident
    sets of the server and its workers, which can include shared pages.
    """

    def __init__(self):
        import psutil

        self._psutil = psutil
        self._server = psutil.Process()
        self._previous = None
        self._last = None

    def _processes(self):
        try:
            children = self._server.children(recursive=True)
        except self._psutil.Error:
            children = []
        seconds, resident = {}, 0
        for proc in (self._server, *children):
            try:
                with proc.oneshot():
                    if proc is not self._server and not _worker(proc.name()):
                        continue
                    cpu = proc.cpu_times()
                    seconds[proc.pid, proc.create_time()] = cpu.user + cpu.system
                    resident += proc.memory_info().rss
            except self._psutil.Error:
                continue  # Worker exited or became inaccessible during the scan.
        return seconds, resident

    def sample(self):
        """Return None for both CPU values until two snapshots are available."""
        now = time.monotonic()
        if self._last is not None and now - self._last < .25:
            return self._result.copy()
        timestamp = time.time()
        busy, idle = _host_times(self._psutil.cpu_times())
        processes, rss = self._processes()
        memory = self._psutil.virtual_memory()
        used = memory.total - memory.available
        cpu_used = cpu_app = None
        if self._previous is not None:
            start, prev_busy, prev_idle, prev_processes = self._previous
            active = max(0., busy - prev_busy)
            total = active + max(0., idle - prev_idle)
            if total:
                app = 0.
                for key, seconds in processes.items():
                    born = key[1]
                    baseline = prev_processes.get(key, 0. if born >= start else seconds)
                    app += max(0., seconds - baseline)
                cpu_used = 100 * active / total
                cpu_app = min(cpu_used, 100 * app / total)
        self._last = now
        self._previous = timestamp, busy, idle, processes
        self._result = dict(cpu_used=cpu_used, cpu_app=cpu_app, memory_total=memory.total,
                            memory_used=used, memory_app=min(used, rss))
        return self._result.copy()
