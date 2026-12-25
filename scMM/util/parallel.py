"""Bound the amount of work queued during a parallel extraction step."""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from operator import index
import os


def worker_count(workers):
    count = index(workers)
    if count < 0:
        raise ValueError("Parallel workers must be 0 (all CPU cores) or a positive integer.")
    if count == 0:
        return getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return count


def batches(items, size):
    iterator = iter(items)
    while batch := tuple(islice(iterator, size)):
        yield batch


def ordered_map(function, items, workers):
    """Yield results in input order with at most one queued batch per worker."""
    count = worker_count(workers)
    if count == 1:
        yield from map(function, items)
        return
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=count, thread_name_prefix="scmm-extract") as pool:
        pending = deque(pool.submit(function, item) for item in islice(iterator, count))
        while pending:
            yield pending.popleft().result()
            for item in islice(iterator, 1):
                pending.append(pool.submit(function, item))


def run_blocks(function, starts, workers, on_complete=None):
    """Run independent output slices, reporting completed blocks on the caller thread."""
    count = min(worker_count(workers), len(starts))
    if count <= 1:
        for completed, start in enumerate(starts, 1):
            function(start)
            if on_complete is not None:
                on_complete(completed)
        return

    iterator = iter(starts)
    completed = 0
    with ThreadPoolExecutor(max_workers=count, thread_name_prefix="scmm-block") as pool:
        pending = {pool.submit(function, start) for start in islice(iterator, count)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            if on_complete is not None:
                for _ in done:
                    completed += 1
                    on_complete(completed)
            pending.update(pool.submit(function, start) for start in islice(iterator, len(done)))
