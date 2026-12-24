"""Bounded processing of the reference-first workflow, with ordered reduction."""
from contextlib import ExitStack, closing
import logging
from time import perf_counter as clock

import numpy as np

from ..processing_graph import reference_height_settings
from ..util.parallel import ordered_map
from ._native_frames import NativeFrames
from ._raw_bridge import stream_native_reference
from ._parallel_profiles import ordered_profile_sum
from ._fused_profiles import fused_profile_sum
from .trim import ranges_for_file
from ._shared_raw import open_reference
from ._reader_pool import process_limit

log = logging.getLogger(__name__)

# Only these exact dependencies permit moving work across graph nodes.
_CHAIN = (
    ("frames", {}), ("reference_mz", {}),
    ("eic", {"frames": 0, "mz": 1}), ("cells", {"eic": 2}),
    ("sum_spectra", {"frames": 0, "cells": 3}), ("pick_mz", {"spectrum": 4}),
    ("eic", {"frames": 0, "mz": 5}), ("denoise", {"eic": 6, "cells": 3}),
    ("quantify", {"peaks": 7}),
)


def eligible_chain(plan):
    if len(plan) != len(_CHAIN):
        return False
    ids = [node["id"] for node, _ in plan]
    return all(node["kind"] == kind and wires == {port: ids[j] for port, j in expected.items()}
               for (node, wires), (kind, expected) in zip(plan, _CHAIN))


def _read(cache, want_tic, threads):
    if not want_tic:
        from ._fast_centroids import fast_centroids
        record = fast_centroids(cache, threads)
        if record is not None:
            return record, "reused"
    return stream_native_reference(cache, want_tic, workers=threads), "legacy"


def _ignore(*args):
    pass


def reference_and_sum(run, traces, cell_params, points, report, *, fuse=True):
    """Read centroids first, decide windows per file, then decode profiles.

    Each worker owns its own cache and Thermo reader. Publish the caches
    only after all results have succeeded. Unsupported inputs retry via
    the ordinary graph, with no partial records in the processing run.
    """
    from .graph_processing import Spectrum, Traces, Windows
    frames, axis, settings = traces.source, traces.axis, traces.settings
    files = frames.files
    if (run.inner < 2 or not files or len(set(files)) != len(files)
            or frames.lockmass is not None or not frames.exclude_ms2
            or settings["extraction_method"] != "centroid"
            or not settings["reuse_file_centroids"] or settings["centroid_match"] != "nearest"
            or not np.isfinite(traces.ppm) or traces.ppm <= 0
            or reference_height_settings(cell_params.get("reference_height"))[0] != "off"):
        return None
    for path in files:
        if path.suffix.lower() != ".raw":
            return None
        limits = ranges_for_file(path, run.config.file_ranges, rt_range=run.config.rt_range,
                                 frame_range=run.config.frame_range)
        if any(x is not None for x in limits.values()):
            return None
    folder = run.directory / "batch"
    folder.mkdir(exist_ok=True)
    slots = min(4, len(files), run.inner // 2)
    limit = process_limit()
    isolated = fuse and slots >= 2 and len(files) >= 4 and limit > 1
    if isolated:
        slots = min(slots, limit)
    # File zero supplies the exact TIC of every MS1 scan for H5AD.
    # Other files only decode the selected scans for summation.
    other = max(2, run.inner // (slots + 1))
    budget = [run.inner - (slots - 1) * other] + [other] * (slots - 1)
    if slots >= 3 and budget[0] > 2 * other:
        largest = max(range(1, slots), key=lambda j: files[j].stat().st_size)
        budget[0] -= 1
        budget[largest] += 1
    start = clock()

    def prepare(item):
        with ExitStack() as lifetime:
            return process_one(item, lifetime)

    def process_one(item, lifetime):
        i, path = item
        # ordered_map only starts file i after slot i % slots is released.
        threads = budget[i % slots]
        preview = run.save_preview and i == 0
        cache = NativeFrames(folder, i, path, frames)
        begin = clock()
        opened = open_reference(lifetime, cache, threads, axis.mz, traces.ppm, isolated=isolated) if fuse else None
        reader = None
        if opened is not None:
            reader, record, data, meta = opened
            backend = "shared"
            read = clock()
        else:
            record, backend = _read(cache, preview and not fuse, threads)
            if record is None:
                return None
            read = clock()
            data, meta = cache.align(axis.mz, traces.ppm, collect_tic=preview and not fuse,
                                     progress_callback=None, parallel_workers=min(2, threads))
        local = Traces(axis, {path: data}, {path: meta}, traces.ppm, frames, settings)
        windows = run.cells(local, cell_params, _ignore, allow_unobserved=True)
        detected = windows.detected[path]
        ids = meta.index.to_numpy()
        selected = {frame for (a, b), keep in zip(detected["window_ranges"], detected["reference_confirmed"])
                    if keep for frame in ids[a:b + 1]}
        scans = cache.selected_scans(selected)
        if not scans:
            return None
        matched = clock()
        native = reader.sum(scans, frames, points, preview) if reader is not None else None
        if native is not None:
            grid, intensity, tic = native
        elif preview and fuse:
            part = fused_profile_sum(path, cache.scans, scans, frames.bounds, frames.resolution,
                                     points, threads, _ignore)
            if part is None:
                return None
            grid, intensity, tic = part
        else:
            part = ordered_profile_sum(path, scans, frames.bounds, frames.resolution,
                                       points, threads, _ignore)
            if part is None:
                return None
            grid, intensity = part
        if preview and fuse:
            meta["tic"] = tic
            cache.meta = meta
        if not cache.matches(frames):
            raise ValueError(f"RAW changed while processing {path.name}.")
        timing = dict(file=path.name, reader=backend, workers=threads, ms1=len(cache.scans), selected=len(scans),
                      reader_pid=getattr(reader, "pid", None), isolated=hasattr(reader, "worker"),
                      lightweight=getattr(reader, "used_lite", False),
                      inline_reference=reader is not None, native_pipeline=native is not None,
                      start=begin-start, centroids=read-begin, cells=matched-read,
                      profiles=clock()-matched, end=clock()-start, fused=bool(preview and fuse))
        return path, cache, record, windows, grid, intensity, timing

    caches, records, detections, timings = {}, {}, {}, []
    data, metadata = {}, {}
    mz = total = None
    with closing(ordered_map(prepare, enumerate(files), slots)) as parts:
        for item in parts:
            if item is None:
                return None
            path, cache, record, windows, grid, intensity, detail = item
            if total is None:
                mz, total = grid, intensity.astype(np.float64)
            else:
                total += intensity
            caches[path], records[path] = cache, record
            data[path] = windows.eic.frames[path]
            metadata[path] = windows.eic.metadata[path]
            detections[path] = windows.detected[path]
            timings.append(detail)
            report(len(caches) / len(files), path.name)
    if not any(d["reference_signal"].any() for d in detections.values()):
        return None
    traces.frames.update(data)
    traces.metadata.update(metadata)
    result = Windows(traces, windows.reference_mz, windows.reference_mode, detections, height_qc={})
    spectrum = Spectrum(mz, total.astype(np.float32), "sum_cell_frames", frames.resolution)
    run.native_frames.update(caches)
    run.records.update(records)
    log.info("ordered RAW processing", extra={"batch_timings": timings})
    return traces, result, spectrum

