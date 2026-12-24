"""Bounded replay/denoising for the shared, reference-first RAW workflow."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..util.peak import denoise_cell_features, reference_matches


@dataclass(frozen=True)
class _FrameAxes:
    """A consumed EIC. Quantification needs only the axes and frame count.

    Deliberately expose no signal access. Only file zero is previewed. Any
    graph that needs the other signals must use the ordinary EIC path.
    """
    index: pd.Index
    columns: pd.Index

    @property
    def shape(self):
        return len(self.index), len(self.columns)

    def __len__(self):
        return len(self.index)


def pipelined_denoise(run, traces, windows, params, report):
    """Fuse an exclusive feature EIC -> denoise -> quantify chain.

    The main thread processes one file at a time in acquisition order. A
    single lookahead task builds the next EIC. Both stages reuse the same
    row and column kernels, respectively, as the standalone graph nodes.
    """
    source = traces.source
    files = source.files
    settings = traces.settings or {}
    if (run.inner < 2 or len(files) < 2 or len(set(files)) != len(files)
            or traces.frames or traces.metadata or isinstance(traces.axis, dict)
            or traces.axis.source != "sum_cell_frames" or windows.logic is not None
            or windows.eic is traces or source.lockmass is not None
            or not np.isfinite(traces.ppm) or traces.ppm <= 0
            or settings.get("extraction_method") != "centroid"
            or not settings.get("reuse_file_centroids")
            or settings.get("centroid_match") != "nearest"):
        return None
    caches = []
    for i, path in enumerate(files):
        cache = run.native_frames.get(path)
        if (path.suffix.lower() != ".raw" or path not in windows.detected
                or cache is None or cache.meta is None or not cache.matches(source)
                or (i == 0 and run.save_preview and "tic" not in cache.meta)):
            return None
        caches.append(cache)

    targets = traces.axis.mz
    # Limit live signals to the preview, the current file and one lookahead.
    # Use the disk-backed standalone path for oversized matrices/low memory.
    largest = max(len(cache.meta) for cache in caches) * len(targets) * 4
    if largest > run.trace_budget:
        return None

    run.current_path = run.experiment = None
    workers = min(8, run.inner // 2)

    def match(i, callback=None):
        return caches[i].align(targets, traces.ppm, collect_tic=run.save_preview and i == 0,
                               progress_callback=callback, parallel_workers=workers)

    frames, metadata, peaks = {}, {}, {}
    pending = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="scmm-replay") as pool:
        for i, path in enumerate(files):
            if i == 0:
                data, meta = match(0, lambda f: report(.25 * f / len(files), path.name))
            else:
                data, meta = pending.result()
            pending = None
            windows.check_frames(path, data.index)
            if i + 1 < len(files):
                pending = pool.submit(match, i + 1)
            report((i + .25) / len(files), path.name)
            refs, _, matched = reference_matches(data.columns, windows.reference_mz, traces.ppm)
            peaks[path] = denoise_cell_features(
                data, windows.detected[path], reference_indices=refs[matched],
                baseline_window=params["baseline_window"], noise_window=params["noise_window"],
                feature_block_size=params["feature_block_size"], show_progress=False,
                parallel_workers=workers,
                progress_callback=lambda f, msg: report((i + .25 + .75 * f) / len(files),
                                                         f"{path.name} · {msg}"),
            )
            frames[path] = data if i == 0 else _FrameAxes(data.index, data.columns)
            metadata[path] = meta
            del data
    traces.frames.update(frames)
    traces.metadata.update(metadata)
    run.trace_budget -= frames[files[0]].to_numpy(copy=False).nbytes
    return traces, windows, peaks
