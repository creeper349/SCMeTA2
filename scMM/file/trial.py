"""Short runs of the processing graph for the parameter editor, without H5AD output."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np
import pandas as pd

from .acquisition import resolve_ms_files
from .graph_processing import (
    ProcessingRun, FrameSource, MassAxis, Spectrum, Windows, Traces, _execute_plan, _preview,
)
from .trim import ranges_for_file, selected_frames
from ..processing_graph import execution_order, graph_parameters, read_workflow
from ..util.peak import denoise_cell_features, reference_frame_scores, reference_matches, shared_reference_frames


def _inside(frames, rt, limits, prefix=""):
    keep = np.ones(len(frames), dtype=bool)
    for name, x in (("frame_range", frames), ("rt_range", rt)):
        if (bounds := limits.get(prefix + name)) is not None:
            keep &= (x >= bounds[0]) & (x <= bounds[1])
    return keep


def padded_selection(experiment, selection, limits, padding, *, include_ms2):
    """Expand only the EIC read, counting eligible frames rather than raw scans."""
    if hasattr(experiment, "levels"):
        levels, rt = experiment.levels, experiment.rt
    else:
        levels = np.empty(experiment.getNrSpectra(), np.int8)
        rt = np.empty(len(levels))
        for i in range(len(levels)):
            spec = experiment.getSpectrum(i)
            levels[i], rt[i] = spec.getMSLevel(), spec.getRT()
    allowed = (levels == 1) | ((levels == 2) & include_ms2)
    allowed &= _inside(np.arange(len(rt)), rt, limits, "source_")
    frames = np.flatnonzero(allowed)
    core = np.flatnonzero(_inside(frames, rt[frames], limits))
    if not len(core):
        raise ValueError("No eligible frames in the selected trial interval.")
    lo, hi = max(0, core[0] - padding), min(len(frames)-1, core[-1] + padding)
    return dict(selection, frame_range=(int(frames[lo]), int(frames[hi])), rt_range=None)


def _interval(meta, limits):
    rows = np.flatnonzero(_inside(meta.index.to_numpy(), meta["rt"].to_numpy(), limits))
    if not len(rows):
        raise ValueError("No eligible frames in the selected trial interval.")
    return slice(rows[0], rows[-1] + 1)


def _bounds(path, config):
    limits = ranges_for_file(path, config.file_ranges, rt_range=config.rt_range, frame_range=config.frame_range)
    raw = (config.file_ranges or {}).get(str(path), {})
    for key in ("frame_range", "rt_range"):
        if (outer := raw.get("source_" + key)) is not None:
            limits["source_" + key] = outer
            lo, hi = limits.get(key) or outer
            limits[key] = (max(outer[0], lo), min(outer[1], hi))
        if (bounds := limits[key]) is not None and (bounds[0] < 0 or bounds[1] < bounds[0]):
            raise ValueError(f"{path.name}: invalid or empty {key}")
    return limits


def _scope(plan, stop_at, files):
    active = {stop_at or plan[-1][0]["id"]}
    for node, wires in reversed(plan):
        if node["id"] in active:
            active.update(wires.values())
    result = []
    for node, wires in plan:
        if node["kind"] == "frames" and (wanted := node.get("parameters", {}).get("files")) is not None:
            selected = set(Path(p).resolve() for p in wanted)
            subset = [str(path) for path in files if path in selected]
            if not subset and node["id"] in active:
                raise ValueError(f"{node['id']}: select at least one of the files assigned to this frame node.")
            node["parameters"]["files"] = subset or None
        if node["id"] in active:
            result.append((node, wires))
    if not result:
        raise ValueError(f"Node {stop_at} is not connected to the workflow output.")
    return result


def _cache_array(array):
    """Let the OS page large trial matrices; the last array reference releases the file."""
    if array.nbytes < 32 * 2**20:
        return np.array(array) if isinstance(array, np.memmap) else array
    with TemporaryFile() as backing:
        mapped = np.memmap(backing, mode="w+", dtype=array.dtype, shape=array.shape)
        mapped[:] = array
        return mapped


def _record_references(record, masses, values, signals):
    """Keep signal columns aligned through branch joins, including mass-free channels."""
    if signals:
        if not len(masses):
            masses = np.full(values.shape[1], np.nan)
        labels = [entry["label"] for entry in signals]
        record["ref_labels"] = [f"{label} · {entry['id']}" if labels.count(label) > 1 else label
                               for label, entry in zip(labels, signals)]
    else:
        record.pop("ref_labels", None)
    record.update(ref_mz=masses, ref_eic=values)


def _diagnostics(data, detection, refs, params, backend):
    # Reuse the production block size for the same float32 background reduction.
    refs = np.asarray(refs, dtype=float)
    finite = np.isfinite(refs)
    matches = np.zeros(len(refs), dtype=np.intp)
    found = np.zeros(len(refs), dtype=bool)
    if finite.any():
        matches[finite], _, found[finite] = reference_matches(np.asarray(data.columns), refs[finite], params["ppm_tol"])
    shape = len(data), len(refs)
    noise = np.full(shape, np.nan)
    baseline = np.full(shape, np.nan, np.float32)
    width = params["feature_block_size"]
    for start in np.unique(matches[found] // width * width):
        indices = np.flatnonzero(found & (matches >= start) & (matches < start + width))
        cols = matches[indices] - start
        result = denoise_cell_features(
            data.iloc[:, start:start + width], detection, reference_indices=cols, backend=backend,
            feature_aggregation=params["feature_aggregation"],
            baseline_window=params["baseline_window"], noise_window=params["noise_window"],
            algorithm_settings=params, feature_block_size=width, show_progress=False,
            return_full_baseline=True, return_feature_diagnostics=True)
        noise[:, indices] = result["feature_noise"][:, cols]
        baseline[:, indices] = result["baseline"][:, cols]
    return np.where(found, np.asarray(data.columns)[matches], np.nan), baseline, noise


class _TrialRun(ProcessingRun):
    trial = True

    def prepare(self, files, plan, stop_at, previous, common):
        self.active_plan = _scope(plan, stop_at, files)
        self.files = files
        self.records_by_path, self.previews, self.cache, self.reuse = {}, {}, {}, {}
        from ..processing_graph import feature_path
        from ..workflow.registry import cache_key
        denoise, inputs, _, _, frames = feature_path(plan)
        self.feature_key = inputs["eic"]
        self.feature_snr = denoise.get("parameters", {}).get("feature_snr", common["feature_snr"])
        self.references = {wires["eic"] for n, wires in plan if n["kind"] == "cells"}
        halo = max(sum(n.get("parameters", {}).get(k, common[k]) // 2 for k in ("noise_window", "baseline_window"))
                   for n, _ in plan if n["kind"] in {"cells", "denoise"})
        self.padding = {p: halo for p in files if any(self.config.file_ranges[str(p)].values())}
        signature = ([(str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files],
                     self.config.file_ranges, self.config.backend, self.config.msconvert_path, self.padding,
                     {k: v for k, v in common.items() if k not in ("feature_snr", "max_zero_fraction", "feature_enrichment_min")},
                     frames["id"], cache_key(n for n, _ in self.active_plan))
        self.signature = deepcopy(signature)
        self.keys = {}
        if previous.get("_signature") != self.signature:
            previous = {}
        self.calibrations.update(previous.get("_calibrations", {}))
        for node, wires in self.active_plan:
            key, kind = node["id"], node["kind"]
            settings = node.get("parameters", {}).copy()
            if kind == "cells" and settings.get("reference_snr_threshold", common["reference_snr_threshold"]) is None:
                settings["reference_snr_threshold"] = self.feature_snr
            if kind == "denoise":
                settings.pop("feature_snr", None)
            if kind in {"import_mz", "import_spectrum"}:
                settings["_asset"] = self.assets.get(key)
                settings["_bounds"] = frames.get("parameters", {})
            spec = kind, list(wires.items()), settings
            self.keys[key] = deepcopy(spec)
            if (kind != "quantify" and previous.get("_keys", {}).get(key) == spec
                    and key in previous.get("_cache", {}) and all(parent in self.reuse for parent in wires.values())):
                self.reuse[key] = previous["_cache"][key]

    def eic(self, *args, **kwargs):
        traces = super().eic(*args, **kwargs)
        for path, item in traces.frames.items():
            array = np.load(item, mmap_mode="r") if isinstance(item, Path) else item.to_numpy(copy=False)
            traces.frames[path] = pd.DataFrame(_cache_array(array), index=traces.metadata[path].index,
                                               columns=traces.axis_for(path).mz, copy=False)
        return traces

    def interval(self, traces, path):
        return _interval(traces.metadata[path], self.config.file_ranges[str(path)])

    def cells(self, traces, params, report, **kwargs):
        windows = super().cells(traces, params, report, allow_unobserved=True)
        for path, det in windows.detected.items():
            if path not in self.padding or len(det["window_ranges"]) == 0:
                continue
            # Clip before joining branches or summing scans. Padding is for
            # baseline and noise estimates, never part of a quantified event.
            core = self.interval(traces, path)
            ranges = det["window_ranges"]
            if ranges[0][0] < core.start or ranges[-1][1] >= core.stop:
                det.setdefault("noise_exclusion_mask", det["cell_mask"])
                det["labeled_mask"][:core.start] = 0
                det["labeled_mask"][core.stop:] = 0
                det["cell_mask"] = det["labeled_mask"] > 0
                det["window_ranges"] = [(max(a, core.start), min(b, core.stop - 1)) for a, b in ranges]
                det["quantification_frames"] = shared_reference_frames(det, reference_frame_scores(det))
        return windows

    def combine_windows(self, inputs, wires, operation, report):
        result = super().combine_windows(inputs, wires, operation, report)
        for path, det in result.detected.items():
            sources = [inputs[key].detected[path] for key in ("a", "b") if path in inputs[key].detected]
            for key in ("reference_baseline", "reference_noise", "reference_min_height"):
                if any(key in entry for entry in sources):
                    det[key] = np.column_stack([entry[key] if key in entry else np.zeros_like(entry["reference_signal"])
                                                for entry in sources])
        return result

    def _quantification_job(self, path, item, meta, traces, windows, params, max_zero_fraction):
        args = super()._quantification_job(path, item, meta, traces, windows, params, max_zero_fraction)
        args[3]["score_range"] = self.interval(traces, path)
        return args

    def denoise(self, traces, windows, params, report, *, max_zero_fraction):
        traces, windows, peaks = super().denoise(traces, windows, dict(params, _trial=True), report,
                                                 max_zero_fraction=max_zero_fraction)
        for path, result in peaks.items():
            report(.99, path.name)
            det = windows.detected[path]
            diagnostic = _diagnostics(traces.read(path), det, det["reference_mz_matched"],
                                      dict(params, ppm_tol=traces.ppm), self.config.backend)
            result.update(zip(("q_mz", "q_baseline", "q_noise"), diagnostic))
            for key in ("intensity", "snr"):
                result[key] = _cache_array(result[key])
        return traces, windows, peaks

    def make_result(self, inputs, params, **kwargs):
        return inputs

    def _record(self, path):
        return self.records_by_path.setdefault(str(path), {})

    def _trace(self, path, traces, key):
        meta = traces.metadata[path]
        interval = _interval(meta, self.config.file_ranges[str(path)])
        record = self._record(path)
        record.update(frames=meta.index.to_numpy()[interval], rt=meta["rt"].to_numpy()[interval],
                      mz_range=traces.source.bounds)
        if "tic" in meta:
            record["tic"] = meta["tic"].to_numpy()[interval]
        masses = traces.axis_for(path).mz
        values = traces.read(path).to_numpy(copy=False)[interval]
        if key == self.feature_key:
            record.update(mz=masses, eic=values, ppm_tol=traces.ppm, match_ppm=traces.ppm)
        if key in self.references and key != self.feature_key:
            _record_references(record, masses, values, traces.reference_signals)
        return interval

    def _windows(self, path, windows, aggregation="max"):
        record = self._record(path)
        meta = windows.eic.metadata[path]
        interval = _interval(meta, self.config.file_ranges[str(path)])
        frames = meta.index.to_numpy()
        d = windows.detected[path]
        borders = np.asarray(d["window_ranges"], dtype=int).reshape(-1, 2)
        _record_references(record, d["reference_mz_matched"], d["reference_signal"][interval], d.get("reference_signals"))
        record.update(ref_baseline=d["reference_baseline"][interval], ref_noise=d["reference_noise"][interval],
                      ref_snr=d["reference_peak_snr"], ref_ratio=d["reference_ratio"][interval],
                      cell_frames=frames[d["quantification_frames" if aggregation == "reference" else "peak_frames"]],
                      confirmed=d["reference_confirmed"],
                      cell_region=d["cell_region"], quantification_frames=frames[d["quantification_frames"]],
                      ranges=frames[borders], noise_exclusion_mask=d.get("noise_exclusion_mask", d["cell_mask"])[interval],
                      ref_snr_threshold=d["reference_snr_threshold"], reference_noise_floor=d["reference_noise_floor"])
        if "reference_min_height" in d:
            record.update(ref_min_height=d["reference_min_height"][interval])
        if "height_rejected" in d:
            rejected = d["height_rejected"]
            record["height_rejected"] = frames[rejected[(rejected >= interval.start) & (rejected < interval.stop)]]
        return interval

    def capture(self, node, wires, value, params):
        key, kind = node["id"], node["kind"]
        self.cache[key] = value, params
        if isinstance(value, FrameSource):
            for path in value.files:
                self._record(path)["mz_range"] = value.bounds
            return
        if isinstance(value, Traces):
            for path in value.frames:
                self._trace(path, value, key)
        elif isinstance(value, Windows):
            for path in value.detected:
                self._windows(path, value)
        elif kind == "denoise":
            traces, windows, peaks = value
            for path, result in peaks.items():
                interval = self._windows(path, windows, params["feature_aggregation"])
                det = windows.detected[path]
                self._record(path).update(intensity=result["intensity"], snr=result["snr"],
                                          score=result["feature_enrichment"], feature_snr=self.feature_snr,
                                          feature_aggregation=params["feature_aggregation"],
                                          algorithms=params.get("algorithms", {}),
                                          baseline_window=params["baseline_window"], noise_window=params["noise_window"],
                                          eic_context=traces.read(path).to_numpy(copy=False), core_slice=interval,
                                          noise_exclusion_context=det.get("noise_exclusion_mask", det["cell_mask"]),
                                          q_baseline=result["q_baseline"][interval], q_noise=result["q_noise"][interval],
                                          q_mz=result["q_mz"])
        elif kind != "quantify":
            if isinstance(value, dict):
                items = value.items()
            else:
                paths = self.cache[wires["frames"]][0].files if "frames" in wires else self.files
                items = ((path, value) for path in paths)
            for path, item in items:
                record = self._record(path)
                if isinstance(item, Spectrum):
                    record.update(spectrum_mz=item.mz, spectrum_intensity=item.intensity)
                elif isinstance(item, MassAxis):
                    if item.source == "reference":
                        record["ref_mz"] = item.mz
                    else:
                        record["mz"] = item.mz
        if self.padding and isinstance(value, (Windows, Traces)):
            traces = value.eic if isinstance(value, Windows) else value
            path = next(iter(traces.frames))
            interval = self.interval(traces, path)
            small = replace(traces, frames={path: traces.read(path).iloc[interval]},
                            metadata={path: traces.metadata[path].iloc[interval]})
            if isinstance(value, Windows):
                detected = dict(value.detected)
                d = detected[path]
                detected[path] = dict(d, peak_frames=d["peak_frames"] - interval.start,
                                      window_ranges=np.asarray(d["window_ranges"], dtype=int).reshape(-1, 2) - interval.start)
                value = replace(value, eic=small, detected=detected)
            else:
                value = small
        from ..workflow.registry import available
        spec = available("node").get(kind)
        if preview := (spec.preview(value) if spec and callable(spec.preview) else _preview(value)):
            self.previews[key] = preview

    def finish(self, report, warning):
        # A frame-only trial is a lightweight TIC preview.
        if self.active_plan[-1][0]["kind"] == "frames":
            source = self.cache[self.node_id][0]
            for path in source.files:
                exp, selection = self.source(path, source, report)
                if hasattr(exp, "need_profile"):
                    exp.need_profile = False
                selection.pop("lockmass_factors")
                rows = []
                for i, spec in selected_frames(exp, **selection):
                    if len(rows) % 512 == 0:
                        report(.99, path.name)
                    rows.append((i, spec.getRT(), spec.calculateTIC()))
                if not rows:
                    raise ValueError(f"{path.name}: no frames selected.")
                ids, rt, tic = np.asarray(rows).T
                self._record(path).update(frames=ids.astype(int), rt=rt, tic=tic)
        report(1., "试算完成")
        files = self.records_by_path
        for field in ("intensity", "mz_range"):
            if any(field in r for r in files.values()):
                files = {path: r for path, r in files.items() if field in r}
                break
        return dict(files=files, previews=self.previews, reused=list(self.reuse), warning=warning,
                    _signature=self.signature, _keys=self.keys, _cache=self.cache, _calibrations=self.calibrations)


def run_trial(config, graph, assets=None, *, stop_at=None, progress_callback=None, previous=None):
    """Run only the selected node and its ancestors. Matrices are returned before filtering."""
    files = resolve_ms_files(config.input_path)
    if not files:
        raise FileNotFoundError("No mzML, mzXML or RAW files were found.")
    if config.file_ranges:
        config = replace(config, file_ranges={str(Path(k).resolve()): v for k, v in config.file_ranges.items()})
    config = replace(config, file_ranges={str(p): _bounds(p, config) for p in files})
    graph = read_workflow(deepcopy(graph), reference_mz=config.reference_mz)
    plan = execution_order(graph)
    from ..workflow.registry import packages, verify
    verify(plan, graph)
    common = graph_parameters(config, graph)
    if config.parallel_workers is not None:
        common["compute_threads"] = config.parallel_workers
    report = progress_callback or (lambda fraction, message: None)
    report(0., "准备试算")
    with TemporaryDirectory(prefix="scmeta-trial-") as directory:
        context = _TrialRun(config, assets or {}, Path(directory), save_preview=False, metadata=None)
        if len(files) > 1 and any(n.get("parameters", {}).get("file_workers", 1) != 1 for n, _ in plan):
            context.workers.archives = packages(n for n, _ in plan)
        context.prepare(files, plan, stop_at, previous or {}, common)
        warning = None
        try:
            try:
                _execute_plan(plan, context, files, common, batch=True, report=report)
            except ValueError as exc:
                if not str(exc).startswith(("No confirmed cell frames", "No m/z features were detected",
                                           "The cell-window operation returned no confirmed windows")):
                    raise
                warning = str(exc)
            result = context.finish(report, warning)
        except BaseException:
            context.workers.close(abort=True)
            raise
        else:
            context.workers.close()
            return result
        finally:
            context.release_source()
