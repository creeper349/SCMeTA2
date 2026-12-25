"""Execute a processing graph with the existing acquisition and peak kernels."""
from collections import Counter
from dataclasses import dataclass, replace
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyopenms as oms

from .acquisition import resolve_ms_files
from .graph_job import frame_files, run_processing_graph
from ..util.memory import _release_memory_to_os
from ..util.parallel import worker_count
from .compute import available_bytes, denoise_threads, thread_limit
from .eic import align_file_eic
from .file_workers import FileWorkers
from .graph_logic import combine_detections, evaluate_mass_expression, match_mass_lists
from .io import extract_peaks, load_single_file, sum_spec
from .lockmass import LockMassConfig, correction_factors, fit_lockmass, lockmass_metadata
from .mass_axis import cluster_mass_axes, read_mass_axis
from .profile import centroid_profile_settings, frame_summary
from .quantification import quantify_file, read_trace
from .raw_batch import RawExperiment, open_batch
from .trim import ranges_for_file
from ..processing_graph import (
    NODE_DEFAULTS, NODE_TYPES, OVERLAP_DEFAULTS,
    mass_expression_inputs, parse_mass_expression, reference_height_settings,
)
from ..util.peak import (
    background_pulse_heights, detect_cell_windows, filter_spectrum, reference_matches,
)


MIN_BACKGROUND_PULSES = 200


@dataclass
class Spectrum:
    mz: np.ndarray
    intensity: np.ndarray
    source: str
    resolution: float


@dataclass
class MassAxis:
    mz: np.ndarray
    source: str
    spectrum: Spectrum | None = None
    local_axes: dict | None = None
    reference_mz: list[float] | None = None


@dataclass
class FrameSource:
    files: list
    bounds: tuple[float, float]
    resolution: float
    exclude_ms2: bool
    lockmass: LockMassConfig | None
    centroid_profile: dict | None = None


@dataclass
class Traces:
    axis: MassAxis | dict
    frames: dict
    metadata: dict
    ppm: float
    source: FrameSource
    settings: dict | None = None
    quantified: dict | None = None
    denoise_threads: int = 0

    def axis_for(self, path):
        return self.axis[path] if isinstance(self.axis, dict) else self.axis

    def read(self, path):
        return read_trace(self.frames[path], self.metadata[path].index, self.axis_for(path).mz)


@dataclass
class Windows:
    eic: Traces
    reference_mz: np.ndarray
    reference_mode: str
    detected: dict
    logic: dict | None = None
    height_qc: dict | None = None

    def check_frames(self, path, index, *, other="feature EIC"):
        if not self.eic.metadata[path].index.equals(index):
            raise ValueError(f"Cell windows and {other} use different frames in {path.name}.")


def _frame_source(files, params, *, batch):
    bounds = float(params["mz_min"]), float(params["mz_max"])
    if not 0 < bounds[0] < bounds[1]:
        raise ValueError("m/z range must satisfy 0 < mz_min < mz_max")
    files = frame_files(files, params["files"], batch=batch)
    return FrameSource(files, bounds, float(params["resolution"]), params["exclude_ms2"],
                       LockMassConfig.from_settings(params["lockmass"]),
                       centroid_profile_settings(params.get("centroid_profile")))


def _reference_values(values, bounds):
    from ..workflows import parse_reference_mz

    masses = np.atleast_1d(np.asarray(parse_reference_mz(values) if isinstance(values, str) else values, dtype=float))
    if masses.ndim != 1 or not len(masses) or not np.all((masses > bounds[0]) & (masses < bounds[1])):
        raise ValueError(f"Reference m/z must lie strictly between {bounds[0]:g} and {bounds[1]:g}.")
    return masses


def _exclude_low_reference_windows(detection):
    """Keep earlier QC labels and keep rejected pulse frames out of noise estimates."""
    before = detection["reference_confirmed_before_height"]
    keep = ~before | detection["reference_confirmed"]
    if keep.all():
        return
    detection["noise_exclusion_mask"] = detection["cell_mask"]
    labels = np.r_[0, np.cumsum(keep) * keep][detection["labeled_mask"]]
    detection.update(labeled_mask=labels, cell_mask=labels > 0)
    detection["window_ranges"] = [window for window, retained in zip(detection["window_ranges"], keep) if retained]
    for key in ("peak_frames", "reference_confirmed", "reference_confirmed_before_height",
                "reference_apex_frames", "reference_peak_snr", "reference_peak_fwhm_s"):
        detection[key] = detection[key][keep]


def _merge_mass_axes(axes, operation, ppm):
    if operation not in {"AND", "OR"} or not np.isfinite(ppm) or ppm < 0:
        raise ValueError("Choose AND or OR and a finite, nonnegative ppm tolerance.")
    if any(isinstance(axis, dict) for axis in axes):
        private = [axis for axis in axes if isinstance(axis, dict)]
        files = dict.fromkeys(path for axis in private for path in axis)
        if operation == "AND":
            files = [path for path in files if all(path in axis for axis in private)]
        if not files:
            raise ValueError("The target m/z inputs have no files in common.")
        merged = {}
        for path in files:
            available = [axis[path] if isinstance(axis, dict) else axis
                         for axis in axes if not isinstance(axis, dict) or path in axis]
            try:
                merged[path] = _merge_mass_axes(available, operation, ppm)
            except ValueError as error:
                raise ValueError(f"{path.name}: {error}") from error
        return merged

    if len(axes) == 1:
        return axes[0]
    orders = [{mass: i for i, mass in enumerate(axis.reference_mz or [])} for axis in axes]
    groups = match_mass_lists([axis.mz for axis in axes], ppm, intersection=operation == "AND")
    masses, refs = [], []
    for group in groups:
        preferred = [(axis, orders[axis][mass], mass) for mass, axis in group if mass in orders[axis]]
        if preferred:
            refs.append(min(preferred))
            masses.append(refs[-1][-1])
        else:
            masses.append(np.median([mass for mass, _ in group]))
    if not masses:
        raise ValueError("The target m/z operation returned no masses within the matching tolerance.")
    reference_mz = [mass for _, _, mass in sorted(refs)] if all(orders) else None
    return MassAxis(np.unique(masses), "reference" if reference_mz is not None else "target_merge",
                    reference_mz=reference_mz)


def _candidate_union(axes, ppm, local_axes):
    clusters = cluster_mass_axes([axis.mz for axis in axes], ppm)
    mz = np.asarray([np.median(group["mz"]) for group in clusters])
    return MassAxis(mz, "candidate_union", local_axes=local_axes)


def _merge_candidate_axes(inputs, ppm):
    """Combine explicitly connected lists, keeping each upstream file's spectrum."""
    if any(isinstance(source, dict) and len(source) != 1 for source in inputs):
        raise ValueError("请先在「逐文件叠加质谱」中合并各文件的候选 m/z，再连接「合并候选 m/z」。")
    if len(inputs) == 1:
        return inputs[0]
    axes, local_axes = [], {}
    for source in inputs:
        local = source if isinstance(source, dict) else source.local_axes
        axes.append(next(iter(source.values())) if isinstance(source, dict) else source)
        for path, axis in (local or {}).items():
            local_axes.setdefault(path, axis)
    if all(axis.reference_mz is not None for axis in axes):
        return _merge_mass_axes(axes, "OR", ppm)
    return _candidate_union(axes, ppm, local_axes)


def _merge_mass_expression(inputs, expression, ppm, files):
    tree = parse_mass_expression(expression, inputs)
    if not np.isfinite(ppm) or ppm < 0:
        raise ValueError("Choose a finite, nonnegative ppm tolerance.")
    used = mass_expression_inputs(tree)
    ports = [port for port in inputs if port in used]
    included = mass_expression_inputs(tree, included_only=True)

    def merge(axes):
        groups, excluded = evaluate_mass_expression(tree, {port: axes[port].mz for port in ports}, ppm)
        if not groups:
            raise ValueError("The target m/z operation returned no masses within the matching tolerance.")
        ranks = {port: {mass: (i, j, mass) for j, mass in enumerate(axes[port].reference_mz or [])}
                 for i, port in enumerate(ports) if port in included and len(axes[port].mz)}
        masses, refs = [], []
        for group in groups:
            preferred = [ranks[port][mass] for mass, port in group if mass in ranks.get(port, {})]
            if preferred:
                refs.append(min(preferred))
                masses.append(refs[-1][-1])
            else:
                masses.append(np.median([mass for mass, _ in group]))
        reference = [mass for _, _, mass in sorted(set(refs))] if all(ranks.values()) else None
        axis = MassAxis(np.unique(masses), "reference" if reference else "target_merge", reference_mz=reference)
        return axis, excluded

    if not any(isinstance(inputs[port], dict) for port in ports):
        return merge(inputs)
    positives = [inputs[port] for port in ports if port in included]
    scoped_files = (files if any(not isinstance(axis, dict) for axis in positives) else
                    list(dict.fromkeys(path for axes in positives for path in axes)))
    output, excluded = {}, 0
    empty = MassAxis(np.empty(0), "empty")
    for path in scoped_files:
        axes = {port: inputs[port].get(path, empty) if isinstance(inputs[port], dict) else inputs[port]
                for port in ports}
        try:
            output[path], count = merge(axes)
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error
        excluded += count
    return output, excluded


class ProcessingRun:
    def __init__(self, config, assets, directory, *, save_preview, metadata, workers=None):
        self.config = config
        self.assets = assets
        self.directory = directory
        self.save_preview = save_preview
        self.metadata = metadata
        self.calibrations = {}
        self.overlap_qc = {}
        self.records = {}
        self.active_path = None
        self.current_path = self.experiment = None
        self.workers = workers if workers is not None else FileWorkers(config, directory)
        self.worker_counts = {}
        self.thread_counts = {}
        self.compute_threads = worker_count(config.parallel_workers)
        self.tic_source = None
        self.node_id = None
        self.reader_threads = min(4, worker_count(0))

    def release_source(self):
        if isinstance(self.experiment, RawExperiment):
            self.experiment.close()
        self.experiment = self.current_path = None

    def _files(self, method, jobs, params, report, *, on_result=None):
        count = self.workers.limit(params.get("file_workers", 1), jobs)
        if self.node_id is not None:
            self.worker_counts[self.node_id] = count
        if not jobs:
            return
        setting = params.get("compute_threads", 1)
        if setting == 1 and count == 1:
            setting = self.config.parallel_workers
        self.compute_threads = params.get("_threads") or thread_limit(setting, count)
        needs_profile = method == "_sum_file" or (method.startswith("_trace") and
                        (params["extraction_method"] != "centroid" or not params["reuse_file_centroids"]
                         or params["overlap_deconvolution"]))
        if needs_profile and self.compute_threads > 1 and any(p.suffix.lower() == ".raw" for p in jobs):
            # Leave space for the C# producer while a previous block is being computed.
            self.compute_threads = min(self.compute_threads, max(1, worker_count(0) // count - 4))
        if self.node_id is not None:
            self.thread_counts[self.node_id] = self.compute_threads
        if count > 1:
            self.release_source()
            report(0., f"{len(jobs)} 个文件 · {count} 个工作进程 · 每进程计算线程上限 {self.compute_threads}")
            yield from self.workers.execute(method, jobs, count, report, self, on_result)
            return
        if self.compute_threads > 1:
            report(0., f"计算线程上限 {self.compute_threads}")
        if method == "_denoise_file":
            self.workers.request_stop()
        else:
            self.workers.close()
        for i, (path, args) in enumerate(jobs.items()):
            self.active_path = path

            def local(fraction, message):
                report((i + fraction) / len(jobs), message)

            yield path, getattr(self, method)(path, *args, report=local)

    def source(self, path, frames, report, *, centroids=False, reference=None):
        self.active_path = path
        selection = ranges_for_file(path, self.config.file_ranges, rt_range=self.config.rt_range,
                                    frame_range=self.config.frame_range)
        if path != self.current_path:
            if self.current_path is not None:
                self.release_source()
                _release_memory_to_os()
            report(0., f"读取质谱文件 · {path.name}")
            experiment = (open_batch(path, centroids=centroids, report=report, reference=reference,
                                     workers=self.reader_threads)
                          if path.suffix.lower() == ".raw" else None)
            if experiment is None:
                experiment, meta = load_single_file(str(path), format="auto", msconvert_path=self.config.msconvert_path or None)
            else:
                meta = experiment.metadata
            self.experiment, self.current_path = experiment, path
            report(.35, f"{path.name} · {experiment.getNrSpectra()} 帧")
            self.records[path] = {**meta, "source_file": path.name, "path": str(path.resolve())}
        calibration_key = (path, frames.lockmass, frames.resolution)
        if frames.lockmass is not None and calibration_key not in self.calibrations:
            self.calibrations[calibration_key] = fit_lockmass(self.experiment, frames.lockmass, path, selection,
                                                             frames.resolution,
                                                             lambda value, message: report(.35 + .65 * value, message))
        return self.experiment, {**selection, "include_ms2": not frames.exclude_ms2,
                                 "lockmass_factors": correction_factors(self.calibrations.get(calibration_key))}

    def _sum_file(self, path, frames, selected, points, tic_threads=0, *, report):
        experiment, selection = self.source(path, frames, lambda x, msg: report(.12 * x, msg))
        if tic_threads and isinstance(experiment, RawExperiment):
            if experiment.start_tic(selected, tic_threads, include_ms2=not frames.exclude_ms2,
                                    frame_range=selection["frame_range"], rt_range=selection["rt_range"]):
                report(.12, f"{path.name} · 首文件 TIC 预取")
        spectrum = sum_spec(
            experiment, mz_range=frames.bounds, resolution_200=frames.resolution,
            centroid_profile=frames.centroid_profile, points_per_fwhm=points, frame_ids=selected,
            progress_callback=lambda value: report(.12 + .86 * value, path.name),
            parallel_workers=self.compute_threads, backend=self.config.backend, **selection,
        )
        if isinstance(experiment, RawExperiment) and len(frames.files) > 1:
            experiment.release_batch_buffers()
        report(1., frame_summary(path, spectrum.getMetaValue("centroid_frames"),
                                 spectrum.getMetaValue("profile_frames"), frames.centroid_profile)
               + getattr(experiment, "reader_status", ""))
        return spectrum.get_peaks()

    def summed_spectrum(self, frames, windows, params, report, *, per_file=False):
        mz, total = None, None
        combined, jobs = {}, {}
        method = "sum" if windows is None else "sum_cell_frames"
        files = frames.files if windows is None else [path for path in frames.files if path in windows.detected]
        if not files:
            raise ValueError("The frame node and cell windows have no files in common.")
        for path in files:
            selected = None
            if windows is not None:
                detected = windows.detected[path]
                ids = windows.eic.metadata[path].index.to_numpy()
                selected = {frame for (start, stop), keep in zip(detected["window_ranges"], detected["reference_confirmed"])
                            if keep for frame in ids[start:stop + 1]}
                if not selected:
                    if per_file:
                        raise ValueError(f"No confirmed cell frames are available in {path.name}.")
                    continue
            tic_threads = 0
            if (self.tic_source is frames and path == frames.files[0] and selected
                    and path.suffix.lower() == ".raw"):
                count = self.workers.limit(params["file_workers"], files)
                if count == len(files):
                    lanes = min(4, worker_count(0) // count) + thread_limit(params.get("compute_threads", 1), count)
                    tic_threads = max(0, min(4, worker_count(0) - count * lanes))
            jobs[path] = (frames, selected, params["resample_points_per_fwhm"], tic_threads)
        for path, (grid, intensity) in self._files("_sum_file", jobs, params, report):
            if per_file:
                combined[path] = Spectrum(grid, intensity, method, frames.resolution)
            elif mz is None:
                mz, total = grid, intensity.astype(np.float64)
            else:
                total += intensity
        if per_file:
            return combined
        if mz is None:
            raise ValueError("No confirmed cell frames are available for the summed spectrum.")
        return Spectrum(mz, total.astype(np.float32), method, frames.resolution)

    def pick_masses(self, spectrum, params):
        if isinstance(spectrum, dict):
            return {path: self.pick_masses(value, params) for path, value in spectrum.items()}
        profile = oms.MSSpectrum()
        profile.setMSLevel(1)
        profile.set_peaks((spectrum.mz, spectrum.intensity))
        threads = thread_limit(params.get("compute_threads", 1), 1)
        if params.get("compute_threads") == 0:
            threads = min(6, threads)
        self.thread_counts[self.node_id] = threads
        filtered = filter_spectrum(profile, snr_threshold=params["ms_peak_snr_threshold"], dtype=np.float32,
                                   stat_workers=threads)
        mz, _ = extract_peaks(filtered, dtype=np.float32, mz_dtype=np.float64,
                              prominence_ratio=params["prominence_ratio"], distance=params["peak_distance"],
                              resolution_200=spectrum.resolution, backend=self.config.backend)
        if not len(mz):
            raise ValueError("No m/z features were detected in the summed spectrum.")
        if spectrum.source == "uploaded_spectrum":
            mz = np.unique(mz)
        return MassAxis(mz, spectrum.source, spectrum)

    def import_axis(self, key, spectrum, frames):
        if key not in self.assets:
            raise ValueError(f"Select a file for {key}.")
        mz, intensity = read_mass_axis(self.assets[key], spectrum=spectrum)
        keep = (mz >= frames.bounds[0]) & (mz <= frames.bounds[1])
        if not keep.any():
            raise ValueError("The uploaded mass axis has no values in the processing m/z range.")
        if spectrum:
            return Spectrum(mz[keep], intensity[keep].astype(np.float32), "uploaded_spectrum", frames.resolution)
        return MassAxis(mz[keep], "uploaded_mz_list")

    def _align_eic(self, path, experiment, axis, traces, **selection):
        return align_file_eic(path, experiment, axis.mz, traces.ppm, resolution=traces.source.resolution,
                              centroid_profile=traces.source.centroid_profile, mz_range=traces.source.bounds,
                              settings=traces.settings, parallel_workers=self.compute_threads,
                              backend=self.config.backend, **selection)

    def _trace_file(self, path, traces, preview, destination, *, report, out=None):
        frames, target, params = traces.source, traces.axis, traces.settings
        use_tables = params["extraction_method"] == "centroid" and params["reuse_file_centroids"]
        reference = None
        if (target.source == "reference" and use_tables and params["centroid_match"] == "nearest"
                and frames.lockmass is None and not params["overlap_deconvolution"]):
            reference = (target.mz, traces.ppm)
        experiment, selection = self.source(path, frames, lambda x, msg: report(.12 * x, msg),
                                            centroids=use_tables, reference=reference)
        if isinstance(experiment, RawExperiment):
            if preview:
                experiment.finish_tic()
            if destination is not None and preview:
                experiment.release_batch_buffers()
            experiment.need_profile = not use_tables or params["overlap_deconvolution"]
        report(.12, f"{path.name} · {params['extraction_method']} · {len(target.mz)} m/z · {traces.ppm:g} ppm")
        if out is not None:
            selection["out"] = out
        values, meta = self._align_eic(
            path, experiment, target, traces,
            collect_tic=preview, progress_callback=lambda x: report(.12 + .86 * x, path.name), **selection,
        )
        if destination is not None:
            np.save(destination, values.to_numpy(copy=False), allow_pickle=False)
            values = destination
        summary = frame_summary(path, meta.attrs["centroid_frames"], meta.attrs["profile_frames"],
                                frames.centroid_profile)
        qc = meta.attrs.pop("eic_overlap", None)
        if qc is not None:
            summary += (f" · Profile NNLS · {qc['n_groups']} groups / {qc['n_targets']} targets"
                        f" · {qc['template']} · {qc['calibration_peaks']} calibration peaks"
                        f" · FWHM ×{qc['width_factor']:.4f} · unresolved {len(qc['unresolved'])}"
                        f" · unavailable frames {len(qc['unavailable_frames'])}")
            if qc["n_groups"] and params["overlap_peak_shape"] == "empirical" and qc["template"] == "gaussian":
                summary += " · Too few calibration peaks for empirical shape, using Gaussian"
        report(1., summary + getattr(experiment, "reader_status", ""))
        return values, meta, qc

    def _trace_quantify_file(self, path, traces, preview, destination, job, threads, *, report):
        """Keep the full EIC local. Only the first file is also needed by the preview."""
        _, index, mz, *quant_params = job
        out = None
        if preview:
            out = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32,
                                            shape=(len(index), len(mz)))
        data, meta, qc = self._trace_file(path, traces, preview, None, out=out,
                                          report=lambda f, msg: report(.45 * f, msg))
        if not index.equals(meta.index):
            raise ValueError(f"Cell windows and feature EIC use different frames in {path.name}.")
        self.release_source()
        report(.45, f"{path.name} · EIC 已就绪，开始就地降噪")
        result = quantify_file(path, data, index, mz, *quant_params, parallel_workers=threads,
                               report=lambda f, msg: report(.45 + .55 * f, msg))
        return destination if preview else None, meta, qc, result

    def _plan_quantification(self, traces, files, pipeline, readers, processes):
        windows, params, _ = pipeline
        ncols = len(traces.axis.mz)
        rows = max(len(windows.eic.metadata[p]) for p in files)
        inline = _prefer_inline(params, traces.settings)
        inline = (inline and readers == processes and not self.workers.standby
                  and available_bytes() > readers * (rows * ncols * 8 + (256 << 20)))
        threads = denoise_threads(params, processes, ncols, rows, concurrent=0 if inline else readers)
        return inline, threads

    def eic(self, frames, axis, key, params, report, *, collect_tic=True, denoise_workers=1, pipeline=None):
        traces = Traces(axis, {}, {}, float(params["ppm_tol"]), frames, params)
        if traces.ppm <= 0 or not np.isfinite(traces.ppm):
            raise ValueError("ppm tolerance must be positive and finite.")
        files = [path for path in frames.files if not isinstance(axis, dict) or path in axis]
        if not files:
            raise ValueError("The frame node and target m/z lists have no files in common.")
        jobs = {}
        for i, path in enumerate(files):
            target = traces.axis_for(path)
            disk = len(files) > 1 and target.source != "reference"
            request = replace(traces, axis=MassAxis(target.mz, target.source), frames={}, metadata={})
            jobs[path] = (request, self.save_preview and collect_tic and i == 0,
                          self.directory / f"{key}-{i}.npy" if disk else None)
        readers = self.workers.limit(params["file_workers"], files)
        processes = self.workers.limit(denoise_workers, files)
        method = "_trace_file"
        on_result = None
        if (pipeline and len(files) > 1 and not isinstance(axis, dict)
                and pipeline[0].logic is None and all(p in pipeline[0].detected and jobs[p][2] is not None
                                                      for p in files)):
            windows, denoise_params, max_zero = pipeline
            inline, threads = self._plan_quantification(traces, files, pipeline, readers, processes)
            traces.denoise_threads = threads
            if inline:
                method = "_trace_quantify_file"
                for path in files:
                    args = self._quantification_job(path, None, windows.eic.metadata[path], traces,
                                                    windows, denoise_params, max_zero)
                    jobs[path] += (args, threads)
                traces.quantified = {}
                report(0., f"就地降噪 · 每进程计算线程上限 {threads}")
            elif processes > 1 and readers > 1:
                self.workers.resize(readers)
                self.workers.prepare_quantification(denoise_workers, files)
                if self.workers.standby:
                    report(0., f"独立降噪 · 每进程计算线程上限 {threads}")
                    params = dict(params, _threads=thread_limit(params["compute_threads"], readers,
                                                                concurrent=processes))

                    def on_result(path, result):
                        item, meta, _ = result
                        args = self._quantification_job(path, item, meta, traces, windows, denoise_params, max_zero)
                        self.workers.start_quantification(path, args, threads)

        if (not isinstance(axis, dict) and axis.source == "reference" and len(axis.mz) <= 4
                and params["extraction_method"] == "centroid" and params["reuse_file_centroids"]
                and frames.lockmass is None and not params["overlap_deconvolution"]
                and all(p.suffix.lower() == ".raw" for p in files)):
            params = dict(params, _threads=1)
        for i, (path, result) in enumerate(self._files(method, jobs, params, report, on_result=on_result)):
            traces.frames[path], traces.metadata[path], qc = result[:3]
            if traces.quantified is not None:
                traces.quantified[path] = result[3]
            if qc is not None:
                self.overlap_qc.setdefault(key, {})[str(i)] = {"path": str(path), **qc}
        return traces

    def _blank_pulse_heights(self, blanks, traces, axis, columns, baseline_window):
        source = traces.source
        samples = []
        for path in blanks:
            self.active_path = path
            experiment, _ = load_single_file(str(path), format="auto", msconvert_path=self.config.msconvert_path or None)
            factors = None
            if source.lockmass is not None:
                record = fit_lockmass(experiment, source.lockmass, path, {}, source.resolution)
                factors = correction_factors(record)
            values, _ = self._align_eic(path, experiment, axis, traces, include_ms2=not source.exclude_ms2,
                                        lockmass_factors=factors)
            samples.append(background_pulse_heights(values.iloc[:, columns].to_numpy(dtype=np.float32), baseline_window))
            del experiment, values
        return [np.concatenate(parts) for parts in zip(*samples)] if samples else [np.empty(0) for _ in columns]

    @staticmethod
    def _choose_reference_heights(refs, mode, height, overrides, blank, intervals):
        selected, records = [], {}
        for i, mz in enumerate(refs):
            fallback = next((value for mass, value in overrides.items() if abs(mass - mz) <= 5e-7), height)
            if mode == "manual":
                cutoff, source = fallback, "manual"
            elif len(blank[i]) >= MIN_BACKGROUND_PULSES:
                cutoff, source = np.quantile(blank[i], .99), "blank"
            elif len(intervals[i]) >= MIN_BACKGROUND_PULSES:
                cutoff, source = np.quantile(intervals[i], .99), "interval"
            else:
                cutoff, source = fallback, "fallback"
            if cutoff is None:
                message = ("Enter a minimum peak height" if mode == "manual"
                           else "Too few background pulses. Enter a fallback peak height")
                raise ValueError(f"m/z {mz:g} — {message}.")
            selected.append(float(cutoff))
            records[str(i)] = {"mz": float(mz), "minimum": float(cutoff), "source": source,
                               "blank_pulses": len(blank[i]), "interval_pulses": len(intervals[i])}
        return selected, records

    def cells(self, traces, params, report, *, allow_unobserved=False):
        refs = _reference_values(params["reference_mz"], traces.source.bounds)
        all_refs = []
        threshold = params["reference_snr_threshold"]
        mode, height, overrides, blank_paths, ranges = reference_height_settings(params.get("reference_height"))
        blanks = resolve_ms_files(blank_paths) if mode == "auto" else []
        if mode == "auto":
            missing = [path for path in blank_paths if Path(path).expanduser().resolve() not in blanks]
            if missing:
                raise ValueError(f"Calibration blank files are unavailable: {', '.join(missing)}")
        if set(blanks) & traces.frames.keys():
            raise ValueError("Calibration blanks must be separate from the sample files.")
        detected, height_qc, blank_cache = {}, {}, {}
        for i, path in enumerate(traces.frames):
            self.active_path = path
            target = traces.axis_for(path)
            current_refs = refs if target.reference_mz is None else _reference_values(target.reference_mz, traces.source.bounds)
            all_refs.extend(current_refs.tolist())
            values = traces.read(path)
            minimum = None
            if mode != "off":
                columns, _, matched = reference_matches(values.columns, current_refs, traces.ppm)
                if not matched.all():
                    raise ValueError(f"{path.name}: reference m/z outside EIC matching tolerance: {current_refs[~matched].tolist()}.")
                blank = intervals = [np.empty(0) for _ in columns]
                if mode == "auto":
                    cache_key = (id(target), tuple(columns))
                    if blanks:
                        if cache_key not in blank_cache:
                            report((i + .05) / len(traces.frames), "Reading calibration blanks")
                            blank_cache[cache_key] = self._blank_pulse_heights(
                                blanks, traces, target, columns, params["baseline_window"])
                            self.active_path = path
                        blank = blank_cache[cache_key]
                    if ranges:
                        rt = traces.metadata[path]["rt"].to_numpy()
                        in_background = np.logical_or.reduce([(rt >= start) & (rt <= stop) for start, stop in ranges])
                        intervals = background_pulse_heights(
                            values.iloc[:, columns].to_numpy(dtype=np.float32), params["baseline_window"], in_background)
                try:
                    minimum, calibration = self._choose_reference_heights(current_refs, mode, height, overrides, blank, intervals)
                except ValueError as error:
                    raise ValueError(f"{path.name}: {error}") from error
            result = detect_cell_windows(
                values, current_refs, reference_mode=params["reference_mode"], ppm_tolerance=traces.ppm,
                baseline_window=params["baseline_window"], noise_window=params["noise_window"],
                cell_signal_threshold=params["cell_threshold"], reference_noise_floor=params["reference_noise_floor"],
                reference_snr_threshold=params["feature_snr"] if threshold is None else threshold,
                reference_min_height=minimum, rt_seconds=traces.metadata[path].get("rt"),
            )
            confirmed = result["reference_confirmed"]
            message = f"{path.name} · 参考离子判定通过 {int(confirmed.sum())}/{len(confirmed)}"
            if minimum is not None:
                before, after = int(result["reference_confirmed_before_height"].sum()), int(result["reference_confirmed"].sum())
                height_qc[str(i)] = {"path": str(path), "before": before, "after": after, "references": calibration,
                                     "blanks": "\n".join(map(str, blanks)),
                                     "background_minutes": params["reference_height"].get("background_minutes", "")}
                _exclude_low_reference_windows(result)
                message += f" · pulse height {before} → {after}"
            detected[path] = result
            report((i + 1) / len(traces.frames), message)
        if not allow_unobserved and isinstance(traces.axis, MassAxis) and traces.axis.source == "reference" and not any(
            np.any(result["reference_signal"] > 0) for result in detected.values()
        ):
            raise ValueError("No reference peaks were observed within the EIC ppm tolerance in the selected frames.")
        requested = refs if isinstance(traces.axis, MassAxis) else np.asarray(list(dict.fromkeys(all_refs)))
        return Windows(traces, requested, params["reference_mode"], detected, height_qc=height_qc)

    def combine_windows(self, inputs, wires, operation, report):
        if operation not in {"AND", "OR"}:
            raise ValueError("Choose AND or OR for the cell-window operation.")
        inputs = {key: inputs[key] for key in ("a", "b")}
        left, right = inputs.values()
        files = dict.fromkeys([*left.detected, *right.detected])
        if operation == "AND":
            files = [path for path in files if path in left.detected and path in right.detected]
        if not files:
            raise ValueError("The cell-window inputs have no files in common.")
        traces = Traces({}, {}, {}, left.eic.ppm, left.eic.source)
        merged, records = {}, {}
        for i, path in enumerate(files):
            sources = {key: window for key, window in inputs.items() if path in window.detected}
            metadata = next(iter(sources.values())).eic.metadata[path]
            entries = {}
            for key, window in sources.items():
                window.check_frames(path, metadata.index, other="the other window input")
                entries[key] = window.detected[path]
            result = combine_detections(entries, operation)
            records[str(i)] = {
                "path": str(path),
                "n_windows": 0 if result is None else len(result["window_ranges"]),
                "inputs": {key: {"n_confirmed": int(entry["reference_confirmed"].sum()),
                                 "reference_mz_matched": entry["reference_mz_matched"],
                                 "reference_snr_threshold": entry["reference_snr_threshold"],
                                 "reference_noise_floor": entry["reference_noise_floor"]}
                           for key, entry in entries.items()},
            }
            if result is not None:
                merged[path] = result
                masses = result["reference_mz_matched"]
                traces.axis[path] = MassAxis(masses, "reference")
                traces.metadata[path] = metadata
                traces.frames[path] = pd.DataFrame(result["reference_signal"], index=metadata.index, columns=masses)
            report((i + 1) / len(files), f"{path.name} · {records[str(i)]['n_windows']} cell windows")
        if not merged:
            raise ValueError("The cell-window operation returned no confirmed windows.")
        refs = np.asarray(list(dict.fromkeys([*left.reference_mz, *right.reference_mz])))
        return Windows(traces, refs, operation.lower(), merged,
                       {"operator": operation, "inputs": wires, "files": records})

    def _denoise_file(self, path, *args, report):
        self.release_source()
        return quantify_file(path, *args, report=report, parallel_workers=self.compute_threads)

    @staticmethod
    def _quantification_job(path, item, meta, traces, windows, params, max_zero_fraction):
        index, mz = meta.index, traces.axis_for(path).mz
        windows.check_frames(path, index)
        refs, _, matched = reference_matches(mz, windows.reference_mz, traces.ppm)
        detection = windows.detected[path]
        subset = {k: detection[k] for k in ("cell_mask", "noise_exclusion_mask", "window_ranges",
                                             "reference_noise_floor") if k in detection}
        return item, index, mz, subset, refs[matched], params, max_zero_fraction

    def denoise(self, traces, windows, params, report, *, max_zero_fraction):
        self.release_source()
        if traces.quantified is not None:
            self.worker_counts[self.node_id] = self.workers.limit(params["file_workers"], traces.frames)
            self.thread_counts[self.node_id] = traces.denoise_threads
            report(1., f"就地降噪 · 每进程计算线程上限 {traces.denoise_threads}")
            return traces, windows, traces.quantified
        _release_memory_to_os()
        if windows.logic is not None:
            if missing := windows.detected.keys() - traces.frames.keys():
                raise ValueError(f"Feature EIC is missing for: {', '.join(path.name for path in sorted(missing))}.")
            files = [path for path in traces.frames if path in windows.detected]
            traces = replace(traces, frames={path: traces.frames[path] for path in files},
                             metadata={path: traces.metadata[path] for path in files})
        jobs = {}
        for path, item in traces.frames.items():
            self.active_path = path
            if path not in windows.detected:
                raise ValueError(f"Cell windows are missing for {path.name}.")
            jobs[path] = None if path in self.workers.started else self._quantification_job(
                path, item, traces.metadata[path], traces, windows, params, max_zero_fraction)
        if traces.denoise_threads:
            params = dict(params, _threads=traces.denoise_threads)
        elif params.get("compute_threads", 1) != 1:
            count = self.workers.limit(params["file_workers"], jobs)
            threads = denoise_threads(params, count, max(len(traces.axis_for(p).mz) for p in jobs),
                                      max(len(traces.metadata[p]) for p in jobs))
            params = dict(params, _threads=threads)
        quantified = dict(self._files("_denoise_file", jobs, params, report))
        return traces, windows, quantified

    def make_result(self, inputs, params, *, feature_snr, batch, report):
        self.workers.request_stop()
        from .data import CyESIData

        traces, windows, results = inputs
        independent = batch and isinstance(traces.axis, dict)
        preview_features = None
        if self.save_preview and batch and not independent:
            preview_features = {name for result in results.values()
                                for name in result["cell_df"].columns.astype(str)}
        records, objects = [], []
        frame_fields = list(params["frame_metadata"])
        source = traces.source
        exclude_ms2 = source.exclude_ms2
        calibrations = {path: self.calibrations[path, source.lockmass, source.resolution]
                        for path in traces.frames if (path, source.lockmass, source.resolution) in self.calibrations}
        if not exclude_ms2 and "ms_level" not in frame_fields:
            frame_fields.append("ms_level")
        levels = {"ms_level": 1} if exclude_ms2 else {"ms_levels": [1, 2]}
        for i, path in enumerate(traces.frames):
            self.active_path = path
            meta = traces.metadata[path]
            preview = self.save_preview and i == 0
            data = traces.read(path) if preview else meta.index
            quantified = {**windows.detected[path], **results[path]}
            record = self.records[path].copy()
            frame_obs = CyESIData._frame_obs(meta, path, record, frame_fields, self.metadata)
            obj = CyESIData._from_aligned_frames(
                data, frame_obs, reference_mz=windows.reference_mz, reference_mode=windows.reference_mode,
                source_file=path, file_meta=record, dtype=np.float32, extraction_result=quantified,
                frame_rt=meta.get("rt"), preview_rt=meta.get("rt") if preview else None, preview_tic=meta.get("tic"),
                shared_preview=batch and not independent, preview_features=preview_features,
                reference_trace=windows.eic.read(path) if preview and windows.eic is not traces else None,
            )
            axis = traces.axis_for(path)
            obj.uns["processing"].update(ppm_tol=traces.ppm, resolution=source.resolution, mz_range=list(source.bounds),
                                         centroid_profile=source.centroid_profile, **levels)
            if path in calibrations:
                obj.uns["lockmass"] = lockmass_metadata(source.lockmass, [calibrations[path]])
            if axis.spectrum is not None and (independent or not batch):
                obj.uns["summed_spectra"] = {path.name: self.spectrum_record(axis, obj, levels, source.bounds)}
            records.append((path, {**record, "n_cells": int(obj.n_obs)}))
            objects.append(obj)
            report((i + 1) / (len(traces.frames) + int(batch)),
                   f"{path.name} · {obj.n_obs} 个候选事件 · 特征保留 {obj.n_vars}/{len(axis.mz)}"
                   f" · SNR ≥ {feature_snr:g} · 零值比例 ≤ {params['max_zero_fraction']:.1%}")

        self.active_path = None
        axis = traces.axis_for(records[0][0])
        spectrum = axis.spectrum
        if independent:
            inputs = self.config.input_path
            dataset = Path(inputs).name if isinstance(inputs, (str, Path)) else "selected_files"
            merge_ppm = params["feature_merge_ppm"]
            result = CyESIData._merge_independent_objects(objects, ppm_tolerance=merge_ppm, dataset_name=dataset)
            CyESIData._finish_independent_objects(result, objects, merge_ppm, source.resolution, exclude_ms2, source.bounds)
        elif batch:
            result = CyESIData._merge_shared_objects(
                objects, records, dataset=self.config.input_path, dtype=np.float32, reference_mz=windows.reference_mz,
                reference_mode=windows.reference_mode, ppm_tol=traces.ppm, resolution=source.resolution,
                mz_range=source.bounds, exclude_ms2=exclude_ms2, mz_list=axis.mz,
                spectrum_data=(spectrum.mz, spectrum.intensity) if spectrum else None,
                mass_axis=True if axis.source.startswith("uploaded_") else None,
                lockmass=source.lockmass, calibrations=calibrations, centroid_profile=source.centroid_profile,
            )
        else:
            result = objects[0]
        if axis.local_axes:
            result.uns["summed_spectra"] = {path.name: self.spectrum_record(local, result, levels, source.bounds)
                                            for path, local in axis.local_axes.items() if local.spectrum is not None}
        if axis.source.startswith("uploaded_"):
            result.uns["processing"]["mass_axis_source"] = axis.source
        elif axis.source == "candidate_union":
            result.uns["processing"]["mass_axis_source"] = axis.source
            result.uns["candidate_mz_union"] = axis.mz
        elif axis.source == "sum_cell_frames":
            result.uns["processing"]["mass_axis_source"] = axis.source
            for entry in result.uns["summed_spectra"].values():
                entry["aggregation"] = axis.source
        if windows.logic is not None:
            result.uns["cell_window_logic"] = windows.logic
        if self.overlap_qc:
            result.uns["eic_overlap"] = self.overlap_qc
        if traces.settings and traces.settings.get("overlap_deconvolution"):
            result.uns["processing"].update({key: traces.settings[key] for key in OVERLAP_DEFAULTS})
        result.uns["processing"]["frame_types"] = {
            str(i): {"source_file": path.name, **traces.metadata[path].attrs}
            for i, path in enumerate(traces.frames)
        }
        return result

    def spectrum_record(self, axis, result, levels, bounds):
        spectrum = axis.spectrum
        return {"mz": spectrum.mz, "intensity": spectrum.intensity, "candidate_mz": axis.mz,
                "retained_feature_mz": result.var["mz"].to_numpy(dtype=float), "mz_range": list(bounds),
                "resolution_200": spectrum.resolution, **levels,
                "aggregation": "uploaded" if spectrum.source == "uploaded_spectrum" else spectrum.source}

    def retain_spectra(self, result, summed, picked):
        if not summed:
            return
        records = result.uns.setdefault("summed_spectra", {})
        existing = {(id(record["mz"]), id(record["intensity"])): record for record in records.values()}
        for key, frames, references, spectra in summed:
            items = spectra.items() if isinstance(spectra, dict) else [(None, spectra)]
            levels = {"ms_level": 1} if frames.exclude_ms2 else {"ms_levels": [1, 2]}
            for path, spectrum in items:
                if (record := existing.get((id(spectrum.mz), id(spectrum.intensity)))) is not None:
                    record.setdefault("resolution_200", spectrum.resolution)
                else:
                    axes = picked.get(id(spectrum), [])
                    candidates = np.unique(np.concatenate(axes)) if axes else np.empty(0)
                    name = f"Workflow · {key}" if path is None else f"Workflow · {key} · {path.name}"
                    axis = MassAxis(candidates, spectrum.source, spectrum)
                    record = records[name] = self.spectrum_record(axis, result, levels, frames.bounds)
                    if path is not None:
                        record["source_file"] = path.name
                if len(references):
                    record["reference_mz"] = references


def _sample(x, y, limit=900):
    step = max(1, (len(x) + limit - 1) // limit)
    if step == 1:
        return np.asarray(x), np.asarray(y)
    starts = np.arange(0, len(x), step)
    idx = [start + int(np.argmax(y[start:start + step])) for start in starts]
    return np.asarray(x)[idx], np.asarray(y)[idx]


def _preview(value):
    if isinstance(value, dict):
        path, first = next(iter(value.items()))
        return {"source": path.name, **_preview(first)}
    if isinstance(value, Spectrum):
        x, y = _sample(value.mz, value.intensity)
        return {"mz": x, "intensity": y, "resolution_200": value.resolution}
    if isinstance(value, MassAxis):
        return {"mz": value.mz[:200], "count": len(value.mz)}
    if isinstance(value, (Traces, Windows)):
        windows = value if isinstance(value, Windows) else None
        traces = windows.eic if windows else value
        path = next(iter(traces.frames))
        meta = traces.metadata[path]
        rt = meta["rt"].to_numpy(dtype=float)
        columns = windows.detected[path]["reference_indices"] if windows else np.arange(min(4, len(traces.axis_for(path).mz)))
        data = traces.read(path).iloc[:, list(dict.fromkeys(columns))].copy()
        limit = np.searchsorted(rt, rt[0] + 1200, side="right") if np.all(np.diff(rt) >= 0) else len(rt)
        curves = {}
        for i, mass in enumerate(data.columns):
            x, y = _sample(rt[:limit] / 60., data.iloc[:limit, i].to_numpy())
            curves[str(i)] = {"rt": x, "intensity": y, "mz": float(mass)}
        summary = {"source": path.name, "curves": curves}
        if windows:
            detected = windows.detected[path]
            indices = detected["peak_frames"][detected["reference_confirmed"]]
            summary.update(confirmed_rt=rt[indices[indices < limit]] / 60.,
                           count=sum(int(entry["reference_confirmed"].sum()) for entry in windows.detected.values()))
            if windows.height_qc:
                summary["reference_height_qc"] = windows.height_qc
        return summary
    return {}


def _prefer_inline(denoise, features):
    mode = denoise["denoise_execution"]
    return mode == "inline" or (mode == "auto" and
                               (features["compute_threads"] != 1 or denoise["compute_threads"] != 1))


def _execute_plan(plan, context, files, common, *, batch, report):
    outputs, previews, effective = {}, {}, {}
    summed, picked = [], {}
    consumers = Counter(parent for _, wires in plan for parent in wires.values())
    logic_consumers = Counter(parent for node, wires in plan if node["kind"] == "cell_logic" for parent in wires.values())
    nodes = {node["id"]: (node, inputs) for node, inputs in plan}
    output_node, output_inputs = plan[-1]
    max_zero_fraction = output_node.get("parameters", {}).get("max_zero_fraction", common["max_zero_fraction"])
    denoise_node, denoise_inputs = nodes[output_inputs["peaks"]]
    denoise_params = {**NODE_DEFAULTS, **common, **denoise_node.get("parameters", {})}
    denoise_workers = denoise_params["file_workers"]
    feature_snr = denoise_params["feature_snr"]
    pipeline_enabled = os.getenv("SCMM_V12", "1").lower() not in {"0", "false", "off"}
    _, feature_eic = nodes[denoise_inputs["eic"]]
    feature_frames = nodes[feature_eic["frames"]][0]

    def frame_source(node):
        individual = node.get("parameters", {})
        params = {**NODE_DEFAULTS, **common, **individual}
        params["centroid_profile"] = {**(common.get("centroid_profile") or {}),
                                      **(individual.get("centroid_profile") or {})}
        try:
            return _frame_source(files, params, batch=batch)
        except Exception as error:
            if hasattr(error, "add_note"):
                error.add_note(f"有效质谱帧 ({node['id']}) · 检查文件选择、质量范围与重建参数")
            raise

    output_source = frame_source(feature_frames)
    feature_node = nodes[denoise_inputs["eic"]][0]
    feature_params = {**NODE_DEFAULTS, **common, **feature_node.get("parameters", {})}
    prefetch = (context.save_preview and feature_params["file_workers"] != 1
                and feature_params["extraction_method"] == "centroid" and feature_params["reuse_file_centroids"]
                and not feature_params["overlap_deconvolution"])
    threaded = any(n.get("parameters", {}).get("compute_threads", 1) != 1 for n, _ in plan)
    if (threaded and context.save_preview and feature_params["extraction_method"] == "centroid"
            and feature_params["reuse_file_centroids"] and not feature_params["overlap_deconvolution"]):
        context.tic_source = output_source
    want_inline = _prefer_inline(denoise_params, feature_params)
    pipeline_enabled = (pipeline_enabled and (denoise_workers != 1 or want_inline)
                        and consumers[denoise_inputs["eic"]] == 1)
    for i, (node, wires) in enumerate(plan):
        key, kind = node["id"], node["kind"]
        context.active_path = None
        context.node_id = key
        label = {"reference_eic": "参考离子 EIC", "features": "特征 EIC"}.get(key, NODE_TYPES[kind][0])
        last_percent, last_message = -1, ""

        def step(fraction, message=""):
            nonlocal last_percent, last_message
            percent = min(100, int(fraction * 100))
            if percent < last_percent or (percent == last_percent and (not message or message == last_message)):
                return
            last_percent, last_message = percent, message
            report((i + float(fraction)) / len(plan), f"[workflow:{key}] {label}: {percent}/100"
                   + (f" · {message}" if message else ""))

        step(0.)
        params = {**NODE_DEFAULTS, **common, **node.get("parameters", {})}
        inputs = {port: outputs[parent] for port, parent in wires.items()}
        try:
            if kind == "frames":
                value = output_source if node is feature_frames else frame_source(node)
                params["files"] = [str(path) for path in value.files]
                params["centroid_profile"] = value.centroid_profile
                step(1., f"{len(value.files)} 个文件 · m/z {value.bounds[0]:g}–{value.bounds[1]:g} · R={value.resolution:g}"
                     f" · {'MS1' if value.exclude_ms2 else 'MS1 + MS2'} · lockmass={'on' if value.lockmass else 'off'}"
                     f" · pyOpenMS {oms.__version__}")
            elif kind == "reference_mz":
                references = _reference_values(params["reference_mz"], (0, np.inf))
                if len(references) != 1:
                    raise ValueError("A reference m/z node requires exactly one mass.")
                value = MassAxis(np.unique(references), "reference", reference_mz=references.tolist())
            elif kind in {"sum_spectra", "sum_file_spectra"}:
                value = context.summed_spectrum(inputs["frames"], inputs.get("cells"), params, step,
                                                per_file=kind == "sum_file_spectra")
            elif kind in {"import_spectrum", "import_mz"}:
                value = context.import_axis(key, kind == "import_spectrum", output_source)
            elif kind == "pick_mz":
                if prefetch and feature_eic["mz"] == key:
                    path = output_source.files[0]
                    selection = ranges_for_file(path, context.config.file_ranges, rt_range=context.config.rt_range,
                                                frame_range=context.config.frame_range)
                    context.workers.prefetch_tic(path, not output_source.exclude_ms2, selection)
                    if (pipeline_enabled and not want_inline and plan[i + 1][0] is feature_node
                            and not isinstance(inputs["spectrum"], dict)
                            and context.workers.limit(feature_params["file_workers"], output_source.files) > 1):
                        context.workers.prepare_quantification(denoise_workers, output_source.files)
                value = context.pick_masses(inputs["spectrum"], params)
                step(.99, f"计算线程上限 {context.thread_counts[key]}")
                count = sum(len(axis.mz) for axis in value.values()) if isinstance(value, dict) else len(value.mz)
                origin = effective[wires["spectrum"]]
                message = f"{count} 个候选 m/z · SNR ≥ {params['ms_peak_snr_threshold']}"
                if origin.get("merge_file_candidates"):
                    ppm = origin["feature_merge_ppm"]
                    value = _candidate_union(value.values(), ppm, value)
                    message += f" · 合并后 {len(value.mz)} 个 m/z（{ppm:g} ppm）"
                step(1., message)
            elif kind == "merge_mz":
                value = _merge_candidate_axes(list(inputs.values()), params["feature_merge_ppm"])
            elif kind == "target_merge":
                if expression := params["mass_expression"]:
                    value, excluded = _merge_mass_expression(inputs, expression, params["target_merge_ppm"], files)
                    kept = sum(len(axis.mz) for axis in value.values()) if isinstance(value, dict) else len(value.mz)
                    step(1., f"{kept} m/z, {excluded} excluded")
                else:
                    value = _merge_mass_axes(list(inputs.values()), params["logic_operation"], params["target_merge_ppm"])
            elif kind == "eic":
                final_eic = key == denoise_inputs["eic"]
                pipeline = None
                if (pipeline_enabled and final_eic and plan[i + 1][0] is denoise_node
                        and denoise_inputs["cells"] in outputs):
                    pipeline = (outputs[denoise_inputs["cells"]], denoise_params, max_zero_fraction)
                value = context.eic(inputs["frames"], inputs["mz"], key, params, step,
                                    collect_tic=final_eic, denoise_workers=denoise_workers if final_eic else 1,
                                    pipeline=pipeline)
            elif kind == "cells":
                if params["reference_snr_threshold"] is None:
                    params["reference_snr_threshold"] = feature_snr
                axis = inputs["eic"].axis
                if isinstance(axis, MassAxis) and axis.reference_mz is not None:
                    params["reference_mz"] = axis.reference_mz
                value = context.cells(inputs["eic"], params, step, allow_unobserved=consumers[key] == logic_consumers[key])
            elif kind == "cell_logic":
                value = context.combine_windows(inputs, wires, params["logic_operation"], step)
            elif kind == "denoise":
                value = context.denoise(inputs["eic"], inputs["cells"], params, step,
                                        max_zero_fraction=max_zero_fraction)
            elif kind == "quantify":
                value = context.make_result(inputs["peaks"], params, feature_snr=feature_snr, batch=batch, report=step)
        except Exception as error:
            if hasattr(error, "add_note"):
                error.add_note(f"节点 {label} ({key}) · {i + 1}/{len(plan)} · {last_percent}%")
                if context.active_path is not None:
                    error.add_note(f"文件 {context.active_path}")
            raise
        effective[key] = {name: params[name] for name in NODE_TYPES[kind][3]}
        outputs[key] = value
        if context.save_preview:
            if kind in {"sum_spectra", "sum_file_spectra"}:
                windows = inputs.get("cells")
                summed.append((key, inputs["frames"], windows.reference_mz if windows is not None else (), value))
            elif kind == "pick_mz":
                local = value if isinstance(value, dict) else value.local_axes
                for axis in (local.values() if local else [value]):
                    picked.setdefault(id(axis.spectrum), []).append(axis.mz)
            if preview := _preview(value):
                previews[key] = preview
        for parent in wires.values():
            consumers[parent] -= 1
            if not consumers[parent]:
                outputs.pop(parent)
        step(1.)
    context.retain_spectra(value, summed, picked)
    return value, previews, effective
