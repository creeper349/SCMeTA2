from typing import Literal, Tuple, Dict, Any
import scipy
from datetime import datetime
from itertools import tee
from concurrent.futures import ThreadPoolExecutor
import pyopenms as oms
import pandas as pd
import numpy as np
import os
import logging
from .thermo_raw import load_thermo_raw
from ._acceleration import native_kernels
from .trim import selected_frames
from .profile import (
    FrameProfiles, build_orbitrap_grid, is_centroid_scan, orbitrap_fwhm_at_mz, orbitrap_resolution_at_mz,
)
from ..util.parallel import batches, ordered_map, worker_count
from ..util.peak import _valley_boundary

def load_single_file(
    path: str,
    format: Literal['auto', 'mzML', 'mzXML'] = 'mzML',
    msconvert_path=None,
    centroid_ms2=False,
) -> Tuple[oms.MSExperiment, Dict[str, Any]]:
    original_path = os.path.abspath(path)
    source_file = os.path.basename(os.path.normpath(path))
    exp = oms.MSExperiment()
    if format == 'auto':
        suffix = os.path.splitext(path)[1].lower()
        if suffix == '.mzml':
            format = 'mzML'
        elif suffix == '.mzxml':
            format = 'mzXML'
        elif suffix == '.raw':
            exp, raw_metadata = load_thermo_raw(path, centroid_ms2=True) if centroid_ms2 else load_thermo_raw(path)
            metadata = {
                "name": os.path.splitext(source_file)[0],
                "source_file": source_file,
                "path": original_path,
                "converted_from_raw": False,
                **raw_metadata,
            }
            logging.info(f"Loaded Thermo RAW file from: {original_path}")
            return exp, metadata
        else:
            raise ValueError(f"Unsupported MS file format: {suffix or path}")
    if format == 'mzML':
        oms.MzMLFile().load(path, exp)
    elif format == 'mzXML':
        oms.MzXMLFile().load(path, exp)

    timestamp_text = exp.getDateTime().get()
    try:
        timestamp = datetime.strptime(
            timestamp_text, "%Y-%m-%d %H:%M:%S"
        ).timestamp()
    except (TypeError, ValueError):
        timestamp = float("nan")
    metadata = {
        "name": os.path.splitext(source_file)[0],
        "source_file": source_file,
        "path": original_path,
        "timestamp": timestamp,
        "instrument": exp.getInstrument().getName(),
        "converted_from_raw": False,
    }
    logging.info(f"Loaded MS file from: {original_path}")

    return exp, metadata

def _prepare_sorted_unique_peaks(mz: np.ndarray, inten: np.ndarray):

    mz = np.asarray(mz, dtype=np.float64)
    inten = np.asarray(inten, dtype=np.float64)

    valid = np.isfinite(mz) & np.isfinite(inten)
    mz = mz[valid]
    inten = inten[valid]

    if mz.size == 0:
        return mz, inten

    if np.any(np.diff(mz) < 0):
        order = np.argsort(mz)
        mz = mz[order]
        inten = inten[order]

    if mz.size > 1:
        uniq_mz, inverse = np.unique(mz, return_inverse=True)
        if uniq_mz.size != mz.size:
            new_inten = np.zeros_like(uniq_mz, dtype=np.float64)
            np.add.at(new_inten, inverse, inten)
            mz = uniq_mz
            inten = new_inten

    return mz, inten

def _native_arrays(mz, inten):
    return (isinstance(mz, np.ndarray) and isinstance(inten, np.ndarray)
            and mz.dtype == np.float64 and inten.dtype == np.float32
            and mz.flags.c_contiguous and inten.flags.c_contiguous)


def sum_spec(
    exp: oms.MSExperiment,
    mz_range=(100.0, 1000.0),
    resolution_200: float = 35000.0,
    points_per_fwhm: float = 5.0,
    ms_level: int = 1,
    normalize: bool = False,
    zero_outside: bool = True,
    intensity_dtype=np.float32,
    rt_range=None,
    frame_range=None,
    lockmass_factors=None,
    include_ms2=False,
    frame_ids=None,
    progress_callback=None,
    parallel_workers=1,
    centroid_profile=None,
    backend="auto",
):

    kernels = native_kernels(backend)
    mz_min, mz_max = map(float, mz_range)
    mz_grid = build_orbitrap_grid(mz_range=(mz_min, mz_max), resolution_200=resolution_200,
                                   points_per_fwhm=points_per_fwhm)
    frames = selected_frames(exp, ms_level=ms_level, include_ms2=include_ms2, rt_range=rt_range,
                             frame_range=frame_range, frame_ids=frame_ids)
    profiles = FrameProfiles(mz_range, resolution_200, centroid_profile, lockmass_factors)
    frames = profiles.selected(frames)
    total = len(frame_ids) if frame_ids is not None else exp.getNrSpectra() if progress_callback else 0
    step = max(total // 100, 1)
    workers = worker_count(parallel_workers)

    acc = np.zeros_like(mz_grid, dtype=np.float64)

    def samples():
        for frame_id, spec, centroid in frames:
            try:
                mz, inten = profiles.samples(frame_id, spec, centroid)
                yield centroid, mz, inten
            except Exception as error:
                if hasattr(error, "add_note"):
                    error.add_note(f"Spectrum summation · frame_id={frame_id} · {spec.getNativeID()}")
                raise

    def accumulate(selected):
        used = 0
        for centroid, mz, inten in selected:
            if not centroid:
                if kernels is not None and _native_arrays(mz, inten):
                    count = kernels.add_profile(mz, inten, mz_grid, acc, zero_outside)
                    if count >= 0:
                        used += count
                        continue
                mz, inten = _prepare_sorted_unique_peaks(mz, inten)
            if not mz.size or mz[-1] < mz_min or mz[0] > mz_max:
                continue
            if mz is mz_grid:
                acc[:] += inten
            elif zero_outside:
                acc[:] += np.interp(mz_grid, mz, inten, left=0., right=0.)
            else:
                acc[:] += np.interp(mz_grid, mz, inten)
            used += 1
        return used

    if workers == 1 or not hasattr(kernels, "ScanBatch"):
        def tracked_frames():
            for position, frame in enumerate(samples(), 1):
                if progress_callback is not None and position % step == 0:
                    progress_callback(position / total)
                yield frame

        total_spectra = accumulate(tracked_frames())
    else:
        # Only the producer reads RAW handles. While it reads the next block,
        # each tile accumulates the current scans in acquisition order.
        width = (len(acc) + workers - 1) // workers
        tiles = [slice(i, i + width) for i in range(0, len(acc), width)]
        total_spectra = processed = 0
        pending = []
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="scmm-sum") as pool:
            for batch in batches(samples(), 32):
                scans = kernels.ScanBatch((x, y) if not centroid and _native_arrays(x, y) else None
                                          for centroid, x, y in batch)
                used = scans.prepare_sum(mz_grid)
                for task in pending:
                    task.result()
                pending = []
                if used < 0:
                    used = accumulate(batch)
                elif used:
                    pending = [pool.submit(scans.add_tile, mz_grid[t], acc[t], zero_outside) for t in tiles]
                total_spectra += used
                processed += len(batch)
                if progress_callback is not None:
                    progress_callback(processed / total)
            for task in pending:
                task.result()

    if total_spectra == 0:
        levels = f"MS{ms_level}/MS2" if include_ms2 else f"MS{ms_level}"
        raise ValueError(f"No {levels} spectra found.")

    out_intensity = acc / total_spectra if normalize else acc

    spec_out = oms.MSSpectrum()
    spec_out.setMSLevel(ms_level)
    spec_out.setType(oms.SpectrumSettings.SpectrumType.PROFILE)
    spec_out.setMetaValue("centroid_frames", profiles.centroid_count)
    spec_out.setMetaValue("profile_frames", profiles.profile_count)
    spec_out.setRT(0.0)
    intensity_dtype = np.dtype(intensity_dtype)
    if intensity_dtype.kind != "f":
        raise TypeError("intensity_dtype must be a floating-point dtype.")

    spec_out.set_peaks((
        mz_grid.copy(),  # pyOpenMS 3.6 requires a writable buffer.
        out_intensity.astype(intensity_dtype, copy=False)
    ))

    spec_out.setMetaValue("n_summed_spectra", int(total_spectra))
    spec_out.setMetaValue("resolution_200", float(resolution_200))
    spec_out.setMetaValue("points_per_fwhm", float(points_per_fwhm))
    spec_out.setMetaValue("mz_min", float(mz_min))
    spec_out.setMetaValue("mz_max", float(mz_max))
    spec_out.setMetaValue("grid_type", "orbitrap_variable_fwhm")
    spec_out.setMetaValue("interpolation", "linear")
    spec_out.setMetaValue("normalized", int(bool(normalize)))

    return spec_out

def _targeted_peak_positions(mz, intensity, peaks, intervals, resolution, window_factor):
    # With nonnegative heights, a weighted centroid cannot leave its sample
    # window. The envelope includes one extra point around the rounded radius.
    if (len(mz) < 3 or mz[0] <= 0 or not np.isfinite(mz).all()
            or not (np.isfinite(resolution) and resolution > 0 and np.isfinite(window_factor))):
        return np.arange(len(peaks))
    spacing = (mz[peaks + 1] - mz[peaks - 1]) / 2
    valid = spacing > 0
    points = np.divide(window_factor * orbitrap_fwhm_at_mz(mz[peaks], resolution), spacing,
                       where=valid, out=np.zeros(len(peaks)))
    radius = np.where(valid, np.clip(np.ceil(points) + 1, 2, len(mz)), 0).astype(np.intp)
    left = np.maximum(0, peaks - radius)
    right = np.minimum(len(mz) - 1, peaks + radius)
    closest = np.searchsorted(intervals[:, 1], mz[left])
    in_range = closest < len(intervals)
    in_range[in_range] = intervals[closest[in_range], 0] <= mz[right[in_range]]
    exceptional = ~np.isfinite(intensity) | (intensity < 0)
    if exceptional.any():
        # A signed peak window can place the centroid outside its m/z span.
        counts = np.r_[0, np.cumsum(exceptional)]
        in_range |= counts[right + 1] > counts[left]
    return np.flatnonzero(in_range)


def _peak_indices(intensity, prominence_ratio, distance):
    prom = None
    if prominence_ratio is not None:
        maximum = np.max(intensity)
        if maximum <= 0:
            return np.empty(0, dtype=np.intp)
        prom = maximum * prominence_ratio
    return scipy.signal.find_peaks(intensity, prominence=prom, distance=distance)[0]


def extract_peaks(
    spec: oms.MSSpectrum,
    dtype=np.float32,
    mz_dtype=np.float64,
    prominence_ratio: float = None,
    distance: int = 3,
    method: str = "centroid",    
    resolution_200: float = 35000.0, 
    window_fwhm_factor: float = 1.0,   
    centroid_intensity_mode: str = "apex",
    mass_divisor: float = 1.0,
    match_ranges: np.ndarray | None = None,
    backend="auto",
) -> Tuple[np.ndarray, np.ndarray]:

    # m/z values remain float64 by default because centroid locations and ppm
    # matching are precision-sensitive.  ``dtype`` controls intensity storage and
    # defaults to float32, which is the large-memory path in raw-MS processing.
    intensity_dtype = np.dtype(dtype)
    mz_dtype = np.dtype(mz_dtype)
    if intensity_dtype.kind != "f" or mz_dtype.kind != "f":
        raise TypeError("dtype and mz_dtype must be floating-point dtypes.")

    masses, intensities = spec if isinstance(spec, tuple) else spec.get_peaks()
    mz = np.asarray(masses, dtype=mz_dtype)
    if mass_divisor != 1.0:
        mz = mz / mass_divisor
    # Peak localization/centroiding is kept in float64 to preserve the previous
    # numerical behavior near ppm-matching boundaries.  Only the returned peak
    # intensity vector is down-cast to the configurable storage dtype.
    intensity = np.asarray(intensities, dtype=np.float64)

    if mz.size == 0:
        return np.array([], dtype=mz_dtype), np.array([], dtype=intensity_dtype)

    # Ensure sorted
    if mz.size > 1 and np.any(np.diff(mz) < 0):
        order = np.argsort(mz)
        mz = mz[order]
        intensity = intensity[order]

    peak_idx = _peak_indices(intensity, prominence_ratio, distance)

    if peak_idx.size == 0:
        return np.array([], dtype=mz_dtype), np.array([], dtype=intensity_dtype)

    peak_mz_out = []
    peak_int_out = []

    n = mz.size

    boundaries = {0: 0, len(peak_idx): n}
    positions = range(len(peak_idx))
    if match_ranges is not None:
        positions = _targeted_peak_positions(mz, intensity, peak_idx, match_ranges, resolution_200,
                                            window_fwhm_factor)

    kernels = native_kernels(backend)
    if (kernels is not None and method == "centroid" and mz_dtype == np.float64
            and centroid_intensity_mode in ("apex", "sum") and mz[0] > 0
            and np.isfinite(mz).all() and np.isfinite(intensity).all()
            and np.isfinite(resolution_200) and resolution_200 > 0 and np.isfinite(window_fwhm_factor)):
        if match_ranges is None:
            positions = np.arange(len(peak_idx), dtype=np.intp)
        centers, heights = kernels.centroid_heights(
            np.ascontiguousarray(mz), np.ascontiguousarray(intensity), peak_idx, positions,
            resolution_200, window_fwhm_factor, centroid_intensity_mode == "sum",
        )
        return centers, heights.astype(intensity_dtype, copy=False)

    for peak_number in positions:
        i = peak_idx[peak_number]
        mz0 = float(mz[i])

        fwhm = orbitrap_fwhm_at_mz(mz0, resolution_200)

        if i == 0:
            dm_local = float(mz[1] - mz[0]) if n > 1 else np.nan
        elif i == n - 1:
            dm_local = float(mz[-1] - mz[-2])
        else:
            dm_local = float((mz[i + 1] - mz[i - 1]) / 2.0)

        if (not np.isfinite(dm_local)) or dm_local <= 0:
            peak_mz_out.append(mz[i])
            peak_int_out.append(intensity[i])
            continue

        half_window_pts = max(
            1,
            int(np.ceil(window_fwhm_factor * fwhm / dm_local))
        )

        left = max(0, i - half_window_pts)
        right = min(n, i + half_window_pts + 1)
        if method == "centroid":
            for j in (peak_number, peak_number + 1):
                if j not in boundaries:
                    boundaries[j] = _valley_boundary(intensity, peak_idx[j - 1], peak_idx[j])
            left = max(left, boundaries[peak_number])
            right = min(right, boundaries[peak_number + 1])

        mz_win = mz[left:right]
        int_win = intensity[left:right]

        if mz_win.size == 0:
            peak_mz_out.append(mz[i])
            peak_int_out.append(intensity[i])
            continue

        if method == "centroid":
            s = np.sum(int_win)
            if s <= 0:
                peak_mz = mz[i]
            else:
                peak_mz = np.sum(mz_win * int_win) / s

            if centroid_intensity_mode == "apex":
                peak_int = intensity[i]
            elif centroid_intensity_mode == "sum":
                peak_int = s
            else:
                raise ValueError("centroid_intensity_mode must be 'apex' or 'sum'")

            peak_mz_out.append(peak_mz)
            peak_int_out.append(peak_int)
            continue

        elif method == "parabola":
            if i == 0 or i == n - 1:
                peak_mz_out.append(mz[i])
                peak_int_out.append(intensity[i])
                continue

            x1, x2, x3 = float(mz[i - 1]), float(mz[i]), float(mz[i + 1])
            y1, y2, y3 = float(intensity[i - 1]), float(intensity[i]), float(intensity[i + 1])

            x1l = x1 - x2
            x2l = 0.0
            x3l = x3 - x2

            denom = (x1l - x2l) * (x1l - x3l) * (x2l - x3l)
            if denom == 0:
                peak_mz_out.append(mz[i])
                peak_int_out.append(intensity[i])
                continue

            a = (x3l * (y2 - y1) + x2l * (y1 - y3) + x1l * (y3 - y2)) / denom
            b = (x3l**2 * (y1 - y2) + x2l**2 * (y3 - y1) + x1l**2 * (y2 - y3)) / denom
            c = y2

            if a >= 0:
                peak_mz_out.append(mz[i])
                peak_int_out.append(intensity[i])
                continue

            x_peak_local = -b / (2.0 * a)

            if x_peak_local < x1l or x_peak_local > x3l:
                peak_mz_out.append(mz[i])
                peak_int_out.append(intensity[i])
                continue

            peak_mz = x2 + x_peak_local
            peak_int = a * x_peak_local**2 + b * x_peak_local + c

            peak_mz_out.append(peak_mz)
            peak_int_out.append(peak_int)
            continue

        else:
            raise ValueError("method must be 'centroid' or 'parabola'")

    return (
        np.asarray(peak_mz_out, dtype=mz_dtype),
        np.asarray(peak_int_out, dtype=intensity_dtype),
    )

def _window_signal(mz, intensity, targets, half_width, limits, reduction, sigma_fraction, dtype):
    starts = np.searchsorted(mz, limits[0], side="left")
    counts = np.searchsorted(mz, limits[1], side="right") - starts
    covered = counts > 0
    result = np.zeros(len(targets), dtype=dtype)
    if not covered.any():
        return result
    counts = counts[covered]
    offsets = np.cumsum(counts) - counts
    indices = np.repeat(starts[covered] - offsets, counts) + np.arange(counts.sum())
    samples = intensity[indices].astype(np.float64, copy=False)
    if reduction == "max":
        result[covered] = np.maximum.reduceat(samples, offsets)
        return result
    if reduction in {"bartlett", "gaussian"}:
        distance = np.abs(mz[indices] - np.repeat(targets[covered], counts)) / np.repeat(half_width[covered], counts)
        weights = np.maximum(1. - distance, 0.) if reduction == "bartlett" else np.exp(-0.5 * (distance / sigma_fraction)**2)
        samples = samples * weights
    result[covered] = np.add.reduceat(samples, offsets)
    return result


def _nearest_peak_indices(mz, targets, ppm):
    position = np.searchsorted(mz, targets)
    left = np.maximum(position - 1, 0)
    right = np.minimum(position, len(mz) - 1)
    dl, dr = np.abs(mz[left] - targets), np.abs(mz[right] - targets)
    nearest = np.where(dl <= dr, left, right)
    inside = np.minimum(dl, dr) / targets * 1e6 <= ppm
    return nearest, inside


def _nearest_peak_signal(mz, intensity, targets, ppm):
    nearest, inside = _nearest_peak_indices(mz, targets, ppm)
    return np.where(inside, intensity[nearest], 0)


def align_frame(
        exp: oms.MSExperiment,
        mz_list,
        ppm: float = 10.0,
        ms_level: int = 1,
        aggregate: str = "max",   # "sum" | "max"
        dtype=np.float32,
        mz_dtype=np.float64,
        out=None,
        rt_range=None,
        frame_range=None,
        lockmass_factors=None,
        collect_tic=False,
        include_ms2=False,
        progress_callback=None,
        extraction_method="centroid",
        window_reduction="sum",
        gaussian_sigma_fraction=0.5,
        centroid_match="legacy_max",
        reuse_file_centroids=False,
        raw_centroid_peaks=None,
        overlap_deconvolution=False,
        overlap_distance_fwhm=2.,
        overlap_interference_mz="",
        parallel_workers=1,
        centroid_profile=None,
        mz_range=None,
        overlap_settings=None,
        backend="auto",
        algorithm_settings=None,
        **kwargs
    ):
    """Align selected spectral frames to a target m/z list.

    Parameters
    ----------
    exp : pyopenms.MSExperiment
        Input experiment.
    mz_list : array-like
        Target m/z values. Their original order defines output columns.
    ppm : float, default=10.0
        Maximum nearest-target mass error in ppm.
    ms_level : int, default=1
        MS level to align.
    parallel_workers : int, default=1
        Upper bound on scan workers. Use 0 to allow all logical CPUs.
    backend : {"auto", "native", "python"}
        Use the optional compiled kernels when available or force the original implementation.
    aggregate : {"sum", "max"}, default="max"
        Rule used when multiple extracted peaks map to the same target.
    dtype : numpy dtype, default=np.float32
        Intensity/output dtype.
    mz_dtype : numpy dtype, default=np.float64
        m/z computation dtype.
    out : numpy.ndarray, optional
        Writable preallocated array with shape ``(n_frames, n_targets)``.
        When supplied, alignment is written directly into this buffer and no
        separate frame x feature intensity matrix is allocated. The buffer is
        zero-filled before alignment.

    Returns
    -------
    data : pandas.DataFrame
        View-like DataFrame wrapper around the aligned output array.
    peak_meta : pandas.DataFrame
        Retention-time metadata indexed by original frame id.

    Notes
    -----
    Providing ``out`` changes only storage, not matching or aggregation logic.
    The returned DataFrame preserves the historical API.
    Centroid calculations are limited to peaks that could match a target.
    ``extraction_method`` selects centroid matching, profile interpolation, or
    independent ppm windows. Acquired centroids are first reconstructed with
    the same settings and mass range as the summed spectrum. Gaussian sigma is a
    fraction of the ppm half-width, and weights are truncated at that window.
    Optional fixed-mass fitting overrides overlapping columns with Profile peak
    heights. Pass fitting options from scMM.overlap_settings.FIT_DEFAULTS in
    overlap_settings or as keyword arguments. Explicit keywords take precedence.
    NaN denotes an unavailable or unresolved measurement.
    """

    intensity_dtype = np.dtype(dtype)
    mz_dtype = np.dtype(mz_dtype)
    if intensity_dtype.kind != "f" or mz_dtype.kind != "f":
        raise TypeError("dtype and mz_dtype must be floating-point dtypes.")

    targets = np.asarray(mz_list, dtype=mz_dtype)
    if targets.ndim != 1 or targets.size == 0:
        raise ValueError("mz_list must be a non-empty 1D array-like.")
    if extraction_method not in {"centroid", "window", "linear"}:
        raise ValueError(f"Unknown EIC extraction method: {extraction_method}")
    if extraction_method == "window":
        if not np.isfinite(ppm) or ppm <= 0 or np.any(~np.isfinite(targets) | (targets <= 0)):
            raise ValueError("Window EIC requires positive, finite target masses and ppm tolerance.")
        if window_reduction not in {"sum", "max", "bartlett", "gaussian"}:
            raise ValueError(f"Unknown EIC window intensity rule: {window_reduction}")
        if window_reduction == "gaussian" and not (np.isfinite(gaussian_sigma_fraction) and gaussian_sigma_fraction > 0):
            raise ValueError("Gaussian sigma must be positive and finite.")
    if extraction_method == "centroid":
        if centroid_match not in {"legacy_max", "nearest"}:
            raise ValueError(f"Unknown centroid matching rule: {centroid_match}")
        if not np.isfinite(ppm) or ppm < 0 or np.any(~np.isfinite(targets) | (targets <= 0)):
            raise ValueError("Centroid EIC requires positive, finite target masses and finite nonnegative ppm.")

    order = np.argsort(targets)
    targets_sorted = targets[order]

    n_targets = targets_sorted.size
    resolution = kwargs.get("resolution_200", 70000.0)
    half_width = targets * ppm * 1e-6 if extraction_method == "window" else None
    limits = (targets - half_width, targets + half_width) if half_width is not None else None
    match_ranges = None
    if extraction_method == "centroid":
        padding = targets_sorted * ppm * 1e-6 + 8 * np.spacing(targets_sorted)
        match_ranges = np.column_stack((targets_sorted - padding, targets_sorted + padding))
        if ppm >= 1e6:
            match_ranges = np.array([[match_ranges[:, 0].min(), match_ranges[-1, 1]]])

    if mz_range is None:
        mz_range = (targets_sorted[0] * .99, targets_sorted[-1] * 1.01)
    from ..workflow.algorithms import EICFrame, pick_peaks, resolve_algorithm, signal_array

    eic = resolve_algorithm("eic", algorithm_settings)
    centroid_picker = resolve_algorithm("centroid", algorithm_settings)
    if centroid_picker and (eic or extraction_method != "centroid"):
        raise ValueError("A frame centroid picker requires centroid matching and the built-in EIC extractor.")
    profiles = FrameProfiles(mz_range, resolution, centroid_profile, lockmass_factors)
    spectra = selected_frames(exp, ms_level=ms_level, include_ms2=include_ms2, rt_range=rt_range, frame_range=frame_range)
    if extraction_method != "centroid" or eic or centroid_picker:
        raw_centroid_peaks = None
    if out is not None or rt_range is not None or not hasattr(exp, "getNrSpectra"):
        if hasattr(exp, "iter_spectra"):
            # Count selected metadata without retaining lazy Profile blocks for the entire run.
            capacity = sum(1 for _ in spectra)
            spectra = selected_frames(exp, ms_level=ms_level, include_ms2=include_ms2,
                                      rt_range=rt_range, frame_range=frame_range)
        else:
            spectra = list(spectra)
            capacity = len(spectra)
    else:
        capacity = exp.getNrSpectra()
        if frame_range is not None:
            start, stop = frame_range
            capacity = max(0, min(capacity, int(stop) + 1) - max(0, int(np.ceil(start))))
    rt_list = []
    frame_ids = []
    native_ids = []
    ms_levels = []
    tics = []

    if out is None:
        X = np.zeros((capacity, n_targets), dtype=intensity_dtype)
    else:
        if not isinstance(out, np.ndarray):
            raise TypeError("out must be a writable numpy.ndarray or None.")
        if out.shape != (capacity, n_targets):
            raise ValueError(
                "out has incompatible shape: "
                f"expected {(capacity, n_targets)}, got {out.shape}."
            )
        if not out.flags.writeable:
            raise ValueError("out must be writable.")
        if np.dtype(out.dtype) != intensity_dtype:
            raise TypeError(
                "out dtype must match dtype exactly: "
                f"expected {intensity_dtype.name}, got {out.dtype}."
            )
        X = out
        # ``aligned_matrix`` is allocated with np.empty in the multi-file path.
        # Zero the assigned row slice before sparse peak writes so unmatched
        # frame-feature entries retain the same value as the historical
        # np.zeros-based implementation.
        X.fill(0)

    kernels = native_kernels(backend)
    fast_rows = (kernels is not None and intensity_dtype == np.float32 and mz_dtype == np.float64
                 and X.flags.c_contiguous and np.isfinite(targets).all())
    if extraction_method == "window":
        sample_mode = {"sum": 1, "max": 2, "bartlett": 3, "gaussian": 4}[window_reduction]
        fast_rows = fast_rows and np.all(half_width > 0) and np.all(np.diff(limits[0][order]) >= 0)
    else:
        sample_mode = 0
    selected = profiles.selected(spectra)
    overlap = None
    if overlap_deconvolution:
        from .eic_overlap import OverlapPlan
        from ..overlap_settings import FIT_DEFAULTS

        options = dict(overlap_settings or {})
        options.update({name: kwargs[name] for name in FIT_DEFAULTS if name in kwargs})
        calibration, selected = tee(selected)
        overlap = OverlapPlan(targets, overlap_interference_mz, resolution, float(overlap_distance_fwhm),
                              calibration, options, backend=backend)
        del calibration
        if len(overlap.columns) == n_targets:
            raw_centroid_peaks = None

    distance = kwargs.get("distance", 3)
    prominence = kwargs.get("prominence_ratio")
    peak_method = kwargs.get("method", "centroid")
    window_factor = kwargs.get("window_fwhm_factor", 1.0)
    height_mode = kwargs.get("centroid_intensity_mode", "apex")

    def align_one(row_idx, stored_peaks, samples, unsorted):
        if centroid_picker:
            stored_peaks = pick_peaks(centroid_picker, *samples, resolution)
        if stored_peaks is not None:
            mz, inten = stored_peaks
        else:
            mz, inten = samples
            if not mz.size:
                return
            if extraction_method != "centroid":
                if (fast_rows and not unsorted and _native_arrays(mz, inten)
                        and kernels.profile_eic(mz, inten, targets_sorted, order, ppm if sample_mode else 0.,
                                                sample_mode, gaussian_sigma_fraction if sample_mode == 4 else 1.,
                                                X[row_idx])):
                    return
                if unsorted or (unsorted is None and np.any(mz[1:] < mz[:-1])):
                    order_by_mass = np.argsort(mz, kind="stable")
                    mz, inten = mz[order_by_mass], inten[order_by_mass]
                if extraction_method == "linear":
                    X[row_idx] = np.interp(targets, mz, inten, left=0., right=0.)
                else:
                    X[row_idx] = _window_signal(mz, inten, targets, half_width, limits, window_reduction,
                                                gaussian_sigma_fraction, intensity_dtype)
                return
            mz, inten = extract_peaks(
                (mz, inten), dtype=dtype, mz_dtype=mz_dtype,
                prominence_ratio=prominence, distance=distance, method=peak_method,
                resolution_200=resolution,
                window_fwhm_factor=window_factor, centroid_intensity_mode=height_mode,
                match_ranges=match_ranges,
                backend=backend,
            )

        if mz.size == 0:
            return

        mz = np.asarray(mz, dtype=mz_dtype)
        inten = np.asarray(inten, dtype=intensity_dtype)

        if fast_rows and centroid_match == "legacy_max" and aggregate == "max":
            kernels.legacy_max(np.ascontiguousarray(mz), np.ascontiguousarray(inten),
                               targets_sorted, order, ppm, X[row_idx])
            return

        if (fast_rows and centroid_match == "nearest" and mz.flags.c_contiguous and inten.flags.c_contiguous
                and kernels.sorted_masses(mz)):
            kernels.nearest(mz, inten, targets_sorted, order, ppm, X[row_idx])
            return

        if mz.size >= 2 and np.any(np.diff(mz) < 0):
            idx = np.argsort(mz)
            mz = mz[idx]
            inten = inten[idx]

        if centroid_match == "nearest":
            X[row_idx] = _nearest_peak_signal(mz, inten, targets, ppm)
            return

        # For each extracted peak, find nearest target
        pos = np.searchsorted(targets_sorted, mz)

        left_idx = pos - 1
        right_idx = pos

        left_valid = left_idx >= 0
        right_valid = right_idx < n_targets

        left_ppm = np.full(mz.shape, np.inf, dtype=np.float64)
        right_ppm = np.full(mz.shape, np.inf, dtype=np.float64)

        if np.any(left_valid):
            t_left = targets_sorted[left_idx[left_valid]]
            left_ppm[left_valid] = np.abs(mz[left_valid] - t_left) / t_left * 1e6

        if np.any(right_valid):
            t_right = targets_sorted[right_idx[right_valid]]
            right_ppm[right_valid] = np.abs(mz[right_valid] - t_right) / t_right * 1e6

        choose_left = left_ppm <= right_ppm
        best_idx = np.where(choose_left, left_idx, right_idx)
        best_ppm = np.where(choose_left, left_ppm, right_ppm)

        matched = (best_idx >= 0) & (best_idx < n_targets) & (best_ppm <= ppm)
        if not np.any(matched):
            return

        # ``best_idx`` indexes the sorted target array.  Map matched indices back
        # to the original target-column order *before* writing.  This is
        # mathematically equivalent to the previous final ``X[:, inv_order]``
        # operation, but avoids allocating a second full frame x feature matrix.
        tgt_idx = order[best_idx[matched]]
        tgt_int = inten[matched].astype(intensity_dtype, copy=False)

        if aggregate == "sum":
            np.add.at(X[row_idx], tgt_idx, tgt_int)

        elif aggregate == "max":
            s = np.argsort(tgt_idx)
            tgt_idx_s = tgt_idx[s]
            tgt_int_s = tgt_int[s]

            uniq, start = np.unique(tgt_idx_s, return_index=True)
            max_vals = np.maximum.reduceat(tgt_int_s, start)
            X[row_idx, uniq] = np.maximum(X[row_idx, uniq], max_vals)

        else:
            raise ValueError("aggregate must be 'sum' or 'max'")

    inline = None
    if (raw_centroid_peaks is not None and centroid_match == "nearest" and overlap is None
            and not profiles.factors and intensity_dtype == np.float32 and mz_dtype == np.float64
            and hasattr(exp, "inline_reference")):
        inline = exp.inline_reference(targets, ppm)

    fitting = overlap is not None and bool(overlap.groups)

    def frame_rows():
        for row_idx, (frame_id, spec, centroid) in enumerate(selected):
            try:
                rt_list.append(spec.getRT())
                frame_ids.append(frame_id)
                native_ids.append(spec.getNativeID())
                ms_levels.append(spec.getMSLevel())
                if collect_tic:
                    tics.append(spec.calculateTIC())
                # Resolve all lazy Profile blocks and file handles on the producer.
                stored = samples = None
                raw = fitting and not centroid and ms_levels[-1] == 1
                if inline is None:
                    if not centroid and raw_centroid_peaks is not None and spec.metaValueExists("thermo_scan_number"):
                        stored = raw_centroid_peaks(int(spec.getMetaValue("thermo_scan_number")))
                        divisor = profiles.factors.get(frame_id, 1.)
                        if stored is not None and divisor != 1.:
                            stored = stored[0] / divisor, stored[1]
                    if raw or eic or (stored is None and (not fitting or len(overlap.columns) < n_targets)):
                        samples = profiles.samples(frame_id, spec, centroid)
                unsorted = False
                if not centroid and (raw or eic or centroid_picker or extraction_method != "centroid"):
                    unsorted = None if fast_rows and not (raw or eic or centroid_picker) else not spec.isSorted()
                if samples is not None and (eic or centroid_picker) and unsorted:
                    permutation = np.argsort(samples[0], kind="stable")
                    samples = samples[0][permutation], samples[1][permutation]
                    unsorted = False
            except Exception as error:
                if hasattr(error, "add_note"):
                    error.add_note(f"EIC ({extraction_method}) · frame_id={frame_id} · {spec.getNativeID()}")
                raise
            yield row_idx, frame_id, stored, samples, raw, unsorted

    def align_row(row):
        i, frame, stored, samples, raw, unsorted = row
        try:
            if inline is not None:
                X[i] = inline[frame]
                return
            if not eic and (not fitting or len(overlap.columns) < n_targets):
                align_one(i, stored, samples, unsorted)
            if fitting:
                mz, signal = samples if raw else (None, None)
                if raw and unsorted:
                    permutation = np.argsort(mz, kind="stable")
                    mz, signal = mz[permutation], signal[permutation]
                overlap.apply(frame, mz, signal, X[i])
        except Exception as error:
            if hasattr(error, "add_note"):
                error.add_note(f"EIC ({extraction_method}) · frame_id={frame} · {native_ids[i]}")
            raise

    workers = worker_count(parallel_workers)
    batched = fast_rows and inline is None and not (fitting or eic or centroid_picker)
    fused = (batched and extraction_method == "centroid" and peak_method == "centroid"
             and height_mode in ("apex", "sum") and np.isfinite(resolution) and resolution > 0
             and np.isfinite(window_factor) and (centroid_match == "nearest" or aggregate == "max"))
    stored_batch = (batched and raw_centroid_peaks is not None and capacity > 64
                    and (centroid_match == "nearest" or aggregate == "max"))
    sample_batch = batched and extraction_method != "centroid"
    use_batch = stored_batch or sample_batch
    if batched and (capacity <= 64 or n_targets < 8):
        workers = 1

    def prepare_row(row):
        samples = row[3]
        if samples is None or not _native_arrays(*samples):
            return None
        mz, signal = samples
        intensity = kernels.prepare_centroid(mz, signal)
        if intensity is None:
            return None
        try:
            return mz, intensity, _peak_indices(intensity, prominence, distance)
        except Exception as error:
            if hasattr(error, "add_note"):
                error.add_note(f"EIC (centroid) · frame_id={row[1]} · {native_ids[row[0]]}")
            raise

    def match_centroids(batch, prepared, missing=None):
        start, end = batch[0][0], batch[-1][0] + 1
        fallback = kernels.centroid_eic(prepared, targets_sorted, order, ppm, resolution, window_factor,
                                        height_mode == "sum", centroid_match == "legacy_max", X[start:end])
        if missing is not None:
            missing = set(missing)
            fallback = [i for i in fallback if i in missing]
        for index in fallback:
            align_row(batch[index])
        return end

    step = max(capacity // 100, 1)
    if eic:
        def extract_batch(batch):
            start, end = batch[0][0], batch[-1][0] + 1
            frames = tuple(EICFrame(i, rt_list[row], *samples) for row, i, _, samples, _, _ in batch)
            X[start:end] = signal_array("eic", eic(frames, targets, ppm=ppm), (len(frames), n_targets))
            if fitting:
                for row in batch:
                    align_row(row)
            return end

        for done in ordered_map(extract_batch, batches(frame_rows(), 24), workers):
            if progress_callback is not None:
                progress_callback(done / capacity)
    elif fused and raw_centroid_peaks is None:
        # Keep SciPy peak detection on the producer. Only the native batch runs off-thread.
        workers = min(workers, 2) if n_targets >= 64 and capacity > 128 else 1
        prepared = ((batch, [prepare_row(row) for row in batch]) for batch in batches(frame_rows(), 64))
        for done in ordered_map(lambda pair: match_centroids(*pair), prepared, workers):
            if progress_callback is not None:
                progress_callback(done / capacity)
    elif inline is not None or (workers == 1 and not use_batch):
        for row in frame_rows():
            if progress_callback is not None and row[0] % step == 0:
                progress_callback(row[0] / capacity)
            align_row(row)
    else:
        mode = sample_mode
        if extraction_method == "centroid":
            mode = -1 if centroid_match == "nearest" else -2

        def pair(row):
            peaks = row[2] if mode < 0 else row[3]
            if peaks is not None and not row[5] and _native_arrays(*peaks):
                return peaks
            return None

        def align_batch(batch):
            start, end = batch[0][0], batch[-1][0] + 1
            if use_batch:
                scans = kernels.ScanBatch(pair(row) for row in batch)
                fallback = scans.eic(targets_sorted, order, ppm if mode else 0., mode,
                                     gaussian_sigma_fraction if mode == 4 else 1., X[start:end])
                if fused and fallback:
                    # Missing file centroids can be interspersed with stored rows.
                    prepared = [None] * len(batch)
                    for index in fallback:
                        prepared[index] = prepare_row(batch[index])
                    return match_centroids(batch, prepared, fallback)
                for index in fallback:
                    align_row(batch[index])
            else:
                for row in batch:
                    align_row(row)
            return end

        for done in ordered_map(align_batch, batches(frame_rows(), 64 if use_batch else 24), workers):
            if progress_callback is not None:
                progress_callback(done / capacity)

    if not frame_ids:
        levels = f"MS{ms_level}/MS2" if include_ms2 else f"MS{ms_level}"
        raise ValueError(f"No {levels} spectra found.")
    if progress_callback is not None:
        progress_callback(1.)
    df = pd.DataFrame(X[:len(frame_ids)], index=frame_ids, columns=targets)
    df.index.name = "frame"

    rt_df = pd.DataFrame(
        {
            "rt": rt_list,
            "ms_level": np.asarray(ms_levels, dtype=np.int8),
            "native_id": native_ids,
        },
        index=frame_ids,
    )
    if collect_tic:
        rt_df["tic"] = tics

    rt_df.attrs.update(centroid_frames=profiles.centroid_count, profile_frames=profiles.profile_count)
    if overlap is not None:
        if overlap.groups and not profiles.profile_count:
            raise ValueError("重叠峰联合定量需要原始 MS1 Profile 数据。请提供 Profile 文件或关闭联合定量。")
        rt_df.attrs["eic_overlap"] = overlap.diagnostics()
    return df, rt_df
