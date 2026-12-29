from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d
from tqdm.auto import tqdm

from .constants import DEFAULT_REFERENCE_NOISE_FLOOR
from .parallel import run_blocks


def _spectrum_windows(values, width, statistic, stride=1, workers=1):
    """Reduce full windows in blocks. Preserve the shorter windows at both ends."""
    n = len(values)
    radius = width // 2
    centers = np.arange(0, n, stride, dtype=np.int64)
    if centers[-1] != n - 1:
        centers = np.append(centers, n - 1)
    result = np.empty(len(centers), dtype=np.float64)
    first = last = 0
    if width <= n:
        first, last = np.searchsorted(centers, (radius, n - radius))
        windows = np.lib.stride_tricks.sliding_window_view(values, width)
        block = max(1, 262144 // width)

        def reduce_block(start):
            stop = min(start + block, last)
            # Advanced indexing copies the windows so reducers can partition them in place.
            result[start:stop] = statistic(windows[centers[start:stop] - radius])

        if not np.isfinite(values).all():
            workers = 1
        run_blocks(reduce_block, range(first, last, block), workers)
    for edge in (range(first), range(last, len(centers))):
        for j in edge:
            i = centers[j]
            result[j] = statistic(values[max(0, i - radius):i + radius + 1])
    return result if stride == 1 else np.interp(np.arange(n), centers, result)


def _spectrum_mad(windows):
    deviation = windows - np.median(windows, axis=-1, keepdims=True)
    np.abs(deviation, out=deviation)
    return np.median(deviation, axis=-1, overwrite_input=True)


def _rolling_spectrum_mad(values, width, workers, backend):
    from ..file._acceleration import native_kernels

    kernels = native_kernels(backend)
    if kernels is None or not np.isfinite(values).all():
        return _spectrum_windows(values, width, _spectrum_mad, workers=workers)

    result = np.empty_like(values)
    block = max(8192, width)

    def reduce_block(start):
        kernels.spectrum_mad(values, width, result, start, min(start + block, len(values)))

    run_blocks(reduce_block, range(0, len(values), block), workers)
    return result


def filter_spectrum(
    spec: oms.MSSpectrum,
    baseline_window: int = 101,
    noise_window: int = 101,
    baseline_quantile: float = 0.1,
    snr_threshold: float = 3.0,
    keep_negative: bool = False,
    return_snr: bool = False,
    baseline_stride: int = 10,
    dtype=np.float32,
    *,
    stat_workers: int = 1,
    backend: str = "auto",
):
    import pyopenms as oms

    output_dtype = np.dtype(dtype)
    if output_dtype.kind != "f":
        raise TypeError("dtype must be a floating-point dtype.")

    mz, intensity = spec.get_peaks()

    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)

    if intensity.size == 0:
        out_spec = oms.MSSpectrum()
        out_spec.set_peaks((mz, intensity.astype(output_dtype, copy=False)))
        out_spec.setRT(spec.getRT())
        out_spec.setMSLevel(spec.getMSLevel())
        if return_snr:
            return out_spec, np.array([], dtype=np.float64)
        return out_spec

    def _make_odd(k: int) -> int:
        k = max(1, int(k))
        return k if k % 2 == 1 else k + 1

    baseline_window = _make_odd(baseline_window)
    noise_window = _make_odd(noise_window)
    baseline_stride = max(1, int(baseline_stride))

    def quantile(windows):
        return np.quantile(windows, baseline_quantile, axis=-1, overwrite_input=windows.ndim == 2)

    baseline = _spectrum_windows(intensity, baseline_window, quantile, baseline_stride, stat_workers)
    residual = intensity - baseline
    mad = _rolling_spectrum_mad(residual, noise_window, stat_workers, backend)
    noise = np.maximum(1.4826 * mad, 1e-12)

    signal = residual.copy()
    if not keep_negative:
        signal[signal < 0] = 0.0

    snr = signal / noise

    filtered = signal.copy()
    filtered[snr < snr_threshold] = 0.0

    out_spec = oms.MSSpectrum()
    # Baseline/noise estimation is intentionally kept in float64 for numerical
    # stability.  Only the stored intensity vector is cast to the configurable
    # output dtype; float32 is the memory-efficient default.
    out_spec.set_peaks((mz, filtered.astype(output_dtype, copy=False)))
    out_spec.setRT(spec.getRT())
    out_spec.setMSLevel(spec.getMSLevel())

    try:
        out_spec.setName(spec.getName())
    except Exception:
        pass

    try:
        out_spec.setDriftTime(spec.getDriftTime())
    except Exception:
        pass

    if return_snr:
        return out_spec, snr
    return out_spec

def _filter_complete(data, size, filter, options):
    if (filter is not median_filter or options or data.dtype not in (np.float32, np.float64)
            or not data.size or size <= 1):
        return filter(data, size=(size, 1), **options)

    # Pad each EIC independently so SciPy's 1D median cannot mix adjacent features.
    left = size // 2
    traces = np.pad(np.ascontiguousarray(data.T), ((0, 0), (left, (size - 1) // 2)), mode="symmetric")
    # A strict majority of zeros fixes the median even for signed traces and even windows.
    prefix = np.empty((len(traces), traces.shape[1] + 1), dtype=np.int32)
    prefix[:, 0] = 0
    np.cumsum(traces != 0, axis=1, dtype=np.int32, out=prefix[:, 1:])
    active = (prefix[:, size:] - prefix[:, :-size]).max(axis=1) >= (size + 1) // 2
    del prefix
    if active.all():
        filtered = median_filter(traces.ravel(), size=size).reshape(traces.shape)
        return filtered[:, left:left + len(data)].T.copy(order="C")
    baseline = np.zeros(data.shape, dtype=data.dtype)
    if active.any():
        selected = traces[active]
        filtered = median_filter(selected.ravel(), size=size).reshape(selected.shape)
        baseline[:, active] = filtered[:, left:left + len(data)].T
    return baseline


def _filter(data: np.ndarray, size: int = 10, filter=median_filter, **filter_kwargs):
    complete = np.isfinite(data).all(axis=0)
    if complete.all():
        return _filter_complete(data, size, filter, filter_kwargs)

    baseline = np.full_like(data, np.nan)
    if complete.any():
        baseline[:, complete] = _filter_complete(data[:, complete], size, filter, filter_kwargs)
    for column in np.flatnonzero(~complete):
        trace = data[:, column]
        valid = np.isfinite(trace)
        if not valid.any():
            continue
        if filter is median_filter:
            # Keep the original frame grid and SciPy's reflected boundary.
            padded = np.pad(np.where(valid, trace, np.nan), (size // 2, (size - 1) // 2), mode="symmetric")
            rolling = pd.Series(padded).rolling(size, min_periods=1).median()
            baseline[:, column] = rolling.to_numpy()[size - 1:]
        else:
            baseline[valid, column] = filter(trace[valid, None], size=(size, 1), **filter_kwargs)[:, 0]
    return baseline


def find_cell_peaks(
    data: pd.DataFrame,
    reference_mz,
    *,
    reference_mode: str = "union",
    ppm_tolerance: float = 10.0,
    baseline_filter=median_filter,
    baseline_window: int = 51,
    cell_signal_threshold: float = 5.0,
    trim_half_height: bool = True,
    cell_region: str | None = None,
    feature_aggregation: str = "max",
    reference_min_height=None,
    feature_snr_threshold: float = 3.0,
    reference_snr_threshold: float | None = None,
    reference_noise_floor: float = DEFAULT_REFERENCE_NOISE_FLOOR,
    noise_window: int = 51,
    max_zero_fraction: float = 0.995,
    feature_enrichment_min: float = 0.1,
    dtype=np.float32,
    n_jobs: int = 1,
    feature_block_size: int = 256,
    parallel_workers: int = 1,
    backend: str = "auto",
    return_full_baseline: bool = False,
    return_feature_diagnostics: bool = False,
    show_progress: bool = True,
    progress_callback=None,
    rt_seconds=None,
    **filter_kwargs,
):
    """Extract cells using reference EICs and quantify features with true SNR.

    Reference ratios define candidate frames. Valleys separate pulses. A window
    is confirmed when its reference peak or peaks meet both the ratio and
    SNR criteria, combined by reference_mode. All candidates remain in cell_df.
    cell_region selects the full pulse, its connected half-height region
    (default), or its apex frame. Reference QC and FWHM use the full pulse.
    feature_aggregation selects per-feature maxima, sums of positive net
    signals, or all features at the shared reference apex.
    The reference SNR threshold defaults to the feature SNR threshold.
    S compares mean signed residuals inside and outside confirmed trimmed windows,
    normalized by the sum of their mean absolute residuals before SNR filtering.
    Positive S indicates higher mean signal during cell pulses. Set
    feature_enrichment_min=-1 to report S without filtering by it.
    Noise is estimated outside the candidate windows. The reference noise
    floor is used for zero baselines and when reference noise is unavailable.

    With return_feature_diagnostics, feature_noise and feature_apex_frames
    cover all input feature columns, including those removed by zero filtering.
    Feature apex frames are zero-based row positions in data.
    """
    windows = detect_cell_windows(
        data, reference_mz, reference_mode=reference_mode, ppm_tolerance=ppm_tolerance,
        baseline_filter=baseline_filter, baseline_window=baseline_window,
        cell_signal_threshold=cell_signal_threshold, trim_half_height=trim_half_height,
        reference_min_height=reference_min_height, cell_region=cell_region,
        reference_snr_threshold=feature_snr_threshold if reference_snr_threshold is None else reference_snr_threshold,
        reference_noise_floor=reference_noise_floor, noise_window=noise_window, dtype=dtype,
        rt_seconds=rt_seconds, backend=backend,
        **filter_kwargs,
    )
    if reference_min_height is not None:
        exclude_low_reference_windows(windows)
    windows["feature_aggregation"] = feature_aggregation
    peaks = denoise_cell_features(
        data, windows, reference_indices=windows["reference_indices"], baseline_filter=baseline_filter,
        baseline_window=baseline_window, noise_window=noise_window, dtype=dtype,
        feature_block_size=feature_block_size, return_full_baseline=return_full_baseline,
        feature_aggregation=feature_aggregation,
        return_feature_diagnostics=return_feature_diagnostics, show_progress=show_progress,
        progress_callback=progress_callback, parallel_workers=parallel_workers, backend=backend, **filter_kwargs,
    )
    return quantify_cell_features(data, windows, peaks, feature_snr_threshold, max_zero_fraction,
                                  feature_enrichment_min=feature_enrichment_min)


def reference_matches(columns, references, ppm_tolerance):
    masses = np.asarray(columns, dtype=np.float64)
    indices = np.asarray([np.abs(masses - value).argmin() for value in references], dtype=np.int64)
    errors = np.abs(masses[indices] - references) / references * 1e6
    return indices, errors, errors <= ppm_tolerance


def _valley_boundary(intensity, first, second):
    between = intensity[first + 1:second]
    minima = np.flatnonzero(between == between.min()) + first + 1
    if len(minima) == 1:
        return int(minima[0]) + 1
    plateaus = np.split(minima, np.flatnonzero(np.diff(minima) > 1) + 1)
    midpoints = np.asarray([(part[0] + part[-1]) // 2 for part in plateaus])
    return int(midpoints[np.argmin(np.abs(midpoints - (first + second) / 2))]) + 1


def _pulse_windows(score, mask, backend):
    """Split runs at valleys. Each qualifying frame belongs to exactly one peak."""
    from scipy.signal import find_peaks
    from ..file._acceleration import native_kernels

    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    starts, stops = edges[::2], edges[1::2]
    # Padding keeps isolated frames and peaks at the start/end of a run.
    trace = np.r_[-np.inf, np.where(mask, score, -np.inf), -np.inf]
    peaks, props = find_peaks(trace, plateau_size=1)
    peaks -= 1
    if len(peaks) > len(starts):
        runs = np.searchsorted(stops, peaks, side="right")
        same = np.flatnonzero(runs[1:] == runs[:-1])
        left, right = peaks[same], peaks[same + 1]
        kernels = native_kernels(backend)
        if kernels is None:
            cuts = np.asarray([_valley_boundary(score, a, b) for a, b in zip(left, right)], dtype=np.intp)
        else:
            cuts = kernels.pulse_boundaries(np.ascontiguousarray(score, dtype=np.float64), left, right)
        starts = np.sort(np.r_[starts, cuts])
        stops = np.sort(np.r_[stops, cuts])

    labels = np.zeros(len(mask), dtype=np.int32)
    labels[starts] = 1
    np.cumsum(labels, out=labels)
    labels[~mask] = 0
    ranges = list(zip(starts.tolist(), (stops - 1).tolist()))
    # Keep the first maximum of a flat top, as in the quantification kernels.
    return labels, props["left_edges"] - 1, ranges


def _reference_fwhm_seconds(signal, baseline, windows, apex, above_ratio, rt_seconds):
    """Interpolate crossings of half the baseline-corrected reference apex height."""
    widths = np.full(apex.shape, np.nan)
    if rt_seconds is None or not len(windows):
        return widths
    rt = np.asarray(rt_seconds, dtype=float)
    if not np.isfinite(rt).all() or np.any(np.diff(rt) < 0):
        return widths
    residual = signal - baseline
    for cell in range(len(windows)):
        # Include the peak shoulders up to the neighbouring candidate windows.
        lo = windows[cell - 1][1] + 1 if cell else 0
        if cell and lo == windows[cell][0]:
            # The previous pulse owns the valley. Share it only for interpolation.
            lo -= 1
        hi = windows[cell + 1][0] if cell + 1 < len(windows) else len(rt)
        for ref in np.flatnonzero(above_ratio[cell]):
            peak = apex[cell, ref]
            trace = residual[:, ref]
            half = trace[peak] / 2
            if not np.isfinite(half) or half <= 0:
                continue
            left = np.flatnonzero(trace[lo:peak] <= half)
            right = np.flatnonzero(trace[peak + 1:hi] <= half)
            if not len(left) or not len(right):
                continue
            a, b = lo + left[-1], peak + 1 + right[0]
            if not np.isfinite(trace[a:b + 1]).all():
                continue
            start = np.interp(half, trace[a:a + 2], rt[a:a + 2])
            stop = np.interp(half, trace[b - 1:b + 1][::-1], rt[b - 1:b + 1][::-1])
            if stop > start:
                widths[cell, ref] = stop - start
    return widths


def _trim_half_height(windows, reference_masks, reference_mode):
    """Keep the connected half-height region of each valley-delimited pulse."""
    net = windows["reference_signal"] - windows["reference_baseline"]
    height = np.where(reference_masks, np.maximum(net, 0), 0)
    ranges = windows["window_ranges"]
    labels = windows["labeled_mask"]
    for rows, frames in _window_groups(ranges):
        if frames.shape[1] == 1:
            continue
        profiles = height[frames]
        if profiles.shape[2] == 1:
            signal = profiles[:, :, 0]
        else:
            # Give each reference equal weight before combining its pulse shape.
            eligible = windows["reference_passed"][rows] | ~windows["reference_confirmed"][rows, None]
            profiles *= eligible[:, None, :]
            maxima = profiles.max(axis=1, keepdims=True)
            np.divide(profiles, maxima, out=profiles, where=maxima > 0)
            combine = np.max if reference_mode == "union" else np.min
            signal = combine(profiles, axis=2)
        apex = signal.argmax(axis=1)
        if profiles.shape[2] > 1:
            # Several ions can reach their own maxima in different frames.
            original = windows["peak_frames"][rows] - frames[:, 0]
            at_max = signal[np.arange(len(rows)), original] == signal.max(axis=1)
            apex[at_max] = original[at_max]
        below = signal < signal.max(axis=1, keepdims=True) * 0.5
        offsets = np.arange(frames.shape[1])
        left = np.where(below & (offsets < apex[:, None]), offsets + 1, 0).max(axis=1)
        right = np.where(below & (offsets > apex[:, None]), offsets, len(offsets)).min(axis=1)
        labels[frames[(offsets < left[:, None]) | (offsets >= right[:, None])]] = 0
        starts = frames[:, 0]
        windows["peak_frames"][rows] = starts + apex
        for row, start, stop in zip(rows, starts + left, starts + right - 1):
            ranges[row] = (int(start), int(stop))
    # Removed shoulders still belong to the pulse when estimating background noise.
    trimmed = labels > 0
    if not np.array_equal(trimmed, windows["cell_mask"]):
        windows["noise_exclusion_mask"] = windows["cell_mask"]
        windows["cell_mask"] = trimmed


def reference_frame_scores(windows):
    """Equalize passing ions within each pulse. Use SNR to resolve equal scores."""
    net = windows["reference_signal"] - windows["reference_baseline"]
    passed = windows["reference_passed"] & windows["reference_confirmed"][:, None]
    weights = np.where(passed, windows["reference_peak_snr"], 0.)
    heights = net[windows["reference_apex_frames"], np.arange(net.shape[1])]
    scores = np.zeros((len(net), 2))
    for rows, frames in _window_groups(windows["window_ranges"]):
        profiles = np.fmax(net[frames], 0.)
        profiles /= np.where(passed[rows], heights[rows], np.inf)[:, None, :]
        scores[frames, 0] = profiles.sum(axis=2, dtype=float)
        scores[frames, 1] = (profiles * weights[rows, None, :]).sum(axis=2, dtype=float)
    return scores


def shared_reference_frames(windows, scores):
    """Select one physical frame per retained interval, including logic-node intersections."""
    chosen = windows["peak_frames"].copy()
    for rows, frames in _window_groups(windows["window_ranges"]):
        signal, support = scores[frames, 0], scores[frames, 1]
        best = signal.max(axis=1, keepdims=True)
        offsets = np.where(signal == best, support, -np.inf).argmax(axis=1)
        chosen[rows] = np.where(best[:, 0] > 0, frames[:, 0] + offsets, chosen[rows])
    return chosen


def _set_cell_region(windows, region, reference_masks, reference_mode):
    if region == "half_height":
        _trim_half_height(windows, reference_masks, reference_mode)
    if reference_masks.shape[1] == 1:
        chosen = np.where(windows["reference_confirmed"], windows["reference_apex_frames"][:, 0],
                          windows["peak_frames"])
    else:
        chosen = shared_reference_frames(windows, reference_frame_scores(windows))
    windows.update(cell_region=region, quantification_frames=chosen)
    if region == "apex":
        labels = windows["labeled_mask"]
        labels.fill(0)
        labels[chosen] = np.arange(1, len(chosen) + 1)
        windows.update(noise_exclusion_mask=windows["cell_mask"], cell_mask=labels > 0,
                       peak_frames=chosen, window_ranges=[(idx, idx) for idx in chosen.tolist()])


def _reference_alignment(data, reference_mz, ppm_tolerance):
    """Only physical ion selectors participate in nearest-mass matching."""
    if reference_mz is None:
        channels = data.shape[1]
        return np.arange(channels), np.full(channels, np.nan), np.full(channels, np.nan)
    references = np.atleast_1d(reference_mz).astype(np.float64)
    if not references.size or not np.all(np.isfinite(references)) or np.any(references <= 0):
        raise ValueError("reference_mz must contain at least one positive finite value")
    mz = np.asarray(data.columns, dtype=np.float64)
    indices, errors, matched = reference_matches(mz, references, ppm_tolerance)
    if not matched.all():
        details = ", ".join(
            f"{requested:g} (nearest {mass:g}, {error:.3f} ppm)"
            for requested, mass, error in zip(references[~matched], mz[indices[~matched]], errors[~matched])
        )
        raise ValueError(f"Reference m/z feature was not detected within {float(ppm_tolerance):g} ppm: {details}")
    return indices, mz[indices], errors


def detect_cell_windows(
    data, reference_mz, *, reference_mode="union", ppm_tolerance=10.0,
    baseline_filter=median_filter, baseline_window=51, cell_signal_threshold=5.0,
    reference_snr_threshold=3.0, reference_noise_floor=DEFAULT_REFERENCE_NOISE_FLOOR,
    noise_window=51, dtype=np.float32, reference_min_height=None, trim_half_height=True, cell_region=None,
    rt_seconds=None, backend="auto", reference_diagnostics=False, cell_detection=None, **filter_kwargs,
):
    """Find ratio-defined windows and confirm their reference peaks using local SNR."""
    output_dtype = np.dtype(dtype)
    if output_dtype.kind != "f":
        raise TypeError("dtype must be a floating-point dtype")
    if reference_mode not in {"union", "intersection"}:
        raise ValueError("reference_mode must be 'union' or 'intersection'")
    if cell_region is None:
        cell_region = "half_height" if trim_half_height else "full"
    if cell_region not in ("full", "half_height", "apex"):
        raise ValueError("cell_region must be full, half_height or apex")
    if not np.isfinite(ppm_tolerance) or ppm_tolerance <= 0:
        raise ValueError("ppm_tolerance must be a positive finite number")
    if baseline_window < 1 or noise_window < 2:
        raise ValueError("baseline_window must be positive and noise_window at least 2")
    if not np.isfinite(reference_noise_floor) or reference_noise_floor <= 0:
        raise ValueError("reference_noise_floor must be a positive finite number")
    if not np.isfinite(reference_snr_threshold) or reference_snr_threshold < 0:
        raise ValueError("reference_snr_threshold must be finite and nonnegative")

    reference_indices, matched_reference_mz, ppm_errors = _reference_alignment(data, reference_mz, ppm_tolerance)
    reference_data = data.iloc[:, reference_indices]
    reference_signal = reference_data.to_numpy(dtype=output_dtype, copy=False)
    reference_baseline = _filter(
        reference_signal,
        size=baseline_window,
        filter=baseline_filter,
        **filter_kwargs,
    )
    eps = np.finfo(output_dtype).eps
    ratio_denominator = np.where(reference_baseline == 0, reference_noise_floor,
                                 np.maximum(reference_baseline, eps))
    valid = np.isfinite(reference_signal)
    reference_ratio = np.divide(reference_signal, ratio_denominator, out=np.zeros_like(reference_signal), where=valid)
    if cell_detection is None:
        reference_masks = valid & (reference_ratio > float(cell_signal_threshold))
    else:
        mask = cell_detection(reference_signal, reference_baseline, reference_ratio,
                              cell_signal_threshold=cell_signal_threshold, reference_mode=reference_mode)
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(data),):
            raise ValueError("Cell detection must return one boolean per frame.")
        reference_masks = valid & mask[:, None]
    cell_mask = (
        np.any(reference_masks, axis=1)
        if reference_mode == "union"
        else np.all(reference_masks, axis=1)
    )

    reference_score = np.mean(reference_ratio, axis=1)
    labeled_mask, peak_frames, window_ranges = _pulse_windows(reference_score, cell_mask, backend)
    windows = {
        "cell_mask": cell_mask, "labeled_mask": labeled_mask, "peak_frames": peak_frames,
        "window_ranges": window_ranges, "reference_baseline": reference_baseline,
        "reference_signal": reference_signal, "reference_ratio": reference_ratio,
        "reference_indices": reference_indices, "reference_mz_matched": matched_reference_mz,
        "reference_ppm_error": ppm_errors, "reference_noise_floor": float(reference_noise_floor),
        "reference_snr_threshold": float(reference_snr_threshold),
    }
    ref_columns = np.arange(len(reference_indices))
    peaks = denoise_cell_features(
        reference_data, windows, reference_indices=ref_columns, baseline_filter=baseline_filter,
        baseline_window=baseline_window, noise_window=noise_window, dtype=dtype,
        show_progress=False, return_apex_frames=True, backend=backend,
        return_feature_diagnostics=reference_diagnostics, **filter_kwargs,
    )
    if reference_diagnostics:
        windows["reference_noise"] = peaks["feature_noise"]
    apex = peaks["feature_apex_frames"]
    snr = peaks["snr"]
    above_ratio = (apex >= 0) & reference_masks[apex, ref_columns]
    ref_passed = above_ratio & (snr > 0) & (snr >= reference_snr_threshold)
    combine = np.any if reference_mode == "union" else np.all
    widths = _reference_fwhm_seconds(reference_signal, reference_baseline, window_ranges, apex, above_ratio, rt_seconds)
    windows.update(reference_apex_frames=apex, reference_peak_snr=snr, reference_peak_fwhm_s=widths)
    if reference_min_height is not None:
        windows["reference_confirmed_before_height"] = combine(ref_passed, axis=1)
        height = reference_signal[apex, ref_columns] - reference_baseline[apex, ref_columns]
        minimum = np.asarray(reference_min_height)
        if minimum.ndim == 2:
            minimum = minimum[apex, ref_columns]
        ref_passed &= height >= minimum
    windows["reference_confirmed"] = combine(ref_passed, axis=1)
    windows["reference_passed"] = ref_passed
    _set_cell_region(windows, cell_region, reference_masks, reference_mode)
    return windows


def exclude_low_reference_windows(detection):
    """Keep earlier QC labels and keep rejected pulse frames out of noise estimates."""
    before = detection["reference_confirmed_before_height"]
    detection["reference_height_counts"] = (int(before.sum()), int(detection["reference_confirmed"].sum()))
    retain_cell_windows(detection, ~before | detection["reference_confirmed"])


def retain_cell_windows(detection, keep):
    """Subset per-event arrays and labels, preserving the original noise exclusion mask."""
    if keep.all():
        return
    detection.setdefault("noise_exclusion_mask", detection["cell_mask"])
    labels = np.r_[0, np.cumsum(keep) * keep][detection["labeled_mask"]]
    detection.update(labeled_mask=labels, cell_mask=labels > 0)
    detection["window_ranges"] = [window for window, retained in zip(detection["window_ranges"], keep) if retained]
    for key in ("peak_frames", "quantification_frames", "reference_passed",
                "reference_confirmed", "reference_confirmed_before_height",
                "reference_apex_frames", "reference_peak_snr", "reference_peak_fwhm_s"):
        if key in detection:
            detection[key] = detection[key][keep]


def _window_groups(ranges):
    """Group inclusive windows by length while retaining their original row indices."""
    starts, stops = np.asarray(ranges, dtype=np.intp).reshape(-1, 2).T
    widths = stops - starts + 1
    for width in np.unique(widths):
        rows = np.flatnonzero(widths == width)
        yield rows, starts[rows, None] + np.arange(width)


def _window_apex(residual, groups, n_cells):
    apex = np.empty((n_cells, residual.shape[1]), dtype=np.intp)
    for rows, frames in groups:
        if frames.shape[1] == 1:
            apex[rows] = frames
        else:
            apex[rows] = frames[:, :1] + np.argmax(residual[frames], axis=1)
    return apex


def _sum_positive_windows(residual, groups, intensity):
    """Replace multi-frame peak heights with positive net sums in frame order."""
    for rows, frames in groups:
        if frames.shape[1] == 1:
            continue
        totals = np.zeros((len(rows), residual.shape[1]), dtype=np.float64)
        for indices in frames.T:
            totals += np.maximum(residual[indices], 0.)
        intensity[rows] = totals


def confirmed_frame_mask(windows):
    """Keep candidate windows for QC but use only confirmed cells for S."""
    mask = windows["cell_mask"]
    confirmed = windows.get("reference_confirmed")
    if confirmed is not None and not np.all(confirmed):
        mask = mask.copy()
        for i in np.flatnonzero(~np.asarray(confirmed, dtype=bool)):
            start, stop = windows["window_ranges"][i]
            mask[start:stop + 1] = False
    return mask


def _feature_enrichment(residual, cell_mask, *, has_missing=False):
    """Cell enrichment score S across frames inside and outside cell windows."""
    def means(mask):
        samples = residual[mask]  # Boolean indexing makes a disposable block.
        n = len(samples)
        if has_missing:
            valid = np.isfinite(samples)
            n = valid.sum(axis=0)
            samples[~valid] = 0
        signed = samples.sum(axis=0, dtype=np.float64)
        np.abs(samples, out=samples)
        return signed / n, samples.sum(axis=0, dtype=np.float64) / n

    with np.errstate(invalid="ignore"):
        inside, abs_inside = means(cell_mask)
        outside, abs_outside = means(~cell_mask)
    scale = abs_inside + abs_outside
    # Flat traces have no enrichment. A missing comparison side stays NaN.
    return np.divide(inside - outside, scale, out=np.zeros_like(scale), where=scale != 0)


def denoise_cell_features(
    data, windows, *, reference_indices=(), baseline_filter=median_filter,
    baseline_window=51, noise_window=51, dtype=np.float32, feature_block_size=256,
    feature_aggregation="max",
    return_full_baseline=False, return_feature_diagnostics=False, return_apex_frames=False,
    show_progress=True, progress_callback=None, parallel_workers=1, backend="auto", algorithm_settings=None,
    **filter_kwargs,
):
    """Measure net heights or positive sums. Sum mode keeps the apex SNR.

    Reference mode measures every feature and its SNR at the same event frame.
    All modes use the original windows for noise exclusion and enrichment.
    """
    if feature_block_size < 1 or baseline_window < 1 or noise_window < 2:
        raise ValueError("window and block sizes must be positive, with noise_window at least 2")
    from ..workflow.algorithms import denoise_result, resolve_algorithm, signal_array

    denoise = resolve_algorithm("denoise", algorithm_settings)
    baseline_fn = resolve_algorithm("baseline", algorithm_settings)
    noise_fn = resolve_algorithm("noise", algorithm_settings)
    if denoise:
        if baseline_fn or noise_fn:
            raise ValueError("Choose either complete denoising or separate baseline / noise algorithms.")
        options = dict(
            reference_indices=reference_indices, baseline_filter=baseline_filter,
            baseline_window=baseline_window, noise_window=noise_window, dtype=dtype,
            feature_block_size=feature_block_size, feature_aggregation=feature_aggregation,
            return_full_baseline=return_full_baseline, return_feature_diagnostics=return_feature_diagnostics,
            return_apex_frames=return_apex_frames, show_progress=show_progress, progress_callback=progress_callback,
            parallel_workers=parallel_workers, backend=backend, **filter_kwargs,
        )
        result = denoise(data, windows, options=options)
        return denoise_result(result, data.shape, len(windows["window_ranges"]), options)
    output_dtype = np.dtype(dtype)
    eps = np.finfo(output_dtype).eps
    X = data.to_numpy(dtype=output_dtype, copy=False)
    n_features = X.shape[1]
    cell_mask = windows.get("noise_exclusion_mask", windows["cell_mask"])
    ranges = windows["window_ranges"]
    n_cells = len(ranges)
    if feature_aggregation == "reference" and n_cells:
        frames = np.asarray(windows.get("quantification_frames", windows.get("peak_frames", [])), dtype=np.intp)
        limits = np.asarray(ranges)
        if frames.shape != (n_cells,) or np.any((frames < limits[:, 0]) | (frames > limits[:, 1])):
            raise ValueError("Reference quantification needs one frame within each cell window.")
        ranges = np.column_stack((frames, frames))
    elif feature_aggregation not in ("max", "sum", "reference"):
        raise ValueError("feature_aggregation must be max, sum, or reference")
    groups = list(_window_groups(ranges))
    reference_indices = np.asarray(reference_indices, dtype=np.int64)
    reference_noise_floor = windows["reference_noise_floor"]
    baseline_full = np.empty_like(X) if return_full_baseline else None
    noise_full = np.empty(X.shape, dtype=np.float64) if return_feature_diagnostics else None
    apex_frames = np.empty((n_cells, n_features), dtype=np.int64) if return_feature_diagnostics or return_apex_frames else None
    cell_matrix = np.zeros((n_cells, n_features), dtype=output_dtype)
    feature_snr = np.zeros((n_cells, n_features), dtype=np.float64)
    enrichment = np.empty(n_features, dtype=np.float64)
    # Trial runs can include extra frames to estimate the local baseline at the edges.
    score_range = windows.get("score_range", slice(None))
    score_mask = confirmed_frame_mask(windows)[score_range]
    non_cell = (~cell_mask).astype(np.float64)[:, None]

    def window_sum(values=1., positions=Ellipsis):
        # A contiguous, disposable time axis lets the filter reuse the weighted input.
        block = np.multiply(values, non_cell.T, order="C")
        uniform_filter1d(block, size=noise_window, axis=-1, mode="constant", output=block)
        sums = block.T[positions]
        sums *= noise_window
        return sums

    count = None if noise_fn else window_sum()
    native = None
    if backend != "python" and not (baseline_fn or noise_fn):
        from ._denoise_fast import prepare
        native = prepare(X, cell_mask, ranges, count, baseline_window, noise_window,
                         feature_block_size, baseline_filter is median_filter and not filter_kwargs, backend=backend)

    def background_noise(samples, local_refs):
        # Keep NumPy's reduction order and dtype identical across both paths.
        background = samples[~cell_mask]
        if background.shape[0] > 1:
            global_noise = np.std(background, axis=0, ddof=1)
        elif "noise_exclusion_mask" in windows:
            global_noise = np.full(samples.shape[1], reference_noise_floor)
        else:
            global_noise = np.std(samples, axis=0)
            global_noise[local_refs] = 0
        if np.ma.isMaskedArray(global_noise):
            global_noise = global_noise.filled(reference_noise_floor)
        ref_global_noise = global_noise[local_refs]
        global_noise[local_refs] = np.where(ref_global_noise > eps, ref_global_noise, reference_noise_floor)
        return np.maximum(global_noise, eps)

    def extract_block(col_start):
        col_stop = min(col_start + feature_block_size, n_features)
        local_refs = reference_indices[(reference_indices >= col_start) & (reference_indices < col_stop)] - col_start
        X_block = X[:, col_start:col_stop]
        fast = native.residual(X_block, baseline_full is not None) if native else None
        if fast is not None:
            residual, baseline = fast
            measured = native.measure(residual, background_noise(residual, local_refs),
                                      noise_full is not None, apex_frames is not None)
            if measured is not None:
                target = slice(col_start, col_stop)
                if feature_aggregation == "sum" and not native.sum_positive(residual, measured[0]):
                    _sum_positive_windows(residual, groups, measured[0])
                cell_matrix[:, target], feature_snr[:, target] = measured[:2]
                enrichment[target] = _feature_enrichment(residual[score_range], score_mask)
                if baseline_full is not None:
                    baseline_full[:, target] = baseline
                if apex_frames is not None:
                    apex_frames[:, target] = measured[2]
                if noise_full is not None:
                    noise_full[:, target] = measured[3]
                return

        if baseline_fn:
            baseline = signal_array("baseline", baseline_fn(X_block, window=baseline_window), X_block.shape, output_dtype)
        else:
            baseline = _filter(X_block, size=baseline_window, filter=baseline_filter, **filter_kwargs)
        residual = X_block - baseline
        if baseline_full is not None:
            baseline_full[:, col_start:col_stop] = baseline

        missing = ~np.isfinite(residual)
        has_missing = missing.any()
        enrichment[col_start:col_stop] = _feature_enrichment(
            residual[score_range], score_mask, has_missing=has_missing)
        if noise_fn:
            estimate = noise_fn(residual, background=~cell_mask, window=noise_window)
            noise = signal_array("noise", estimate, residual.shape, np.float64)
        if has_missing:
            residual[missing] = -np.inf
        cols = np.arange(col_stop - col_start)
        apex = _window_apex(residual, groups, n_cells)
        signal = residual[apex, cols]

        if has_missing:
            residual[missing] = 0.
        samples = np.ma.array(residual, mask=missing) if has_missing else residual
        global_noise = background_noise(samples, local_refs)
        if noise_fn:
            noise = np.where(np.isfinite(noise) & (noise > eps), noise, global_noise[None, :])
        else:
            # Preserve every frame in the running sums. Only diagnostics need a full noise grid.
            local_count = window_sum(~missing.T) if has_missing else count
            positions = (apex, cols) if noise_full is None else Ellipsis
            if noise_full is None:
                local_count = local_count[apex, cols if has_missing else 0]
            sum_ = window_sum(residual.T, positions)
            sum_sq = window_sum((residual * residual).T, positions)
            mean = np.divide(sum_, local_count, out=np.zeros_like(sum_), where=local_count > 0)
            variance = (
                np.divide(sum_sq, local_count, out=np.zeros_like(sum_sq), where=local_count > 1)
                - mean * mean
            )
            noise = np.sqrt(np.maximum(variance, 0.0))
            noise = np.where((local_count > 1) & (noise > eps), noise, global_noise[None, :])
        if noise_full is not None:
            noise_full[:, col_start:col_stop] = noise
        if noise_fn or noise_full is not None:
            noise = noise[apex, cols]

        if has_missing:
            invalid = ~np.isfinite(signal)
            signal[invalid] = np.nan
            apex[invalid] = -1
        if apex_frames is not None:
            apex_frames[:, col_start:col_stop] = apex
        corrected_apex = np.maximum(signal, 0.0)
        cell_matrix[:, col_start:col_stop] = corrected_apex
        feature_snr[:, col_start:col_stop] = corrected_apex / np.maximum(noise, eps)
        if feature_aggregation == "sum":
            output = cell_matrix[:, col_start:col_stop]
            _sum_positive_windows(residual, groups, output)
            if has_missing:
                output[invalid] = np.nan

    starts = range(0, n_features, feature_block_size)
    with tqdm(total=len(starts), desc="Cell feature extraction", unit="block", disable=not show_progress) as progress:
        def completed(block_number):
            progress.update()
            if progress_callback is not None:
                progress_callback(block_number / len(starts), f"特征提取 block {block_number}/{len(starts)}")

        run_blocks(extract_block, starts, parallel_workers, completed)

    return {"intensity": cell_matrix, "snr": feature_snr, "baseline": baseline_full,
            "feature_enrichment": enrichment,
            "feature_noise": noise_full, "feature_apex_frames": apex_frames}


def zero_fraction(intensity, valid=None, confirmed=None):
    """Fraction of non-detections among confirmed cells with an evaluable EIC."""
    if confirmed is not None and not np.all(confirmed):
        rows = np.asarray(confirmed, dtype=bool)[:, None]
        if not rows.any():
            return np.ones(intensity.shape[1])
        valid = np.broadcast_to(rows, intensity.shape) if valid is None else valid & rows
    if valid is None:
        return np.mean(intensity == 0, axis=0) if len(intensity) else np.ones(intensity.shape[1])
    total = valid.sum(axis=0)
    zeros = np.count_nonzero((intensity == 0) & valid, axis=0)
    return np.divide(zeros, total, out=np.full(total.shape, np.nan), where=total > 0)


def quantify_cell_features(data, windows, peaks, feature_snr_threshold=3.0, max_zero_fraction=0.995,
                           *, feature_enrichment_min=0.1, algorithm_settings=None):
    """Apply per-cell SNR, then the feature-level zero fraction and S cutoffs."""
    if not 0 <= max_zero_fraction <= 1:
        raise ValueError("max_zero_fraction must be between 0 and 1")
    if not -1 <= feature_enrichment_min <= 1:
        raise ValueError("feature_enrichment_min must be between -1 and 1")
    from ..workflow.algorithms import detection_mask

    passed = detection_mask(peaks["intensity"], peaks["snr"], float(feature_snr_threshold), algorithm_settings)
    cell_matrix = np.where(passed, peaks["intensity"], 0)
    del passed
    valid = np.isfinite(peaks["snr"])
    if valid.all():
        valid = None
    confirmed = windows.get("reference_confirmed")
    zero_fraction_values = zero_fraction(cell_matrix, valid, confirmed)
    hits = cell_matrix > 0
    if confirmed is not None:
        hits &= np.asarray(confirmed, dtype=bool)[:, None]
    n_detected = hits.sum(axis=0)
    del hits
    keep_mask = zero_fraction_values <= max_zero_fraction
    enrichment = peaks["feature_enrichment"]
    if feature_enrichment_min > -1:
        keep_mask &= enrichment >= feature_enrichment_min
    cell_df = pd.DataFrame(
        cell_matrix[:, keep_mask],
        index=pd.RangeIndex(len(cell_matrix), name="cell"),
        columns=data.columns[keep_mask],
        copy=False,
    )

    result = {
        **windows,
        "cell_df": cell_df,
        "baseline": peaks["baseline"],
        "feature_snr": peaks["snr"][:, keep_mask].astype(cell_matrix.dtype, copy=False),
        "zero_fraction": pd.Series(zero_fraction_values, index=data.columns),
        "feature_enrichment": pd.Series(enrichment, index=data.columns),
        "feature_enrichment_min": float(feature_enrichment_min),
        "max_zero_fraction": float(max_zero_fraction),
        "n_detected": n_detected,
        "kept_columns": pd.Series(keep_mask, index=data.columns),
    }
    if valid is not None:
        result["eic_valid"] = valid[:, keep_mask].astype(np.uint8)
        result["feature_snr"][result["eic_valid"] == 0] = 0.
    if peaks["feature_noise"] is not None:
        result.update(feature_noise=peaks["feature_noise"], feature_apex_frames=peaks["feature_apex_frames"])
    return result
