from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, find_peaks_cwt
from scipy.stats import median_abs_deviation


def gaussian_eic(frames, targets, *, ppm, sigma_ppm):
    """Normalized mean in each target window, including zero-intensity samples."""
    out = np.zeros((len(frames), len(targets)), dtype=np.float32)
    widths = targets * ppm * 1e-6
    for row, frame in enumerate(frames):
        starts = np.searchsorted(frame.mz, targets - widths)
        stops = np.searchsorted(frame.mz, targets + widths, side="right")
        for col in np.flatnonzero(stops > starts):
            part = slice(starts[col], stops[col])
            distance = (frame.mz[part] - targets[col]) / (targets[col] * sigma_ppm * 1e-6)
            exponent = -0.5 * distance ** 2
            weights = np.exp(exponent - exponent.max())
            out[row, col] = np.average(frame.intensity[part], weights=weights)
    return out


def cwt_peaks(mz, intensity, *, resolution, max_width, min_snr, prominence):
    """Detect ridges in overlapping chunks and locate their local apices."""
    widths = np.arange(1, max_width + 1)
    chunk, pad = 16384, 10 * max_width
    threshold = prominence * intensity.max(initial=0.)
    apices = set()
    for start in range(0, len(mz), chunk):
        stop = min(start + chunk, len(mz))
        offset = max(0, start - pad)
        signal = intensity[offset:stop + pad]
        local, _ = find_peaks(signal, prominence=threshold)
        if not len(local):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            indices = find_peaks_cwt(signal, widths, min_snr=min_snr)
        for index in indices:
            left, right = np.searchsorted(local, [index - 1, index + 2])
            if left < right:
                i = offset + local[left]
                if start <= i < stop:
                    apices.add(i)
    rows = np.array(sorted(apices), dtype=int)
    return mz[rows], intensity[rows]


def mad_noise(residual, *, background, window, floor):
    """Estimate a constant robust scale per feature from background frames."""
    if not background.any():
        return np.full(residual.shape, floor)
    scale = median_abs_deviation(residual[background], axis=0, scale="normal", nan_policy="omit")
    return np.broadcast_to(np.fmax(scale, floor), residual.shape)


def smooth(ctx, inputs, params):
    spectrum = inputs["spectrum"]
    ctx.progress(0., "平滑叠加谱")
    result = replace(spectrum, intensity=gaussian_filter1d(spectrum.intensity, params["sigma"]))
    ctx.progress(1., "平滑叠加谱")
    return result
