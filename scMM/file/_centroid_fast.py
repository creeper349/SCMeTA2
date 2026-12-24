"""Centroids for large profile EIC target sets, with original NumPy reductions."""

import logging

import numpy as np


def _valleys(intensity, peaks):
    """Return exclusive boundaries between global peaks, including skipped ones."""
    bounds = np.empty(len(peaks) + 1, dtype=np.intp)
    bounds[0] = 0
    bounds[-1] = len(intensity)
    for j in range(1, len(peaks)):
        first, second = peaks[j - 1], peaks[j]
        minimum = intensity[first + 1]
        for k in range(first + 2, second):
            if intensity[k] < minimum:
                minimum = intensity[k]

        # Each minimum plateau votes with its own floor midpoint. Compare
        # doubled distances to retain half-step ties and the leftmost winner.
        k = first + 1
        closest = second - first + 1
        while k < second:
            if intensity[k] != minimum:
                k += 1
                continue
            start = k
            while k < second and intensity[k] == minimum:
                k += 1
            middle = (start + k - 1) // 2
            delta = abs(2 * middle - (first + second))
            if delta < closest:
                closest = delta
                bounds[j] = middle + 1
    return bounds


try:
    from numba import njit
    _compiled_valleys = njit(cache=True, nogil=True)(_valleys)
except Exception:
    # Numba may be absent, incompatible, or unable to create a cache.
    logging.getLogger(__name__).debug("Using original centroid extraction", exc_info=True)
    _compiled_valleys = None


def targeted_centroids(mz, intensity, peaks, positions, resolution, window_factor,
                       fwhm_at_mz, mode, intensity_dtype):
    """Use only finite, ordinary profile data; otherwise defer to extract_peaks."""
    global _compiled_valleys
    kernel = _compiled_valleys
    if (kernel is None or mz[0] <= 0 or not np.isfinite(mz).all()
            or not np.isfinite(intensity).all() or intensity.min() < 0
            or not (np.isfinite(resolution) and resolution > 0 and np.isfinite(window_factor))):
        return None
    selected = peaks[positions]
    spacing = (mz[selected + 1] - mz[selected - 1]) / 2.0
    if np.any(spacing <= 0):
        return None
    centers = mz[selected]
    radii = np.ceil(window_factor * fwhm_at_mz(centers, resolution) / spacing)
    if not np.isfinite(radii).all():
        return None
    radii = np.clip(radii, 1, len(mz)).astype(np.intp)
    try:
        bounds = kernel(intensity, peaks)
    except Exception:
        # Compilation and cache access can also fail on first invocation.
        # Disable the optional kernel instead of retrying it on every scan.
        logging.getLogger(__name__).debug("Disabling centroid JIT", exc_info=True)
        _compiled_valleys = None
        return None
    left = np.maximum(selected - radii, bounds[positions])
    right = np.minimum(selected + radii + 1, bounds[positions + 1])
    widths = right - left

    # Equal lengths let NumPy use the same contiguous reduction axis as
    # np.sum(window) for each peak. Padding, prefix sums, and fast-math can
    # all change the result near a ppm threshold.
    heights = intensity[selected]
    for width in np.unique(widths):
        rows = np.flatnonzero(widths == width)
        indices = left[rows, None] + np.arange(width)
        weight = intensity[indices]
        totals = np.sum(weight, axis=1)
        centers[rows] = np.sum(mz[indices] * weight, axis=1) / totals
        if mode == "sum":
            heights[rows] = totals
    return centers, heights.astype(intensity_dtype, copy=False)
