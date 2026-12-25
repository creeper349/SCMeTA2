"""Fixed-centre Profile fitting for overlapping EIC targets."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from threading import Lock

import numpy as np
from scipy.optimize import nnls
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ._acceleration import native_kernels
from .profile import orbitrap_fwhm_at_mz
from ..overlap_settings import FIT_DEFAULTS, validate_fit_settings


def _calibrate(samples, resolution, excluded, settings):
    """Measure width and any reproducible departure from a Gaussian peak."""
    ratios, residuals = [], []
    axis = np.linspace(-2., 2., 81)
    model = settings["overlap_peak_shape"]
    for _, spec, centroid in islice(samples, settings["overlap_calibration_frames"]):
        if centroid or spec.getMSLevel() != 1 or spec.size() < 15 or not spec.isSorted():
            continue
        x, y = spec.get_peaks()
        peaks, _ = find_peaks(y)
        # A persistent unresolved doublet cannot serve as its own width standard.
        pos = np.searchsorted(excluded, x[peaks])
        distance = np.minimum(x[peaks]-excluded[pos-1], excluded[pos]-x[peaks])
        peaks = peaks[distance > settings["overlap_calibration_exclusion"] * orbitrap_fwhm_at_mz(x[peaks], resolution)]
        if not len(peaks):
            continue
        for i in peaks[np.argsort(y[peaks])[-settings["overlap_peaks_per_frame"]:]]:
            if i < 3 or i + 3 >= len(y) or y[i] <= 0:
                continue
            width = orbitrap_fwhm_at_mz(x[i], resolution)
            span = settings["overlap_calibration_window"] * width
            lo, hi = x.searchsorted([x[i] - span, x[i] + span])
            if i - lo < 3 or hi - i < 4:
                continue
            local = y[lo:hi].astype(float)
            base = np.median(local[[0, 1, -2, -1]])
            height = y[i] - base
            if height <= 0 or np.max(local) > y[i] or max(local[0], local[-1]) > base + settings["overlap_edge_fraction"]*height:
                continue
            # A quadratic in log intensity gives a sub-sample Gaussian width.
            use = local - base > settings["overlap_fit_fraction"]*height
            if use.sum() < settings["overlap_min_fit_points"] or np.any(np.diff(np.flatnonzero(use)) > 1):
                continue
            pos = (x[lo:hi] - x[i]) / width
            log_y = np.log((local[use] - base) / height)
            fit = np.polyfit(pos[use], log_y, 2)
            if fit[0] >= 0 or np.max(np.abs(np.polyval(fit, pos[use]) - log_y)) >= settings["overlap_log_residual"]:
                continue
            ratio = np.sqrt(-4*np.log(2) / fit[0])
            if not settings["overlap_width_min"] <= ratio <= settings["overlap_width_max"]:
                continue
            ratios.append(ratio)
            if model == "gaussian":
                continue
            center = -fit[1] / (2*fit[0])
            u = (pos-center) / ratio
            normalized = (local-base) / (height*np.exp(np.polyval(fit, center)))
            residuals.append(np.interp(axis, u, normalized - np.exp(-4*np.log(2)*u*u), left=0., right=0.))
    if len(ratios) < settings["overlap_min_calibration_peaks"]:
        return 1., len(ratios), None
    scale = float(np.median(ratios))
    if model == "gaussian":
        return scale, len(ratios), None
    correction = np.median(residuals, axis=0)
    if settings["overlap_shape_smoothing"]:
        correction = gaussian_filter1d(correction, settings["overlap_shape_smoothing"])
    shape = None
    if model == "empirical" or np.max(np.abs(correction)) > settings["overlap_shape_threshold"]:
        response = np.maximum(0., np.exp(-4*np.log(2)*axis**2) + correction)
        shape = (axis, response / response.max())
    return scale, len(ratios), shape


@dataclass
class _Group:
    centers: np.ndarray
    widths: np.ndarray
    columns: np.ndarray
    components: np.ndarray


def _groups(targets, extra, resolution, scale, radius):
    mass, inverse = np.unique(np.r_[targets, extra], return_inverse=True)
    inverse = inverse[:len(targets)]
    width = orbitrap_fwhm_at_mz(mass, resolution) * scale
    cuts = np.flatnonzero(np.diff(mass) > radius * (width[:-1]+width[1:]) / 2) + 1
    for start, end in zip(np.r_[0, cuts], np.r_[cuts, len(mass)]):
        if end - start < 2:
            continue
        cols = np.flatnonzero((inverse >= start) & (inverse < end))
        if len(cols):
            yield _Group(mass[start:end], width[start:end], cols, inverse[cols]-start)


def _remove_baseline(values, x, mode):
    """Project out the same baseline from the template columns and observed signal."""
    if mode == "none":
        return values.astype(float, copy=False)
    centered = values - values.mean(axis=0, dtype=float)
    if mode == "linear":
        t = x - x.mean()
        slope = (t @ centered) / (t @ t)
        centered -= t * slope if values.ndim == 1 else t[:, None] * slope
    return centered


def _template(group, x, shape, settings):
    if x[-1] == x[0]:
        return None
    offset = (x[:, None]-group.centers) / group.widths
    K = (np.exp((-4*np.log(2)) * offset**2) if shape is None else
         np.interp(offset, *shape, left=0., right=0.))
    if np.min(K.max(axis=0)) < settings["overlap_min_response"]:
        return None
    K = _remove_baseline(K, x, settings["overlap_baseline"])
    # A nearly collinear basis identifies the group but not the individual heights.
    if not np.linalg.cond(K) <= settings["overlap_condition_limit"]:
        return None
    return K


def _pair_terms(K):
    a, b = K.T
    return a, b, a @ a, b @ b, a @ b


def _fit(K, y, x=None, baseline="constant", pair=None):
    centered = _remove_baseline(y, x, baseline)
    if K.shape[1] == 2:
        # Exact two-column NNLS, including both single-ion boundary solutions.
        a, b, aa, bb, ab = pair or _pair_terms(K)
        ay, by = a @ centered, b @ centered
        det = aa*bb - ab*ab
        left, right = (ay*bb - by*ab)/det, (by*aa - ay*ab)/det
        if left >= 0 and right >= 0:
            return np.array([left, right])
        if max(ay, 0.)**2 / aa >= max(by, 0.)**2 / bb:
            return np.array([max(0., ay/aa), 0.])
        return np.array([0., max(0., by/bb)])
    return nnls(K, centered)[0]


def _check_fit(group, sample, shape, settings):
    """Audit the strongest observed frame without thresholding its EIC."""
    _, frame, x, y, coeff = sample
    K = _template(group, x, shape, settings)
    baseline = settings["overlap_baseline"]
    centered = _remove_baseline(y, x, baseline)
    rss = np.linalg.norm(centered - K @ coeff)**2
    gain = np.empty(len(coeff))
    for j in range(len(coeff)):
        other = np.delete(K, j, axis=1)
        gain[j] = max(0., nnls(other, centered)[1]**2 - rss)
    ppm = settings["overlap_audit_ppm"] * 1e-6
    width = settings["overlap_audit_width_percent"] / 100
    changes = []
    for shift, scale in [(ppm, 1.), (-ppm, 1.), (0., 1.-width), (0., 1.+width)]:
        if shift == 0 and scale == 1:
            continue
        test = _Group(group.centers*(1+shift), group.widths*scale, group.columns, group.components)
        basis = _template(test, x, shape, settings)
        if basis is not None:
            changes.append(np.abs(_fit(basis, y, x, baseline) - coeff))
    variation = np.max(changes, axis=0) if changes else np.full_like(coeff, np.nan)
    return np.column_stack((group.centers, np.full(len(coeff), frame), coeff, gain, variation,
                            np.full(len(coeff), np.sqrt(rss)/np.linalg.norm(centered))))


def _windows(mz, intensity, groups, starts, ends, core_left, core_right):
    for j, g in enumerate(groups):
        # A zero-suppressed core can still have an unrelated peak in the padding.
        a, b = core_left[j], core_right[j]
        if a > 0 and b < len(mz) and intensity[a-1] == intensity[b] == 0 and not intensity[a:b].any():
            continue
        lo, hi = starts[j], ends[j]
        y = intensity[lo:hi]
        if y.size and not y.any() and mz[lo] <= g.centers[0] and mz[hi-1] >= g.centers[-1]:
            continue
        yield j, lo, hi, len(y) >= len(g.centers)+2 and np.isfinite(y).all()


class OverlapPlan:
    """One read-only set of connected peak groups per selected file and EIC node."""

    def __init__(self, targets, extra, resolution, radius, samples, settings=None, backend="auto"):
        opts = self.settings = {**FIT_DEFAULTS, **(settings or {})}
        if unknown := opts.keys() - FIT_DEFAULTS.keys():
            raise ValueError(f"Unknown overlap settings: {', '.join(sorted(unknown))}")
        validate_fit_settings(opts)
        if isinstance(extra, str):
            from ..workflows import parse_reference_mz
            extra = parse_reference_mz(extra) if extra.strip() else []
        extra = np.atleast_1d(np.asarray(extra, dtype=float))
        masses = np.r_[targets, extra]
        if not .1 <= radius <= 10 or not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("Check overlap distance (0.1–10 FWHM) and positive, finite ion masses.")
        max_scale = opts["overlap_width_factor"] or max(1., opts["overlap_width_max"])
        possible = list(_groups(targets, extra, resolution, max_scale, radius))
        excluded = np.array([-np.inf, *(m for g in possible for m in g.centers), np.inf])
        scale, self.anchors, self.shape = _calibrate(samples if possible else (), resolution, excluded, opts)
        self.scale = opts["overlap_width_factor"] or scale
        self.groups = list(_groups(targets, extra, resolution, self.scale, radius))
        self.nominal_mz = np.array([m for g in self.groups for m in g.centers])
        if opts["overlap_center_offset_ppm"]:
            for group in self.groups:
                group.centers = group.centers * (1. + opts["overlap_center_offset_ppm"] * 1e-6)
        pad = opts["overlap_fit_window_fwhm"]
        self.start = np.array([g.centers[0] - pad*g.widths[0] for g in self.groups])
        self.end = np.array([g.centers[-1] + pad*g.widths[-1] for g in self.groups])
        self.core_start = np.array([g.centers[0] - .5*g.widths[0] for g in self.groups])
        self.core_end = np.array([g.centers[-1] + .5*g.widths[-1] for g in self.groups])
        self.columns = np.asarray([i for g in self.groups for i in g.columns], dtype=int)
        self.unresolved = []
        self.unavailable = []
        self.strongest = [(0., -1)] * len(self.groups)
        self.lock = Lock()

        native = native_kernels(backend)
        self.windows = native.overlap_windows if native else _windows
        groups, shape = self.groups, self.shape

        # Repeated grids across several frames share the same template and pair products.
        @lru_cache(maxsize=min(8192, max(512, len(groups)*16)) if native else 512)
        def basis(index, grid):
            K = _template(groups[index], np.frombuffer(grid, dtype=np.float64), shape, opts)
            pair = _pair_terms(K) if native and K is not None and K.shape[1] == 2 else None
            return K, pair
        self.basis = basis

    def apply(self, frame, mz, intensity, row):
        if mz is None or not len(mz):
            row[self.columns] = np.nan
            self.unavailable.append(frame)
            return
        mz = np.asarray(mz, dtype=float)
        starts = np.searchsorted(mz, self.start)
        ends = np.searchsorted(mz, self.end, side="right")
        core_left = np.searchsorted(mz, self.core_start)
        core_right = np.searchsorted(mz, self.core_end, side="right")
        row[self.columns] = 0.
        windows = self.windows if intensity.dtype in (np.float32, np.float64) else _windows
        for j, lo, hi, valid in windows(mz, intensity, self.groups, starts, ends, core_left, core_right):
            g = self.groups[j]
            x = mz[lo:hi]
            y = intensity[lo:hi]
            if valid:
                K, pair = self.basis(j, x.tobytes())
                if K is not None:
                    try:
                        coeff = _fit(K, y, x, self.settings["overlap_baseline"], pair)
                    except RuntimeError:
                        pass
                    else:
                        row[g.columns] = coeff[g.components]
                        score = coeff.sum()
                        if score > 0 and score >= self.strongest[j][0]:
                            with self.lock:
                                previous = self.strongest[j]
                                if score > previous[0] or (score == previous[0] and frame < previous[1]):
                                    self.strongest[j] = (score, frame, x.copy(), y.copy(), coeff)
                        continue
            row[g.columns] = np.nan
            area = np.nan
            if len(x) > 1:
                signal = np.maximum(y.astype(float) - np.percentile(y, self.settings["overlap_area_percentile"]), 0)
                area = np.dot(np.diff(x), (signal[1:]+signal[:-1])*.5)
            self.unresolved.append((frame, j, area))

    def diagnostics(self):
        audit = []
        for group, sample in zip(self.groups, self.strongest):
            if sample[0] > 0:
                try:
                    audit.append(_check_fit(group, sample, self.shape, self.settings))
                except RuntimeError:
                    continue
        ppm = self.settings["overlap_audit_ppm"]
        width = self.settings["overlap_audit_width_percent"]
        return dict(n_groups=len(self.groups), n_targets=len(self.columns), width_factor=self.scale,
                    settings=self.settings.copy(),
                    audit=np.vstack(audit) if audit else np.empty((0, 6)),
                    audit_columns=f"mz,frame_id,height,delta_rss,max_height_change_{ppm:g}ppm_or_{width:g}pct_width,relative_residual",
                    template="empirical" if self.shape is not None else "gaussian",
                    profile_template=np.asarray(self.shape) if self.shape is not None else np.empty((2, 0)),
                    calibration_peaks=self.anchors, unavailable_frames=np.sort(np.asarray(self.unavailable, dtype=int)),
                    unresolved=np.asarray(sorted(self.unresolved), dtype=float).reshape(-1, 3),
                    unresolved_columns="frame_id,group_index,window_area",
                    group_mz=self.nominal_mz,
                    fitted_group_mz=np.array([v for g in self.groups for v in g.centers]),
                    group_offsets=np.cumsum([0]+[len(g.centers) for g in self.groups]))
