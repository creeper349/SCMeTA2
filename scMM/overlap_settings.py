"""Shared defaults and bounds for fitting overlapping Profile peaks."""
from math import isfinite
from numbers import Integral, Real


FIT_DEFAULTS = {
    "overlap_peak_shape": "auto",
    "overlap_calibration_frames": 12,
    "overlap_peaks_per_frame": 64,
    "overlap_min_calibration_peaks": 12,
    "overlap_width_min": 0.8,
    "overlap_width_max": 1.2,
    "overlap_width_factor": 0.0,
    "overlap_fit_window_fwhm": 2.5,
    "overlap_center_offset_ppm": 0.0,
    "overlap_baseline": "constant",
    "overlap_condition_limit": 30.0,
    "overlap_audit_ppm": 1.0,
    "overlap_audit_width_percent": 3.0,
    "overlap_min_response": 0.4,
    "overlap_shape_threshold": 0.01,
    "overlap_calibration_exclusion": 2.5,
    "overlap_calibration_window": 2.0,
    "overlap_edge_fraction": 0.05,
    "overlap_fit_fraction": 0.14,
    "overlap_min_fit_points": 4,
    "overlap_log_residual": 0.12,
    "overlap_shape_smoothing": 1.0,
    "overlap_area_percentile": 10.0,
}

FIT_LIMITS = {
    "overlap_calibration_frames": (1, 512),
    "overlap_peaks_per_frame": (1, 256),
    "overlap_min_calibration_peaks": (1, 10000),
    "overlap_width_min": (0.1, 3.0),
    "overlap_width_max": (0.1, 3.0),
    "overlap_width_factor": (0.0, 3.0),
    "overlap_fit_window_fwhm": (0.5, 10.0),
    "overlap_center_offset_ppm": (-100.0, 100.0),
    "overlap_condition_limit": (1.0, 10000.0),
    "overlap_audit_ppm": (0.0, 100.0),
    "overlap_audit_width_percent": (0.0, 50.0),
    "overlap_min_response": (0.01, 1.0),
    "overlap_shape_threshold": (0.0, 1.0),
    "overlap_calibration_exclusion": (0.0, 10.0),
    "overlap_calibration_window": (1.0, 5.0),
    "overlap_edge_fraction": (0.0, 1.0),
    "overlap_fit_fraction": (0.01, 0.95),
    "overlap_min_fit_points": (3, 64),
    "overlap_log_residual": (0.001, 2.0),
    "overlap_shape_smoothing": (0.0, 10.0),
    "overlap_area_percentile": (0.0, 100.0),
}


def validate_fit_settings(settings):
    p = {**FIT_DEFAULTS, **settings}
    for key, (low, high) in FIT_LIMITS.items():
        value = p[key]
        numeric = Integral if isinstance(low, int) else Real
        if isinstance(value, bool) or not isinstance(value, numeric) or not isfinite(value) or not low <= value <= high:
            raise ValueError(f"{key} must be in [{low}, {high}].")
    if p["overlap_width_min"] > p["overlap_width_max"]:
        raise ValueError("The minimum calibration width must not exceed the maximum.")
    if p["overlap_peak_shape"] not in ("auto", "gaussian", "empirical"):
        raise ValueError("Choose automatic, Gaussian or empirical peak shape.")
    if p["overlap_baseline"] not in ("none", "constant", "linear"):
        raise ValueError("Choose no baseline, a constant baseline or a linear baseline.")
