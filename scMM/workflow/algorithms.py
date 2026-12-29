"""Adapters between workflow plug-ins and the extraction kernels."""
from dataclasses import dataclass
from functools import partial

import numpy as np


def resolve_algorithm(kind, params):
    """Resolve once per job, before dispatching blocks to worker threads."""
    if not params or not params.get("algorithms", {}).get(kind):
        return None
    from .registry import algorithm_params, get_algorithm

    algorithm = get_algorithm(kind, params)
    if algorithm is not None:
        return partial(algorithm.run, **algorithm_params(kind, params))


def use_centroid_table(params):
    selected = params.get("algorithms", {})
    return (params["extraction_method"] == "centroid" and params["reuse_file_centroids"]
            and not (selected.get("eic") or selected.get("centroid")))


@dataclass(frozen=True)
class EICFrame:
    frame_id: int
    rt_seconds: float
    mz: np.ndarray
    intensity: np.ndarray


def signal_array(kind, values, shape, dtype=None):
    array = np.asarray(values, dtype=dtype)
    if array.shape != shape:
        raise ValueError(f"{kind} returned shape {array.shape}, expected {shape}.")
    return array


def pick_peaks(run, mz, intensity, resolution):
    mass, height = run(mz, intensity, resolution=resolution)
    mass = np.asarray(mass, dtype=np.float64)
    if mass.ndim != 1 or not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("Peak m/z values must be a one-dimensional array of finite positive numbers.")
    height = signal_array("Peak heights", height, mass.shape)
    if np.any(np.diff(mass) < 0):
        order = np.argsort(mass, kind="stable")
        return mass[order], height[order]
    return mass, height


def detection_mask(intensity, snr, threshold, params):
    run = resolve_algorithm("detection", params)
    if run is None:
        return snr >= threshold
    hits = signal_array("detection", run(intensity, snr, threshold=threshold), snr.shape, bool)
    return hits & np.isfinite(snr) & np.isfinite(intensity)


def denoise_result(result, shape, cells, options):
    """Check fields consumed by quantification and diagnostic previews."""
    peaks = dict(result)
    event_shape = (cells, shape[1])
    for key, expected, required in (
        ("intensity", event_shape, True), ("snr", event_shape, True),
        ("feature_enrichment", (shape[1],), True),
        ("baseline", shape, options["return_full_baseline"]),
        ("feature_noise", shape, options["return_feature_diagnostics"]),
        ("feature_apex_frames", event_shape, options["return_feature_diagnostics"] or options["return_apex_frames"]),
    ):
        value = peaks.get(key)
        if required or value is not None:
            peaks[key] = signal_array(f"denoise.{key}", value, expected)
        else:
            peaks[key] = None
    return peaks
