"""Per-file quantification, independent of the instrument reader and AnnData."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..util.peak import denoise_cell_features, quantify_cell_features


def read_trace(item, index, mz):
    if isinstance(item, Path):
        values = np.load(item, mmap_mode="r", allow_pickle=False)
        return pd.DataFrame(values, index=index, columns=mz, copy=False)
    return item


def quantify_file(path, item, index, mz, detection, refs, params, max_zero_fraction, backend="auto", *,
                  report, parallel_workers=1):
    data = read_trace(item, index, mz)
    peaks = denoise_cell_features(
        data, detection, reference_indices=refs,
        feature_aggregation=params.get("feature_aggregation", "max"),
        baseline_window=params["baseline_window"], noise_window=params["noise_window"],
        feature_block_size=params["feature_block_size"], show_progress=False,
        parallel_workers=parallel_workers, backend=backend, algorithm_settings=params,
        progress_callback=lambda fraction, message: report(fraction, f"{path.name} · {message}"),
    )
    if params.get("_trial"):
        return peaks
    # Detection metadata already lives in the coordinator.
    scope = {"reference_confirmed": detection.get("reference_confirmed")}
    return quantify_cell_features(data, scope, peaks, params["feature_snr"], max_zero_fraction,
                                  algorithm_settings=params,
                                  feature_enrichment_min=params.get("feature_enrichment_min", 0.1))
