import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import uniform_filter1d

from scMM.util.peak import denoise_cell_features


def windows_for(n, ranges):
    mask = np.zeros(n, dtype=bool)
    for start, end in ranges:
        mask[start:end + 1] = True
    return dict(window_ranges=ranges, cell_mask=mask, reference_noise_floor=1.5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("block", [1, 4])
def test_apex_only_noise_matches_full_grid_and_per_window_argmax(dtype, missing, block):
    x = np.random.default_rng(42).uniform(0, 3, (93, 7)).astype(dtype)
    x[:, 2] = 0
    x[10:12, 2] = 20  # identical maxima select the first frame
    if missing:
        x[7, 0] = np.nan
        x[10:13, 1] = np.nan
        x[:, 4] = np.nan
    w = windows_for(len(x), [(0, 0), (10, 12), (31, 32), (55, 55), (72, 74), (89, 92)])
    w["noise_exclusion_mask"] = w["cell_mask"].copy()
    w["noise_exclusion_mask"][4:8] = True
    data = pd.DataFrame(x)
    options = dict(baseline_window=9, noise_window=11, feature_block_size=block,
                   reference_indices=[0, 4, 6], dtype=dtype, show_progress=False)
    grid = denoise_cell_features(data, w, return_feature_diagnostics=True, return_full_baseline=True, **options)
    fast = denoise_cell_features(data, w, return_apex_frames=True, **options)
    assert fast["feature_noise"] is fast["baseline"] is None
    assert fast["feature_apex_frames"][1, 2] == 10
    residual = x - grid["baseline"]
    residual[~np.isfinite(residual)] = -np.inf
    columns = np.arange(x.shape[1])
    for cell, (start, end) in enumerate(w["window_ranges"]):
        apex = start + np.argmax(residual[start:end + 1], axis=0)
        noise = grid["feature_noise"][apex, columns]
        signal = residual[apex, columns]
        missing_peak = ~np.isfinite(signal)
        apex[missing_peak] = -1
        signal[missing_peak] = np.nan
        intensity = np.maximum(signal, 0.)
        snr = intensity / np.maximum(noise, np.finfo(dtype).eps)
        for result in (grid, fast):
            np.testing.assert_array_equal(result["feature_apex_frames"][cell], apex, strict=True)
            np.testing.assert_array_equal(result["intensity"][cell], intensity, strict=True)
            np.testing.assert_array_equal(result["snr"][cell], snr, strict=True)


@pytest.mark.parametrize("ranges", [[], [(0, 34)], [(0, 33)]])
def test_no_events_or_insufficient_background(ranges):
    values = np.zeros((35, 3), dtype=np.float32)
    values[13, :] = 15
    w = windows_for(len(values), ranges)
    result = denoise_cell_features(pd.DataFrame(values), w, reference_indices=[1], baseline_window=5,
                                   show_progress=False)
    assert result["feature_apex_frames"] is None
    assert result["snr"].shape == (len(ranges), 3)
    if ranges:
        assert result["snr"][0, 1] == 10.


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("width", [8, 51])
def test_transposed_noise_matches_frame_first_running_sums(dtype, width):
    x = np.random.default_rng(22).lognormal(size=(127, 9)).astype(dtype)
    w = windows_for(len(x), [(0, 1), (12, 14), (26, 29), (62, 62), (123, 126)])
    result = denoise_cell_features(pd.DataFrame(x), w, dtype=dtype, noise_window=width,
                                   return_feature_diagnostics=True, return_full_baseline=True,
                                   show_progress=False)
    residual = x - result["baseline"]
    mask = (~w["cell_mask"]).astype(np.float64)[:, None]

    def previous_sum(values):
        return uniform_filter1d(values, size=width, axis=0, mode="constant") * width

    count = previous_sum(mask)
    mean = previous_sum(residual * mask) / count
    variance = previous_sum(residual * residual * mask) / count - mean * mean
    noise = np.sqrt(np.maximum(variance, 0.))
    fallback = np.std(residual[~w["cell_mask"]], axis=0, ddof=1)
    expected = np.where((count > 1) & (noise > np.finfo(dtype).eps), noise, fallback)
    np.testing.assert_array_equal(result["feature_noise"], expected, strict=True)
