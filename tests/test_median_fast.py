import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import median_filter, uniform_filter

from scMM.util.peak import _filter, find_cell_peaks


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("window", [1, 2, 5, 10, 51])
def test_eic_medians_match_reflected_2d_filter(dtype, window):
    rng = np.random.default_rng(42)
    samples = rng.integers(-4, 8, size=(128, 12)).astype(dtype)
    samples[:, 2] += 1000
    for data in (samples[:, ::2], samples[:, :1], np.asfortranarray(samples)):
        expected = median_filter(data, size=(window, 1))
        np.testing.assert_array_equal(_filter(data, window), expected, strict=True)


@pytest.mark.parametrize("window", [50, 51])
def test_window_longer_than_trace_keeps_independent_reflected_edges(window):
    samples = np.array([[1., 999., 8.], [2., 900., 2.], [3., 888., -3.]])
    for data in (samples[:1], samples[:2], samples):
        half = window // 2
        padded = np.pad(data, ((half, (window - 1) // 2), (0, 0)), mode="symmetric")
        views = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
        expected = np.sort(views, axis=-1)[..., half]
        np.testing.assert_array_equal(_filter(data, window), expected, strict=True)


@pytest.mark.parametrize("window", [2, 4, 5, 50, 51])
@pytest.mark.parametrize("n", [1, 3, 83])
def test_sparse_zero_shortcut_respects_reflected_edges_and_even_ties(window, n):
    data = np.zeros((n, 6), dtype=np.float32)
    data[:max(1, window // 2), 1] = 8
    data[-max(1, window // 3):, 2] = -3
    data[n // 3:n // 3 + window // 2, 3] = 11
    data[::2, 4] = -2
    data[::3, 5] = 1
    left = window // 2
    padded = np.pad(data, ((left, (window - 1) // 2), (0, 0)), mode="symmetric")
    views = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
    expected = np.sort(views, axis=-1)[..., left]
    np.testing.assert_array_equal(_filter(data, window), expected, strict=True)
    np.testing.assert_array_equal(_filter(data[:, :1], window), data[:, :1], strict=True)


def test_missing_values_stay_in_their_original_frame_grid():
    data = np.array([[10, 1, np.nan], [7, np.nan, np.nan], [4, 5, np.nan], [5, 9, np.nan]])
    result = _filter(data, 3)
    np.testing.assert_array_equal(result[:, 0], [10, 7, 5, 5])
    np.testing.assert_array_equal(result[:, 1], [1, 3, 7, 9])
    assert np.isnan(result[:, 2]).all()


def test_custom_filter_and_boundary_options():
    data = np.arange(60, dtype=np.float32).reshape(-1, 3)
    for method in (median_filter, uniform_filter):
        opts = dict(mode="constant", cval=-5, origin=(1, 0))
        np.testing.assert_array_equal(_filter(data, 5, method, **opts), method(data, size=(5, 1), **opts))


def test_cell_diagnostics_are_unchanged_across_feature_blocks():
    x = np.random.default_rng(9).uniform(1, 2, (257, 19)).astype(np.float32)
    x[10::25] *= 30
    data = pd.DataFrame(x, columns=np.arange(100, 119))
    opts = dict(feature_block_size=6, return_full_baseline=True, return_feature_diagnostics=True,
                show_progress=False)
    previous = find_cell_peaks(data, 100., mode="reflect", **opts)
    current = find_cell_peaks(data, 100., **opts)
    assert len(current["cell_df"]) == 10
    pd.testing.assert_frame_equal(current["cell_df"], previous["cell_df"], check_exact=True)
    for key in ("reference_baseline", "baseline", "feature_apex_frames", "feature_noise", "feature_snr"):
        np.testing.assert_array_equal(current[key], previous[key], strict=True)
