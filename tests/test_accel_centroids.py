import numpy as np
import pytest

from scMM.file.io import extract_peaks

pytest.importorskip("scMM.file._spectra")


def compare_centroids(mz, signal, **options):
    expected = extract_peaks((mz, signal), backend="python", **options)
    actual = extract_peaks((mz, signal), backend="native", **options)
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference, strict=True)
    return actual


@pytest.mark.parametrize(("signal", "sums"), [
    ([0, 10, 1, 1, 3, 3, 1, 12, 0], [11, 20]),  # Tied distances, choose the left plateau.
    ([0, 10, 1, 1, 3, 3, 1, 1, 1, 12, 0], [20, 13]),
    ([0, 10, 3, 3, 2, 1, 1, 1, 12, 0], [20, 13]),
])
def test_plateau_boundaries(signal, sums):
    mz = 760. + np.arange(len(signal)) * .005
    _, heights = compare_centroids(mz, signal, prominence_ratio=.3, centroid_intensity_mode="sum")
    np.testing.assert_array_equal(heights, sums)


def test_targeted_peaks_keep_unselected_neighbors_for_window_limits():
    mz = 760. + np.arange(65) * .005
    signal = np.ones_like(mz)
    signal[[4, 18, 32, 46, 60]] = [9., 10., 11., 12., 13.]
    targets = mz[[18, 46]]
    _, heights = compare_centroids(mz, signal, match_ranges=np.column_stack((targets, targets)),
                                   centroid_intensity_mode="sum")
    np.testing.assert_array_equal(heights, [23., 25.])
    _, empty = compare_centroids(mz, signal, match_ranges=np.array([[100., 101.]]))
    assert empty.size == 0


@pytest.mark.parametrize("mode", ["apex", "sum"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_irregular_grid_with_signed_signal_and_mass_correction(mode, dtype):
    rng = np.random.default_rng(42)
    mz = 440. + np.cumsum(rng.uniform(.0005, .003, 1500))
    signal = rng.normal(size=mz.size)
    compare_centroids(mz[::-1], signal[::-1], mass_divisor=1.000007, dtype=dtype,
                      distance=2, resolution_200=70000., window_fwhm_factor=.75,
                      centroid_intensity_mode=mode)


def test_nonpositive_spacing_and_nonpositive_total():
    mz = np.array([200., 200., 200., 201., 202., 203.])
    centers, heights = compare_centroids(mz, [2., 4., 1., -8., 3., -9.], centroid_intensity_mode="sum")
    np.testing.assert_array_equal(centers, [200., 202.])
    np.testing.assert_array_equal(heights, [4., -6.])


@pytest.mark.parametrize("size", [7, 8, 15, 16, 128, 129, 8193])
def test_float64_reduction_order_across_window_sizes(size):
    mz = 760. + np.arange(size) * 1e-6
    signal = np.random.default_rng(size).random(size)
    signal[size // 2] = 100.
    compare_centroids(mz, signal, prominence_ratio=.5, dtype=np.float64,
                      centroid_intensity_mode="sum")
