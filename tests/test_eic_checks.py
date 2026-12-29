import numpy as np
import pytest

from scMM.file._acceleration import _spectra as kernels


pytestmark = pytest.mark.skipif(kernels is None, reason="Optional spectrum kernels unavailable")


def scan(mz, intensity):
    return np.asarray(mz, dtype=np.float64), np.asarray(intensity, dtype=np.float32)


def test_prepare_centroid_preserves_intensities_and_accepts_readonly_input():
    x, y = scan([100., 100.5, 100.5, 101.], [0., 1.1, 0.00001, 1.e9])
    x.flags.writeable = y.flags.writeable = False
    result = kernels.prepare_centroid(x, y)
    assert result.dtype == np.float64 and result.flags.c_contiguous
    np.testing.assert_array_equal(result, y.astype(np.float64))


@pytest.mark.parametrize("mz, intensity", [
    ([], []), ([100., 101.], [1.]), ([0., 101.], [1., 2.]),
    ([101., 100.], [1., 2.]), ([100., np.inf], [1., 2.]),
    ([np.nan, 101.], [1., 2.]), ([100., 101.], [1., np.nan]),
    ([100., 101.], [np.inf, 2.]), ([100., 101.], [1., -2.]),
])
def test_prepare_centroid_defers_exceptional_scans(mz, intensity):
    assert kernels.prepare_centroid(*scan(mz, intensity)) is None


@pytest.mark.parametrize("mode, expected", [(0, 7.), (1, 12.), (2, 7.), (3, 12.), (4, 12.)])
def test_profile_checks_agree_between_scalar_and_batch(mode, expected):
    scans = [
        scan([100., 100.5, 100.5, 101.], [0., 5., 7., 0.]),
        scan([100.5, 100., 100.5, 101.], [5., 0., 7., 0.]),
        scan([100., np.nan, 101.], [0., 1., 0.]),
        scan([100., 100.5, 101.], [0., 1., np.inf]),
        scan([100., 100.5, 101.], [-1., 5., 0.]),
    ]
    args = (np.array([100.5]), np.array([0], dtype=np.intp), 10., mode, 0.5)
    out = np.zeros((len(scans), 1), dtype=np.float32)
    fallback = kernels.ScanBatch(scans).eic(*args, out)
    assert fallback == ([1, 2, 3, 4] if mode == 4 else [1, 2, 3])
    assert out[0, 0] == expected
    for i, (x, y) in enumerate(scans):
        row = np.zeros(1, dtype=np.float32)
        assert kernels.profile_eic(x, y, *args, row) == (i not in fallback)
        np.testing.assert_array_equal(row, out[i])


@pytest.mark.parametrize("mode", [1, 3, 4])
def test_long_window_falls_back_without_truncating(mode):
    x, y = scan(np.linspace(99.9998, 100.0002, 130), np.ones(130))
    args = (np.array([100.]), np.array([0], dtype=np.intp), 10., mode, 0.5)
    out = np.zeros((1, 1), dtype=np.float32)
    assert not kernels.profile_eic(x, y, *args, out[0])
    assert kernels.ScanBatch([(x, y)]).eic(*args, out) == [0]


def test_legacy_batch_accepts_unsorted_centroids_and_respects_ppm_ties():
    scans = [
        scan([450., 100., 50., 300., 95., 100., 150.], [9., 7., 13., 5., 8., 21., 10.]),
        scan([150.], [7.]),
    ]
    targets = np.array([100., 300.])
    order = np.array([1, 0], dtype=np.intp)
    out = np.zeros((2, 2), dtype=np.float32)
    assert kernels.ScanBatch(scans).eic(targets, order, 500000., -2, 0.5, out) == []
    np.testing.assert_array_equal(out, [[9., 21.], [0., 7.]])
