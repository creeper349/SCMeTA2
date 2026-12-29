import numpy as np
import pyopenms as oms
import pytest

from scMM.file._acceleration import native_kernels
from scMM.util.peak import _rolling_spectrum_mad, filter_spectrum


pytestmark = pytest.mark.skipif(native_kernels() is None, reason="Native spectrum extension unavailable")


@pytest.mark.parametrize("size,width", [
    (1, 1), (12, 19), (19, 51), (65, 3), (16391, 101), (16500, 501)
])
def test_native_mad_matches_numpy_for_ties_edges_and_block_splits(size, width):
    rng = np.random.default_rng(42)
    values = rng.integers(-5, 6, size=size).astype(np.float64)
    values[8100:8300] = 0
    expected = _rolling_spectrum_mad(values, width, 1, "python")
    for workers in (1, 3):
        actual = _rolling_spectrum_mad(values, width, workers, "native")
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("nonfinite", [False, True])
def test_summed_spectrum_native_filter_preserves_intensities_and_snr(nonfinite):
    rng = np.random.default_rng(17)
    intensity = rng.lognormal(size=24589).astype(np.float32)
    if nonfinite:
        intensity[8192] = np.nan
    spec = oms.MSSpectrum()
    spec.set_peaks((np.arange(len(intensity), dtype=float), intensity))
    kw = dict(noise_window=100, baseline_stride=3, return_snr=True, keep_negative=True)
    expected, snr = filter_spectrum(spec, **kw, backend="python")
    actual, measured = filter_spectrum(spec, **kw, backend="native", stat_workers=3)
    np.testing.assert_array_equal(measured, snr, strict=True)
    np.testing.assert_array_equal(actual.get_peaks()[1], expected.get_peaks()[1], strict=True)
