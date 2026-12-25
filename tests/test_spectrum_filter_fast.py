import numpy as np
import pyopenms as oms
import pytest

from scMM.util.peak import filter_spectrum


def _scalar_filter(values, baseline_window, noise_window, stride, quantile, keep_negative):
    """Original scalar definition, including truncated edge windows and the last anchor."""
    x = values.astype(np.float64)
    if not len(x):
        return x, x
    centers = sorted(set(range(0, len(x), stride)) | {len(x) - 1})
    r = baseline_window // 2
    anchors = [np.quantile(x[max(0, i-r):i+r+1], quantile) for i in centers]
    signal = x - np.interp(np.arange(len(x)), centers, anchors)
    noise = np.empty_like(x)
    r = noise_window // 2
    for i in range(len(x)):
        window = signal[max(0, i-r):i+r+1]
        noise[i] = max(1.4826 * np.median(np.abs(window - np.median(window))), 1e-12)
    if not keep_negative:
        signal[signal < 0] = 0.
    return signal, signal / noise


@pytest.mark.parametrize("n,baseline,noise,stride,q,negative", [
    (0, 101, 101, 10, .1, False),
    (1, 101, 101, 10, .1, False),
    (7, 101, 101, 10, .1, True),
    (101, 101, 101, 10, .1, False),
    (113, 1, 1, 10, .1, False),
    (2087, 16, 20, 1, .23, True),
    (10417, 101, 101, 10, .1, False),
    (2102, 51, 101, 4, .5, True),
])
def test_spectrum_filter_matches_scalar_at_edges_and_block_boundaries(n, baseline, noise, stride, q, negative):
    x = np.arange(n, dtype=float) / 1000 + 100
    y = np.random.default_rng(42).normal(10., 2., n).astype(np.float32)
    y[::17] += 50.
    y[110:250] = 0.
    if n == 2102:
        y[1050] = np.nan
    spec = oms.MSSpectrum()
    spec.set_peaks((x, y))
    spec.setRT(1.25)
    spec.setMSLevel(1)
    signal, snr = _scalar_filter(y, baseline, noise, stride, q, negative)
    threshold = float(snr[0]) if n and snr[0] > 0 else 3.
    expected = signal.copy()
    expected[snr < threshold] = 0.
    out, measured = filter_spectrum(
        spec, baseline_window=baseline, noise_window=noise, baseline_stride=stride,
        baseline_quantile=q, keep_negative=negative, return_snr=True, snr_threshold=threshold,
    )
    np.testing.assert_array_equal(measured, snr, strict=True)
    np.testing.assert_array_equal(out.get_peaks()[0], x)
    np.testing.assert_array_equal(out.get_peaks()[1], expected.astype(np.float32))
    assert out.getRT() == 1.25 and out.getMSLevel() == 1
