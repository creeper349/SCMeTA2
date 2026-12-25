from threading import Event, get_ident

import numpy as np
import pandas as pd
import pyopenms as oms
import pytest

from scMM.util import peak
from scMM.util.parallel import run_blocks


def test_blocks_replenish_while_an_earlier_block_is_busy():
    ready = Event()
    progress = []
    caller = get_ident()

    def work(i):
        if i == 0:
            assert ready.wait(5)
        if i == 2:
            ready.set()

    run_blocks(work, range(3), 2, lambda n: progress.append((n, get_ident())))
    assert progress == [(1, caller), (2, caller), (3, caller)]


def test_failed_block_propagates_and_stops_submission():
    visited = []

    def fail(i):
        visited.append(i)
        raise RuntimeError("block failed")

    with pytest.raises(RuntimeError, match="block failed"):
        run_blocks(fail, range(20), 2)
    assert set(visited) <= {0, 1}


@pytest.mark.parametrize("nonfinite", [False, True])
def test_parallel_spectrum_preserves_peaks_and_snr(nonfinite):
    x = np.arange(12018, dtype=np.float64) + 100
    y = np.random.default_rng(42).lognormal(size=len(x)).astype("f4")
    if nonfinite:
        y[5190] = np.nan
    spec = oms.MSSpectrum()
    spec.set_peaks((x, y))
    kw = dict(baseline_stride=2, return_snr=True, baseline_quantile=.23, keep_negative=True)
    serial, s = peak.filter_spectrum(spec, **kw)
    threaded, t = peak.filter_spectrum(spec, stat_workers=3, **kw)
    np.testing.assert_array_equal(t, s, strict=True)
    np.testing.assert_array_equal(spec.get_peaks()[1], y, strict=True)
    for a, b in zip(serial.get_peaks(), threaded.get_peaks()):
        np.testing.assert_array_equal(a, b, strict=True)


def test_parallel_feature_blocks_preserve_column_order_and_progress():
    x = np.random.default_rng(11).lognormal(size=(117, 1299)).astype("f4")
    x[18, 355] = np.nan
    mask = np.arange(len(x)) % 10 == 0
    windows = dict(cell_mask=mask, window_ranges=[(i, i) for i in np.flatnonzero(mask)],
                   reference_noise_floor=1.)
    kw = dict(show_progress=False, reference_indices=[0, 513], return_full_baseline=True,
              return_feature_diagnostics=True)
    before = x.copy()
    serial = peak.denoise_cell_features(pd.DataFrame(x), windows, **kw)
    progress = []
    threaded = peak.denoise_cell_features(pd.DataFrame(x), windows, parallel_workers=3,
                                          progress_callback=lambda n, _: progress.append(n), **kw)
    assert progress == [i / 6 for i in range(1, 7)]
    np.testing.assert_array_equal(x, before, strict=True)
    for name in serial:
        np.testing.assert_array_equal(serial[name], threaded[name], strict=True)
