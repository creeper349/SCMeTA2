from threading import get_ident

import numpy as np
import pandas as pd
import pyopenms as oms
import pytest

from scMM.file.io import align_frame, sum_spec
from scMM.file.profile import build_orbitrap_grid

kernels = pytest.importorskip("scMM.file._spectra")
pytestmark = pytest.mark.skipif(not hasattr(kernels, "ScanBatch"), reason="Rebuild the optional spectrum kernels")


class Reader:
    def __init__(self, signals):
        self.rows = signals
        self.owner = get_ident()

    def getNrSpectra(self):
        return len(self.rows)

    def getSpectrum(self, frame):
        spec = oms.MSSpectrum()
        spec.setType(oms.SpectrumSettings.SpectrumType.PROFILE)
        spec.setMSLevel(1)
        spec.setRT(.5 * frame)
        spec.setNativeID(f"scan={frame+1}")
        spec.setMetaValue("thermo_scan_number", frame+1)
        spec.set_peaks(self.rows[frame])
        owner = self.owner

        class Guard:
            def __getattr__(self, name):
                assert get_ident() == owner
                return getattr(spec, name)

        return Guard()


@pytest.mark.parametrize("zero_outside", [False, True])
def test_ordered_tiles_and_extending_grid_edges(zero_outside):
    opts = dict(mz_range=(200., 201.), resolution_200=3200, points_per_fwhm=4)
    grid = build_orbitrap_grid(**opts)
    x = grid[[3, 10, 15, 20, -8]]
    rows = [(x, np.full(len(x), v, np.float32)) for v in [1.e20] + [1.] * 66 + [-1.e20, 2.]]
    rows += [(grid[i:i+2], np.array([3., 5.], np.float32)) for i in range(len(grid)-1)]
    reader = Reader(rows)
    opts.update(backend="native", zero_outside=zero_outside)
    baseline = sum_spec(reader, **opts)
    for count in (2, 5):
        parallel = sum_spec(reader, parallel_workers=count, **opts)
        assert parallel.getMetaValue("n_summed_spectra") == len(rows)
        np.testing.assert_array_equal(parallel.get_peaks(), baseline.get_peaks())


@pytest.mark.parametrize("method, rule", [
    ("centroid", "stored"), ("centroid", "recompute"), ("linear", "sum"),
    ("window", "sum"), ("window", "max"), ("window", "bartlett"), ("window", "gaussian"),
])
def test_multiple_blocks_use_producer_for_raw_access(method, rule):
    x = 200. + np.arange(1025) / 1024
    y = (np.arange(len(x)) % 13).astype(np.float32)
    reader = Reader([(x, y + i % 3) for i in range(157)])

    def centroids(scan):
        assert get_ident() == reader.owner
        if scan % 31 == 0:
            return None
        return reader.rows[scan-1]

    opts = dict(backend="native", extraction_method=method, ppm=1250., collect_tic=True,
                raw_centroid_peaks=centroids if rule == "stored" else None, centroid_match="nearest",
                window_reduction=rule, lockmass_factors={20: 1.00001}, resolution_200=3200)
    targets = [200.5, 200.25, 99., 200.5, 200 + 1/2048, 201.]
    reference = align_frame(reader, targets, **opts)
    actual = align_frame(reader, targets, parallel_workers=3, **opts)
    for a, b in zip(actual, reference):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
