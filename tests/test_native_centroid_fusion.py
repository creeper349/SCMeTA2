import numpy as np
import pyopenms as oms
import pytest
from scipy.signal import find_peaks

from scMM.file.io import align_frame, extract_peaks

native = pytest.importorskip("scMM.file._spectra")


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("match", ["nearest", "legacy_max"])
@pytest.mark.parametrize("mode", ["apex", "sum"])
def test_fused_centroid_rows_equal_python(dense, match, mode):
    rng = np.random.default_rng(349)
    mz = 760. + np.cumsum(rng.uniform(.0001, .006, 950))
    exp = oms.MSExperiment()
    rows = []
    for k in range(5):
        y = rng.lognormal(4, 2, mz.size).astype(np.float32)
        if k == 1:
            y.fill(0)
        spec = oms.MSSpectrum()
        spec.setMSLevel(1)
        spec.setType(oms.SpectrumSettings.SpectrumType.PROFILE)
        spec.setRT(k)
        spec.set_peaks((mz, y))
        exp.addSpectrum(spec)
        signal = native.prepare_centroid(mz, y)
        peaks, _ = find_peaks(signal, distance=3, prominence=signal.max() * .001)
        rows.append((mz, signal, peaks))

    params = dict(resolution_200=35000., window_fwhm_factor=.8, prominence_ratio=.001,
                  centroid_intensity_mode=mode)
    centers, _ = extract_peaks(exp.getSpectrum(0), backend="python", **params)
    targets = np.r_[centers[::13], centers[10], centers[10], centers[10] * (1 + 1.e-6), 500.]
    if dense:
        targets = np.r_[targets, np.linspace(mz.min(), mz.max(), 500)]
    rng.shuffle(targets)
    order = np.argsort(targets)
    expected, _ = align_frame(exp, targets, centroid_match=match, ppm=5., backend="python", **params)
    out = np.zeros(expected.shape, dtype=np.float32)
    fallback = native.centroid_eic(rows, targets[order], order, 5., 35000., .8,
                                   mode == "sum", match == "legacy_max", out)
    assert fallback == []
    np.testing.assert_array_equal(out, expected.to_numpy(), strict=True)


def test_missing_rows_and_degenerate_spacing_leave_other_rows_intact():
    mz = np.array([200., 200., 200., 201., 202., 203.])
    peaks = np.array([1, 4], dtype=np.intp)
    row = (mz, np.array([2., 4., 1., 0., 3., 0.]), peaks)
    out = np.zeros((4, 1), dtype=np.float32)
    fallback = native.centroid_eic([None, row, None, row], np.array([200.]),
                                   np.array([0], dtype=np.intp), 0., 35000., 1., True, False, out)
    assert fallback == [0, 2]
    np.testing.assert_array_equal(out[:, 0], [0., 4., 0., 4.])


def test_target_filter_keeps_neighbors_as_valley_limits():
    mz = 760. + np.arange(65) * .005
    y = np.ones_like(mz)
    y[[4, 18, 32, 46, 60]] = [9., 10., 11., 12., 13.]
    peaks, _ = find_peaks(y)
    centers, _ = extract_peaks((mz, y), backend="python")
    out = np.zeros((1, 2), dtype=np.float32)
    fallback = native.centroid_eic([(mz, y, peaks)], centers[[1, 3]], np.arange(2, dtype=np.intp),
                                   0., 35000., 1., True, False, out)
    assert fallback == []
    np.testing.assert_array_equal(out[0], [23., 25.])


@pytest.mark.parametrize("reuse", [False, True])
def test_align_frame_combines_fused_and_fallback_rows(monkeypatch, reuse):
    exp = oms.MSExperiment()
    mz = 760. + np.arange(25) * .005
    for i in range(133):
        spec = oms.MSSpectrum()
        spec.setMSLevel(1)
        spec.setType(oms.SpectrumSettings.SpectrumType.PROFILE)
        spec.setMetaValue("thermo_scan_number", i + 1)
        spec.setRT(i)
        y = np.zeros_like(mz)
        y[[5, 6, 14]] = [20 + i, -1 if i % 5 == 0 else 1, 200 - i]
        spec.set_peaks((mz, y))
        exp.addSpectrum(spec)

    def file_peaks(scan):
        if scan % 3 == 0:
            return mz[[5, 14]], np.array([300., 400.], dtype=np.float32)

    calls = []
    match = native.centroid_eic

    def record(rows, *args):
        calls.append(sum(row is not None for row in rows))
        return match(rows, *args)

    monkeypatch.setattr(native, "centroid_eic", record)
    options = dict(centroid_match="nearest", centroid_intensity_mode="sum", parallel_workers=2,
                   lockmass_factors={3: 1.000002}, reuse_file_centroids=reuse,
                   raw_centroid_peaks=file_peaks if reuse else None)
    targets = np.r_[mz[[14, 5]], np.arange(66) + 580.]
    expected, _ = align_frame(exp, targets, backend="python", **options)
    assert not calls
    actual, _ = align_frame(exp, targets, backend="native", **options)
    assert sum(calls) == sum(i % 5 != 0 and not (reuse and (i + 1) % 3 == 0) for i in range(133))
    np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy(), strict=True)
