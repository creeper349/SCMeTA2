import numpy as np
import pandas as pd
import pyopenms as oms
import pytest

from scMM.file import _acceleration
from scMM.file.io import align_frame, sum_spec


requires_native = pytest.mark.skipif(_acceleration._spectra is None, reason="Optional spectrum kernels unavailable")


def experiment(scans):
    exp = oms.MSExperiment()
    for i, (mz, signal) in enumerate(scans):
        scan = oms.MSSpectrum()
        scan.setType(oms.SpectrumSettings.SpectrumType.PROFILE)
        scan.setMSLevel(1)
        scan.setNativeID(f"scan={i + 1}")
        scan.setMetaValue("thermo_scan_number", i + 1)
        scan.setRT(i * .5)
        scan.set_peaks((np.asarray(mz, dtype=float), np.asarray(signal, dtype=np.float32)))
        exp.addSpectrum(scan)
    return exp


def compare_alignment(exp, targets, backend="native", **options):
    reference, metadata = align_frame(exp, targets, backend="python", collect_tic=True, **options)
    out = np.full(reference.shape, np.nan, dtype=reference.to_numpy().dtype)
    actual, frames = align_frame(exp, targets, backend=backend, collect_tic=True, out=out, **options)
    pd.testing.assert_frame_equal(actual, reference, check_exact=True)
    pd.testing.assert_frame_equal(frames, metadata, check_exact=True)
    assert frames.attrs == metadata.attrs
    np.testing.assert_array_equal(out, reference.to_numpy())
    return out


@requires_native
@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("zero_outside", [True, False])
@pytest.mark.parametrize("normalize", [True, False])
def test_sum_mixed_profiles(workers, zero_outside, normalize):
    scans = [
        ([100., 100.25, 100.5, 101.], [1., 0., 0., 7.]),
        ([100.125, 100.375, 100.875], [9., 7., 4.]),
        ([100.5, 100., 100.5, 101.], [3., 1., 5., 8.]),
        ([100., 100.25, 100.5, 101.], [3., np.nan, 2., np.inf]),
        ([100.], [8.]),
        ([98., 99.], [2., 4.]),
        ([102., 103.], [6., 8.]),
        ([], []),
    ]
    exp = experiment(scans * 7)  # Three batches at 24 frames per batch.
    options = dict(mz_range=(100., 101.), normalize=normalize, zero_outside=zero_outside,
                   parallel_workers=workers, lockmass_factors={1: 1.00001})
    reference = sum_spec(exp, backend="python", **options)
    actual = sum_spec(exp, backend="native", **options)
    for result, expected in zip(actual.get_peaks(), reference.get_peaks()):
        np.testing.assert_array_equal(result, expected, strict=True)
    assert actual.getMetaValue("n_summed_spectra") == 35
    for key in ("n_summed_spectra", "normalized", "centroid_frames", "profile_frames"):
        assert actual.getMetaValue(key) == reference.getMetaValue(key)


@requires_native
@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("method, reduction", [
    ("linear", "sum"), ("window", "sum"), ("window", "max"),
    ("window", "bartlett"), ("window", "gaussian"),
])
def test_profile_sampling_sparse_and_dense_targets(workers, method, reduction):
    scans = [
        (100. + np.arange(1025) / 1024, np.arange(1025) % 17),
        ([100.5, 100., 100.5, 101., 100.125], [3., 2., 7., 9., 4.]),
        ([100., 100.125, 100.5], [-2., -5., -4.]),
        ([100.5], [6.]),
        ([], []),
    ]
    targets = [101., 100.5, 99., 100., 100.5, 100.375, 102., 100.625]
    result = compare_alignment(experiment(scans * 10), targets, ppm=1250., parallel_workers=workers,
                               extraction_method=method, window_reduction=reduction,
                               gaussian_sigma_fraction=.35, lockmass_factors={5: 1.00002})
    np.testing.assert_array_equal(result[:, 1], result[:, 4])
    assert not result[:, [2, 6]].any()
    if method == "linear":
        assert result[1, 1] == 7.
    elif reduction == "max":
        assert result[2, 3] == -2.


@requires_native
@pytest.mark.parametrize("match, aggregate", [("nearest", "max"), ("legacy_max", "max"), ("legacy_max", "sum")])
def test_profile_centroid_alignment(match, aggregate):
    exp = experiment([([100., 100.125, 100.25, 100.375, 100.5], [0., 4., 0., 7., 0.])] * 25)
    result = compare_alignment(exp, [100.25, 98.], ppm=1500., distance=1, parallel_workers=2,
                               centroid_match=match, aggregate=aggregate)
    expected = 4. if match == "nearest" else 7. if aggregate == "max" else 11.
    np.testing.assert_array_equal(result, [[expected, 0.]] * 25)


@requires_native
def test_nearest_stored_centroids_keep_target_order_and_tie_breaks():
    scans = [
        (100. + np.arange(1025) / 1024, np.arange(1025) + 1),
        ([100., 100.5, 100.5, 101.], [2., 5., 9., 8.]),
        ([101., 100.], [7., 4.]),
    ]
    exp = experiment(scans)
    result = compare_alignment(exp, [100.5, 100.25, 90., 100.5, 101.], ppm=5000.,
                               centroid_match="nearest", raw_centroid_peaks=lambda n: exp.getSpectrum(n - 1).get_peaks())
    np.testing.assert_array_equal(result, [[513., 257., 0., 513., 1025.],
                                           [5., 2., 0., 5., 8.], [4., 4., 0., 4., 7.]])


@requires_native
def test_unusual_profile_windows_and_nonfinite_samples():
    exp = experiment([
        ([499.99, 500., 500.01], [1., 1e20, -1e20]),
        ([499.99, 500., 500.01, 500.02], [1., 2**-24, 2**-53, 2**-53]),
        ([499.99, np.nan, 500.01], [1., 2., 3.]),
        (np.linspace(499.99, 500.01, 300), np.arange(300.)),
    ])
    compare_alignment(exp, [499.995, 500., 500.01], extraction_method="window", ppm=100,
                      window_reduction="sum", gaussian_sigma_fraction=None)
    exp = experiment([([499.99, 500., 500.01], [np.inf, 2., 3.])])
    compare_alignment(exp, [499.995], extraction_method="linear", ppm=None)
    exp = experiment([([5., 500., 501.], [10., 2., 3.])])
    compare_alignment(exp, [500.0000000000011, 500.00000000000114],
                      extraction_method="window", ppm=990000)


def test_missing_extension_falls_back_in_auto_mode(monkeypatch):
    monkeypatch.delenv("SCMM_SPECTRA_BACKEND", raising=False)
    monkeypatch.setattr(_acceleration, "_spectra", None)
    exp = experiment([([100., 100.5, 101.], [1., 4., 3.])])
    compare_alignment(exp, [100.25, 100.5], backend="auto", extraction_method="linear")
    reference = sum_spec(exp, mz_range=(100., 101.), backend="python")
    actual = sum_spec(exp, mz_range=(100., 101.))
    np.testing.assert_array_equal(actual.get_peaks(), reference.get_peaks())
    with pytest.raises(RuntimeError, match="unavailable"):
        sum_spec(exp, backend="native")
    with pytest.raises(RuntimeError, match="unavailable"):
        align_frame(exp, [100.5], backend="native")


def test_outdated_extension_keeps_package_usable_but_cannot_start_gui_extraction(monkeypatch):
    monkeypatch.setattr(_acceleration, "_spectra", object())
    monkeypatch.delenv("SCMM_SPECTRA_BACKEND", raising=False)
    assert _acceleration.native_kernels() is None
    assert _acceleration.native_kernels("python") is None
    with pytest.raises(RuntimeError, match="setup_scmm.cmd"):
        _acceleration.require_gui_kernels()


def test_backend_environment_and_explicit_override(monkeypatch):
    class CurrentKernels:
        legacy_max = pulse_boundaries = prepare_centroid = centroid_eic = spectrum_mad = object()

        class ScanBatch:
            eic = prepare_sum = add_tile = object()

    kernels = CurrentKernels()
    monkeypatch.setattr(_acceleration, "_spectra", kernels)
    monkeypatch.setenv("SCMM_SPECTRA_BACKEND", "Python")
    assert _acceleration.native_kernels() is None
    assert _acceleration.native_kernels("native") is kernels
    monkeypatch.setenv("SCMM_SPECTRA_BACKEND", "NATIVE")
    assert _acceleration.native_kernels() is kernels
    assert _acceleration.native_kernels("python") is None
    monkeypatch.setenv("SCMM_SPECTRA_BACKEND", "invalid")
    with pytest.raises(ValueError, match="backend"):
        _acceleration.native_kernels()
