import numpy as np
import pytest

from scMM.file import _acceleration
from test_spectrum_acceleration import compare_alignment, experiment, requires_native


def stored_alignment(scans, targets, ppm, workers=1):
    exp = experiment([([100., 101.], [1., 0.])] * len(scans))
    scans = [(np.asarray(masses, dtype=float), np.asarray(signal, dtype=np.float32))
             for masses, signal in scans]
    return compare_alignment(
        exp, targets, ppm=ppm, centroid_match="legacy_max", aggregate="max",
        raw_centroid_peaks=lambda number: scans[number-1], parallel_workers=workers,
    )


@requires_native
@pytest.mark.parametrize("workers", [1, 3])
def test_legacy_max_uses_native_ppm_assignment(monkeypatch, workers):
    kernels = _acceleration.native_kernels("native")
    original = kernels.legacy_max
    calls = []

    def track(*args):
        calls.append(len(args[0]))
        return original(*args)

    monkeypatch.setattr(kernels, "legacy_max", track)
    scans = [
        # 150 is equidistant in ppm. 175 is nearer to 300 in ppm, despite a larger Da gap.
        ([150.], [7.]),
        ([175.], [8.]),
        ([450., 100., 50., 300., 95., 100., 150.], [9., 7., 13., 5., 8., 21., 10.]),
        ([np.nextafter(50., 0.), np.nextafter(450., np.inf)], [11., 13.]),
    ] * 15
    actual = stored_alignment(scans, [300., 100.], 500000., workers)
    np.testing.assert_array_equal(actual, [[0., 7.], [8., 0.], [9., 21.], [0., 0.]] * 15)
    assert len(calls) == len(scans)


@requires_native
def test_legacy_max_zero_tolerance_duplicate_targets_and_nonfinite_peaks():
    actual = stored_alignment([
        ([100., 100., 200., 300.], [4., 7., -3., -10.]),
        ([200., np.nan, 200., 100., 300., np.inf], [5., 40., np.nan, 3., np.inf, 9.]),
        ([np.nextafter(100., np.inf), 199., 300.01], [9., 11., 13.]),
        ([], []),
    ], [200., 100., 100., 300.], 0.)
    np.testing.assert_array_equal(actual, [[0., 7., 0., 0.], [np.nan, 3., 0., np.inf],
                                           [0., 0., 0., 0.], [0., 0., 0., 0.]])


@requires_native
def test_legacy_max_randomized_sparse_and_dense_unsorted_centroids():
    rng = np.random.default_rng(42)
    targets = rng.uniform(100., 110., 1301)
    scans = []
    for n in (1, 3, 10, 65, 257, 2048):
        masses = rng.choice(targets, size=2*n) * (1. + rng.normal(size=2*n) * 1e-5)
        signals = rng.normal(size=2*n).astype(np.float32)
        scans.extend([(masses[::2], signals[::2]), (np.sort(masses), signals)])
    stored_alignment(scans, targets, 12.)
