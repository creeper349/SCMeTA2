"""One-to-one centroid matching, conservation, and optional 21-file audit."""
from dataclasses import replace
from hashlib import sha256
from itertools import permutations
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from scMM.file.cell_spectrum import CellSpectrum, read_cell_spectrum
from scMM.file.compare_spectra import align_spectra


def _spectrum(scan, mz, intensity=None):
    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity if intensity is not None else np.arange(len(mz)) + scan, dtype=np.float64)
    background = np.full_like(mz, 2.)
    return CellSpectrum("demo.raw", scan - 1, scan, 0., mz, intensity, background,
                        np.maximum(intensity - background, 0.), (101,), "test", 10.)


def _assert_preserved(rows, result, subtract, ppm=10.):
    axis, intensity, observed = result
    assert all(a.dtype == np.float64 for a in result)
    assert axis.ndim == 1 and np.all(np.diff(axis) >= 0)
    assert observed.shape == intensity.shape == (len(rows), len(axis))
    assert (intensity[np.isnan(observed)] == 0.).all()
    assert np.isfinite(observed).sum() == sum(len(s.mz) for s in rows)
    lo, hi = np.nanmin(observed, axis=0), np.nanmax(observed, axis=0)
    assert np.all(hi <= lo + lo * (ppm * 1e-6))
    np.testing.assert_allclose(axis, np.nanmean(observed, axis=0), rtol=1e-14)
    for i, row in enumerate(rows):
        present = np.isfinite(observed[i])
        expected = row.corrected if subtract else row.intensity
        assert sorted(zip(row.mz, expected)) == sorted(zip(observed[i, present], intensity[i, present]))


def test_union_preserves_original_peaks_and_zeros_without_mutation():
    rows = [_spectrum(1, [300., 100.], [0., 3.5]), _spectrum(2, [100.0004, 200.], [1., 8.])]
    for row in rows:
        for field in (row.mz, row.intensity, row.background, row.corrected):
            field.setflags(write=False)
    raw = align_spectra(rows)
    corrected = align_spectra(rows, subtract=True)
    np.testing.assert_allclose(raw[0], [100.0002, 200., 300.], rtol=1e-15)
    np.testing.assert_array_equal(raw[1], [[3.5, 0., 0.], [1., 8., 0.]])
    np.testing.assert_array_equal(raw[2], [[100., np.nan, 300.], [100.0004, 200., np.nan]])
    np.testing.assert_array_equal(corrected[1], [[1.5, 0., 0.], [0., 6., 0.]])
    for k in (0, 2):
        np.testing.assert_array_equal(raw[k], corrected[k])
    _assert_preserved(rows, raw, False)
    _assert_preserved(rows, corrected, True)


def test_nearest_pair_wins_and_shared_candidate_is_consumed_once():
    rows = [_spectrum(1, [100., 100.0008], [7., 12.]), _spectrum(2, [100.0007], [45.])]
    result = align_spectra(rows)
    np.testing.assert_array_equal(result[2], [[100., 100.0008], [np.nan, 100.0007]])
    np.testing.assert_array_equal(result[1], [[7., 12.], [0., 45.]])
    _assert_preserved(rows, result, False)


def test_chain_cannot_extend_past_tolerance_even_within_running_center():
    rows = [_spectrum(1, [100.]), _spectrum(2, [100.0008]), _spectrum(3, [100.0012])]
    result = align_spectra(rows)
    np.testing.assert_array_equal(result[2], [[100., np.nan], [np.nan, 100.0008], [np.nan, 100.0012]])
    _assert_preserved(rows, result, False)


def test_closed_boundary_and_repeated_exact_masses():
    a = _spectrum(1, [100.])
    b = _spectrum(2, [100.001])
    assert len(align_spectra([a, b])[0]) == 1
    assert len(align_spectra([a, _spectrum(2, [np.nextafter(100.001, np.inf)])])[0]) == 2
    rows = [_spectrum(1, [100., 100., 100.]), _spectrum(2, [100., 100., 100.0001])]
    result = align_spectra(rows, ppm=0)
    assert len(result[0]) == 4
    _assert_preserved(rows, result, False, ppm=0)


def test_row_order_independent_in_dense_ambiguous_regions():
    rng = np.random.default_rng(481)
    rows = [_spectrum(i, 500. + rng.integers(0, 60, 35) * 0.0004, rng.random(35)) for i in range(4)]
    reference = align_spectra(rows)
    _assert_preserved(rows, reference, False)
    for p in permutations(range(len(rows))):
        axis, height, observed = align_spectra([rows[k] for k in p])
        np.testing.assert_array_equal(axis, reference[0])
        np.testing.assert_array_equal(height, reference[1][list(p)])
        np.testing.assert_array_equal(observed, reference[2][list(p)])


def test_empty_arrays_and_singletons_are_supported_without_fake_peaks():
    empty = _spectrum(1, [])
    axis, height, observed = align_spectra([empty, empty])
    assert axis.shape == (0,) and height.shape == observed.shape == (2, 0)
    rows = [empty, _spectrum(2, [100.])]
    _assert_preserved(rows, align_spectra(rows), False)


@pytest.mark.parametrize("ppm", [np.nan, np.inf, -0.01])
def test_invalid_tolerance(ppm):
    with pytest.raises(ValueError, match="ppm"):
        align_spectra([_spectrum(1, [100.]), _spectrum(2, [100.])], ppm=ppm)


@pytest.mark.parametrize("change", [{"corrected": None}, {"background": None},
                                     {"background": np.array([np.nan])}, {"background": np.array([])}])
def test_subtraction_requires_background_everywhere(change):
    rows = [_spectrum(1, [100.]), replace(_spectrum(2, [100.]), **change)]
    with pytest.raises(ValueError, match="背景"):
        align_spectra(rows, subtract=True)
    _assert_preserved(rows, align_spectra(rows), False)


def test_invalid_spectrum_is_rejected():
    good = _spectrum(1, [100.])
    for rows in ([], [good], [good, _spectrum(2, [0.])], [good, _spectrum(2, [np.nan])],
                 [good, replace(good, intensity=np.ones(2))], [good, _spectrum(2, [100.], [np.inf])]):
        with pytest.raises(ValueError):
            align_spectra(rows)


@pytest.mark.skipif(not os.getenv("SCMETA_TEST_H5AD21"), reason="requires the local 21-RAW dataset")
def test_real_21_file_alignment():
    """Set SCMETA_TEST_H5AD21 to the original H5AD. Use pytest -s for timings."""
    import anndata as ad

    path = Path(os.environ["SCMETA_TEST_H5AD21"])
    digest = sha256(path.read_bytes()).hexdigest()
    data = ad.read_h5ad(path)
    positions = [np.flatnonzero(data.obs["source_file"] == f"{i}.raw")[0] for i in range(1, 22)]
    start = perf_counter()
    records = [read_cell_spectrum(data, pos) for pos in positions]
    print(f"21 RAW, one cell each, read_ms={(perf_counter() - start) * 1000:.2f}")
    for n in (2, 4, 8, 21):
        rows = records[:n]
        raw = align_spectra(rows)
        for subtract in (False, True):
            result = align_spectra(rows, subtract=subtract)
            _assert_preserved(rows, result, subtract)
            for k in (0, 2):
                np.testing.assert_array_equal(raw[k], result[k])
            reverse = align_spectra(rows[::-1], subtract=subtract)
            np.testing.assert_array_equal(reverse[0], result[0])
            for k in (1, 2):
                np.testing.assert_array_equal(reverse[k][::-1], result[k])
            times = []
            for _ in range(31):
                start = perf_counter()
                align_spectra(rows, subtract=subtract)
                times.append((perf_counter() - start) * 1000)
            mask = np.isfinite(result[2])
            print(f"{n=} {subtract=} peaks={mask.sum()} columns={len(result[0])} "
                  f"shared={(mask.sum(axis=0) >= 2).sum()} common={mask.all(axis=0).sum()} "
                  f"median_ms={np.median(times):.3f} p95_ms={np.percentile(times, 95):.3f}")
    assert digest == sha256(path.read_bytes()).hexdigest()
