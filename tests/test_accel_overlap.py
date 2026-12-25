import numpy as np
import pyopenms as oms
import pytest

from scMM.file import _acceleration
from scMM.file.eic_overlap import OverlapPlan
from scMM.file.profile import orbitrap_fwhm_at_mz


R, M = 17500., 760.5851
F = orbitrap_fwhm_at_mz(M, R)
MASSES = M + F * np.array([0., .8, 11., 11.8, 12.6, 25.])
# Two components, a triplet with one interfering ion, and an isolated calibrant.
TARGETS = MASSES[[3, 0, 2, 1, 1, 5]]


def _run(backend, dtype, settings):
    x = M + F * np.arange(-5., 30., .125)
    offsets = (x[:, None] - MASSES) / orbitrap_fwhm_at_mz(MASSES, R)
    peaks = np.exp(-4 * np.log(2) * offsets**2)
    y = (5 + peaks @ [100., 30., 50., 70., 30., 1000.]).astype(dtype)
    spec = oms.MSSpectrum()
    spec.setMSLevel(1)
    spec.set_peaks((x, y))
    samples = [(i, spec, False) for i in range(12)]
    plan = OverlapPlan(TARGETS, MASSES[4:5], R, 2., samples, settings, backend)
    bad = y.copy()
    bad[np.searchsorted(x, M)] = np.nan
    frames = [
        (x, y), (x, y), (x, (10 + peaks[:, 1]*30 - peaks[:, 0]).astype(dtype)),
        (x, (10 + peaks[:, 0]*30 - peaks[:, 1]).astype(dtype)),
        (x[::2], y[::2]), (x, bad), (x, np.zeros_like(y)),
        (M + F*np.array([-2., -1., 1.5, 2.]), np.array([15., 0., 0., 10.], dtype=dtype)),
        (MASSES[:2], np.zeros(2, dtype=dtype)), (MASSES[:2], y[:2]), (None, None),
    ]
    out = np.full((len(frames), len(TARGETS)), -1.)
    for i in reversed(range(len(frames))):
        plan.apply(i, *frames[i], out[i])
    return out, plan.diagnostics()


@pytest.mark.parametrize("dtype, settings", [
    (np.float32, {}),
    (np.float64, dict(overlap_baseline="none", overlap_center_offset_ppm=-3.)),
    (np.float32, dict(overlap_baseline="linear", overlap_width_factor=.97,
                      overlap_peak_shape="empirical", overlap_fit_window_fwhm=1.5)),
    (np.float64, dict(overlap_condition_limit=1., overlap_area_percentile=75.)),
])
def test_native_overlap_preserves_heights_and_diagnostics(dtype, settings):
    pytest.importorskip("scMM.file._spectra")
    expected, info = _run("python", dtype, settings)
    actual, diagnostics = _run("native", dtype, settings)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_equal(diagnostics, info)
    if settings.get("overlap_peak_shape") == "empirical":
        assert diagnostics["template"] == "empirical"


def test_auto_overlap_without_extension(monkeypatch):
    monkeypatch.setattr(_acceleration, "_spectra", None)
    monkeypatch.delenv("SCMM_SPECTRA_BACKEND", raising=False)
    np.testing.assert_equal(_run("auto", np.float32, {}), _run("python", np.float32, {}))
