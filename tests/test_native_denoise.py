"""Parity and fallback checks for the optional C/AVX2 denoiser."""
import numpy as np
import pandas as pd
import pytest

from scMM.util import _denoise_fast as fast
from scMM.util import peak


def example(cols):
    rng = np.random.default_rng(20261223)
    x = rng.lognormal(size=(145, cols)).astype("f4")
    x[rng.random(x.shape) > np.linspace(.04, .99, cols)] = 0.0
    x[3:5] = 55.0  # two identical maxima
    mask = np.arange(len(x)) % 12 < 5
    windows = dict(window_ranges=[(0, 4), (12, 16), (48, 52), (144, 144)],
                   cell_mask=mask, reference_noise_floor=1.)
    return pd.DataFrame(x), windows


def parity(monkeypatch, data, windows, engine, *, diagnostics=True, switch="1", **options):
    kwargs = dict(return_full_baseline=diagnostics, return_feature_diagnostics=diagnostics,
                  reference_indices=(0,), show_progress=False, **options)
    before = data.values.tobytes()
    monkeypatch.setenv("SCMM_V12", "0")
    reference = peak.denoise_cell_features(data, windows, **kwargs)
    fast.status(reset=True)
    monkeypatch.setenv("SCMM_V12", switch)
    monkeypatch.setenv("SCMETA_DENOISE", engine)
    actual = peak.denoise_cell_features(data, windows, **kwargs)
    assert actual.keys() == reference.keys()
    for key, expected in reference.items():
        if expected is None:
            assert actual[key] is None
            continue
        assert actual[key].shape == expected.shape
        assert actual[key].dtype == expected.dtype
        assert actual[key].tobytes() == expected.tobytes(), key
    assert data.values.tobytes() == before
    return actual


@pytest.mark.skipif(fast._lib is None, reason="requires local Windows x64 DLL")
@pytest.mark.parametrize("mode", ["c", "asm"])
@pytest.mark.parametrize("diagnostics", [True, False])
@pytest.mark.parametrize("cols,width", [(4, 3), (135, 7), (256, 51), (259, 63), (257, 71)])
def test_sparse_and_dense_in_one_matrix(monkeypatch, mode, diagnostics, cols, width):
    data, windows = example(cols)
    parity(monkeypatch, data, windows, mode, diagnostics=diagnostics, baseline_window=width,
           noise_window=50, parallel_workers=2, feature_block_size=256)
    counts = fast.status()
    assert counts["native_blocks"] == (cols + 255) // 256
    assert counts["fallback_blocks"] == 0
    assert bool(counts["asm_blocks"]) == (mode == "asm" and counts["avx2"])


@pytest.mark.parametrize("why", ["dll", "overlap", "reversed_order", "negative",
                                 "large", "signed_zero", "even", "double", "switch",
                                 "global", "options", "short", "noise_width"])
def test_clean_fallback(monkeypatch, why):
    data, windows = example(16)
    options = {}
    if why == "dll":
        monkeypatch.setattr(fast, "_lib", None)
    elif why == "overlap":
        windows["window_ranges"] = [(0, 4), (4, 7)]
    elif why == "reversed_order":
        windows["window_ranges"].reverse()
    elif why in ("negative", "large", "signed_zero"):
        data.iat[142, 9] = np.float32({"negative": -5., "large": 2.**63, "signed_zero": -0.}[why])
    elif why == "even":
        options["baseline_window"] = 50
    elif why == "double":
        options["dtype"] = np.float64
    elif why == "short":
        options["baseline_window"] = 147
    elif why == "noise_width":
        options["noise_window"] = 256
    elif why == "options":
        options["mode"] = "reflect"

    def reject(*args):
        pytest.fail("Unsupported data reached the native measurement kernel")

    monkeypatch.setattr(fast._Plan, "measure", reject)
    parity(monkeypatch, data, windows, "off" if why == "switch" else "asm",
           switch="0" if why == "global" else "1", **options)
    counts = fast.status()
    assert counts["fallback_blocks"] == 1
    assert not counts["native_blocks"]
    if why in ("switch", "global"):
        assert counts["fallback_reasons"] == {"disabled": 1}

@pytest.mark.skipif(fast._lib is None, reason="requires local Windows x64 DLL")
def test_mixed_blocks_preserve_invalid_eics(monkeypatch):
    data, windows = example(12)
    data.iloc[12:17, 7] = np.nan
    data.iat[30, 11] = -1.
    measured = parity(monkeypatch, data, windows, "asm", feature_block_size=4, parallel_workers=2)
    counts = fast.status()
    assert counts["native_blocks"] == 1
    assert counts["fallback_reasons"] == {"unsupported_values": 2}
    assert measured["feature_apex_frames"][1, 7] == -1
    quantified = peak.quantify_cell_features(data, windows, measured, max_zero_fraction=1.)
    np.testing.assert_array_equal(quantified["eic_valid"][:, 7], [1, 0, 1, 1])
    evaluated = quantified["cell_df"].iloc[[0, 2, 3], 7]
    assert quantified["zero_fraction"].iloc[7] == (evaluated == 0).mean()


@pytest.mark.parametrize("all_cells", [True, False])
def test_no_events_or_no_background(monkeypatch, all_cells):
    data, windows = example(8)
    windows["cell_mask"][:] = all_cells
    windows["window_ranges"] = [(0, len(data) - 1)] if all_cells else []
    windows["noise_exclusion_mask"] = windows["cell_mask"].copy()
    parity(monkeypatch, data, windows, "asm", noise_window=255)


@pytest.mark.parametrize("reference_mode", ["union", "intersection"])
def test_reference_windows_and_final_quantification(monkeypatch, reference_mode):
    data, _ = example(8)
    data.iloc[:, :2] = 0.
    data.iloc[10:12, 0] = 8.
    data.iloc[40:42, :2] = 20.
    data.iloc[90:94, 1] = 30.
    data.columns = np.arange(100., 108.)
    arguments = dict(reference_mode=reference_mode, reference_noise_floor=1.5, show_progress=False,
                     rt_seconds=np.arange(len(data)) * .2)
    monkeypatch.setenv("SCMM_V12", "0")
    old = peak.find_cell_peaks(data, [100., 101.], **arguments)
    monkeypatch.setenv("SCMM_V12", "1")
    monkeypatch.delenv("SCMETA_DENOISE", raising=False)
    fast.status(reset=True)
    new = peak.find_cell_peaks(data, [100., 101.], **arguments)
    if fast.status()["available"]:
        assert fast.status()["native_blocks"] == 2  # reference and feature EICs
    assert len(new["cell_df"]) == (3 if reference_mode == "union" else 1)
    pd.testing.assert_frame_equal(new["cell_df"], old["cell_df"], check_exact=True)
    for key in ("reference_confirmed", "reference_peak_snr", "reference_apex_frames",
                "reference_peak_fwhm_s", "feature_snr", "zero_fraction"):
        np.testing.assert_array_equal(new[key], old[key], strict=True)
