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


def parity(monkeypatch, data, windows, mode, **options):
    kwargs = dict(return_full_baseline=True, return_feature_diagnostics=True,
                  reference_indices=(0,), show_progress=False, **options)
    before = data.values.tobytes()
    monkeypatch.setenv("SCMETA_DENOISE", "off")
    reference = peak.denoise_cell_features(data, windows, **kwargs)
    monkeypatch.setenv("SCMETA_DENOISE", mode)
    actual = peak.denoise_cell_features(data, windows, **kwargs)
    assert actual.keys() == reference.keys()
    for key, expected in reference.items():
        assert actual[key].shape == expected.shape
        assert actual[key].dtype == expected.dtype
        assert actual[key].tobytes() == expected.tobytes(), key
    assert data.values.tobytes() == before


@pytest.mark.skipif(fast._lib is None, reason="requires local Windows x64 DLL")
@pytest.mark.parametrize("mode", ["c", "asm"])
@pytest.mark.parametrize("cols,width", [(4, 3), (135, 7), (256, 51), (259, 63), (257, 71)])
def test_sparse_and_dense_in_one_matrix(monkeypatch, mode, cols, width):
    data, windows = example(cols)
    calls = []
    original = fast._Plan.measure

    def record(plan, *args):
        result = original(plan, *args)
        assert result is not None
        calls.append(plan.use_asm)
        return result

    monkeypatch.setattr(fast._Plan, "measure", record)
    parity(monkeypatch, data, windows, mode, baseline_window=width,
           noise_window=50, parallel_workers=2, feature_block_size=256)
    assert calls == [mode == "asm"] * ((cols+255)//256)


@pytest.mark.parametrize("why", ["dll", "overlap", "reversed_order", "negative",
                                 "large", "signed_zero", "even", "double", "switch"])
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

    def reject(*args):
        pytest.fail("Unsupported data reached the native measurement kernel")

    monkeypatch.setattr(fast._Plan, "measure", reject)
    parity(monkeypatch, data, windows, "off" if why == "switch" else "asm", **options)

