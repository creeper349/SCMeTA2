"""Feature intensities and detection thresholds for multi-frame cell windows."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scMM.util import _denoise_fast as fast
from scMM.util import peak


def example():
    data = pd.DataFrame(np.full((41, 5), 2., np.float32), columns=np.arange(200., 205.))
    data.iloc[7] = [32., 9., 7., 2., 6.]
    data.iloc[19:22] = [[14., 42., 0., 1., 3.], [22., 12., 20., 2., 3.], [18., 8., 82., 0., 3.]]
    windows = dict(window_ranges=[(7, 7), (19, 21)], peak_frames=np.array([7, 20]),
                   cell_mask=np.isin(data.index, [7, 19, 20, 21]), reference_noise_floor=1.)
    return data, windows


def measure(data, windows, mode, backend="python"):
    return peak.denoise_cell_features(
        data, windows, feature_aggregation=mode, backend=backend, reference_indices=[0, 4],
        baseline_window=9, noise_window=11, feature_block_size=4, parallel_workers=2,
        return_feature_diagnostics=True, show_progress=False)


def test_positive_sum_keeps_apex_snr_and_reference_uses_selected_frame():
    data, windows = example()
    apex = measure(data, windows, "max")
    total = measure(data, windows, "sum")
    reference = measure(data, windows, "reference")
    np.testing.assert_array_equal(apex["intensity"][1], [20., 40., 80., 0., 1.])
    np.testing.assert_array_equal(total["intensity"][1], [48., 56., 98., 0., 3.])
    np.testing.assert_array_equal(reference["intensity"][1], [20., 10., 18., 0., 1.])
    for key in ("snr", "feature_apex_frames"):
        np.testing.assert_array_equal(total[key], apex[key])
    for other in (total, reference):
        np.testing.assert_array_equal(other["intensity"][0], apex["intensity"][0])
        np.testing.assert_array_equal(other["feature_enrichment"], apex["feature_enrichment"])
    result = peak.quantify_cell_features(data, windows, total, 2., 1., feature_enrichment_min=-1.)
    assert result["cell_df"].iloc[1, 4] == 0.
    windows["quantification_frames"] = np.array([7, 19])
    selected = measure(data, windows, "reference")
    np.testing.assert_array_equal(selected["intensity"][1], [12., 40., 0., 0., 1.])
    np.testing.assert_array_equal(selected["feature_apex_frames"][1], [19]*5)
    assert selected["snr"][1, 0] == 12.


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_missing_feature_on_reference_frame_and_missing_entire_window(backend):
    data, windows = example()
    data.iloc[20, 1] = np.nan
    data.iloc[19:22, 2] = np.nan
    total = measure(data, windows, "sum", backend)
    reference = measure(data, windows, "reference", backend)
    assert total["intensity"][1, 1] == 46.
    for key in ("intensity", "snr"):
        assert np.isnan(total[key][1, 2])
        assert np.isnan(reference[key][1, 1:3]).all()
    assert reference["feature_apex_frames"][1, 1] == -1
    result = peak.quantify_cell_features(data, windows, reference, 0., 1., feature_enrichment_min=-1.)
    np.testing.assert_array_equal(result["eic_valid"][1], [1, 0, 0, 1, 1])


@pytest.mark.parametrize("mode", ["max", "sum", "reference"])
def test_empty_event_grid(mode):
    data, windows = example()
    windows.update(window_ranges=[], cell_mask=np.zeros(len(data), bool))
    windows.pop("peak_frames")
    for backend in ("python", "auto"):
        result = measure(data, windows, mode, backend)
        assert result["intensity"].shape == result["snr"].shape == (0, data.shape[1])


@pytest.mark.skipif(fast._lib is None, reason="requires the Windows denoising library")
@pytest.mark.parametrize("mode", ["max", "sum", "reference"])
@pytest.mark.parametrize("kernel", ["c", "asm"])
def test_native_matches_python(monkeypatch, mode, kernel):
    data, windows = example()
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.lognormal(3, 5, size=(len(data), 13)).astype("f4"))
    windows["quantification_frames"] = np.array([7, 21])
    expected = measure(data, windows, mode)
    monkeypatch.setenv("SCMM_V12", "1")
    monkeypatch.setenv("SCMETA_DENOISE", kernel)
    if hasattr(fast._lib, "sum_positive_windows"):
        monkeypatch.setattr(peak, "_sum_positive_windows", lambda *a: pytest.fail("unexpected NumPy fallback"))
    fast.status(reset=True)
    actual = measure(data, windows, mode, "auto")
    assert fast.status()["native_blocks"] == 4
    for key in ("intensity", "snr", "feature_apex_frames", "feature_enrichment", "feature_noise"):
        np.testing.assert_array_equal(actual[key], expected[key], strict=True)


@pytest.mark.skipif(fast._lib is None, reason="requires the Windows denoising library")
def test_legacy_library_still_supports_sum(monkeypatch):
    data, windows = example()
    legacy = SimpleNamespace(subtract_baseline=fast._lib.subtract_baseline,
                             measure_windows=fast._lib.measure_windows)
    monkeypatch.setattr(fast, "_lib", legacy)
    total = measure(data, windows, "sum", "native")
    np.testing.assert_array_equal(total["intensity"][1], [48., 56., 98., 0., 3.])


@pytest.mark.parametrize("mode", ["max", "sum", "reference"])
@pytest.mark.parametrize("events", [0, 1])
def test_empty_or_single_frame_h5ad(tmp_path, mode, events):
    from scMM.file.data import CyESIData

    frame = pd.DataFrame(np.zeros((31, 2), np.float32), columns=[100., 200.])
    if events:
        frame.iloc[15] = [80., 40.]
    meta = pd.DataFrame({"frame_id": np.arange(len(frame)), "rt": np.arange(len(frame), dtype=float)})
    data = CyESIData._from_aligned_frames(
        frame, meta, reference_mz=[100.], reference_mode="union", source_file="A.mzML",
        file_meta={}, dtype=np.float32, feature_aggregation=mode, baseline_window=9,
        noise_window=7, show_progress=False)
    restored = CyESIData.read(data.save(tmp_path / "events.h5ad"))
    assert restored.n_obs == events
    if events:
        np.testing.assert_array_equal(restored.X, [[80., 40.]])
        assert restored.obs.cell_window_frames.tolist() == [1]
