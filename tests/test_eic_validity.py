from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyopenms as oms
import pytest

from scMM.analysis.raw_preview import cell_detection_preview, chromatogram_preview
from scMM.file import data as data_module
from scMM.file.data import CyESIData
from scMM.file.profile import orbitrap_fwhm_at_mz
from scMM.overlap_settings import FIT_DEFAULTS
from scMM.processing_graph import OVERLAP_DEFAULTS
from scMM.util.peak import background_pulse_heights, detect_cell_windows, find_cell_peaks
from scMM.webapp import _preview_workflow_eic


OPTIONS = dict(baseline_window=9, noise_window=11, cell_signal_threshold=3.,
               feature_snr_threshold=3., show_progress=False)


def traces():
    signal = np.zeros((47, 3), dtype=np.float32)
    for i in [8, 20, 32]:
        signal[i - 1:i + 2, 0] = [10., 20., 10.]
    signal[7:10, 1] = [np.nan, 40., 15.]
    signal[19:22, 1] = np.nan
    signal[4, 1] = np.nan
    signal[5, 1] = 2.
    signal[:, 2] = np.nan
    return pd.DataFrame(signal, columns=[200., 201., 202.])


@pytest.mark.parametrize("workers", [1, 2])
def test_missing_frames_do_not_poison_other_windows_or_count_as_zero(workers):
    frame = traces()
    result = find_cell_peaks(frame, 200., **OPTIONS, feature_block_size=2, parallel_workers=workers,
                             max_zero_fraction=.5, return_feature_diagnostics=True, return_full_baseline=True)
    np.testing.assert_array_equal(result["cell_df"], [[20., 40.], [20., 0.], [20., 0.]])
    np.testing.assert_array_equal(result["eic_valid"], [[1, 1], [1, 0], [1, 1]])
    np.testing.assert_allclose(result["zero_fraction"], [0., .5, np.nan])
    np.testing.assert_array_equal(result["feature_apex_frames"][:, 1], [8, -1, 31])
    assert np.isfinite(result["feature_snr"]).all()
    assert np.isfinite(result["feature_noise"]).all()
    np.testing.assert_allclose(result["feature_noise"][8, 1], np.std([0., 2., 0., 0., 0., 0., 0.]))
    assert result["feature_noise"][32, 1] > 0
    filtered = find_cell_peaks(frame, 200., **OPTIONS, max_zero_fraction=.49)
    assert filtered["cell_df"].columns.tolist() == [200.]
    ordinary = find_cell_peaks(frame.fillna(0.), 200., **OPTIONS)
    assert "eic_valid" not in ordinary
    np.testing.assert_allclose(ordinary["zero_fraction"], [0., 2 / 3, 1.])


def test_reference_windows_and_blank_ignore_unresolved_signals():
    frame = traces()
    union = detect_cell_windows(frame, [200., 201.], baseline_window=9, noise_window=11)
    np.testing.assert_array_equal(union["reference_confirmed"], [True] * 3)
    np.testing.assert_array_equal(union["peak_frames"], [8, 20, 32])
    assert np.isfinite(union["reference_ratio"]).all()
    both = detect_cell_windows(frame, [200., 201.], reference_mode="intersection",
                               baseline_window=9, noise_window=11)
    assert both["window_ranges"] == [(8, 9)]
    empty = detect_cell_windows(frame, [202.], baseline_window=9)
    assert empty["window_ranges"] == []
    heights = background_pulse_heights(frame.to_numpy(), 9)
    np.testing.assert_allclose(heights[1], [2., 40.])
    assert not heights[2].size
    obj = CyESIData._from_aligned_frames(
        frame, pd.DataFrame({"frame_id": np.arange(len(frame)) + 100}),
        reference_mz=[200., 201.], reference_mode="union", source_file="a.mzML",
        dtype=np.float32, file_meta={}, **OPTIONS,
    )
    assert np.isnan(obj.obs["reference_peak_frame_id_201"].iloc[1])
    assert obj.obs["reference_peak_frame_id_200"].iloc[1] == 120


@pytest.mark.parametrize("mode", ["single", "shared", "independent"])
def test_validity_survives_batch_and_h5ad(tmp_path, monkeypatch, mode):
    paths = [tmp_path / f"{name}.mzML" for name in ("one", "two")]
    for path in paths:
        path.touch()
    inputs = {str(paths[0]): traces(), str(paths[1]): traces().fillna(0.)}
    settings = dict(overlap_deconvolution=True, overlap_distance_fwhm=1.75, overlap_interference_mz="201.01")
    fit = dict(overlap_baseline="linear", overlap_condition_limit=18., overlap_calibration_frames=7)

    def align(path, masses, ppm, **kwargs):
        assert all(kwargs[key] == value for key, value in settings.items())
        assert {k: kwargs[k] for k in FIT_DEFAULTS} == {**FIT_DEFAULTS, **fit}
        frame = inputs[path]
        np.testing.assert_allclose(frame.columns, masses)
        return frame, pd.DataFrame({"rt": np.arange(len(frame), dtype=float)})

    monkeypatch.setattr(data_module, "load_single_file", lambda path, **kwargs: (str(path), {}))
    monkeypatch.setattr(data_module, "align_frame", align)
    options = dict(reference_mz=200., mass_axis=(np.array([200., 201., 202.]), None),
                   log_memory=False, max_zero_fraction=1., overlap_settings=fit, **OPTIONS, **settings)
    if mode == "single":
        data = CyESIData.load_from_file(paths[0], **options)
    elif mode == "shared":
        data = CyESIData.load_from_filelist(paths, **options)
    else:
        data = CyESIData.load_from_filelist_independent(paths, **options)
    data = CyESIData.read(data.save(tmp_path / "out.h5ad"))
    assert data.layers["eic_valid"].dtype == np.uint8
    assert np.isfinite(data.X).all() and np.isfinite(data.layers["feature_snr"]).all()
    expected = {**settings, **FIT_DEFAULTS, **fit}
    assert {k: data.uns["processing"][k] for k in OVERLAP_DEFAULTS} == expected
    st = SimpleNamespace(session_state=dict(input_path="out.h5ad", preview_path=str(paths[0])))
    restored, _ = _preview_workflow_eic(st, data)
    assert {k: restored[k] for k in OVERLAP_DEFAULTS} == expected
    assert all(type(restored[k]) is type(v) for k, v in expected.items())
    np.testing.assert_array_equal(data.layers["eic_valid"][:3, 1], [1, 0, 1])
    np.testing.assert_allclose(data.var["zero_fraction"].iloc[1], .5 if mode == "single" else .6)
    _, rates = data.label_features_by_detection(.5, source_file="one.mzML")
    assert rates[1] == .5
    if mode != "single":
        np.testing.assert_array_equal(data.layers["eic_valid"][:, 2], [0, 0, 0, 1, 1, 1])
        assert np.isnan(rates[2])


@pytest.fixture
def profile_file(tmp_path):
    masses = np.array([200., 200.008, 201.])
    widths = orbitrap_fwhm_at_mz(masses, 17500.)
    x = np.arange(199.94, 201.061, .001)
    templates = np.exp(-4 * np.log(2) * ((x[:, None] - masses) / widths) ** 2)
    exp = oms.MSExperiment()
    for frame in range(32):
        scan = oms.MSSpectrum()
        scan.setType(oms.SpectrumSettings.SpectrumType.PROFILE)
        scan.setMSLevel(1)
        scan.setRT(float(frame))
        y = templates @ [80., 25., 100.] if frame in (8, 24) else np.zeros_like(x)
        keep = x > 200.8 if frame == 24 else slice(None)
        scan.set_peaks((x[keep], y[keep]))
        exp.addSpectrum(scan)
    path = tmp_path / "overlap.mzML"
    oms.MzMLFile().store(str(path), exp)
    return path, masses


def test_profile_file_joint_fit_and_missing_scan(tmp_path, profile_file):
    path, masses = profile_file
    obj = CyESIData.load_from_file(path, reference_mz=201., mass_axis=(masses, None),
                                   resolution=17500., overlap_deconvolution=True,
                                   max_zero_fraction=0., log_memory=False, **OPTIONS)
    loaded = CyESIData.read(obj.save(tmp_path / "joint.h5ad"))
    np.testing.assert_allclose(loaded.X, [[80., 25., 100.], [0., 0., 100.]], atol=.05)
    np.testing.assert_array_equal(loaded.layers["eic_valid"], [[1, 1, 1], [0, 0, 1]])
    np.testing.assert_array_equal(loaded.var.zero_fraction, [0., 0., 0.])
    assert loaded.uns["eic_overlap"]["eic"]["0"]["n_groups"] == 1


def test_overlap_settings_apply_to_cell_and_chromatogram_previews(profile_file):
    path, masses = profile_file
    options = dict(resolution=17500., mass_axis=(masses, None), log_memory=False,
                   baseline_window=9, noise_window=11)
    fit = dict(overlap_peak_shape="gaussian", overlap_baseline="linear", overlap_fit_window_fwhm=2.,
               overlap_condition_limit=18., overlap_audit_ppm=2., overlap_calibration_frames=6)
    settings = {**OVERLAP_DEFAULTS, "overlap_deconvolution": True, **fit}
    _, cells = cell_detection_preview(path, 201., **options, **settings)
    assert cells.uns["eic_overlap"]["eic"]["0"]["settings"] == {**FIT_DEFAULTS, **fit}
    st = SimpleNamespace(session_state={})
    restored, frames = _preview_workflow_eic(st, cells)
    signals, _ = chromatogram_preview(path, masses, resolution=frames["resolution"], eic_settings=restored)
    np.testing.assert_allclose(signals.loc[8, ["eic_200", "eic_200.008"]], [80., 25.], atol=.05)
    strict = dict(restored, overlap_condition_limit=1.)
    signals, _ = chromatogram_preview(path, masses, resolution=frames["resolution"], eic_settings=strict)
    assert signals.loc[8, ["eic_200", "eic_200.008"]].isna().all()
    settings["overlap_deconvolution"] = False
    _, ordinary = cell_detection_preview(path, 201., **options, **settings)
    assert "eic_overlap" not in ordinary.uns
    assert not OVERLAP_DEFAULTS.keys() & ordinary.uns["processing"].keys()
