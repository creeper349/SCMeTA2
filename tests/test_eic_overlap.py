import numpy as np
import pyopenms as oms
import pytest
from scipy.optimize import nnls

from scMM.file.eic_overlap import _fit
from scMM.file.io import align_frame
from scMM.file.profile import orbitrap_fwhm_at_mz

R = 17500.
M = 760.5851
F = orbitrap_fwhm_at_mz(M, R)
TARGETS = np.array([M, M + .8*F, M + 1.6*F, M + 8*F])


def profile(masses, heights, *, drift=1., scale=1., reverse=False):
    x = np.arange(M - 4*F, M + 12*F, F/6)
    w = orbitrap_fwhm_at_mz(masses, R) * scale
    y = 13 + np.exp(-4*np.log(2)*((x[:, None]-masses)/w)**2) @ heights
    spec = oms.MSSpectrum()
    spec.setMSLevel(1)
    spec.setType(oms.SpectrumSettings.SpectrumType.PROFILE)
    spec.setMetaValue("thermo_scan_number", 100)
    spec.set_peaks((x[::-1]*drift, y[::-1].copy()) if reverse else (x*drift, y))
    return spec


@pytest.mark.parametrize("method", ["linear", "centroid", "window"])
@pytest.mark.parametrize("workers", [1, 2])
def test_chained_neighbors_fit_in_original_column_order(method, workers):
    heights = np.array([100., 75., 35., 200.])
    spec = profile(TARGETS, heights, drift=1.000012, reverse=True)
    order = [2, 0, 3, 1]
    settings = dict(resolution_200=R, extraction_method=method, parallel_workers=workers,
                    lockmass_factors={i: 1.000012 for i in range(60)}, frame_range=(2, 52))
    out = np.empty((51, 4), dtype=np.float32)
    signals, meta = align_frame([spec]*60, TARGETS[order], **settings,
                                overlap_deconvolution=True, overlap_distance_fwhm=1., out=out)
    baseline, _ = align_frame([spec]*60, TARGETS[order], **settings)
    np.testing.assert_array_equal(signals.index, np.arange(2, 53))
    np.testing.assert_allclose(out[:, [0, 1, 3]], np.tile([35., 100., 75.], (51, 1)), atol=.002)
    np.testing.assert_array_equal(out[:, 2], baseline.iloc[:, 2])
    np.testing.assert_array_equal(signals, out)
    assert meta.attrs["eic_overlap"]["n_groups"] == 1


def test_native_centroids_only_used_for_isolated_targets():
    masses = TARGETS[[0, 1, 3]]
    spec = profile(masses, [50., 200., 40.])
    def native(scan):
        assert scan == 100
        return masses, np.array([112., 0., 99.])
    opts = dict(resolution_200=R, overlap_deconvolution=True, centroid_match="nearest",
                reuse_file_centroids=True, raw_centroid_peaks=native)
    x, _ = align_frame([spec], masses, **opts)
    np.testing.assert_allclose(x, [[50., 200., 99.]], atol=.002)
    x, _ = align_frame([spec], [M], overlap_interference_mz=f"{masses[1]}，{masses[1]}", **opts)
    np.testing.assert_allclose(x, [[50.]], atol=.002)
    x, _ = align_frame([spec], [M], **opts)
    np.testing.assert_allclose(x, [[112.]])


def test_centroid_only_is_not_profile_evidence():
    spec = profile(TARGETS[:2], [40., 70.])
    spec.setType(oms.SpectrumSettings.SpectrumType.CENTROID)
    with pytest.raises(ValueError, match="Profile"):
        align_frame([spec], TARGETS[:2], resolution_200=R, overlap_deconvolution=True)
    x, meta = align_frame([profile(TARGETS[:2], [40., 70.]), spec], TARGETS[:2],
                          resolution_200=R, overlap_deconvolution=True)
    assert x.iloc[1].isna().all()
    np.testing.assert_array_equal(meta.attrs["eic_overlap"]["unavailable_frames"], [1])


def test_rank_deficiency_keeps_group_area_and_sparse_zero_is_not_missing():
    masses = np.array([M, M + 1.e-4*F])
    spec = profile(masses, [100., 25.])
    empty = oms.MSSpectrum(spec)
    empty.set_peaks((np.array([M-2*F, M-F, M+F, M+2*F]), np.array([20., 0., 0., 15.])))
    x, meta = align_frame([spec, empty], masses, resolution_200=R, overlap_deconvolution=True)
    assert x.iloc[0].isna().all()
    np.testing.assert_array_equal(x.iloc[1], [0., 0.])
    unresolved = meta.attrs["eic_overlap"]["unresolved"]
    assert unresolved.shape == (1, 3) and unresolved[0, 2] > 0


def test_two_component_solution_matches_scipy_with_offset():
    rng = np.random.default_rng(42)
    for _ in range(60):
        k = rng.random((23, 2))
        k -= k.mean(axis=0)
        y = rng.normal(size=23) + 10.
        expected = nnls(k, y-y.mean())[0]
        np.testing.assert_allclose(_fit(k, y), expected, atol=1e-10)


def test_width_calibration_and_fit_diagnostics():
    masses = TARGETS[[0, 1, 3]]
    spectra = [profile(masses, [25., 60. + i, 1000.], scale=1.1) for i in range(20)]
    x, meta = align_frame(spectra, masses[:2], resolution_200=R, overlap_deconvolution=True)
    qc = meta.attrs["eic_overlap"]
    assert qc["calibration_peaks"] >= 12
    assert qc["width_factor"] == pytest.approx(1.1, abs=.005)
    np.testing.assert_allclose(x.iloc[-1], [25., 79.], atol=.2)
    assert (qc["audit"][:, 1] == 19).all()
    assert (qc["audit"][:, 3:5] > 0).all()
    assert (qc["audit"][:, 5] < .01).all()


def _extract(spectra, targets=TARGETS[:2], **opts):
    x, meta = align_frame(spectra, targets, resolution_200=R, extraction_method="linear",
                          overlap_deconvolution=True, **opts)
    return x.to_numpy(), meta.attrs["eic_overlap"]


@pytest.mark.parametrize("mode", ["none", "constant", "linear"])
def test_fitted_centers_and_baselines(mode):
    masses = TARGETS[:3]
    spec = profile(masses, [100., 40., 25.], drift=1.000006, scale=1.07)
    x, y = spec.get_peaks()
    if mode == "none":
        y -= 13
    elif mode == "linear":
        y += 1.5 * (x - M) / F
    spec.set_peaks((x, y))
    out, info = _extract([spec], masses, overlap_baseline=mode, overlap_width_factor=1.07,
                         overlap_center_offset_ppm=6., overlap_fit_window_fwhm=1.8)
    np.testing.assert_allclose(out[0], [100., 40., 25.], atol=.002)
    np.testing.assert_array_equal(info["group_mz"], masses)
    np.testing.assert_allclose(info["fitted_group_mz"], masses*1.000006)
    assert (info["audit"][:, 5] < .0001).all()


def test_calibration_budget_and_peak_shape_fallback():
    spec = profile(TARGETS[[0, 1, 3]], [25., 60., 1000.], scale=1.1)
    options = dict(overlap_calibration_frames=np.int64(18), overlap_min_calibration_peaks=14,
                   overlap_peaks_per_frame=1, overlap_peak_shape="empirical")
    out, info = _extract([spec]*24, overlap_settings=options)
    assert len(out) == 24 and info["calibration_peaks"] == 18
    assert info["template"] == "empirical" and info["profile_template"].shape == (2, 81)
    assert info["width_factor"] == pytest.approx(1.1, abs=.005)
    for opts, expected in [({"overlap_calibration_frames": 5}, 5), ({"overlap_width_max": 1.05}, 0),
                           ({"overlap_calibration_exclusion": 10.}, 0), ({"overlap_min_fit_points": 25}, 0)]:
        _, info = _extract([spec]*24, overlap_settings=options, **opts)
        assert info["calibration_peaks"] == expected
        assert info["width_factor"] == 1. and info["template"] == "gaussian"
    _, raw = _extract([spec]*24, overlap_settings=options, overlap_shape_smoothing=0.)
    _, smooth = _extract([spec]*24, overlap_settings=options, overlap_peak_shape="auto",
                         overlap_shape_threshold=0., overlap_shape_smoothing=2.)
    assert raw["template"] == smooth["template"] == "empirical"
    assert not np.array_equal(raw["profile_template"], smooth["profile_template"])


def test_response_condition_and_unresolved_area():
    spec = profile(TARGETS[:2], [80., 25.])
    out, info = _extract([spec], overlap_condition_limit=1.)
    assert np.isnan(out).all()
    out, strict = _extract([spec], overlap_min_response=1., overlap_area_percentile=75.)
    assert np.isnan(out).all()
    assert 0 < strict["unresolved"][0, 2] < info["unresolved"][0, 2]


def test_sensitivity_only_affects_diagnostics():
    spec = profile(TARGETS[:2], [80., 25.])
    default, before = _extract([spec])
    for pos, width in [(2., 6.), (0., 6.), (2., 0.), (0., 0.)]:
        out, info = _extract([spec], overlap_audit_ppm=pos, overlap_audit_width_percent=width)
        np.testing.assert_array_equal(out, default)
        assert f"{pos:g}ppm_or_{width:g}pct" in info["audit_columns"]
        if pos or width:
            assert (info["audit"][:, 4] > 0).all()
            assert not np.array_equal(info["audit"][:, 4], before["audit"][:, 4])
        else:
            assert np.isnan(info["audit"][:, 4]).all()


@pytest.mark.parametrize("invalid", [
    {"overlap_width_min": 1.3}, {"overlap_calibration_frames": 0},
    {"overlap_condition_limit": np.inf}, {"overlap_peak_shape": "unknown"},
    {"overlap_baseline": "quadratic"}, {"overlap_min_fit_points": 3.9},
    {"overlap_fit_fraction": True}, {"nonexistent_setting": 1},
])
def test_invalid_fit_options(invalid):
    with pytest.raises(ValueError):
        _extract([profile(TARGETS[:2], [80., 25.])], overlap_settings=invalid)


def test_reference_and_feature_nodes_share_profile_fit(tmp_path):
    from scMM.file.data import CyESIData
    from scMM.processing_graph import workflow_template
    from scMM.workflows import ProcessingConfig, run_processing

    path = tmp_path / "ion.mzML"
    exp = oms.MSExperiment()
    for i in range(35):
        y = [100. if i == 16 else 1., 250. if i == 16 else 20.]
        spec = profile(TARGETS[:2], y)
        spec.setRT(i*.1)
        exp.addSpectrum(spec)
    oms.MzMLFile().store(str(path), exp)
    graph = workflow_template("cells")
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] != "spectrum"]
    graph["connections"] = [edge for edge in graph["connections"] if "spectrum" not in edge.values()]
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes["candidates"]["kind"] = "import_mz"
    nodes["reference_eic"]["parameters"].update(overlap_deconvolution=True, overlap_peak_shape="gaussian",
                                                 overlap_interference_mz=str(TARGETS[1]))
    nodes["features"]["parameters"].update(overlap_deconvolution=True, overlap_baseline="linear",
                                            overlap_calibration_frames=18, overlap_log_residual=.07)
    config = ProcessingConfig(str(path), str(tmp_path / "quant.h5ad"), [M], resolution=R,
                              create_qc=False, baseline_window=9, noise_window=9)
    masses = f"mz\n{M}\n{TARGETS[1]}".encode()
    _, saved, _ = run_processing(config, workflow=graph, workflow_assets={"candidates": masses})
    result = CyESIData.read(saved)
    np.testing.assert_allclose(result.X, [[99., 230.]], atol=.01)
    assert result.obs.frame_id.tolist() == [16]
    assert result.uns["eic_overlap"]["features"]["0"]["n_targets"] == 2
    assert result.uns["eic_overlap"]["reference_eic"]["0"]["n_targets"] == 1
    feature = result.uns["eic_overlap"]["features"]["0"]["settings"]
    reference = result.uns["eic_overlap"]["reference_eic"]["0"]["settings"]
    assert reference["overlap_peak_shape"] == "gaussian" and feature["overlap_peak_shape"] == "auto"
    assert reference["overlap_baseline"] == "constant" and feature["overlap_baseline"] == "linear"
    assert feature["overlap_calibration_frames"] == 18
    assert result.uns["processing"]["overlap_log_residual"] == .07
    _extract([spec], overlap_settings=feature)
