from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scMM.file.eic import align_file_eic
from scMM.file.graph_processing import ProcessingRun, Spectrum
from scMM.file.quantification import quantify_file
from scMM.file.trial import _diagnostics, run_trial
from scMM.plugins import Plugin, PluginRegistry
from scMM.processing_graph import EIC_DEFAULTS, workflow_template
from scMM.trial_metrics import detections
from scMM.util.peak import denoise_cell_features
from scMM.workflow.algorithms import resolve_algorithm
from scMM.workflow.registry import lookup
from scMM.workflows import ProcessingConfig, run_processing
from test_lockmass_eic import acquisition


EXAMPLE = Path(__file__).parents[1] / "examples/workflow_plugins/spectral_tools.zip"


@pytest.fixture
def extension():
    registry = PluginRegistry()
    example = registry.load(EXAMPLE.read_bytes())
    custom = registry.add(Plugin("custom"))
    try:
        with registry.activate():
            yield custom
    finally:
        registry.remove(example.id)


def selection(key, **params):
    return {"id": key, "parameters": params}


@pytest.mark.parametrize("workers", [1, 2])
def test_eic_frames_and_centroid_hooks_apply_after_selection_and_calibration(extension, tmp_path, workers):
    path = tmp_path / "source.mzML"
    exp = acquisition(path, drift=12)
    options = dict(resolution=35000., frame_range=(2, 60), lockmass_factors={i: 1.000012 for i in range(64)},
                   parallel_workers=workers)
    settings = dict(EIC_DEFAULTS, reuse_file_centroids=True, centroid_match="nearest")
    settings["algorithms"] = {"eic": selection("spectral_tools.gaussian", sigma_ppm=0.01)}
    data, meta = align_file_eic(path, exp, [210., 200.], 2., settings=settings, **options)
    np.testing.assert_array_equal(meta.index, np.arange(2, 61, 2))
    np.testing.assert_array_equal(data.loc[48], [225., 75.])

    def pick(mz, intensity, *, resolution):
        assert resolution == 35000.
        index = [np.argmin(abs(mz - mass)) for mass in (210., 200.)]
        return mz[index], intensity[index] * 2

    extension.algorithm("centroid", "double", pick)
    settings["algorithms"] = {"centroid": selection("custom.double")}
    doubled, _ = align_file_eic(path, exp, data.columns, 2., settings=settings, **options)
    np.testing.assert_array_equal(doubled, data * 2)


def test_eic_plugin_rejects_broadcasting(extension, tmp_path):
    path = tmp_path / "source.mzML"
    settings = dict(EIC_DEFAULTS, algorithms={"eic": selection("custom.bad")})

    def bad(frames, targets, *, ppm):
        assert frames[0].frame_id == 2 and frames[0].rt_seconds == 60.
        return [42.]

    extension.algorithm("eic", "bad", bad)
    with pytest.raises(ValueError, match="eic returned shape"):
        align_file_eic(path, acquisition(path), [200.], 5., settings=settings, resolution=35000., frame_range=(2, 5))


def test_zip_smoothing_node_and_summed_peak_picker(extension):
    mz = np.linspace(199., 201., 2001)
    signal = np.exp(-0.5 * ((mz - 200.) / .002) ** 2).astype("float32")
    raw = Spectrum(mz, signal, "sum", 35000.)
    smooth = lookup("node", "spectral_tools.smooth")
    ctx = SimpleNamespace(progress=lambda *_: None)
    filtered = smooth.run(ctx, {"spectrum": raw}, smooth.defaults)
    assert 0 < filtered.intensity.max() < raw.intensity.max()
    params = dict(compute_threads=1, ms_peak_snr_threshold=0., algorithms={"peak_picker": selection("spectral_tools.cwt")})
    run = SimpleNamespace(thread_counts={}, node_id="test", config=ProcessingConfig("", "", [], backend="python"))
    picked = ProcessingRun.pick_masses(run, filtered, params)
    np.testing.assert_allclose(picked.mz, [200.], atol=.002)


def measurements():
    values = pd.DataFrame([[2, 2], [2, 2], [12, 6], [2, 2], [2, 2]], columns=[200., 210.], dtype=np.float32)
    windows = dict(cell_mask=np.array([0, 0, 1, 0, 0], dtype=bool), window_ranges=np.array([[2, 2]]),
                   reference_confirmed=np.array([True]), reference_noise_floor=1.)
    params = dict(baseline_window=3, noise_window=3, feature_block_size=1, feature_aggregation="max",
                  ppm_tol=5, feature_snr=2., feature_enrichment_min=-1.)
    return values, windows, params


def test_separate_baseline_noise_detection_and_trial_diagnostics(extension):
    data, windows, params = measurements()
    extension.algorithm("baseline", "fixed", lambda signal, *, window: np.ones_like(signal))
    extension.algorithm("detection", "cut", lambda intensity, snr, *, threshold: snr >= threshold + 1)
    params["algorithms"] = dict(baseline=selection("custom.fixed"), noise=selection("spectral_tools.mad", floor=2.),
                                detection=selection("custom.cut"))
    peaks = denoise_cell_features(data, windows, show_progress=False, algorithm_settings=params,
                                  feature_block_size=1, parallel_workers=2)
    np.testing.assert_array_equal(peaks["snr"], [[5.5, 2.5]])
    result = quantify_file(Path("demo"), data, data.index, data.columns, windows, [], params, 1., report=lambda *_: None)
    np.testing.assert_array_equal(result["cell_df"], [[11., 0.]])
    hits, _, zeros = detections({**peaks, **params}, 2.)
    np.testing.assert_array_equal(hits, [[True, False]])
    np.testing.assert_array_equal(zeros, [0., 1.])
    mz, baseline, noise = _diagnostics(data, windows, [np.nan, 200.], params, "auto")
    np.testing.assert_array_equal(mz, [np.nan, 200.])
    assert np.isnan(baseline[:, 0]).all() and np.isnan(noise[:, 0]).all()
    assert (baseline[:, 1] == 1).all() and (noise[:, 1] == 2).all()


def test_whole_denoise_can_reuse_default_kernel(extension):
    data, windows, params = measurements()

    def double(values, regions, *, options):
        result = denoise_cell_features(values, regions, **options)
        result["intensity"] *= 2
        return result

    extension.algorithm("denoise", "double", double)
    params["algorithms"] = {"denoise": selection("custom.double")}
    result = denoise_cell_features(data, windows, show_progress=False, algorithm_settings=params, baseline_window=3)
    np.testing.assert_array_equal(result["intensity"], [[20., 8.]])
    params["algorithms"]["noise"] = selection("spectral_tools.mad")
    with pytest.raises(ValueError, match="complete denoising"):
        denoise_cell_features(data, windows, show_progress=False, algorithm_settings=params)
    with pytest.raises(ValueError, match="custom.unknown"):
        resolve_algorithm("noise", {"algorithms": {"noise": selection("custom.unknown")}})


@pytest.mark.parametrize("workers", [1, 2])
def test_zip_trial_and_full_workflow(extension, tmp_path, workers):
    source = tmp_path / "source.mzML"
    paths = [source, tmp_path / "b.mzML"][:workers]
    for path in paths:
        acquisition(path, drift=0)
    graph = workflow_template("cells", modern=True)
    params = {node["id"]: node["parameters"] for node in graph["nodes"]}
    for key in ["reference", "features"]:
        params[key]["algorithms"] = {"eic": selection("spectral_tools.gaussian")}
    params["candidates"]["algorithms"] = {"peak_picker": selection("spectral_tools.cwt")}
    params["denoise"]["algorithms"] = {"noise": selection("spectral_tools.mad", floor=2.)}
    for key in ["reference", "features", "denoise"]:
        params[key]["file_workers"] = workers
    graph["nodes"].append(dict(id="filtered", kind="spectral_tools.smooth", x=310, y=255, parameters={"sigma": 1.}))
    next(w for w in graph["connections"] if w["target"] == "candidates")["source"] = "filtered"
    graph["connections"].append(dict(source="spectrum", target="filtered", port="spectrum"))
    cfg = ProcessingConfig(list(map(str, paths)), str(tmp_path / "result.h5ad"), [200.], mz_min=198., mz_max=212.,
                           cell_threshold=3., ms_peak_snr_threshold=0., baseline_window=9, noise_window=11,
                           feature_snr=3., reference_snr_threshold=3., create_qc=False)
    trial = run_trial(cfg, graph)["files"][str(source)]
    data, _, _ = run_processing(cfg, workflow=graph)
    np.testing.assert_array_equal(data.obs.frame_id, [48] * workers)
    np.testing.assert_allclose(trial["mz"], [200., 210.], atol=.002)
    expected = np.tile(trial["intensity"], (workers, 1))
    np.testing.assert_array_equal(data.X, expected)
    np.testing.assert_allclose(data.layers["feature_snr"], expected / 2.)
