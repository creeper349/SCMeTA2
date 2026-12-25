from types import SimpleNamespace

import numpy as np
import pyopenms as oms
import pytest

from scMM.analysis.annotation_tools import sum_cell_frames
from scMM.analysis.raw_preview import chromatogram_preview
from scMM.file.data import CyESIData
from scMM.file.io import sum_spec
from scMM.webapp import _preview_workflow_eic
from scMM.workflows import ProcessingConfig, run_processing


def _centroid_file(path, drift):
    exp = oms.MSExperiment()
    for frame in range(25):
        scan = oms.MSSpectrum()
        scan.setType(oms.SpectrumSettings.SpectrumType.CENTROID)
        scan.setMSLevel(1)
        scan.setRT(float(frame))
        intensity = {9: 15., 10: 100., 11: 22.}.get(frame, 1.)
        scan.set_peaks((np.array([199., 200.]) * (1. + drift * 1e-6), np.array([45., intensity])))
        exp.addSpectrum(scan)
    if path:
        oms.MzMLFile().store(str(path), exp)
    return exp


@pytest.mark.parametrize("strategy", ["single", "shared", "independent"])
def test_centroid_processing_settings_survive_h5ad_and_are_reused_for_annotation(tmp_path, strategy):
    first, second = tmp_path / "a.mzML", tmp_path / "b.mzML"
    _centroid_file(first, 14.)
    _centroid_file(second, -13.)
    profile = {"peak_shape": "lorentzian", "resolution_model": "constant", "width_factor": 1.2}
    sources = [first] if strategy == "single" else [first, second]
    config = ProcessingConfig(
        str(first) if strategy == "single" else list(map(str, sources)), str(tmp_path / "out.h5ad"), [200.],
        feature_strategy="shared" if strategy == "single" else strategy, ppm_tol=5., mz_min=199.9, mz_max=200.1,
        resolution=42000., baseline_window=9, noise_window=11, feature_snr=0., ms_peak_snr_threshold=0.,
        lockmass={"mz": [199.]}, centroid_profile=profile, create_qc=False,
    )
    _, output, _ = run_processing(config)
    restored = CyESIData.read(output)
    assert restored.obs.frame_id.tolist() == [10] * len(sources)
    settings = restored.uns["processing"]["centroid_profile"]
    assert all(settings[key] == value for key, value in profile.items())
    assert settings["intensity_mode"] == "apex"
    result = sum_cell_frames(restored, {p.name: p for p in sources})
    expected = oms.MSExperiment()
    cell = _centroid_file(None, 0.)[10]
    for _ in sources:
        expected.addSpectrum(cell)
    x, y = sum_spec(expected, mz_range=(199.9, 200.1), resolution_200=42000., centroid_profile=profile).get_peaks()
    np.testing.assert_array_equal(result["mz"], x)
    np.testing.assert_allclose(result["intensity"], y, rtol=1e-5)

    st = SimpleNamespace(session_state=dict(input_path=str(output), preview_path=str(first)))
    _, frames = _preview_workflow_eic(st, restored)
    traces, _ = chromatogram_preview(
        first, [200.], eic_settings={"extraction_method": "linear"}, resolution=frames["resolution"],
        mz_range=(frames["mz_min"], frames["mz_max"]), centroid_profile=frames["centroid_profile"],
        lockmass=frames["lockmass"],
    )
    assert traces.tic.iloc[10] == 145.
    assert traces.eic_200.iloc[10] == pytest.approx(np.interp(200., x, y) / len(sources), rel=.02)
