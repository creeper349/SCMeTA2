import numpy as np
import pandas as pd
import pyopenms as oms
import pytest

from scMM.analysis import cell_detection_preview
from scMM.file.data import CyESIData
from scMM.file.reference_height import reference_limits
from scMM.processing_graph import reference_height_settings, workflow_template
from scMM.util.peak import detect_cell_windows
from scMM.workflows import ProcessingConfig, run_processing
from test_lockmass_eic import spectrum


def test_nonzero_percentile_per_reference():
    data = pd.DataFrame({200.: [0, 0, np.nan, 40, 100], 210.: [0, 4, 8, 12, 16], 220.: [0]*5})
    limits, qc = reference_limits("test.mzML", data, [210., 220., 200.], {"mode": "quantile", "quantile": .25}, 10)
    np.testing.assert_array_equal(limits, [7., 0., 55.])
    assert [row["positive_frames"] for row in qc.values()] == [4, 0, 2]
    for settings in (dict(mode="quantile", quantile=25), dict(mode="noise", multiplier=0)):
        with pytest.raises(ValueError):
            reference_height_settings(settings)


def test_partial_noise_gaps_and_lockmass(monkeypatch):
    def read(path, ids, targets, **kwargs):
        np.testing.assert_array_equal(ids, [11, 13])
        np.testing.assert_allclose(targets, [[200.002, 210.0021], [200., 210.]])
        assert kwargs["native_ids"].tolist() == ["scan=12", "scan=14"]
        return np.array([[10., np.nan], [7., 3.]])

    monkeypatch.setattr("scMM.file.reference_height.read_reference_noise", read)
    data = pd.DataFrame({200.: [100, 0, 25], 210.: [99, 0, 0]}, index=[11, 12, 13])
    limits, qc = reference_limits("x.RAW", data, [200., 210.], {"mode": "noise", "multiplier": 4.}, 10,
                                  native_ids=["scan=12", "scan=13", "scan=14"], factors={11: 1.00001})
    np.testing.assert_array_equal(limits, [[40., 0.], [0., 0.], [28., 12.]])
    assert qc["0"]["missing_frames"] == 0
    assert qc["1"]["source"] == "off" and qc["1"]["missing_frames"] == 1


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_threshold_at_each_ions_own_apex(backend):
    data = pd.DataFrame(np.full((61, 2), 5., dtype=np.float32), columns=[200., 210.])
    data.iloc[10:12] = [[100., 40.], [70., 90.]]
    minimum = np.full(data.shape, 200.)
    minimum[10, 0] = 95.
    minimum[11, 1] = 85.
    for relation, confirmed in (("intersection", True), ("intersection", False), ("union", True)):
        result = detect_cell_windows(data, [200., 210.], reference_mode=relation, baseline_window=11,
                                     cell_signal_threshold=3, reference_snr_threshold=0,
                                     reference_min_height=minimum, backend=backend)
        assert result["reference_apex_frames"].tolist() == [[10, 11]]
        assert result["reference_confirmed"].tolist() == [confirmed]
        minimum[11, 1] = 86.


@pytest.mark.parametrize(("setting", "expected"), [
    ({"mode": "noise", "multiplier": 10.}, [20, 50, 70]),
    ({"mode": "quantile", "quantile": .5}, [50, 70]),
])
def test_preview_graph_and_saved_result(tmp_path, setting, expected):
    path = tmp_path / "test.mzML"
    exp = oms.MSExperiment()
    for i in range(95):
        height = {20: 45., 50: 80., 70: 120.}.get(i, 0.)
        exp.addSpectrum(spectrum([200., 210.], [height, height * 2], i))
    oms.MzMLFile().store(str(path), exp)
    config = ProcessingConfig(str(path), str(tmp_path / "out.h5ad"), [200.], mz_min=198., mz_max=212.,
                              baseline_window=9, noise_window=11, ms_peak_snr_threshold=0., create_qc=False)
    graph = workflow_template("cells")
    next(n for n in graph["nodes"] if n["id"] == "cells")["parameters"]["reference_height"] = setting
    _, output, _ = run_processing(config, workflow=graph)
    result = CyESIData.read(output)
    report = result.uns["workflow_preview"]["cells"]["reference_height_qc"]["0"]
    assert result.obs.frame_id.to_list() == expected
    preview, data = cell_detection_preview(path, [200.], mass_axis=(np.array([200., 210.]), None),
                                           baseline_window=9, noise_window=11, reference_height=setting)
    assert np.flatnonzero(preview.confirmed_apex).tolist() == expected
    assert data.uns["processing"]["reference_height_qc"]["0"] == report
    if setting["mode"] == "noise":
        assert report["references"]["0"]["source"] == "off"
        assert report["references"]["0"]["missing_frames"] == 3
