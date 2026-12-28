import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from scipy.sparse import csr_matrix
from streamlit.testing.v1 import AppTest

from scMM.cell_view import cell_features, _matched
from scMM.file.data import CyESIData
from scMM.plot.cell_spectrum import cell_spectrum_figure, label_spectrum, redraw_cell_spectrum


def test_extraction_uses_raw_window_intensities_and_scan_lockmass():
    d = CyESIData(
        X=np.ones((1, 4)),
        var=pd.DataFrame({"mz": [500., 600., 700., 800.], "annotation": ["A", "B", "C", "D"]},
                         index=["a", "b", "c", "d"]),
        obs=pd.DataFrame({"frame_id": [56], "source_file": ["x.raw"]}, index=["cell"]),
        layers={"raw": csr_matrix([[0., 8., 2., 4.]]), "eic_valid": np.array([[1, 1, 0, 1]]),
                "feature_snr": np.array([[0., 10., 50., 5.]])},
        uns={"active_layer": "imputed", "processing": {"ppm_tol": 3.},
             "lockmass": {"files": {"0": {"source_file": "x.raw", "frame_id": np.array([3, 56]),
                                           "shift_ppm": np.array([0., 10.])}}}})
    masses = np.array([500., 600., 600.006, 700.])
    found = cell_features(d, 0, masses)
    assert found.feature_id.tolist() == ["b", "d"]
    assert found.cell_intensity.tolist() == [8., 4.]
    assert found.annotation.tolist() == ["B", "D"]
    assert found.SNR.tolist() == [10., 5.]
    assert found.peak_index.tolist() == [2, -1]
    assert np.isnan(found.frame_mz.iloc[1])
    assert _matched(found).frame_mz.tolist() == [600.006]


@pytest.mark.parametrize("sticks", [True, False])
def test_cell_marks_use_displayed_scan_height_not_cell_intensity(sticks):
    features = pd.DataFrame({"peak_index": [1], "feature_id": ["target"], "mz": [200.],
                             "cell_intensity": [999.]})
    fig = cell_spectrum_figure([100., 200.], [2., 5.], sticks=sticks, relative=False,
                               profile_mz=[100., 199., 201.], profile_intensity=[2., 12., 20.],
                               extracted=features)
    marker = fig.data[2]
    np.testing.assert_array_equal(marker.x, [200.])
    np.testing.assert_array_equal(marker.y, [5. if sticks else 16.])
    assert marker.customdata[0][1] == 999.
    assert b"#d74524" in redraw_cell_spectrum(fig).lower()


def test_summed_spectrum_bounds_before_rendering_and_in_focus():
    x, y = np.array([450., 609., 760., 1100.]), np.array([0., 3.6e9, 4e8, 0.])
    for selected in (None, 2):
        fig = go.Figure(go.Scattergl(x=x, y=y))
        if selected is not None:
            fig.update_xaxes(range=(759.5, 760.5))
        label_spectrum(fig, x, y, peaks=x, selected=selected)
        a, b = fig.layout.xaxis, fig.layout.yaxis
        assert 430 < a.minallowed <= a.range[0] and a.range[1] <= a.maxallowed < 1120
        assert b.range[0] == b.minallowed == 0
        assert 3.6e9 < b.maxallowed < 4.5e9
        assert b.range[1] == pytest.approx((4e8 if selected else 3.6e9) * 1.16)


def test_raw_preview_keeps_extracted_peak_during_reduction():
    app = AppTest.from_string("""
import streamlit as st
import pandas as pd
import numpy as np
from scMM.cell_view import raw_spectrum_panel
from scMM.file.data import CyESIData
d = CyESIData(X=np.array([[4., 8.]]), var=pd.DataFrame({"mz":[100., 240.]}, index=["a", "b"]))
x = np.arange(100., 220.)
f = pd.DataFrame({"mz":x,"intensity":x})
raw_spectrum_panel(st, f, "MS1", False, 35000., 100, "#14181d", d, 0, centroids=(x, x))
""", default_timeout=30).run()
    assert not app.exception
    table = app.dataframe[0].value
    assert table["细胞定量强度"].tolist() == [8., 4.]
    assert table["本帧 m/z"].iloc[1] == 100.
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert spec["data"][2]["name"] == "Extracted features"
