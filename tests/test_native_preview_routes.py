import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from scMM.analysis.annotation_tools import sum_cell_frames
from scMM.analysis.raw_preview import cell_detection_preview, chromatogram_preview
from scMM.file import _acceleration
from scMM.file.data import CyESIData
from test_raw_preview import _write_mzml


def test_gui_requests_native_for_preview_and_annotation(monkeypatch, tmp_path):
    seen = []

    def capture(*args, **kwargs):
        seen.append(kwargs["backend"])

    def execute(st, terminal, title, function, *args, **kwargs):
        function(lambda *_: None)

    monkeypatch.setattr("scMM.webapp._execute", execute)
    monkeypatch.setattr("scMM.analysis.chromatogram_preview", capture)
    monkeypatch.setattr("scMM.analysis.cell_detection_preview", capture)
    monkeypatch.setattr("scMM.analysis.annotation_tools.sum_cell_frames", capture)
    app = AppTest.from_string("""
import streamlit as st
import pandas as pd
import numpy as np
from scMM.file.data import CyESIData
from scMM.webapp import _state, page_preview
from scMM.annotation_ui import _sampled_cell_spectrum
_state(st)
page_preview()
if "sample" not in st.session_state:
    st.session_state.sample = CyESIData(X=np.ones((1, 1)),
        obs=pd.DataFrame({"source_file":["sample.mzML"], "frame_id":[0]}, index=["cell"]),
        var=pd.DataFrame({"mz":[100.]}, index=["feature"]),
        uns={"files":{"sample.mzML":{"path":"sample.mzML"}},
             "processing":{"mz_range":[99., 101.],"resolution":35000.}})
_sampled_cell_spectrum(st, st.session_state.sample, None)
""", default_timeout=30).run()
    app.text_input(key="preview_path").set_value(str(tmp_path / "sample.mzML")).run()
    for label in ("读取 TIC / EIC", "运行细胞提取预览"):
        next(button for button in app.button if button.label == label).click().run()
    app.multiselect(key="ann_spectrum_sources").set_value(["sample.mzML"]).run()
    app.button(key="ann_cell_sum").click().run()
    assert not app.exception
    assert seen == ["native"] * 3


def test_package_python_remains_available_and_tic_needs_no_extension(tmp_path, monkeypatch):
    path = tmp_path / "sample.mzML"
    _write_mzml(path)
    monkeypatch.setattr(_acceleration, "_spectra", None)
    monkeypatch.setenv("SCMM_SPECTRA_BACKEND", "native")
    tic, _ = chromatogram_preview(path, backend="native")
    np.testing.assert_array_equal(tic.tic, [11., 22., 33.])
    assert "eic_100" not in tic
    frame, _ = chromatogram_preview(path, [100.], backend="python", eic_settings={"extraction_method": "window"})
    assert "eic_100" in frame
    data = CyESIData(X=np.ones((1, 1)),
                     obs=pd.DataFrame({"source_file": [path.name], "frame_id": [0]}, index=["cell"]))
    assert len(sum_cell_frames(data, {path.name: path}, mz_range=(99., 101.), backend="python")["mz"])
    with pytest.raises(RuntimeError):
        chromatogram_preview(path, [100.], backend="native")
    with pytest.raises(RuntimeError):
        cell_detection_preview(path, [100.], backend="native")
    with pytest.raises(RuntimeError):
        sum_cell_frames(data, {path.name: path}, backend="native")
