import numpy as np
from streamlit.testing.v1 import AppTest

from scMM.eic_ui import _locate_ms1, eic_figure
from scMM.file.data import CyESIData
from scMM.plugins import SECTION_IDS
from test_lockmass_eic import OPTIONS, acquisition


PAGE = """
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
"""


def test_saved_result_opens_once_and_can_relocate_source(tmp_path, monkeypatch):
    raw = tmp_path / "test.mzML"
    acquisition(raw, drift=0, apex=6)
    data = CyESIData.load_from_file(raw, mass_axis=(np.array([200., 210.]), None), **OPTIONS)
    output = data.save(tmp_path / "test.h5ad")
    moved = tmp_path / "folder" / raw.name
    moved.parent.mkdir()
    raw.rename(moved)

    app = AppTest.from_string(PAGE, default_timeout=45).run()
    assert not app.session_state.data_results_active
    app.radio(key="data_input_mode_widget").set_value("加载已有 H5AD")
    app.text_input(key="input_path").set_value(str(output))
    next(b for b in app.button if b.label == "加载 H5AD").click().run()
    assert not app.error and not app.exception
    assert app.session_state.data_results_active
    assert app.radio(key="processed_chrom_type").value == "EIC"
    assert len(app.get("plotly_chart")) == 1
    assert not any(w.key == "preview_path" for w in app.text_input)
    app.radio(key="processed_chrom_type").set_value("TIC").run()
    app.session_state.preview_view = "细胞提取预览"
    app.run()
    assert app.button(key="processed_eic_ref:0_export_open")
    assert "cell_peak_fwhm_s" in app.dataframe[0].value
    app.session_state.preview_view = "处理后叠加谱 / 特征"
    app.run()
    assert not app.error and not app.exception
    assert any(m.label == "提取细胞数" for m in app.metric)
    app.session_state.preview_view = "MS1 质谱"
    app.run()
    assert next(b for b in app.button if b.label == "读取质谱").disabled
    monkeypatch.setattr("scMM.file.dialogs.choose_local_path", lambda kind: str(moved))
    next(b for b in app.button if b.label == "重新定位原始文件").click().run()
    assert app.text_input(key="preview_path").value == str(moved)
    app.session_state.preview_frame_target = (raw.name, 12)
    app.run()
    assert not app.error and not app.exception
    assert app.session_state.preview_spectrum[0] == (str(moved), 0, 12, None)
    assert app.button(key="preview_ms1_spectrum_export_open")
    assert app.session_state.data.uns["files"][raw.name]["path"] == str(raw)
    app.session_state.preview_view = "TIC / EIC"
    app.run()
    assert app.radio(key="processed_chrom_type").value == "TIC"

    app.button(key="back_to_processing").click().run()
    assert not app.exception
    assert not app.session_state.data_results_active
    assert app.text_input(key="input_path").value == str(output)
    app.run()
    assert not app.session_state.data_results_active
    assert "lockmass" in SECTION_IDS["preview"]


def test_background_result_resumes_on_data_page_and_keeps_editor_inputs(tmp_path, monkeypatch):
    path = tmp_path / "test.mzML"
    acquisition(path, drift=0, apex=6)
    data = CyESIData.load_from_file(path, mass_axis=(np.array([200., 210.]), None), **OPTIONS)
    monkeypatch.setattr("scMM.background.run_processing_job", lambda *a, **k: (data, path.with_suffix(".h5ad"), None))
    app = AppTest.from_string(PAGE, default_timeout=45).run()
    app.radio(key="data_input_mode_widget").set_value("处理单个 mzML / mzXML / RAW 文件").run()
    app.text_input(key="input_path").set_value(str(path))
    app.text_input(key="data_metadata_csv").set_value("conditions.csv")
    next(b for b in app.button if b.label == "开始峰提取").click().run()
    assert not app.exception and not app.error
    assert app.session_state.data_results_active
    assert app.session_state.preview_view == "TIC / EIC"
    app.button(key="back_to_processing").click().run()
    assert not app.exception and not app.error
    assert app.text_input(key="input_path").value == str(path)
    assert app.text_input(key="data_metadata_csv").value == "conditions.csv"
    assert app.session_state.workflow_graph


def test_selected_marker_links_to_original_not_filtered_frame(tmp_path):
    raw = tmp_path / "source.mzML"
    acquisition(raw, drift=0, apex=6)
    data = CyESIData.load_from_file(raw, mass_axis=(np.array([200.]), None), **OPTIONS)
    preview = data.uns["eic_preview"]
    figure = eic_figure(preview, [("ref", [0])])
    state = {"clicked": {"selection": {"points": [{"curve_number": 1, "point_index": 0}]}}}
    _locate_ms1(state, "clicked", figure, raw.name)
    assert state["preview_frame_target"] == ("source.mzML", 12)
    assert state["preview_view"] == "MS1 质谱"
