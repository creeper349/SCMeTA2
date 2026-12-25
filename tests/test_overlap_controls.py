from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from scMM.i18n import translate
from scMM.overlap_settings import FIT_DEFAULTS, FIT_LIMITS
from scMM.processing_graph import (
    OVERLAP_DEFAULTS, WORKFLOW_TEMPLATES, config_json, feature_eic_settings,
    parameters_file, resolve_node_settings, workflow_template,
)
from scMM.webapp import _parameter, _preview_workflow_eic
from scMM.workflow_ui import FIELDS, FIT_GROUPS, _load_config, _reusable_workflow


def test_overlap_settings_have_consistent_defaults_and_help():
    assert {name for group in FIT_GROUPS.values() for name in group} == FIT_DEFAULTS.keys()
    for name, value in FIT_DEFAULTS.items():
        label, key, fallback, options = FIELDS[name]
        default, help_text = _parameter("data." + key, None)
        assert value == default == fallback
        assert help_text and translate(help_text, "en") != help_text
        assert translate(label, "en") != label
        if name in FIT_LIMITS:
            assert options == FIT_LIMITS[name]
        else:
            assert default in options and all(translate(v, "en") != v for v in options.values())


@pytest.mark.parametrize("name", WORKFLOW_TEMPLATES)
def test_overlap_disabled_for_legacy_methods(name):
    graph = resolve_node_settings(workflow_template(name), {})
    for node in graph["nodes"]:
        params = node["parameters"]
        if node["kind"] == "eic":
            assert params.items() >= OVERLAP_DEFAULTS.items()
        else:
            assert params.keys().isdisjoint(OVERLAP_DEFAULTS)


def test_overlapping_eic_settings_roundtrip_and_preview():
    graph = resolve_node_settings(workflow_template("cells"), {})
    nodes = {node["id"]: node["parameters"] for node in graph["nodes"]}
    nodes["reference_eic"].update(overlap_deconvolution=True, overlap_interference_mz="760.63157",
                                  overlap_peak_shape="empirical", overlap_calibration_frames=24)
    nodes["features"].update(overlap_deconvolution=True, overlap_distance_fwhm=1.6,
                             overlap_interference_mz="780.523, 780.546", overlap_baseline="linear",
                             overlap_width_factor=1.1, overlap_center_offset_ppm=-.5, overlap_audit_ppm=0.)
    for doc in (_reusable_workflow(graph, {}), parameters_file(graph, {})):
        loaded, *_ = _load_config(config_json(doc).encode(), workflow_template("cells"))
        for node in loaded["nodes"]:
            if node["kind"] == "eic":
                assert node["parameters"] == nodes[node["id"]]
        data = SimpleNamespace(uns={"processing_workflow": config_json(loaded)})
        st = SimpleNamespace(session_state=dict(input_path="processed.h5ad"))
        saved, _ = _preview_workflow_eic(st, data)
        assert saved.items() >= nodes["features"].items()
    nodes["features"]["overlap_width_min"] = 1.4
    with pytest.raises(ValueError, match="minimum calibration width"):
        _load_config(config_json(graph).encode(), graph)
    nodes["features"]["overlap_width_min"] = .9
    nodes["features"]["overlap_interference_mz"] = "760.6, NaN"
    with pytest.raises(ValueError, match="Invalid value"):
        _load_config(config_json(graph).encode(), graph)


def test_overlap_controls_preserve_independent_eic_parameters():
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
st.session_state.ui_language = "en"
page_data()
""", default_timeout=30).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()
    ref = "workflow_node_0_reference_eic_"
    feat = "workflow_node_0_features_"
    app.selectbox(key="workflow_selected").set_value("reference_eic").run()
    panel = next(p for p in app.get("popover") if p.key == ref + "more_settings")
    assert not panel.proto.popover.open
    assert not panel.checkbox(key=ref + "overlap_deconvolution").value
    app.checkbox(key=ref + "overlap_deconvolution").check().run()
    field = app.text_input(key=ref + "overlap_interference_mz")
    assert "single reference ion" in field.help
    field.set_value("760.63157").run()
    app.selectbox(key="workflow_selected").set_value("features").run()
    assert not app.checkbox(key=feat + "overlap_deconvolution").value
    app.checkbox(key=feat + "overlap_deconvolution").check().run()
    for name, default in FIT_DEFAULTS.items():
        widget = app.number_input if name in FIT_LIMITS else app.selectbox
        assert widget(key=feat + name).value == default
    app.number_input(key=feat + "overlap_shape_threshold").set_value(.005)
    app.number_input(key=feat + "overlap_center_offset_ppm").set_value(-.5)
    app.selectbox(key=feat + "overlap_baseline").set_value("linear").run()
    app.selectbox(key=feat + "overlap_peak_shape").set_value("gaussian").run()
    assert app.number_input(key=feat + "overlap_shape_threshold").disabled
    assert app.number_input(key=feat + "overlap_shape_smoothing").disabled
    app.selectbox(key=feat + "overlap_peak_shape").set_value("auto").run()
    assert app.number_input(key=feat + "overlap_shape_threshold").value == .005
    assert not app.number_input(key=feat + "overlap_shape_smoothing").disabled
    app.number_input(key=feat + "overlap_distance_fwhm").set_value(1.7).run()
    app.selectbox(key=feat + "extraction_method").set_value("window").run()
    assert any("fitted heights" in w.value for w in app.warning)
    params = feature_eic_settings(app.session_state.workflow_graph)[0]
    assert params["overlap_distance_fwhm"] == 1.7
    assert params["overlap_center_offset_ppm"] == -.5
    assert params["overlap_baseline"] == "linear"
    assert params["overlap_interference_mz"] == ""
    app.selectbox(key="workflow_selected").set_value("reference_eic").run()
    assert not app.exception
    assert app.text_input(key=ref + "overlap_interference_mz").value == "760.63157"
    assert app.number_input(key=ref + "overlap_distance_fwhm").value == 2.0
    assert app.number_input(key=ref + "overlap_center_offset_ppm").value == 0.
    assert app.selectbox(key=ref + "overlap_baseline").value == "constant"


def test_fit_controls_cover_limits_and_preserve_values_when_toggled():
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=30).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()
    app.selectbox(key="workflow_selected").set_value("features").run()
    key = "workflow_node_0_features_"
    toggle = key + "overlap_deconvolution"
    app.checkbox(key=toggle).check().run()
    for bound in (0, 1):
        for name, limits in FIT_LIMITS.items():
            app.number_input(key=key + name).set_value(limits[bound])
        app.run()
        assert not app.exception and not app.error
        params = feature_eic_settings(app.session_state.workflow_graph)[0]
        assert all(params[k] == bounds[bound] for k, bounds in FIT_LIMITS.items())
    app.checkbox(key=toggle).uncheck().run()
    app.checkbox(key=toggle).check().run()
    assert all(app.number_input(key=key + k).value == bounds[1] for k, bounds in FIT_LIMITS.items())
    app.number_input(key=key + "overlap_calibration_frames").set_value(1).run()
    assert any("最少标定峰数" in item.value for item in app.warning)


def test_preview_reuses_overlap_controls(monkeypatch):
    import pandas as pd

    passed = {}

    def capture(*args, **kwargs):
        passed.update(kwargs)
        return pd.DataFrame(), None

    monkeypatch.setattr("scMM.analysis.cell_detection_preview", capture)
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_preview
from scMM.processing_graph import workflow_template
_state(st)
graph = workflow_template("cells")
params = next(n["parameters"] for n in graph["nodes"] if n["id"] == "features")
params.update(overlap_deconvolution=True, overlap_distance_fwhm=1.6, overlap_interference_mz="780.5",
              overlap_width_factor=1.02, overlap_peak_shape="empirical")
st.session_state.workflow_graph = graph
page_preview()
""", default_timeout=30).run()
    assert any("重叠峰联合定量" in w.value for w in app.caption)
    app.checkbox(key="preview_custom_eic").check().run()
    assert not app.exception
    assert app.checkbox(key="preview_eic_overlap_deconvolution").value
    assert app.number_input(key="preview_eic_overlap_distance_fwhm").value == 1.6
    assert app.text_input(key="preview_eic_overlap_interference_mz").value == "780.5"
    assert app.number_input(key="preview_eic_overlap_width_factor").value == 1.02
    assert app.selectbox(key="preview_eic_overlap_peak_shape").value == "empirical"
    app.number_input(key="preview_eic_overlap_width_min").set_value(1.3).run()
    assert any("标定峰宽比下限" in message.value for message in app.error)
    app.number_input(key="preview_eic_overlap_width_max").set_value(1.4).run()
    assert not app.error
    cell = next(p for p in app.get("popover") if p.key == "cell_preview_more_settings")
    assert not cell.proto.popover.open and cell.checkbox(key="cell_preview_overlap_deconvolution").value
    cell.number_input(key="cell_preview_overlap_width_factor").set_value(.96)
    cell.text_input(key="cell_preview_overlap_interference_mz").set_value("734.6012").run()
    next(b for b in app.button if b.label == "运行细胞提取预览").click().run()
    assert not app.exception and not app.error
    assert passed["overlap_deconvolution"]
    assert passed["overlap_interference_mz"] == "734.6012"
    assert passed["overlap_width_factor"] == .96 and passed["overlap_peak_shape"] == "empirical"
    assert app.number_input(key="preview_eic_overlap_width_factor").value == 1.02
    assert app.text_input(key="preview_eic_overlap_interference_mz").value == "780.5"
