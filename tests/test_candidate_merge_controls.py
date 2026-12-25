import pytest
from streamlit.testing.v1 import AppTest

from scMM.processing_graph import config_json, parameters_file, workflow_template
from scMM.workflow_ui import _load_config, _reusable_workflow


def _editor(language):
    app = AppTest.from_string(f"""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
st.session_state.ui_language = {language!r}
page_data()
""", default_timeout=30).run()
    app.radio[0].set_value(app.radio[0].options[2]).run()
    return app


@pytest.mark.parametrize("template,language,enabled", [("union", "en", True), ("independent", "zh_CN", False)])
def test_candidate_merge_toggle_and_saved_settings(template, language, enabled):
    app = _editor(language)
    app.selectbox(key="workflow_template_choice").set_value(template).run()
    app.button(key="workflow_apply_template").click().run()
    app.selectbox(key="workflow_selected").set_value("spectrum").run()
    prefix = f"workflow_node_{app.session_state.workflow_generation}_spectrum_"
    toggle = prefix + "merge_file_candidates"
    ppm = prefix + "feature_merge_ppm"
    assert app.checkbox(key=toggle).value is enabled
    assert any(field.key == ppm for field in app.number_input) is enabled
    assert ("shared" if language == "en" else "共用") in app.checkbox(key=toggle).help
    if not enabled:
        app.checkbox(key=toggle).check().run()
    field = app.number_input(key=ppm)
    assert ("Candidate m/z" if language == "en" else "候选 m/z") in field.label
    assert ("output node" if language == "en" else "输出节点") in field.help
    field.set_value(4.5).run()
    app.checkbox(key=toggle).uncheck().run()
    assert all(field.key != ppm for field in app.number_input)
    app.checkbox(key=toggle).check().run()
    assert app.number_input(key=ppm).value == 4.5
    app.selectbox(key="workflow_selected").set_value("output").run()
    assert not app.exception
    graph = app.session_state.workflow_graph
    for doc in (_reusable_workflow(graph, {}), parameters_file(graph, {})):
        loaded, *_ = _load_config(config_json(doc).encode(), workflow_template("independent"))
        values = {n["id"]: n["parameters"] for n in loaded["nodes"]}
        assert values["spectrum"]["merge_file_candidates"] is True
        assert values["spectrum"]["feature_merge_ppm"] == 4.5
        assert values["output"]["feature_merge_ppm"] == 10.0


def test_new_per_file_node_defaults_to_independent_candidates():
    app = _editor("zh_CN")
    app.selectbox(key="workflow_node_kind").set_value("sum_file_spectra").run()
    app.button(key="workflow_add_node").click().run()
    assert not app.exception
    selected = app.session_state.workflow_selected
    prefix = f"workflow_node_{app.session_state.workflow_generation}_{selected}_"
    assert not app.checkbox(key=prefix + "merge_file_candidates").value
    assert all(field.key != prefix + "feature_merge_ppm" for field in app.number_input)
