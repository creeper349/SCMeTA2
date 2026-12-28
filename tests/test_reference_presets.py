import json

import pytest
from streamlit.testing.v1 import AppTest

from scMM import workflow_ui
from scMM.processing_graph import config_json
from scMM.workflows import parse_reference_mz
from test_processing_graph import enter_reference


EXPECTED = {
    "PC 36:8": 774.506832,
    "PC 34:2": 758.569432,
    "PC 34:1": 760.585082,
    "DGTS 34:3": 734.592930,
    "叶绿素 a": 893.542590,
}


def _app(page, language="zh_CN"):
    app = AppTest.from_string(f"""
import streamlit as st
from scMM.i18n import language_selector
from scMM.webapp import _state, {page}
_state(st)
st.session_state.setdefault("_preferred_language", {language!r})
language_selector(st)
{page}()
""", default_timeout=30).run()
    if page == "page_data":
        app.radio(key="data_input_mode_widget").set_value("处理单个 mzML / mzXML / RAW 文件").run()
    assert not app.exception and not app.error
    return app


def _mass(graph, node):
    return next(n for n in graph["nodes"] if n["id"] == node)["parameters"]["reference_mz"]


@pytest.mark.parametrize("trial, language", [(False, "zh_CN"), (True, "en")])
def test_reference_node_and_workflow_round_trip(monkeypatch, trial, language):
    saved = []

    def save(graph):
        saved.append(config_json(graph))
        return saved[-1]

    monkeypatch.setattr(workflow_ui, "config_json", save)
    app = _app("page_optimization" if trial else "page_data", language)
    prefix = "trial_" if trial else ""
    selector = prefix + "workflow_selected"
    app.selectbox(key=selector).set_value("reference").run()
    display = next(x for x in app.selectbox if x.key.endswith("_reference_reference_mz"))
    key = display.key
    assert display.proto.accept_new_options
    assert not any(x.key == key + "_preset" for x in app.selectbox)
    assert not any(x.key == key for x in app.number_input)
    labels = [
        f"{'Chlorophyll a' if trial and name == '叶绿素 a' else name} · {mz:.6f}"
        for name, mz in EXPECTED.items()
    ]
    assert set(labels) <= set(display.options)
    for label, mass in zip(labels, EXPECTED.values()):
        app.selectbox(key=key).set_value(label).run()
        assert _mass(json.loads(saved[-1]), "reference") == mass
    method = saved[-1]
    enter_reference(app.selectbox(key=key), "893.5417")
    assert float(app.selectbox(key=key).value) == 893.5417
    assert _mass(json.loads(saved[-1]), "reference") == 893.5417
    app.file_uploader(key=prefix + "workflow_upload_config").set_value(
        ("method.json", method.encode(), "application/json")
    ).run()
    app.button(key="workflow_load_config").click().run()
    app.selectbox(key=selector).set_value("reference").run()
    reloaded = next(x for x in app.selectbox if x.key.endswith("_reference_reference_mz"))
    assert reloaded.value == labels[-1]
    if trial:
        assert "workflow_graph" not in app.session_state
        app.button(key="trial_apply_draft").click().run()
    assert _mass(app.session_state.workflow_graph, "reference") == EXPECTED["叶绿素 a"]
    assert not app.error and not app.exception


def test_direct_cell_reference_list_and_manual_edit():
    app = _app("page_data")
    app.selectbox(key="workflow_template_choice").set_value("all").run()
    app.button(key="workflow_apply_template").click().run()
    app.selectbox(key="workflow_selected").set_value("cells").run()
    key = next(x.key for x in app.multiselect if x.key.endswith("_cells_reference_mz"))
    assert not any((w.key or "").endswith("_reference_mode") for w in app.selectbox)
    assert "reference_mode" not in next(n["parameters"] for n in app.session_state.workflow_graph["nodes"]
                                        if n["id"] == "cells")
    assert app.multiselect(key=key).proto.accept_new_options
    assert not any(x.key == key for x in app.text_area)
    app.multiselect(key=key).set_value(["PC 34:1 · 760.585082", "PC 34:2 · 758.569432"]).run()
    assert not any((w.key or "").endswith("_reference_mode") for w in app.selectbox)
    assert any("细胞窗口逻辑运算" in note.value for note in app.caption)
    assert parse_reference_mz(_mass(app.session_state.workflow_graph, "cells")) == [760.585082, 758.569432]
    app.multiselect(key=key).set_value(["893.5417", "DGTS 34:3 · 734.592930"]).run()
    app.selectbox(key="workflow_selected").set_value("denoise").run()
    app.selectbox(key="workflow_selected").set_value("cells").run()
    assert parse_reference_mz(_mass(app.session_state.workflow_graph, "cells")) == [893.5417, 734.59293]
    assert not app.exception and not app.error


def test_chlorophyll_keeps_reference_mass_after_language_switch():
    app = _app("page_optimization")
    app.selectbox(key="trial_workflow_selected").set_value("reference").run()
    display = next(x for x in app.selectbox if x.key.endswith("_reference_reference_mz"))
    display.set_value("叶绿素 a · 893.542590").run()
    app.selectbox(key="ui_language").set_value("en").run()
    assert not app.exception and not app.error
    assert "Chlorophyll a · 893.542590" in app.selectbox(key=display.key).options
    assert _mass(app.session_state.trial_draft.workflow_graph, "reference") == 893.542590


def test_raw_preview_reference_widgets_are_independent():
    app = _app("page_preview")
    targets = ["PC 36:8 · 774.506832", "DGTS 34:3 · 734.592930"]
    app.multiselect(key="preview_references").set_value(targets).run()
    app.multiselect(key="cell_preview_refs").set_value(["叶绿素 a · 893.542590"]).run()
    assert app.multiselect(key="cell_preview_refs").value == ["叶绿素 a · 893.542590"]
    app.selectbox(key="ui_language").set_value("en").run()
    assert not app.exception and not app.error
    assert app.multiselect(key="cell_preview_refs").value[0].endswith("893.542590")
    app.multiselect(key="cell_preview_refs").set_value(["893.5417", "874.7863"]).run()
    assert not any(w.key == "cell_preview_mode" for w in app.selectbox)
    assert app.multiselect(key="cell_preview_refs").value == ["893.5417", "874.7863"]
    assert app.multiselect(key="preview_references").value == targets
    assert not app.exception and not app.error
