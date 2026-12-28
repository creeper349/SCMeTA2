import json
from copy import deepcopy

from streamlit.testing.v1 import AppTest

from scMM.trial_metrics import thresholds
from scMM.trial_ui import _pair_changes
from test_lockmass_eic import acquisition
from test_trial_comparison import trial_graph


def test_comparison_ignores_layout_and_detects_parameter_changes():
    first = {"graph": trial_graph()}
    second = deepcopy(first)
    second["graph"]["nodes"][0]["x"] += 8
    second["graph"]["name"] = "moved"
    assert not _pair_changes(first, second)
    output = next(n for n in second["graph"]["nodes"] if n["kind"] == "quantify")
    output["parameters"]["feature_enrichment_min"] = 0.06
    changes = _pair_changes(first, second)
    assert len(changes) == 1
    assert (changes[0]["A"], changes[0]["B"]) == ("0.1", "0.06")


def test_two_completed_trials_can_be_pinned_changed_replaced_and_released(tmp_path):
    path = tmp_path / "signals.mzML"
    acquisition(path, drift=0)
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_optimization
_state(st)
page_optimization()
""", default_timeout=45).run()
    app.text_area(key="trial_paths").set_value(str(path)).run()
    app.file_uploader(key="trial_workflow_upload_config").set_value(
        ("test.json", json.dumps(trial_graph()).encode(), "application/json")
    ).run()
    app.button(key="workflow_load_config").click().run()
    app.button(key="trial_run").click().run()
    app.radio(key="trial_view").set_value("参数比较").run()
    app.radio(key="trial_scan_mode").set_value("完整流程 A/B").run()
    assert not app.exception and not app.error
    draft = app.session_state.trial_draft
    app.button(key="trial_pin").click().run()
    assert draft.baseline_manual and draft.baseline[1] is draft.result["files"]
    assert app.button(key="trial_pin").disabled
    assert not app.metric and not app.dataframe
    app.button(key="trial_pair_edit").click().run()
    assert draft.pair_pending and draft.view == "流程试算"
    app.selectbox(key="trial_workflow_selected").set_value("output").run()
    field = next(w for w in app.number_input if w.key.endswith("_feature_enrichment_min"))
    field.set_value(.06).run()
    app.button(key="trial_run").click().run()
    assert not app.exception and not app.error
    assert draft.view == "参数比较" and draft.scan_mode == "完整流程 A/B"
    assert thresholds(draft.baseline[0]["graph"])[2] == .1
    assert thresholds(draft.current["graph"])[2] == .06
    assert app.metric and set(app.dataframe[0].value.columns) >= {"A", "B"}
    assert "B − A" in app.dataframe[1].value
    app.button(key="trial_pin").click().run()
    assert thresholds(draft.baseline[0]["graph"])[2] == .06
    assert not app.metric
    app.button(key="trial_pair_release").click().run()
    assert "baseline" not in draft and "baseline_manual" not in draft
    assert "result" in draft and not app.error and not app.exception
