"""Trial output is bound to the workflow and data that produced it."""

import json

import pytest
from streamlit.testing.v1 import AppTest
from test_lockmass_eic import acquisition
from test_trial_comparison import trial_graph

from scMM.trial_ions import _acquisition


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    path = tmp_path / "first.mzML"
    acquisition(path, drift=0)
    ui = AppTest.from_string(
        """
import streamlit as st
from scMM.webapp import _state, page_optimization
_state(st)
page_optimization()
""",
        default_timeout=45,
    ).run()
    ui.text_area(key="trial_paths").set_value(str(path)).run()
    ui.file_uploader(key="trial_workflow_upload_config").set_value(
        ("method.json", json.dumps(trial_graph()).encode(), "application/json")
    ).run()
    ui.button(key="workflow_load_config").click().run()
    ui.button(key="trial_run").click().run()
    ui.radio(key="trial_view").set_value("参数比较").run()
    ui.button(key="trial_compare").click().run()
    assert not ui.exception and not ui.error
    ui.radio(key="trial_view").set_value("流程试算").run()
    return ui


def _check_pending(app):
    assert app.session_state.trial_draft.result_is_stale
    for view in ("试算质控", "参数比较"):
        app.radio(key="trial_view").set_value(view).run()
        assert not app.exception and not app.error
        assert not app.metric
        assert {b.key for b in app.button}.isdisjoint({"trial_compare", "trial_pin", "trial_apply_grid"})
        assert any(b.key == "trial_return_setup" for b in app.button)


def test_change_file_updates_control_range_and_preserves_old_trial_on_revert(app, tmp_path, monkeypatch):
    draft = app.session_state.trial_draft
    old = draft.paths
    previous = draft.grid.copy()
    new = tmp_path / "second.mzXML"
    new.write_text('<mzXML><scan msLevel="1" lowMz="400" highMz="1100" polarity="-"/></mzXML>')
    monkeypatch.setattr("scMM.file.dialogs.choose_data_paths", lambda: [str(new)])
    app.button(key="trial_pick").click().run()
    assert app.multiselect(key="trial_files").value == [str(new)]
    _check_pending(app)
    app.radio(key="trial_view").set_value("对照离子").run()
    assert _acquisition(draft) == ({}, "-", (400.0, 1100.0))
    assert "status" not in app.dataframe[0].value
    assert {i["polarity"] for i in draft.ions} == {"-"}
    app.radio(key="trial_view").set_value("流程试算").run()
    app.text_area(key="trial_paths").set_value(old).run()
    app.radio(key="trial_view").set_value("参数比较").run()
    assert not app.exception and not app.error and not draft.result_is_stale
    assert any(b.key == "trial_apply_grid" for b in app.button)
    assert previous.equals(draft.grid)


def test_change_parameters_and_rerun(app):
    draft = app.session_state.trial_draft
    app.selectbox(key="trial_workflow_selected").set_value("denoise").run()
    next(n for n in app.number_input if n.key.endswith("_feature_snr")).set_value(4.0).run()
    _check_pending(app)
    app.button(key="trial_return_setup").click().run()
    assert next(n for n in app.number_input if n.key.endswith("_feature_snr")).value == 4.0
    app.button(key="trial_run").click().run()
    assert not app.exception and not app.error and not draft.result_is_stale
    assert "grid" not in draft and "comparison" not in draft
    app.radio(key="trial_view").set_value("参数比较").run()
    assert any(b.key == "trial_compare" for b in app.button)


def test_range_asset_and_display_changes(app):
    draft = app.session_state.trial_draft
    draft.workflow_graph["name"] = "rename"
    draft.workflow_graph["nodes"][0]["x"] += 5
    assert not draft.result_is_stale
    draft.workflow_assets["x"] = ("test.csv", b"mz\n200")
    assert draft.result_is_stale
    draft.workflow_assets.clear()
    app.radio(key="trial_range_mode").set_value("前 5 分钟").run()
    _check_pending(app)


def test_missing_pulse_has_actionable_warning(app):
    draft = app.session_state.trial_draft
    draft.result["warning"] = "No confirmed cell frames are available for the summed spectrum."
    draft.result["files"][draft.path].pop("intensity")
    app.radio(key="trial_view").set_value("参数比较").run()
    assert not app.exception
    assert any("参考 m/z" in item.value and "参考 SNR" in item.value for item in app.warning)
    assert not any("节点预览" in item.value for item in app.info)
