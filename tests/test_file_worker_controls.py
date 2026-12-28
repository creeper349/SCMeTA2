import pytest
from streamlit.testing.v1 import AppTest

from scMM.processing_graph import (
    WORKFLOW_TEMPLATES, config_json, parameters_file, read_workflow, resolve_node_settings, workflow_template,
)
from scMM.workflow_ui import _load_config, _reusable_workflow, _single_file_input


@pytest.mark.parametrize("template", WORKFLOW_TEMPLATES)
def test_file_workers_default_to_serial_and_are_saved_per_node(template):
    graph = resolve_node_settings(workflow_template(template), {})
    expected = {}
    for node in graph["nodes"]:
        params = node["parameters"]
        if node["kind"] in {"sum_spectra", "sum_file_spectra", "eic", "denoise"}:
            assert params["file_workers"] == 1
            params["file_workers"] = expected[node["id"]] = len(expected) * 2
        else:
            assert "file_workers" not in params
    for document in (_reusable_workflow(graph, {}), parameters_file(graph, {})):
        loaded, *_ = _load_config(config_json(document).encode(), workflow_template(template))
        assert {n["id"]: n["parameters"]["file_workers"] for n in loaded["nodes"]
                if "file_workers" in n["parameters"]} == expected


@pytest.mark.parametrize("value", [-1, True, 1.5, None, "auto", 2**53])
def test_file_worker_limit_rejects_invalid_values(value):
    graph = workflow_template("cells")
    next(n for n in graph["nodes"] if n["id"] == "features")["parameters"]["file_workers"] = value
    with pytest.raises(ValueError, match="file_workers"):
        read_workflow(graph)
    with pytest.raises(ValueError, match="file_workers"):
        _load_config(config_json(parameters_file(graph, {})).encode(), workflow_template("cells"))


def test_single_file_hint_follows_the_frame_source_of_each_node():
    graph = workflow_template("cells")
    graph["nodes"].append({"id": "one_source", "kind": "frames", "parameters": {"files": ["one.RAW"]}})
    for edge in graph["connections"]:
        if edge["target"] == "features" and edge["port"] == "frames":
            edge["source"] = "one_source"
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert _single_file_input(graph, nodes, "features")
    assert _single_file_input(graph, nodes, "denoise")
    assert not _single_file_input(graph, nodes, "reference_eic")
    assert not _single_file_input(graph, nodes, "spectrum")


def test_editor_updates_parallel_settings_on_individual_nodes():
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=30).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()

    def select(node):
        app.selectbox(key="workflow_selected").set_value(node).run()
        return app.selectbox(key=f"workflow_node_0_{node}_file_mode")

    def counts():
        return {n["id"]: n["parameters"].get("file_workers") for n in app.session_state.workflow_graph["nodes"]}

    app.selectbox(key="workflow_selected").set_value("features").run()
    assert not any(w.key == "workflow_node_0_features_file_mode" for w in app.selectbox)
    app.radio[0].set_value(app.radio[0].options[2]).run()
    selector = select("features")
    assert selector.value == "off"
    selector.set_value("manual").run()
    app.number_input(key="workflow_node_0_features_file_workers").set_value(3).run()
    assert counts()["features"] == 3
    app.radio[0].set_value(app.radio[0].options[1]).run()
    assert not any(w.key == "workflow_node_0_features_file_mode" for w in app.selectbox)
    app.radio[0].set_value(app.radio[0].options[2]).run()
    assert select("features").value == "manual"
    assert counts()["features"] == 3
    select("reference_eic").set_value("auto").run()
    assert counts()["reference_eic"] == 0
    select("spectrum").set_value("auto").run()
    select("denoise").set_value("manual").run()
    assert counts()["spectrum"] == 0 and counts()["denoise"] == 2
    assert select("features").value == "manual"
    assert app.number_input(key="workflow_node_0_features_file_workers").value == 3
    select("features").set_value("off").run()
    assert counts()["features"] == 1 and counts()["reference_eic"] == 0
    assert not app.exception
