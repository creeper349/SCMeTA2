import pytest
from streamlit.testing.v1 import AppTest

from scMM.i18n import translate
from scMM.processing_graph import (
    WORKFLOW_TEMPLATES, config_json, parameters_file, read_workflow, resolve_node_settings, workflow_template,
)
from scMM.workflow_ui import _load_config, _reusable_workflow


@pytest.mark.parametrize("template", WORKFLOW_TEMPLATES)
def test_compute_threads_round_trip_for_legacy_workflows(template):
    graph = resolve_node_settings(workflow_template(template), {})
    expected = {}
    for node in graph["nodes"]:
        params = node["parameters"]
        if node["kind"] in {"sum_spectra", "sum_file_spectra", "pick_mz", "eic", "denoise"}:
            assert params["compute_threads"] == 1
            params["compute_threads"] = len(expected) * 2
        else:
            assert "compute_threads" not in params
        if node["kind"] == "denoise":
            assert params["denoise_execution"] == "auto"
            params["denoise_execution"] = "inline"
        expected[node["id"]] = params
    for doc in (_reusable_workflow(graph, {}), parameters_file(graph, {})):
        loaded, *_ = _load_config(config_json(doc).encode(), workflow_template(template))
        assert {n["id"]: n["parameters"] for n in loaded["nodes"]} == expected


@pytest.mark.parametrize("key, value", [
    *(("compute_threads", v) for v in [-1, True, 1.5, None, "auto", 2**53]),
    *(("denoise_execution", v) for v in [True, "serial", [], None]),
])
def test_invalid_parallel_settings_rejected(key, value):
    graph = workflow_template("cells")
    next(n for n in graph["nodes"] if n["id"] == "denoise")["parameters"][key] = value
    with pytest.raises(ValueError, match=key):
        read_workflow(graph)
    with pytest.raises(ValueError, match=key):
        _load_config(config_json(parameters_file(graph, {})).encode(), workflow_template("cells"))


def test_compute_threads_independent_of_file_workers_and_node():
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=30).run()
    mode = app.radio(key="data_input_mode_widget")
    mode.set_value(mode.options[1]).run()

    def select(node):
        app.selectbox(key="workflow_selected").set_value(node).run()
        return app.selectbox(key=f"workflow_node_0_{node}_thread_mode")

    def settings(node):
        return next(n["parameters"] for n in app.session_state.workflow_graph["nodes"] if n["id"] == node)

    select("features").set_value("manual").run()
    app.number_input(key="workflow_node_0_features_compute_threads").set_value(4).run()
    assert settings("features")["compute_threads"] == 4
    assert settings("features")["file_workers"] == 1
    select("candidates").set_value("auto").run()
    assert settings("candidates")["compute_threads"] == 0
    assert select("features").value == "manual"
    assert app.number_input(key="workflow_node_0_features_compute_threads").value == 4
    app.radio(key=mode.key).set_value(mode.options[2]).run()
    select("denoise").set_value("auto").run()
    app.selectbox(key="workflow_node_0_denoise_file_mode").set_value("manual").run()
    app.selectbox(key="workflow_node_0_denoise_denoise_execution").set_value("separate").run()
    assert settings("denoise")["denoise_execution"] == "separate"
    assert settings("denoise")["compute_threads"] == 0
    assert settings("denoise")["file_workers"] == 2
    assert not app.exception
    app.session_state.ui_language = "en"
    app.run()
    assert app.selectbox(key="workflow_node_0_denoise_thread_mode").label == "Compute threads"
    assert app.selectbox(key="workflow_node_0_denoise_denoise_execution").value == "separate"
    assert settings("denoise")["compute_threads"] == 0
    assert not app.exception


@pytest.mark.parametrize(("detail", "wording"), [
    ("2 个文件 · 2 个工作进程 · 每进程计算线程上限 2", "2 files · 2 worker processes · up to 2 compute threads per process"),
    ("计算线程上限 6", "Compute thread limit 6"),
    ("就地降噪 · 每进程计算线程上限 2", "In-process denoising · up to 2 compute threads per process"),
    ("独立降噪 · 每进程计算线程上限 2", "Separate denoising · up to 2 compute threads per process"),
    ("首文件 TIC 预取", "Prefetching the first file’s TIC"),
    ("1.raw · EIC 已就绪，开始就地降噪", "1.raw · EIC ready, starting in-process denoising"),
])
def test_localized_thread_messages_in_workflow_progress(detail, wording):
    line = f"[features] 特征 EIC: 23/100 · {detail}"
    assert translate(line, "zh_CN") == line
    assert translate(line, "en") == f"[features] Feature EIC: 23/100 · {wording}"
    assert translate(f"⏳ CyESI 峰提取 · 45% · {line}", "en") == f"⏳ CyESI peak extraction · 45% · [features] Feature EIC: 23/100 · {wording}"
