import pytest
from streamlit.testing.v1 import AppTest

from scMM.i18n import translate
from scMM.processing_graph import (
    WORKFLOW_TEMPLATES, config_json, parameters_file, read_workflow, resolve_node_settings, workflow_template,
)
from scMM.workflow_ui import _load_config, _reusable_workflow


@pytest.mark.parametrize("template", WORKFLOW_TEMPLATES)
def test_compute_threads_default_to_auto_and_round_trip(template):
    graph = resolve_node_settings(workflow_template(template), {})
    expected = {}
    for node in graph["nodes"]:
        params = node["parameters"]
        if node["kind"] in {"sum_spectra", "sum_file_spectra", "pick_mz", "eic", "denoise"}:
            assert params["compute_threads"] == 0
            params["compute_threads"] = 1 if node["id"] == "spectrum" else len(expected) * 2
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
        return app.toggle(key=f"workflow_node_0_{node}_thread_enabled")

    def settings(node):
        return next(n["parameters"] for n in app.session_state.workflow_graph["nodes"] if n["id"] == node)

    for node in ("reference_eic", "spectrum", "candidates", "features", "denoise"):
        assert settings(node)["compute_threads"] == 0
    assert select("features").value
    app.selectbox(key="workflow_node_0_features_thread_mode").set_value("manual").run()
    app.number_input(key="workflow_node_0_features_compute_threads").set_value(4).run()
    assert settings("features")["compute_threads"] == 4
    assert settings("features")["file_workers"] == 1
    select("features").set_value(False).run()
    assert settings("features")["compute_threads"] == 1
    assert settings("reference_eic")["compute_threads"] == 0
    assert "workflow_node_0_features_thread_mode" not in [w.key for w in app.selectbox]
    select("candidates").set_value(False).run()
    assert settings("candidates")["compute_threads"] == 1
    assert not select("features").value
    app.toggle(key="workflow_node_0_features_thread_enabled").set_value(True).run()
    assert settings("features")["compute_threads"] == 4
    assert app.selectbox(key="workflow_node_0_features_thread_mode").value == "manual"
    assert app.number_input(key="workflow_node_0_features_compute_threads").value == 4
    select("candidates").set_value(True).run()
    assert settings("candidates")["compute_threads"] == 0
    app.radio(key=mode.key).set_value(mode.options[2]).run()
    assert select("denoise").value
    app.selectbox(key="workflow_node_0_denoise_file_mode").set_value("manual").run()
    app.selectbox(key="workflow_node_0_denoise_denoise_execution").set_value("separate").run()
    assert settings("denoise")["denoise_execution"] == "separate"
    assert settings("denoise")["compute_threads"] == 0
    assert settings("denoise")["file_workers"] == 2
    assert not app.exception
    app.session_state.ui_language = "en"
    app.run()
    assert app.toggle(key="workflow_node_0_denoise_thread_enabled").label == "Multithreading"
    assert app.selectbox(key="workflow_node_0_denoise_thread_mode").label == "Compute threads"
    assert app.selectbox(key="workflow_node_0_denoise_denoise_execution").value == "separate"
    assert settings("denoise")["compute_threads"] == 0
    app.toggle(key="workflow_node_0_denoise_thread_enabled").set_value(False).run()
    assert settings("denoise")["compute_threads"] == 1
    assert settings("denoise")["file_workers"] == 2
    app.selectbox(key="workflow_node_kind").set_value("sum_file_spectra").run()
    app.button(key="workflow_add_node").click().run()
    node = app.session_state.workflow_selected
    assert settings(node)["compute_threads"] == 0
    assert app.toggle(key=f"workflow_node_0_{node}_thread_enabled").value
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
