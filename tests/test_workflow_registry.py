import json
from pathlib import Path

import numpy as np
import pytest

from scMM.background import BackgroundJob, run_processing_job
from scMM.file.trial import run_trial
from scMM.plugins import PluginRegistry
from scMM.processing_graph import config_json, execution_order, read_workflow, workflow_template
from scMM.workflow.registry import available, verify
from scMM.workflow_ui import _load_config, _reusable_workflow
from scMM.workflows import ProcessingConfig, run_processing
from test_lockmass_eic import acquisition


ZIP = Path(__file__).parents[1] / "examples/workflow_plugins/spectral_tools.zip"


def smooth_workflow():
    graph = workflow_template(modern=True)
    graph["nodes"].append(dict(id="smooth", kind="spectral_tools.smooth", x=0, y=0, parameters={"sigma": 1.}))
    next(w for w in graph["connections"] if w["target"] == "candidates")["source"] = "smooth"
    graph["connections"].append(dict(source="spectrum", target="smooth", port="spectrum"))
    params = {node["id"]: node["parameters"] for node in graph["nodes"]}
    params["denoise"]["algorithms"] = {"noise": {"id": "spectral_tools.mad", "parameters": {"floor": 2.}}}
    return graph


def test_method_preserves_ports_when_plugin_missing_and_reports_version():
    registry = PluginRegistry()
    registry.load(ZIP.read_bytes())
    with registry.activate():
        graph = smooth_workflow()
        method = _reusable_workflow(graph, {})
        encoded = config_json(method).encode()
    assert b"__init__" not in encoded and b"archive" not in encoded
    with PluginRegistry().activate():
        loaded, *_ = _load_config(encoded, {})
        assert loaded["connections"] == graph["connections"]
        assert loaded["nodes"] == method["nodes"]
        with pytest.raises(ValueError, match="spectral_tools"):
            verify(execution_order(loaded), loaded)
    with registry.activate():
        verify(execution_order(loaded), loaded)
        loaded["extensions"]["node/spectral_tools.smooth"]["version"] = "0.1"
        with pytest.raises(ValueError, match="0.1"):
            verify(execution_order(loaded), loaded)
    registry.remove("spectral_tools")


def test_plugin_survives_gui_task_and_isolated_process(tmp_path):
    source = tmp_path / "source.mzML"
    acquisition(source, drift=0)
    registry = PluginRegistry()
    registry.load(ZIP.read_bytes())
    cfg = ProcessingConfig(str(source), str(tmp_path / "result.h5ad"), [200.], mz_min=198., mz_max=212.,
                           cell_threshold=3., ms_peak_snr_threshold=0., baseline_window=9, noise_window=11,
                           feature_snr=3., reference_snr_threshold=3.)
    with registry.activate():
        graph = read_workflow(json.loads(config_json(smooth_workflow())))
        trial = run_trial(cfg, graph)
        cached = run_trial(cfg, graph, previous=trial)
        assert "smooth" in cached["reused"]
        graph["nodes"][-1]["parameters"]["sigma"] = 1.5
        fresh = run_trial(cfg, graph, previous=trial)
        assert "smooth" not in fresh["reused"] and "candidates" not in fresh["reused"]
        expected, _, _ = run_processing(cfg, workflow=graph)
        job = BackgroundJob(lambda progress: run_processing_job(cfg, workflow=graph, progress_callback=progress))
    with PluginRegistry().activate():
        assert not available("node")
        job.start()
        assert job.done.wait(60)
        assert not job.error, job.traceback
        result, _, _ = job.result
        np.testing.assert_array_equal(expected.X, result.X)
        assert "smooth" in result.uns["workflow_preview"]
        assert "node/spectral_tools.smooth" in json.loads(result.uns["processing_workflow"])["extensions"]
    registry.remove("spectral_tools")


def test_editor_registers_extension_and_keeps_settings():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string("""
import streamlit as st
from pathlib import Path
from scMM.webapp import _state, page_data
from scMM.plugin_ui import registry
_state(st)
plugins = registry(st)
if not plugins.plugins:
    plugins.load(Path(%r).read_bytes())
page_data()
""" % str(ZIP), default_timeout=30).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()
    app.selectbox(key="workflow_selected").set_value("features").run()
    app.selectbox(key="workflow_node_0_features_algorithm_eic").set_value("spectral_tools.gaussian").run()
    app.number_input(key="workflow_node_0_features_eic_spectral_tools.gaussian_sigma_ppm").set_value(4.).run()
    app.selectbox(key="workflow_node_kind").set_value("spectral_tools.smooth").run()
    app.button(key="workflow_add_node").click().run()
    graph = app.session_state.workflow_graph
    assert not app.exception
    assert graph["nodes"][-1]["kind"] == "spectral_tools.smooth"
    params = {node["id"]: node["parameters"] for node in graph["nodes"]}
    assert params["features"]["algorithms"]["eic"]["parameters"]["sigma_ppm"] == 4.
    assert "node/spectral_tools.smooth" in graph["extensions"]
    app.session_state.plugin_registry.remove("spectral_tools")
