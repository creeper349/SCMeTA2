import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyopenms as oms
import pytest
from streamlit.testing.v1 import AppTest

from scMM.analysis import cell_detection_preview
from scMM.file._acceleration import native_kernels
from scMM.i18n import translate
from scMM.processing_graph import config_json, parameters_file, resolve_node_settings, workflow_template
from scMM.webapp import _parameter, _preview_workflow_eic
from scMM.workflow_ui import FIELDS, _load_config, _read_defaults, _reusable_workflow
from scMM.workflows import ProcessingConfig, run_processing
from test_lockmass_eic import spectrum


def _settings(graph):
    return {n["id"]: n["parameters"] for n in graph["nodes"]}


@pytest.mark.parametrize("old,expected", [(True, "half_height"), (False, "full")])
@pytest.mark.parametrize("parameters_only", [False, True])
def test_legacy_pulse_option_migrates_without_height_warning(old, expected, parameters_only):
    graph = workflow_template("cells")
    _settings(graph)["cells"]["trim_half_height"] = old
    doc = parameters_file(graph, {}) if parameters_only else graph
    loaded, *_, warning = _load_config(json.dumps(doc).encode(), workflow_template("cells"))
    assert not warning
    saved = _reusable_workflow(resolve_node_settings(loaded, _read_defaults(_parameter)), {})
    assert _settings(saved)["cells"]["cell_region"] == expected
    assert "trim_half_height" not in config_json(saved)
    assert _settings(saved)["denoise"]["feature_aggregation"] == "max"


def test_region_and_aggregation_editor_preserves_aggregation_when_single_frame():
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=30).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()

    def select(node, field):
        app.selectbox(key="workflow_selected").set_value(node).run()
        return app.selectbox(key=f"workflow_node_{app.session_state.workflow_generation}_{node}_{field}")

    assert select("cells", "cell_region").value == "half_height"
    assert select("denoise", "feature_aggregation").value == "max"
    select("denoise", "feature_aggregation").set_value("sum").run()
    select("cells", "cell_region").set_value("apex").run()
    app.selectbox(key="workflow_selected").set_value("denoise").run()
    assert not any((widget.key or "").endswith("_feature_aggregation") for widget in app.selectbox)
    assert any("仅保留参考峰顶帧" in caption.value for caption in app.caption)
    assert _settings(app.session_state.workflow_graph)["denoise"]["feature_aggregation"] == "sum"
    select("cells", "cell_region").set_value("full").run()
    assert select("denoise", "feature_aggregation").value == "sum"
    select("denoise", "feature_aggregation").set_value("reference").run()
    saved = _reusable_workflow(app.session_state.workflow_graph, {})
    app.file_uploader(key="workflow_upload_config").set_value(("method.json", config_json(saved).encode(),
                                                              "application/json")).run()
    app.button(key="workflow_load_config").click().run()
    assert select("cells", "cell_region").value == "full"
    assert select("denoise", "feature_aggregation").value == "reference"
    assert not app.exception and not app.error


def test_preview_uses_active_and_saved_pulse_settings(monkeypatch):
    graph = workflow_template()
    _settings(graph)["cells"].update(cell_region="full")
    _settings(graph)["denoise"].update(feature_aggregation="sum")
    data = SimpleNamespace(uns={"processing_workflow": config_json(graph)})
    from_h5ad, _ = _preview_workflow_eic(SimpleNamespace(session_state={}), data)
    assert (from_h5ad["cell_region"], from_h5ad["feature_aggregation"]) == ("full", "sum")
    calls = {}

    def capture(*args, **kwargs):
        calls.update(kwargs)
        return pd.DataFrame(), None

    monkeypatch.setattr("scMM.analysis.cell_detection_preview", capture)
    app = AppTest.from_string("""
import json, streamlit as st
from scMM.webapp import _state, page_preview
_state(st)
st.session_state.workflow_graph = json.loads(""" + repr(config_json(graph)) + """)
page_preview()
""", default_timeout=30).run()
    assert app.selectbox(key="cell_preview_region").value == "full"
    app.selectbox(key="cell_preview_region").set_value("apex").run()
    next(b for b in app.button if b.label == "运行细胞提取预览").click().run()
    assert not app.exception and not app.error
    assert calls["cell_region"] == "apex" and calls["feature_aggregation"] == "sum"
    assert calls["frame_metadata"] == ("rt",)
    assert "trim_half_height" not in calls


@pytest.mark.parametrize("region,aggregation,window,expected", [
    ("full", "max", [13, 15], 90),
    ("full", "sum", [13, 15], 150),
    ("full", "reference", [13, 15], 40),
    ("half_height", "sum", [14, 15], 60),
    ("apex", "max", [14, 14], 40),
])
def test_saved_gui_method_matches_cell_preview_and_workflow(tmp_path, region, aggregation, window, expected):
    path = tmp_path / "pulse.mzML"
    exp = oms.MSExperiment()
    for i in range(31):
        ref = {13: 24, 14: 80, 15: 54}.get(i, 2)
        target = {13: 92, 14: 42, 15: 22}.get(i, 2)
        exp.addSpectrum(spectrum([200., 210.], [ref, target], i * 0.6))
    oms.MzMLFile().store(str(path), exp)

    graph = resolve_node_settings(workflow_template("cells"), _read_defaults(_parameter))
    params = _settings(graph)
    params["frames"].update(mz_min=198., mz_max=212.)
    params["reference"].update(reference_mz=200.)
    params["cells"].update(cell_region=region, baseline_window=7, noise_window=11)
    params["candidates"].update(ms_peak_snr_threshold=0)
    params["denoise"].update(feature_aggregation=aggregation, baseline_window=7, noise_window=11)
    params["output"].update(create_qc=False)
    doc = config_json(_reusable_workflow(graph, {"frames": {}})).encode()
    loaded, *_ = _load_config(doc, workflow_template())
    backend = "native" if native_kernels() is not None else "python"
    cfg = ProcessingConfig(str(path), tmp_path / "pulse.h5ad", [200.], backend=backend, create_qc=False)
    result, *_ = run_processing(cfg, workflow=loaded)
    settings, _ = _preview_workflow_eic(SimpleNamespace(session_state={}), result)
    frame, preview = cell_detection_preview(
        path, [200.], backend=backend, mz_range=(198., 212.), ms_peak_snr_threshold=0,
        frame_metadata=("rt",), baseline_window=7, noise_window=11,
        cell_region=settings["cell_region"], feature_aggregation=settings["feature_aggregation"],
    )
    assert frame.attrs["confirmed_ranges"] == [window]
    np.testing.assert_allclose(frame.x[frame.confirmed_apex], [14 * 0.6])
    for data in (result, preview):
        assert data.obs.cell_window_frames.tolist() == [window[1] - window[0] + 1]
        col = np.abs(data.var["mz"].to_numpy() - 210.).argmin()
        assert data.X[0, col] == pytest.approx(expected, abs=0.01)


def test_cell_region_and_quantification_localized():
    for field in ("cell_region", "feature_aggregation"):
        label, key, fallback, options = FIELDS[field]
        default, help_text = _parameter("data." + key, fallback)
        assert default == fallback
        assert all(translate(text, "en") != text for text in [label, help_text, *options.values()])


def test_preview_tracks_region_across_cell_logic_branches():
    graph = workflow_template("cells")
    _settings(graph)["cells"]["cell_region"] = "apex"
    graph["nodes"].extend([
        dict(id="other", kind="cells", x=1, y=1, parameters={"cell_region": "full"}),
        dict(id="logic", kind="cell_logic", x=2, y=2, parameters={"logic_operation": "OR"}),
    ])
    for wire in graph["connections"]:
        if wire["source"] == "cells":
            wire["source"] = "logic"
    graph["connections"].extend([
        dict(source="reference_eic", target="other", port="eic"),
        dict(source="cells", target="logic", port="a"),
        dict(source="other", target="logic", port="b"),
    ])
    st = SimpleNamespace(session_state={"workflow_graph": graph})
    assert _preview_workflow_eic(st, None)[0]["cell_region"] == "combined"
    _settings(graph)["other"]["cell_region"] = "apex"
    assert _preview_workflow_eic(st, None)[0]["cell_region"] == "apex"
