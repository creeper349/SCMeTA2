import re

import pytest
from streamlit.testing.v1 import AppTest

from scMM.processing_graph import (
    CENTROID_PROFILE_DEFAULTS, WORKFLOW_TEMPLATES, config_json, feature_eic_settings,
    parameters_file, resolve_node_settings, workflow_template,
)
from scMM.workflow_ui import _load_config, _read_defaults, _reusable_workflow


@pytest.mark.parametrize("template", WORKFLOW_TEMPLATES)
def test_legacy_frames_receive_reconstruction_defaults(template):
    graph = workflow_template(template)
    graph["parameters"] = {"centroid_profile": None}
    updated = resolve_node_settings(graph, {})
    eic, frames = feature_eic_settings(updated)
    assert frames["centroid_profile"] == CENTROID_PROFILE_DEFAULTS
    assert "centroid_profile" not in eic
    assert eic["reuse_file_centroids"] is True


def test_frame_settings_roundtrip_and_validation():
    defaults = _read_defaults(lambda key, fallback: (fallback, ""))
    graph = resolve_node_settings(workflow_template("cells"), defaults)
    params = next(node["parameters"] for node in graph["nodes"] if node["kind"] == "frames")
    settings = params["centroid_profile"]
    settings.update(peak_shape="pseudo_voigt", eta=0.4, radius=4.5, intensity_mode="area",
                    resolution_model="custom", reference_mz=400., exponent=0.3)
    assert defaults["centroid_profile"] == CENTROID_PROFILE_DEFAULTS
    for document in (_reusable_workflow(graph, {}), parameters_file(graph, {})):
        loaded, *_ = _load_config(config_json(document).encode(), workflow_template("cells"))
        assert feature_eic_settings(loaded)[1]["centroid_profile"] == settings
    settings["eta"] = 1.5
    with pytest.raises(ValueError, match="Invalid value"):
        _load_config(config_json(graph).encode(), graph)


def test_partial_centroid_settings_preserve_user_defaults():
    graph = workflow_template("cells")
    graph["parameters"] = {"centroid_profile": None}
    frames = next(node for node in graph["nodes"] if node["kind"] == "frames")
    frames["parameters"]["centroid_profile"] = {"radius": 4.0}
    updated = resolve_node_settings(graph, {"centroid_profile": {"peak_shape": "lorentzian"}})
    assert feature_eic_settings(updated)[1]["centroid_profile"] == {
        **CENTROID_PROFILE_DEFAULTS, "peak_shape": "lorentzian", "radius": 4.0,
    }


def test_frame_settings_panel_tracks_peak_shape_and_model():
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
st.session_state.ui_language = "en"
page_data()
""", default_timeout=30).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()
    key = "workflow_node_0_frames_centroid_profile_"
    assert not app.exception
    assert app.get("popover")
    assert not any(w.key == key + "eta" for w in app.number_input)
    app.selectbox(key=key + "peak_shape").set_value("pseudo_voigt").run()
    app.number_input(key=key + "eta").set_value(0.7).run()
    app.selectbox(key=key + "resolution_model").set_value("custom").run()
    app.number_input(key=key + "exponent").set_value(0.25).run()
    for widget in [*app.number_input, *app.selectbox]:
        if widget.key.startswith(key):
            assert not re.search("[一-鿿]", widget.label + widget.help)
    app.selectbox(key="workflow_selected").set_value("features").run()
    assert not any(w.key.startswith(key) for w in app.number_input)
    app.selectbox(key="workflow_selected").set_value("frames").run()
    assert not app.exception
    assert app.number_input(key=key + "eta").value == 0.7
    assert app.number_input(key=key + "exponent").value == 0.25
