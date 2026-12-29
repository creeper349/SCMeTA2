"""Reference channels stay aligned in the editor, trial and saved-result previews."""
from types import SimpleNamespace

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from scMM.analysis.raw_preview import reference_signal_preview
from scMM.eic_ui import _reference_names
from scMM.file._acceleration import native_kernels
from scMM.file.trial import run_trial
from scMM.i18n import translate
from scMM.processing_graph import config_json, resolve_node_settings, workflow_template
from scMM.trial_compare import scan_nodes
from scMM.trial_metrics import evaluate
from scMM.trial_spectra import _choices, _signals
from scMM.webapp import _parameter, _preview_workflow_eic
from scMM.workflow_ui import FIELDS, _load_config, _node_eic_figure, _read_defaults, _single_frame_events
from scMM.workflows import ProcessingConfig
from test_lockmass_eic import acquisition


def _graph(kind):
    graph = resolve_node_settings(workflow_template("cells", modern=True), _read_defaults(_parameter))
    params = {node["id"]: node["parameters"] for node in graph["nodes"]}
    params["frames"].update(mz_min=198., mz_max=212.)
    params["reference"].update(signal_kind=kind, reference_mz=200., range_min=199., range_max=201.,
                               window_reduction="max")
    params["cells"].update(cell_threshold=1.5, reference_snr_threshold=1., baseline_window=9, noise_window=11)
    params["candidates"]["ms_peak_snr_threshold"] = 0.
    params["denoise"].update(baseline_window=9, noise_window=11)
    return graph


def test_reference_editor_round_trip():
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=45).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()
    app.selectbox(key="workflow_selected").set_value("reference").run()
    key = f"workflow_node_{app.session_state.workflow_generation}_reference_"
    assert app.selectbox(key=key+"signal_kind").value == "single_mz"
    assert app.selectbox(key=key+"reference_mz").proto.accept_new_options
    app.selectbox(key=key+"signal_kind").set_value("tic").run()
    assert not app.session_state.extraction_reference
    assert not any(w.key in (key+"reference_mz", key+"extraction_method") for w in app.selectbox)
    app.selectbox(key="workflow_selected").set_value("cells").run()
    height = next(w for w in app.selectbox if (w.key or "").endswith("_height_mode"))
    assert len(height.options) == 3 and "仪器噪声倍数" not in height.options
    assert any("TIC" in c.value for c in app.caption)
    next(w for w in app.button if (w.key or "").endswith("_edit_reference")).click().run()
    app.selectbox(key=key+"signal_kind").set_value("range_eic").run()
    app.number_input(key=key+"range_min").set_value(650.25).run()
    app.selectbox(key=key+"range_reduction").set_value("max").run()
    graph = app.session_state.workflow_graph
    saved, *_ = _load_config(config_json(graph).encode(), workflow_template())
    params = next(n["parameters"] for n in saved["nodes"] if n["id"] == "reference")
    assert (params["signal_kind"], params["range_min"], params["window_reduction"]) == ("range_eic", 650.25, "max")
    assert not app.exception and not app.error


@pytest.mark.parametrize("kind", ["single_mz", "range_eic", "tic"])
def test_trial_and_reextraction(tmp_path, kind):
    path = tmp_path / "signals.mzML"
    acquisition(path, drift=0., apex=12)
    graph = _graph(kind)
    config = ProcessingConfig(str(path), "", [], backend="python", frame_range=(4, 40))
    trial = run_trial(config, graph)
    record = trial["files"][str(path)]
    assert record["cell_frames"].tolist() == [24]
    signal = next(n["parameters"] for n in graph["nodes"] if n["id"] == "reference")
    label = record["ref_labels"][0]
    assert label in _choices(record)["r0"]
    assert label in next(_signals(record, ["r0"]))[0]
    assert _node_eic_figure(trial["previews"]["reference"]).data[0].name == label
    assert _node_eic_figure(trial["previews"]["cells"]).data[0].name == label
    assert ("multiplier" in scan_nodes(graph)) == (kind == "single_mz")
    assert ("reference" in scan_nodes(graph)["ppm_tol"]) == (kind == "single_mz")
    cells = evaluate(record, [], 10., (3., .995, .1))["cells"]
    assert f"Ref SNR {label}" in cells
    if kind != "single_mz":
        assert np.isnan(record["ref_mz"]).all()
        assert "nan" not in str(_choices(record))
        assert not any(col.startswith("Quant SNR") for col in cells)
    frame, _ = reference_signal_preview(
        path, signal, backend="python", progress_callback=None, mz_range=(198., 212.),
        cell_signal_threshold=1.5, feature_snr_threshold=1., baseline_window=9, noise_window=11,
    )
    assert frame.index[frame.confirmed_apex].tolist() == [24]
    np.testing.assert_array_equal(frame.loc[record["frames"], label], record["ref_eic"][:, 0])


def test_nested_channels_and_saved_names(tmp_path):
    path = tmp_path / "nested.mzML"
    acquisition(path, drift=0., apex=12)
    graph = _graph("single_mz")
    current = "cells"
    for kind in ("tic", "range_eic"):
        nodes = {n["id"]: n for n in _graph(kind)["nodes"]}
        branch, merged = kind+"_events", kind+"_merged"
        graph["nodes"].extend([dict(nodes["reference"], id=kind), dict(nodes["cells"], id=branch),
                               dict(id=merged, kind="cell_logic", x=1, y=1, parameters={"logic_operation": "AND"})])
        for wire in graph["connections"]:
            if wire["source"] == current:
                wire["source"] = merged
        graph["connections"].extend([
            dict(source="frames", target=kind, port="frames"), dict(source=kind, target=branch, port="eic"),
            dict(source=branch, target=merged, port="b"), dict(source=current, target=merged, port="a"),
        ])
        current = merged
    nodes = {n["id"]: n for n in graph["nodes"]}
    nodes["cells"]["parameters"]["cell_region"] = "apex"
    assert _single_frame_events(graph, nodes, "denoise")
    data = SimpleNamespace(uns={"processing_workflow": config_json(graph)})
    settings, _ = _preview_workflow_eic(SimpleNamespace(session_state={}), data)
    assert settings["cell_region"] == "combined"
    assert list(settings["reference_branches"]) == ["cells", "tic_events", "range_eic_events"]
    record = run_trial(ProcessingConfig(str(path), "", [], backend="python"), graph)["files"][str(path)]
    assert record["ref_labels"][1] == "TIC"
    assert record["ref_eic"].shape == record["ref_baseline"].shape == (32, 3)
    assert record["ref_eic"][12, 0] == pytest.approx(75.)
    assert record["ref_eic"][12, 1] == pytest.approx(record["tic"][12])
    assert record["ref_eic"][12, 2] == pytest.approx(75.)
    names = _reference_names(dict(reference_labels=record["ref_labels"], reference_columns=[3, 4, 5]))
    assert names["ref:4"] == "Reference · TIC" and "nan" not in str(names)


def test_signal_labels_are_localized():
    for name in ("signal_kind", "range_min", "range_max"):
        label, key, fallback, options = FIELDS[name]
        value, tooltip = _parameter("data."+key, fallback)
        assert value == fallback and tooltip
        for text in [label, tooltip, *(options.values() if isinstance(options, dict) else ())]:
            assert translate(text, "en") != text


@pytest.mark.skipif(native_kernels() is None, reason="GUI previews require native kernels")
def test_tic_in_raw_preview_has_no_default_reference_mz(tmp_path):
    path = tmp_path / "signals.mzML"
    acquisition(path, drift=0., apex=12)
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_preview
_state(st)
page_preview()
""", default_timeout=45)
    app.session_state.workflow_graph = _graph("tic")
    app.run()
    assert not app.exception and not app.error
    app.text_input(key="preview_path").set_value(str(path)).run()
    assert app.multiselect(key="preview_references").value == []
    assert app.selectbox(key="cell_preview_cells_signal_kind").value == "tic"
    assert all(w.key != "cell_preview_cells_refs" for w in app.selectbox)
    next(w for w in app.button if w.label == "运行细胞提取预览").click().run()
    assert not app.exception and not app.error
    frame = app.session_state.preview_cells[1]
    assert frame.attrs["signals"] == ["TIC"]
    assert frame.index[frame.confirmed_apex].tolist() == [24]
    app.selectbox(key="cell_preview_cells_signal_kind").set_value("range_eic").run()
    assert app.number_input(key="cell_preview_cells_range_min").value == 199.
    assert app.selectbox(key="cell_preview_cells_range_reduction").value == "max"
    next(w for w in app.button if w.label == "运行细胞提取预览").click().run()
    assert not app.exception and not app.error
    frame = app.session_state.preview_cells[1]
    assert frame.attrs["signals"][0].startswith("EIC ")
    assert frame.index[frame.confirmed_apex].tolist() == [24]
