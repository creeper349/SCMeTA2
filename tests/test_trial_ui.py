import json
from io import BytesIO

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_lockmass_eic import acquisition

from scMM.processing_graph import workflow_template
from scMM.trial_metrics import paired_changes, thresholds
from scMM.trial_ui import _custom_ions, _grid_values, _method_for_row


def test_comparison_range_and_reference_snr():
    assert _grid_values("-1, 0，0.1 0", -1, 1) == [-1.0, 0.0, 0.1]
    with pytest.raises(ValueError):
        _grid_values("nan", -1, 1)
    original = workflow_template("cells")
    snr = thresholds(original)[0]
    choice = _method_for_row(original, pd.Series(dict(snr=snr + 1, min_score=-1.0, max_zero=1.0)))
    assert thresholds(choice) == (snr + 1, 1.0, -1.0)
    assert thresholds(original)[0] == snr
    for node in choice["nodes"]:
        if node["kind"] == "cells":
            assert node["parameters"]["reference_snr_threshold"] == snr


def test_controls_round_trip_and_one_to_one_comparisons():
    csv = b"role,mz,name\nbackground,130,A\ncell,145,B\n"
    assert [r["mz"] for r in _custom_ions("", BytesIO(csv), "cell")] == [145.0]

    def summary(frames, mz):
        return dict(
            cells=pd.DataFrame(dict(confirmed=True, frame=frames, start=frames, end=frames)),
            features=pd.DataFrame(dict(kept=True, mz=mz)),
        )

    removed, added = paired_changes(summary([1, 2], [100.0, 100.0001]), summary([2, 3], [100.0, 110.0]), 10)
    assert list(removed[0]) == [1] and list(added[0]) == [3]
    assert list(removed[1]) == [100.0001] and list(added[1]) == [110.0]


def test_preview_isolated_draft_partial_run_apply_undo(tmp_path):
    path = tmp_path / "signals.mzML"
    acquisition(path, drift=0)
    method = workflow_template("cells")
    method["parameters"] = dict(
        reference_mz=[200.0],
        mz_min=198.0,
        mz_max=212.0,
        resolution=35000.0,
        cell_threshold=3.0,
        ms_peak_snr_threshold=0.0,
        prominence_ratio=0.01,
        baseline_window=9,
        noise_window=11,
        feature_snr=3.0,
        reference_snr_threshold=3.0,
        max_zero_fraction=0.995,
        feature_enrichment_min=0.1,
    )
    app = AppTest.from_string(
        """
import streamlit as st
from scMM.webapp import _state, page_optimization
_state(st)
page_optimization()
""",
        default_timeout=45,
    ).run()
    app.session_state.formal_input_path = "formal.mzML"
    app.session_state.formal_output_path = "formal.h5ad"
    app.text_area(key="trial_paths").set_value(str(path)).run()
    app.file_uploader(key="trial_workflow_upload_config").set_value(
        ("method.json", json.dumps(method).encode(), "application/json")
    ).run()
    app.button(key="workflow_load_config").click().run()
    assert app.multiselect(key="trial_files").value == [str(path)]
    app.button(key="trial_partial").click().run()
    assert not app.exception and not app.error
    assert app.radio(key="trial_view").value == "试算质控"
    assert app.radio(key="trial_qc").value == "TIC / EIC 与质谱图"
    app.radio(key="trial_view").set_value("流程试算").run()
    app.button(key="trial_run").click().run()
    assert not app.exception and not app.error, [e.value for e in app.error]
    assert app.metric[0].value == "1"
    assert app.radio(key="trial_view").value == "试算质控"
    assert app.radio(key="trial_qc").value == "质量评估"
    assert "workflow_graph" not in app.session_state
    app.button(key="trial_pin").click().run()
    saved_a = app.session_state.trial_draft.baseline
    app.radio(key="trial_view").set_value("参数比较").run()
    assert app.radio(key="trial_scan_mode").options == ["单参数趋势","双参数热图","筛选三参数组合","比较两次完整试算"]
    app.radio(key="trial_scan_mode").set_value("多方案比较").run()
    app.button(key="trial_compare").click().run()
    assert not app.exception and not app.error
    assert len(app.session_state.trial_draft.grid) == 27
    app.number_input(key="trial_1_min_hit").set_value(100.).run()
    assert not app.exception and any("没有符合" in v.value for v in app.info)
    assert all(w.key != "trial_apply_grid" for w in app.button)
    app.number_input(key="trial_1_min_hit").set_value(None).run()
    app.button(key="trial_apply_grid").click().run()
    assert thresholds(app.session_state.workflow_graph) == (3.0, 0.995, 0.1)
    app.text_input(key="trial_scan_2_2_min_score_None").set_value("-1, 0").run()
    app.button(key="trial_compare").click().run()
    app.radio(key="trial_view").set_value("试算质控").run()
    app.radio(key="trial_view").set_value("参数比较").run()
    assert app.text_input(key="trial_scan_2_2_min_score_None").value == "-1, 0"
    assert len(app.session_state.trial_draft.grid) == 18
    app.button(key="trial_use_grid").click().run()
    assert app.session_state.trial_draft.baseline is saved_a
    assert app.session_state.formal_input_path == "formal.mzML"
    assert app.session_state.formal_output_path == "formal.h5ad"
    app.radio(key="trial_view").set_value("流程试算").run()
    app.button(key="trial_undo_apply").click().run()
    assert "workflow_graph" not in app.session_state
    assert app.session_state.data is None and not list(tmp_path.glob("*.h5ad"))
    assert not app.exception and not app.error


def test_review_graph_changes_and_saved_h5ad_in_english():
    app = AppTest.from_string(
        """
import streamlit as st
import pandas as pd
from types import SimpleNamespace
from scMM.trial_ui import _review_changes, _saved_assessment
from scMM.processing_graph import workflow_template
from scMM.i18n import localize
from copy import deepcopy
st.session_state.ui_language = "en"
graph = workflow_template("cells")
next(n for n in graph["nodes"] if n["kind"]=="frames")["parameters"]["resolution"] = 35000.
st.session_state.workflow_graph = graph
trial = deepcopy(graph)
target = next(n for n in trial["nodes"] if n["kind"] == "frames")
target["parameters"]["resolution"] = 17500.
selected, auto, assets = _review_changes(localize(st), trial, {"frames":{}}, {}, "check")
st.session_state.reviewed = (selected,auto)
data = SimpleNamespace(uns={"feature_filter":{"0":dict(mz=[200.,210.],feature_enrichment=[.1,.4],
                                         kept=[False,True], source_file="file")}},
                       obs=pd.DataFrame(dict(detected_features=[1,0,1],cell_keep_reference_snr=[1,0,1])))
_saved_assessment(localize(st),data)
""",
        default_timeout=20,
    ).run()
    assert not app.exception
    assert app.metric[0].value == "2"
    assert app.metric[0].label.isascii()
    app.multiselect(key="check_preserve").set_value(["frames · resolution"]).run()
    assert not app.exception
    selected, auto = app.session_state.reviewed
    assert next(n for n in selected["nodes"] if n["id"] == "frames")["parameters"]["resolution"] == 35000.0
    assert "resolution" in auto["frames"]
