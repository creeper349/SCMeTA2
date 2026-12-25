from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from scMM.edit_history import edit, move
from scMM.file.data import CyESIData


def test_isotope_history_restores_all_candidates_order_and_tags():
    from scMM.annotation_ui import _isotope_edit, apply_table_edit

    data = CyESIData(np.ones((4, 2)), var=pd.DataFrame(index=["a", "b"]))
    data.var["annotation_isotope"] = np.uint8(0)
    data.var["feature_keep_annotation_isotope"] = np.uint8(1)
    table = pd.DataFrame({
        "feature_id": ["a", "a", "b"], "accepted": [True, False, True],
        "match_level": ["MS/MS", "MS1", "MS1"], "is_isotope": False,
        "observed_mz": [110., 110., 200.], "combined_score": [1., .8, .9], "abs_ppm_error": 1.,
    }, index=["a0", "a1", "b0"])
    data.uns["annotation"] = {"table": table}
    before = table.copy()
    st = SimpleNamespace(session_state=dict(data=data, h5ad_download="old"))
    with _isotope_edit(st, data, ["a"]):
        apply_table_edit(data, table, "a0", "is_isotope", True)
    marked = data.uns["annotation"]["table"].copy()
    assert marked.index.tolist() == ["b0", "a0", "a1"]
    assert marked.accepted.tolist() == [True, False, False]
    assert "h5ad_download" not in st.session_state
    move(st, "undo")
    pd.testing.assert_frame_equal(data.uns["annotation"]["table"], before)
    assert data.var.feature_keep_annotation_isotope.tolist() == [1, 1]
    move(st, "redo")
    pd.testing.assert_frame_equal(data.uns["annotation"]["table"], marked)
    assert data.var.feature_keep_annotation_isotope.tolist() == [0, 1]


def test_gate_and_file_metadata_undo_keep_computed_values():
    data = CyESIData(np.ones((3, 2)))
    data.uns["files"] = {"test": {"group": "old"}}
    data.obs["group"] = pd.Categorical(["old"] * 3)
    st = SimpleNamespace(session_state=dict(data=data))
    with edit(st, data, "gate", obs=["cell_keep_A"], uns=["active_cell_filters"]):
        data.set_cell_filter("A", [1, 0, 1])
    with edit(st, data, "group", obs=["group"], uns=[("files", "test", "group")]):
        data.obs["group"] = "case"
        data.uns["files"]["test"]["group"] = "case"
    data.obsm["X_pca"] = np.ones((3, 1))
    move(st, "undo")
    assert isinstance(data.obs.group.dtype, pd.CategoricalDtype)
    assert data.uns["files"]["test"]["group"] == "old"
    move(st, "undo")
    assert "cell_keep_A" not in data.obs and "active_cell_filters" not in data.uns
    move(st, "redo")
    assert data.cell_keep_mask().tolist() == [True, False, True]
    assert data.obs.cell_keep_A.dtype == np.uint8
    assert "X_pca" in data.obsm
    with edit(st, data, "var", var=["name"]):
        data.var["name"] = ["A", "B"]
    assert not st.session_state["_edits"]["redo"]
    st.session_state["data"] = data.copy()
    move(st, "undo")
    assert "name" in st.session_state["data"].var


def test_file_label_draft_and_commit_have_separate_history():
    app = AppTest.from_string("""
import streamlit as st
import pandas as pd
import numpy as np
from scMM.file.data import CyESIData
from scMM.webapp import _file_label_tool
from scMM.edit_history import toolbar
if "data" not in st.session_state:
    st.session_state.data = CyESIData(np.ones((3, 2)), obs=pd.DataFrame(
        {"source_file": ["A", "A", "B"]}, index=["a0", "a1", "b0"]))
_file_label_tool(st, st.session_state.data)
toolbar(st, st.sidebar.empty())
""", default_timeout=20).run()
    editor = app.dataframe[0]
    states = app._tree.get_widget_states()
    change = states.widgets.add()
    change.id = editor.proto.id
    change.string_value = json.dumps({"edited_rows": {"0": {"label": "control"}},
                                      "added_rows": [], "deleted_rows": []})
    app._run(widget_state=states)
    app.button(key="apply_file_labels").click().run()
    assert not app.exception
    data = app.session_state.data
    assert data.obs.experimental_group.iloc[0] == "control"
    app.button(key="scmm_undo").click().run()
    assert "experimental_group" not in data.obs
    assert app.dataframe[0].value.label.iloc[0] == "control"
    app.button(key="scmm_undo").click().run()
    assert app.dataframe[0].value.label.iloc[0] == ""
    app.button(key="scmm_redo").click().run()
    app.button(key="scmm_redo").click().run()
    assert data.obs.experimental_group.iloc[0] == "control"
    assert not app.exception


def test_prm_manual_choices_override_all_filters_and_survive_rerun():
    app = AppTest.from_string("""
import streamlit as st
import pandas as pd
from scMM.prm_ui import prm_dialog
from scMM.edit_history import resume_dialog
st.session_state["_dialog_rendered"] = False
if "fixture" not in st.session_state:
    st.session_state.fixture = {"table": pd.DataFrame(dict(
        feature_id=list("abcd"), name=list("ABCD"), observed_mz=[500.,600.,700.,800.],
        accepted=[True,False,False,False], has_msms=[False,True,False,False],
        is_isotope=[False,False,True,False], match_level=["MS1","MS/MS","isotope","MS1"]))}
if st.button("open", key="open"):
    prm_dialog(st, st.session_state.fixture, None)
resume_dialog(st)
""", default_timeout=20).run()
    app.button(key="open").click().run()
    plan = app.session_state.ann_prm_plans["q_exactive"]
    prefix = f"ann_prm_q_exactive_{plan['key']}"

    def rows():
        assert not app.exception
        return json.loads(app.get("component_instance")[0].proto.json_args)["rows"]

    assert [r["enabled"] for r in rows()] == [True, False, False, True]
    app.checkbox(key=prefix + "_accepted").check().run()
    assert [r["enabled"] for r in rows()] == [True, False, False, False]
    ids = [r["id"] for r in rows()]
    app.session_state[prefix + "_table"] = dict(id=ids[1], nonce="checks", edits=[
        dict(id=r, field="enabled", value=i > 0) for i, r in enumerate(ids)])
    app.run()
    assert [r["enabled"] for r in rows()] == [False, True, True, True]
    app.checkbox(key=prefix + "_hide").check().run()
    assert [r["id"] for r in rows()] == ids[1:]
    app.button(key="prm_undo").click().run()
    assert [r["id"] for r in rows()] == ids[:1]
    app.button(key="prm_redo").click().run()
    assert [r["id"] for r in rows()] == ids[1:]
    app.button(key=prefix + "_recheck").click().run()
    assert [r["id"] for r in rows()] == ids[:1]
    app.button(key="scmm_dialog_close").click().run()
    assert not app.exception and not app.get("component_instance")
