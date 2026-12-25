import csv
from io import StringIO
import json

from streamlit.testing.v1 import AppTest

from scMM.table_clipboard import clipboard_tsv


def test_tsv_keeps_spreadsheet_cells_intact():
    rows = [['A\tB', 'line1\nline2', '"name"', None], [0, 0.125, 1, 2]]
    parsed = list(csv.reader(StringIO(clipboard_tsv(rows)), delimiter="\t"))
    assert parsed == [[*rows[0][:3], ""], ["0", "0.125", "1", "2"]]


def test_virtual_grid_copies_across_loaded_chunks_and_clears_payload():
    app = AppTest.from_string("""
import streamlit as st
import numpy as np
import pandas as pd
from anndata import AnnData
from scMM.webapp import _sticky_matrix_table
from scMM.annotation_ui import _dynamic_table
if "data" not in st.session_state:
    data = AnnData(np.arange(200 * 50).reshape(200, 50))
    data.obs["batch"] = ["b" + str(i) for i in range(200)]
    data.var["ion"] = ["i" + str(i) for i in range(50)]
    st.session_state.data = data
data = st.session_state.data
table = pd.DataFrame(dict(feature_id=data.obs_names, name=data.obs.batch, accepted=False, is_isotope=False))
_sticky_matrix_table(st, data, "batch", "ion")
_dynamic_table(st, data, table)
""", default_timeout=30).run()
    assert not app.exception

    def payload(name):
        component = next(c for c in app.get("component_instance") if c.proto.component_name.endswith(name))
        return json.loads(component.proto.json_args)["clipboard"]

    app.session_state[f"matrix_table_{app.session_state.matrix_dataset}"] = {
        "action": "copy", "area": dict(top=0, bottom=132, left=0, right=42), "id": "range1",
    }
    app.run()
    matrix = payload("matrix_table")
    assert matrix["id"] == "range1"
    rows = matrix["text"].splitlines()
    assert len(rows) == 133 and all(len(row.split("\t")) == 43 for row in rows)
    assert rows[0].startswith("var · ion\ti0") and rows[1].startswith("obs · batch\t0")
    assert rows[-1].startswith("b130\t") and float(rows[-1].split("\t")[-1]) == 130 * 50 + 41

    app.session_state[f"ann_table_{id(app.session_state.data)}"] = {
        "action": "copy", "area": dict(top=151, bottom=1, left=3, right=0), "id": "range2", "event_id": "copy1",
    }
    app.run()
    assert payload("matrix_table") is None
    annotations = payload("annotation_table")
    assert annotations["id"] == "range2"
    assert len(annotations["text"].splitlines()) == 151
    assert annotations["text"].endswith("150\tFalse\tFalse\tb150")
    app.run()
    assert payload("annotation_table") is None
