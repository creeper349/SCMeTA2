from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from scMM import webapp
from scMM.cell_view import selected_cells
from scMM.file.data import CyESIData


@pytest.fixture
def cells():
    data = CyESIData(X=np.array([[2.], [1.], [3.], [0.], [5.]]),
                     obs=pd.DataFrame({"source_file": ["a", "b", "b", "b", "b"],
                                       "group": ["A", "B", "A", "B", "A"]}, index=list("abcde")),
                     var=pd.DataFrame(index=["ft1"]))
    data.obsm["X_umap"] = np.array([[1., 1.], [1., 1.], [2., 2.], [3., 3.], [3., 3.]])
    data.uns["analysis_source_files"] = ["b"]
    return data


def scatter(monkeypatch, data, color, scale="linear"):
    captured = []
    monkeypatch.setattr(webapp, "_plotly_with_export", lambda st, figure, key: captured.append(figure))
    st = SimpleNamespace(caption=lambda text: None)
    webapp._plot_embedding(st, data, "X_umap", color, "group", "ft1", "Viridis", "Plotly", color_scale=scale)
    return captured[0]


def test_cell_pick_uses_original_filtered_rows_across_traces(cells, monkeypatch):
    fig = scatter(monkeypatch, cells, "obs")
    event = {"selection": {"points": [{"curve_number": 1, "point_index": 0, "customdata": {}}]}}
    assert selected_cells(fig, event) == [2]
    event["selection"]["points"][0].update(curve_number=0)
    assert selected_cells(fig, event) == [1]
    event["selection"]["points"][0].update(point_index=1)
    assert selected_cells(fig, event) == [3, 4]
    event["selection"]["points"][0].update(curve_number=1)
    assert selected_cells(fig, event) == [4, 3]


def test_cell_pick_gray_log_points_and_no_pick(cells, monkeypatch):
    fig = scatter(monkeypatch, cells, "feature", "log10")
    assert selected_cells(fig, {"selection": {"points": [{"curveNumber": 1, "pointNumber": 0}]}}) == [3, 4]
    for points in ([], [{"curve_number": 20, "point_index": 1}], [{"point_index": -1}], [{}, {}]):
        assert not selected_cells(fig, {"selection": {"points": points}})


def test_missing_spectrum_shows_matrix_and_folder_selector():
    app = AppTest.from_string("""
import streamlit as st
import pandas as pd
import numpy as np
from functools import lru_cache
from scMM.cell_view import spectrum_panel
from scMM.file.cell_spectrum import read_cell_spectrum
from scMM.file.data import CyESIData
data = CyESIData(X=np.array([[3., 4.]]),obs=pd.DataFrame(index=['c']),var=pd.DataFrame(index=['a','b']))
@lru_cache(maxsize=1)
def read(row,directory):
    return read_cell_spectrum(data, row, raw_dir=directory)
spectrum_panel(st, data, 0, read)
""", default_timeout=20).run()
    assert not app.exception
    assert app.warning and app.button(key="cell_spectrum_browse")
    assert app.dataframe[0].value["强度"].tolist() == [3., 4.]
