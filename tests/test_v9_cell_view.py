import numpy as np
import pandas as pd
import pytest
import plotly.express as px
import plotly.graph_objects as go
from types import SimpleNamespace

from scMM.cell_view import _payload, _validated, _standard_plot, chromatogram_row
from scMM.plot.interaction import constrain_zoom
from scMM.webapp import _gate_selected_cells, _plot_embedding
from scMM.file.data import CyESIData


def test_fast_chart_rows_survive_sort_log_and_duplicates():
    df = pd.DataFrame(dict(x=[1., 6., 6., 0., np.nan], y=[1., 4., 4., 0., 2.],
                           status=["a", "b", "a", "b", "a"], row=[4, 2, 0, 1, 3]))
    data = SimpleNamespace(obs_names=pd.Index(list("abcde")), n_obs=5)
    fig = px.scatter(df, x="x", y="y", color="status", custom_data=["row"], log_x=True)
    packet, rows = _payload(constrain_zoom(fig), data, True)
    np.testing.assert_array_equal(rows, [4, 0, 2])
    assert packet["names"] == ["e", "a", "c"]
    decoded = np.frombuffer(packet["points"], dtype="<f8").reshape(-1, 5)
    np.testing.assert_array_equal(decoded[:, :3], [[1., 1., 4.], [6., 4., 0.], [6., 4., 2.]])
    assert _validated(dict(token=packet["token"], ids=[4, 1, 2]), packet["token"], rows).tolist() == [2, 4]
    for ids in [[.5], [True], ["4"], [4] * 9, [2**200], None]:
        assert not _validated(dict(token=packet["token"], ids=ids), packet["token"], rows).size
    assert not _validated(dict(token="stale", ids=[2]), packet["token"], rows).size
    for curve, index, expected in [(0, 1, 0), (1, 0, 2)]:
        st = SimpleNamespace(plotly_chart=lambda *a, **kw: dict(selection=dict(
            points=[dict(curve_number=curve, point_index=index)])))
        assert _standard_plot(st, fig, "name", _gate_selected_cells, True, "").tolist() == [expected]


def test_embedding_gray_points_keep_original_row(monkeypatch):
    data = CyESIData(X=np.array([[0.], [2.], [0.], [10.]], dtype=np.float32),
                     obs=pd.DataFrame(index=list("abcd")), var=pd.DataFrame(index=["f"]))
    data.obsm["X_umap"] = np.arange(8, dtype=float).reshape(4, 2)
    data.uns["analysis_source_files"] = ["a.raw"]
    monkeypatch.setattr(CyESIData, "cell_keep_mask", lambda self: np.array([False, True, True, True]))
    figs = []
    monkeypatch.setattr("scMM.webapp._plotly_with_export", lambda st, fig, key: figs.append(fig))
    _plot_embedding(SimpleNamespace(caption=lambda msg: None), data, "X_umap", "feature", None, "f",
                    "Viridis", "Plotly", color_scale="log10")
    packet, rows = _payload(constrain_zoom(figs[0]), data, False)
    assert rows.tolist() == [1, 3, 2]
    assert packet["names"] == ["b", "d", "c"]
    assert packet["groups"][-1]["color"] == "#b8b8b8"
    assert np.frombuffer(packet["points"], dtype="<f8").reshape(-1, 5)[:, 4].tolist() == [2., 10., 0.]


def test_preview_marker_resolves_by_file_and_frame():
    data = SimpleNamespace(obs=pd.DataFrame({"source_file": ["a.raw", "b.raw", "a.raw"],
                                             "frame_id": [100, 100, 200]}))
    fig = go.Figure()
    for mode in ("lines", "markers"):
        fig.add_scatter(x=[10, 20], y=[2, 3], mode=mode, customdata=[100, 200])
    def check(source, curve, index):
        event = dict(selection=dict(points=[dict(curve_number=curve, point_index=index)]))
        return chromatogram_row(data, source, fig, event)
    assert check("A.raw", 1, 0) == 0
    assert check("b.raw", 1, 0) == 1
    assert check("b.raw", 1, 1) is None
    assert check("a.raw", 0, 1) is None
    assert check("a.raw", 1, 1) == 2
    data.obs.loc[1, "source_file"] = "a.raw"
    assert check("a.raw", 1, 0) is None

