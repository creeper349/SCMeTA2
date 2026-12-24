"""Stable links from the popup to H5AD columns, including duplicate masses."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scMM.comparison_ui import _csv
from scMM.population_ui import (_analysis_token, _on_peak, _on_row, _orient,
                                annotated, export_table, selected_feature, unit_choices)


def event(**point):
    return {"selection": {"points": [point]}}


def test_links_resolve_original_column_not_peak_or_trace_order():
    traces = ((4, 0, 1), (2,), (5, 3))
    state = {"focus": -1, "chart": event(curveNumber=2, pointNumber=1, customdata=[3, "dup", 100.])}
    _on_peak(state, "chart", "focus", traces)
    assert state["focus"] == 3
    state["chart"] = event(curve_number=1, point_index=0, customdata=[2, "dup", 100.])
    _on_peak(state, "chart", "focus", traces)
    assert state["focus"] == 2
    state["chart"] = event(curve_number=1, point_index=0, customdata=[4, "dup", 100.])
    _on_peak(state, "chart", "focus", traces)
    assert state["focus"] == 2
    assert selected_feature(event(curve_number=0, point_number=1), traces) == 0
    assert selected_feature(None, traces) is None


@pytest.mark.parametrize("curve,position", [(0,1), (1,0), (-1,0), (0,-1), (False,0), (0,True),
                                           (0.,1.25), (None,0), (np.inf,0), ("0",0)])
def test_reject_out_of_range_and_bad_plot_events(curve,position):
    assert selected_feature(event(curve_number=curve,point_index=position), ((7,),)) is None


def test_sorted_filtered_table_click():
    state = {"table": {"selection": {"rows": [1]}}}
    _on_row(state, "table", "focus", [50, 99])
    assert state["focus"] == 99
    for rows in ([], [-1], [3], [True]):
        state["table"]["selection"]["rows"] = rows
        _on_row(state, "table", "focus", [50, 99])
        assert state["focus"] == 99


def test_orientation_fdr_scope_export_and_annotation_integrity():
    frame = pd.DataFrame(dict(a=[0]*3, b=[1]*3, mean_a=[2.,1.,3.], mean_b=[1.,2.,3.],
        n_a=[3]*3, n_b=[5]*3, log2fc=[1.,-1.,0.], fdr=[.04,.05,.001], fdr_global=[.05,.08,.002],
        p_value=[.017,.035,.001], mz=[100.,100.,201.], feature_index=[0,1,2],
        feature_id=["duplicate", "duplicate", "other"], annotation=["", "Demo B [MS1]", "=A1"]))
    before = frame.copy(deep=True)
    names = ["one","two"]
    direct = annotated(frame,names,"fdr_global",.05,1.)
    assert direct.direction.tolist() == ["A 较高", "未达阈值", "未达阈值"]
    reverse = annotated(_orient(frame,True),names,"fdr",.05,1.)
    assert reverse.direction.tolist() == ["B 较高","A 较高","未达阈值"]
    assert reverse.n_a.tolist() == [5]*3
    assert (reverse.mean_a == frame.mean_b).all()
    assert (reverse.group_b == "one").all()
    out = export_table(reverse,"unpaired","sample",False,"fdr",.05,1.)
    assert (out.sample_unit == "sample").all() and (out.q_used == frame.fdr).all()
    assert out.annotation.tolist() == before.annotation.tolist()
    assert "'=A1" in _csv(out).decode("utf-8-sig")
    assert _analysis_token(frame, names,"paired","file",True) != _analysis_token(frame,names,"cell",None,True)
    pd.testing.assert_frame_equal(frame,before)


def test_sample_key_choices_exclude_ids_and_filters():
    obs = pd.DataFrame({"condition": ["p","q","p","q"], "source_file": ["1","2","1","2"],
                        "cell_id": list("abcd"),"rt": [1.,1.,2.,2.],"passed":[True,False]*2,
                        "cell_keep_reference_snr":[1,1,0,1],"frame_id":[1,2]*2})
    assert unit_choices(SimpleNamespace(obs=obs)) == ["source_file","condition"]

def test_multiplex_label_must_match_every_observed_peak():
    from scMM.comparison_ui import aligned_annotations
    var = pd.DataFrame({"mz": [100., 200.], "manual_annotation": ["A", "B"]}, index=["f0", "f1"])
    data = SimpleNamespace(var=var, var_names=var.index, uns={})
    # 100 is close only after averaging the two conflicting peaks. A missing
    # observation for 200 is no conflict and should not hide the valid name.
    seen = np.array([[100.001, 200.], [99.999, np.nan]])
    assert aligned_annotations(data, [100., 200.], seen) == ["", "B"]


def test_exported_labels_and_focus_survive():
    from scMM.plot.export import render_figure
    from scMM.plot.population_volcano import highlight_peak
    from scMM.plot.spectrum_comparison import comparison_figure
    fig = comparison_figure([101., 300., 303., 306., 500.],
        [[10., 5., 3., 6., 2.]], ["A"], relative=True, label_width=1000,
        annotations=["", "Demo 1", "Demo 2", "Demo 3", ""])
    svg = render_figure(fig, file_format="svg", ylabel="Intensity").decode()
    assert "Demo" in svg
    if any(s.name == "scmm_peak_leader" for s in fig.layout.shapes):
        assert "#7d8790" in svg
    highlight_peak(fig, 303., annotation="Demo 2")
    svg = render_figure(fig, file_format="svg", ylabel="Intensity").decode()
    assert "Demo 2" in svg and "303.000000" in svg and "#bc2576" in svg
    assert render_figure(fig, file_format="png", ylabel="Intensity", dpi=90).startswith(b"\x89PNG")

