"""Feature identity, threshold rules, spectrum linking, and static exports."""
import json

import numpy as np
import pandas as pd
import pytest

from scMM.plot.export import render_figure
from scMM.plot.population_volcano import highlight_peak, population_volcano
from scMM.plot.spectrum_comparison import comparison_figure, spectrum_color


def _contrast():
    # Deliberately unrelated frame labels, row positions and matrix columns.
    return pd.DataFrame(dict(
        a=0, b=1, feature_index=[27, 89, 51, 14, 63, 107, 7],
        feature_id=["f27", "f89", "f51", "f14", "f63", "f107", "f7"],
        mz=[104., 203., 321., 401., 702., 758.5659, 850.],
        n_a=12, n_b=12, mean_a=[2., 1., 4., 8., 16., 3., 64.], mean_b=2.,
        log2fc=[0., -1., 1., 2., 3., .6, 5.],
        p_value=.003, fdr=.01, fdr_global=[.01, .05, .05, .051, np.nan, .03, .002],
    ), index=[6, 13, 4, 0, 15, 19, 99])


def _by_direction(fig):
    return {t.meta["scmm_direction"]: {d[0] for d in t.customdata} for t in fig.data}


def test_population_volcano_preserves_integer_feature_indices_and_exact_coordinates():
    frame = _contrast().sort_values("mean_a")
    original = frame.copy(deep=True)
    fig = population_volcano(frame, "Control", "Treated")
    assert _by_direction(fig) == {"a": {51, 7}, "b": {89}, "other": {27, 14, 107}}
    assert fig.layout.meta["scmm_omitted"] == 1
    assert "Control" in fig.layout.title.text and "Treated" in fig.layout.title.text
    assert "全局" in fig.layout.yaxis.title.text
    expected = frame.set_index("feature_index")
    for trace in fig.data:
        assert trace.mode == "markers" and trace.hovertemplate
        if trace.meta["scmm_direction"] in {"a", "b"}:
            row = 0 if trace.meta["scmm_direction"] == "a" else 1
            assert trace.marker.color == spectrum_color(row)
        for x, y, details in zip(trace.x, trace.y, trace.customdata):
            feature = expected.loc[details[0]]
            assert x == feature.log2fc and y == -np.log10(feature.fdr_global)
            assert details[1:3] == [feature.feature_id, feature.mz]
            assert details[3:6] == [feature.mean_a, feature.mean_b, feature.p_value]
    wire = json.loads(fig.to_json())
    assert all(type(d[0]) is int for t in wire["data"] for d in t["customdata"])
    assert all(shape.layer == "below" for shape in fig.layout.shapes)
    vertical = [s.x0 for s in fig.layout.shapes if s.yref == "y domain"]
    horizontal = [s.y0 for s in fig.layout.shapes if s.xref == "x domain"]
    assert vertical == [-1., 1.] and horizontal == [-np.log10(.05)]
    pd.testing.assert_frame_equal(frame, original, check_exact=True)


def test_pairwise_fdr_and_no_fold_threshold_keep_zero_effect_neutral():
    frame = _contrast()
    fig = population_volcano(frame, "A", "B", fdr_col="fdr", alpha=.01, min_log2fc=0.)
    assert _by_direction(fig) == {"a": {51, 14, 63, 107, 7}, "b": {89}, "other": {27}}
    assert len(fig.layout.shapes) == 2
    assert "本次比较" in fig.layout.yaxis.title.text
    for trace in fig.data:
        np.testing.assert_array_equal(trace.y, np.full(len(trace.y), 2.))


def test_zero_fdr_and_invalid_coordinates_are_not_selectable_placeholders():
    frame = _contrast()
    frame["fdr_global"] = [0., 1., -.01, 1.2, np.nan, .01, .02]
    frame.loc[frame.feature_index == 107, "log2fc"] = np.inf
    frame.loc[frame.feature_index == 7, "mz"] = np.nan
    fig = population_volcano(frame, "A", "B")
    assert _by_direction(fig) == {"other": {27, 89}}
    assert np.isfinite(fig.data[0].y).all()
    assert fig.data[0].customdata[0][8] == 0.
    assert fig.data[0].y[1] == 0. < fig.data[0].y[0]
    assert "FDR=0" in fig.layout.title.text
    empty = population_volcano(frame.iloc[2:], "A", "B")
    assert not empty.data and empty.layout.annotations


def test_large_comparison_keeps_each_id_once_in_webgl():
    frame = pd.concat([_contrast()] * 300, ignore_index=True)
    frame["feature_index"] = 15 + np.arange(len(frame))[::-1]
    fig = population_volcano(frame, "Control", "Treatment", fdr_col="fdr")
    payload = json.loads(fig.to_json())["data"]
    assert all(item["type"] == "scattergl" for item in payload)
    assert sorted(c[0] for item in payload for c in item["customdata"]) == sorted(frame.feature_index)


@pytest.mark.parametrize("opts", [
    {"alpha": 0}, {"alpha": 1.1}, {"min_log2fc": -1}, {"min_log2fc": np.nan},
    {"fdr_col": "p_value"},
])
def test_invalid_thresholds_and_scope(opts):
    with pytest.raises(ValueError):
        population_volcano(_contrast(), "A", "B", **opts)


def test_fractional_column_is_never_silently_rounded():
    frame = _contrast()
    frame["feature_index"] = frame.feature_index + .2
    with pytest.raises(ValueError):
        population_volcano(frame, "A", "B")


def _spectrum(mode):
    return comparison_figure(
        [100., 758.5659, 800.], [[1., 4., 8.], [8., 1., 4.], [2., 0., 6.]],
        ["Control", "Treated", "Third"], mode=mode, x_range=(757.5, 759.5), ylabel="Intensity",
    )


@pytest.mark.parametrize("mode", ["overlay", "mirror", "difference", "stack"])
def test_highlight_preserves_all_sticks_axis_ranges_and_annotations(mode):
    fig = _spectrum(mode)
    traces = json.loads(fig.to_json())["data"]
    axes = {k: fig.layout[k].range for k in fig.layout if k.startswith(("xaxis", "yaxis"))}
    titles = [a.text for a in fig.layout.annotations if a.name is None]
    fig.add_shape(name="existing", type="line", x0=758, x1=759, y0=0, y1=0)
    for mz in [758.123, 758.5659]:
        assert highlight_peak(fig, mz) is fig
        assert len(fig.layout.shapes) == (4 if mode == "stack" else 2)
        assert fig.layout.shapes[0].name == "existing"
        for i, s in enumerate(fig.layout.shapes[1:], 1):
            ref = str(i) if i > 1 else ""
            assert (s.xref, s.yref) == ("x" + ref, "y" + ref + " domain")
            assert s.x0 == s.x1 == mz and (s.y0, s.y1) == (0, 1)
        label = fig.layout.annotations[-1]
        assert label.x == mz and label.text == f"m/z {mz:.6f}"
        assert not label.captureevents
        assert [a.text for a in fig.layout.annotations[:-1] if a.name is None] == titles
        if mz == 758.5659:
            assert not any(a.name == "scmm_peak_label" for a in fig.layout.annotations)
    assert json.loads(fig.to_json())["data"] == traces
    assert axes == {k: fig.layout[k].range for k in axes}
    with pytest.raises(ValueError):
        highlight_peak(fig, np.nan)


def test_original_svg_and_png_exporters_support_both_figures():
    volcano = population_volcano(_contrast(), "Control", "Treated")
    stack = highlight_peak(_spectrum("stack"), 758.5659)
    for fig in (volcano, stack):
        svg = render_figure(fig, font_family="Microsoft YaHei", file_format="svg", dpi=90)
        png = render_figure(fig, font_family="Microsoft YaHei", file_format="png", dpi=90)
        assert b"<svg" in svg and png.startswith(b"\x89PNG")
        if fig is stack:
            assert svg.count(b"m/z 758.565900") == 1
        else:
            assert b"#2563eb" in svg.lower() and b"#e26134" in svg.lower()


def test_annotated_hover_retains_streamlit_column_ids_and_missing_values():
    frame = _contrast().sort_values("p_value")
    frame["annotation"] = ["PC 34:2", np.nan, "", "PE", "", None, "A&B"]
    fig = population_volcano(frame, "Control", "Treated")
    hover = {details[0]: text for t in fig.data for details, text in zip(t.customdata, t.hovertext)}
    assert hover[27] == "<br>PC 34:2" and hover[89] == ""
    assert hover[7] == "<br>A&amp;B" and hover[107] == ""
    assert all("%{hovertext}" in t.hovertemplate for t in fig.data)
    assert all(type(row[0]) is int for t in json.loads(fig.to_json())["data"] for row in t["customdata"])


def test_highlight_replaces_automatic_label_and_retains_full_hover_and_static_export():
    values = np.array([[30., 100., 12., 5.], [10., 3., 48., 20.]])
    fig = comparison_figure([601., 700., 758., 800.], values, ["A", "B"], mode="mirror",
                            annotations=["PE 36:2", "LPC 18:0", "PC 34:2", "PC 36:1"],
                            label_width=560, relative=True, x_range=(695., 760.))
    highlight_peak(fig, 758., annotation="PC 34:2")
    highlight_peak(fig, 758., annotation="PC 34:2")
    assert fig.layout.meta["scmm_label_width"] == 560
    assert sum(s.name == "scmm_selected_mass" for s in fig.layout.shapes) == 1
    assert sum("758." in a.text for a in fig.layout.annotations) == 1
    assert fig.layout.annotations[-1].text == "m/z 758.000000<br>PC 34:2"
    assert all("601." not in a.text and "800." not in a.text for a in fig.layout.annotations)
    assert fig.data[1].hovertext[2] == "<br>PC 34:2"
    svg = render_figure(fig, file_format="svg", font_family="Microsoft YaHei")
    assert b"m/z 758.000000" in svg and b"PC 34:2" in svg
