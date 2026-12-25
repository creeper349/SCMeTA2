from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest

from scMM.plot.enrichment import enrichment_figure, render_enrichment


@pytest.fixture
def results():
    return pd.DataFrame({
        "term_id": ["LION:1", "LION:2", "LION:1", "LION:3"],
        "term": ["Phosphatidylcholines", "Ceramides", "Phosphatidylcholines", "Ceramides"],
        "group": ["Upregulated", "Upregulated", "Downregulated", "Downregulated"],
        "hits": [2.5, 5, 1, 10], "size": [12, 14, 12, 20],
        "p_value": [.012, .001, .5, .01], "fdr": [.04, .005, .65, .02],
        "enrichment": [2.3, 4.1, .6, 3.2], "stability": [.8, .97, .1, .89],
        "lower": [2, 3.5, .5, 2.4], "upper": [2.4, 4.8, .9, 3.7],
    })


def test_grouped_bubbles_keep_term_ids_hit_areas_and_intervals(results):
    fig = enrichment_figure(results, color_by="stability", q_label="Combined q")
    assert fig.layout.yaxis.ticktext == ("Ceramides (LION:2)", "Ceramides (LION:3)", "Phosphatidylcholines")
    assert fig.layout.coloraxis.cmax == 100
    up, down = fig.data[:2]
    assert up.marker.symbol != down.marker.symbol
    assert up.customdata[0] == ["LION:1", "Upregulated"]
    assert up.y[0] < fig.layout.yaxis.tickvals[-1] < down.y[0]
    assert np.isclose((up.marker.size[1] / up.marker.size[0]) ** 2, 2.)
    assert tuple(up.marker.color) == (80, 97)
    assert "Combined q: 0.04" in up.hovertext[0]
    intervals = [(shape.x0, shape.x1) for shape in fig.layout.shapes
                 if shape.type == "line" and shape.yref != "paper"]
    assert intervals == list(zip(results.lower, results.upper))
    assert fig.layout.xaxis.maxallowed > max(results.upper)
    assert fig.layout.yaxis.minallowed == 0


def test_top_limits_terms_not_groups_and_signed_ranking(results):
    results.loc[2, "enrichment"] = -5
    fig = enrichment_figure(results, kind="bar", bar_by="enrichment", sort_by="enrichment",
                            top=1, ranked=True, score_label="Signed KS")
    assert fig.layout.xaxis.title.text == "Signed KS"
    assert fig.layout.yaxis.ticktext == ("Phosphatidylcholines",)
    assert len(fig.data) == 2
    up, down = fig.data
    assert up.x[0] == 2.3 and down.x[0] == -5
    assert up.y[0] + up.width < down.y[0]
    assert up.marker.color != down.marker.color
    assert fig.layout.xaxis.minallowed < -5
    assert any(line.type == "line" and line.x0 == 0 for line in fig.layout.shapes)


@pytest.mark.parametrize("kind", ["bubble", "bar"])
def test_workbench_enrichment_redraw_svg_and_png(results, kind):
    from scMM.webapp import _matplotlib_plotly_bytes

    fig = enrichment_figure(results, kind=kind, q_label="Combined q", threshold=.1, cmap="plasma")
    svg = _matplotlib_plotly_bytes(fig, redraw=render_enrichment, file_format="svg", dpi=90)
    labels = [node.text for node in ElementTree.fromstring(svg).iter("{http://www.w3.org/2000/svg}text")]
    assert "Phosphatidylcholines" in labels
    assert "Upregulated" in labels and "Downregulated" in labels
    assert "−log10 (Combined q)" in labels
    if kind == "bar":
        assert "Combined q = 0.1" in labels
    png = _matplotlib_plotly_bytes(fig, redraw=render_enrichment, title="Example",
                                   file_format="png", dpi=90, font_family="Arial")
    assert png.startswith(b"\x89PNG")


def test_basic_table_without_bootstrapping_and_zero_q(results):
    table = results.iloc[:2].drop(columns=["lower", "upper", "stability"]).rename(columns={"size": "term_size"})
    table.loc[0, "fdr"] = 0.
    table.loc[1, "term"] = "Very long lipid ontology term & physical property"
    fig = enrichment_figure(table, wrap=20)
    assert all(np.isfinite(fig.data[0].marker.color))
    assert "<br>" in fig.layout.yaxis.ticktext[1]
    assert "Hits: 5 / 14" in fig.data[0].hovertext[1]
    assert all(shape.yref == "paper" for shape in fig.layout.shapes if shape.type == "line")
    with pytest.raises(ValueError):
        enrichment_figure(table, color_by="stability")


def test_native_s2isomer_names_and_combined_q_label(results):
    table = results.rename(columns={"size": "term_size", "fdr": "q_value", "enrichment": "score",
                                    "lower": "score_lower", "upper": "score_upper"})
    fig = enrichment_figure(table)
    assert fig.layout.coloraxis.colorbar.title.text == "−log10 (Combined q)"
    assert "Median hits: 2.5 / 12" in fig.data[0].hovertext[0]
    assert "Combined P: 0.012" in fig.data[0].hovertext[0]
    assert "Combined q: 0.04" in fig.data[0].hovertext[0]
    table[["score_lower", "score_upper"]] = np.nan
    fig = enrichment_figure(table)
    assert "BH FDR" in fig.layout.coloraxis.colorbar.title.text
    assert "Stability" not in fig.data[0].hovertext[0]
