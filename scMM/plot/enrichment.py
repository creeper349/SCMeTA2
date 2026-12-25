"""Shared term positions, statistics and legends for enrichment charts."""

import io
import textwrap
from html import escape, unescape

import matplotlib as mpl
import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .density import plotly_scale
from .ticks import tidy_numeric_ticks


_SYMBOLS = {"circle": "o", "diamond": "D", "square": "s", "triangle-up": "^",
            "triangle-down": "v", "pentagon": "p", "hexagon": "h", "star": "*"}
_INK, _GRID, _BAND, _REF = "#20364a", "#e0e7eb", "#f4f8fa", "#748899"


def _bar_colors(cmap, groups):
    values = np.linspace(.84, .16, len(groups))
    if cmap == "RdBu_r":
        directions = {"up": .84, "upregulated": .84, "上调": .84,
                      "down": .16, "downregulated": .16, "下调": .16}
        values = [directions.get(name.casefold(), v) for name, v in zip(groups, values)]
    return [mpl.colors.to_hex(mpl.colormaps[cmap](v)) for v in values]


def _hover(row, score_label, q_label, count_label):
    lines = [f"<b>{escape(row.term)}</b> · {escape(row.term_id)}", escape(row.group),
             f"{count_label}: {row.hits:.4g} / {row.term_size:.4g}",
             f"{score_label}: {row.enrichment:.4g}"]
    if np.isfinite(row.lower) and np.isfinite(row.upper):
        lines.append(f"Interval: {row.lower:.4g} – {row.upper:.4g}")
    if np.isfinite(row.p_value):
        p_label = "Combined P" if np.isfinite(row.lower) else "P"
        lines.append(f"{p_label}: {row.p_value:.3g}")
    if np.isfinite(row.fdr):
        lines.append(f"{q_label}: {row.fdr:.3g}")
    if np.isfinite(row.stability) and np.isfinite(row.lower):
        lines.append(f"Stability: {row.stability:.1%}")
    return "<br>".join(lines)


def enrichment_figure(table, kind="bubble", *, ranked=False, top=20, sort_by="fdr",
                      color_by="fdr", bar_by="fdr", q_label=None, threshold=.05,
                      cmap=None, show_intervals=True, wrap=32, score_label=None):
    """Plot the top distinct term IDs with the same row for every comparison."""
    aliases = {"term_size": "size", "fdr": "q_value", "enrichment": "score",
               "lower": "score_lower", "upper": "score_upper"}
    data = table.rename(columns={key: label for label, key in aliases.items() if label not in table})
    for column in ("lower", "upper", "stability", "p_value"):
        if column not in data:
            data[column] = np.nan
    for column in ("term", "term_id", "group"):
        data[column] = data[column].astype(str)
    bubble = kind == "bubble"
    x_key = "enrichment" if bubble else bar_by
    data["significance"] = -np.log10(data.fdr.clip(lower=np.finfo(float).tiny, upper=1))
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=[x_key, color_by] if bubble else [x_key])
    if data.empty:
        raise ValueError("No terms with finite values for this chart.")
    score_label = score_label or ("Enrichment score" if ranked else "Fold enrichment")
    sampled = data.lower.notna().any()
    count_label = "Median hits" if sampled else "Hits"
    q_label = q_label or ("Combined q" if sampled else "BH FDR")
    titles = dict(enrichment=score_label, fdr=f"−log10 ({q_label})", hits=count_label, stability="Stability (%)")
    data["order"] = data[sort_by].abs() if sort_by == "enrichment" else data[sort_by]
    terms = (data.sort_values("order", ascending=sort_by == "fdr", kind="stable")
             .drop_duplicates("term_id").set_index("term_id").term.head(top))
    data = data[data.term_id.isin(terms.index)].copy()
    groups = data.group.unique().tolist()
    cmap = cmap or ("viridis" if bubble else "RdBu_r" if len(groups) <= 2 else "tab20")
    repeated = terms.duplicated(keep=False)
    labels = [textwrap.fill(f"{name} ({key})" if repeated[key] else name, width=wrap)
              for key, name in terms.items()]
    # One row may contain several traces, or a long ontology label on multiple lines.
    pitch = max(40, (31 if bubble else 22) * len(groups) + 6)
    row_heights = [max(pitch, 18 * (label.count("\n") + 1) + 10) for label in labels]
    edges = np.cumsum([0, *row_heights])
    centers = (edges[:-1] + edges[1:]) / 2
    data["y"] = data.term_id.map(dict(zip(terms.index, centers)))
    data["stability_pct"] = data.stability * 100
    metrics = {"fdr": "significance", "stability": "stability_pct"}
    x_name = metrics.get(x_key, x_key)
    color_name = metrics.get(color_by, color_by)
    width = pitch * .82 / len(groups)
    max_hits = max(data.hits.max(), 1.)
    figure = go.Figure()
    shapes = [dict(type="rect", xref="paper", x0=0, x1=1, y0=y0, y1=y1,
                   line_width=0, fillcolor=_BAND, layer="below")
              for y0, y1 in zip(edges[::2], edges[1::2])]
    reference = None
    if x_key == "enrichment":
        reference = 0 if ranked else 1
    elif x_key == "fdr" and threshold and 0 < threshold < 1:
        reference = -np.log10(threshold)
    if reference is not None:
        shapes.append(dict(type="line", x0=reference, x1=reference, yref="paper", y0=0, y1=1,
                           line=dict(color=_REF, width=1.2, dash="dash"), layer="between"))
    bounds = [0, reference or 0, data[x_name].min(), data[x_name].max()]
    colors = _bar_colors(cmap, groups)
    for i, group in enumerate(groups):
        rows = data.loc[data.group == group]
        y = rows.y + width * (i - (len(groups) - 1) / 2)
        common = dict(
            name=group, x=rows[x_name].tolist(), y=y.tolist(), showlegend=True, legendgroup=group,
            customdata=rows[["term_id", "group"]].values.tolist(),
            hovertext=[_hover(row, score_label, q_label, count_label) for row in rows.itertuples()],
            hovertemplate="%{hovertext}<extra></extra>",
        )
        if not bubble:
            figure.add_bar(**common, orientation="h", width=width * .84, marker_color=colors[i])
            continue
        if show_intervals:
            for yy, lo, hi in zip(y, rows.lower, rows.upper):
                if np.isfinite(lo) and np.isfinite(hi):
                    bounds.extend([lo, hi])
                    shapes.append(dict(type="line", x0=lo, x1=hi, y0=yy, y1=yy, legendgroup=group,
                                       line=dict(color=_REF, width=1.5), layer="between"))
        symbol = list(_SYMBOLS)[i % len(_SYMBOLS)]
        figure.add_scatter(**common, mode="markers", marker=dict(
            size=(23 * np.sqrt(rows.hits / max_hits)).tolist(), symbol=symbol,
            color=rows[color_name].tolist(), coloraxis="coloraxis", opacity=.95,
            line=dict(width=.85, color="white")))
    if bubble:
        legend_hits = np.unique(data.hits[data.hits > 0])
        indices = np.linspace(0, len(legend_hits) - 1, num=min(3, len(legend_hits))).round().astype(int)
        for hits in legend_hits[indices]:
            figure.add_scatter(x=[None], y=[None], mode="markers", hoverinfo="skip", showlegend=True,
                               marker=dict(color=_REF, size=23 * np.sqrt(hits / max_hits)),
                               name=f"{count_label}: {hits:.3g}", meta={"size_key": True})
        figure.update_layout(coloraxis=dict(colorscale=plotly_scale(cmap), cmin=0,
                             cmax=100 if color_by == "stability" else max(1., data[color_name].max()),
                             colorbar=dict(title=dict(text=titles[color_by], side="right"),
                                           len=.84, thickness=14, outlinewidth=0, nticks=6)))
    pad = max(np.ptp(bounds), .01) * .075
    xmin = min(bounds) - (pad if bubble or min(bounds) < 0 else 0)
    xmax = max(bounds) + pad
    if not np.ptp(bounds):
        xmax = 1
    if x_key == "stability":
        xmin, xmax = 0, 100
    if x_key == "fdr" and reference is not None:
        figure.add_annotation(x=reference, y=1, yref="paper", yanchor="bottom", showarrow=False,
                              text=f"{q_label} = {threshold:g}", font=dict(size=11, color=_REF))
    figure.update_xaxes(title=titles[x_key], range=[xmin, xmax], minallowed=xmin, maxallowed=xmax,
                        showgrid=True, gridcolor=_GRID, zeroline=False)
    figure.update_yaxes(tickvals=centers.tolist(), ticktext=[escape(label).replace("\n", "<br>") for label in labels],
                        range=[int(edges[-1]), 0], minallowed=0, maxallowed=int(edges[-1]),
                        automargin=True, showgrid=False, zeroline=False, ticklabelstandoff=8)
    title = "Ranked metabolite set enrichment" if ranked else "Metabolite over-representation"
    figure.update_layout(
        title=title, template="plotly_white", plot_bgcolor="white", paper_bgcolor="white",
        font_color=_INK, shapes=shapes, barmode="overlay", height=max(420, int(edges[-1]) + 170),
        margin=dict(t=65, b=110, r=38, l=12), legend=dict(orientation="h", y=-60 / max(250, edges[-1]),
                                                        x=0, yanchor="top", font_size=12),
        meta={"scmm_plot": "enrichment", "scmm_cmap": cmap, "scmm_overlay_points": bubble,
              "scmm_export_title": title, "scmm_export_height": max(4., edges[-1] / 96 + 1.8)},
    )
    return figure


def render_enrichment(figure, *, file_format="svg", width=8, height=None, dpi=300,
                      font_family="sans-serif", font_size=10, title=None, xlabel=None, ylabel="",
                      cmap=None, marker_size=20, alpha=.9, line_width=1.5, legend=True,
                      grid=True, xlim=None, ylim=None, **_):
    """Draw the shared geometry directly, retaining editable SVG labels."""
    layout = figure.layout
    cmap = cmap or layout.meta["scmm_cmap"]
    with mpl.rc_context({"font.family": font_family, "font.size": font_size, "svg.fonttype": "none"}):
        canvas = Figure(figsize=(width, height or layout.meta["scmm_export_height"]), dpi=dpi,
                        layout="constrained")
        ax = canvas.subplots()
        ax.set_axisbelow(True)
        if grid:
            ax.grid(axis="x", color=_GRID, linewidth=.7)
        for shape in layout.shapes:
            if shape.type == "rect":
                ax.axhspan(shape.y0, shape.y1, color=_BAND, linewidth=0, zorder=-1)
            elif shape.yref == "paper":
                ax.axvline(shape.x0, color=_REF, linewidth=line_width * .7, linestyle="--", zorder=1)
            else:
                ax.hlines(shape.y0, shape.x0, shape.x1, color=_REF, linewidth=line_width, zorder=2)
        for note in layout.annotations:
            ax.annotate(note.text, (note.x, 1.), xycoords=ax.get_xaxis_transform(), xytext=(0, 2),
                        textcoords="offset points", ha="center", color=_REF, fontsize=font_size * .85)
        handles = []
        colors = _bar_colors(cmap, [trace.name for trace in figure.data if trace.type == "bar"])
        for i, trace in enumerate(figure.data):
            if trace.type == "bar":
                bars = ax.barh(trace.y, trace.x, height=trace.width, color=colors[i], alpha=alpha, label=trace.name)
                handles.append(bars)
                continue
            scale = np.sqrt(marker_size / 20) * .75
            size_key = trace.meta and trace.meta.get("size_key")
            symbol = _SYMBOLS[trace.marker.symbol or "circle"]
            handles.append(Line2D([], [], marker=symbol, color=_REF, linestyle="none", label=trace.name,
                                  markersize=trace.marker.size * scale if size_key else 7))
            if not size_key:
                coloraxis = layout.coloraxis
                dots = ax.scatter(trace.x, trace.y, s=(np.asarray(trace.marker.size) * scale) ** 2,
                                  marker=symbol, c=trace.marker.color, cmap=cmap, alpha=alpha, zorder=3,
                                  vmin=coloraxis.cmin, vmax=coloraxis.cmax, edgecolors="white", linewidths=.7)
        if not colors:
            canvas.colorbar(dots, ax=ax, label=coloraxis.colorbar.title.text, shrink=.84, aspect=32)
        ax.set_xlim(xlim or layout.xaxis.range)
        ax.set_ylim(ylim or layout.yaxis.range)
        ax.set_yticks(layout.yaxis.tickvals, [unescape(t.replace("<br>", "\n")) for t in layout.yaxis.ticktext])
        ax.set_title(layout.meta["scmm_export_title"] if title is None else title, pad=18, loc="left",
                     weight="bold", color=_INK)
        ax.set_xlabel(layout.xaxis.title.text if xlabel is None else xlabel, labelpad=8)
        ax.set_ylabel(ylabel)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=_INK)
        if legend:
            anchor = ax.transAxes + mpl.transforms.ScaledTranslation(0, -font_size * 4.5 / 72, canvas.dpi_scale_trans)
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 0), bbox_transform=anchor,
                      ncols=min(3, len(handles)), fontsize=.9 * font_size, frameon=False, handletextpad=.45,
                      columnspacing=1.2, labelspacing=1.)
        tidy_numeric_ticks(canvas)
        output = io.BytesIO()
        canvas.savefig(output, format=file_format, dpi=dpi, bbox_inches="tight")
        return output.getvalue()
