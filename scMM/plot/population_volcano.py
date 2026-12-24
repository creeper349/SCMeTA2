"""Clickable population contrasts and a non-destructive spectrum peak guide."""
from __future__ import annotations

from html import escape
from unicodedata import east_asian_width

import numpy as np
import plotly.graph_objects as go

from .spectrum_comparison import spectrum_color
from .spectrum_labels import PEAK_GUIDE, annotation_text, label_spectrum


_SCOPES = {"fdr_global": "全局 FDR", "fdr": "本次比较 FDR"}


def _short_label(name):
    """Fit two labels in a side-by-side panel, keeping the full hover names."""
    width = 0
    for pos, char in enumerate(name):
        width += 2 if east_asian_width(char) in "WF" else 1
        if width > 17:
            return escape(name[:pos]) + "…"
    return escape(name)


def population_volcano(frame, name_a, name_b, *, fdr_col="fdr_global", alpha=.05, min_log2fc=1.):
    """Plot one contrast without reordering or recalculating its statistics.

    Every selectable point carries the original matrix column in customdata[0].
    Plotly point indices are local to a trace and cannot identify a feature.
    """
    if fdr_col not in _SCOPES:
        raise ValueError("请选择全局 FDR 或本次比较 FDR。")
    alpha, min_log2fc = float(alpha), float(min_log2fc)
    if not 0 < alpha <= 1 or not np.isfinite(min_log2fc) or min_log2fc < 0:
        raise ValueError("FDR 阈值应大于 0 且不超过 1，倍数变化阈值应为非负有限数。")

    def numbers(column):
        return frame[column].to_numpy(dtype=float, na_value=np.nan)

    x, q, mz = numbers("log2fc"), numbers(fdr_col), numbers("mz")
    valid = np.isfinite(x) & np.isfinite(mz) & (q >= 0) & (q <= 1)
    indices = numbers("feature_index")
    ids = indices[valid]
    if not (np.isfinite(ids) & (ids == np.floor(ids)) & (ids >= 0) & (ids < 2**53)).all():
        raise ValueError("特征列号必须是可精确表示的非负整数。")
    # Keep measured zeros in the hover details. Only the plotting coordinate
    # needs a finite value, and positive subnormal probabilities remain exact.
    floor = np.nextafter(0., 1.)
    y = np.zeros_like(q)
    y[valid] = -np.log10(np.maximum(q[valid], floor))
    significant = valid & (q <= alpha) & (np.abs(x) >= min_log2fc) & (x != 0)
    scope = _SCOPES[fdr_col]
    a, b = escape(str(name_a)), escape(str(name_b))
    means_a, means_b = numbers("mean_a"), numbers("mean_b")
    p, n_a, n_b = numbers("p_value"), numbers("n_a"), numbers("n_b")
    features = frame["feature_id"].astype(str).to_numpy()
    notes = ([escape(annotation_text(s)) for s in frame["annotation"]]
             if "annotation" in frame else None)
    hover = (
        "<b>m/z %{customdata[2]:.6f}</b>" + ("%{hovertext}" if notes is not None else "")
        + "<br>特征 %{customdata[1]}"
        "<br>A · " + a + "　均值 %{customdata[3]:.6g}（n=%{customdata[6]:.0f}）"
        "<br>B · " + b + "　均值 %{customdata[4]:.6g}（n=%{customdata[7]:.0f}）"
        "<br>log2(A / B)　%{x:+.4g}<br>p 值　%{customdata[5]:.4g}"
        "<br>" + scope + "　%{customdata[8]:.4g}<extra></extra>"
    )
    figure = go.Figure()
    # Draw the neutral layer first. Thresholds are shapes underneath the data,
    # never extra traces or synthetic selectable legend points.
    layers = (
        ("other", valid & ~significant, "其他", "#94A5B8"),
        ("b", significant & (x < 0), "B 升高", spectrum_color(1)),
        ("a", significant & (x > 0), "A 升高", spectrum_color(0)),
    )
    scatter = go.Scattergl if np.count_nonzero(valid) > 2000 else go.Scatter
    for group, mask, title, color in layers:
        positions = np.flatnonzero(mask)
        if not positions.size:
            continue
        # Mixed Python lists avoid casting column IDs to floats or strings when
        # Streamlit serializes hover fields of differing types.
        details = [[int(indices[i]), features[i], mz[i], means_a[i], means_b[i],
                    p[i], n_a[i], n_b[i], q[i]] for i in positions]
        active = group != "other"
        figure.add_trace(scatter(
            x=x[mask], y=y[mask], customdata=details, mode="markers",
            hovertext=None if notes is None else ["<br>" + notes[i] if notes[i] else "" for i in positions],
            name=f"{title}（{len(positions)}）", hovertemplate=hover,
            marker=dict(size=10 if active else 8, color=color, opacity=.92 if active else .68,
                        line=dict(color="#FFFFFF", width=.7)),
            selected=dict(marker=dict(size=14, opacity=1)),
            unselected=dict(marker=dict(opacity=.48)),
            meta=dict(scmm_direction=group, scmm_marker_outline=True,
                      scmm_marker_area=1.5 if active else 1., scmm_alpha_scale=1. if active else .75),
        ))

    cutoff = -np.log10(alpha)
    line = dict(color="#73879E", width=1.2, dash="dash")
    for threshold in sorted({-min_log2fc, min_log2fc}):
        figure.add_shape(type="line", layer="below", xref="x", yref="y domain",
                         x0=threshold, x1=threshold, y0=0, y1=1, line=line)
    figure.add_shape(type="line", layer="below", xref="x domain", yref="y",
                     x0=0, x1=1, y0=cutoff, y1=cutoff, line=line)
    if not valid.any():
        figure.add_annotation(x=.5, y=.5, xref="paper", yref="paper", showarrow=False,
                              text="当前比较没有可绘制的特征", font=dict(color="#536980"))
    max_x = max(float(np.max(np.abs(x[valid]), initial=0)), min_log2fc) or 1.
    max_y = max(float(np.max(y[valid], initial=0)), cutoff) or 1.
    title = (f'<span style="color:{spectrum_color(0)}">A · {_short_label(str(name_a))}</span>'
             f'　/　<span style="color:{spectrum_color(1)}">B · {_short_label(str(name_b))}</span>')
    subtitle = f"{scope} ≤ {alpha:g}　·　|log2FC| ≥ {min_log2fc:g}"
    if np.any(valid & (q == 0)):
        subtitle += "　·　FDR=0 显示在顶端"
    figure.update_layout(
        template="plotly_white", height=480, margin=dict(l=60, r=16, t=102, b=52),
        title=dict(text=title + '<br><span style="font-size:12px">' + subtitle + '</span>',
                   x=.025, y=.975, xanchor="left", yanchor="top", font=dict(size=15)),
        font=dict(color="#263D55", size=12), hovermode="closest", hoverdistance=12,
        hoverlabel=dict(align="left"), dragmode="zoom", clickmode="event+select",
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", traceorder="reversed"),
        xaxis=dict(title="log2(A / B)", range=[-1.08 * max_x, 1.08 * max_x],
                   showgrid=False, zeroline=True, zerolinecolor="#D3DFEB"),
        yaxis=dict(title=f"−log10({scope})", range=[-.035 * max_y, 1.08 * max_y],
                   zeroline=True, zerolinecolor="#D3DFEB", gridcolor="#EDF2F7"),
        uirevision=f"{a}|{b}|{fdr_col}|{alpha}|{min_log2fc}",
        meta=dict(scmm_plot="population_volcano", scmm_export_title=f"A · {name_a} vs B · {name_b}",
                  scmm_fdr_column=fdr_col, scmm_omitted=int((~valid).sum())),
    )
    return figure


def highlight_peak(fig, mz, annotation=""):
    """Mark one mass in every comparison panel without changing data or zoom."""
    mz = float(mz)
    if not np.isfinite(mz) or mz <= 0:
        raise ValueError("高亮 m/z 必须为正的有限数。")
    panels = dict.fromkeys((t.xaxis or "x", t.yaxis or "y") for t in fig.data)
    fig.layout.shapes = tuple(s for s in fig.layout.shapes if s.name != PEAK_GUIDE)
    for xref, yref in panels:
        fig.add_shape(name=PEAK_GUIDE, type="line", xref=xref, yref=yref + " domain",
                      x0=mz, x1=mz, y0=0, y1=1, layer="below",
                      line=dict(color="#BC2576", width=1.4, dash="dash"), opacity=.52)
    return label_spectrum(fig, selected=mz, annotation=annotation)
