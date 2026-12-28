"""Linked plots for the parameter comparison page."""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from ..trial_compare import PARAMETERS

BLUE = "#2563AD"
TEAL = "#087F78"
ORANGE = "#C45423"
GREY = "#65788D"
PURPLE = "#8056AC"

METRICS = {
    "median": ("每细胞检出特征数", "Detected features per cell", BLUE),
    "features": ("保留特征数", "Retained features", TEAL),
    "cell_rate": ("细胞对照检出率", "Cell target recall", BLUE),
    "bg_rate": ("背景对照误检率", "Background false positive rate", ORANGE),
    "ctrl_fdp": ("对照集 FDP", "False discovery proportion in controls", ORANGE),
    "sparse_rate": ("低检出细胞比例", "Low-feature cells", PURPLE),
    "empty_rate": ("全零细胞比例", "Cells without detections", PURPLE),
    "coverage": ("对照覆盖率", "Control coverage", TEAL),
    "confirmed_rate": ("已确认目标召回率", "Confirmed target recall", BLUE),
    "cells": ("提取细胞数", "Confirmed cells", TEAL),
    "trusted_rate": ("可信脉冲召回率", "Trusted pulse recall", BLUE),
    "weak_rate": ("弱脉冲召回率", "Weak pulse recall", PURPLE),
    "blank_per_1000": ("每千背景帧假事件数", "False events per 1,000 background frames", ORANGE),
}
COUNTS = {
    "bg_rate": ("bg_hits", "bg_total"),
    "cell_rate": ("cell_hits", "cell_total"),
    "trusted_rate": ("trusted", "trusted_total"),
    "weak_rate": ("weak", "weak_total"),
    "ctrl_fdp": ("bg_hits", "discoveries"),
    "sparse_rate": ("sparse", "cells"),
    "empty_rate": ("empty", "cells"),
    "confirmed_rate": ("confirmed_hits", "confirmed_total"),
    "coverage": ("matched", "eligible"),
}


def _layout(fig, title, xlabel, ylabel, legend=False):
    fig.update_layout(
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        showlegend=legend,
        height=285,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font_size=11),
        margin=dict(l=12, t=33 if legend else 12, r=16, b=9),
        meta={"scmm_export_title": title},
        hoverlabel=dict(namelength=-1),
    )
    fig.update_yaxes(gridcolor="#E2E8F0", zeroline=False)
    return fig


def _guides(fig, a, b):
    for x, color, dash in ((a, GREY, "dash"), (b, TEAL, "solid")):
        if x is not None and np.isfinite(x):
            fig.add_vline(x=float(x), line_color=color, line_dash=dash, line_width=1.5)


def curve(table, field, metrics, a, b, detail=None, *, show_iqr=True):
    """The customdata stores the originating setting, independent of sort and display order."""
    table = table.sort_values(field)
    x = table[field].to_numpy()
    fig = go.Figure()
    for key in metrics:
        name, _, color = METRICS[key]
        factor = 100 if key in COUNTS else 1
        if detail is not None and len(metrics) == 1:
            for path, group in detail.sort_values(field).groupby("file"):
                fig.add_scatter(
                    x=group[field],
                    y=group[key] * factor,
                    name="",
                    mode="lines",
                    line=dict(color=GREY, width=1),
                    opacity=0.36,
                    showlegend=False,
                    text=[Path(path).name] * len(group),
                    customdata=group.setting,
                    hovertemplate="%{text}<br>%{x:.6g} · %{y:.4g}<extra></extra>",
                    meta=dict(scmm_alpha_scale=0.36, scmm_line_scale=0.6),
                )
        if key == "median" and show_iqr:
            for col in ("Q1", "Q3"):
                fig.add_scatter(
                    x=x,
                    y=table[col],
                    mode="lines",
                    name="",
                    line=dict(color=color, width=0),
                    fill="tonexty" if col == "Q3" else None,
                    fillcolor="rgba(37,99,173,0.14)",
                    showlegend=False,
                    hoverinfo="skip",
                    meta=dict(scmm_line_scale=0),
                )
        note = ""
        if key in COUNTS and detail is not None and table.attrs.get("average") == "macro":
            note = "%"
        elif key in COUNTS:
            num, den = COUNTS[key]
            note = ["% · " + str(int(i)) + "/" + str(int(n)) for i, n in zip(table[num], table[den])]
        elif key == "median":
            note = [f" · IQR {i:g}–{j:g}" for i, j in zip(table.Q1, table.Q3)]
        fig.add_scatter(
            x=x,
            y=table[key] * factor,
            mode="lines+markers",
            name=name if len(metrics) > 1 else "",
            marker=dict(size=6, color=color),
            line=dict(color=color, width=2),
            customdata=table.setting,
            text=note,
            hovertemplate="%{x:.6g} · %{y:.4g}%{text}<extra>%{fullData.name}</extra>",
        )
    _guides(fig, a, b)
    if metrics[0] in COUNTS and table[metrics].max().max() == 0:
        fig.update_yaxes(range=[0, 100])
    elif metrics[0] in COUNTS:
        fig.update_yaxes(rangemode="tozero")
    title = METRICS[metrics[0]][1] if len(metrics) == 1 else "Control detection rates"
    ylabel = METRICS[metrics[0]][0] if len(metrics) == 1 else "检出率"
    if metrics[0] in COUNTS:
        ylabel += " (%)"
    return _layout(fig, title, PARAMETERS[field][0], ylabel, len(metrics) > 1)


def discrimination(curves, threshold, pr=False):
    """S alone before SNR and zero-fraction filtering. Include tied scores at the cutoff."""
    fig = go.Figure()
    if pr:
        name, x, y = "pr", "recall", "precision"
        title, xlabel, ylabel = f"Precision–recall · AP {curves['ap']:.3f}", "召回率 (%)", "精确率 (%)"
        color = PURPLE
        baseline = 100 * curves["positives"] / (curves["positives"] + curves["negatives"])
        fig.add_hline(y=baseline, line_color=GREY, line_dash="dash")
    else:
        name, x, y = "roc", "FPR", "TPR"
        title, xlabel, ylabel = f"ROC · AUC {curves['auc']:.3f}", "背景对照误检率 (%)", "细胞对照检出率 (%)"
        color = BLUE
        fig.add_scatter(
            x=[0, 100],
            y=[0, 100],
            mode="lines",
            line=dict(dash="dash", color=GREY, width=1),
            hoverinfo="skip",
            name="",
        )
    df = curves[name]
    if pr:
        # Draw an exact staircase in both Plotly and Matplotlib.
        xs, ys = np.repeat(df[x].to_numpy(), 2)[1:], np.repeat(df[y].to_numpy(), 2)[:-1]
        cutoffs = np.repeat(df.cutoff.to_numpy(), 2)[:-1]
    else:
        xs, ys, cutoffs = df[x], df[y], df.cutoff
    fig.add_scatter(
        x=xs * 100,
        y=ys * 100,
        mode="lines",
        line=dict(color=color, width=2.2),
        name="",
        customdata=cutoffs,
        hovertemplate="S ≥ %{customdata:.5g}<br>%{x:.1f}% · %{y:.1f}%<extra></extra>",
    )
    if threshold is not None:
        selected = df[df.cutoff >= threshold].sort_values("cutoff")
        if not selected.empty:
            point = selected.iloc[0]
            fig.add_scatter(
                x=[point[x] * 100],
                y=[point[y] * 100],
                mode="markers",
                marker=dict(color=TEAL, size=10),
                name="B",
                hovertemplate=f"S ≥ {threshold:g}<br>%{{x:.1f}}% · %{{y:.1f}}%<extra>B</extra>",
            )
    fig.update_xaxes(range=[-2, 102])
    fig.update_yaxes(range=[-2, 102])
    return _layout(fig, title, xlabel, ylabel)


def parameter_heatmap(data, x, y, metric, setting):
    _, title, _ = METRICS[metric]
    matrix = data.pivot(index=y, columns=x, values=metric).sort_index(ascending=False)
    ids = data.pivot(index=y, columns=x, values="setting").reindex_like(matrix)
    labels = [[f"{v:.12g}" for v in axis] for axis in (matrix.columns, matrix.index)]
    xx, yy = np.meshgrid(*labels)
    factor = 100 if metric in COUNTS else 1
    z = matrix.to_numpy() * factor
    fig = go.Figure(
        go.Heatmap(
            x=labels[0],
            y=labels[1],
            z=z,
            colorscale="Viridis",
            colorbar=dict(title="%" if factor == 100 else "n", thickness=10),
            texttemplate="%{z:.3g}" if matrix.size <= 36 else None,
            customdata=ids.to_numpy(),
            hovertemplate="%{x} × %{y}<br>%{z:.4g}<extra></extra>",
            xgap=1,
            ygap=1,
        )
    )
    # A scatter layer makes every tile selectable in Streamlit.
    fig.add_scatter(
        x=xx.ravel(),
        y=yy.ravel(),
        mode="markers",
        name="",
        customdata=ids.to_numpy().ravel(),
        marker=dict(
            size=23,
            color="rgba(0,0,0,0.003)",
            symbol="square",
            line=dict(width=np.where(ids.to_numpy().ravel() == setting, 2, 0), color="#E65627"),
        ),
        text=z.ravel(),
        hovertemplate="%{x} × %{y}<br>%{text:.4g}<extra></extra>",
        meta=dict(scmm_hover_only=True),
    )
    fig.update_xaxes(type="category")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=labels[1][::-1])
    return _layout(fig, title, PARAMETERS[x][0], PARAMETERS[y][0])


def tradeoff(data, selected=None):
    points = data.dropna(subset=["bg_rate", "cell_rate"]).groupby(["bg_rate", "cell_rate"], sort=False)
    x, y, names, ids, medians, colors = [], [], [], [], [], []
    for (fpr, tpr), rows in points:
        x.append(fpr * 100)
        y.append(tpr * 100)
        best = rows["median"].fillna(-1).argmax()
        ids.append(int(rows.setting.iloc[best]))
        colors.append(ORANGE if selected in rows.setting.values else TEAL)
        names.append(", ".join(str(int(v)) for v in rows.setting))
        medians.append(float(rows["median"].max()))
    scale = np.nan_to_num(medians)
    areas = 1 + 6 * scale / max(1, scale.max(initial=0))
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker=dict(color=colors, size=9 * np.sqrt(areas), opacity=0.8),
            meta=dict(scmm_marker_area=areas),
            text=names,
            customdata=ids,
            name="",
            hovertemplate="#%{text}<br>FPR %{x:.2f}% · TPR %{y:.2f}%<extra></extra>",
        )
    )
    return _layout(fig, "Background and cell targets", "背景对照误检率 (%)", "细胞对照检出率 (%)")


def control_distribution(ions, a, b):
    fig = go.Figure()
    for role, name, color in [("cell", "细胞特征", BLUE), ("background", "背景离子", ORANGE)]:
        scores = ions.S[ions.status.eq("matched") & ions.role.eq(role)].dropna()
        if len(scores):
            hist, edges = np.histogram(scores, bins=40, range=(-1, 1))
            fig.add_bar(
                x=(edges[:-1] + edges[1:]) / 2,
                y=hist,
                width=0.046,
                opacity=0.72,
                name=name,
                marker_color=color,
            )
    _guides(fig, a, b)
    fig.update_layout(barmode="overlay")
    return _layout(fig, "S distribution of matched controls", "S", "离子数", True)
