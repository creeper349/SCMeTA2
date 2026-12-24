"""Interactive stick spectra for aligned cells or groups, with no peak thinning."""
from __future__ import annotations

from colorsys import hsv_to_rgb
from html import escape
from operator import index

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .spectrum_labels import annotation_text, label_spectrum


COMPARISON_COLORS = (
    "#2563EB", "#E26134", "#0A8A79", "#8B5CC7", "#B58816", "#D14B80",
    "#007FA4", "#52667E", "#AE4434", "#5F8033", "#4644AA", "#995C2B",
)
_TITLES = {
    "overlay": "Overlaid mass spectra", "stack": "Stacked mass spectra",
    "mirror": "Mirror mass spectra", "difference": "Difference spectrum (A minus B)",
}


def spectrum_color(row):
    """Keep each source colour stable when changing views or reversing a pair."""
    row = index(row)
    if 0 <= row < len(COMPARISON_COLORS):
        return COMPARISON_COLORS[row]
    # Keep paired rows visually distinct even when there are more groups than
    # palette entries. Repeating the palette would give rows 0 and 12 one hue.
    rgb = hsv_to_rgb((.43 + row * .61803398875) % 1, .78, .71)
    return "#" + "".join(f"{round(component * 255):02X}" for component in rgb)


def _sticks(figure, row, color, name, x, y, details, hover, *, stacked, notes):
    # Separate endpoints keep hover off the baseline. NaN gaps prevent diagonal
    # joins between peaks. There are only two traces per spectrum at any size.
    coords = np.empty((len(x), 3), dtype=float)
    heights = np.empty_like(coords)
    coords[:, 0] = coords[:, 1] = x
    heights[:, 0], heights[:, 1] = 0., y
    coords[:, 2] = heights[:, 2] = np.nan
    group = f"source_{row}"
    panel = dict(row=row + 1, col=1) if stacked else {}
    # Stacked panels already have a title. Leaving the line unnamed avoids a
    # duplicate legend in the application's Matplotlib SVG/PNG exporter.
    figure.add_trace(go.Scattergl(
        x=coords.ravel(), y=heights.ravel(), mode="lines", hoverinfo="skip",
        connectgaps=False, line=dict(width=1.1, color=color), meta={"scmm_line_scale": .65},
        name="" if stacked else name, legendgroup=group,
    ), **panel)
    if notes is not None:
        hover += "%{hovertext}"
    figure.add_trace(go.Scattergl(
        x=x, y=y, mode="markers", showlegend=False,
        marker=dict(color=color, size=10, opacity=.001), customdata=details,
        text=notes, hovertext=None if notes is None else ["<br>" + s if s else "" for s in notes],
        hovertemplate=hover + "<extra>%{fullData.name}</extra>",
        meta={"scmm_hover_only": True}, name=name, legendgroup=group,
    ), **panel)


def _viewport(mz, measured, x_range):
    left, right = (float(mz.min()), float(mz.max())) if mz.size else (0., 1.)
    if measured is not None:
        actual = measured[np.isfinite(measured)]
        if actual.size:
            left, right = min(left, float(actual.min())), max(right, float(actual.max()))
    pad = (right - left) * .015 or .5
    full = [left - pad, right + pad]
    if x_range is None:
        return full, full
    limits = np.asarray(x_range, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
        raise ValueError("m/z 范围必须是递增的两个有限数值。")
    return limits.tolist(), [min(full[0], float(limits[0])), max(full[1], float(limits[1]))]


def comparison_figure(mz, intensities, names, *, mode="overlay", pair=(0, 1),
                      observed_mz=None, ylabel="强度", x_range=None, annotations=None, relative=False,
                      label_width=None):
    """Return a Plotly figure over an already aligned (sources, features) matrix.

    Measured masses replace the common axis only in the individual spectra.
    A missing peak has NaN observed m/z and a caller-supplied zero intensity.
    Differences use the supplied intensities directly, without imputing NaNs.
    An optional initial viewport never discards data outside that interval.
    Relative spectra share the largest absolute peak of the displayed sources
    across the full mass range. Zooming and subtracting never change that base.
    label_width estimates the panel width in pixels without fixing Plotly's size.
    """
    axis = np.asarray(mz, dtype=float)
    values = np.asarray(intensities, dtype=float)
    labels = [str(label) for label in names]
    measured = None if observed_mz is None else np.asarray(observed_mz, dtype=float)
    if mode not in _TITLES:
        raise ValueError("未知的质谱比较模式。")
    if label_width is not None and not 0 < float(label_width) < np.inf:
        raise ValueError("图宽应为正的有限数。")
    if axis.ndim != 1 or not np.isfinite(axis).all():
        raise ValueError("对齐 m/z 必须是一维有限数值。")
    if not labels or values.shape != (len(labels), len(axis)):
        raise ValueError("每个名称需要一行与 m/z 轴等长的强度。")
    if measured is not None and measured.shape != values.shape:
        raise ValueError("实测 m/z 的形状应与强度矩阵一致。")
    notes = None
    if annotations is not None:
        if isinstance(annotations, str) or np.shape(annotations) != axis.shape:
            raise ValueError("注释数量应与 m/z 轴一致。")
        notes = np.asarray([escape(annotation_text(s)) for s in annotations], dtype=object)
    paired = mode in ("mirror", "difference")
    if paired:
        try:
            a, b = map(index, pair)
        except (ValueError, TypeError) as exc:
            raise ValueError("请选择两个不同的质谱。") from exc
        if not (0 <= a < len(labels) and 0 <= b < len(labels) and a != b):
            raise ValueError("请选择两个不同的质谱。")
    stacked = mode == "stack"
    single = len(labels) == 1
    rows = (a, b) if paired else range(len(labels))
    base = 0.
    if relative:
        for row in rows:
            valid = np.isfinite(values[row])
            if measured is not None and mode != "difference":
                valid &= np.isfinite(measured[row])
            base = max(base, float(np.abs(values[row, valid]).max(initial=0.)))

    def display(signal):
        return signal / base * 100. if relative and base else signal

    n = len(labels) if stacked else 1
    fig = (make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=.18 / n)
           if stacked else go.Figure())
    view, extent = _viewport(axis, measured if mode != "difference" else None, x_range)
    units = escape(str(ylabel))
    label = "相对强度 (%)" if relative else units
    if mode == "difference":
        delta = values[a] - values[b]
        hover = ("对齐 m/z %{x:.6f}<br>A · " + escape(labels[a]) + "　%{customdata[0]:.6g}"
                 "<br>B · " + escape(labels[b]) + "　%{customdata[1]:.6g}"
                 "<br><b>A − B　%{y:+.6g}" + ("%" if relative else "") + "</b>")
        for row, direction, higher in ((a, delta > 0, "A"), (b, delta < 0, "B")):
            keep = direction & np.isfinite(delta)
            data = np.column_stack((values[a, keep], values[b, keep]))
            _sticks(fig, row, spectrum_color(row), f"{higher} 较高 · {labels[row]}",
                    axis[keep], display(delta[keep]), data, hover, stacked=False,
                    notes=None if notes is None else notes[keep])
        label = "相对强度差 (%)" if relative else label + "差 (A − B)"
    else:
        for row in rows:
            mass = axis if measured is None else measured[row]
            keep = np.isfinite(mass) & np.isfinite(values[row]) & (values[row] != 0)
            signal = values[row, keep]
            name, y = labels[row], display(signal)
            color = "#14181D" if single else spectrum_color(row)
            if paired:
                name = ("A ↑ " if row == a else "B ↓ ") + name
                if row == b:
                    y = -y
            hover = ("实测 m/z " if measured is not None else "m/z ") + "%{x:.6f}"
            if measured is not None:
                hover += "<br>对齐 m/z %{customdata[1]:.6f}"
            hover += "<br>" + units + "　%{customdata[0]:.6g}"
            details = np.column_stack((signal, axis[keep])) if measured is not None else signal[:, None]
            if relative:
                hover += "<br>相对强度　%{customdata[" + str(details.shape[1]) + "]:.4g}%"
                details = np.column_stack((details, display(signal)))
            _sticks(fig, row, color, name, mass[keep], y, details, hover, stacked=stacked,
                    notes=None if notes is None else notes[keep])
            if stacked:
                fig.add_annotation(
                    x=.5, y=1, xref="x domain", yref="y domain", xanchor="center", yanchor="bottom",
                    text=escape(name), showarrow=False, font=dict(size=13, color=color),
                    row=row + 1, col=1,
                )

    # The same scale across rows preserves absolute differences. A selected m/z
    # window focuses its local peaks, while retaining the full panning extent.
    maximum = local = 0.
    signed = paired
    for trace in fig.data[1::2]:
        x, y = np.asarray(trace.x), np.asarray(trace.y)
        signed |= bool(np.any(y < 0))
        maximum = max(maximum, float(np.abs(y).max(initial=0.)))
        inside = (x >= view[0]) & (x <= view[1])
        local = max(local, float(np.abs(y[inside]).max(initial=0.)))
    if not maximum:
        message = "两组没有可显示的非零差值" if mode == "difference" else "没有可显示的非零峰"
        fig.add_annotation(text=message, x=.5, y=.5, xref="paper", yref="paper",
                           font=dict(color="#52667E"), showarrow=False)
    # Reserve label space on both sides of a mirror, including the two-line
    # label of a selected ion. The peak amplitudes themselves stay untouched.
    padding = 1.46 if signed or stacked else 1.22
    top = (local or maximum or 1.) * padding
    ceiling = (maximum or 1.) * padding
    revision = f"{mode}:{view}:{extent}"
    style = dict(
        showgrid=False, showline=True, linecolor="#303941", linewidth=1,
        ticks="outside", tickcolor="#303941", ticklen=6, tickwidth=1,
        tickfont=dict(size=11, color="#202B34"), automargin=True,
        minor=dict(ticks="outside", ticklen=3, tickcolor="#697580", showgrid=False, nticks=5),
    )
    fig.update_xaxes(range=view, minallowed=extent[0], maxallowed=extent[1],
                     zeroline=False, showspikes=True, spikemode="across", spikethickness=1,
                     spikecolor="#8294A4", spikedash="dot", uirevision=revision, **style)
    fig.update_xaxes(title_text="m/z", **(dict(row=n, col=1) if stacked else {}))
    fig.update_yaxes(title_text=label, range=[-top if signed else 0., top],
                     minallowed=-ceiling if signed else 0., maxallowed=ceiling,
                     zeroline=True, zerolinecolor="#444E55", zerolinewidth=1,
                     tickformat=".3~g" if relative else ".3~s", nticks=5 if stacked else 8,
                     uirevision=f"{revision}:{label}:{top}", **style)
    if relative and top >= 100.:
        ticks = np.arange(-100 if signed else 0, 101, 20)
        fig.update_yaxes(tickvals=ticks, ticktext=[str(abs(t) if mode == "mirror" else t) for t in ticks])
    elif mode == "mirror":
        step = 10. ** np.floor(np.log10(top / 4.))
        step *= next(size for size in (1., 2., 2.5, 5., 10.) if size * step >= top / 4.)
        intervals = max(1, int(np.floor(top / step)))
        ticks = np.arange(-intervals, intervals + 1) * step
        fig.update_yaxes(tickvals=ticks, ticktext=[f"{abs(t):.4g}" for t in ticks])
    fig.update_layout(
        template="plotly_white", plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Arial, Microsoft YaHei, sans-serif", color="#202B34", size=12),
        height=max(410, 235 * n + 55) if stacked else 460,
        margin=dict(t=36 if stacked else (16 if single else 48), r=18, b=50, l=60),
        dragmode="zoom", hovermode="closest", hoverdistance=19,
        hoverlabel=dict(align="left", namelength=-1, bgcolor="white", bordercolor="#9CA9B6",
                        font=dict(color="#172535", size=12)), showlegend=not stacked and not single,
        legend=dict(orientation="h", x=0, y=1.035, yanchor="bottom", groupclick="togglegroup"),
        meta={"scmm_plot": "spectrum_comparison", "scmm_export_title": labels[0] if single else _TITLES[mode],
              "scmm_relative_base": base if relative else None, "scmm_label_width": label_width,
              "scmm_legend_below": not (stacked or single)},
    )
    return label_spectrum(fig)
