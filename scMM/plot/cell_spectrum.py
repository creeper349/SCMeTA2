"""Single-cell peak spectra, with v12 peak labelling for Plotly and Matplotlib."""
from html import escape, unescape
from unicodedata import east_asian_width

import numpy as np
import plotly.graph_objects as go

from ..i18n import tr

_INK = "#14181D"
_FOCUS = "#A21C62"


def _short(text, limit):
    width = 0
    for i, char in enumerate(text):
        width += 2 if east_asian_width(char) in "WF" else 1
        if width > limit:
            return text[:i].rstrip() + "…"
    return text


def _labels(figure, width=850, height=300):
    """Place names above the local peak envelope in the selected mass range."""
    curve, tips = figure.data[:2]
    selected = figure.layout.meta["selected"]
    left, right = figure.layout.xaxis.range
    top = figure.layout.yaxis.range[1]
    return _peak_labels(np.asarray(curve.x), np.asarray(curve.y), np.asarray(tips.x), np.asarray(tips.y),
                        tips.text, selected, left, right, top, width, height, 8)


def _peak_labels(x, y, masses, heights, names, selected, left, right, top, width, height, limit):
    px, py = width / (right - left), height / top
    visible = np.flatnonzero((masses >= left) & (masses <= right) & (heights > 0))
    keep = (x >= left) & (x <= right)
    envelope = np.zeros(width + 1)
    np.maximum.at(envelope, np.rint((x[keep] - left) * px).astype(int), y[keep] * py)
    occupied = []
    focus_x = None
    if selected is not None and left <= masses[selected] <= right:
        name = _short(unescape(names[selected]), 23)
        label = f"m/z {masses[selected]:.6f}" + ("\n" + name if name else "")
        reserve = 43 if name else 30
        focus_x = (masses[selected] - left) * px
        center = np.clip(focus_x, 95, width - 95)
        occupied.append((center - 95, center + 95, height - reserve, height))
        yield masses[selected], heights[selected], left + center / px, (height - reserve) / py, label, True

    # Keep one representative per few pixels so crowded isotopes do not obscure names.
    winners = {}
    for i in visible:
        x = (masses[i] - left) * px
        if focus_x is not None and abs(x - focus_x) < 16:
            continue
        slot = (bool(names[i]), int(x // (4 if names[i] else 16)))
        if slot not in winners or heights[i] > heights[winners[slot]]:
            winners[slot] = i
    for i in sorted(winners.values(), key=lambda i: (bool(names[i]), heights[i]), reverse=True):
        if len(occupied) >= limit:
            break
        x, y = (masses[i] - left) * px, heights[i] * py
        name = _short(unescape(names[i]), 15)
        label = (name + "\n" if name else "") + format(masses[i], ".5f" if right - left < 10 else ".4f")
        span, h = (112, 33) if name else (78, 18)
        for offset in ((0., -.8, .8) if name else (0.,)):
            center = np.clip(x + offset * span, span / 2 + 1, width - span / 2 - 1)
            lo, hi = center - span / 2, center + span / 2
            bottom = max(y, envelope[int(lo):int(hi)+2].max(initial=0.)) + 6
            for a, b, c, d in sorted(occupied, key=lambda box: box[2]):
                if lo < b + 3 and hi > a - 3 and bottom < d + 3 and bottom + h > c - 3:
                    bottom = d + 3
            if bottom + h <= height and bottom - y < (115 if name else 20):
                occupied.append((lo, hi, bottom, bottom + h))
                yield masses[i], heights[i], left + center / px, bottom / py, label, False
                break


def peak_masses(mz, intensity):
    """Include isolated peaks at the endpoints of a cropped profile."""
    from scipy.signal import find_peaks

    indices = find_peaks(np.r_[0., intensity, 0.], height=0.)[0] - 1
    return np.asarray(mz)[indices]


def _spectrum_style(figure):
    figure.update_layout(template="plotly_white", plot_bgcolor="white", dragmode="zoom", hovermode="closest",
                         font=dict(family="Arial, Microsoft YaHei, sans-serif", color="#202B34"),
                         hoverlabel=dict(bgcolor="white", bordercolor="#9CA9B6", font_color="#172535", align="left"))
    style = dict(showgrid=False, showline=True, linecolor="#303941", ticks="outside", automargin=True,
                 minor=dict(ticks="outside", ticklen=3, showgrid=False, nticks=5))
    figure.update_xaxes(title_text="m/z", showspikes=True, spikemode="across", spikethickness=1,
                        spikecolor="#8294A4", **style)
    figure.update_yaxes(**style)


def _draw_labels(fig, labels, sign=1, color=None):
    left, right = fig.layout.xaxis.range
    top = abs(fig.layout.yaxis.range[1 if sign == 1 else 0])
    for x, y, tx, ty, name, focus in labels:
        tag = "scmm_selected_mass" if focus else "scmm_peak_label"
        if focus:
            fig.add_shape(name=tag, type="line", x0=x, x1=x, y0=0., y1=sign * (ty - .02 * top),
                          line=dict(color=_FOCUS, dash="dash", width=1.4), opacity=.6, layer="below")
        if abs(tx - x) > (right - left) / 200 or (not focus and ty - y > .04 * top):
            fig.add_shape(name=tag, type="line", x0=x, x1=tx, y0=y * sign, y1=ty * sign, layer="below",
                          line=dict(color="#7D8790", width=.85))
        fig.add_annotation(name=tag, x=tx, y=sign * ty, text=escape(name).replace("\n", "<br>"),
                           showarrow=False, yanchor="bottom" if sign == 1 else "top", captureevents=False,
                           font=dict(size=12 if focus else 11, color=_FOCUS if focus else color or _INK),
                           bgcolor="#FFF4F9" if focus else None)


def label_spectrum(figure, mz, intensity, *, peaks=None, names=None, selected=None, sign=1, color=None,
                   width=850, height=300, limit=8):
    """Use the embedded cell-view labels without replacing a preview's interactive traces."""
    _spectrum_style(figure)
    x, y = np.asarray(mz, float), np.asarray(intensity, float)
    if not len(x):
        return figure
    pad = np.ptp(x) * .015 or .5
    extent = (x.min() - pad, x.max() + pad)
    if not figure.layout.xaxis.range:
        figure.update_xaxes(range=extent)
    left, right = figure.layout.xaxis.range
    if not figure.layout.yaxis.range:
        maximum = y[(x >= left) & (x <= right)].max(initial=0.)
        figure.update_yaxes(range=(0., maximum * 1.16 or 1.))
    # Apply the full-scan limits before Streamlit serializes the chart. A
    # selected peak may start zoomed in, and mirror spectra use both signs.
    bottom, ceiling = figure.layout.yaxis.range
    figure.update_xaxes(minallowed=min(left, extent[0]), maxallowed=max(right, extent[1]), autorange=False)
    figure.update_yaxes(minallowed=bottom, maxallowed=max(ceiling, y.max(initial=0.) * 1.16), autorange=False)
    top = abs(figure.layout.yaxis.range[1 if sign == 1 else 0])
    if not top or left >= right:
        return figure
    masses = peak_masses(x, y) if peaks is None else np.asarray(peaks, float)
    tips = y if np.array_equal(masses, x) else np.interp(masses, x, y, left=0., right=0.)
    names = names if names is not None else [""] * len(masses)
    labels = _peak_labels(x, y, masses, tips, names, selected, left, right, top, width, height, limit)
    _draw_labels(figure, labels, sign, color)
    return figure


def cell_spectrum_figure(mz, intensity, *, annotations=None, relative=True, sticks=True, selected=None, center=None,
                         half_width=.5, title="Single-cell MS1 spectrum", profile_mz=None, profile_intensity=None,
                         extracted=None):
    """Show all measured points. The selected index is always a centroid index."""
    mz, intensity = np.asarray(mz, float), np.asarray(intensity, float)
    names = [escape(str(s)) if s else "" for s in annotations] if annotations is not None else [""] * len(mz)
    if selected is not None:
        selected = int(selected) if 0 <= selected < len(mz) else None
    sticks = sticks or profile_mz is None or profile_intensity is None or not len(profile_mz)
    x, values = (mz, intensity) if sticks else (np.asarray(profile_mz, float), np.asarray(profile_intensity, float))
    base = float(values.max(initial=0.))
    scale = 100. / base if relative and base else 1.
    y = values * scale
    raw_tips = intensity if sticks else np.interp(mz, x, values, left=0., right=0.)
    tips = raw_tips * scale
    left, right = (float(x.min()), float(x.max())) if len(x) else (0., 1.)
    pad = (right - left) * .015 or .5
    extent = (left - pad, right + pad)
    if selected is not None:
        center = mz[selected]
    view = extent if center is None else (center - half_width, center + half_width)
    local = y[(x >= view[0]) & (x <= view[1])].max(initial=0.)
    top = (local or base * scale or 1.) * 1.16
    fig = go.Figure()
    hover = "m/z %{x:.6f}<br>" + tr("强度") + " %{customdata:.6g}"
    if relative:
        hover += "<br>%{y:.4g}%"
    if sticks:
        gaps = np.full(len(mz), np.nan)
        coords = np.column_stack((mz, mz, gaps)).ravel()
        heights = np.column_stack((np.zeros(len(mz)), tips, gaps)).ravel()
        fig.add_scattergl(x=coords, y=heights, mode="lines", line=dict(color=_INK, width=1.1),
                          connectgaps=False, hoverinfo="skip")
    else:
        fig.add_scattergl(x=x, y=y, mode="lines", line=dict(color=_INK, width=1.1), customdata=values,
                          hovertemplate=hover + "<extra></extra>")
    fig.add_scattergl(x=mz, y=tips, mode="markers", marker=dict(color=_INK, size=10, opacity=.001),
                      text=names, hovertext=["<br>" + n if n else "" for n in names], customdata=raw_tips,
                      hovertemplate=hover + "%{hovertext}<extra></extra>")
    if extracted is not None and len(extracted):
        indices = extracted["peak_index"].to_numpy(int)
        fig.add_scattergl(x=mz[indices], y=tips[indices], mode="markers", name="Extracted features",
                          marker=dict(color="#D74524", symbol="circle-open", size=9, line_width=1.6),
                          customdata=extracted[["mz", "cell_intensity"]].to_numpy(float),
                          text=[escape(str(s)) for s in extracted["feature_id"]],
                          hovertemplate=tr("特征") + " %{text}<br>" + tr("目标 m/z") + " %{customdata[0]:.6f}<br>"
                                        + tr("本帧 m/z") + " %{x:.6f}<br>" + tr("细胞定量强度")
                                        + " %{customdata[1]:.6g}<extra></extra>")
    _spectrum_style(fig)
    fig.update_layout(
        height=420, showlegend=False, margin=dict(l=60, r=18, t=16, b=50),
        meta=dict(scmm_plot="cell_spectrum", scmm_export_title=title, scmm_export_height=4.5,
                  scmm_export_xlabel="m/z", scmm_export_ylabel="Relative intensity (%)" if relative else "Intensity",
                  sticks=sticks, selected=selected, scmm_relative_base=base if relative else None),
    )
    fig.update_xaxes(range=view, minallowed=min(extent[0], view[0]), maxallowed=max(extent[1], view[1]))
    fig.update_yaxes(title_text=tr("相对强度 (%)" if relative else "强度"), range=[0., top],
                     minallowed=0., maxallowed=max(top, base * scale * 1.16), tickformat=".3~g" if relative else ".3~s")
    if not base:
        fig.add_annotation(text=tr("没有可显示的非零峰"), x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
    _draw_labels(fig, _labels(fig))
    return fig


def redraw_cell_spectrum(figure, *, file_format="svg", width=8, height=4.5, dpi=300, font_family="Arial",
                         font_size=10, title=None, xlabel=None, ylabel=None, line_width=1., line_color=_INK, **_):
    from matplotlib.figure import Figure
    from .trends import _save

    def draw():
        canvas = Figure(figsize=(width, height), layout="constrained")
        ax = canvas.subplots()
        meta = figure.layout.meta
        curve = figure.data[0]
        left, right = figure.layout.xaxis.range
        ax.set(xlim=(left, right), ylim=figure.layout.yaxis.range,
               xlabel="m/z" if xlabel is None else xlabel,
               ylabel=meta["scmm_export_ylabel"] if ylabel is None else ylabel,
               title=meta["scmm_export_title"] if title is None else title)
        ax.spines[["top", "right"]].set_visible(False)
        x, y = np.asarray(curve.x), np.asarray(curve.y)
        if meta["sticks"]:
            x, y = x[1::3], y[1::3]
            visible = (x >= left) & (x <= right) & (y > 0)
            ax.vlines(x[visible], 0, y[visible], color=line_color, linewidth=line_width)
        else:
            ax.plot(x, y, color=line_color, linewidth=line_width)
        if len(figure.data) > 2:
            markers = figure.data[2]
            ax.scatter(markers.x, markers.y, facecolors="none", edgecolors=markers.marker.color,
                       s=24, linewidths=1., clip_on=True, zorder=3)
        if not y.max(initial=0.):
            ax.text(.5, .5, "No nonzero peaks to display", transform=ax.transAxes, ha="center")
        w, h = max(140, int(width * 690 / font_size)), max(70, int(height * 615 / font_size))
        for x, y, tx, ty, name, focus in _labels(figure, w, h):
            if focus:
                ax.axvline(x, ymax=ty / ax.get_ylim()[1] - .02, color=_FOCUS, ls="--", lw=.9, alpha=.65, zorder=0)
            elif abs(tx - x) > (right - left) / 200 or ty - y > .04 * ax.get_ylim()[1]:
                ax.plot([x, tx], [y, ty], color="#7D8790", lw=.6)
            ax.text(tx, ty, name.replace("[手动]", "[Manual]"), color=_FOCUS if focus else line_color,
                    ha="center", va="bottom", fontsize=font_size * .9, parse_math=False)
        return canvas

    return _save(draw, file_format, dpi, font_family, font_size)
