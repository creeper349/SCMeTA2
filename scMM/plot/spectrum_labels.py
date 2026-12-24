"""Place mass labels inside the current viewport, with priority for a selected ion."""
from __future__ import annotations

from html import escape, unescape
from unicodedata import east_asian_width

import numpy as np
import pandas as pd


AUTO_LABEL = "scmm_peak_label"
LEADER = "scmm_peak_leader"
PEAK_GUIDE = "scmm_selected_mass"


def annotation_text(value):
    """Treat missing table entries as blank, and never render markup from files."""
    return "" if pd.isna(value) else " ".join(str(value).split())


def _width(text):
    return sum(2 if east_asian_width(c) in "WF" else 1 for c in text)


def _shorten(text, limit):
    if len(text) <= limit and _width(text) <= limit:
        return text
    width = 0
    for i, c in enumerate(text):
        width += _width(c)
        if width >= limit:
            return text[:i].rstrip() + "…"
    return text


def _box(center, width, right):
    if center < width / 2:
        return center, center + width, "left"
    if center + width / 2 > right:
        return center - width, center, "right"
    return center - width / 2, center + width / 2, "center"


def _visible(tips, left, right):
    """Collect only visible, measured tips, retaining the annotation of each ion."""
    peaks = []
    for trace in tips:
        x, y = np.asarray(trace.x), np.asarray(trace.y)
        positions = np.flatnonzero((x >= left) & (x <= right) & np.isfinite(y) & (y != 0))
        labels, color = trace.text, trace.marker.color
        peaks.extend((float(x[i]), float(y[i]), unescape(labels[i]) if labels is not None else "",
                      color) for i in positions)
    return peaks


def _panel_labels(peaks, *, refs, view, top, width, height, limit, selected, note, first):
    """Use conservative pixel bounds for narrow panels and keep anchors in data units."""
    left, right = view
    px = width / (right - left)
    py = height / top
    occupied = {1: [], -1: []}
    focus = None
    if selected is not None and first:
        text = f"m/z {selected:.6f}"
        body = _shorten(note, 23)
        span = max(_width(text), _width(body)) * 7 + 18
        x0, x1, anchor = _box((selected - left) * px, span, width)
        y0 = height - (47 if body else 31)
        occupied[1].append((x0, x1, y0, height))
        focus = dict(
            **refs, name=PEAK_GUIDE, text=text + ("<br>" + escape(body) if body else ""),
            x=selected, y=y0 / py, xanchor=anchor, yanchor="bottom", showarrow=False,
            captureevents=False, font=dict(color="#951355", size=12), bordercolor="#D985AE",
            borderwidth=1, borderpad=4, bgcolor="#FFF4F9",
        )
    if not peaks:
        return [], [], focus

    # A small upper envelope catches intervening sticks without a quadratic scan.
    # One candidate per small x bin and sign keeps dense isotope clusters legible.
    envelope = {1: np.zeros(width + 1), -1: np.zeros(width + 1)}
    winners = {}
    for mass, signal, text, color in peaks:
        x, y = (mass - left) * px, abs(signal) * py
        sign = 1 if signal > 0 else -1
        col = round(x)
        envelope[sign][col] = max(y, envelope[sign][col])
        rank = y + (height if text else 0.)
        slot = (sign, int(x // (3 if text else 13)), text)
        if slot not in winners or rank > winners[slot][0]:
            winners[slot] = (rank, x, y, mass, sign, text, color)

    result, leaders, labelled = [], [], []
    named = [(item[1], item[4]) for item in winners.values() if item[5]]
    used = []
    for _, x, y, mass, sign, text, color in sorted(winners.values(), reverse=True):
        if len(result) >= limit:
            break
        if selected is not None and abs(mass - selected) * px < 16:
            continue
        if any(side == sign and abs(x - old) < (3 if text else 18) for old, side in used):
            continue
        number = f"{mass:.5f}" if right - left < 10 else f"{mass:.4f}"
        body = _shorten(text, 15)
        span = max(_width(number), _width(body)) * 6.5 + 9
        h = 33 if body else 18
        # Fan adjacent named ions outwards first. Only a small horizontal shift
        # is needed when the centre label can occupy a second vertical level.
        nearby = [pos for pos, side in named if side == sign and 3 <= abs(pos - x) < span] if body else []
        direction = -1 if nearby and min(nearby) > x else (1 if nearby and max(nearby) < x else 0)
        offsets = [direction * span * .52, 0.] if direction else [0.]
        if body:
            offsets.extend((-.82 * span, .82 * span))
        choices = []
        for offset in offsets:
            cx = min(width - span / 2 - 2, max(span / 2 + 2, x + offset))
            if body and any(side == sign and (x - tip) * (cx - target) < 0
                            for tip, target, side in labelled):
                continue
            x0, x1 = cx - span / 2, cx + span / 2
            high = envelope[sign][max(0, int(x0) - 2):int(x1) + 3].max(initial=0.)
            bottom = max(y, high) + 5
            for a, b, c, d in sorted(occupied[sign], key=lambda r: r[2]):
                if x0 < b + 3 and x1 > a - 3 and bottom < d + 3 and bottom + h > c - 3:
                    bottom = d + 3
            if abs(cx - x) > 4:
                bottom = max(bottom, y + 15)
            if bottom + h > height or bottom - y > (126 if body else 14):
                continue
            cost = bottom - y + .4 * abs(cx - x - direction * span * .52)
            if nearby and not direction and offset:
                cost += 100  # keep the middle leader inside the two outer labels
            choices.append((cost, cx, bottom, x0, x1))
        if not choices:
            continue
        _, cx, bottom, x0, x1 = min(choices)
        if body:
            labelled.append((x, cx, sign))
        occupied[sign].append((x0, x1, bottom, bottom + h))
        used.append((x, sign))
        label = number
        if body:
            label = escape(body) + "<br>" + number if sign > 0 else number + "<br>" + escape(body)
        label_mass = mass if abs(cx - x) < .01 else left + cx / px
        if bottom - y > 10 or abs(cx - x) > 4:
            leaders.append(dict(
                **refs, name=LEADER, type="line", x0=mass, x1=label_mass, layer="below",
                y0=sign * (y + 1) / py, y1=sign * (bottom - 2) / py,
                line=dict(color="#7D8790", width=.85),
            ))
        result.append(dict(
            **refs, name=AUTO_LABEL, x=label_mass, y=(bottom if sign > 0 else -bottom - h) / py,
            text=label, showarrow=False, captureevents=False, xanchor="center", yanchor="bottom",
            align="center", borderpad=0, font=dict(size=11, color=color),
        ))
    return result, leaders, focus


def label_spectrum(fig, *, selected=None, annotation=""):
    """Reflow labels after a new window or focus, leaving traces and subplot titles alone."""
    panels = {}
    for trace in fig.data:
        if trace.mode == "markers" and (trace.meta or {}).get("scmm_hover_only"):
            panels.setdefault((trace.xaxis or "x", trace.yaxis or "y"), []).append(trace)
    fixed = [a for a in fig.layout.annotations if a.name not in (AUTO_LABEL, PEAK_GUIDE)]
    shapes = [s for s in fig.layout.shapes if s.name != LEADER]
    labels, highlighted = [], None
    # A 510 px linked chart has roughly 400 px left after axes. Data-coordinate
    # anchors then spread apart naturally when the same plot is shown wider.
    width = max(280, int((fig.layout.meta.get("scmm_label_width") or fig.layout.width or 500) - 108))
    total_height = (fig.layout.height or 460) - 122
    for panel, ((xref, yref), tips) in enumerate(panels.items()):
        xaxis, yaxis = fig.layout["xaxis" + xref[1:]], fig.layout["yaxis" + yref[1:]]
        low, high = yaxis.range
        domain = yaxis.domain or (0., 1.)
        height = total_height * (domain[1] - domain[0]) * high / (high - low)
        peaks = _visible(tips, *xaxis.range)
        auto, leaders, focus = _panel_labels(
            peaks, refs=dict(xref=xref, yref=yref), view=xaxis.range, top=high, width=width,
            height=height, limit=max(1, (8 - min(panel, 7) + len(panels) - 1) // len(panels)),
            selected=selected, note=annotation_text(annotation), first=panel == 0,
        )
        labels.extend(auto)
        shapes.extend(leaders)
        if focus:
            highlighted = focus
    fig.layout.shapes = shapes
    fig.layout.annotations = [*fixed, *labels, *([highlighted] if highlighted else [])]
    return fig
