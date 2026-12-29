"""Linked chromatograms and mass spectra for one trial file."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .i18n import tr


def _match(masses, target, ppm):
    if target is None or not len(masses):
        return None
    diff = np.abs(np.asarray(masses, float) - target)
    diff[~np.isfinite(diff)] = np.inf
    index = int(diff.argmin())
    return index if diff[index] <= target * ppm * 1e-6 else None


def _clicked(event, traces):
    """Trace-local indices also work when Streamlit encodes customdata as a dict."""
    points = (event.get("selection") or {}).get("points", [])
    if not points:
        return None
    point = points[-1]
    curve = point.get("curve_number", point.get("curveNumber", 0))
    i = point.get("point_index", point.get("point_number", point.get("pointNumber")))
    if isinstance(i, int) and 0 <= curve < len(traces) and 0 <= i < len(traces[curve]):
        return traces[curve][i]
    return None


def _frame_index(frames, ranges):
    ranges = np.asarray(ranges, int).reshape(-1, 2)
    lo = np.searchsorted(frames, ranges[:, 0])
    hi = np.searchsorted(frames, ranges[:, 1], side="right") - 1
    return np.column_stack([lo, hi])[hi >= lo]


def _diagnostics(record, columns):
    """Recompute only the visible features, using the same denoiser and exclusion mask."""
    if not columns or "noise_exclusion_mask" not in record:
        return {}
    from .util.peak import denoise_cell_features

    # Baseline and noise filters use their original buffered samples at the interval edges.
    interval = record.get("core_slice", slice(None))
    excluded = record.get("noise_exclusion_context", record["noise_exclusion_mask"])
    ranges = _frame_index(np.asarray(record["frames"]), record.get("ranges", [])) + (interval.start or 0)
    windows = {
        "window_ranges": ranges,
        "cell_mask": np.asarray(excluded, bool),
        "reference_noise_floor": float(record.get("reference_noise_floor", 1.0)),
    }
    matched = [_match(record.get("q_mz", []), record["mz"][j], 0.0001) for j in columns]
    if "q_baseline" in record and all(i is not None for i in matched):
        return {j: (record["q_baseline"][:, i], record["q_noise"][:, i]) for j, i in zip(columns, matched)}
    axis = np.asarray(record["mz"])[columns]
    data = pd.DataFrame(record.get("eic_context", record["eic"])[:, columns], columns=axis)
    peaks = denoise_cell_features(
        data,
        windows,
        reference_indices=[k for k, i in enumerate(matched) if i is not None],
        algorithm_settings=record,
        baseline_window=int(record.get("baseline_window", 51)),
        noise_window=int(record.get("noise_window", 51)),
        show_progress=False,
        return_full_baseline=True,
        return_feature_diagnostics=True,
    )
    diagnostics = {}
    for k, (j, ref) in enumerate(zip(columns, matched)):
        if ref is not None and "q_baseline" in record and "q_noise" in record:
            diagnostics[j] = record["q_baseline"][:, ref], record["q_noise"][:, ref]
        else:
            diagnostics[j] = peaks["baseline"][interval, k], peaks["feature_noise"][interval, k]
    return diagnostics


def _ref_label(record, index):
    if "ref_labels" in record:
        return record["ref_labels"][index]
    return f"{record['ref_mz'][index]:.6f}"


def _signals(record, selected):
    fields = [int(name[1:]) for name in selected if name.startswith("f")]
    guides = _diagnostics(record, fields)
    for name in selected:
        if name == "tic":
            yield "TIC", record["tic"], None, None, None
            continue
        j = int(name[1:])
        if name.startswith("r"):

            def ref(key, column=j):
                return record[key][:, column] if key in record else None

            yield (
                f"Ref {_ref_label(record, j)}",
                ref("ref_eic"),
                ref("ref_baseline"),
                ref("ref_noise"),
                ref("ref_min_height"),
            )
        else:
            baseline, noise = guides.get(j, (None, None))
            yield f"m/z {record['mz'][j]:.6f}", record["eic"][:, j], baseline, noise, None


def _time_figure(record, signals, frame, *, use_time=True, guides=True, window=None):
    """Stack the full traces on one shared abscissa and independent intensity axes."""
    visible = slice(window[0], window[1] + 1) if window is not None else slice(None)
    frames = np.asarray(record["frames"])[visible]
    x = np.asarray(record["rt"], float)[visible] / 60.0 if use_time else frames
    apex = np.asarray(record.get("cell_frames", ()))
    passed = np.asarray(record.get("confirmed", np.ones(len(apex))), bool)
    ranges = _frame_index(frames, record.get("ranges", []))
    edges = np.r_[x[0], (x[1:] + x[:-1]) / 2.0, x[-1]]
    # One compound path keeps thousands of windows responsive when zooming.
    spans = " ".join(f"M {edges[l]},0 H {edges[r + 1]} V 1 H {edges[l]} Z" for l, r in ranges)
    fig = go.Figure()
    if spans:
        fig.add_shape(
            type="path",
            path=spans,
            xref="x",
            yref="paper",
            layer="below",
            fillcolor="#68BDC2",
            opacity=0.15,
            line_width=0,
        )
    n = len(signals)
    left, right = float(x[0]), float(x[-1])
    if right <= left:
        left, right = left - 0.5, right + 0.5
    fig.update_layout(
        xaxis={
            "title": "RT (min)" if use_time else tr("原始帧号"),
            "range": [left, right],
            "minallowed": left,
            "maxallowed": right,
            "anchor": "y",
            "showgrid": False,
            "showspikes": True,
            "spikemode": "across",
            "spikecolor": "#53778C",
            "spikethickness": 1,
        }
    )
    seen = set()
    for row, (label, y, baseline, noise, minimum) in enumerate(signals):
        suffix = str(n - row) if row != n - 1 else ""
        color = "#305A88" if label == "TIC" else "#097D79" if label.startswith("Ref") else "#754F9E"
        bottom = (n - 1 - row) / n
        yaxis = "y" + suffix
        keys = {"yaxis": yaxis, "customdata": frames}
        fig.update_layout(
            **{
                "yaxis" + suffix: {
                    "domain": [bottom, bottom + 0.85 / n],
                    "title": label,
                    "rangemode": "tozero",
                    "tickformat": ".3~s",
                    "nticks": 4,
                    "gridcolor": "#E9EFF4",
                    "zeroline": False,
                }
            }
        )
        y = np.asarray(y)[visible]
        fig.add_scattergl(
            x=x,
            y=y,
            **keys,
            name=label,
            mode="lines",
            line={"width": 1.3, "color": color},
            hoverinfo="skip",
            showlegend=False,
        )
        fig.add_scattergl(
            x=x,
            y=y,
            **keys,
            name=label,
            mode="markers",
            marker={"size": 6, "opacity": 0.001},
            meta={"scmm_hover_only": True},
            showlegend=False,
            hovertemplate="%{x:.6g} · Frame %{customdata}<br>%{y:.5g}<extra>%{fullData.name}</extra>",
        )
        if guides and baseline is not None:
            for title, offset, c in (
                ("基线", 0.0, "#618297"),
                ("基线 + 噪声", noise, "#BE741C"),
                ("最低净峰高 + 基线", minimum, "#A54673"),
            ):
                if offset is not None:
                    fig.add_scattergl(
                        x=x,
                        y=(baseline + offset)[visible],
                        **keys,
                        name=title,
                        legendgroup=f"trial-{title}",
                        mode="lines",
                        line={"color": c, "dash": "dot", "width": 1.2},
                        showlegend=title not in seen,
                        hovertemplate="%{y:.5g}<extra>%{fullData.name}</extra>",
                    )
                    seen.add(title)
        for events, title, c in (
            (apex[passed], "细胞帧", "#115363"),
            (apex[~passed], "参考峰未达标", "#CF691C"),
            (record.get("height_rejected", ()), "未达最低峰高", "#C5395C"),
        ):
            mark = np.isin(frames, events)
            if mark.any():
                fig.add_scattergl(
                    x=x[mark],
                    y=np.asarray(y)[mark],
                    yaxis=yaxis,
                    customdata=frames[mark],
                    mode="markers",
                    name=title,
                    legendgroup=f"trial-{title}",
                    showlegend=title not in seen,
                    marker={"symbol": "x", "size": 5.5, "color": c},
                    hovertemplate="Frame %{customdata}<br>%{y:.5g}<extra>%{fullData.name}</extra>",
                )
                seen.add(title)
    if frame in frames:
        pos = x[np.argmin(np.abs(frames - frame))]
        fig.add_shape(
            type="line",
            x0=pos,
            x1=pos,
            y0=0,
            y1=1,
            yref="paper",
            xref="x",
            line={"color": "#D85242", "width": 1.35, "dash": "dash"},
        )
    fig.update_layout(
        height=max(300, 165 * n + 66),
        margin={"l": 76, "r": 12, "t": 42, "b": 42},
        legend={"orientation": "h", "y": 1.01, "yanchor": "bottom", "font_size": 11},
        hovermode="x",
        hoversubplots="axis",
        dragmode="zoom",
        meta={"scmm_export_title": "Trial chromatograms", "scmm_export_height": max(4, 2.4 * n)},
    )
    return fig


def _frame_details(record, signals, selected, frame):
    frames = np.asarray(record["frames"])
    row = int(np.argmin(abs(frames - frame)))
    windows = np.asarray(record.get("ranges", ())).reshape(-1, 2)
    event = np.flatnonzero((windows[:, 0] <= frame) & (frame <= windows[:, 1]))
    rows = []
    for name, (label, y, baseline, noise, minimum) in zip(selected, signals):
        item = {"曲线": label, "帧强度": y[row]}
        if baseline is not None:
            net = y[row] - baseline[row]
            item.update({"基线": baseline[row], "净强度": net})
            if minimum is not None:
                item["最低净峰高"] = minimum[row]
            if noise is not None and noise[row] > 0:
                item.update({"EIC 噪声": noise[row], "帧 SNR": max(net, 0.0) / noise[row]})
        if name != "tic":
            j = int(name[1:])
            field = "ref_snr" if name.startswith("r") else "snr"
            if len(event) and field in record:
                aggregation = record.get("feature_aggregation", "max")
                at_reference = field == "snr" and aggregation == "reference"
                item["参考帧 SNR" if at_reference else "窗口峰顶 SNR"] = record[field][event[0], j]
                if field == "snr" and "intensity" in record:
                    quantity = {"max": "窗口最大净强度", "sum": "窗口净强度总和", "reference": "参考帧净强度"}
                    item[quantity[aggregation]] = record["intensity"][event[0], j]
            if name.startswith("r") and "ref_ratio" in record:
                item["参考信号与基线比值"] = record["ref_ratio"][row, j]
            if name.startswith("f") and "score" in record:
                item["S"] = record["score"][j]
        rows.append(item)
    return pd.DataFrame(rows)


def _read_ms1(path, frame, resolution):
    """Read the input scan by original file index, preserving interleaved MS levels."""
    from .file.cell_spectrum import _peaks, _raw_peaks, _xml_file
    from .file.profile import is_centroid_scan

    if path.suffix.lower() == ".raw":
        from .file.reference_noise import _raw_file

        with _raw_file(path) as raw:
            scan = int(raw.RunHeaderEx.FirstSpectrum) + frame
            if int(raw.GetFilterForScanNumber(scan).MSOrder) != 1:
                return None
            return _raw_peaks(raw, scan, resolution, True)[:3]
    exp, _ = _xml_file(path)
    if not 0 <= frame < exp.getNrSpectra():
        raise ValueError(f"{path.name} · Frame {frame}")
    scan = exp.getSpectrum(frame)
    if scan.getMSLevel() != 1:
        return None
    mz, intensity = scan.get_peaks()
    if is_centroid_scan(scan, resolution):
        return mz, intensity, None
    return _peaks(frame, None, None, (mz, intensity), resolution)[:3]


def _summed_figure(record, center=None, width=0.5):
    from .plot.cell_spectrum import label_spectrum
    from .plot.diagnostics import spectrum_curve

    x = np.asarray(record["spectrum_mz"])
    y = np.asarray(record["spectrum_intensity"])
    mz = np.asarray(record.get("mz", []))
    mz = mz[(mz >= x[0]) & (mz <= x[-1])]
    cx, cy = spectrum_curve(x, y, 15000, mz)
    fig = go.Figure()
    hover = "m/z %{x:.6f}<br>%{y:.6g}<extra></extra>"
    fig.add_scattergl(
        x=cx,
        y=cy,
        mode="lines",
        name="MS1",
        line={"color": "#315F90", "width": 1.2},
        showlegend=False,
        hovertemplate=hover,
    )
    if len(mz):
        fig.add_scattergl(
            x=mz,
            y=np.interp(mz, x, y),
            mode="markers",
            name="候选峰",
            hovertemplate=hover,
            marker={"color": "#079186", "symbol": "circle-open", "size": 8},
        )
    if center is not None and x[0] <= center <= x[-1]:
        left, right = max(x[0], center - width), min(x[-1], center + width)
        top = y[(x >= left) & (x <= right)].max(initial=0.0)
        fig.update_xaxes(range=[left, right])
        fig.update_yaxes(range=[0.0, max(1.0, top * 1.30)])
        fig.add_vline(x=center, line_color="#CE4D48", line_dash="dot")
    fig.update_layout(
        height=350,
        margin={"l": 60, "r": 15, "t": 12, "b": 42},
        xaxis_title="m/z",
        yaxis_title="信号强度",
        legend={"orientation": "h"},
        meta={"scmm_export_title": "Summed MS1 spectrum"},
    )
    chosen = _match(mz, center, record.get("ppm_tol", 10.))
    return label_spectrum(fig, cx, cy, peaks=mz if len(mz) else None, selected=chosen, height=245)


def _chart(st, fig, key, on_pick, *, masses=False, redraw=None):
    from .plot.interaction import constrain_zoom
    from .webapp import _plotly_with_export

    if redraw is None:
        constrain_zoom(fig)
    arrays = [line.x if masses else line.customdata for line in fig.data]

    def click():
        value = _clicked(st.session_state[key], arrays)
        if value is not None and np.isfinite(value):
            on_pick(value)

    style = dict(theme=None, config={"scrollZoom": True, "displaylogo": False}) if masses else {}
    st.plotly_chart(fig, width="stretch", on_select=click, selection_mode="points", key=key, **style)
    _plotly_with_export(st, fig, key, render=False, redraw=redraw, zoom_constrained=True)


def _choices(record):
    options = {"tic": "TIC"} if len(record.get("tic", ())) and "TIC" not in record.get("ref_labels", []) else {}
    if "ref_eic" in record:
        options.update({f"r{i}": f"{tr('参考信号')} · {_ref_label(record, i)}" for i in range(len(record["ref_mz"]))})
    if "eic" in record:
        options.update({f"f{i}": f"m/z {mz:.6f}" for i, mz in enumerate(record["mz"])})
    return options


def render_trial_spectra(st, path, record, graph, *, key="trial", focus_mz=None, focus_frame=None, marks=None):
    """Render the linked charts without touching the active H5AD or workflow."""
    import streamlit

    from .plot.cell_spectrum import cell_spectrum_figure, redraw_cell_spectrum
    from .processing_graph import feature_eic_settings

    source = Path(path)
    frames = np.asarray(record.get("frames", []), int)
    mz = np.asarray(record.get("mz", ()), float)
    options = _choices(record)
    has_sum = len(record.get("spectrum_mz", ())) > 0
    if not options and not has_sum and not frames.size:
        st.info("请先试算至 EIC 或叠加谱节点以查看信号。")
        return
    try:
        settings, acquisition = feature_eic_settings(graph)
    except (ValueError, KeyError):
        settings, acquisition = {}, {}
    ppm = float(record.get("ppm_tol", settings.get("ppm_tol", 10.0)))
    resolution = float(acquisition.get("resolution", 35000.0))
    frame_key, traces_key = f"{key}_frame", f"{key}_signals"
    mode_key, target_key = f"{key}_spectrum", f"{key}_target"
    ms1, summed = "单帧 MS1", "叠加谱"
    state = st.session_state

    @lru_cache(maxsize=3)
    def ms1_data(frame):
        return _read_ms1(source, frame, resolution)

    def set_mass(target):
        if not target:
            return
        state[target_key] = float(target)
        match = _match(mz, target, ppm)
        if match is not None and f"f{match}" in options:
            choice = f"f{match}"
            picked = list(state[traces_key])
            if choice not in picked:
                if len(picked) >= 6:
                    picked.pop()
                picked.append(choice)
                state[traces_key] = picked

    def selected_mz():
        for name in reversed(state[traces_key]):
            if name == "tic":
                continue
            axis = "mz" if name.startswith("f") else "ref_mz"
            mass = float(record[axis][int(name[1:])])
            if np.isfinite(mass):
                state[target_key] = mass
                break

    def set_frame(frame):
        state[frame_key] = int(frame)
        if source.is_file():
            state[mode_key] = ms1

    @streamlit.fragment
    def panel():
        previous = state.get(f"{key}_focus", (None, None))
        if frames.size:
            events = record.get("cell_frames", ())
            state.setdefault(frame_key, int(events[0] if len(events) else frames[0]))
            if focus_frame is not None and focus_frame != previous[1]:
                set_frame(focus_frame)
            idx = int(np.argmin(np.abs(frames - state[frame_key])))
            frame = int(frames[idx])
            if frame != state[frame_key]:
                state[frame_key] = frame
                st.caption("已定位到最近的有效帧。")
        if traces_key not in state:
            state[traces_key] = [opt for opt in options if not opt.startswith("f")][:4]
            if "f0" in options:
                qm = next((v for v in record.get("q_mz", ()) if np.isfinite(v)), None)
                initial = _match(mz, qm, ppm)
                state[traces_key].append(f"f{initial if initial is not None else 0}")
            selected_mz()
        if focus_mz is not None and focus_mz != previous[0]:
            set_mass(focus_mz)
        state[f"{key}_focus"] = (focus_mz, focus_frame)

        if options and frames.size:
            pick, axis, display = st.columns([3.9, 1, 1.3], vertical_alignment="center")
            selected = pick.multiselect(
                "TIC / EIC 曲线",
                list(options),
                key=traces_key,
                format_func=options.get,
                max_selections=6,
                on_change=selected_mz,
            )
            timed = "rt" in record and len(record["rt"]) == len(frames) and np.all(np.diff(record["rt"]) > 0)
            use_time = (
                axis.radio("横轴", ["RT (min)", "原始帧号"] if timed else ["原始帧号"], key=f"{key}_axis") == "RT (min)"
            )
            guides = display.checkbox("基线与噪声", value=True, key=f"{key}_guides")
            if selected:
                signals = list(_signals(record, selected))
                st.caption("蓝色底纹表示细胞窗口。点击曲线选择原始帧，点击谱峰查看容差内的候选 EIC。")
                window = None
                if len(frames) > 1:
                    time_range = np.asarray(record["rt"]) / 60.0 if use_time else frames
                    slider, apply = st.columns([4, 1.3], vertical_alignment="center")
                    a, b = time_range[0].item(), time_range[-1].item()
                    bounds = slider.slider(
                        "显示区间（min）" if use_time else "显示区间（原始帧号）",
                        min_value=a,
                        max_value=b,
                        value=(a, b),
                        step=max((b - a) / 5000, 1e-8) if use_time else 1,
                        format="%.5f" if use_time else "%d",
                        key=f"{key}_slice_{use_time}",
                    )
                    lo, hi = (int(np.abs(time_range - v).argmin()) for v in bounds)
                    if lo < hi and (lo > 0 or hi < len(frames) - 1):
                        window = (lo, hi)
                    if apply.button(
                        "将显示区间用于下次试算", key=f"{key}_apply_range", disabled=lo >= hi, width="stretch"
                    ):
                        state.trial_range_request = str(source), int(frames[lo]), int(frames[hi])
                        st.rerun()
                curve = _time_figure(record, signals, frame, use_time=use_time, guides=guides, window=window)
                _chart(st, curve, f"{key}_chrom", set_frame)
                if marks is not None:
                    _mark_events(st, marks, frames, frame, window, key)
        else:
            selected = []
        modes = ([summed] if has_sum else []) + ([ms1] if frames.size else [])
        controls = st.columns([1.6, 1.15, 1.5, 1.25], vertical_alignment="bottom")
        mode = controls[0].radio("质谱图", modes, key=mode_key, horizontal=True)
        if frames.size:
            controls[1].number_input(
                "原始帧号",
                min_value=int(frames[0]),
                max_value=int(frames[-1]),
                step=1,
                key=frame_key,
                help="帧号从 0 开始，包含原文件中穿插的 MS2 帧。",
            )

        target = controls[2].number_input(
            "局部中心 m/z",
            min_value=0.0,
            value=None,
            format="%.6f",
            key=target_key,
            on_change=lambda: set_mass(state[target_key]),
        )
        width = controls[3].number_input(
            "放大半宽（Da，0 全谱）",
            0.0,
            10000.0,
            0.0,
            step=0.1,
            format="%.3f",
            key=f"{key}_width",
            disabled=target is None,
        )
        if selected:
            details = _frame_details(record, signals, selected, frame)
            st.dataframe(details, hide_index=True, width="stretch", key=f"{key}_readout")
        match = _match(mz, target, ppm)
        if target is not None:
            if match is None:
                st.caption(tr("m/z {0} 在 {1} ppm 内没有对应候选峰。").format(f"{target:.6f}", f"{ppm:g}"))
            elif "eic" not in record:
                st.caption(tr("对应候选 m/z {0}。试算至特征 EIC 节点可查看曲线。").format(f"{mz[match]:.6f}"))
        center = target if width else None
        if mode == summed:
            figure = _summed_figure(record, center, width)
            _chart(st, figure, f"{key}_sum", set_mass, masses=True)
            return
        if not source.is_file():
            st.info("查看单帧 MS1 需要可用的原始质谱文件。")
            return
        title = f"{source.name} · Frame {frame}"
        if "rt" in record:
            title += f" · RT {record['rt'][idx] / 60:.4f} min"
        left, prev, nxt = st.columns([6, 1, 1], vertical_alignment="center")
        left.caption(title)
        prev.button(
            "上帧", key=f"{key}_back", disabled=idx == 0, on_click=set_frame, args=(int(frames[max(0, idx - 1)]),)
        )
        nxt.button(
            "下帧",
            key=f"{key}_forward",
            disabled=idx == len(frames) - 1,
            on_click=set_frame,
            args=(int(frames[min(len(frames) - 1, idx + 1)]),),
        )
        try:
            scan = ms1_data(frame)
        except (ValueError, RuntimeError, OSError, IndexError, ImportError) as error:
            st.warning(str(error))
            return
        if scan is None:
            st.info("当前帧为多级质谱，请选择相邻 MS1 帧。")
            return
        masses, intensity, profile = scan
        closest = _match(masses, target, ppm)
        profile_x, profile_y = profile if profile is not None else (None, None)
        figure = cell_spectrum_figure(
            masses,
            intensity,
            relative=False,
            sticks=profile is None,
            title=f"MS1 · {title}",
            selected=closest if width else None,
            center=center,
            half_width=width,
            profile_mz=profile_x,
            profile_intensity=profile_y,
        )
        if target is not None:
            d = target * ppm * 1e-6
            figure.add_vrect(x0=target - d, x1=target + d, line_width=0, fillcolor="#D2AB33", opacity=0.18)
            details = tr("匹配容差 ±{0} ppm · 名义窗口 {1}–{2}").format(
                f"{ppm:g}", f"{target - d:.6f}", f"{target + d:.6f}"
            )
            match_label = (
                tr("匹配窗口内无原始质心")
                if closest is None
                else tr("原始质心 {0} · 偏差 {1} ppm").format(
                    f"{masses[closest]:.6f}", f"{(masses[closest] / target - 1) * 1e6:+.2f}"
                )
            )
            st.caption(f"{details} · {match_label}")
        _chart(st, figure, f"{key}_ms1", set_mass, masses=True, redraw=redraw_cell_spectrum)

    panel()


def _mark_events(st, marks, frames, frame, window, key):
    """Keep manual event controls in original frame coordinates, including when time is displayed."""
    first, second, third, counts = st.columns([1.2, 1.2, 1.6, 2.4], vertical_alignment="center")
    for role, col, label in (("trusted", first, "标记可信脉冲"), ("weak", second, "标记弱脉冲")):
        if col.button(label, key=f"{key}_{role}", width="stretch"):
            for name in ("trusted", "weak"):
                marked = set(marks.get(name, []))
                if name == role:
                    marked.add(frame)
                else:
                    marked.discard(frame)
                marks[name] = sorted(marked)
    if third.button("标记显示区间为背景", key=key+"_blank", width="stretch", disabled=not window,
                    help="请先用显示区间滑块选择一段背景信号。"):
        region = tuple(int(frames[index]) for index in window)
        if region not in marks.setdefault("background", []):
            marks["background"].append(region)
    counts.caption(tr("帧 {0} · 可信 {1} · 弱脉冲 {2} · 背景区间 {3}").format(
        frame, *(len(marks.get(k, [])) for k in ("trusted", "weak", "background"))))
