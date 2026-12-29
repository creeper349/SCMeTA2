"""Acquisition controls and plots for the results of frame-level extraction."""
import numpy as np
import pandas as pd

from scMM.ui_layout import section
from scMM.util.constants import DEFAULT_REFERENCE_NOISE_FLOOR


def reference_qc_controls(st, namespace, prefix, settings=None):
    from scMM.i18n import tr
    from scMM.webapp import _parameter

    a, b = st.columns(2)
    settings = settings or {}
    value, help_text = _parameter(f"{namespace}.reference_snr", None)
    value = settings.get("reference_snr_threshold", value)
    snr = a.number_input("参考信号最低 SNR", min_value=0.0, value=None if value is None else float(value),
                         placeholder=tr("沿用特征 SNR 阈值"), key=f"{prefix}_reference_snr", help=help_text)
    value, help_text = _parameter(f"{namespace}.reference_noise_floor", DEFAULT_REFERENCE_NOISE_FLOOR)
    floor = b.number_input("参考信号最小噪声", min_value=0.000001, value=float(settings.get("reference_noise_floor", value)), format="%.6g",
                           key=f"{prefix}_reference_noise_floor", help=help_text)
    return snr, floor


def lockmass_controls(st, prefix, *, settings=None, configured=False):
    from scMM.webapp import _parameter

    enabled, help_text = _parameter("lockmass.enabled", False)
    if configured:
        enabled = settings is not None
    if not st.checkbox("启用逐帧 lockmass 校正", value=enabled, help=help_text, key=f"{prefix}_enabled"):
        return None
    st.caption("输入稳定背景离子的理论 m/z。")
    values = {}
    columns = st.columns(3)
    for column, (field, label) in zip(columns, [
        ("mz", "通用背景离子 m/z"), ("positive_mz", "正离子模式背景 m/z"), ("negative_mz", "负离子模式背景 m/z"),
    ]):
        value, help_text = _parameter(f"lockmass.{field}", "")
        value = (settings or {}).get(field, value)
        if isinstance(value, (tuple, list)):
            value = ", ".join(map(str, value))
        values[field] = column.text_input(label, value=str(value), help=help_text, key=f"{prefix}_{field}")
    columns = st.columns(4)
    for column, (field, label, low, default) in zip(columns, [
        ("search_ppm", "锁离子搜索半宽（ppm）", 0.01, 20.0), ("min_intensity", "锁离子最低强度", 0., 0.),
        ("min_hits", "每帧最少锁离子数", 1, 1), ("agreement_ppm", "锁离子间最大偏差（ppm）", 0., 3.),
    ]):
        value, help_text = _parameter(f"lockmass.{field}", default)
        value = (settings or {}).get(field, value)
        values[field] = column.number_input(label, min_value=low, value=type(default)(value),
                                              help=help_text, key=f"{prefix}_{field}")
    return values


def mark_confirmed_ranges(figure, x, ranges):
    """Map retained frame ranges to acquisition coordinates, including one-frame pulses."""
    x = np.asarray(x)
    if not len(x):
        return
    start, stop = np.asarray(ranges, dtype=int).reshape(-1, 2).T
    edges = np.r_[x[0], (x[:-1] + x[1:]) / 2, x[-1]] if len(x) > 1 else x[0] + np.array([-.5, .5])
    spans = np.column_stack((edges[start], edges[stop + 1]))
    mark_cell_windows(figure, spans)
    figure.update_layout(meta={"scmm_cell_windows": spans.tolist()})
    figure.update_xaxes(range=[edges[0], edges[-1]], minallowed=edges[0], maxallowed=edges[-1])


def mark_cell_windows(figure, spans):
    """Shade time intervals independently of the visible intensity range."""
    if not len(spans):
        return
    axis = dict(xref="x", yref="y domain", layer="below")
    path = " ".join(f"M {a},0 L {a},1 L {b},1 L {b},0 Z" for a, b in spans)
    shapes = [dict(type="path", path=path, fillcolor="#8ab7cd", opacity=.24, line_width=0, **axis)]
    dividers = spans[1:, 0][spans[1:, 0] == spans[:-1, 1]]
    line = dict(color="#527e96", width=1, dash="dot")
    if len(dividers) > 50:
        path = " ".join(f"M {x},0 L {x},1" for x in dividers)
        shapes.append(dict(type="path", path=path, line=line, **axis))
    else:
        shapes.extend(dict(type="line", x0=x, x1=x, y0=0, y1=1, line=line, **axis) for x in dividers)
    figure.update_layout(shapes=shapes)


def eic_figure(preview, traces, *, title="细胞提取 EIC", export_title="Cell extraction EIC", mark_cells=True):
    import plotly.graph_objects as go
    from plotly.colors import qualitative
    from scMM.file.eic import eic_trace

    rt = np.asarray(preview["rt_seconds"]) / 60
    frames = np.asarray(preview["frame_id"])
    apex = np.asarray(preview["cell_apex"], dtype=bool) & mark_cells
    confirmed = apex & preview.get("confirmed_apex", apex)
    labels = np.asarray(preview.get("cell_window_id", preview["cell_window"]))
    window = (labels > 0) & mark_cells
    edges = np.r_[rt[0], (rt[:-1] + rt[1:]) / 2, rt[-1]]
    changed = labels[:-1] != labels[1:]
    starts = np.flatnonzero(window & np.r_[True, changed])
    stops = np.flatnonzero(window & np.r_[changed, True]) + 1
    spans = np.column_stack((edges[starts], edges[stops]))
    figure = go.Figure()
    for i, (label, cols) in enumerate(traces):
        y = preview["tic"] if cols is None else eic_trace(preview, cols)
        color = qualitative.Dark24[i % len(qualitative.Dark24)]
        hover = "RT %{x:.3f} min<br>Frame %{customdata}<br>%{y:.6g}<extra>%{meta}</extra>"
        figure.add_scatter(x=rt, y=y, mode="lines", line=dict(color=color), name=label, meta=label,
                           customdata=frames, hovertemplate=hover, showlegend=len(traces) > 1)
        for mask, name, marker_color in ((confirmed, "细胞帧", color), (apex & ~confirmed, "参考峰未达标", "#c46b24")):
            if mask.any():
                figure.add_scatter(x=rt[mask], y=y[mask], mode="markers", customdata=frames[mask], meta=label,
                                   name=name, showlegend=i == 0, marker=dict(color=marker_color, symbol="x", size=9),
                                   hovertemplate=hover)
    mark_cell_windows(figure, spans)
    figure.update_layout(title=title, xaxis_title="采集时间（min）", yaxis_title="信号强度",
                         meta={"scmm_cell_windows": spans.tolist(), "scmm_export_title": export_title},
                         height=460)
    if rt.max() > rt.min():
        figure.update_xaxes(range=[rt.min(), rt.max()], minallowed=rt.min(), maxallowed=rt.max())
    return figure


def chromatogram_figure(x, intensity, frames, marked, *, title, x_label, confirmed=None):
    import plotly.graph_objects as go

    x, intensity, frames = (np.asarray(values) for values in (x, intensity, frames))
    marked = np.asarray(marked, dtype=bool)
    confirmed = marked if confirmed is None else marked & np.asarray(confirmed, dtype=bool)
    hover = "%{x:.6g}<br>Frame %{customdata}<br>%{y:.6g}<extra>%{fullData.name}</extra>"
    figure = go.Figure(go.Scatter(x=x, y=intensity, name=title, mode="lines", line=dict(color="#245c88"),
                                  customdata=frames, hovertemplate=hover, showlegend=False))
    for mask, name, color in ((confirmed, "细胞帧", "#263344"), (marked & ~confirmed, "参考峰未达标", "#c46b24")):
        if mask.any():
            figure.add_scatter(x=x[mask], y=intensity[mask], mode="markers", name=name,
                               marker=dict(size=8, symbol="x", color=color),
                               customdata=frames[mask], hovertemplate=hover)
    figure.update_layout(title=title, xaxis_title=x_label, yaxis_title="信号强度", height=420)
    return figure


def _locate_ms1(state, chart_key, figure, source):
    from scMM.i18n import tr

    points = state[chart_key]["selection"]["points"]
    if len(points) != 1:
        return
    point = points[0]
    trace = figure.data[point.get("curve_number", 0)]
    frame = int(trace.customdata[point.get("point_index", point.get("point_number"))])
    state.update(preview_frame_target=(source, frame), preview_view=tr("MS1 质谱"))


def frame_chart(st, figure, key, source):
    import plotly.graph_objects as go
    from scMM.plot.interaction import constrain_zoom
    from scMM.webapp import _plotly_with_export

    constrain_zoom(figure)
    # Plotly only sends selection events for markers, even on a line chart.
    spec = figure.to_plotly_json()
    for trace, original in zip(spec["data"], figure.data):
        if original.mode == "lines":
            trace.update(mode="lines+markers", marker=dict(size=4, opacity=0.01))
            if len(original.x) > 2000:
                trace["type"] = "scattergl"
    chart_key = f"{key}_plotly"
    st.plotly_chart(go.Figure(spec), width="stretch", key=chart_key, selection_mode="points",
                    on_select=lambda: _locate_ms1(st.session_state, chart_key, figure, source))
    _plotly_with_export(st, figure, key, render=False, zoom_constrained=True)


def processed_eic_panel(st, data, *, chromatogram=False):

    if data is None:
        return
    preview = data.uns.get("eic_preview")
    if not preview:
        if not chromatogram:
            st.info("当前结果没有保存逐帧 EIC。可在下方打开原始质谱，或重新提取以保存示例。")
        return
    rt = np.asarray(preview["rt_seconds"]) / 60
    n = int(np.count_nonzero(preview["cell_apex"]))
    st.caption(f"首文件 {preview['source_file']} · {rt.min():.2f}–{rt.max():.2f} min · {n} 个细胞帧")
    st.caption("点击曲线上的点可定位对应的 MS1 原始帧。")
    prefix = "processed_chrom" if chromatogram else "processed_eic"
    prefs = st.session_state.setdefault("saved_signal_views", {}).setdefault(prefix, {})
    if chromatogram and "tic" in preview:
        prefs["kind"] = st.radio("本次处理的色谱示例", ["EIC", "TIC"], index=int(prefs.get("kind") == "TIC"),
                                 horizontal=True, key="processed_chrom_type")
        if prefs["kind"] == "TIC":
            figure = eic_figure(preview, [("TIC", None)], title="示例 TIC",
                                export_title="Example TIC", mark_cells=False)
            frame_chart(st, figure, "processed_tic", preview["source_file"])
            st.divider()
            return
    if not chromatogram and n:
        if "confirmed_apex" in preview:
            n_confirmed = int(np.count_nonzero(preview["confirmed_apex"]))
            st.caption(f"当前预览中有 {n_confirmed} 个事件通过参考信号判定，{n - n_confirmed} 个为低置信度候选。")
            st.caption("阴影为候选窗口，橙色叉号为参考峰未达标的候选帧。")
        else:
            st.caption("阴影为细胞检测窗口，叉号为写入结果的细胞帧。切换特征可查看同一帧上的强度。")
    elif not chromatogram:
        st.info("首文件的有效采集时段内未检测到细胞。")
    keys = ["feature_id", *[k for k in data.var if k != "feature_id"]]
    key = st.selectbox("EIC 特征名称使用的 var 字段", keys, index=keys.index(prefs["var"]) if prefs.get("var") in keys else 0,
                       key="chrom_var_key" if chromatogram else "eic_var_key")
    prefs["var"] = key
    names = _reference_names(preview)
    refs = list(names)
    feature_ids = np.asarray(preview["feature_ids"], dtype=str)
    # Always use captured local columns for matching; labels can be edited after extraction.
    labels = data.var[key] if key != "feature_id" else data.var_names
    masses = data.var["mz"] if "mz" in data.var else [np.nan] * data.n_vars
    for feature, label, mass in zip(data.var_names, labels, masses):
        text = str(label) if pd.notna(label) and str(label).strip() else str(feature)
        names[f"var:{feature}"] = f"{text} · m/z {mass:.7f}" if pd.notna(mass) else text
    selected = [k for k in prefs.get("chosen", refs) if k in names]
    chosen = st.multiselect("示例 EIC 特征", list(names), default=selected, format_func=names.get,
                            key=f"{prefix}_features_{id(data)}")
    prefs["chosen"] = chosen
    missing = []
    for token in chosen:
        cols = [int(token[4:])] if token.startswith("ref:") else np.flatnonzero(feature_ids == token[4:])
        label = names[token]
        if not len(cols):
            missing.append(names[token])
            continue
        export_title = f"{'Example EIC' if chromatogram else 'Cell extraction EIC'} · {label}"
        figure = eic_figure(preview, [(label, cols)], title=label, export_title=export_title)
        frame_chart(st, figure, f"{prefix}_{token}", preview["source_file"])
    if missing:
        st.info("首文件未提取到以下特征：" + "、".join(missing))
    if not chromatogram:
        _cell_records(st, data, preview)


def _reference_names(preview):
    labels = preview.get("reference_labels")
    if labels is None:
        labels = [f"m/z {preview['local_mz'][i]:.7f}" for i in preview["reference_columns"]]
    return {f"ref:{i}": f"Reference · {label}" for i, label in zip(preview["reference_columns"], labels)}


def _cell_records(st, data, preview):
    obs = data.obs
    if "frame_id" not in obs:
        return
    mask = obs["frame_id"].isin(preview["frame_id"])
    if "source_file" in obs:
        mask &= obs["source_file"].eq(preview["source_file"])
    fields = ["frame_id", "cell_window_frames", "cell_window_duration_s", "cell_peak_fwhm_s", "reference_status"]
    fields = [name for name in fields if name in obs]
    fields.extend(name for name in obs if name.startswith("reference_peak_"))
    if mask.any():
        st.markdown("#### 细胞窗口与参考信号")
        st.dataframe(obs.loc[mask, fields], height=min(300, 41 + int(mask.sum()) * 35), width="stretch")


def lockmass_report(st, data):
    from scMM.plot.lockmass import lockmass_coverage, lockmass_drift, lockmass_error_distribution
    from scMM.webapp import _plotly_with_export

    results = data.uns.get("lockmass") if data is not None else None
    if not results or not results.get("files"):
        if data is not None and data.uns.get("processing_workflow"):
            from scMM.webapp import _preview_workflow_eic
            _, frames = _preview_workflow_eic(st, data)
            if "lockmass" in frames and not frames["lockmass"]:
                st.caption("锁质量校正已关闭。")
        st.info("启用 lockmass 并完成提峰后，可在这里查看校正质控图。")
        return
    files = [results["files"][k] for k in sorted(results["files"], key=int)]
    coverage, summary = lockmass_coverage(files)
    _plotly_with_export(st, coverage, "lockmass_coverage")

    index = st.selectbox("校正报告来源文件", range(len(files)), format_func=lambda i: files[i]["path"],
                         key="lockmass_report_file")
    record = files[index]
    if not np.isfinite(record["shift_ppm"]).any():
        st.warning("此文件所有帧均使用原始质量轴。请核对背景离子、极性和搜索窗口。")
    drift = lockmass_drift(record)
    if drift is not None:
        st.caption("点击质量偏差图上的点可定位对应的 MS1 原始帧。")
        frame_chart(st, drift, "lockmass_drift", record["source_file"])
    distribution = lockmass_error_distribution(record)
    if distribution is not None:
        st.caption("校正前后比较同一批已校正帧中命中的锁离子。")
        _plotly_with_export(st, distribution, "lockmass_error_distribution")

    with section(st, "校正统计明细"):
        st.dataframe(summary, hide_index=True, width="stretch")
        params = results["parameters"]
        errors = np.asarray(record["error_ppm"])
        used = np.asarray(record["used"])
        polarity = np.asarray(record["polarity"])
        ions = []
        for col, mass in enumerate(record["target_mz"]):
            applicable = ((mass in params["mz"]) | ((polarity == 1) & (mass in params["positive_mz"]))
                          | ((polarity == 2) & (mass in params["negative_mz"])))
            count = np.count_nonzero(applicable)
            hits = np.isfinite(errors[:, col])
            ions.append({"m/z": mass, "适用帧数": count, "命中帧数": hits.sum(),
                         "命中率（%）": round(100 * hits.sum() / count, 2) if count else np.nan,
                         "参与校正帧数": np.count_nonzero(used[:, col])})
        st.dataframe(pd.DataFrame(ions), hide_index=True, width="stretch")
