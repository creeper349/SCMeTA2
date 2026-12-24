"""Cell scatter transport and read-only single-cell inspection."""
import hashlib
from pathlib import Path

import numpy as np


def _payload(figure, data, gate):
    """Keep full double precision and original observation ids in trace order."""
    arrays, groups, labels, source_rows = [], [], [], []
    coloraxis = figure.layout.coloraxis
    for trace in figure.data:
        n = len(trace.x)
        if not n:
            continue
        rows = np.asarray(trace.customdata).reshape(n, -1)[:, 0].astype(np.int64)
        x, y = np.asarray(trace.x, float), np.asarray(trace.y, float)
        valid = np.isfinite(x) & np.isfinite(y)
        if figure.layout.xaxis.type == "log":
            valid &= x > 0
        if figure.layout.yaxis.type == "log":
            valid &= y > 0
        if not valid.any():
            continue
        rows = rows[valid]
        if np.any((rows < 0) | (rows >= data.n_obs)):
            raise ValueError("Invalid cell position")
        color = trace.marker.color
        categorical = color is None or isinstance(color, str)
        group = dict(n=len(rows), name=trace.name or "", color=(color or "#2563eb") if categorical else "")
        groups.append(group)
        source_rows.append(rows)
        labels.extend(data.obs_names.take(rows).astype(str).tolist())
        c = np.zeros(len(rows)) if categorical else np.asarray(color, float)[valid]
        raw = (trace.meta or {}).get("scmm_color_values")
        actual = c if raw is None else np.asarray(raw, float)[valid]
        arrays.append(np.column_stack((x[valid], y[valid], rows, c, actual)))
    if not arrays:
        return None, np.array([], dtype=int)

    def axis(ax):
        return dict(limits=list(ax.range), log=ax.type == "log", label=ax.title.text or "",
                    ticks=ax.showticklabels is not False)

    meta = figure.layout.meta or {}
    settings = dict(groups=groups, x=axis(figure.layout.xaxis), y=axis(figure.layout.yaxis),
                    palette=list(coloraxis.colorscale or ()), label=meta.get("scmm_color_label") or "",
                    gate=gate)
    packed = np.concatenate(arrays).astype("<f8", copy=False).tobytes()
    signature = hashlib.blake2b(packed, digest_size=16)
    signature.update(repr((id(data), settings, labels)).encode())
    return dict(**settings, points=packed, names=labels, token=signature.hexdigest()), np.concatenate(source_rows)


def _validated(event, token, visible):
    if not isinstance(event, dict) or event.get("token") != token:
        return np.empty(0, dtype=int)
    ids = event.get("ids")
    if not isinstance(ids, list) or len(ids) > len(visible) or any(type(i) is not int for i in ids):
        return np.empty(0, dtype=int)
    if any(i < 0 or i >= 2**53 for i in ids):
        return np.empty(0, dtype=int)
    matched = np.intersect1d(np.asarray(ids, dtype=int), visible)
    if event.get("multi") is True:
        allowed = set(matched)
        return np.asarray([i for i in dict.fromkeys(ids) if i in allowed], dtype=int)
    return matched


def cell_plot(st, data, figure, key, parse_selection, *, gate=False, suffix=""):
    import streamlit.components.v1 as components
    fast = st.checkbox("快速交互图", value=data.n_obs >= 1000, key=f"{key}_fast",
                       help="本地缩放、平移与圈选。关闭后使用 Plotly 标准工具栏。两种模式均可点选细胞。")
    st.caption("点选查看峰顶谱。多选后点“打开对比窗口”，或圈选并保存两个群自动对比。关闭窗口可继续选。")
    if fast:
        payload, visible = _payload(figure, data, gate)
        if payload is None:
            st.info("当前坐标范围没有可显示的细胞。")
            return lambda: visible
        component = components.declare_component(
            "scmm_cell_scatter", path=str(Path(__file__).with_name("components") / "cell_scatter"))
        def render():
            event = component(key=f"{key}_canvas_{payload['token']}", default=None, **payload)
            render.multi = isinstance(event, dict) and event.get("multi") is True
            return _validated(event, payload["token"], visible)
        return render
    return lambda: _standard_plot(st, figure, key, parse_selection, gate, suffix)


def _standard_plot(st, figure, key, parse_selection, gate, suffix):
    # In Plotly the point index is local to each trace, including gray and sorted groups.
    selection = st.plotly_chart(
        figure, width="stretch", key=f"{key}_plot{suffix}" if gate else f"{key}_plotly",
        on_select="rerun", selection_mode=("lasso", "box", "points"))
    points = []
    for p in ((selection or {}).get("selection") or {}).get("points", []):
        p = dict(p)
        if p.get("customdata") is None:
            curve = p.get("curve_number", p.get("curveNumber", 0))
            index = p.get("point_index", p.get("point_number", p.get("pointNumber")))
            if isinstance(curve, int) and 0 <= curve < len(figure.data) and isinstance(index, int):
                trace = figure.data[curve]
                if 0 <= index < len(trace.x):
                    p["customdata"] = trace.customdata[index]
        points.append(p)
    selected = parse_selection({"selection": {"points": points}})
    if not len(selected):
        return selected
    rows = [np.asarray(t.customdata).reshape(len(t.x), -1)[:, 0] for t in figure.data if len(t.x)]
    return np.intersect1d(selected, np.concatenate(rows).astype(int)) if rows else np.empty(0, int)


def spectrum_panel(st, data, position, key):
    """Open only a single apex scan. Never write a layer, gate, or feature value."""
    import streamlit as streamlit
    import pandas as pd
    from scMM.plot.spectrum_comparison import comparison_figure
    from scMM.annotation_labels import feature_annotations, peak_annotations
    from scMM.webapp import _plotly_with_export
    from scMM.file.cell_spectrum import SpectrumUnavailable
    from scMM.comparison_ui import load_apex, comparison_state

    state = comparison_state(st, data)
    st.text(f"细胞 {data.obs_names[position]}  ·  矩阵第 {position + 1:,} 行")
    with st.expander("RAW 文件位置", expanded=False):
        directory = st.text_input("RAW 所在文件夹（留空使用原路径）", value=state["directory"], key=f"{key}_raw_dir_{id(data)}").strip()
        retry = st.button("重新读取质谱", key=f"{key}_raw_refresh")
    state["directory"] = directory
    try:
        spec = load_apex(state, data, position, directory, refresh=retry)
    except SpectrumUnavailable as exc:
        st.warning(str(exc))
        row = data.X[position:position+1]
        if hasattr(row, "toarray"):
            row = row.toarray()
        st.caption("下表仅显示当前 H5AD 数据层的特征强度。查看峰顶原谱和扣背景需要对应的 RAW 文件。")
        table = pd.DataFrame({"特征": data.var_names, "强度": np.asarray(row).ravel()})
        labels = feature_annotations(data)
        if any(labels):
            table.insert(1, "注释", labels)
        st.dataframe(table,
                     hide_index=True, height=220)
        return
    st.text(f"{spec.source_file}  ·  MS1 扫描 {spec.scan}  ·  RT {spec.rt:.5f} s  ·  {len(spec.mz):,} 个质心")
    available = spec.corrected is not None
    with st.expander("扫描来源与扣背景说明", expanded=not available):
        st.caption("显示细胞峰顶单帧。矩阵强度来自处理后的细胞窗口，二者可能不同。")
        st.caption(spec.background_note)
        if available:
            scans = "、".join(map(str, spec.background_scans))
            st.caption(f"背景扫描 {scans}。按 ±{spec.ppm:g} ppm 匹配并取均值，缺峰按 0，扣后负值归零。仅影响本图。")

    labels = peak_annotations(data, spec.mz)
    if any(labels):
        st.caption(f"{sum(map(bool, labels)):,} 个峰可按 m/z 唯一匹配到已有注释。峰名仅作参考，未对单帧重新鉴定。")

    @streamlit.fragment
    def show_spectrum():
        left, right, search = st.columns([1, 1, 2.5], vertical_alignment="bottom")
        relative = right.checkbox("相对强度 (%)", value=True, key=key+"_relative",
                                  help="以本谱基峰为 100%，不改变悬停读数和导出强度。")
        corrected = left.checkbox("扣除局部背景", value=False, disabled=not available,
                                key=f"{key}_subtract_{int(available)}") and available
        values = spec.corrected if corrected else spec.intensity
        mode = "扣背景后" if corrected else "峰顶原谱"
        st.caption(f"{mode} · 总强度 {values.sum(dtype=float):,.4f} · {np.count_nonzero(values > 0):,} 个正强度峰")
        # Search all labelled ions and the most abundant remaining centroids.
        # Index by measured position so identical masses never collide.
        ordered = np.argsort(-np.asarray(spec.intensity, float), kind="stable")
        named = [int(i) for i in ordered if labels[i]]
        candidates = named + [int(i) for i in ordered[:100] if not labels[i]]
        def peak_name(i):
            if i == -1:
                return "全谱"
            return f"m/z {spec.mz[i]:.6f}　{labels[i]}　·　#{i+1}"
        selected = search.selectbox("定位峰（搜索已有注释或强峰 m/z）", [-1, *candidates],
                                    format_func=peak_name, key=f"{key}_peak_{position}_{spec.scan}",
                                    help="列出全部带注释的质心和原谱最强的 100 个峰。选中后显示前后各 0.5 Da。")
        center = float(spec.mz[selected]) if selected >= 0 else None
        view = (center-.5, center+.5) if center is not None else None
        figure = comparison_figure(spec.mz, np.asarray(values)[None, :], [mode],
                                   relative=relative, annotations=labels, x_range=view, label_width=1000)
        if center is not None:
            from scMM.plot.population_volcano import highlight_peak
            highlight_peak(figure, center, annotation=labels[selected])
            note = f"　·　{labels[selected]}" if labels[selected] else ""
            st.text(f"已定位 m/z {center:.6f}{note}　·　{mode}强度 {values[selected]:.7g}")
        figure.update_layout(height=420, showlegend=False)
        st.plotly_chart(figure, theme=None, width="stretch", key=f"{key}_spectrum_{position}",
                        config={"scrollZoom": True, "displaylogo": False})
        _plotly_with_export(st, figure, key+"_single_export", render=False,
                            zoom_constrained=True, inline_export=True)
        df = pd.DataFrame({"mz": spec.mz, "raw": spec.intensity})
        if available:
            df["background"] = spec.background
            df["corrected"] = spec.corrected
        if any(labels):
            df["annotation"] = labels
        from scMM.comparison_ui import _csv
        st.download_button("下载本细胞质谱 CSV", _csv(df),
                           file_name=f"cell_{position+1}_scan_{spec.scan}.csv", mime="text/csv",
                           key=f"{key}_spectrum_download", on_click="ignore")
    show_spectrum()


def chromatogram_row(data, source, figure, event):
    """Marker trace indices are local and frame numbers repeat between files."""
    if not {"source_file", "frame_id"}.issubset(data.obs):
        return None
    points = ((event or {}).get("selection") or {}).get("points", [])
    frames = set()
    for point in points:
        curve = point.get("curve_number", point.get("curveNumber"))
        index = point.get("point_index", point.get("point_number", point.get("pointNumber")))
        if not isinstance(curve, int) or not 0 <= curve < len(figure.data):
            continue
        trace = figure.data[curve]
        if (trace.mode == "markers" and isinstance(index, int) and 0 <= index < len(trace.x)):
            frames.add(int(trace.customdata[index]))
    if len(frames) != 1:
        return None
    mask = (data.obs["source_file"].astype(str).str.casefold().eq(source.casefold()) &
            data.obs["frame_id"].eq(frames.pop()))
    rows = np.flatnonzero(mask.fillna(False).to_numpy())
    return int(rows[0]) if len(rows) == 1 else None


def inspect_chromatogram(st, data, figure, key, source):
    import streamlit as streamlit
    from scMM.webapp import _plotly_with_export
    from scMM.plot.interaction import constrain_zoom
    constrain_zoom(figure)
    if st.checkbox("悬停查看整条曲线（暂停点选质谱）", value=False, key=key + "_line_hover"):
        _plotly_with_export(st, figure, key, zoom_constrained=True)
        return
    # Otherwise Plotly can hit the continuous line first and emit an empty
    # plotly_selected event even when the cross is clicked dead centre.
    import plotly.graph_objects as go
    interactive = go.Figure(figure)
    for trace in interactive.data:
        if trace.mode == "lines":
            trace.update(hovertemplate=None, hoverinfo="skip")
    st.caption("点击细胞叉号查看该帧的原始质谱。")

    @streamlit.fragment
    def display():
        event = st.plotly_chart(interactive, key=key + "_plotly", width="stretch",
                                on_select="rerun", selection_mode="points")
        row = chromatogram_row(data, source, figure, event)
        if row is not None:
            from scMM.comparison_ui import comparison_panel
            comparison_panel(st, data, np.asarray([row]), key, allow_groups=False)
        elif ((event or {}).get("selection") or {}).get("points"):
            st.caption("没有匹配到唯一的细胞，请点击与当前数据对应的单个细胞叉号。")
    display()
    _plotly_with_export(st, figure, key, render=False, zoom_constrained=True)
