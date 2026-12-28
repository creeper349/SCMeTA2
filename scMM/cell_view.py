"""Inspect a cell's apex scan from an embedding, without changing the dataset."""
from functools import lru_cache

import numpy as np
import pandas as pd

from scMM.i18n import tr


def _matrix_row(matrix, position):
    row = matrix[position:position + 1]
    return np.asarray(row.toarray() if hasattr(row, "toarray") else row).ravel()


def cell_features(data, position, masses):
    """Keep window quantification distinct from peaks observed in the displayed scan."""
    from .annotation_labels import feature_annotations
    from .file.io import _nearest_peak_indices

    if data is None or position is None or "mz" not in data.var:
        return None
    raw = data.layers.get("raw")
    if raw is None and data.uns.get("active_layer") not in (None, "raw", "X"):
        return None
    intensity = _matrix_row(data.X if raw is None else raw, position)
    keep = np.isfinite(intensity) & (intensity > 0)
    if "eic_valid" in data.layers:
        keep &= _matrix_row(data.layers["eic_valid"], position) == 1
    mz = pd.to_numeric(data.var["mz"], errors="coerce").to_numpy(float)[keep]
    features = pd.DataFrame({"feature_id": data.var_names[keep].astype(str), "mz": mz,
                             "cell_intensity": intensity[keep]})
    if "feature_snr" in data.layers:
        features["SNR"] = _matrix_row(data.layers["feature_snr"], position)[keep]
    labels = feature_annotations(data)
    if any(labels):
        features["annotation"] = np.asarray(labels)[keep]

    row = data.obs.iloc[position]
    factor = 1.
    for record in data.uns.get("lockmass", {}).get("files", {}).values():
        if record["source_file"] == row.get("source_file"):
            index = np.flatnonzero(np.asarray(record["frame_id"]) == row["frame_id"])
            if len(index) and np.isfinite(shift := record["shift_ppm"][index[0]]):
                factor += shift * 1e-6
            break
    ppm = float(data.uns.get("processing", {}).get("ppm_tol", 10.))
    features["peak_index"] = -1
    features["frame_mz"] = np.nan
    if len(masses) and len(mz):
        valid = np.isfinite(mz) & (mz > 0)
        nearest, matched = _nearest_peak_indices(masses, mz[valid] * factor, ppm)
        rows = np.flatnonzero(valid)[matched]
        features.loc[rows, "peak_index"] = nearest[matched]
        features.loc[rows, "frame_mz"] = masses[nearest[matched]]
    return features.sort_values("cell_intensity", ascending=False, kind="stable")


def _extracted_table(st, features, *, scan_available=True):
    if features is None:
        return
    if scan_available:
        n = features["frame_mz"].notna().sum()
        st.caption(tr("细胞窗口内提取 {0} 个特征，本帧匹配 {1} 个。红圈标出本帧对应峰。").format(len(features), n))
    else:
        features = features.drop(columns="frame_mz")
        st.caption(tr("细胞窗口内提取 {0} 个特征。").format(len(features)))
    if features.empty:
        return
    if scan_available and n < len(features):
        st.caption("表中显示细胞定量结果。红圈只标出在当前帧中匹配到的特征。")
    table = features.drop(columns="peak_index").rename(columns={
        "feature_id": tr("特征"), "mz": tr("目标 m/z"), "cell_intensity": tr("细胞定量强度"),
        "frame_mz": tr("本帧 m/z"), "annotation": tr("注释")})
    st.dataframe(table, hide_index=True, width="stretch", height=min(260, 42 + 35 * len(table)),
                 column_config={key: st.column_config.NumberColumn(format="%.6f")
                                for key in (tr("目标 m/z"), tr("本帧 m/z")) if key in table})


def _matched(features):
    return features.loc[features["peak_index"] >= 0] if features is not None else None


def peak_selector(st, masses, intensity, labels, key, *, extracted=None):
    order = np.argsort(-np.asarray(intensity), kind="stable")
    options = [-1, *(int(i) for i in order if labels[i]), *(int(i) for i in order[:100] if not labels[i])]
    hits = {}
    if extracted is not None:
        hits = dict(zip(extracted["peak_index"], extracted["mz"]))
        options = list(dict.fromkeys([-1, *hits, *options]))

    def name(i):
        if i == -1:
            return tr("全谱")
        hit = f"  ·  {tr('目标 m/z')} {hits[i]:.6f}" if i in hits else ""
        return f"{masses[i]:.6f}  {labels[i]}{hit}  ·  #{i + 1}"

    return st.selectbox("定位离子", options, format_func=name, key=key,
                        help="搜索已有注释或原谱最强的 100 个峰，定位后显示前后各 0.5 Da。")


def raw_spectrum_panel(st, frame, title, centroided, resolution, max_points, color, data, position=None,
                       centroids=None):
    from .annotation_labels import peak_annotations
    from .file.io import extract_peaks
    from .plot.cell_spectrum import cell_spectrum_figure, peak_masses, redraw_cell_spectrum
    from .plot.diagnostics import spectrum_curve
    from .webapp import _plotly_with_export

    x, y = frame["mz"].to_numpy(), frame["intensity"].to_numpy()
    if centroided:
        masses, intensity = x, y
    elif centroids is not None:
        masses, intensity = centroids
        inside = (masses >= x[0]) & (masses <= x[-1])
        masses, intensity = masses[inside], intensity[inside]
    else:
        masses, intensity = extract_peaks((x, y), resolution_200=resolution)
    if not len(masses):
        masses = peak_masses(x, y)
        intensity = np.interp(masses, x, y)
    features = cell_features(data, position, masses)
    if len(masses) > max_points:
        keep = np.argsort(-intensity, kind="stable")[:max_points]
        if features is not None:
            hits = features["peak_index"] >= 0
            indices = features.loc[hits, "peak_index"]
            keep = np.union1d(keep, indices)
            features.loc[hits, "peak_index"] = np.searchsorted(keep, indices)
        else:
            keep.sort()
        masses, intensity = masses[keep], intensity[keep]
    matches = _matched(features)
    labels = peak_annotations(data, masses) if data is not None else [""] * len(masses)
    left, middle, right = st.columns([1.3, 1, 3], vertical_alignment="bottom")
    relative = left.checkbox("相对强度 (%)", value=True, key="preview_ms1_relative")
    profile = middle.checkbox("轮廓谱", value=not centroided, disabled=centroided,
                              key=f"preview_ms1_profile_{centroided}")
    selected = peak_selector(right, masses, intensity, labels, f"preview_ms1_peak_{title}_{x[0]}_{x[-1]}",
                             extracted=matches)
    px, py = spectrum_curve(x, y, max_points, masses) if profile else (None, None)
    fig = cell_spectrum_figure(masses, intensity, annotations=labels, relative=relative, sticks=not profile,
                               selected=selected, title=title, profile_mz=px, profile_intensity=py, extracted=matches)
    fig.data[0].line.color = color
    fig.update_layout(title=title, height=510, margin_t=55)
    st.plotly_chart(fig, theme=None, width="stretch", key="preview_ms1_figure",
                    config={"scrollZoom": True, "displaylogo": False})
    _plotly_with_export(st, fig, "preview_ms1_spectrum", render=False, redraw=redraw_cell_spectrum)
    _extracted_table(st, features)


def selected_cells(figure, event):
    """Use trace-local indices; coloring and filtering change Plotly point order."""
    points = ((event or {}).get("selection") or {}).get("points", [])
    if len(points) != 1:
        return []
    point = points[0]
    curve = point.get("curve_number", point.get("curveNumber", 0))
    index = point.get("point_index", point.get("point_number", point.get("pointNumber")))
    if not isinstance(curve, int) or not 0 <= curve < len(figure.data):
        return []
    trace = figure.data[curve]
    if not isinstance(index, int) or not 0 <= index < len(trace.x):
        return []
    x, y = trace.x[index], trace.y[index]
    row = int(trace.customdata[index][0])
    rows = [row]
    for part in figure.data:
        same = (np.asarray(part.x) == x) & (np.asarray(part.y) == y)
        rows.extend(int(part.customdata[i][0]) for i in np.flatnonzero(same) if int(part.customdata[i][0]) != row)
    return rows


def inspect_embedding(st, data, figure, key):
    import streamlit
    from scMM.edit_history import persistent_dialog
    from scMM.file.cell_spectrum import read_cell_spectrum
    from scMM.plot.interaction import constrain_zoom

    constrain_zoom(figure)
    st.caption("点击细胞查看峰顶 MS1 原谱。坐标重叠时可在弹窗中切换细胞。")
    chart_key = f"{key}_plotly_{id(data)}"
    request = chart_key + "_open"

    def pick():
        st.session_state[request] = True

    @streamlit.fragment
    def display():
        event = st.plotly_chart(figure, key=chart_key, width="stretch", on_select=pick, selection_mode="points")
        clicked = st.session_state.pop(request, False)
        rows = selected_cells(figure, event)
        if not rows:
            return
        reopen = st.button("查看单细胞质谱", key=chart_key + "_preview")
        if not (clicked or reopen):
            return

        # The cached spectrum lives only as long as this inspection dialog.
        @lru_cache(maxsize=2)
        def read(row, directory, include_background=False):
            return read_cell_spectrum(data, row, raw_dir=directory or None, include_background=include_background)

        @persistent_dialog(st, "单细胞质谱", width="large")
        def show():
            position = rows[0]
            if len(rows) > 1:
                position = st.selectbox("同一坐标的细胞", rows, format_func=lambda i: str(data.obs_names[i]),
                                        key=f"{chart_key}_overlap_{position}")
            spectrum_panel(st, data, position, read)

        show()
    display()


def _file_location(st, data):
    from scMM.file.dialogs import choose_local_path

    saved = "_cell_spectrum_directory"
    entry = f"cell_spectrum_directory_{id(data)}"
    path, browse, refresh = st.columns([4, 1, 1], vertical_alignment="bottom")
    if browse.button("选择文件夹", key="cell_spectrum_browse", width="stretch"):
        selected = choose_local_path("directory")
        if selected:
            st.session_state[entry] = selected
    previous = st.session_state.get(saved)
    st.session_state.setdefault(entry, previous[1] if previous and previous[0] == id(data) else "")
    directory = path.text_input("原始质谱文件夹", key=entry, label_visibility="collapsed",
                                placeholder=tr("原始质谱文件夹（留空使用 H5AD 记录的路径）")).strip()
    st.session_state[saved] = (id(data), directory)
    return directory, refresh.button("重新读取", key="cell_spectrum_refresh", width="stretch")


def _matrix_table(st, data, position):
    from scMM.annotation_labels import feature_annotations

    frame = pd.DataFrame({"特征": data.var_names, "强度": _matrix_row(data.X, position)})
    if "mz" in data.var:
        frame["m/z"] = data.var["mz"].to_numpy()
    labels = feature_annotations(data)
    if any(labels):
        frame["注释"] = labels
    st.caption("下表显示当前 H5AD 数据层的特征强度。指定原始文件夹后可重新读取峰顶谱。")
    st.dataframe(frame, hide_index=True, height=260)


def spectrum_panel(st, data, position, read):
    from scMM.annotation_labels import peak_annotations
    from scMM.file.cell_spectrum import SpectrumUnavailable
    from scMM.plot.cell_spectrum import cell_spectrum_figure, redraw_cell_spectrum
    from scMM.webapp import _plotly_with_export

    row = data.obs.iloc[position]
    identity = f"{tr('细胞')} {data.obs_names[position]}   ·   {row.get('source_file', '—')}   ·   {tr('帧号')} {row.get('frame_id', '—')}"
    header = st.empty()
    directory, refresh = _file_location(st, data)
    if refresh:
        read.cache_clear()
    try:
        spec = read(position, directory)
    except SpectrumUnavailable as exc:
        header.text(identity)
        st.warning(str(exc))
        features = cell_features(data, position, np.array([]))
        if features is None:
            _matrix_table(st, data, position)
        else:
            _extracted_table(st, features, scan_available=False)
        return

    prefix = f"cell_ms1_{position}_{spec.scan}"
    labels = peak_annotations(data, spec.mz)
    header.text(f"{identity}   ·   MS1 {tr('扫描号')} {spec.scan}   ·   RT {spec.rt:.4f} s   ·   {len(spec.mz):,} {tr('个质心峰')}")
    left, middle, right, locate = st.columns([1.2, 1.15, 1.15, 2.8], vertical_alignment="bottom")
    subtract = left.checkbox("扣除局部背景", value=False, key=f"{prefix}_subtract")
    if subtract and spec.corrected is None:
        try:
            spec = read(position, directory, True)
        except SpectrumUnavailable as exc:
            st.warning(str(exc))
    available = spec.corrected is not None
    corrected = subtract and available
    relative = middle.checkbox("相对强度 (%)", value=True, key=f"{prefix}_relative")
    allow_profile = spec.profile_mz is not None and not corrected
    profile = right.checkbox("轮廓谱", value=False, disabled=not allow_profile, key=f"{prefix}_profile_{allow_profile}",
                             help="原始文件有轮廓数据且未扣背景时可用。") and allow_profile
    features = cell_features(data, position, spec.mz)
    matches = _matched(features)
    selected = peak_selector(locate, spec.mz, spec.intensity, labels, prefix + "_peak", extracted=matches)
    values = spec.corrected if corrected else spec.intensity
    title = "Background-corrected MS1" if corrected else "MS1 profile" if profile else "MS1 spectrum"
    figure = cell_spectrum_figure(spec.mz, values, annotations=labels, relative=relative, sticks=not profile,
                                  selected=selected, title=f"{title} · {data.obs_names[position]} · scan {spec.scan}",
                                  profile_mz=spec.profile_mz, profile_intensity=spec.profile_intensity, extracted=matches)
    st.plotly_chart(figure, theme=None, width="stretch", key=f"{prefix}_plot_{selected}_{profile}_{corrected}_{relative}",
                    config={"scrollZoom": True, "displaylogo": False})
    if selected >= 0:
        st.text(f"m/z {spec.mz[selected]:.6f}  {labels[selected]}   ·   {tr('质心强度')} {values[selected]:.7g}")
    if spec.centroided_locally:
        st.caption("质心由该帧的原始轮廓谱计算。")
    if available:
        scans = ", ".join(map(str, spec.background_scans))
        st.caption(f"{tr('背景扫描')} {scans}   ·   ±{spec.ppm:g} ppm   ·   {tr('背景扣除仅用于本次回看。')}")
    elif spec.background_note:
        st.caption(spec.background_note)

    table = pd.DataFrame({"mz": spec.mz, "raw": spec.intensity})
    if available:
        table["background"] = spec.background
        table["corrected"] = spec.corrected
    if any(labels):
        table["annotation"] = labels
    _extracted_table(st, features)
    st.download_button("下载质心谱 CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"cell_{position+1}_scan_{spec.scan}.csv", mime="text/csv",
                       key=prefix + "_csv", on_click="ignore")
    _plotly_with_export(st, figure, prefix, render=False, redraw=redraw_cell_spectrum, inline_export=True)
