"""Linked significance tests for saved populations. Computations never modify AnnData."""
from __future__ import annotations

from functools import partial
import hashlib
from numbers import Integral, Real

import numpy as np
import pandas as pd

_METHODS = {
    "配对样本 · Wilcoxon": "paired",
    "独立样本 · Mann–Whitney U": "unpaired",
    "单细胞探索 · Mann–Whitney U": "cell",
}
_SCOPES = {"全部比较一起校正": "fdr_global", "每对单独校正": "fdr"}
_VIEWS = {"镜像": "mirror", "差谱": "difference", "叠加": "overlay", "分行": "stack"}


def unit_choices(data):
    """Offer sample identifiers, excluding unique per-cell IDs and continuous values."""
    keys = []
    for col in data.obs:
        if col.startswith(("cell_keep_", "reference_")) or col in {
            "frame_id", "rt", "cell_id", "cell_window_frames", "detected_features",
            "cell_peak_fwhm_s", "cell_window_duration_s", "raw_total_intensity",
        }:
            continue
        s = data.obs[col]
        if col == "source_file":
            keys.insert(0, col)
        elif (not pd.api.types.is_float_dtype(s) and not pd.api.types.is_bool_dtype(s)
              and 1 < s.nunique() < len(s)):
            keys.append(col)
    return keys


def _integer(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real) and np.isfinite(value) and float(value).is_integer():
        return int(value)
    return None


def selected_feature(event, traces):
    """Resolve a clicked trace-local point to its original column, even for equal m/z."""
    points = ((event or {}).get("selection") or {}).get("points", [])
    if not points:
        return None
    point = points[-1]
    curve = _integer(point.get("curve_number", point.get("curveNumber")))
    position = _integer(point.get("point_index", point.get("point_number", point.get("pointNumber"))))
    if curve is None or not 0 <= curve < len(traces):
        return None
    if position is None or not 0 <= position < len(traces[curve]):
        return None
    mapped = _integer(traces[curve][position])
    custom = point.get("customdata")
    if isinstance(custom, (list, tuple, np.ndarray)) and len(custom):
        if _integer(custom[0]) != mapped:
            return None
    return mapped


def _on_peak(state, plot_key, focus_key, traces):
    picked = selected_feature(state.get(plot_key), traces)
    if picked is not None:
        state[focus_key] = picked


def _on_row(state, table_key, focus_key, positions):
    chosen = ((state.get(table_key) or {}).get("selection") or {}).get("rows", [])
    idx = _integer(chosen[-1]) if chosen else None
    if idx is not None and 0 <= idx < len(positions):
        state[focus_key] = int(positions[idx])


def _orient(frame, reverse):
    """Reverse the display without rerunning tests or changing their correction family."""
    if not reverse:
        return frame
    copy = frame.copy()
    for left, right in (("a", "b"), ("n_a", "n_b"), ("mean_a", "mean_b")):
        copy[left], copy[right] = frame[right], frame[left]
    copy["log2fc"] = -frame["log2fc"]
    return copy


def annotated(results, names, fdr_col, alpha, min_log2fc):
    frame = results.copy()
    fc = frame["log2fc"].to_numpy()
    keep = ((frame[fdr_col].to_numpy() <= alpha) & (np.abs(fc) >= min_log2fc) & (fc != 0))
    frame["significant"] = keep
    frame["direction"] = np.where(keep, np.where(fc > 0, "A 较高", "B 较高"), "未达阈值")
    frame["group_a"] = frame["a"].map(dict(enumerate(names)))
    frame["group_b"] = frame["b"].map(dict(enumerate(names)))
    frame["q_used"] = frame[fdr_col]
    return frame


def export_table(frame, method, unit, norm, fdr_col, alpha, min_log2fc):
    out = frame.copy()
    out["test"] = method
    out["sample_unit"] = unit if method != "cell" else "cell"
    out["per_million"] = norm
    out["BH_scope"] = fdr_col
    out["q_threshold"] = alpha
    out["abs_log2fc_threshold"] = min_log2fc
    head = ["group_a", "group_b", "feature_id", "feature_index", "mz", "mean_a", "mean_b",
            "log2fc", "p_value", "q_used", "significant", "direction"]
    return out[head + [col for col in out if col not in head]]


def _analysis_token(frame, labels, method, unit, norm):
    # A new test context cannot reuse another comparison's click mapping.
    signature = hashlib.blake2b(digest_size=10)
    signature.update(repr((labels, method, unit, norm)).encode())
    signature.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return signature.hexdigest()


def population_panel(st, data, groups, names, key, norm):
    import streamlit as streamlit
    from scMM.population_stats import population_tests

    from scMM.annotation_labels import feature_annotations
    units = unit_choices(data)
    with st.expander("检验方式与样本编号", expanded=False):
        controls, sample = st.columns([1.3, 1])
        methods = list(_METHODS) if units else list(_METHODS)[-1:]
        label = controls.selectbox("检验方式", methods, key=key+"_method")
        method = _METHODS[label]
        unit = None
        if method != "cell":
            unit = sample.selectbox("样本编号列", units, key=key+"_unit")
            missing = int(data.obs[unit].iloc[np.unique(np.concatenate(groups))]
                          .astype("string").fillna("").str.strip().eq("").sum())
            if missing:
                st.caption(f"{missing:,} 个细胞缺少样本编号，不参加样本级检验。")
            if method == "paired":
                st.caption("同一样本内先按群取细胞均值，只用同时包含两群的样本做双侧配对 Wilcoxon 检验。"
                           "联动谱展示这些配对样本的等权均值。")
            else:
                st.caption("按样本分别计算群均值，再做双侧 Mann–Whitney U 检验。"
                           "两群不能共享样本，联动谱按样本等权显示。")
            if unit == "source_file":
                st.caption("默认按来源文件汇总。若同一生物样本有多次采集，请改用真实样本编号，否则结果仅供探索。")
        else:
            sample.caption("每个细胞为一个观测值，谱图按细胞取均值。")
            st.warning("细胞级双侧检验仅用于探索。同一样本中的细胞可能相关，不能代替独立生物学重复。")
        st.caption("用同一数据圈群再检验时，圈群依据及相关特征可能出现选择偏差。请用独立样本验证。")

    try:
        results = population_tests(data, groups, method=method, unit=unit, normalize=norm)
    except ValueError as exc:
        st.warning(str(exc))
        return
    for skip in results.attrs.get("skipped", []):
        st.warning(f"{names[skip['a']]} / {names[skip['b']]} 已跳过。{skip['reason']}")
    labels = feature_annotations(data)
    if any(labels):
        results["annotation"] = np.asarray(labels)[results.feature_index.to_numpy(dtype=int)]
    scope_key = key+"_"+_analysis_token(results, names, method, unit, norm)

    # Clicks, view changes and cutoffs rerun this fragment only. The raw data and
    # the full multiple-testing family stay in the enclosing immutable snapshot.
    @streamlit.fragment
    def inspect():
        _results_panel(st, results, names, method, unit, norm, scope_key)
    inspect()


def _results_panel(st, results, names, method, unit, norm, key):
    from scMM.comparison_ui import _csv
    from scMM.plot.population_volcano import population_volcano, highlight_peak
    from scMM.plot.spectrum_comparison import comparison_figure
    from scMM.webapp import _plotly_with_export

    pairs = list(dict.fromkeys(zip(results.a.astype(int), results.b.astype(int))))
    with st.expander("多重校正、差异阈值与谱图设置"):
        c1, c2, c3 = st.columns([1.5, 1., 1.])
        choice = c1.selectbox("BH 多重校正范围", list(_SCOPES), key=key+"_scope")
        col = _SCOPES[choice]
        alpha = c2.number_input("FDR 上限", min_value=0.000001, max_value=1., value=.05,
                                step=.01, format="%.6f", key=key+"_alpha")
        cutoff = c3.number_input("最低 |log₂FC|", min_value=0., value=1., step=.25, key=key+"_fc")
        v, r, p = st.columns([1.45, 1., 1.], vertical_alignment="center")
        mode = v.radio("联动谱图", list(_VIEWS), horizontal=True, key=key+"_mode")
        radius = r.selectbox("定位半宽 (Da)", [.05, .1, .5, 1., 2., 5., 10.], index=2, key=key+"_radius")
        relative = p.checkbox("相对强度 (%)", value=True, key=key+"_relative",
                              help="两组共用基峰强度作分母，仅改变谱图纵轴。")
        reverse = p.checkbox("交换 A / B", key=key+"_reverse")
    c1, bar, clear = st.columns([1.2, 2.7, .8], vertical_alignment="bottom")
    combo = c1.selectbox("比较组对", range(len(pairs)), key=key+"_pair",
                         format_func=lambda i: f"{names[pairs[i][0]]} / {names[pairs[i][1]]}")
    left, right = pairs[combo]
    if reverse:
        left, right = right, left
    name_a, name_b = names[left], names[right]
    all_rows = annotated(_orient(results, reverse), names, col, alpha, cutoff)
    frame = all_rows.loc[(all_rows.a == left) & (all_rows.b == right)].sort_values("feature_index").reset_index(drop=True)
    na, nb = int(frame.n_a.iloc[0]), int(frame.n_b.iloc[0])
    units = (f"{na:,} 对样本" if method == "paired" else
             f"n = {na:,} / {nb:,} " + ("个细胞" if method == "cell" else "个样本"))
    size = len(all_rows) if col == "fdr_global" else len(frame)
    up = int((frame.direction == "A 较高").sum())
    down = int((frame.direction == "B 较高").sum())
    test = {"paired": "配对 Wilcoxon", "unpaired": "独立样本 Mann–Whitney U",
            "cell": "单细胞探索 · 非独立重复"}[method]
    counts = f"A 较高 {up} · B 较高 {down}" if up+down else "无显著差异峰，可点选灰色特征"
    st.caption(f"{test}　·　{unit or '细胞'}　·　{units}　·　BH 校正 {size:,} 项　·　{counts}")
    if unit == "source_file":
        st.caption("文件按样本计。如有技术重复，请改用生物样本编号。")

    feature_ids = frame["feature_index"].to_numpy(dtype=int)
    if not np.array_equal(feature_ids, np.arange(len(frame))):
        raise ValueError("检验结果的特征列不完整，请重新加载数据。")
    masses = frame.mz.to_numpy(dtype=float)
    intensities = frame[["mean_a", "mean_b"]].to_numpy(dtype=float).T
    ranked = frame.sort_values(["q_used", "p_value", "feature_index"], kind="stable")
    token = f"{key}_{left}_{right}"
    focus_key = token+"_focus"
    feature_names = frame["feature_id"].astype(str).to_list()
    annotations = frame["annotation"].tolist() if "annotation" in frame else [""] * len(frame)
    def label_peak(index):
        if index == -1:
            return "全谱"
        feature = annotations[index] or feature_names[index]
        if feature == str(masses[index]):
            feature = ""
        extra = f" · {feature}" if feature else ""
        return f"m/z {masses[index]:.6f}{extra} · 第 {index+1} 列"
    selected = bar.selectbox("定位特征（点火山图或搜索峰名、m/z）", [-1, *feature_ids.tolist()],
                             format_func=label_peak, key=focus_key)
    clear.button("恢复全谱", key=token+"_reset", width="stretch",
                 on_click=partial(st.session_state.__setitem__, focus_key, -1))
    view = None
    if selected >= 0:
        center = float(masses[selected])
        view = (center - radius, center + radius)

    volcano = population_volcano(frame, name_a, name_b, fdr_col=col, alpha=alpha, min_log2fc=cutoff)
    trace_ids = tuple(tuple(int(row[0]) for row in t.customdata) for t in volcano.data)
    plot_key = token + f"_volcano_{col}_{alpha}_{cutoff}"
    linked = comparison_figure(masses, intensities, [name_a, name_b],
                               mode=_VIEWS[mode], pair=(0, 1), x_range=view,
                               relative=relative, annotations=annotations, label_width=560,
                               ylabel="每百万" if norm else "平均强度")
    if view is not None:
        highlight_peak(linked, center, annotation=annotations[selected])
    if mode != "分行":
        linked.update_layout(height=405)
    volcano.update_layout(height=405)
    plots = st.columns(2, gap="medium")
    with plots[0]:
        st.markdown("##### 火山图")
        st.plotly_chart(volcano, theme=None, width="stretch", key=plot_key, on_select=partial(
            _on_peak, st.session_state, plot_key, focus_key, trace_ids),
            selection_mode="points", config={"scrollZoom": True, "displaylogo": False})
    with plots[1]:
        st.markdown("##### 群体特征谱")
        st.plotly_chart(linked, theme=None, width="stretch", key=token+"_linked",
                        config={"scrollZoom": True, "displaylogo": False})

    if selected >= 0:
        peak = frame.iloc[selected]
        name = ("  ·  " + annotations[selected]) if annotations[selected] else ""
        st.text(f"已定位 m/z {center:.6f}{name}  ·  第 {selected+1} 列  ·  {peak.direction}  ·  "
                f"A {peak.mean_a:.6g}  ·  B {peak.mean_b:.6g}  ·  log₂FC {peak.log2fc:+.5g}  ·  "
                f"P {peak.p_value:.4g}  ·  FDR {peak.q_used:.4g}")
    with st.expander("导出火山图或质谱图"):
        option = st.radio("导出图片", ["群体特征谱", "火山图"], key=token+"_export_select", horizontal=True)
        chart, suffix = (volcano, "_volcano") if option == "火山图" else (linked, "_spectrum")
        _plotly_with_export(st, chart, token+suffix, render=False,
                            zoom_constrained=True, inline_export=True)
    st.markdown("##### 检验明细")
    only = st.checkbox("仅显示达到阈值的特征", value=False, key=key+"_only")
    show = ranked[ranked.significant] if only else ranked
    columns = ["mz", "direction", "log2fc", "p_value", "q_used", "mean_a", "mean_b", "feature_id"]
    if "annotation" in frame:
        columns.insert(1, "annotation")
    table_key = f"{plot_key}_table_{only}"
    labels = {"mz": ("m/z", "%.6f"), "log2fc": ("log₂FC", "%.5g"),
              "p_value": ("P 值", "%.5g"), "q_used": ("FDR", "%.5g"),
              "mean_a": ("A 均值", "%.6g"), "mean_b": ("B 均值", "%.6g")}
    config = {k: st.column_config.NumberColumn(label, format=fmt) for k, (label, fmt) in labels.items()}
    config.update({"annotation": "已有注释", "direction": "判定", "feature_id": "特征 ID"})
    st.dataframe(show[columns].reset_index(drop=True), column_config=config, width="stretch",
                 key=table_key, height=280, hide_index=True, selection_mode="single-row",
                 on_select=partial(_on_row, st.session_state, table_key, focus_key,
                                   tuple(show.feature_index.astype(int))))
    st.caption("表按校正后的 FDR 排序。log₂FC 为 log₂(A 均值 / B 均值)。仅一侧为零时，用该组对最小正均值的一半"
               "替换零值计算倍数。双零设为 0。检验仍使用原始观测值，不加入伪计数。")
    def csv(rows):
        return _csv(export_table(rows, method, unit, norm, col, alpha, cutoff))
    one, all_pairs = st.columns(2)
    one.download_button("下载当前组对统计 CSV", data=partial(csv, ranked), mime="text/csv",
                        file_name=f"population_{left+1}_vs_{right+1}.csv", on_click="ignore",
                        key=token+"_current_csv", width="stretch")
    all_pairs.download_button("下载全部组对统计 CSV", data=partial(csv, all_rows), mime="text/csv",
                              file_name="population_pairwise.csv", on_click="ignore",
                              key=key+"_all_csv", width="stretch")

