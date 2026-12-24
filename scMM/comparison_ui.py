"""Read-only comparison of clicked spectra or saved populations.

The source AnnData never carries UI state. Positions are scoped to the current
object and row order. Only single-cell inspection needs the original RAW files.
"""
from __future__ import annotations

from collections import OrderedDict
import weakref

import numpy as np
import pandas as pd

_MAX_APEX = 24
_MODES = {"叠加": "overlay", "镜像": "mirror", "差谱": "difference", "分行": "stack"}


def comparison_state(st, data):
    key = "_scmm_spectrum_comparison"
    state = st.session_state.get(key)
    if (state is None or state["ref"]() is not data or
            not state["index"].equals(data.obs_names)):
        state = dict(ref=weakref.ref(data), index=data.obs_names.copy(deep=True),
                     cache=OrderedDict(), saved=[], groups={}, number=1, directory="")
        st.session_state[key] = state
    return state


def load_apex(state, data, position, directory="", refresh=False):
    from scMM.file.cell_spectrum import read_cell_spectrum
    row = data.obs.iloc[position]
    identity = (position, str(row.get("source_file")), str(row.get("frame_id")), str(row.get("rt")),
                str(directory), str(data.uns.get("processing", {}).get("ppm_tol")))
    cache = state["cache"]
    if refresh:
        cache.pop(identity, None)
    if identity not in cache:
        cache[identity] = read_cell_spectrum(data, int(position), raw_dir=directory or None)
        if len(cache) > _MAX_APEX:
            cache.popitem(last=False)
    cache.move_to_end(identity)
    return cache[identity]


def _group_name(number):
    return "群 " + (chr(64 + number) if number <= 26 else str(number))


def save_selection(state, indices, name):
    name = name.strip() or _group_name(state["number"])
    if name in state["groups"]:
        raise ValueError("已存在同名细胞群，请换一个名称。")
    if not len(indices):
        raise ValueError("请先圈选细胞。")
    if name[0] in "=+-@" or not name.isprintable():
        raise ValueError("请使用可打印的群名，开头请用中文、字母或数字。")
    rows = np.unique(indices).astype(np.int64)
    if any(np.array_equal(rows, other) for other in state["groups"].values()):
        raise ValueError("这批细胞已保存为群，请先调整选区。")
    state["groups"][name] = rows
    state["number"] += 1
    while _group_name(state["number"]) in state["groups"]:
        state["number"] += 1
    return name


def _cell_names(data, rows):
    ids = [str(data.obs_names[i]) for i in rows]
    return ids if len(set(ids)) == len(ids) else [f"{s} · 行 {i+1}" for i, s in zip(rows, ids)]


def _selection_bar(st, state, data, indices, key, allow_groups):
    n = len(indices)
    if not n:
        return
    action = None
    if allow_groups:
        add, group_label, store = st.columns([1.25, 1.25, 1.05], vertical_alignment="bottom")
        no = state["number"]
        label = group_label.text_input("细胞群名称", placeholder=_group_name(no), max_chars=32,
                                       key=f"{key}_group_name_{no}")
        if store.button("将选区存为群", key=key+"_save_group", width="stretch"):
            try:
                save_selection(state, indices, label)
                action = "group"
            except ValueError as exc:
                st.warning(str(exc))
    else:
        add = st
    if n <= _MAX_APEX:
        if add.button("加入单细胞对比", key=key+"_save_cells", width="stretch",
                      help="保留当前细胞，可换图或更换坐标后继续添加。"):
            combined = list(dict.fromkeys([*state["saved"], *map(int, indices)]))
            if len(combined) <= _MAX_APEX:
                state["saved"] = combined
                action = "cell"
            else:
                st.warning(f"单细胞原谱同时支持 {_MAX_APEX} 个细胞。可移除之前添加的细胞或改为群体对比。")
    else:
        add.caption(f"已选 {n:,} 个细胞，建议存为群。")
    return action


def _remove_items(st, state, data, key):
    saved, groups = state["saved"], state["groups"]
    if not saved and not groups:
        return
    with st.expander(f"已保留 {len(saved)} 个单细胞 · {len(groups)} 个细胞群　|　管理与移除"):
        st.caption("保存在本次会话中。清除图上选择不会删除已存的细胞或群，重新加载数据会重置对比。")
        options = [("cell", i) for i in saved] + [("group", name) for name in groups]
        labels = [f"单细胞 · {s}" for s in _cell_names(data, saved)] + [
            f"{name} · {len(rows):,} 个细胞" for name, rows in groups.items()]
        remove = st.multiselect("移除对象", range(len(options)), format_func=labels.__getitem__,
                                key=key+"_remove_items_"+str(state["number"])+"_"+str(len(saved)))
        left, right = st.columns(2)
        if left.button("移除选中对象", disabled=not remove, key=key+"_remove"):
            for i in remove:
                kind, value = options[i]
                if kind == "cell":
                    saved.remove(value)
                else:
                    del groups[value]
            state["number"] += 1
            import streamlit
            streamlit.rerun(scope="fragment")
        if right.button("清空已保留的对比", key=key+"_reset"):
            saved.clear()
            groups.clear()
            state["number"] += 1
            import streamlit
            streamlit.rerun(scope="fragment")


def comparison_panel(st, data, selected, key, *, multi=False, allow_groups=True):
    """Only selection management lives on the plot page. The analysis is a dialog."""
    import streamlit
    key = f"{key}_compare_{id(data)}"
    state = comparison_state(st, data)
    single = int(selected[0]) if len(selected) == 1 and not multi else None
    last = state.setdefault("last_picks", {})
    preview = single is not None and last.get(key) != single
    last[key] = single
    live = list(map(int, selected)) if multi and 2 <= len(selected) <= _MAX_APEX else []
    if not len(selected) and not state["saved"] and not state["groups"]:
        return
    if multi and len(selected) > _MAX_APEX:
        st.info(f"单细胞原谱最多对比 {_MAX_APEX} 个细胞。可将当前选择存为群，比较全部选中细胞的矩阵特征。")
    action = _selection_bar(st, state, data, selected, key, allow_groups)
    groups, saved = state["groups"], state["saved"]
    options = {}
    if live:
        options["图上多选"] = live
    if len(saved) >= 2 and saved != live:
        options["保留的单细胞"] = saved.copy()
    if len(groups) >= 2 and allow_groups:
        options["细胞群"] = None
    if single is not None and st.button("查看单细胞质谱", key=key+"_preview"):
        preview = True
    if len(groups) == 1 and allow_groups:
        label = next(iter(groups))
        st.caption(f"已保留 {label}（{len(groups[label]):,} 个细胞）。再圈一群并保存，即可比较。")
    if len(saved) == 1 and not live:
        st.caption(f"已保留 {data.obs_names[saved[0]]}。点选另一个细胞，再次加入即可比较。")
    choice = None
    if options:
        preferred = "细胞群" if action == "group" else "保留的单细胞" if action == "cell" else None
        if action == "cell" and saved == live:
            preferred = "图上多选"
        if len(options) > 1:
            if preferred in options or st.session_state.get(key+"_scope") not in options:
                st.session_state[key+"_scope"] = preferred if preferred in options else next(iter(options))
            choice = st.radio("比较对象", list(options), horizontal=True, key=key+"_scope")
        else:
            choice = next(iter(options))
        opened = st.button("打开对比窗口", key=key+"_open", type="primary",
                           help="关闭窗口后可继续圈选、保存更多群，或重新打开对比。")
        if not opened and preferred not in options:
            choice = None
    _remove_items(st, state, data, key)
    if not choice and not preview:
        return
    title = ("单细胞质谱" if not choice else
             "细胞群特征谱对比" if options[choice] is None else "单细胞原谱对比")

    @streamlit.dialog(title, width="large")
    def inspect():
        try:
            if not choice:
                from scMM.cell_view import spectrum_panel
                spectrum_panel(st, data, single, key+"_single")
            elif options[choice] is None:
                _group_view(st, data, groups.copy(), key+"_pop")
            else:
                _apex_view(st, data, options[choice], state, key+"_raw")
        except ValueError as exc:
            st.warning(str(exc))
    inspect()


def _apex_view(st, data, rows, state, key):
    from scMM.file.compare_spectra import align_spectra
    from scMM.file.cell_spectrum import SpectrumUnavailable
    st.caption(f"{len(rows)} 个细胞 · RAW 峰顶单帧 MS1 · 依次点选添加，再点取消。")
    with st.expander("原始文件与峰匹配"):
        folder = st.text_input("对比用 RAW 目录（留空使用原路径）", value=state["directory"],
                               key=key+"_folder").strip()
        default = float(data.uns.get("processing", {}).get("ppm_tol", 10.0))
        ppm = st.number_input("峰匹配容差（ppm）", min_value=0.001, value=max(default, 0.001),
                              step=1.0, format="%.3f", key=key+"_ppm")
        refresh = st.button("重读所选 RAW", key=key+"_refresh")
        st.caption("每列每个细胞最多一个峰。列内最大与最小 m/z 之差相对最小值不得超过容差，缺峰强度按 0。"
                   "实际峰位用于绘谱，差值按对齐列计算。这里的容差只控制跨谱匹配。")
    specs = []
    for i in rows:
        try:
            specs.append(load_apex(state, data, i, folder, refresh))
        except SpectrumUnavailable as exc:
            st.warning(f"{data.obs_names[i]} · {exc} 可指定 RAW 目录重试，或将选区存为群比较矩阵特征。")
            return
    can_subtract = all(s.corrected is not None for s in specs)
    a, b = st.columns(2)
    subtract = a.checkbox("所有细胞扣除局部背景", disabled=not can_subtract,
                          key=f"{key}_subtract_{int(can_subtract)}") and can_subtract
    norm = b.checkbox("每张谱按总强度归一化", key=key+"_norm")
    if not can_subtract:
        st.caption("部分细胞缺少可靠背景，已统一显示原谱。")
    mz, values, observed = align_spectra(specs, ppm=float(ppm), subtract=subtract)
    values = np.asarray(values, dtype=float)
    if norm:
        total = values.sum(axis=1, keepdims=True)
        if (values < 0).any():
            raise ValueError("质谱包含负强度，无法进行总强度归一化。")
        values = np.divide(values, total, out=np.zeros_like(values), where=total>0) * 1e6
        if not (total > 0).all():
            st.caption("存在总强度为零的谱，归一化后仍为零。")
    names = _cell_names(data, rows)
    counts = np.isfinite(observed).sum(axis=0)
    st.caption(f"共 {len(mz):,} 个对齐峰位 · 全部细胞共有 {np.sum(counts == len(rows)):,} 个 · "
               f"仅一个细胞有峰 {np.sum(counts == 1):,} 个。峰位匹配按原谱统计。")
    with st.expander("查看来源、扫描与背景"):
        st.dataframe(pd.DataFrame([{"细胞": name, "RAW": s.source_file, "MS1 扫描": s.scan,
            "RT (s)": s.rt, "背景容差 (ppm)": s.ppm, "背景扫描": ", ".join(map(str, s.background_scans)),
            "背景说明": s.background_note} for name,s in zip(names,specs)]), hide_index=True, width="stretch")
    _display(st, key, data, mz, values, names, observed=observed, detection=None, norm=norm,
             description="扣背景后" if subtract else "原谱", features=None)


def membership(data, names, groups):
    pieces = []
    for name, rows in zip(names, groups):
        frame = pd.DataFrame({"群": name, "矩阵行号": rows + 1, "细胞 ID": data.obs_names.take(rows)})
        for col in ("source_file", "frame_id", "rt"):
            if col in data.obs:
                frame[col] = data.obs[col].to_numpy()[rows]
        pieces.append(frame)
    return pd.concat(pieces, ignore_index=True)


def _group_view(st, data, groups, key):
    from scMM.group_comparison import summarize_groups
    names = list(groups)
    if len(names) > 8:
        names = st.multiselect("同时显示的群（最多 8 个）", names, default=names[:8],
                               max_selections=8, key=key+"_visible")
        if len(names) < 2:
            st.caption("请至少选择两个群。")
            return
    raw = "raw" in data.layers
    a, b, c = st.columns([1.15, 1.1, 1.1], vertical_alignment="center")
    inference = a.toggle("显著性检验与火山图", value=True, key=key+"_test_view",
                         help="关闭后可查看所有群的均值、中位数、检出率和差异。")
    norm = b.checkbox("按细胞总强度归一化", key=key+"_norm")
    active = c.checkbox("仅保留通过筛选的细胞", key=key+"_active")
    if not inference:
        stat = st.radio("汇总方式", ["均值", "中位数"], key=key+"_stat", horizontal=True)
        st.caption("检出率为原始特征强度大于 0 的细胞比例。")
    rows = [groups[n] for n in names]
    union, counts = np.unique(np.concatenate(rows), return_counts=True)
    overlap = union[counts > 1]
    if len(overlap):
        drop = st.checkbox(f"排除同时属于多个群的 {len(overlap):,} 个细胞", key=key+"_exclusive")
        if drop:
            rows = [np.setdiff1d(r, overlap) for r in rows]
        else:
            st.caption("选区有重叠，共有细胞在所选各群中各计一次。")
    if inference:
        from scMM.group_comparison import _selected_rows
        used = _selected_rows(data, rows, data.n_obs, active)
    else:
        mz, values, detection, used = summarize_groups(data, rows, statistic="mean" if stat=="均值" else "median",
                                                      normalize=norm, active_only=active)
    source = "layers[raw]" if raw else "X"
    st.caption(f"H5AD {source}　|　" + "　·　".join(f"{n}  {len(g):,} 个细胞" for n,g in zip(names,used)))
    if norm:
        st.caption("每个细胞的全部特征总强度先归一至 100 万。零强度细胞保持全零并计入分母。")
    if inference:
        from scMM.population_ui import population_panel
        population_panel(st, data, used, names, key+"_significance", norm)
    else:
        _display(st, key, data, mz, values, names, observed=None, detection=detection, norm=norm,
                 description=stat, features=data.var_names.to_numpy())
    st.download_button("下载群成员 CSV", data=lambda: _csv(membership(data, names, used)),
                       file_name="group_members.csv", mime="text/csv", key=key+"_members", on_click="ignore")

def _csv(frame):
    # Protect imported cell and feature names when the file is opened in Excel.
    def safe(s):
        return "'" + s if isinstance(s, str) and s.lstrip().startswith(("=", "+", "-", "@")) else s
    out = frame.copy(deep=False)
    out.columns = [safe(str(c)) for c in frame.columns]
    for c in out.select_dtypes(include=["object", "string"]):
        out[c] = out[c].map(safe)
    return out.to_csv(index=False).encode("utf-8-sig")


def difference_table(mz, values, names, pair, *, observed=None, detection=None, features=None):
    """Rank all matched positions. A ratio is undefined for B=0, including 0/0."""
    a, b = pair
    va, vb = values[a], values[b]
    delta = va - vb
    ratio = np.divide(va, vb, out=np.full(delta.shape, np.nan), where=vb > 0)
    out = {"m/z": mz, "A − B": delta, "A 强度": va, "B 强度": vb, "A / B": ratio}
    if detection is not None:
        out["检出率差 (百分点)"] = (detection[a] - detection[b]) * 100
        out["A 检出率 (%)"] = detection[a] * 100
        out["B 检出率 (%)"] = detection[b] * 100
    if features is not None:
        out["特征 ID"] = features
    if observed is not None:
        out["A 实测 m/z"], out["B 实测 m/z"] = observed[a], observed[b]
    for i, name in enumerate(names):
        tag = "A" if i == a else "B" if i == b else str(i+1)
        out[f"{tag} · {name} · 强度"] = values[i]
        if detection is not None:
            out[f"{tag} · {name} · 检出率 (%)"] = detection[i] * 100
        if observed is not None:
            out[f"{tag} · {name} · 实测 m/z"] = observed[i]
    return pd.DataFrame(out).iloc[np.argsort(-np.abs(delta), kind="stable")].reset_index(drop=True)


def peak_order(delta, signal_a, signal_b, score, subset):
    da, db = signal_a > 0, signal_b > 0
    keep = {"全部": np.ones(len(delta), dtype=bool), "A 较高": delta > 0, "B 较高": delta < 0,
            "仅 A 检出": da & ~db, "仅 B 检出": db & ~da, "共同检出": da & db}[subset]
    positions = np.flatnonzero(keep)
    return positions[np.argsort(-np.abs(score[positions]), kind="stable")]


def aligned_annotations(data, mz, observed):
    """Reject even a unique assignment of the mean mass if any measured ion disagrees."""
    from scMM.annotation_labels import peak_annotations
    labels = peak_annotations(data, mz)
    if not any(labels):
        return labels
    for row in observed:
        assigned = peak_annotations(data, row)
        for i in np.flatnonzero(np.isfinite(row)):
            if labels[i] and labels[i] != assigned[i]:
                labels[i] = ""
    return labels


def _display(st, key, data, mz, values, names, *, observed, detection, norm, description, features):
    from scMM.plot.spectrum_comparison import comparison_figure
    if not len(mz):
        st.info("没有可比较的峰。")
        return
    from scMM.webapp import _plotly_with_export
    from scMM.annotation_labels import feature_annotations
    annotations = feature_annotations(data) if observed is None else aligned_annotations(data, mz, observed)
    c1, c2, c3 = st.columns([1.65, 1, 1])
    mode = c1.radio("谱图显示", list(_MODES), horizontal=True, key=key+"_mode")
    # Reset A/B safely when removing a spectrum or deleting a saved group.
    token = str(len(names))
    a = c2.selectbox("A · 比较", range(len(names)), format_func=names.__getitem__, key=key+"_a"+token)
    b = c3.selectbox("B · 参照", [i for i in range(len(names)) if i != a],
                     format_func=names.__getitem__, key=f"{key}_b_{a}_{token}")
    if a == b or max(a, b) >= len(names):
        st.info("请重新选择两个不同的比较对象。")
        return
    pair = (a, b)
    delta = values[a] - values[b]

    unit = "每百万" if norm else "强度"
    relative = st.checkbox("相对强度 (%)", value=True, key=key+"_relative",
                           help="仅调整纵轴。所有谱共用同一尺度，表格和 CSV 仍保留原强度。")
    if any(annotations) and observed is not None:
        st.caption("峰名来自已注释特征与对齐 m/z 的唯一质量匹配，仅供参考。")
    st.caption(f"{description} · {unit}　|　A 较高 {np.sum(delta>0):,}　·　B 较高 {np.sum(delta<0):,}　·　相等 {np.sum(delta==0):,}。"
               "差谱向上为 A 较高，向下为 B 较高。")
    view_col, rank_col, focus_col = st.columns([1, 1, 2])
    subset = view_col.selectbox("查看峰", ["全部", "A 较高", "B 较高", "仅 A 检出", "仅 B 检出", "共同检出"],
                                key=key+"_subset")
    field = rank_col.selectbox("差异排序", ["强度差", "检出率差"] if detection is not None else ["强度差"],
                               key=key+"_rank")
    detected = detection if detection is not None else values
    ranking = detection[a]-detection[b] if field == "检出率差" else delta
    rank = peak_order(delta, detected[a], detected[b], ranking, subset)
    nonzero = rank[ranking[rank] != 0]
    # String values keep the widget safe even when the peak list changes.
    def focus_label(i):
        gap = (f"检出率差 {ranking[i]*100:+.4g} 个百分点" if field == "检出率差"
               else f"A − B {delta[i]:+.5g}")
        name = f" · {annotations[i]}" if annotations[i] else ""
        return f"{mz[i]:.6f}{name}　·　{gap}　·　#{i+1}"
    candidates = {focus_label(i): i for i in nonzero[:30]}
    candidates.update((focus_label(i), i) for i in rank if annotations[i])
    focus = focus_col.selectbox("聚焦差异峰", ["全谱", *candidates],
                         key=key+"_focus", help="列出差异最大的前 30 个峰和全部有注释的峰。选择后放大到该峰前后各 1 Da。")
    view = None
    if focus in candidates:
        center = float(mz[candidates[focus]])
        view = (center-1, center+1)
    fig = comparison_figure(mz, values, names, mode=_MODES[mode], pair=pair,
                            observed_mz=observed, ylabel=unit, x_range=view,
                            relative=relative, annotations=annotations, label_width=1000)
    if view is not None:
        from scMM.plot.population_volcano import highlight_peak
        highlight_peak(fig, center, annotation=annotations[candidates[focus]])
    st.plotly_chart(fig, theme=None, width="stretch", key=key+"_plot",
                    config={"scrollZoom": True, "displaylogo": False,
                            "toImageButtonOptions": {"filename": "spectrum_comparison", "scale": 2}})
    _plotly_with_export(st, fig, "compare_"+key, render=False, zoom_constrained=True, inline_export=True)
    table = difference_table(mz, values, names, pair, observed=observed, detection=detection, features=features)
    individual = observed is not None
    count = 7 if individual else 9
    if any(annotations):
        table.insert(1, "注释", np.asarray(annotations)[np.argsort(-np.abs(delta), kind="stable")])
        count += 1
    st.markdown("##### 差异明细")
    st.caption(f"符合条件 {len(rank):,} / {len(mz):,}。按{field}绝对值降序，B 为零时不计算倍数。"
               "筛选用于明细和聚焦列表，图和 CSV 保留全谱。"
               + (" 检出按当前强度大于 0 判定，未匹配 m/z 留空。" if individual else " 差异为描述性汇总，未做显著性检验。"))
    # Invert the default absolute-difference ranking to map a filtered list to table rows.
    original_order = np.argsort(-np.abs(delta), kind="stable")
    extras = [c for c in table.columns[count:] if not c.startswith(("A · ", "B · "))]
    display = table.loc[np.argsort(original_order)[rank], [*table.columns[:count], *extras]]
    config = {c:st.column_config.NumberColumn(format="%.6f" if "m/z" in c else "%.6g")
              for c in display if c not in ("特征 ID", "注释")}
    st.dataframe(display, column_config=config, hide_index=True, height=287, width="stretch")
    prefix = "cell" if individual else "group"
    fn = f"{prefix}_comparison_{description}_{'per_million' if norm else 'intensity'}.csv"
    st.download_button("下载全部差异 CSV", data=lambda: _csv(table), file_name=fn,
                       mime="text/csv", key=key+"_csv", on_click="ignore")

