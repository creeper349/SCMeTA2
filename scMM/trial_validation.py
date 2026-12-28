"""Evaluate one fixed trial method on independently acquired files."""

from copy import deepcopy
from pathlib import Path

import pandas as pd

from .file.acquisition import read_acquisition_settings, resolve_ms_files
from .i18n import tr
from .processing_graph import execution_order
from .trial_compare import validate
from .trial_metrics import thresholds, validation_summary


def validation_graph(graph, training):
    """Rebind active frame sources only when they use the same set of training files."""
    method = deepcopy(graph)
    training = {Path(p).resolve() for p in training}
    sources = {}
    for node, _ in execution_order(graph):
        if node["kind"] == "frames":
            files = node["parameters"].get("files")
            sources[node["id"]] = training if files is None else training.intersection(Path(p).resolve() for p in files)
    if len({frozenset(paths) for paths in sources.values()}) > 1:
        raise ValueError(tr("不同的有效质谱帧节点使用了不同文件子集。逐文件验证需要各节点使用相同来源。请先复制流程，在副本中统一来源后重新试算。"))
    remapped = []
    for node in method["nodes"]:
        if node["id"] in sources and node["parameters"].get("files") is not None:
            node["parameters"]["files"] = None
            remapped.append(node["id"])
    return method, remapped


def _selection(st, draft, key):
    from .file.dialogs import choose_data_paths
    from .trial_ui import _paths

    prefs = draft.setdefault("validation_inputs", {})
    text_key, files_key = key + "_paths", key + "_files"
    state = st.session_state
    if text_key not in state:
        state[text_key] = prefs.get("paths", "")
    if st.button("添加验证文件或文件夹", icon=":material/folder_open:", key=key + "_choose"):
        try:
            if picked := choose_data_paths():
                state[text_key] = "\n".join(dict.fromkeys(_paths(state[text_key]) + picked))
        except Exception as error:
            st.error(str(error))
    left, right = st.columns(2)
    prefs["paths"] = left.text_area("其他验证来源（每行一个文件或文件夹）", height=75, key=text_key)
    extra = resolve_ms_files(_paths(prefs["paths"]))
    used = {Path(p).resolve() for p in draft.current["paths"]}
    available = [str(p) for p in resolve_ms_files([*draft.get("choices", []), *extra]) if p not in used]
    if used.intersection(extra):
        left.caption("已自动排除参与试算的文件。")
    elif prefs["paths"].strip() and not extra:
        left.warning("请检查路径，支持 RAW、mzML 和 mzXML 文件。")
    if files_key not in state or available != prefs.get("available") or extra != prefs.get("extra"):
        newly_added = set(extra).difference(prefs.get("extra", []))
        state[files_key] = [p for p in available if p in prefs.get("selected", []) or Path(p) in newly_added]
    selected = right.multiselect("独立验证文件", available, key=files_key)
    prefs.update(selected=selected, available=available, extra=extra)
    if not selected:
        right.caption("可选用试算来源中尚未参与调参的文件，也可在左侧添加新文件。")
        return [], {}
    right.caption("同一样本的重复采集请填写相同的独立样本名。留空时每个文件单独计算。")
    group_key = key + "_groups"
    if prefs.get("group_files") != selected or group_key not in state:
        prefs["group_files"] = selected
        prefs["seed"] = [prefs.get("groups", {}).get(p, "") for p in selected]
        state.pop(group_key, None)
    group_table = st.data_editor(
        pd.DataFrame({"来源文件": selected, "独立样本": prefs["seed"]}),
        disabled=["来源文件"], hide_index=True, key=group_key,
        width="stretch", height=min(240, 40 + 35 * len(selected)),
    )
    groups = {p: str(g).strip() for p, g in zip(selected, group_table["独立样本"].fillna(""))}
    prefs.setdefault("groups", {}).update(groups)
    return selected, {p: g or p for p, g in groups.items()}


def _validate(snapshot, method, selected, ions, ppm, marks, sparse_limit, progress):
    signs = {ion.get("polarity") for ion in ions}
    invalid = [item["file"] for item in read_acquisition_settings(selected)["files"]
               if item.get("polarity") in ("+", "-") and signs.intersection({"+", "-"})
               and item["polarity"] not in signs]
    paths = [path for path in selected if path not in invalid]
    detail, skipped = validate(snapshot, method, paths, ions, ppm, marks, sparse_limit, progress)
    skipped.extend(Path(p).name + " · " + tr("文件极性与对照库不一致") for p in invalid)
    return detail, skipped


def _report(st, detail, skipped, groups, method, key):
    from .trial_ui import _table

    for message in skipped:
        st.warning(message)
    if detail.empty:
        return
    stats = validation_summary(detail, groups)
    rate = "—" if not stats["files"] else f"{stats['fdr']:.2%}"
    ci = "—" if pd.isna(stats["low"]) else f"{stats['low']:.1%} – {stats['high']:.1%}"
    a, b, c, d = st.columns(4)
    a.metric("验证集对照 FDR 估计", rate)
    b.metric("95% 置信区间", ci)
    c.metric("纳入文件", f"{stats['files']} / {len(detail) + len(skipped)}")
    d.metric("独立样本数", stats["groups"])
    st.caption(tr("按文件等权计算对照集 FDP 均值。缺少任一类可评价对照的文件有 {0} 个，已排除。两类对照齐全但均未检出的文件有 {1} 个，按 0 计。").format(
        stats["excluded"], stats["no_discoveries"]))
    st.caption("有至少 5 个独立样本时按样本重采样 2,000 次，给出 95% 置信区间。估计范围限于所选对照。")
    table = detail.drop(columns="_count_hist", errors="ignore").copy()
    table.insert(1, "unit", table.file.map(groups))
    table["included"] = (table.bg_total > 0) & (table.cell_total > 0)
    table["validation_fdp"] = (table.bg_hits / table.discoveries.clip(lower=1)).where(table.included)
    cols = ["file", "unit", "included", "cells", "features", "median", "cell_hits", "cell_total",
            "bg_hits", "bg_total", "bg_rate", "cell_rate", "coverage", "validation_fdp"]
    display = table[cols].rename(columns={"file": "source", "unit": tr("独立样本"),
                                         "included": tr("纳入估计"), "validation_fdp": "ctrl_fdp"})
    st.dataframe(_table(display), hide_index=True, width="stretch", height=min(290, 40 + 35 * len(table)))
    table["snr"], table["max_zero"], table["min_score"] = thresholds(method)
    table["validation_fdr"], table["ci_low"], table["ci_high"] = stats["fdr"], stats["low"], stats["high"]
    st.download_button("下载独立验证结果", table.to_csv(index=False).encode("utf-8-sig"),
                       "SCMeTA_validation.csv", "text/csv", key=key + "_csv")


def validation_panel(st, draft, graph, terminal, key):
    from .webapp import _execute

    st.caption("按当前方案逐个处理独立文件的全部有效帧，保留流程参数和对照清单。验证过程不写入 H5AD。")
    try:
        method, remapped = validation_graph(graph, draft.current["paths"])
    except ValueError as exc:
        st.warning(str(exc))
        return
    if remapped:
        st.caption(tr("验证时，以下节点的文件来源将替换为当前验证文件。原流程保持不变。") + " " + ", ".join(remapped))
    try:
        selected, groups = _selection(st, draft, key)
    except OSError as error:
        st.error(str(error))
        return
    if not selected:
        return
    frozen = dict(paths=selected, graph=method, ions=draft.ions, ppm=draft.ppm,
                  marks={p: draft.get("marks", {}).get(p, {}) for p in selected},
                  sparse_limit=draft.get("sparse_limit", 3))
    if st.button("运行独立验证", type="primary", key=key + "_run"):
        snapshot, settings = deepcopy(draft.current), deepcopy(frozen)

        def finish(result):
            draft.validation = (settings, result)

        _execute(st, terminal, "独立验证", lambda progress: _validate(
            snapshot, settings["graph"], settings["paths"], settings["ions"], settings["ppm"],
            settings["marks"], settings["sparse_limit"], progress,
        ), on_success=finish, workflow=method, remember_inputs=False)
    if "validation" in draft:
        saved, result = draft.validation
        if saved == frozen:
            _report(st, *result, groups, method, key)
        else:
            st.caption("验证文件、处理参数或对照清单已改变。重新运行可更新验证结果。")
