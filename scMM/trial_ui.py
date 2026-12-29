"""Independent workflow draft and evaluation workspace for parameter optimization."""

import json
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .i18n import current_language, tr
from .processing_graph import execution_order, node_types, workflow_template
from .trial_metrics import control_signal, evaluate, thresholds
from .trial_compare import grid_values as _grid_values, method_for_row as _method_for_row
from .trial_ions import custom_ions as _custom_ions, ion_controls, ion_defaults
from .workflow_ui import (
    _load_config,
    _read_defaults,
    render_processing_workflow,
)

VIEWS = ("流程试算", "对照离子", "试算质控", "参数比较")
QC_VIEWS = ("质量评估", "TIC / EIC 与质谱图")
__all__ = ["Draft", "render_optimization", "_grid_values", "_method_for_row", "_custom_ions"]


class Draft(dict):
    """Session-owned copy of the graph, never a container for the production AnnData."""

    def __init__(self):
        super().__init__()
        self.__dict__ = self

    @property
    def result_is_stale(self):
        if "current" not in self:
            return False

        def settings(graph):
            nodes = {n["id"]: (n["kind"], n["parameters"]) for n in graph["nodes"]}
            return nodes, graph["connections"], graph.get("parameters")

        return (
            tuple(self.get("files", [])) != self.current["paths"]
            or self.get("pending_signatures") != self.current["signatures"]
            or self.get("pending_ranges") != self.current["ranges"]
            or self.workflow_assets != self.current["assets"]
            or settings(self.workflow_graph) != settings(self.current["graph"])
        )

    def replace_method(self, graph, automatic=None, assets=None):
        self.workflow_graph = deepcopy(graph)
        self.workflow_assets = dict(assets or {})
        self.workflow_auto_acquisition = deepcopy(automatic or {})
        self.workflow_generation = self.get("workflow_generation", 0) + 1
        self.workflow_revision = self.get("workflow_revision", 0) + 1
        self.pop("workflow_selected", None)
        self.pop("processing_acquisition_signature", None)


def _paths(text):
    return [s.strip().strip('"') for s in text.splitlines() if s.strip()]


def _copy_formal(state, draft):
    draft.replace_method(
        state.get("workflow_graph", workflow_template(modern=True)),
        state.get("workflow_auto_acquisition"),
        state.get("workflow_assets"),
    )
    draft.paths = state.get("formal_input_path", state.get("input_path", ""))
    if draft.paths.lower().endswith(".h5ad"):
        draft.paths = ""
    draft.pop("files", None)
    state.pop("trial_workflow_selected", None)
    state.pop("trial_paths", None)
    state.pop("trial_files", None)


def _load_h5ad_method(state, draft):
    from .processing_graph import resolve_node_settings
    from .webapp import _parameter

    graph = json.loads(state.data.uns["processing_workflow"])
    graph.pop("effective_node_parameters", None)
    restored, *_ = _load_config(json.dumps(graph).encode(), workflow_template())
    manual = {node["id"]: {} for node in restored["nodes"] if node["kind"] == "frames"}
    draft.replace_method(resolve_node_settings(restored, _read_defaults(_parameter)), manual)
    state.pop("trial_workflow_selected", None)


@lru_cache(maxsize=256)
def _extent(path, signature):
    from .file.trim import frame_extent

    return frame_extent(path)


def _range_controls(st, draft, paths, signatures):
    modes = ["全部帧", "前 5 分钟", "按帧序号", "按时间"]
    st.session_state.setdefault("trial_range_mode", draft.get("range_mode", modes[0]))
    method = st.radio(
        "试算范围",
        modes,
        key="trial_range_mode",
        horizontal=True,
    )
    draft.range_mode = method
    limits = {}
    saved = draft.setdefault("ranges", {})
    formal = st.session_state.get("formal_file_ranges", {})
    for path in paths:
        bounds = {"source_" + key: value for key, value in formal.get(path, {}).items()}
        if method != modes[0]:
            extent = _extent(path, signatures[path])
            by_frame = method == "按帧序号"
            name = "frame_range" if by_frame else "rt_range"
            low, high = (
                (0, extent["frames"] - 1) if by_frame else (extent["rt_min"] / 60, extent["rt_max"] / 60)
            )
            if method == "前 5 分钟":
                low = max(low, bounds.get("source_rt_range", (0,))[0] / 60)
                window = low, min(high, low + 5.0)
            elif high > low:
                key = (path, signatures[path], name)
                window = st.slider(
                    Path(path).name + (" · Frame" if by_frame else " · min"),
                    low,
                    high,
                    value=saved.get(key, (low, high)),
                    step=1 if by_frame else max((high - low) / 10000, 1.0e-6),
                    format="%d" if by_frame else "%.4f",
                    key=f"trial_window_{key}",
                )
                saved[key] = window
            else:
                window = low, high
            bounds[name] = list(window) if by_frame else [x * 60 for x in window]
        if bounds:
            limits[path] = bounds
    if paths and formal.keys() & set(paths):
        st.caption("试算仅使用选区与正式裁剪范围的交集。")
    return limits


def _setup(st, draft, terminal):
    from .file.dialogs import choose_data_paths
    from .file.trial import run_trial
    from .trim_ui import input_snapshot
    from .webapp import _acquisition_defaults, _execute, _parameter
    from .workflows import ProcessingConfig

    state = st.session_state
    controls = st.container(horizontal=True, vertical_alignment="center")
    if controls.button("选择文件夹或多个质谱文件", icon=":material/folder_open:", key="trial_pick"):
        try:
            if selected := choose_data_paths():
                state.trial_paths = "\n".join(selected)
                draft.pop("files", None)
                state.pop("trial_files", None)
        except Exception as error:
            st.error(str(error))
    if controls.button("从文件处理复制", key="trial_copy", help="用文件处理页当前的流程和输入替换试算草稿。"):
        _copy_formal(state, draft)
        st.rerun()
    if state.data is not None and state.data.uns.get("processing_workflow"):
        if controls.button("读取 H5AD 中的流程", key="trial_from_data"):
            try:
                _load_h5ad_method(state, draft)
            except (TypeError, ValueError, KeyError) as error:
                st.error(str(error))
            else:
                st.rerun()
    a, b = st.columns(2)
    state.setdefault("trial_paths", draft.paths)
    draft.paths = a.text_area("试算来源（每行一个文件或文件夹）", height=72, key="trial_paths")
    files, signatures = input_snapshot(_paths(draft.paths))
    choices = list(map(str, files))
    if draft.get("choices") != choices or "trial_files" not in state:
        prior = [p for p in draft.get("files", []) if p in choices]
        state.trial_files = prior if draft.get("choices") == choices and "files" in draft else prior or choices[:1]
        draft.choices = choices
    draft.files = b.multiselect(
        "参与试算的文件", choices, format_func=lambda f: Path(f).name, key="trial_files"
    )
    selected = draft.files
    selected_snapshot = [Path(p) for p in selected], {p: signatures[p] for p in selected}
    try:
        ranges = _range_controls(st, draft, selected, signatures)
        draft.pending_ranges = ranges
        draft.pending_signatures = selected_snapshot[1]
    except Exception as exc:
        draft.pending_ranges = None
        st.error(str(exc))
        return
    graph, assets = render_processing_workflow(
        st,
        choices,
        batch=len(choices) > 1,
        parameter=_parameter,
        acquisition_defaults=_acquisition_defaults,
        snapshot=selected_snapshot,
        draft=draft,
    )
    try:
        active = {n["id"]: n["kind"] for n, _ in execution_order(graph)}
    except ValueError:
        return
    node_id = draft.get("workflow_selected")
    method = _review_changes(
        st, graph, draft.workflow_auto_acquisition, draft.workflow_assets, "trial_method"
    )
    if draft.get("pair_pending"):
        guide, cancel = st.columns([4, 1], vertical_alignment="center")
        guide.caption("第一次试算 A 已保存。保持文件与范围相同，修改流程或参数后点击“完整试算”，即可查看第二次试算 B 的变化。")
        if cancel.button("退出本次比较", key="trial_pair_cancel"):
            draft.pop("pair_pending")
            st.rerun()
    run, partial, save = st.columns(3)
    blocked = not selected or bool(draft.get("workflow_plugin_error"))
    start = run.button("完整试算", type="primary", key="trial_run", width="stretch", disabled=blocked)
    stop = partial.button(
        "运行至选中节点", key="trial_partial", width="stretch", disabled=blocked or node_id not in active
    )
    if save.button(
        "应用草稿到文件处理",
        key="trial_apply_draft",
        width="stretch",
        help="复制完整流程和节点参数。正式输入、裁剪范围和输出路径保持不变。",
    ):
        _apply(state, *method)
        st.success("已更新文件处理页的流程。")
    if not selected:
        st.info("选择试算文件后即可运行，默认选中第一个文件。")
    if not (start or stop):
        return
    config = ProcessingConfig(
        selected.copy(), "", [], backend="native", file_ranges=ranges, parallel_workers=1
    )
    previous = draft.get("result")
    trial_graph = deepcopy(graph)
    snapshot = dict(
        graph=graph,
        assets=dict(draft.workflow_assets),
        automatic=deepcopy(draft.workflow_auto_acquisition),
        paths=tuple(selected),
        ranges=ranges,
        signatures=selected_snapshot[1],
    )
    target = node_id if stop else None

    def execute(progress):
        return run_trial(
            config, trial_graph, assets, stop_at=target, progress_callback=progress, previous=previous
        )

    def complete(result):
        draft.result = result
        draft.current = snapshot
        draft.version = draft.get("version", 0) + 1
        for name in ("comparison", "grid", "focus", "focus_a", "validation", "scan_inputs"):
            draft.pop(name, None)
        completed = any("intensity" in r for r in result["files"].values())
        draft.next_view = VIEWS[2]
        draft.next_qc = QC_VIEWS[0 if completed else 1]
        if completed and not stop and draft.pop("pair_pending", False):
            draft.next_view = VIEWS[3]
            draft.scan_mode = "完整流程 A/B"

    value = _execute(
        st, terminal, "流程试算", execute, on_success=complete, workflow=graph, remember_inputs=False
    )
    if value is not None:
        st.rerun()


def _apply(state, graph, automatic, assets):
    # Input and output widgets always belong to the production page.
    state.trial_undo = {
        k: state.get(k) for k in ("workflow_graph", "workflow_auto_acquisition", "workflow_assets")
    }
    state.workflow_graph = deepcopy(graph)
    state.workflow_auto_acquisition = deepcopy(automatic)
    state.workflow_assets = dict(assets)
    _reset_formal(state)


def _reset_formal(state):
    state.data_results_active = False
    state.pop("open_data_results", None)
    state.workflow_generation = state.get("workflow_generation", 0) + 1
    state.workflow_revision = state.get("workflow_revision", 0) + 1
    state.pop("processing_acquisition_signature", None)
    state.pop("workflow_selected", None)


def _review_changes(st, graph, automatic, assets, key):
    """Keep the original inputs and their calibration policy for deselected fields."""
    from .workflow_ui import ACQUISITION

    state = st.session_state
    original = state.get("workflow_graph")
    if not original:
        return graph, automatic, assets
    before = {n["id"]: n for n in original["nodes"]}
    after = {n["id"]: n for n in graph["nodes"]}
    if (
        original["connections"] != graph["connections"]
        or before.keys() != after.keys()
        or any(before[k]["kind"] != n["kind"] for k, n in after.items())
    ):
        st.caption("两份流程的节点或连线不同。应用时将同步完整流程与参数。")
        return graph, automatic, assets
    changes = _difference(original, graph)
    if not changes:
        return graph, automatic, assets
    with st.popover("核对要应用的节点参数", width="stretch"):
        rows = pd.DataFrame(changes).rename(columns={"A": tr("文件处理"), "B": tr("试算")})
        st.dataframe(_table(rows), hide_index=True, width="stretch", height=min(260, 40 + 35 * len(rows)))
        options = [f"{c['node']} · {c['field']}" for c in changes]
        kept = st.multiselect("以下参数保留文件处理页的原值", options, key=key + "_preserve")
    if not kept:
        return graph, automatic, assets
    graph, automatic = deepcopy(graph), deepcopy(automatic)
    nodes = {n["id"]: n for n in graph["nodes"]}
    for label, change in zip(options, changes):
        if label not in kept:
            continue
        node, name = change["node"], change["field"]
        old = before[node]["parameters"]
        if name in old:
            nodes[node]["parameters"][name] = deepcopy(old[name])
        else:
            nodes[node]["parameters"].pop(name, None)
        if name in ACQUISITION:
            previous = state.get("workflow_auto_acquisition", {}).get(node, dict.fromkeys(ACQUISITION))
            tracking = automatic.setdefault(node, dict.fromkeys(ACQUISITION))
            if name in previous:
                tracking[name] = previous[name]
            else:
                tracking.pop(name, None)
    return graph, automatic, assets


def _labels(items):
    return {col: tr(name) for col, name in items.items()}


def _marks(st, draft, path):
    marks = draft.setdefault("marks", {}).setdefault(path, {})
    cols = st.columns(3)
    for col, code, name in zip(
        cols, ("trusted", "weak", "background"), ("可信细胞帧号", "弱脉冲帧号", "背景区间（起始帧-终止帧）")
    ):
        old = ", ".join(
            "-".join(map(str, x)) if code == "background" else str(x) for x in marks.get(code, [])
        )
        text = col.text_input(
            name, old, key=f"trial_marks_{path}_{code}", help="使用从 0 开始的原始帧号，多项用逗号分隔。"
        )
        values = [s for s in re.split(r"[,，;；\s]+", text.strip()) if s]
        if code == "background":
            if any(not re.fullmatch(r"\d+-\d+", s) for s in values):
                raise ValueError(tr("背景区间示例：100-180, 400-520"))
            values = [tuple(map(int, v.split("-"))) for v in values]
            if any(start > stop for start, stop in values):
                raise ValueError(tr("区间终点需大于等于起点。"))
        else:
            values = list(map(int, values))
        marks[code] = values
    return marks


COLUMN_NAMES = {
    "cells": "提取细胞数",
    "windows": "候选窗口",
    "features": "保留特征数",
    "candidates": "候选特征数",
    "empty": "全零细胞",
    "sparse": "低检出细胞",
    "evidence": "证据等级",
    "sparse_rate": "低检出细胞比例",
    "empty_rate": "全零细胞比例",
    "coverage": "对照覆盖率",
    "unlabelled": "未标记特征",
    "confirmed_rate": "已确认目标召回率",
    "ctrl_fdp": "对照集 FDP",
    "precision": "精确率",
    "trusted_rate": "可信脉冲召回率",
    "weak_rate": "弱脉冲召回率",
    "blank_per_1000": "每千背景帧假事件数",
    "median": "特征数中位数",
    "cell_hits": "细胞特征检出数",
    "bg_hits": "背景命中",
    "bg_total": "可评估背景",
    "cell_total": "可评估细胞特征",
    "bg_rate": "背景误检率",
    "cell_rate": "细胞特征检出率",
    "snr": "Feature SNR",
    "min_score": "S 下限",
    "max_zero": "最大零值比例",
    "source": "来源文件",
    "setting": "方案",
    "role": "类型",
    "name": "离子名称",
    "target": "目标 m/z",
    "observed": "候选 m/z",
    "pulse_rate": "脉冲内检出率",
    "outside_rate": "脉冲外检出率",
    "pulse_fold": "内外均强度比",
    "pulse_enriched": "脉冲同步",
    "status": "匹配",
    "outcome": "筛选结果",
    "zero_fraction": "零值比例",
    "hits": "检出窗口数",
    "kept": "保留",
    "confirmed_hits": "检出细胞数",
    "frame": "原始帧号",
    "confirmed": "已确认",
    "count": "检出特征数",
    "min": "RT (min)",
    "mz": "m/z",
    "node": "节点",
    "field": "参数",
    "start": "起始帧",
    "end": "终止帧",
}
REASONS = {
    "no_hit": "未过 SNR 或无正峰",
    "zero": "超过零值上限",
    "score": "未过 S 下限",
    "unconfirmed": "仅在未确认事件检出",
    "detected": "已检出",
    "matched": "匹配",
    "absent": "无候选峰",
    "outside": "范围外",
    "no_signal": "无 EIC 信号",
    "reference": "参考离子",
    "polarity": "极性不符",
    "ambiguous": "两类重合",
    "duplicate": "重复匹配",
    "cell": "细胞特征",
    "background": "背景离子",
}


def _table(frame):
    out = frame.copy()
    for col in ("bg_rate", "cell_rate", "ctrl_fdp", "coverage", "confirmed_rate", "trusted_rate", "weak_rate", "sparse_rate", "empty_rate", "precision", "pulse_rate", "outside_rate"):
        if col in out:
            out[col] = out[col].map(lambda v: "—" if pd.isna(v) else f"{v:.2%}")
    for col in ("role", "status", "outcome"):
        if col in out:
            out[col] = out[col].map(lambda s: tr(REASONS[s]) if s in REASONS else s)
    return out.rename(columns=_labels(COLUMN_NAMES))


def _metric_strip(st, summary, limit=3):
    count, total = summary["bg_hits"], summary["bg_total"]
    rate = f"{count / total:.1%}" if total else "—"
    for slot, (title, value) in zip(
        st.columns(6),
        [
            ("提取细胞数", summary["cells"]),
            ("每细胞特征数中位数", f"{summary['median']:g}" if summary["cells"] else "—"),
            ("全零细胞", summary["empty"]),
            ("保留特征数", summary["features"]),
            ("背景离子误检率", rate),
            (
                "细胞特征检出数",
                f"{summary['cell_hits']} / {summary['cell_total']}" if summary["cell_total"] else "—",
            ),
        ],
    ):
        slot.metric(title, value)
    st.caption(
        tr("候选窗口 {0} · ≤{5} 个特征 {1} · 候选特征 {2} · 背景命中 {3}/{4}").format(
            summary["windows"], summary["sparse"], summary["candidates"], count, total, limit
        )
    )
    st.caption(
        "误检率按选定背景离子中最终在已确认细胞检出的个数 / 筛选前有候选峰及 EIC 信号的个数计算。同一实测峰只计一次，缺少可评估目标时显示 —。"
    )
    st.caption(tr("可评价对照 {0}/{1} · 对照集 FDP {2} · 未标记特征 {3}").format(
        summary["matched"], summary["eligible"],
        f"{summary['ctrl_fdp']:.1%} ({count}/{summary['discoveries']})" if summary["discoveries"] else "—",
        summary["unlabelled"]))
    if summary["trusted_total"] or summary["weak_total"] or summary["blank_frames"]:
        st.caption(
            tr("可信细胞命中 {0}/{1} · 弱脉冲命中 {2}/{3} · 背景区间 {4} 帧中检出 {5} 个事件").format(
                *(
                    summary[k]
                    for k in (
                        "trusted",
                        "trusted_total",
                        "weak",
                        "weak_total",
                        "blank_frames",
                        "blank_events",
                    )
                )
            )
        )


def _histograms(st, ev):
    import plotly.graph_objects as go

    from .webapp import _plotly_with_export

    features, cells = ev["features"], ev["cells"]
    counts = cells.loc[cells.confirmed, "count"].to_numpy()
    a, b = st.columns(2)
    for box, title, xlabel, ylabel, series, edges, key in [
        (
            a,
            "每细胞检出特征数分布",
            "Features per cell",
            "Cells",
            [("Confirmed cells", counts, "#167D86")],
            np.histogram_bin_edges(
                counts,
                bins=min(40, 1 + int(np.max(counts, initial=0))),
                range=(-0.5, float(np.max(counts, initial=0)) + 0.5),
            ),
            "trial_counts",
        ),
        (
            b,
            "特征增强分数 S 分布",
            "Cell enrichment score S",
            "Features",
            [
                ("Retained", features.S[features.kept], "#267CBA"),
                ("Excluded", features.S[~features.kept], "#DCA374"),
            ],
            np.linspace(-1, 1, 41),
            "trial_scores",
        ),
    ]:
        box.markdown("**" + tr(title) + "**")
        fig = go.Figure()
        bottom = np.zeros(len(edges) - 1, dtype=int)
        for label, values, color in series:
            hist, _ = np.histogram(values, bins=edges)
            fig.add_bar(
                x=(edges[:-1] + edges[1:]) * 0.5,
                y=hist,
                name=label,
                marker_color=color,
                base=bottom,
                width=0.92 * np.diff(edges),
                customdata=np.column_stack([edges[:-1], edges[1:]]),
                hovertemplate="%{customdata[0]:.3g} – %{customdata[1]:.3g}<br>%{y}<extra>%{fullData.name}</extra>",
            )
            bottom = bottom + hist
        fig.update_layout(
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            height=295,
            showlegend=len(series) > 1,
            legend=dict(orientation="h", y=1.04),
            margin=dict(l=12, t=30, b=8, r=14),
            barmode="overlay",
            meta={"scmm_export_title": xlabel},
        )
        _plotly_with_export(st, fig, key, container=box, height=295)


def _details(st, draft, ev, path):
    category = st.radio(
        "逐项复核", ["对照离子", "候选特征", "细胞窗口"], horizontal=True, key="trial_details"
    )
    if category == "对照离子":
        ions = ev["ions"]
        record = draft.result["files"][path]
        signal = control_signal(record, ions)
        df = ions.join(signal)
        st.caption("检出率按原始 EIC 中强度大于零的有效帧计算。脉冲外统计排除候选细胞窗口和噪声估计的排除区。")
        for box, role in zip(st.columns(2), ("cell", "background")):
            sub = df[df.role.eq(role)].copy()
            detected = sub.status.eq("matched") & sub.outcome.eq("detected")
            box.markdown(f"**{tr(REASONS[role])}**　{tr('已检出')} {detected.sum()} / {sub.status.eq('matched').sum()}")
            if role == "background" and "pulse_enriched" in sub:
                review = detected & sub.pulse_enriched.eq(True)
                if review.any():
                    box.warning(tr("{0} 个背景候选与细胞脉冲同步，请结合空白、加合峰或 MS/MS 复核。").format(review.sum()))
            sub["outcome"] = sub.outcome.where(sub.status.eq("matched"), sub.status)
            sub = pd.concat([sub[detected], sub[~detected & sub.status.eq("matched")],
                             sub[~sub.status.eq("matched")]])
            if "pulse_fold" in sub:
                sub["pulse_fold"] = sub.pulse_fold.map(lambda v: "—" if pd.isna(v) else f"{v:.3g}×")
            columns = ["name", "target", "outcome", *signal.columns, "observed", "ppm", "S",
                       "confirmed_hits", "zero_fraction", "evidence", "status"]
            with box:
                _detail_table(st, draft, sub[columns], path, role)
        st.caption("脉冲同步提示用于复核。脉冲内检出率至少为 5%，达到脉冲外的 3 倍，且采集前后两半均在脉冲内较高。该提示保留原始判定和定量。")
        return
    elif category == "候选特征":
        df = ev["features"]
    else:
        df = ev["cells"]
        low = tr("≤{0} 个特征").format(draft.sparse_limit)
        subset = st.radio(
            "细胞范围",
            ["全部", "全零细胞", low, "未通过参考 SNR"],
            key="trial_cell_subset",
            horizontal=True,
        )
        filters = {
            "全零细胞": df.confirmed & df["count"].eq(0),
            low: df.confirmed & df["count"].le(draft.sparse_limit),
            "未通过参考 SNR": ~df.confirmed,
        }
        if subset in filters:
            df = df[filters[subset]]
    _detail_table(st, draft, df, path, category)


def _detail_table(st, draft, df, path, category):
    if df.empty:
        st.info("当前筛选条件下没有记录。")
        return
    table = _table(df)
    a, b = st.columns([2.6, 1])
    a.caption("选中一行，可在 TIC / EIC 与质谱图中定位对应的帧或离子。")
    b.download_button(
        "导出明细",
        table.to_csv(index=False).encode("utf-8-sig"),
        f"SCMeTA_trial_{category}.csv",
        "text/csv",
        key=f"trial_detail_csv_{category}",
    )
    event = st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=290,
        on_select="rerun",
        selection_mode="single-row",
        key=f"trial_table_{draft.version}_{category}_{path}_{len(df)}",
    )
    if event.selection.rows and event.selection.rows[0] < len(df):
        row = df.iloc[event.selection.rows[0]]
        if st.button("在谱图中查看", key=f"trial_locate_{category}"):
            mz = row.get("observed", row.get("mz"))
            if pd.isna(mz):
                mz = row.get("target")
            draft.focus = (path, mz, row.get("frame"))
            draft.focus_a = False
            draft.next_view, draft.next_qc = VIEWS[2], QC_VIEWS[1]
            st.rerun()


def _evaluation(draft, path, record, settings):
    return evaluate(record, draft.ions, draft.ppm, settings, draft.get("marks", {}).get(path), sparse_limit=draft.get("sparse_limit", 3))


def _quality(st, draft, path, record):
    with st.popover("标记可信脉冲、弱脉冲和背景区间", width="stretch"):
        try:
            _marks(st, draft, path)
        except (ValueError, TypeError) as error:
            st.error(str(error))
            return
    settings = thresholds(draft.current["graph"])
    ev = _evaluation(draft, path, record, settings)
    _metric_strip(st, ev["summary"], draft.sparse_limit)
    _histograms(st, ev)
    _details(st, draft, ev, path)
    if len(draft.result["files"]) > 1:
        st.markdown("**" + tr("按文件统计") + "**")
        rows = [
            dict(source=Path(name).name, **_evaluation(draft, name, item, settings)["summary"])
            for name, item in draft.result["files"].items()
        ]
        st.dataframe(
            _table(pd.DataFrame(rows))[
                list(
                    _labels(
                        {
                            k: COLUMN_NAMES[k]
                            for k in (
                                "source",
                                "cells",
                                "features",
                                "empty",
                                "median",
                                "bg_hits",
                                "bg_total",
                                "bg_rate",
                                "cell_hits",
                                "cell_total",
                            )
                        }
                    ).values()
                )
            ],
            hide_index=True,
            width="stretch",
        )


def _pin(st, draft):
    baseline = draft.get("baseline")
    saved = bool(baseline and draft.get("baseline_manual") and baseline[1] is draft.result["files"])
    label = "本次已保存为 A" if saved else ("改用本次作为 A" if baseline else "保存第一次试算 A")
    if not st.button(label, key="trial_pin", disabled=saved, type="secondary" if baseline else "primary",
                     help="保存当前完整试算的流程、参数与提取结果，供下一次完整试算比较。"):
        return False
    snapshot = deepcopy(draft.current)
    snapshot["version"] = draft.version
    draft.baseline = (snapshot, draft.result["files"])
    draft.baseline_manual = True
    draft.focus_a = False
    draft.pop("pair_pending", None)
    st.success("第一次试算 A 已保存。")
    return True


def _difference(a, b):
    catalogs = [node_types(graph, language=current_language()) for graph in (a, b)]
    before = {n["id"]: n for n in a["nodes"]}
    after = {n["id"]: n for n in b["nodes"]}
    changes = []
    for key in dict.fromkeys([*before, *after]):
        old, new = before.get(key, {}), after.get(key, {})
        if old.get("kind") != new.get("kind"):
            kinds = [tr(catalog[n["kind"]][0]) if n else "—" for catalog, n in zip(catalogs, (old, new))]
            changes.append(dict(node=key, field=tr("节点类型"), A=kinds[0], B=kinds[1]))
            continue
        left, right = old.get("parameters", {}), new.get("parameters", {})
        for name in dict.fromkeys([*left, *right]):
            if left.get(name) != right.get(name):
                changes.append(dict(node=key, field=name, A=str(left.get(name)), B=str(right.get(name))))
    return changes


def _pair_changes(a, b):
    """Compare active settings, wiring and input lists independently of canvas layout."""
    from .processing_graph import reference_height_settings, resolve_node_settings
    from .workflow_ui import FIELDS

    names = {}
    graphs = []
    for snapshot in (a, b):
        nodes = []
        catalog = node_types(snapshot["graph"], language=current_language())
        for node, inputs in execution_order(resolve_node_settings(snapshot["graph"], {})):
            key = node["id"]
            names[key] = tr(catalog[node["kind"]][0]) + " · " + key
            params = dict(node["parameters"])
            if "reference_height" in params:
                mode, value, overrides = reference_height_settings(params["reference_height"])
                title = tr({"off": "关闭", "manual": "手动赋值", "quantile": "非零信号分位数", "noise": "仪器噪声倍数"}[mode])
                parts = [title]
                if value is not None:
                    parts.append(str(value))
                parts.extend(f"{mz} → {height}" for mz, height in sorted(overrides.items()))
                params["reference_height"] = " · ".join(parts)
            params["输入连接"] = ", ".join(f"{port} ← {src}" for port, src in sorted(inputs.items()))
            nodes.append(dict(node, parameters=params))
        graphs.append(dict(nodes=nodes, extensions=snapshot["graph"].get("extensions", {})))
    changes = _difference(*graphs)
    for key in names:
        first, second = (snap.get("assets", {}).get(key) for snap in (a, b))
        if first != second:
            before, after = (item[0] if item else "—" for item in (first, second))
            if before == after:
                after += " · " + tr("内容已更新")
            changes.append(dict(node=key, field="导入文件", A=before, B=after))
    labels = {"reference_height": "最低脉冲强度", "mass_expression": "m/z 组合运算式",
              "centroid_profile": "质心谱处理", "file_workers": "文件进程数", "files": "参与试算的文件"}
    for change in changes:
        change["node"] = names[change["node"]]
        field = change["field"]
        change["field"] = tr(FIELDS[field][0] if field in FIELDS else labels.get(field, field))
        for side in ("A", "B"):
            value = change[side]
            choices = FIELDS.get(field, ())
            if len(choices) > 3 and isinstance(choices[3], dict):
                value = choices[3].get(value, value)
            change[side] = tr({"None": "—", "True": "开启", "False": "关闭"}.get(value, value))
    return changes


def _pair_table(base, curr):
    from .plot.trial import COUNTS

    fields = ("cells", "features", "median", "empty", "sparse", "cell_rate", "bg_rate", "ctrl_fdp",
              "coverage", "confirmed_rate", "trusted_rate", "weak_rate", "blank_per_1000")
    rows = []
    for key in fields:
        a, b = base[key], curr[key]
        if pd.isna(a) and pd.isna(b):
            continue
        rate = key in COUNTS
        values = []
        for summary in (base, curr):
            value = summary[key]
            if pd.isna(value):
                values.append("—")
            elif rate:
                num, den = COUNTS[key]
                values.append(f"{value:.1%} ({summary[num]}/{summary[den]})")
            else:
                values.append(f"{value:g}")
        delta = "—"
        if pd.notna(a) and pd.notna(b):
            delta = tr("{0} 个百分点").format(f"{100*(b-a):+.1f}") if rate else f"{b-a:+g}"
        rows.append([tr(COLUMN_NAMES[key]), *values, delta])
    return pd.DataFrame(rows, columns=[tr("指标"), "A", "B", "B − A"])


def _compare(st, draft, path):
    from .trial_comparison_ui import _metrics, _show_changes

    st.caption("适合比较不同提取流程，例如先找细胞与先叠加质谱。两次试算使用同一组文件、裁剪范围和对照离子。")
    if "baseline" not in draft:
        st.markdown("**" + tr("① 保存当前试算 A　→　② 修改流程或参数　→　③ 完整试算 B 并查看差异") + "**")
        if _pin(st, draft):
            st.rerun()
        return

    a, files = draft.baseline
    current = draft.current
    controls = st.container(horizontal=True, vertical_alignment="center")
    if controls.button("调整参数并试算 B", key="trial_pair_edit", type="primary"):
        draft.pair_pending = True
        draft.next_view = VIEWS[0]
        st.rerun()
    if _pin(controls, draft):
        st.rerun()
    if controls.button("释放 A", key="trial_pair_release", help="释放第一次试算的缓存，保留当前结果和流程草稿。"):
        for key in ("baseline", "baseline_manual", "pair_pending", "focus_a"):
            draft.pop(key, None)
        st.rerun()

    if path not in files or any(a.get(k) != current.get(k) for k in ("paths", "ranges", "signatures")):
        st.warning("两次试算的文件或区间不同。请按 A 的范围试算 B，或将当前结果设为新的 A。")
        st.caption(tr("A 的来源文件 · {0}").format("、".join(Path(p).name for p in a["paths"])))
        return
    changes = _pair_changes(a, current)
    if not changes:
        st.info("A 已就绪。当前流程和参数与 A 相同，请点击“调整参数并试算 B”，修改节点后运行完整试算。")
        return
    base = _evaluation(draft, path, files[path], thresholds(a["graph"]))
    curr = _evaluation(draft, path, draft.result["files"][path], thresholds(current["graph"]))
    first = tr(a["graph"]["name"])
    if "version" in a:
        first += f" #{a['version']}"
    latest = tr(current["graph"]["name"]) + f" #{draft.version}"
    st.caption(tr("{0} · A {1} → B {2} · {3} 处改动 · 下方显示 B 及其相对 A 的变化").format(
        Path(path).name, first, latest, len(changes)))
    _metrics(st, pd.Series(base["summary"]), pd.Series(curr["summary"]), False)
    params, scores = st.columns(2)
    params.markdown("**" + tr("流程与参数变化") + "**")
    params.dataframe(_table(pd.DataFrame(changes)), hide_index=True, width="stretch", height=min(240, 40 + 35 * len(changes)))
    scores.markdown("**" + tr("指标变化") + "**")
    scores.dataframe(_pair_table(base["summary"], curr["summary"]), hide_index=True, width="stretch", height=240)
    lost, added = _compare_members(base, curr, draft.ppm)
    bounds = [ev["cells"][ev["cells"].confirmed].sort_values("start") for ev in (base, curr)]
    def multiple(x, y):
        counts = np.searchsorted(y.start, x.end, side="right") - np.searchsorted(y.end, x.start)
        return int((counts > 1).sum())
    st.caption(tr("细胞窗口 · A 中 {0} 个窗口对应多个 B，B 中 {1} 个窗口对应多个 A。").format(
        multiple(*bounds), multiple(*bounds[::-1])))
    for i, (panel, title, table) in enumerate(zip(st.columns(2), ("新增的细胞和特征", "丢失的细胞和特征"), (added, lost))):
        panel.caption(f"{tr(title)} · {len(table)}")
        event = panel.dataframe(table, height=160, hide_index=True, width="stretch", on_select="rerun",
                                selection_mode="single-row", key=f"paired_{draft.version}_{path}_{i}")
        if event.selection.rows and event.selection.rows[0] < len(table) and panel.button("在谱图中查看", key=f"paired_focus_{i}"):
            kind, value = table.iloc[event.selection.rows[0]]
            draft.focus = (path, float(value), None) if kind == "m/z" else (path, None, int(value))
            draft.focus_a = bool(i)
            draft.next_view, draft.next_qc = VIEWS[2], QC_VIEWS[1]
            st.rerun()
    _show_changes(st, draft, base, curr, f"pinned_{draft.version}", pinned=True)


def _compare_members(a, b, ppm):
    from .trial_metrics import paired_changes

    delta = paired_changes(a, b, ppm)
    return [
        pd.DataFrame(
            {
                tr("类型"): [tr("细胞帧")] * len(frames) + ["m/z"] * len(mz),
                tr("帧号或 m/z"): [str(i) for i in frames] + [f"{i:.6f}" for i in mz],
            }
        )
        for frames, mz in delta
    ]


def _select_view(st, draft):
    if request := st.session_state.pop("trial_range_request", None):
        path, lo, hi = request
        sig = draft.current["signatures"][path]
        item = (path, sig, "frame_range")
        draft.setdefault("ranges", {})[item] = (lo, hi)
        st.session_state.pop(f"trial_window_{item}", None)
        draft.range_mode = st.session_state.trial_range_mode = "按帧序号"
        draft.next_view = VIEWS[0]
    if draft.get("view") not in VIEWS:
        draft.view = VIEWS[0]
    if "next_view" in draft or st.session_state.get("trial_view") not in VIEWS:
        st.session_state.trial_view = draft.pop("next_view", draft.view)
    view = st.radio(
        "参数优化",
        list(VIEWS),
        horizontal=True,
        key="trial_view",
        label_visibility="collapsed",
    )
    draft.view = view
    return view


def _saved_assessment(st, data):
    files = [
        r
        for r in data.uns.get("feature_filter", {}).values()
        if {"feature_enrichment", "kept", "mz", "source_file"} <= r.keys()
    ]
    if not files or "detected_features" not in data.obs:
        return False
    st.caption("当前显示 H5AD 保存的提取统计。评价对照离子和比较阈值时，请选择原始文件试算。")
    i = st.selectbox(
        "来源文件", range(len(files)), format_func=lambda i: files[i]["source_file"], key="trial_saved_file"
    )
    saved = files[i]
    obs = data.obs
    if "source_file" in obs:
        obs = obs[obs.source_file == saved["source_file"]]
    if "cell_keep_reference_snr" in obs:
        obs = obs[obs.cell_keep_reference_snr.eq(1)]
    counts = obs.detected_features.dropna()
    features = pd.DataFrame(
        dict(mz=saved["mz"], S=saved["feature_enrichment"], kept=np.asarray(saved["kept"], bool))
    )
    for slot, (label, value) in zip(
        st.columns(4),
        [
            ("提取细胞数", len(counts)),
            ("每细胞特征数中位数", counts.median() if len(counts) else "—"),
            ("全零细胞", int(counts.eq(0).sum())),
            ("保留特征数", int(features.kept.sum())),
        ],
    ):
        slot.metric(label, value)
    _histograms(st, dict(cells=pd.DataFrame(dict(confirmed=True, count=counts)), features=features))
    st.dataframe(_table(features), hide_index=True, width="stretch", height=240)
    return True


def render_optimization(st, get_terminal):
    state = st.session_state
    if "trial_draft" not in state:
        state.trial_draft = Draft()
        _copy_formal(state, state.trial_draft)
    draft = state.trial_draft
    st.header("参数优化")
    ion_defaults(draft)
    view = _select_view(st, draft)
    if view == VIEWS[1]:
        ion_controls(st, draft)
        return
    terminal = get_terminal(st)
    if "trial_undo" in state and st.button("撤销上次应用", key="trial_undo_apply"):
        for key, value in state.pop("trial_undo").items():
            if value is None:
                state.pop(key, None)
            else:
                state[key] = value
        _reset_formal(state)
        st.success("已恢复应用前的流程。")
    if view == VIEWS[0]:
        st.caption(
            "使用独立流程草稿试算。可先选中有效质谱帧查看 TIC，再选中细胞脉冲或候选 m/z 节点逐步检查。"
        )
        _setup(st, draft, terminal)
        return
    if "result" not in draft:
        st.info("请在流程试算中选择文件并运行。正式结果可在数据导入与峰提取中查看。")
        return
    if draft.result_is_stale:
        st.info("试算文件、范围或流程已更改。请重新试算后查看质控和参数比较。")
        if st.button("返回流程试算", key="trial_return_setup"):
            draft.next_view = VIEWS[0]
            st.rerun()
        return
    warning = draft.result.get("warning")
    if warning:
        if warning.startswith(("No confirmed cell frames", "The cell-window operation returned no confirmed windows")):
            if any("ref_labels" in record for record in draft.result["files"].values()):
                st.warning("没有通过确认的细胞窗口。请查看参考信号曲线，核对细胞与基线比值、最低脉冲强度和参考信号 SNR。")
            else:
                st.warning("没有通过确认的细胞窗口。请查看参考离子 EIC，核对参考 m/z、细胞与基线比值、最低脉冲强度和参考 SNR。")
        else:
            st.warning(warning)
    files = draft.result["files"]
    if not files:
        return
    graph = draft.current["graph"]
    paths = list(files)
    controls, limit, pin, clear = st.columns([3.3, 1.5, 1.5, 1.2], vertical_alignment="bottom")
    draft.sparse_limit = limit.number_input("低检出细胞特征数上限", 0, value=draft.get("sparse_limit", 3),
                                           key="trial_sparse_limit")
    path = controls.selectbox(
        "试算结果文件",
        paths,
        index=paths.index(draft.path) if draft.get("path") in paths else 0,
        format_func=lambda f: Path(f).name,
        key="trial_display_path",
    )
    draft.path = path
    ion_defaults(draft)
    record = files[path]
    complete = "intensity" in record
    if complete and view == VIEWS[2] and not draft.get("focus_a"):
        _pin(pin, draft)
    elif complete:
        pin.caption(tr("对照库 · {0} · {1} 个离子 · {2} ppm").format(
            tr(draft.control_library["name"]), len(draft.ions), f"{draft.ppm:g}"))
    if clear.button(
        "清除试算结果", key="trial_release", help="释放本次试算与对照 A，保留流程草稿和离子选择。"
    ):
        for k in ("result", "grid", "baseline", "baseline_manual", "pair_pending", "current", "focus", "focus_a", "comparison", "validation"):
            draft.pop(k, None)
        draft.next_view = VIEWS[0]
        st.rerun()
    if complete:
        snr, z, s = thresholds(graph)
        st.caption(
            tr("{0} · Feature SNR ≥ {1} · 零值比例 ≤ {2} · S 下限 {3} · 复用 {4} 个节点").format(
                graph["name"], f"{snr:g}", f"{z:g}", f"{s:g}", len(draft.result.get("reused", []))
            )
        )
    if complete and view == VIEWS[2]:
        st.caption(tr("对照库 · {0} · {1} 个离子 · {2} ppm").format(
            tr(draft.control_library["name"]), len(draft.ions), f"{draft.ppm:g}"))
    if view == VIEWS[2]:
        if "next_qc" in draft or "trial_qc" not in state:
            state.trial_qc = draft.pop("next_qc", draft.get("qc", QC_VIEWS[0]))
        qc = st.radio("试算质控", QC_VIEWS, key="trial_qc", horizontal=True,
                      label_visibility="collapsed")
        draft.qc = qc
        if qc == QC_VIEWS[0] or draft.get("focus", (None,))[0] != path:
            draft.focus_a = False
    if view == VIEWS[2] and qc == QC_VIEWS[1]:
        from .trial_spectra import render_trial_spectra

        focus, mz, frame = draft.get("focus", (None, None, None))
        use_a = draft.get("focus_a") and "baseline" in draft
        if use_a:
            snapshot, previous = draft.baseline
            record, graph = previous[path], snapshot["graph"]
            if st.button("正在查看对照 A · 返回当前试算", key="trial_show_b"):
                draft.focus_a = False
                st.rerun()
        if "ref_mz" in record and "frames" not in record and "spectrum_mz" not in record:
            st.dataframe({"m/z": record["ref_mz"]}, hide_index=True)
            return
        if "confirmed" in record:
            st.caption(
                tr("通过参考判定 {0} / {1} 个窗口").format(
                    int(record["confirmed"].sum()), len(record["confirmed"])
                )
            )
        render_trial_spectra(
            st,
            path,
            record,
            graph,
            key=f"trial_{draft.version}_{paths.index(path)}" + ("_A" if use_a else ""),
            focus_mz=mz if path == focus else None,
            focus_frame=frame if path == focus else None,
            marks=draft.setdefault("marks", {}).setdefault(path, {}),
        )
        if "mz" in record and "eic" not in record:
            st.dataframe({"m/z": record["mz"]}, height=180)
        return
    if not complete:
        if not warning:
            st.info("当前为节点预览。请完整试算后查看指标和参数比较。")
        return
    if view == VIEWS[2]:
        _quality(st, draft, path, record)
    if view == VIEWS[3]:
        from .trial_comparison_ui import render_comparison
        render_comparison(st, draft, terminal)
