"""Interactive workflow comparison, held-out validation and transfer of selected settings."""

from copy import deepcopy
from math import prod
from pathlib import Path

import numpy as np
import pandas as pd

from .i18n import tr
from .plot import trial as plots
from .processing_graph import config_json
from .trial_compare import (
    FAST,
    PARAMETERS,
    compare,
    control_changes,
    control_limits,
    current_value,
    grid_values,
    method_for_row,
    rerun,
    scan_default,
    scan_nodes,
)
from .trial_ions import ion_snapshot
from .trial_metrics import (
    aggregate_grid,
    match_ions,
    score_curves,
    thresholds,
    uses_feature_snr,
)
from .trial_ui import (
    COLUMN_NAMES,
    QC_VIEWS,
    REASONS,
    VIEWS,
    _apply,
    _compare,
    _evaluation,
    _review_changes,
    _table,
)
from .webapp import _execute, _plotly_with_export
from .workflow_ui import _reusable_workflow

MODES = ("单参数曲线", "双参数热图", "多方案比较", "完整流程 A/B")
MODE_TITLES = dict(zip(MODES, ("单参数趋势", "双参数热图", "筛选三参数组合", "比较两次完整试算")))
MODE_HINTS = (
    "想知道一个参数调高或调低会怎样？选择参数和一组取值，查看细胞、特征和背景命中数的变化。",
    "选择两个参数，第三个参数保持试算值。每个色块代表一组取值，点击色块可查看对应结果。",
    "从三项阈值中各取一个值，计算所有组合。再按背景命中数、细胞特征检出率和全零细胞比例筛选。",
)
SCOPES = ("按文件等权", "合并统计", "当前文件")
SUMMARY = [
    "cells",
    "features",
    "median",
    "Q1",
    "Q3",
    "empty",
    "sparse",
    "bg_hits",
    "bg_total",
    "bg_rate",
    "cell_hits",
    "cell_total",
    "cell_rate",
    "ctrl_fdp",
    "coverage",
    "confirmed_rate",
    "unlabelled",
    "trusted_rate",
    "weak_rate",
    "blank_per_1000",
]


def _csv(frame):
    return frame.drop(columns="_count_hist", errors="ignore").to_csv(index=False).encode("utf-8-sig")


def _rate(value):
    return "—" if pd.isna(value) else f"{value:.1%}"


def _label(field):
    return PARAMETERS[field][0]


def _limits(draft, saved):
    source = (draft.version, draft.ions, draft.ppm)
    if saved.get("limit_source") != source:
        saved["limits"] = control_limits(
            draft.result["files"], draft.ions, draft.ppm, thresholds(draft.current["graph"])
        )
        saved["limit_source"] = deepcopy(source)
    return saved["limits"]


def _limit_note(field, limits, path):
    sign = "<" if field == "max_zero" else ">"
    notes = [
        f"{tr(label)} {sign} {limits[path, role]:.6g}"
        for role, label in (("background", "背景对照"), ("cell", "细胞对照"))
        if (path, role) in limits
    ]
    if notes:
        return (
            tr("{0} · 收紧阈值时，对照命中数首次下降的临界值").format(Path(path).name)
            + "　"
            + " · ".join(notes)
        )


def _scan_fields(st, draft, mode):
    graph = draft.current["graph"]
    available = scan_nodes(graph)
    nodes = None
    linked = False
    saved = draft.setdefault("scan_inputs", {})
    key = f"trial_scan_{draft.version}_{MODES.index(mode)}"
    values = {k: [v] for k, v in zip(FAST, thresholds(graph))}
    if mode == MODES[0]:
        left, middle, right = st.columns([1.3, 1, 2.4], vertical_alignment="bottom")
        options = ["min_score", "snr", "max_zero", *available]
        x = left.selectbox(
            "比较参数",
            options,
            format_func=_label,
            key=key + "_x",
            index=options.index(saved["x"]) if saved.get("x") in options else 0,
        )
        saved["x"] = x
        if x in available:
            node_key = key + "_node_" + x
            nodes = middle.selectbox(
                "流程节点",
                available[x],
                key=node_key,
                index=available[x].index(saved[node_key]) if saved.get(node_key) in available[x] else 0,
            )
            saved[node_key] = nodes
        else:
            middle.metric("当前值", f"{current_value(graph, x):g}")
        fields, boxes = [x], [right]
    elif mode == MODES[1]:
        a, b = st.columns(2)
        xs = ["snr", "min_score", "max_zero"]
        x = a.selectbox(
            "横轴参数", xs, format_func=_label, key=key + "_x", index=xs.index(saved.get("hx", xs[0]))
        )
        ys = [k for k in ("min_score", "snr", "max_zero") if k != x]
        y = b.selectbox(
            "纵轴参数",
            ys,
            format_func=_label,
            key=key + "_y_" + x,
            index=ys.index(saved.get("hy_" + x, ys[0])),
        )
        saved["hx"], saved["hy_" + x] = x, y
        fields, boxes = [x, y], st.columns(2)
    else:
        fields, boxes = list(FAST), st.columns(3)
    if "snr" in fields and len(fields) == 1 and uses_feature_snr(graph):
        linked = st.checkbox("同步改变参考信号 SNR", value=saved.get("linked", False), key=key + "_linked")
        saved["linked"] = linked
    limits = _limits(draft, saved) if not nodes and not linked else {}
    suggested = {}
    for box, field in zip(boxes, fields):
        label, lo, hi, default = PARAMETERS[field]
        original = current_value(graph, field, nodes)
        if field in limits:
            default = scan_default(field, limits[field], len(fields))
        if mode == MODES[2]:
            default = f"{original:.12g}, " + default
        if original is not None and original not in grid_values(default, lo, hi):
            default += f", {original:.12g}"
        code = f"{key}_{field}_{nodes}"
        suggested[code] = default
        if saved.get(code) == saved.get(code + "_default"):
            saved[code] = default
            if code in st.session_state and default != saved.get(code + "_default"):
                st.session_state[code] = default
        saved[code + "_default"] = default
        st.session_state.setdefault(code, saved[code])
        saved[code] = box.text_input(
            "扫描取值" if len(fields) == 1 else label,
            key=code,
            help="可输入逗号分隔的数值或起点:终点:步长，例如 0:1:0.025。修改扫描范围只影响参数比较。",
        )
    if len(fields) == 1 and fields[0] in limits:
        note = _limit_note(fields[0], limits[fields[0]], draft.path)
        if note:
            st.caption(note)
    if any(saved[k] != v for k, v in suggested.items()):

        def reset():
            saved.update(suggested)
            st.session_state.update(suggested)

        st.button("恢复默认扫描范围", key=key + "_reset", on_click=reset)
    for field, code in zip(fields, suggested):
        _, lo, hi, _ = PARAMETERS[field]
        values[field] = (
            sorted(grid_values(saved[code], lo, hi)) if len(fields) < 3 else grid_values(saved[code], lo, hi)
        )
    if "snr" in fields and not linked and uses_feature_snr(graph):
        st.caption(
            tr(
                "比较时固定细胞窗口。应用不同 Feature SNR 时，关联的参考信号 SNR 将固定为本次试算值 {0}。"
            ).format(f"{thresholds(graph)[0]:g}")
        )
    return fields, nodes, linked, values


def _compute(st, draft, terminal, mode):
    try:
        fields, node, linked, values = _scan_fields(st, draft, mode)
    except ValueError as exc:
        st.warning(str(exc))
        return
    full = bool(node or linked)
    n = prod(map(len, values.values()))
    if n > 10000 or n * len(draft.result["files"]) > 30000:
        st.warning(
            "参数组合过多，请增大步长或减少扫描范围。每次可比较 10,000 组、合计 30,000 个文件与参数组合。"
        )
        return
    run, note = st.columns([1, 3.8], vertical_alignment="center")
    label = "从变动节点重新试算" if full else "固定细胞窗口与候选 m/z"
    ranges = " · ".join(f"{tr(_label(k))} {min(values[k]):g} – {max(values[k]):g}" for k in fields)
    if mode == MODES[2]:
        sizes = " × ".join(str(len(values[field])) for field in fields)
        note.caption(f"{tr(label)} · {sizes} = {n} " + tr("组参数"))
    else:
        note.caption(f"{tr(label)} · {n} " + tr("组参数") + " · " + ranges)
    ions, ppm = draft.ions, draft.ppm
    marks = {
        p: {k: v for k, v in events.items() if v}
        for p, events in draft.get("marks", {}).items()
        if any(events.values())
    }
    limit = draft.sparse_limit
    signature = (draft.version, mode, fields, node, linked, values, ions, ppm, marks, limit)
    action = ("绘制趋势曲线", "绘制参数热图", "计算全部组合")[MODES.index(mode)]
    if run.button(action, key="trial_compare", type="primary", width="stretch"):
        current, result = draft.current, draft.result
        selected = deepcopy(signature)

        def done(output):
            detail, skipped = output
            draft.comparison = (selected, detail, skipped)
            draft.sequence = draft.get("sequence", 0) + 1
            for key in ("validation", "setting", "anchor", "grid", "pending_setting"):
                draft.pop(key, None)

        _execute(
            st,
            terminal,
            "参数比较",
            lambda progress: compare(
                current,
                result,
                selected[6],
                ppm,
                selected[8],
                limit,
                values,
                fields[0],
                node,
                linked,
                progress,
            ),
            on_success=done,
        )
    if "comparison" not in draft:
        return
    previous, detail, skipped = draft.comparison
    if previous != signature:
        st.info(tr("参数或对照已更改，点击“{0}”更新结果。").format(tr(action)))
        return
    if skipped:
        st.warning(tr("以下设置未完成定量") + "\n\n" + "\n\n".join(skipped))
    if detail.empty:
        return
    scope = SCOPES[2]
    if detail.file.nunique() > 1:
        scope = st.radio(
            "多文件汇总方式",
            SCOPES,
            horizontal=True,
            key="trial_average",
            index=SCOPES.index(draft.get("average", SCOPES[0])),
        )
        draft.average = scope
        if scope == SCOPES[0]:
            st.caption("比例和分位数按文件取平均，计数为各文件之和。")
        if scope == SCOPES[1]:
            st.caption("合并统计按文件与离子配对，分位数按全部细胞计算。保留特征数为各文件之和。")
    by = ["setting", *FAST] + ([fields[0]] if node else [])
    if scope == SCOPES[2]:
        grid = detail[detail.file == draft.path].drop(columns=["file", "_count_hist"]).copy()
    else:
        grid = aggregate_grid(detail, average="macro" if scope == SCOPES[0] else "pooled", by=by)
    if grid.empty:
        return
    draft.grid = grid.reset_index(drop=True)
    draft.grid.attrs["average"] = "macro" if scope == SCOPES[0] else "pooled"
    return fields, node, linked, detail, scope


def _choice(st, draft, fields, node, view):
    grid = draft.grid
    graph = draft.current["graph"]
    current = [current_value(graph, k, node) for k in fields]
    distances = sum((grid[key] - v).abs() for key, v in zip(fields, current) if v is not None)
    nearest = (
        int(grid.loc[distances.idxmin(), "setting"])
        if isinstance(distances, pd.Series)
        else int(grid.setting.iloc[0])
    )
    draft.setdefault("anchor", nearest)
    draft.setdefault("setting", nearest)
    choices = list(view.setting)
    key = f"trial_choice_{draft.sequence}"
    st.session_state.setdefault(key, draft.setting)
    if "pending_setting" in draft:
        value = draft.pop("pending_setting")
        if value in choices:
            st.session_state[key] = value
    if st.session_state[key] not in choices:
        st.session_state[key] = choices[0]
    left, pin, reset = st.columns([4, 1, 1], vertical_alignment="center")
    if len(fields) == 1 and len(grid) > 1:
        column = grid.set_index("setting")[fields[0]]
        draft.setting = left.select_slider(
            "当前选择", choices, format_func=lambda i: f"{column[i]:.8g}", key=key
        )
    else:
        labels = {row["setting"]: _description(row, fields) for row in grid.to_dict("records")}
        draft.setting = left.selectbox(
            "当前选择", choices, format_func=lambda i: f"#{i}  ·  " + labels[i], key=key
        )
    if pin.button("设为基准", key="trial_pin_setting", width="stretch", help="用当前选择计算其它组合的指标变化。"):
        draft.anchor = draft.setting
    if reset.button("恢复基准", key="trial_reset_setting", width="stretch"):
        draft.anchor = nearest
    a = grid[grid.setting == draft.anchor].iloc[0]
    b = grid[grid.setting == draft.setting].iloc[0]
    st.caption(tr("基准 #{0} · {1}　→　当前 #{2} · {3}").format(
        int(a.setting), _description(a, fields), int(b.setting), _description(b, fields)
    ))
    if None in current or any(
        not np.isclose(grid[grid.setting == nearest].iloc[0][k], v) for k, v in zip(fields, current)
    ):
        st.caption("本次取值未包含原设置，初始基准取最接近的可用组合。")
    return a, b


def _description(row, fields):
    return "  ·  ".join(f"{tr(_label(k))} {row[k]:.6g}" for k in fields)


def _metrics(st, a, b, macro):
    for box, (name, col) in zip(
        st.columns(6),
        (
            ("提取细胞数", "cells"),
            ("保留特征数", "features"),
            ("每细胞特征数中位数", "median"),
            ("细胞对照检出率", "cell_rate"),
            ("背景对照误检率", "bg_rate"),
            ("对照集 FDP", "ctrl_fdp"),
        ),
    ):
        ratio = col in plots.COUNTS
        value = _rate(b[col]) if ratio else (f"{b[col]:g}" if pd.notna(b[col]) else "—")
        d = b[col] - a[col]
        delta = (f"{100 * d:+.1f} pp" if ratio else f"{d:+g}") if pd.notna(d) else None
        color = "inverse" if col in ("bg_rate", "ctrl_fdp") else "normal"
        box.metric(
            name,
            value,
            delta if d != 0 else "0",
            delta_color=color if d else "off",
            delta_arrow="auto" if d else "off",
        )
        if ratio:
            num, den = plots.COUNTS[col]
            box.caption((tr("合计") + " " if macro else "") + f"{int(b[num])} / {int(b[den])}")
        elif col == "median":
            box.caption(f"IQR  {b.Q1:g} – {b.Q3:g}" if pd.notna(b.Q1) else "—")
        elif col == "cells":
            box.caption(f"{tr('低检出细胞')} {int(b['sparse'])} · {tr('全零细胞')} {int(b['empty'])}")
        else:
            box.caption(f"{tr('未标记特征')} {int(b.unlabelled)}")
    st.caption(
        "背景误检率按可评价背景离子计算。对照集 FDP 为检出的两类对照中背景所占比例。未标记特征不参与这两项指标。"
    )


def _plot(st, draft, panel, fig, title, name, *, pick=True):
    key = f"trial_{draft.sequence}_{name}"
    panel.markdown("**" + tr(title) + "**")
    if not pick:
        _plotly_with_export(st, fig, key, container=panel, height=285)
        return

    def select():
        points = st.session_state[key].selection.points
        if points:
            value = points[0].get("customdata")
            if isinstance(value, (int, float)):
                draft.pending_setting = int(value)

    canvas = panel.container()
    display = _plotly_with_export(st, fig, key, container=panel, render=False, zoom_constrained=True)
    if display is not None:
        canvas.plotly_chart(
            display, width="stretch", on_select=select, selection_mode="points", key=key, height=285
        )


def _score_panels(st, draft, records, a, b):
    matched = []
    for record in records.values():
        hits = match_ions(record, draft.ions, draft.ppm)
        hits = hits[hits.status == "matched"].copy()
        hits["S"] = np.asarray(record["score"])[hits.column.to_numpy(dtype=int)]
        matched.append(hits)
    ions = pd.concat(matched, ignore_index=True)
    curves = score_curves(ions)
    if not curves["positives"] or not curves["negatives"]:
        st.info("绘制 ROC 和 PR 需要同时匹配有 S 分数的细胞对照与背景对照。")
        return
    if len(records) > 1:
        st.caption("ROC 和 PR 合并所有文件中匹配的离子，每个文件内的实测峰只计一次。")
    st.caption(
        tr("按筛选前的 S 排序 · 细胞对照 {0} · 背景对照 {1} · 圆点对应当前选择的 S 下限。").format(
            curves["positives"], curves["negatives"]
        )
    )
    c1, c2, c3 = st.columns(3)
    _plot(
        st,
        draft,
        c1,
        plots.control_distribution(ions, a.min_score, b.min_score),
        "对照离子 S 分布",
        "S",
        pick=False,
    )
    for col, metric, name in ((c2, "auc", "ROC · AUC"), (c3, "ap", "PR · AP")):
        _plot(
            st,
            draft,
            col,
            plots.discrimination(curves, b.min_score, pr=metric == "ap"),
            f"{name} {curves[metric]:.3f}",
            metric,
            pick=False,
        )
    left, right = st.columns(2)
    for col, label in ((left, "roc"), (right, "pr")):
        col.download_button(
            tr("下载曲线数据") + " · " + label.upper(),
            _csv(curves[label]),
            f"SCMeTA_{label}.csv",
            "text/csv",
            key="trial_download_" + label,
        )


def _charts(st, draft, fields, detail, scope, a, b, full):
    grid = draft.grid
    if len(fields) == 1:
        x = fields[0]
        options, band, help_text = st.columns([1.2, 1.6, 3.2], vertical_alignment="center")
        with options.popover("调整趋势图指标", width="stretch"):
            defaults = ["median", "features", "ctrl_fdp", "sparse_rate", "empty_rate"]
            if full:
                defaults = ["cells", "median", "features", "trusted_rate", "weak_rate", "blank_per_1000"]
            selected = st.multiselect(
                "趋势图指标",
                list(plots.METRICS),
                default=defaults,
                format_func=lambda k: plots.METRICS[k][0],
                key=f"trial_y_{full}",
            )
        show_iqr = "median" in selected and band.checkbox("显示每细胞特征数四分位带", key="trial_show_iqr")
        help_text.caption("点击曲线上的点查看结果。灰色虚线为基准，绿色实线为当前选择。")
        if len(grid) > 1:
            constant = []
            for name in dict.fromkeys(["bg_rate", "cell_rate", *selected]):
                series = grid[name]
                if series.nunique(dropna=False) == 1 and pd.notna(series.iloc[0]):
                    value = _rate(series.iloc[0]) if name in plots.COUNTS else f"{series.iloc[0]:g}"
                    constant.append(f"{tr(plots.METRICS[name][0])} {value}")
            if constant:
                st.caption(tr("本次扫描中保持不变") + "　" + " · ".join(constant))
            if (
                not full
                and grid[["bg_rate", "cell_rate"]].notna().all().all()
                and (grid[["bg_rate", "cell_rate"]].nunique().max() == 1)
            ):
                st.info(
                    "所选范围内两类对照的命中数保持不变。可扩大扫描范围，或在变化明细中查看其它候选特征。"
                )
        panels = [[k] for k in selected]
        panels.insert(2, ["cell_rate", "bg_rate"])
        for i, metrics in enumerate(panels):
            if i % 3 == 0:
                cols = st.columns(3)
            box = cols[i % 3]
            title = "对照离子检出率" if len(metrics) > 1 else plots.METRICS[metrics[0]][0]
            if grid[metrics].isna().all().all():
                box.markdown("**" + tr(title) + "**")
                box.info(
                    "请先在试算质控标记脉冲或背景区间。"
                    if metrics[0] in ("trusted_rate", "weak_rate", "blank_per_1000")
                    else "缺少可评价的对照。"
                )
                continue
            fig = plots.curve(
                grid, x, metrics, a[x], b[x], detail if scope != SCOPES[2] else None, show_iqr=show_iqr
            )
            _plot(st, draft, box, fig, title, "curve_" + "_".join(metrics))
    elif len(fields) == 2:
        st.caption("点击色块查看该组合。橙色边框标出当前选择。")
        for col, metric in zip(st.columns(3), ["bg_rate", "cell_rate", "median"]):
            if grid[metric].isna().all():
                col.info(tr(plots.METRICS[metric][0]) + " · " + tr("缺少可评价的对照。"))
                continue
            fig = plots.parameter_heatmap(grid, *fields, metric, draft.setting)
            _plot(st, draft, col, fig, plots.METRICS[metric][0], "heat_" + metric)


def _filter_combinations(st, grid, key):
    left, middle, right = st.columns(3)
    max_bg = left.number_input("最多命中背景数", 0, value=None, key=key+"_max_bg", placeholder="不限")
    min_hit = middle.number_input("最低细胞对照检出率 (%)", 0.0, 100.0, value=None, key=key+"_min_hit", placeholder="不限")
    max_empty = right.number_input("全零细胞比例上限 (%)", 0.0, 100.0, value=None, key=key+"_max_empty", placeholder="不限")
    view = grid
    if max_bg is not None:
        view = view[(view.bg_total > 0) & (view.bg_hits <= max_bg)]
    if min_hit is not None:
        view = view[view.cell_rate >= min_hit / 100]
    if max_empty is not None:
        view = view[view.empty_rate <= max_empty / 100]
    st.caption(tr("符合条件 {0} / {1} 组。留空表示不限，调整条件即可更新列表。").format(len(view), len(grid)))
    return view


def _combination_table(st, draft, view, key):
    st.caption("点击表格行或气泡选择组合。越靠左上，背景命中率越低、细胞特征检出率越高。")
    chart, table = st.columns([1, 1.8])
    if view[["cell_rate", "bg_rate"]].dropna().empty:
        chart.info("缺少可评价的对照。")
    else:
        _plot(st, draft, chart, plots.tradeoff(view, draft.setting), "背景与细胞特征检出率", "tradeoff")
        chart.caption("气泡大小表示每细胞特征数中位数。重合时显示中位数最大的组合，可在表格中逐一选择。")
    table.markdown("**" + tr("组合明细") + "**")
    fields = ["setting", *FAST, "cell_rate", "bg_rate", "bg_hits", "median", "features", "empty_rate"]
    widget = key + "_combinations"

    def choose_row():
        rows = st.session_state[widget].selection.rows
        if rows:
            draft.pending_setting = int(view.setting.iloc[rows[0]])

    table.dataframe(_table(view[fields]), hide_index=True, width="stretch", height=290, key=widget,
                    selection_mode="single-row", on_select=choose_row,
                    column_config={tr("方案"):st.column_config.NumberColumn(tr("方案"), pinned=True, format="#%d")})
    table.download_button("下载符合条件的组合", _csv(view), "SCMeTA_filtered.csv", "text/csv", key=key + "_filtered")


def _show_changes(st, draft, base, current, key, *, pinned=False):
    """Review candidates on a single file, keeping each control's original identity."""
    controls = control_changes(base, current)
    labels = {"added": "只在 B", "lost": "只在 A", "both": "两者都有", "neither": "均未检出"} if pinned else {
        "added": "新增", "lost": "减少", "both": "共同检出", "neither": "均未检出"}
    entity, group = st.columns(2)
    what = (
        "对照离子"
        if pinned
        else entity.radio(
            "变化明细", ["对照离子", "候选特征", "细胞窗口"], horizontal=True, key=key + "_kind"
        )
    )
    if pinned:
        entity.markdown("**" + tr("对照离子") + "**")
    if what == "对照离子":
        rows = controls[controls.A_status.eq("matched") | controls.B_status.eq("matched")].copy()
        same = rows.A_status.eq("matched") & rows.B_status.eq("matched")
        st.caption(
            tr("共同可评价对照 {0} · A 命中 {1} · B 命中 {2}" if pinned else "共同可评价对照 {0} · 基准命中 {1} · 当前命中 {2}").format(
                int(same.sum()), int((same & rows.A).sum()), int((same & rows.B).sum())
            )
        )
        focus = rows.A_observed.fillna(rows.B_observed) if pinned else rows.B_observed.fillna(rows.A_observed)
        table = rows[
            [
                "role",
                "name",
                "target",
                "A_observed",
                "B_observed",
                "A_outcome",
                "B_outcome",
                "A_S",
                "B_S",
                "A_zero_fraction",
                "B_zero_fraction",
                "A_confirmed_hits",
                "B_confirmed_hits",
            ]
        ].copy()
        for side in ("A", "B"):
            table[side + "_outcome"] = rows[side + "_outcome"].where(
                rows[side + "_status"] == "matched", rows[side + "_status"]
            )
    elif what == "细胞窗口":

        def cells(ev):
            return ev["cells"].set_index("frame").loc[lambda t: t.confirmed, ["count", "start", "end"]]

        table = cells(base).join(cells(current), how="outer", lsuffix="_A", rsuffix="_B").reset_index()
        rows = pd.DataFrame(dict(A=table.count_A.notna(), B=table.count_B.notna()))
        focus = table.frame
        table.insert(1, "Δ", table.count_B - table.count_A)
        table.rename(columns={"count_A": "A", "count_B": "B"}, inplace=True)
    else:

        def features(ev):
            return ev["features"].set_index("mz")[["kept", "outcome", "S", "zero_fraction", "confirmed_hits"]]

        table = (
            features(base)
            .add_prefix("A_")
            .join(features(current).add_prefix("B_"), how="outer")
            .reset_index()
        )
        rows = pd.DataFrame(dict(A=table.pop("A_kept").eq(True), B=table.pop("B_kept").eq(True)))
        focus = table.mz
    masks = {
        "added": ~rows.A & rows.B,
        "lost": rows.A & ~rows.B,
        "both": rows.A & rows.B,
        "neither": ~rows.A & ~rows.B,
    }
    choices = [k for k in masks if masks[k].any()]
    if not choices:
        st.info("当前筛选条件下没有记录。")
        return
    chosen = group.radio(
        "显示范围",
        choices,
        horizontal=True,
        key=key + "_scope_" + what,
        format_func=lambda k: f"{tr(labels[k])} ({int(masks[k].sum())})",
    )
    if pinned and chosen != "lost":
        focus = rows.B_observed.fillna(rows.A_observed)
    table = table[masks[chosen]]
    focus = focus[masks[chosen]]
    if what == "对照离子":
        for box, role in zip(st.columns(2), ("cell", "background")):
            part = table.loc[table.role.eq(role)]
            box.markdown(f"**{tr(REASONS[role])}**　{len(part)}")
            if not part.empty:
                with box:
                    _change_table(st, draft, part, focus.loc[part.index], key+"_"+role, what, chosen, pinned)
        return
    _change_table(st, draft, table, focus, key, what, chosen, pinned)


def _change_table(st, draft, table, focus, key, what, chosen, pinned):
    columns = {}
    table = table.copy()
    for col in table.columns:
        if col.startswith(("A_", "B_")):
            field = col[2:]
            if field == "outcome":
                table[col] = table[col].map(lambda v: tr(REASONS.get(v, v)))
            side = col[0] if pinned else tr("基准" if col.startswith("A_") else "当前")
            columns[col] = side + " · " + tr(COLUMN_NAMES.get(field, field))
    event = st.dataframe(
        _table(table.rename(columns=columns)),
        width="stretch",
        hide_index=True,
        selection_mode="single-row",
        on_select="rerun",
        height=238,
        key=f"{key}_{draft.path}_{what}_{chosen}_{len(table)}_{draft.get('anchor')}_{draft.get('setting')}",
    )
    a, b = st.columns(2)
    suffix = table.role.iloc[0] if "role" in table else what
    a.download_button("导出明细", _csv(table), f"SCMeTA_changes_{suffix}.csv", "text/csv", key=key + "_changes")
    selected = event.selection.rows
    if selected and selected[0] < len(focus) and b.button("在谱图中查看", key=key + "_locate"):
        value = focus.iloc[selected[0]]
        frame = what == "细胞窗口"
        draft.focus = (draft.path, None if frame else float(value), int(value) if frame else None)
        draft.focus_a = pinned and chosen == "lost"
        draft.next_view, draft.next_qc = VIEWS[2], QC_VIEWS[1]
        st.rerun()


def _inspect(st, draft, a, b, full, key):
    if full:
        st.info("点击“用此方案试算”，再进入“比较两次完整试算”查看离子、细胞窗口和质谱的变化。")
        return
    record = draft.result["files"][draft.path]
    left, right = [_evaluation(draft, draft.path, record, tuple(r[k] for k in FAST)) for r in (a, b)]
    _show_changes(st, draft, left, right, key)


def _actions(st, draft, terminal, selected, detail, row, key, anchor, full):
    snapshot = draft.current
    automatic, assets = snapshot["automatic"], snapshot["assets"]
    method = _review_changes(st, selected, automatic, assets, key + "_review")
    next_trial, apply, save, table = st.columns(4)
    review = next_trial.button("用此方案试算", key="trial_use_grid", width="stretch")
    transfer = apply.button(
        "应用此方案到文件处理",
        key="trial_apply_grid",
        width="stretch",
        help="先完整试算选定方法，成功后将参数写入文件处理。",
    )
    saved = _reusable_workflow(selected, automatic)
    saved["optimization_controls"] = ion_snapshot(draft)
    save.download_button(
        "保存选定流程",
        config_json(saved),
        "trial.SCMeTA-workflow.json",
        "application/json",
        key="trial_grid_json",
        width="stretch",
    )
    table.download_button(
        "下载参数对比表",
        _csv(draft.grid),
        "SCMeTA_grid.csv",
        "text/csv",
        key="trial_grid_csv",
        width="stretch",
    )
    if not (review or transfer):
        return
    from .trial_compare import summary_rows
    from .trim_ui import input_snapshot

    graph = method[0] if transfer else selected
    original = draft.result
    _, signatures = input_snapshot(snapshot["paths"])
    if signatures != snapshot["signatures"]:
        st.warning("原始文件已变化，请重新试算。")
        return
    applied = dict(snapshot, graph=graph)
    ions, ppm, marks, limit = draft.ions, draft.ppm, draft.get("marks", {}), draft.sparse_limit

    def verify(progress):
        pair = review and full and not draft.get("baseline_manual") and anchor != graph and anchor != snapshot["graph"]
        report = (lambda fraction, text: progress(0.5 * fraction, "B · " + text)) if pair else progress
        result = rerun(snapshot, graph, report, previous=original)
        checks = pd.DataFrame(summary_rows(result["files"], graph, ions, ppm, marks, limit))
        if checks.empty or set(checks.file) != set(original["files"]):
            raise ValueError(result.get("warning") or "No comparable trial output")
        if graph == selected:
            expected = detail[detail.setting == row.setting].set_index("file").sort_index()
            actual = checks.set_index("file").sort_index()
            for column in SUMMARY:
                if not np.allclose(expected[column], actual[column], equal_nan=True):
                    raise ValueError(f"Trial verification failed · {column}")
        baseline = original["files"]
        if pair:
            baseline = rerun(
                snapshot, anchor, lambda f, text: progress(0.5 + 0.5 * f, "A · " + text), previous=original
            )["files"]
        elif review and full and anchor == graph:
            baseline = result["files"]
        return result, baseline

    def complete(output):
        result, baseline = output
        if transfer:
            _apply(st.session_state, *method)
        else:
            if not draft.get("baseline_manual"):
                draft.baseline = (dict(snapshot, graph=anchor), baseline)
            draft.replace_method(selected, automatic, assets)
            draft.current, draft.result = applied, result
            draft.version += 1
            for name in ("comparison", "grid", "focus", "focus_a", "validation", "scan_inputs"):
                draft.pop(name, None)
            draft.next_view, draft.next_qc = VIEWS[2], QC_VIEWS[0]

    result = _execute(st, terminal, "复核选定方案", verify, on_success=complete)
    if result is not None:
        if review:
            st.rerun()
        st.success("完整试算已通过，已更新文件处理页的流程。")


def render_comparison(st, draft, terminal):
    mode = st.radio(
        "比较方式",
        MODES,
        format_func=MODE_TITLES.get,
        index=MODES.index(draft.get("scan_mode", MODES[0])),
        horizontal=True,
        key="trial_scan_mode",
        label_visibility="collapsed",
    )
    draft.scan_mode = mode
    if mode == MODES[3]:
        _compare(st, draft, draft.path)
        return
    st.caption(MODE_HINTS[MODES.index(mode)])
    spec = _compute(st, draft, terminal, mode)
    if not spec:
        return
    fields, node, linked, detail, scope = spec
    key = f"trial_{draft.sequence}"
    view = _filter_combinations(st, draft.grid, key) if len(fields) == 3 else draft.grid
    if view.empty:
        st.info("当前没有符合全部条件的方案，请调整限制。")
        return
    a, b = _choice(st, draft, fields, node, view)
    _metrics(st, a, b, scope == SCOPES[0])
    anchor, selected = [
        method_for_row(draft.current["graph"], row, fields[0], node, linked=linked) for row in (a, b)
    ]
    full = bool(node or linked)
    options = ["参数趋势", "变化明细", "按文件统计", "独立验证"]
    if not full:
        options.insert(1, "ROC / PR")
    panel = st.radio("比较结果", options, horizontal=True, key=key + "_panels", label_visibility="collapsed",
                     format_func=lambda k: "组合列表与分布" if k == "参数趋势" and len(fields) == 3 else k)
    if panel == "参数趋势":
        if len(fields) == 3:
            _combination_table(st, draft, view, key)
        else:
            _charts(st, draft, fields, detail, scope, a, b, full)
    elif panel == "ROC / PR":
        records = draft.result["files"]
        if scope == SCOPES[2]:
            records = {draft.path: records[draft.path]}
        _score_panels(st, draft, records, a, b)
    elif panel == "变化明细":
        _inspect(st, draft, a, b, full, key)
    elif panel == "按文件统计":
        chosen = detail[detail.setting.isin((a.setting, b.setting))].copy()
        chosen["source"] = chosen.file.map(lambda p: Path(p).name)
        st.dataframe(_table(chosen[["setting", "source", *SUMMARY]]), hide_index=True, width="stretch")
        st.download_button(
            "导出各文件全部方案", _csv(detail), "SCMeTA_files.csv", "text/csv", key=key + "_detail"
        )
    elif panel == "独立验证":
        from .trial_validation import validation_panel

        validation_panel(st, draft, selected, terminal, f"{key}_validate_{draft.setting}")
    _actions(st, draft, terminal, selected, detail, b, key, anchor, full)
