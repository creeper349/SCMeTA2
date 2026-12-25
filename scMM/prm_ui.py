"""Acquisition list editor and native MS/MS method export."""
from dataclasses import replace
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from scMM.file.prm import MethodItem, annotation_targets
from scMM.i18n import localize, tr
from scMM.plugin_ui import registry
from scMM.table_clipboard import register_table_assets
from scMM.edit_history import persistent_dialog


@lru_cache(maxsize=1)
def _queue_component():
    import streamlit.components.v1 as components

    register_table_assets()
    return components.declare_component("scmm_method_queue", path=str(Path(__file__).with_name("components") / "method_queue"))


def _new_item(exporter, polarity, ion=None):
    item = MethodItem(uuid4().hex, settings=exporter.defaults(polarity))
    return replace(item, feature_id=ion.feature_id, name=ion.name, mz=ion.mz) if ion is not None else item


def _unaccepted_rows(rows, targets, exporter):
    # Keep distinct annotated features separate even if their masses round to the same value.
    accepted = {(feature, f"{ion.mz:.5f}") for ion in targets.itertuples(index=False)
                for feature in (ion.feature_id, None)}
    return {item.id for item in rows if exporter.preview(item).get("editable_mz")
            and (item.mz is None or (item.feature_id, f"{item.mz:.5f}") not in accepted)}


def _checked_rows(plan, targets, exporter, accepted_only):
    eligible = set(targets["feature_id"])
    manual = plan.get("manual", {})
    rejected = _unaccepted_rows(plan["rows"], targets, exporter) if accepted_only else set()
    result = []
    for row in plan["rows"]:
        checked = row.enabled
        if exporter.preview(row).get("editable_mz"):
            checked = (row.feature_id is None or row.feature_id in eligible) and row.id not in rejected
        result.append(replace(row, enabled=manual.get(row.id, checked)))
    return result


_OPTIONS = ("missing", "exclude", "accepted", "qc_enabled", "qc_every", "qc_count", "qc_lead", "qc_tail")


def _remember(plan, state, prefix):
    options = {name: state[f"{prefix}_{name}"] for name in _OPTIONS if f"{prefix}_{name}" in state}
    current = (tuple(plan["rows"]), plan.get("qc"), dict(plan.get("manual", {})), options, plan["selected"])
    previous = plan.get("snapshot")
    if previous and current[:-1] != previous[:-1]:
        stack = plan.setdefault("undo", [])
        stack.append(previous)
        del stack[:-100]
        plan["redo"] = []
    plan["snapshot"] = current


def _move(plan, state, prefix, direction):
    plan.setdefault("redo" if direction == "undo" else "undo", []).append(plan["snapshot"])
    plan["snapshot"] = plan[direction].pop()
    rows, qc, manual, options, selected = plan["snapshot"]
    plan.update(rows=list(rows), selected=selected, manual=manual.copy())
    if qc:
        plan["qc"] = qc
    for name, value in options.items():
        state[f"{prefix}_{name}"] = value
    versions = plan.setdefault("table_versions", {})
    for item in (*rows, qc):
        if item:
            versions[item.id] = versions.get(item.id, 0) + 1


def _selected(plan):
    group_id = (plan["selected"] or "").partition(":")[0]
    return next((index for index, row in enumerate(plan["rows"]) if row.id == group_id), None)


def _edit_key(plan, prefix, row_id):
    rev = plan.get("table_versions", {}).get(row_id, 0)
    return f"{prefix}_grid_{rev}" if rev else prefix


def _apply_table_event(plan, event, exporter):
    if not event or event == plan.get("event"):
        return
    plan["event"] = event
    edits, versions = {}, plan.setdefault("table_versions", {})
    for edit in event.get("edits", ()):
        field, ident = edit["field"], edit["id"]
        root, _, step = ident.partition(":")
        if root == "qc":
            key = "qc:settings", None
        else:
            key = root, int(step) if step.isdigit() and field in {"duration", "energy"} else None
        if field in {"mz", "enabled", "duration", "energy", "polarity"}:
            edits.setdefault(key, {})[field] = edit["value"]

    inline_edit = getattr(exporter, "table_edit", None)
    if plan.get("qc") and (changes := edits.get(("qc:settings", None))) and inline_edit:
        plan["qc"] = inline_edit(plan["qc"], changes)
        versions["qc:settings"] = versions.get("qc:settings", 0) + 1
    by_row = {}
    for (row_id, step_index), changes in edits.items():
        by_row.setdefault(row_id, []).append((step_index, changes))
    for i, row in enumerate(plan["rows"]):
        changed_settings = False
        for step_index, changes in by_row.get(row.id, ()):
            if "enabled" in changes:
                plan.setdefault("manual", {})[row.id] = changes["enabled"]
            row = replace(row, **{key: changes[key] for key in ("mz", "enabled") if key in changes})
            if inline_edit and {"duration", "energy", "polarity"} & changes.keys():
                row = inline_edit(row, changes, step_index=step_index)
                changed_settings = True
        plan["rows"][i] = row
        if changed_settings:
            versions[row.id] = versions.get(row.id, 0) + 1
    plan["selected"] = event.get("id")


def _schedule_preview(exporter, rows, schedule):
    parents = {item.id: item for item in rows}
    groups = {}
    times = {}
    order = {}
    elapsed = Decimal(0)
    for i, item in enumerate(schedule):
        parts = item.id.split(":")
        if parts[0] in parents and len(parts) == 2:
            groups.setdefault(parts[0], []).append(i)
        if item.enabled:
            stop = elapsed + Decimal(str(exporter.preview(item).get("duration", 0)))
            order[item.id] = len(times) + 1
            times[item.id] = (elapsed, stop)
            elapsed = stop

    def time_label(start, end):
        return f"{start.normalize():f}–{end.normalize():f}"

    rendered = []
    for i, item in enumerate(schedule):
        automatic = item.id.startswith("qc:")
        parent_id = item.id.partition(":")[0]
        indexes = groups.get(parent_id)
        preview = exporter.preview(item)
        timing = time_label(*times[item.id]) if item.id in times else ""
        if indexes and i == indexes[0]:
            parent = parents[parent_id]
            segments = [schedule[position] for position in indexes]
            split = indexes[-1] - indexes[0] + 1 != len(indexes)
            segment_info = [exporter.preview(segment) for segment in segments]
            group_time = "" if split or not parent.enabled else time_label(times[item.id][0], times[segments[-1].id][1])
            rendered.append(dict(id=parent.id, mz=parent.mz, name=parent.name, enabled=parent.enabled,
                                 group=True, force_open=split, timing=group_time,
                                 **(preview | dict(duration=sum(entry["duration"] for entry in segment_info),
                                                   energy=" / ".join(entry["energy"] for entry in segment_info)))))
        rendered.append(dict(id=item.id, mz=item.mz, name="" if automatic else item.name, enabled=item.enabled,
                             timing=timing, order=order.get(item.id), automatic=automatic,
                             parent=parent_id if indexes else None, **preview))
    return rendered, elapsed


def _table(exporter, plan, source_rows, schedule, key, hide):
    rows, elapsed = _schedule_preview(exporter, source_rows, schedule)
    if hide:
        rows = [row for row in rows if row["enabled"]]
    _queue_component()(rows=rows, selected=plan["selected"], key=key, default=None,
                       limits=getattr(exporter, "table_limits", {}),
                       inline=hasattr(exporter, "table_edit"), event_id=(plan.get("event") or {}).get("nonce"),
                       labels={name: tr(label) for name, label in {
                           "enabled": "采集", "scan": "扫描类型", "mz": "前体 m/z", "polarity": "离子极性",
                           "duration": "采集时长（s）", "energy": "碰撞能量", "name": "注释名称",
                           "timing": "开始–结束（s）", "auto": "插入的 MS1 共用采集参数",
                           "expand": "展开能量段", "collapse": "折叠能量段",
                           "invalid": "输入无效，本次修改未应用",
                           "empty": "采集列表为空，可从注释添加或插入采集项。",
                           "Positive": "正离子", "Negative": "负离子",
                       }.items()})
    return elapsed


def prm_dialog(st, annotation, isotope_flags):
    st = localize(st)
    polarity = annotation.get("parameters", {}).get("mode")
    state = st.session_state

    @persistent_dialog(st, "导出 PRM 方法", width="large")
    def show():
        st.html("""
        <style>
        [role="dialog"]:has(.st-key-ann_prm_settings) [data-testid="stVerticalBlock"] {
            gap: .6rem;
        }
        </style>
        """)
        exporters = registry(st).method_exporters()
        header, method, qc_control = st.columns([1, 2, 1], vertical_alignment="bottom")
        model = header.selectbox("质谱仪型号", list(exporters), format_func=lambda key: exporters[key].label,
                                 key="ann_prm_model")
        exporter = exporters[model]
        if state.get("ann_prm_source") != id(annotation):
            state.ann_prm_source = id(annotation)
            state.ann_prm_plans = {}
        plans = state.ann_prm_plans
        if model not in plans:
            targets = annotation_targets(annotation["table"], isotope_flags, missing_msms=False, exclude_isotopes=False)
            rows = [_new_item(exporter, polarity, ion) for ion in targets.itertuples(index=False)]
            plans[model] = dict(rows=rows, selected=rows[0].id if rows else None, key=uuid4().hex)
        plan = plans[model]
        rows = plan["rows"]
        prefix = f"ann_prm_{model}_{plan['key']}"
        table_key = f"{prefix}_table"
        _apply_table_event(plan, state.get(table_key), exporter)

        with method:
            options = exporter.method_settings(st, f"ann_prm_{model}")
        schedule = getattr(exporter, "schedule", None)
        qc_options = {}
        if schedule is not None:
            if "qc" not in plan:
                plan["qc"] = MethodItem("qc:settings", settings=exporter.qc_defaults(polarity))

            with qc_control.popover("插入 MS1", width="stretch"):
                enabled = st.checkbox("自动插入 MS1", key=f"{prefix}_qc_enabled")
                modes = {"segment": "PRM 采集段", "group": "PRM 前体组"}
                interval, mode = st.columns(2)
                every = interval.number_input("每几个 PRM 插入一次", min_value=1, value=1, step=1, key=f"{prefix}_qc_every")
                count = mode.selectbox("计数方式", list(modes), format_func=lambda value: tr(modes[value]),
                                       key=f"{prefix}_qc_count")
                lead, tail = st.columns(2)
                qc_options = dict(every=every, count=count,
                                  lead=lead.checkbox("开头插入", key=f"{prefix}_qc_lead"),
                                  tail=tail.checkbox("末尾插入", key=f"{prefix}_qc_tail"))
                qc = plan["qc"]
                qc_key = _edit_key(plan, f"{prefix}_qc_item", qc.id)
                plan["qc"] = replace(qc, settings=exporter.insertion_settings(st, qc, qc_key))
        qc_selected = schedule is not None and (plan["selected"] or "").startswith("qc:")
        if qc_selected and not enabled:
            plan["selected"] = rows[0].id if rows else None
            qc_selected = False
        index = _selected(plan)
        if qc_selected:
            st.caption("插入的 MS1 共用采集参数，可在“插入 MS1”中设置。")
        elif index is not None:
            row = rows[index]
            _, _, suffix = plan["selected"].partition(":")
            with st.container(key="ann_prm_settings"):
                segment = {"step_index": int(suffix)} if suffix and hasattr(exporter, "remove_segment") else {}
                item_key = _edit_key(plan, f"{prefix}_{row.id}", row.id)
                rows[index] = replace(row, settings=exporter.item_settings(st, row, item_key, **segment))
        else:
            st.caption("选择一个采集项后，可编辑该项的参数。")

        def insert(offset, copy=False):
            index = _selected(plan)
            previous = rows[index] if index is not None and copy else None
            item = replace(previous, id=uuid4().hex) if previous else _new_item(exporter, polarity)
            plan.setdefault("manual", {})[item.id] = True
            rows.insert(len(rows) if index is None else index + offset, item)
            plan["selected"] = item.id

        def delete():
            index = _selected(plan)
            if index is not None:
                _, _, segment = plan["selected"].partition(":")
                if segment and hasattr(exporter, "remove_segment"):
                    rows[index] = exporter.remove_segment(rows[index], int(segment))
                    plan["selected"] = rows[index].id
                else:
                    plan.setdefault("manual", {}).pop(rows[index].id, None)
                    rows.pop(index)
                    plan["selected"] = rows[min(index, len(rows) - 1)].id if rows else None

        def add_annotations(targets, ids):
            added = [_new_item(exporter, polarity, ion)
                     for ion in targets.itertuples(index=False) if ion.feature_id in ids]
            rows.extend(added)
            if added:
                plan.setdefault("manual", {}).update({item.id: True for item in added})
                plan["selected"] = added[0].id

        add, before, after, duplicate, remove = st.columns([1.4, 1, 1, 1, 1])
        with add.popover("添加注释靶离子", width="stretch"):
            missing = st.checkbox("仅选择没有实测 MS/MS 的离子", True, key=f"{prefix}_missing")
            exclude = st.checkbox("排除同位素", True, key=f"{prefix}_exclude")
            accepted = st.checkbox("仅选择接受注释的离子", key=f"{prefix}_accepted")
            st.caption("筛选条件用于默认勾选。手动勾选或取消的行优先。")
            if st.button("按条件重新勾选", key=f"{prefix}_recheck"):
                plan["manual"] = {}
                rows[:] = [replace(row, enabled=True) if row.feature_id is not None else row for row in rows]
            targets = annotation_targets(annotation["table"], isotope_flags, missing_msms=missing,
                                         exclude_isotopes=exclude, accepted_only=accepted)
            labels = {row.feature_id: f"{row.mz:.6f}  {row.name or row.feature_id}"
                      for row in targets.itertuples(index=False)}
            ids = st.multiselect("注释靶离子", list(labels), format_func=labels.__getitem__, key=f"{prefix}_targets")
            st.button("加入采集列表", disabled=not ids, on_click=add_annotations, args=(targets, set(ids)))
        before.button("在上方插入", on_click=insert, args=(0,), disabled=index is None, width="stretch")
        after.button("在下方插入" if index is not None else "插入采集项", on_click=insert, args=(1,), width="stretch")
        duplicate.button("复制所选项", on_click=insert, args=(1, True), disabled=index is None, width="stretch")
        remove.button("删除所选项", on_click=delete, disabled=index is None, width="stretch")
        source_rows = _checked_rows(plan, targets, exporter, accepted)
        timeline = schedule(source_rows, plan["qc"] if enabled else None, **qc_options) if schedule else source_rows
        if index is not None and ":" in plan["selected"] and all(item.id != plan["selected"] for item in timeline):
            plan["selected"] = rows[index].id
        hide_col, undo, redo = st.columns([3, 1, 1])
        hide = hide_col.checkbox("隐藏未勾选的离子", key=f"{prefix}_hide")
        if hide and index is not None and not source_rows[index].enabled:
            plan["selected"] = next((item.id for item in source_rows if item.enabled), None)
            st.rerun()
        _remember(plan, state, prefix)
        for col, direction, label in ((undo, "undo", "↶ 撤销"), (redo, "redo", "↷ 重做")):
            col.button(label, key=f"prm_{direction}", disabled=not plan.get(direction), width="stretch",
                       on_click=_move, args=(plan, state, prefix, direction))
        elapsed = _table(exporter, plan, source_rows, timeline, table_key, hide)
        st.caption("双击或按 F2 编辑，拖动右下角向下填充。Ctrl+C 复制，Ctrl+V 粘贴，Ctrl+D 向下填充。")

        active = tuple(row for row in timeline if row.enabled)
        signature = (active, options)
        left, generate, download = st.columns([2, 1.15, 1.15], vertical_alignment="center")
        left.caption(tr("已启用 {0}/{1} 项 · 总时长 {2} s").format(len(active), len(timeline), f"{elapsed.normalize():f}"))
        if generate.button("生成 .meth", type="primary", disabled=not active, key="ann_prm_build", width="stretch"):
            plan.pop("output", None)
            try:
                payload = exporter.build(active, **options)
            except Exception as exc:
                st.error(str(exc))
            else:
                plan["output"] = signature, payload
        if (output := plan.get("output")) is not None and output[0] == signature:
            download.download_button("下载 .meth", output[1], f"SCMeTA_{model}.meth", "application/octet-stream",
                                     key="ann_prm_download_meth", on_click="ignore", width="stretch")

    show()
