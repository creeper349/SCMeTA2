"""Control ion libraries for parameter optimization, independent of the processed matrix."""
from copy import deepcopy
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from .edit_history import edit
from .i18n import tr
from .trial_metrics import ion_library, match_ions

FIELDS = dict(enabled="启用", role="对照类型", mz="m/z", name="离子名称", group="类别", polarity="极性",
              evidence="证据", adduct="加合形式", source="来源", note="复核备注")
ROLES = dict(background="背景离子", cell="细胞特征")
EVIDENCE = dict(candidate="候选", predicted="推算候选", confirmed="实测确认")
PRESETS = {"通用": {"PC", "PE", "TG", "PG", "SM"},
           "动物细胞": {"PC", "PE", "TG", "SM", "PI"},
           "植物或藻类": {"PC", "PE", "PG", "PI", "MGDG", "DGDG", "Chlorophyll"}}
STATUS = dict(matched="已匹配", outside="范围外", reference="参考离子", duplicate="重复", polarity="极性不符",
              ambiguous="类别冲突", absent="未匹配", no_signal="无信号")


def _choice(raw, choices, aliases=None):
    value = str(raw).strip().lower()
    value = (aliases or {}).get(value, value)
    for code, text in choices.items():
        if value in (code, text, tr(text).lower()):
            return code
    raise ValueError(tr("无法识别的值 {0}").format(raw))


def _normalize(row, role, polarity):
    text = {key: str(value).strip() for key, value in row.items() if not pd.isna(value)}
    try:
        mass = float(text.get("mz", ""))
    except ValueError:
        mass = np.nan
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError(tr("请填写正数 m/z。"))
    sign = _choice(text.get("polarity") or polarity, {"+": "正离子", "-": "负离子"},
                   {"positive": "+", "pos": "+", "negative": "-", "neg": "-", "−": "-"})
    kind = _choice(text.get("role") or role, ROLES, {"背景": "background", "细胞": "cell", "细胞离子": "cell"})
    evidence = _choice(text.get("evidence") or "candidate", EVIDENCE,
                       {"文献候选": "candidate", "已确认": "confirmed", "verified": "confirmed"})
    enabled = _choice(text.get("enabled") or "true", {"true": "启用", "false": "禁用"},
                      {"1": "true", "1.0": "true", "yes": "true", "是": "true",
                       "0": "false", "0.0": "false", "no": "false", "否": "false"}) == "true"
    return dict(enabled=enabled, role=kind, mz=mass, name=text.get("name") or f"{mass:.6f}",
                group=text.get("group") or tr("自定义"), polarity=sign, evidence=evidence,
                adduct=text.get("adduct", ""), source=text.get("source", ""), note=text.get("note", ""))


def table_ions(frame, role, polarity):
    rows = []
    for i, row in enumerate(frame.dropna(how="all").to_dict("records"), 1):
        try:
            rows.append(_normalize(row, role, polarity))
        except ValueError as exc:
            raise ValueError(tr("第 {0} 行 · {1}").format(i, exc)) from exc
    if not rows:
        raise ValueError(tr("清单中没有可用离子。"))
    return rows


def _paste(text, role, polarity):
    from .workflows import parse_reference_mz

    try:
        table = pd.DataFrame({"mz": parse_reference_mz(text)})
    except ValueError:
        table = pd.read_csv(StringIO(text), sep="[,，\t]", engine="python", header=None,
                            names=["mz", "name", "group"], dtype=str)
    return table_ions(table, role, polarity)


def custom_ions(text, uploaded, role):
    """Read legacy per-role controls from the previous trial view."""
    rows = _paste(text, role, "+") if text.strip() else []
    if uploaded is not None:
        frame = pd.read_csv(uploaded, encoding="utf-8-sig")
        frame.columns = frame.columns.str.lower().str.strip().str.replace("m/z", "mz", regex=False)
        if "mz" not in frame:
            raise ValueError(tr("CSV 需要 mz 列，可选 name 列。"))
        rows += [item for item in table_ions(frame, role, "+") if item["role"] == role]
    return rows


def _default_background(row):
    if row["polarity"] == "-":
        return True
    if row["group"] == "Polysiloxane":
        return not row["name"].endswith("[M+NH4]+")
    return row["group"] == "PEG" and bool(re.match(r"PEG (?:[5-9]|10) ", row["name"]))


def _preset(name="通用", polarity="+"):
    rows = []
    for row in ion_library():
        enabled = _default_background(row) if row["role"] == "background" else row["group"] in PRESETS[name]
        evidence = "predicted" if "repeating_units" in row["source"] else "candidate"
        ion = re.search(r"\[.*\][+-]$", row["name"])
        rows.append(dict(row, enabled=enabled, evidence=evidence, note="", adduct=ion[0] if ion else ""))
    return dict(version=1, name=name, ppm=10., polarity=polarity, ions=rows)


def _personal_path():
    root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".config")
    return root / "SCMeTA" / "control_libraries.json"


def _personal():
    path = _personal_path()
    if not path.is_file():
        return {"libraries": {}, "default": None}
    store = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(store, dict) or not isinstance(store.get("libraries"), dict):
        raise ValueError(tr("个人对照库格式有误。"))
    return store


def _save(name, library, default):
    store = _personal()
    if library is not None:
        store["libraries"][name] = dict(library, name=name)
    if default:
        store["default"] = name
    path = _personal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as handle:
        json.dump(store, handle, ensure_ascii=False, allow_nan=False)
    Path(handle.name).replace(path)


def _acquisition(draft):
    files = {} if draft.result_is_stale else draft.get("result", {}).get("files", {})
    record = files.get(draft.get("path"), next(iter(files.values()), {}))
    info = draft.get("processing_acquisition", {})
    selected = draft.get("files", [])
    signs = {row["polarity"] for row in info.get("files", [])
             if row.get("polarity") and (not selected or row.get("file") in selected)}
    polarity = record.get("polarity") or (next(iter(signs)) if len(signs) == 1 else None)
    bounds = record.get("mz_range", (info.get("mz_min"), info.get("mz_max")))
    return record, polarity, bounds


def _sync(draft):
    library = draft.control_library
    draft.ions = [row for row in library["ions"] if row["enabled"] and row["polarity"] == library["polarity"]]
    draft.ppm = library["ppm"]


def restore_ions(draft, snapshot):
    if (not isinstance(snapshot, dict) or snapshot.get("version") != 1 or not isinstance(snapshot.get("ions"), list)
            or not all(isinstance(row, dict) for row in snapshot["ions"])):
        raise ValueError(tr("对照库版本或格式有误。"))
    sign = snapshot.get("polarity", "+")
    ppm = float(snapshot.get("ppm", 10.))
    if sign not in ("+", "-") or not .01 <= ppm <= 1000:
        raise ValueError(tr("请检查对照离子极性与匹配容差。"))
    draft.control_library = dict(version=1, name=snapshot.get("name", "通用"), ppm=ppm, polarity=sign,
                                 ions=[_normalize(row, "", sign) for row in snapshot["ions"]])
    draft.control_revision = draft.get("control_revision", 0) + 1
    draft.pop("control_auto", None)
    _sync(draft)


def ion_defaults(draft):
    metadata = [] if draft.result_is_stale else draft.get("processing_acquisition", {}).get("files", [])
    for row in metadata:
        record = draft.get("result", {}).get("files", {}).get(row["file"])
        if record is not None and row.get("polarity"):
            record.setdefault("polarity", row["polarity"])
    sign = _acquisition(draft)[1]
    if "control_library" not in draft:
        try:
            store = _personal()
            if store.get("default"):
                restore_ions(draft, store["libraries"][store["default"]])
                return
        except (OSError, ValueError, TypeError, KeyError) as exc:
            draft.control_error = str(exc)
        draft.control_library = _preset()
        draft.control_auto = True
    if draft.get("control_auto") and sign in ("+", "-") and draft.control_library["polarity"] != sign:
        draft.control_library["polarity"] = sign
        draft.control_revision = draft.get("control_revision", 0) + 1
    _sync(draft)


def ion_snapshot(draft):
    ion_defaults(draft)
    return deepcopy(draft.control_library)


def _import_rows(current, rows, mode, polarity):
    if mode == "追加":
        return current + rows
    if mode == "替换当前选择":
        return [dict(row, enabled=False) if row["polarity"] == polarity else row for row in current] + rows
    # Match the configured ion, not a measured peak inside a tolerance window.
    merged = {(row["role"], row["polarity"], row["mz"]): row for row in current + rows}
    return list(merged.values())


def _commit(st, draft, **changes):
    with edit(st, st.session_state.get("data"), "编辑对照离子", ui=[("trial_draft", "control_library")]):
        restore_ions(draft, {**draft.control_library, **changes})
    st.rerun()


def _map_table(st, upload):
    from .analysis.annotation_tools import read_annotation_table

    token = upload.file_id
    source = BytesIO(upload.getvalue())
    source.name = upload.name
    a, b = st.columns(2)
    header = a.checkbox("首行为表头", value=True, key=f"ion_header_{token}")
    sheet = 0
    if upload.name.lower().endswith(".xlsx"):
        with pd.ExcelFile(source) as book:
            sheet = b.selectbox("工作表", book.sheet_names, key=f"ion_sheet_{token}")
    table = read_annotation_table(source, header=header, sheet_name=sheet).dropna(how="all")
    st.dataframe(table.head(5), hide_index=True, width="stretch")
    columns = ["", *table.columns]
    by_name = {re.sub(r"[\s_/]", "", s.lower()): s for s in table.columns}
    aliases = {"role": ["类型", "用途"], "name": ["名称"], "group": ["分类"], "enabled": ["是否启用"]}
    mapping = {}
    for i, field in enumerate(("mz", "role", "name", "group", "polarity", "evidence", "adduct", "source", "enabled", "note")):
        if i % 5 == 0:
            row = st.columns(5)
        names = [field, FIELDS[field], tr(FIELDS[field]), *aliases.get(field, [])]
        col = next((by_name[n.lower()] for n in names if n.lower() in by_name), columns[1] if field == "mz" and len(columns) > 1 else "")
        chosen = row[i % 5].selectbox(FIELDS[field], columns, index=columns.index(col),
                                      format_func=lambda value: value or "—", key=f"ion_{token}_{sheet}_{header}_{field}")
        if chosen:
            if chosen in mapping:
                raise ValueError(tr("各字段请使用不同的来源列。"))
            mapping[chosen] = field
    if "mz" not in mapping.values():
        raise ValueError(tr("请选择 m/z 列。"))
    return table[list(mapping)].rename(columns=mapping)


def _import_panel(st, draft, paste):
    library = draft.control_library
    sign = library["polarity"]
    role = "cell"
    if paste:
        role = st.radio("对照类型", list(ROLES), format_func=ROLES.get, horizontal=True, key="ion_paste_role")
        text = st.text_area("批量粘贴", key="ion_paste_text", height=110,
                            help="可粘贴一组 m/z，或每行按 m/z、名称、类别排列，用制表符或逗号分隔。")
        if not text.strip():
            return
        rows = _paste(text, role, sign)
    else:
        upload = st.file_uploader("导入对照清单", type=["csv", "tsv", "xlsx"], key="ion_import_table")
        if not upload:
            return
        frame = _map_table(st, upload)
        if "role" not in frame:
            role = st.radio("此表的对照类型", list(ROLES), format_func=ROLES.get, horizontal=True, key="ion_file_role")
        rows = table_ions(frame, role if "role" not in frame else "", sign)
    st.caption(tr("待导入 {0} 条，当前极性 {1} 条。").format(len(rows), sum(row["polarity"] == sign for row in rows)))
    mode = st.radio("导入方式", ["合并", "追加", "替换当前选择"], horizontal=True, key="ion_import_mode",
                    help="合并按类型、极性和 m/z 更新。追加保留所有行。替换将先停用当前极性的原清单。")
    st.dataframe(pd.DataFrame(rows).head(5), hide_index=True, width="stretch",
                 column_config={key: tr(title) for key, title in FIELDS.items()})
    if st.button("应用到对照库", type="primary", key="ion_add"):
        _commit(st, draft, ions=_import_rows(library["ions"], rows, mode, sign))


def _edit_table(st, draft, kind, bounds, codes):
    library = draft.control_library
    rows = library["ions"]
    sign = library["polarity"]
    revision = (draft.get("control_revision", 0), st.session_state.get("_edit_revision", 0))
    source = {i: row for i, row in enumerate(rows) if row["polarity"] == sign and row["role"] == kind}
    title, a, b = st.columns([2.4, 1, 1], vertical_alignment="center")
    left, right, check = st.columns([1.5, 1.5, 1], vertical_alignment="bottom")
    groups = sorted({r["group"] for r in source.values()})
    selected = left.multiselect("按类别筛选", groups, key=f"ion_groups_{sign}_{kind}", placeholder=tr("全部"))
    term = right.text_input("搜索名称或 m/z", key=f"ion_find_{kind}").strip().lower()
    limited = None not in bounds and check.checkbox("采集范围内", True, key=f"ion_limit_{kind}")
    ids = [i for i, r in source.items()
           if (not limited or bounds[0] <= r["mz"] <= bounds[1])
           and (not selected or r["group"] in selected)
           and (not term or term in r["name"].lower() or term in str(r["mz"]))]
    if kind == "background":
        ids.sort(key=lambda i: not rows[i]["enabled"])
    visible = tr("已选 {0} / {1}").format(sum(rows[i]["enabled"] for i in ids), len(ids))
    title.markdown(f"**{tr(ROLES[kind])}**　{visible}")
    action = a.button("启用所示", key=f"ion_enable_{kind}", disabled=not ids, width="stretch")
    if action or b.button("停用所示", key=f"ion_disable_{kind}", disabled=not ids, width="stretch"):
        edits = list(rows)
        for i in ids:
            edits[i] = dict(rows[i], enabled=action)
        _commit(st, draft, ions=edits)
    frame = pd.DataFrame([rows[i] for i in ids], columns=[
        "enabled", "mz", "name", "group", "evidence", "adduct", "polarity", "role", "note", "source"
    ])
    if frame.empty:
        frame = frame.astype({"mz": "float64", "enabled": "bool"})
    if codes is not None:
        frame.insert(3, "status", [tr(STATUS.get(codes.get(i), "—")) for i in ids])
    cc = st.column_config
    config = {k: tr(v) for k, v in FIELDS.items()}
    config.update(
        enabled=cc.CheckboxColumn("启用", default=True, pinned=True, width=60),
        role=cc.SelectboxColumn("对照类型", options=list(ROLES), format_func=lambda value: tr(ROLES.get(value, value)),
                                default=kind, required=True),
        polarity=cc.SelectboxColumn("极性", options=["+", "-"], default=sign, width="small", required=True),
        evidence=cc.SelectboxColumn("证据", options=list(EVIDENCE), default="candidate",
                                    format_func=lambda value: tr(EVIDENCE.get(value, value))),
        name=cc.TextColumn("离子名称", width=176), group=cc.TextColumn("类别", width=88),
        mz=cc.NumberColumn("m/z", format="%.6f", required=True, width=110),
        status=cc.TextColumn("匹配状态", disabled=True, width=96))
    edited = st.data_editor(frame, num_rows="dynamic", hide_index=True, width="stretch", height=340,
                            column_config=config, key=f"ion_editor_{revision}_{kind}_{sign}")
    if not edited.equals(frame):
        updates = {ids[i]: _normalize(row, kind, sign) for i, row in edited.iterrows() if i < len(ids)}
        removed = set(ids) - updates.keys()
        result = [updates.get(i, r) for i, r in enumerate(rows) if i not in removed]
        result += [_normalize(row, kind, sign) for i, row in edited.iterrows() if i >= len(ids)]
        _commit(st, draft, ions=result)


def _edit_tables(st, draft, record, bounds):
    codes = None
    library = draft.control_library
    if "mz" in record and draft.ions:
        # Match both tables together so a peak assigned to both roles remains ambiguous.
        matches = match_ions(record, draft.ions, draft.ppm)
        indices = (i for i, row in enumerate(library["ions"]) if row["polarity"] == library["polarity"] and row["enabled"])
        codes = dict(zip(indices, matches.status))
    for column, kind in zip(st.columns(2), ("cell", "background")):
        with column:
            _edit_table(st, draft, kind, bounds, codes)
        if kind == "background":
            if library["polarity"] == "+":
                column.caption("正离子预设选用硅氧烷和短链 PEG。可按空白或非细胞帧实测结果补选其它候选。")
            else:
                column.caption("可勾选更多背景候选，优先选择在空白或非细胞帧中确认的离子。")
        else:
            column.caption("在各表末尾添加离子，修改对照类型可将离子移至另一表。编辑支持撤销。")


def _library_controls(st, draft, store):
    library = draft.control_library
    choices = list(PRESETS) + list(store["libraries"])
    if library["name"] not in choices:
        choices.append(library["name"])
    rev = (draft.get("control_revision", 0), st.session_state.get("_edit_revision", 0))
    a, b, c, d, e = st.columns([2, .9, 1, 1.7, 1.3], vertical_alignment="bottom")
    choice = a.selectbox("对照库", choices, index=choices.index(library["name"]), key=f"ion_preset_{rev}")
    if choice != library["name"]:
        st.caption(tr("正在使用“{0}”。点击“载入”启用所选清单。").format(tr(library["name"])))
    if b.button("载入", width="stretch", key="ion_load"):
        if choice in PRESETS:
            _commit(st, draft, **_preset(choice, library["polarity"]))
        elif choice in store["libraries"]:
            _commit(st, draft, **store["libraries"][choice])
    sign = c.selectbox("对照离子极性", ["+", "-"], index=int(library["polarity"] == "-"), key=f"ion_sign_{rev}")
    ppm = d.number_input("对照离子匹配容差（ppm）", .01, 1000., library["ppm"], key=f"ion_ppm_{rev}")
    if sign != library["polarity"] or ppm != library["ppm"]:
        _commit(st, draft, polarity=sign, ppm=ppm)
    with e.popover("保存个人清单", width="stretch"):
        current = library["name"] if library["name"] not in PRESETS else ""
        name = st.text_input("清单名称", value=current, key=f"ion_save_name_{rev}").strip()
        default = st.checkbox("设为默认清单", key="ion_default")
        if name in PRESETS:
            st.warning("此名称用于内置预设，请换一个名称。")
        label = "覆盖同名个人清单" if name in store["libraries"] else "保存清单"
        if st.button(label, key="ion_save", disabled=not name or name in PRESETS):
            _save(name, library, default)
            _commit(st, draft, name=name)
        if st.button("恢复默认预设", key="ion_reset", help="首次启动时使用通用清单，个人清单继续保留。"):
            _save(None, None, True)
            _commit(st, draft, **_preset(polarity=sign))


def ion_controls(st, draft):
    """Render within the trial view. The workflow retains its own copy of this library."""
    ion_defaults(draft)
    try:
        try:
            store = _personal()
        except (ValueError, OSError) as exc:
            store = {"libraries": {}}
            st.warning(str(exc))
        _library_controls(st, draft, store)
        record, detected, bounds = _acquisition(draft)
        cell = sum(r["role"] == "cell" for r in draft.ions)
        counts = tr("已启用背景离子 {0} 个，细胞对照 {1} 个。").format(len(draft.ions) - cell, cell)
        if None not in bounds:
            counts += f"  m/z {bounds[0]:g}–{bounds[1]:g}"
        if detected:
            counts += "  ·  " + tr("采集极性 {0}").format(detected)
        st.caption(counts)
        mode = st.radio("对照库操作", ["清单编辑", "批量粘贴", "表格导入"], horizontal=True,
                        key="ion_mode", label_visibility="collapsed")
        if mode == "清单编辑":
            _edit_tables(st, draft, record, bounds)
        else:
            _import_panel(st, draft, mode == "批量粘贴")
    except (ValueError, TypeError, OSError, KeyError, BadZipFile) as exc:
        st.error(str(exc))
    left, right, _ = st.columns([1.1, 1.1, 2.5])
    for col, label, rows, key in [(left, "下载选定对照清单", draft.ions, "controls"),
                                  (right, "下载完整对照库", draft.control_library["ions"], "library")]:
        col.download_button(label, pd.DataFrame(rows, columns=list(FIELDS)).to_csv(index=False).encode("utf-8-sig"),
                            f"SCMeTA_{key}.csv", "text/csv", key=f"trial_{key}_dl", width="stretch")
    st.caption("按 m/z 匹配的背景和细胞离子均为候选。参考离子、两类重合的候选峰和缺少信号的目标单独列出。")
