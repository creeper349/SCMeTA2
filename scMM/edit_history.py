"""Session-local history for manual labels, independent of analysis matrices."""
from contextlib import contextmanager
from copy import deepcopy
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd


class _Missing(Enum):
    VALUE = 0


MISSING = _Missing.VALUE


def _equal(left, right):
    if left is MISSING or right is MISSING:
        return left is right
    if isinstance(left, (pd.Series, pd.DataFrame, pd.Index)):
        return left.equals(right)
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return list(left) == list(right) and all(_equal(left[k], right[k]) for k in left)
    return left == right


def _history(state, data):
    if state.get("_edit_dataset") != id(data):
        state["_edit_dataset"] = id(data)
        state["_edits"] = {"undo": [], "redo": []}
        state["_label_drafts"] = {}
    return state["_edits"]


def _read(state, data, path):
    kind, *keys = path
    if kind == "annotation":
        table = data.uns["annotation"]["table"]
        if not keys:
            return table.copy()
        ids, columns = keys
        return table.loc[list(ids) if ids is not None else slice(None), list(columns)].copy()
    if kind == "order":
        return data.uns["annotation"]["table"].index.copy()
    value = state if kind == "ui" else getattr(data, kind)
    for key in keys:
        if key not in value:
            return MISSING
        value = value[key]
    return deepcopy(value)


def _write(state, data, path, value):
    kind, *keys = path
    if kind == "annotation":
        if not keys:
            data.uns["annotation"]["table"] = value.copy()
        else:
            table = data.uns["annotation"]["table"]
            for name in value:
                table.loc[value.index, name] = value[name]
        return
    if kind == "order":
        annotation = data.uns["annotation"]
        annotation["table"] = annotation["table"].loc[value]
        return
    target = state if kind == "ui" else getattr(data, kind)
    for key in keys[:-1]:
        target = target.setdefault(key, {})
    if value is MISSING:
        if keys[-1] in target:
            del target[keys[-1]]
    else:
        target[keys[-1]] = deepcopy(value)


def draft_editor(st, frame, *, key, title, **kwargs):
    """Keep editable label drafts across pages, with a fresh widget after undo."""
    state = st.session_state
    data = state.get("data")
    _history(state, data)
    drafts = state["_label_drafts"]
    first = frame.columns[0] if "source_file" in frame else "source"
    if key not in drafts or not drafts[key][first].equals(frame[first]):
        drafts[key] = frame
    revision = state.get("_edit_revision", 0)
    edited = st.data_editor(drafts[key], key=f"{key}_{revision}" if revision else key, **kwargs)
    if not edited.equals(drafts[key]):
        with edit(st, data, title, ui=[("_label_drafts", key)]):
            drafts[key] = edited
    return edited


def _invalidate(state):
    for key in ("h5ad_download", "csv_download", "annotation_sets_result", "qc_sets_result"):
        state.pop(key, None)


@contextmanager
def edit(st, data, title, *, obs=(), var=(), uns=(), ui=(), annotation=None, order=False):
    """Record only the columns, candidate rows and metadata touched by one gesture."""
    state = st.session_state
    history = _history(state, data)
    paths = [(kind, *(key if isinstance(key, tuple) else (key,)))
             for kind, keys in (("obs", obs), ("var", var), ("ui", ui)) for key in keys]
    for key in uns:
        path, target = ("uns",), data.uns
        for field in key if isinstance(key, tuple) else (key,):
            path += (field,)
            if field not in target:
                break
            target = target[field]
        if path not in paths:
            paths.append(path)
    if annotation is not None and "annotation" in data.uns:
        paths.append(("annotation", *annotation))
        if order:
            paths.append(("order",))
    before = [_read(state, data, path) for path in paths]
    try:
        yield
        changes = []
        for path, old in zip(paths, before):
            new = _read(state, data, path)
            if not _equal(old, new):
                changes.append((path, old, new))
    except Exception:
        for path, old in zip(paths, before):
            _write(state, data, path, old)
        raise
    if changes:
        guard = id(data.uns.get("annotation")) if annotation is not None else None
        history["undo"].append((title, guard, changes))
        del history["undo"][:-100]
        history["redo"].clear()
        if any(path[0] != "ui" for path, *_ in changes):
            _invalidate(state)


def move(st, direction):
    state = st.session_state
    data = state.get("data")
    history = _history(state, data)
    if not history[direction] or state.get("background_job") is not None:
        return
    _, guard, changes = record = history[direction][-1]
    undo = direction == "undo"
    # A new computation may have replaced the annotation table or overwritten a label.
    try:
        valid = (guard is None or guard == id(data.uns.get("annotation"))) and all(
            _equal(_read(state, data, path), new if undo else old) for path, old, new in changes)
    except KeyError:
        valid = False
    if not valid:
        history[direction].pop()
        st.toast("相关数据已更新，已跳过这条标注记录。")
        return
    for path, old, new in changes:
        _write(state, data, path, old if undo else new)
    history[direction].pop()
    history["redo" if undo else "undo"].append(record)
    state["_edit_revision"] = state.get("_edit_revision", 0) + 1
    if any(path[0] != "ui" for path, *_ in changes):
        _invalidate(state)
    if any(path[:2] == ("uns", "analysis_source_files") for path, *_ in changes):
        state.pop(f"analysis_files_{id(data)}", None)
    for path, *_ in changes:
        if path[0] == "ui" and path[-1] == "chosen":
            scope = state[path[1]]["scope"]
            state[f"corr_named_features_{scope[1]}"] = state[path[1]]["chosen"]


def shortcuts(st):
    script = Path(__file__).with_name("components").joinpath("grid", "shortcuts.js")
    st.html("<script>" + script.read_text(encoding="utf-8") + "</script>", unsafe_allow_javascript=True)


def toolbar(st, container):
    history = _history(st.session_state, st.session_state.get("data"))
    for column, direction, label in zip(container.columns(2), ("undo", "redo"), ("↶ 撤销", "↷ 重做")):
        stack = history[direction]
        column.button(label, key=f"scmm_{direction}", width="stretch", disabled=not stack,
                      help=stack[-1][0] if stack else None, on_click=move, args=(st, direction))


def persistent_dialog(st, title, **kwargs):
    """Keep the live dialog body available across full-page Streamlit reruns."""
    def decorate(body):
        def open_dialog():
            state = st.session_state
            state["_open_dialog"] = (title, kwargs, body, id(state.get("data")))
            state["_dialog_rendered"] = True

            @st.dialog(title, dismissible=False, **kwargs)
            def display():
                if st.button("关闭窗口", key="scmm_dialog_close", icon=":material/close:"):
                    state.pop("_open_dialog", None)
                    st.rerun(scope="app")
                body()

            display()
        return open_dialog
    return decorate


def resume_dialog(st):
    state = st.session_state
    if state.get("_open_dialog") and not state.get("_dialog_rendered"):
        title, kwargs, body, dataset = state["_open_dialog"]
        if dataset == id(state.get("data")):
            persistent_dialog(st, title, **kwargs)(body)()
        else:
            state.pop("_open_dialog", None)
