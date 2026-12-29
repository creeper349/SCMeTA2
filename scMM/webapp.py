from __future__ import annotations

import io
import html
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import traceback
import zipfile
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from scMM.ui_layout import apply_styles, figure_preview, resource_strip, section
from scMM.edit_history import draft_editor, edit, persistent_dialog, resume_dialog, shortcuts, toolbar


_WORKBENCH_TITLE = "SCMeTA CyESI Workbench"
_BUILTIN_UI_CONFIG = Path(__file__).with_name("config") / "defaults.json"
_page_log = ContextVar("scmm_page_log", default=None)


@lru_cache(maxsize=1)
def _ui_config():
    """Load UI defaults/help, optionally from ``SCMM_UI_CONFIG``."""
    configured = os.environ.get("SCMM_UI_CONFIG")
    path = Path(configured).expanduser() if configured else _BUILTIN_UI_CONFIG
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if configured:
            raise RuntimeError(f"无法读取 UI 配置 {path}: {exc}") from exc
        return {"parameters": {}}


def _parameter(parameter_id, fallback, fallback_help=""):
    entry = _ui_config().get("parameters", {}).get(parameter_id, {})
    return entry.get("default", fallback), entry.get("help", fallback_help)


def _choice(parameter_id, options, fallback_index=0):
    options = list(options)
    fallback = options[fallback_index]
    value, help_text = _parameter(parameter_id, fallback)
    index = options.index(value) if value in options else fallback_index
    return index, help_text


def _bounded_default(parameter_id, fallback, lower, upper):
    value, help_text = _parameter(parameter_id, fallback)
    return min(upper, max(lower, value)), help_text


def _dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _now():
    return datetime.now().strftime("%H:%M:%S")


def _substep_from_message(message):
    """Extract a stable substep label and its local progress from a report."""
    text = str(message).strip()
    match = re.search(r"(?P<current>\d+)\s*/\s*(?P<total>\d+)", text)
    local_progress = None
    if match:
        current = int(match.group("current"))
        total = max(1, int(match.group("total")))
        local_progress = min(100, max(0, round(current / total * 100)))
        label = (text[: match.start()] + text[match.end() :]).split(" · ", 1)[0].strip(" :-|·")
        label = re.sub(
            r"\b(files?|frames?|blocks?)\b",
            "",
            label,
            flags=re.IGNORECASE,
        ).strip(" :-|")
    else:
        label = text.split(":", 1)[0].strip() if ":" in text else text
    return label or "Processing", local_progress


def _state(st):
    input_default, _ = _parameter("data.input_path", "")
    preview_default, _ = _parameter("preview.file", "")
    defaults = {
        "data": None,
        "logs": [f"[{_now()}] SCMeTA web workbench ready"],
        "tasks": [],
        "result_table": pd.DataFrame(),
        "supervised": None,
        "differential_result": pd.DataFrame(),
        "differential_context": None,
        "preview_chrom": None,
        "preview_spectrum": None,
        "preview_cells": None,
        "input_path": st.session_state.get("formal_input_path", input_default),
        "preview_path": st.session_state.get("last_preview_path", preview_default),
        "completed_steps": set(),
        "background_job": None,
        "h5ad_path": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


class Terminal:
    """Persistent task terminal with one progress record per operation."""

    def __init__(self, st, progress_slot, report_slot, output_slot, *, log_height=320):
        self.st = st
        self.progress_slot = progress_slot
        self.report_slot = report_slot
        self.output_slot = output_slot
        self.log_height = log_height
        self.current = None

    def render(self):
        tasks = self.st.session_state.tasks
        running = next(
            (task for task in reversed(tasks) if task["status"] == "running"),
            None,
        )
        if running is None:
            self.progress_slot.empty()
            self.report_slot.empty()
        else:
            self.progress_slot.progress(
                int(running["progress"]),
                text=(
                    f"⏳ {running['step']} · {running['progress']}% · "
                    f"{running['message']}"
                ),
            )
            active = next(
                (
                    step
                    for step in reversed(running.get("substeps", []))
                    if step["status"] == "running"
                ),
                None,
            )
            if active is None:
                self.report_slot.empty()
            else:
                self.report_slot.progress(
                    int(active["progress"]),
                    text=f"当前步骤：{active['label']} · {active['progress']}%",
                )
        self.output_slot.code(
            "\n".join(reversed(self.st.session_state.logs[-80:])),
            language=None,
            height=self.log_height,
        )

    def start(self, title):
        if area := _page_log.get():
            _, _, notice = area
            notice.empty()
        task = {
            "step": title,
            "status": "running",
            "progress": 0,
            "message": "Starting",
            "started": _now(),
            "start_time": monotonic(),
            "log_start": len(self.st.session_state.logs),
            "substeps": [],
        }
        self.st.session_state.tasks.append(task)
        self.current = len(self.st.session_state.tasks) - 1
        self.write(f"START | {title}")
        self.progress_slot.progress(0, text=title)

    def update(self, fraction, message):
        percent = min(100, max(0, int(float(fraction) * 100)))
        node = re.match(r"^\[workflow:([\w-]+)\] ", message)
        if node:
            message = message[node.end():]
        node_id = node[1] if node else None
        prefix = ""
        if self.current is not None:
            task = self.st.session_state.tasks[self.current]
            changed = node_id != task.get("workflow_node")
            task["workflow_node"] = node_id
            if changed and node:
                prefix = f"[{node_id}] "
            task["progress"] = percent
            task["message"] = str(message)
            label, local_progress = _substep_from_message(message)
            if node:
                task.setdefault("workflow_nodes", {})[node[1]] = local_progress
            substeps = task.setdefault("substeps", [])
            if changed or not substeps or substeps[-1]["label"] != label:
                if substeps and substeps[-1]["status"] == "running":
                    substeps[-1]["progress"] = 100
                    substeps[-1]["status"] = "completed"
                substeps.append(
                    {
                        "label": label,
                        "progress": local_progress if local_progress is not None else 5,
                        "status": "running",
                    }
                )
            else:
                substeps[-1]["progress"] = (
                    local_progress
                    if local_progress is not None
                    else max(substeps[-1]["progress"], percent)
                )
        self.st.session_state.logs.append(f"[{_now()}] {percent:3d}% | {prefix}{message}")

    def write(self, message):
        self.st.session_state.logs.append(f"[{_now()}] {message}")
        self.render()

    def finish(self, message):
        from scMM.i18n import tr

        if self.current is not None:
            task = self.st.session_state.tasks[self.current]
            if "start_time" in task:
                message = f"{tr(message)} · {monotonic() - task['start_time']:.2f} s"
            task["progress"] = 100
            task["message"] = str(message)
            task["status"] = "completed"
            for substep in task.get("substeps", []):
                substep["progress"] = 100
                substep["status"] = "completed"
        self.write(f"100% | {message}")

    def stopped(self):
        from scMM.i18n import tr

        task = self.st.session_state.tasks[self.current]
        if task["status"] == "cancelled":
            return
        task.update(status="cancelled", message=tr("任务已停止"))
        for step in task["substeps"]:
            if step["status"] == "running":
                step["status"] = "cancelled"
        self.write(f"STOP | {tr(task['step'])} · {task['message']}")

    def fail(self, exc, traceback_text=None):
        from scMM.background import error_summary
        from scMM.i18n import tr

        state = self.st.session_state
        start = len(state.logs)
        summary = error_summary(exc)
        if self.current is not None:
            task = state.tasks[self.current]
            if task["status"] == "failed":
                return task["message"]
            start = task.get("log_start", start)
            stage = f"{tr(task['step'])} · {task['progress']}%"
            if "start_time" in task:
                stage += f" · {monotonic() - task['start_time']:.2f} s"
            if node := task.get("workflow_node"):
                stage += f" · [{node}]"
            if task["message"] != "Starting":
                label, sep, detail = task["message"].partition(":")
                stage += f" · {tr(label)}{sep}{detail}"
            summary = f"{stage}\n{summary}"
            task["status"] = "failed"
            task["message"] = summary
            if task.get("substeps"):
                task["substeps"][-1]["status"] = "failed"
        state.logs.append(f"[{_now()}] ERROR | {summary}")
        details = traceback_text or "".join(traceback.format_exception(exc))
        state.last_error_traceback = details
        state.last_error_report = "\n".join([*state.logs[start:], "", details])
        logging.getLogger(__name__).error("%s\n%s", summary, details)
        self.render()
        return summary


def _show_failure(st, summary):
    from scMM.i18n import tr

    text = tr("任务失败") + " · " + summary
    if area := _page_log.get():
        text += "\n" + tr("前往“运行记录”查看或下载完整错误详情。")
        _, _, st = area
    st.error(text.replace("\n", "  \n"))


def _terminal(st):
    log_area = _page_log.get()
    if log_area is not None:
        outlet, cache, _ = log_area
        if not cache:
            with section(outlet, "运行记录"):
                cache.append(Terminal(st, st.empty(), st.empty(), st.empty(), log_height=220))
            cache[0].render()
        return cache[0]
    st.markdown("#### 任务进度")
    terminal = Terminal(st, st.empty(), st.empty(), st.empty())
    terminal.render()
    return terminal


def _poll_background(st, terminal):
    from queue import Empty

    job = st.session_state.get("background_job")
    if job is None:
        return
    if job.applied:
        st.session_state.background_job = None
        return
    terminal.current = job.task_index
    done = job.done.is_set()
    # Bound the work of a live poll even when the producer is faster than the UI.
    for _ in range(job.events.qsize() if done else 512):
        try:
            fraction, message = job.events.get_nowait()
        except Empty:
            break
        terminal.update(fraction, message)
    if done and not job.applied:
        if job.cancelled:
            terminal.stopped()
            job.applied = True
            st.session_state.background_job = None
            st.session_state._stopped_notice = job.title
            return
        if job.error is None:
            try:
                if job.on_success is not None and not job.result_applied:
                    job.on_success(job.result)
                job.result_applied = True
                if job.completed_step:
                    st.session_state.completed_steps.add(job.completed_step)
            except Exception as exc:
                job.record_error(exc)
                terminal.update(1., "接收任务结果")
        if job.error is not None:
            summary = terminal.fail(job.error, job.traceback)
            _show_failure(st, summary or str(job.error))
        else:
            terminal.finish(f"{job.title}完成")
        job.applied = True
        st.session_state.background_job = None
    else:
        refresh = st.session_state.get("_refresh_resources")
        if refresh:
            refresh()
        terminal.render()


def _stop_control(slot, job, *, key="scmm_stop_job"):
    stopping = job is not None and job.cancelled
    slot.button("正在停止…" if stopping else "停止计算", icon=":material/stop_circle:",
                key=key, width="stretch", type="primary" if job else "secondary",
                disabled=job is None or stopping or job.done.is_set(),
                on_click=job.cancel if job else None)


def _task_header(st):
    import streamlit
    from scMM.i18n import tr

    with st.container(key="scmm_task_header"):
        resources, controls = st.columns([5, 1.1])
        with resources:
            panel = streamlit.expander(tr("CPU 与内存占用"), key="scmm_usage_panel",
                                       icon=":material/monitoring:", on_change="rerun")
            st.session_state.pop("_refresh_resources", None)
            if panel.open:
                with panel:
                    resource_strip(st)
        slot = controls.empty()
        st.session_state._stop_slot = slot
        job = st.session_state.get("background_job")
        _stop_control(slot, job, key="scmm_stop_job" if job else "scmm_stop_idle")
    if stopped := st.session_state.pop("_stopped_notice", None):
        st.info(f"{tr(stopped)} · {tr('任务已停止')}")


def _execute(st, terminal, title, function, completed_step=None, *, on_success=None, workflow=None,
             remember_inputs=True):
    from scMM.background import BackgroundJob

    _poll_background(st, terminal)
    if st.session_state.get("background_job") is not None:
        st.info("当前任务正在运行，完成后可开始下一项计算。")
        return None
    if workflow is not None and remember_inputs:
        from scMM.workflow_ui import WORKFLOW_WIDGETS

        st.session_state.workflow_widget_snapshot = {
            key: deepcopy(value) for key, value in st.session_state.items()
            if key in WORKFLOW_WIDGETS or key.startswith("data_lockmass_")
        }
    terminal.start(title)
    job = BackgroundJob(function, on_success=on_success, completed_step=completed_step,
                        task_index=terminal.current, title=title)
    job.workflow = workflow
    st.session_state.background_job = job
    job.start()
    if workflow is not None and st.session_state.get("workflow_background_monitor"):
        st.rerun()
    slot = st.session_state.get("_stop_slot")
    if slot is not None:
        _stop_control(slot, job)
    while not job.done.wait(.1):
        _poll_background(st, terminal)
    _poll_background(st, terminal)
    if slot is not None:
        _stop_control(slot, None, key="scmm_stop_finished")
    return job.result if job.error is None and not job.cancelled else None


def _pipeline_status(st):
    steps = [
        ("data", "数据"),
        ("preprocess", "预处理"),
        ("embedding", "降维"),
        ("cluster", "聚类"),
        ("trajectory", "轨迹"),
        ("analysis", "统计/模型"),
    ]
    done = st.session_state.completed_steps
    from scMM.i18n import tr
    st.caption(" · ".join(f"{'✓' if key in done else '○'} {tr(label)}" for key, label in steps))


def _engine(data):
    from scMM.plot.engine import PlotEngine

    return PlotEngine.from_adata(data, copy=False)


def _layer_selector(st, data):
    data.ensure_matrix_layers()
    active = str(data.uns["active_layer"])
    dataset = id(data)
    if st.session_state.get("layer_selector_seen") != (dataset, active):
        st.session_state.analysis_layer = active
    _, help_text = _parameter("data.analysis_layer", "raw", "选择后续计算、特征强度上色和结果矩阵使用的数据层。")
    selected = st.sidebar.selectbox("分析数据层", list(data.layers.keys()),
                                    index=list(data.layers).index(active), key="analysis_layer", help=help_text)
    if selected != active:
        data.set_active_layer(selected)
    st.session_state.layer_selector_seen = (dataset, selected)
    st.sidebar.caption(f"当前数据层：{selected}。预处理完成后自动选择新数据层。")


def _browse(st, kind, state_key):
    from scMM.file.dialogs import choose_local_path

    try:
        selected = choose_local_path(kind)
    except Exception as exc:
        st.error(f"无法打开本机选择器：{exc}")
        return
    if selected:
        st.session_state[state_key] = selected


def _browse_data_inputs(st):
    from scMM.file.dialogs import choose_data_paths
    try:
        selected = choose_data_paths()
        if selected:
            st.session_state.input_path = "\n".join(selected)
    except Exception as exc:
        st.error(f"无法打开本机选择器：{exc}")


def _acquisition_defaults(st, paths, prefix, parameter_ids, *, fallback_values=None, snapshot=None):
    from scMM.file.acquisition import read_acquisition_settings
    from scMM.i18n import tr
    from scMM.trim_ui import input_snapshot

    files, signatures = input_snapshot(paths) if snapshot is None else snapshot
    signature = (tuple((name, mtime, size) for name, (size, mtime) in signatures.items()),
                 tuple((fallback_values or {}).items()))
    signature_key = f"{prefix}_acquisition_signature"
    changed = st.session_state.get(signature_key) != signature
    if changed:
        with st.spinner("读取采集参数"):
            settings = read_acquisition_settings(files)
        st.session_state[signature_key] = signature
        st.session_state[f"{prefix}_acquisition"] = settings
    settings = st.session_state.get(f"{prefix}_acquisition", {})
    for name, parameter in parameter_ids.items():
        key = f"{prefix}_{name}"
        if changed or key not in st.session_state:
            default = (fallback_values or {}).get(name, 35000. if name == "resolution" else (100. if name == "mz_min" else 1000.))
            fallback, _ = _parameter(parameter, default)
            fallback = default if fallback is None else fallback
            st.session_state[key] = float(settings.get(name, fallback))
    detected = [f"m/z {settings['mz_min']:g}–{settings['mz_max']:g}"] if "mz_min" in settings else []
    if "resolution" in settings:
        detected.append(tr("分辨率 {0}").format(f"{settings['resolution']:g}"))
    if files:
        summary = tr("、").join(detected) or tr("默认值")
        st.caption(f"读取各文件前 32 个 MS1 的采集参数，自动填入{summary}。多文件采用范围并集与最低分辨率，可手动调整。")
        for row in settings.get("files", []):
            if row.get("error"):
                st.caption(f"{Path(row['file']).name} 参数读取失败，使用可用元数据或默认值。{row['error']}")


def _browse_h5ad_output(st):
    from scMM.file.dialogs import choose_local_path

    try:
        directory = choose_local_path("directory")
        if directory:
            current = Path(st.session_state.processing_output_path)
            st.session_state.processing_output_path = str(Path(directory) / current.with_suffix(".h5ad").name)
            st.session_state.processing_output_manual = True
    except Exception as exc:
        st.error(f"无法选择输出文件夹：{exc}")


def _atomic_save_h5ad(data, destination):
    target = Path(destination).expanduser().resolve()
    if target.suffix.lower() != ".h5ad":
        target = target.with_suffix(".h5ad")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".h5ad", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        data.save(temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _h5ad_save_controls(st, data, *, sidebar=False):
    target = st.sidebar if sidebar else st
    path = st.session_state.get("h5ad_path")
    key = "sidebar" if sidebar else "results"
    if path:
        target.caption(f"当前 H5AD · {path}")
    else:
        target.caption("可在“结果与导出”中另存为 H5AD，随后继续保存到该文件。")
    if target.button("保存到当前 H5AD", key=f"{key}_save_h5ad", disabled=not path):
        terminal = _terminal(st)
        result = _execute(st, terminal, "保存 H5AD",
                          lambda progress: (progress(.1, "保存分析结果"), _atomic_save_h5ad(data, path))[1],
                          on_success=lambda result: st.session_state.update(h5ad_path=str(result)))
        if result is not None:
            target.success(f"已保存至 {result}")
    if not sidebar and target.button("另存为 H5AD", key="results_save_h5ad_as"):
        from scMM.file.dialogs import choose_save_path
        try:
            destination = choose_save_path(Path(path).name if path else "SCMeTA_result.h5ad",
                                           Path(path).parent if path else None)
        except Exception as exc:
            st.error(f"无法打开保存对话框：{exc}")
            return
        if destination:
            terminal = _terminal(st)
            result = _execute(st, terminal, "另存 H5AD",
                              lambda progress: (progress(.1, "写入 H5AD"), _atomic_save_h5ad(data, destination))[1],
                              on_success=lambda result: st.session_state.update(h5ad_path=str(result)))
            if result is not None:
                st.success(f"已保存至 {result}")
                st.rerun()


def _h5ad_bytes(data):
    with tempfile.NamedTemporaryFile(suffix=".h5ad", delete=False) as handle:
        path = Path(handle.name)
    try:
        data.save(path)
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


def _csv_zip(data):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("X.csv", data.to_df().to_csv())
        archive.writestr("obs.csv", data.obs.to_csv())
        archive.writestr("var.csv", data.var.to_csv())
    return buffer.getvalue()


def _sticky_matrix_table(st, data, obs_key, var_key):
    import streamlit.components.v1 as components
    from scMM.table_clipboard import clipboard_tsv, register_table_assets, selection_bounds

    register_table_assets()
    component = components.declare_component(
        "scmm_matrix_table",
        path=str(Path(__file__).with_name("components") / "matrix_table"),
    )
    identity = f"{id(data)}:{data.n_obs}:{data.n_vars}:{obs_key}:{var_key}"
    state_key = "matrix_viewport"
    if st.session_state.get("matrix_dataset") != identity:
        st.session_state.matrix_dataset = identity
        st.session_state[state_key] = {"row": 0, "col": 0}
        st.session_state.pop("matrix_clipboard", None)
        st.session_state.pop("matrix_last_clipboard_id", None)
    viewport = st.session_state[state_key]
    row = min(max(0, int(viewport.get("row", 0))), max(0, data.n_obs - 1))
    col = min(max(0, int(viewport.get("col", 0))), max(0, data.n_vars - 1))
    rows = slice(row, row + 100)
    columns = slice(col, col + 30)
    matrix = _matrix_frame(data, rows, columns)
    values = matrix.to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, None).tolist()

    def metadata_values(series):
        return series.astype(object).where(series.notna(), None).tolist()

    from scMM.i18n import tr
    request = component(
        labels={key: tr(value) for key, value in
                {"cells": "细胞", "features": "特征", "loading": "加载中…"}.items()},
        dataset=identity,
        nrows=data.n_obs,
        ncols=data.n_vars,
        row=row,
        col=col,
        values=values,
        observations=metadata_values(data.obs[obs_key].iloc[rows]) if obs_key else data.obs_names[rows].tolist(),
        annotations=metadata_values(data.var[var_key].iloc[columns]) if var_key else [""] * matrix.shape[1],
        cell_ids=data.obs_names[rows].tolist(),
        features=data.var_names[columns].tolist(),
        obs_label=f"obs · {obs_key}" if obs_key else "cell ID",
        var_label=f"var · {var_key}" if var_key else "features",
        height=420,
        clipboard=st.session_state.pop("matrix_clipboard", None),
        key=f"matrix_table_{identity}",
        default={"row": 0, "col": 0},
    )
    if request and request.get("action") == "copy":
        if request["id"] != st.session_state.get("matrix_last_clipboard_id"):
            st.session_state.matrix_last_clipboard_id = request["id"]
            top, bottom, left, right = selection_bounds(request["area"], data.n_obs + 2, data.n_vars + 1)
            selected_rows = slice(max(top - 2, 0), max(bottom - 1, 0))
            selected_cols = slice(max(left - 1, 0), right)
            header = []
            if top == 0:
                names = metadata_values(data.var[var_key].iloc[selected_cols]) if var_key else [""] * (right - max(left - 1, 0))
                header.append(([f"var · {var_key}" if var_key else "features"] if left == 0 else []) + names)
            if top <= 1 <= bottom:
                header.append(([f"obs · {obs_key}" if obs_key else "cell ID"] if left == 0 else [])
                              + data.var_names[selected_cols].tolist())
            values = _matrix_frame(data, selected_rows, selected_cols).to_numpy(dtype=float)
            rows = np.where(np.isfinite(values), values, None).tolist()
            if left == 0:
                obs = metadata_values(data.obs[obs_key].iloc[selected_rows]) if obs_key else data.obs_names[selected_rows].tolist()
                rows = [[label, *values] for label, values in zip(obs, rows)]
            st.session_state.matrix_clipboard = {"id": request["id"], "text": clipboard_tsv([*header, *rows])}
            st.rerun()
    elif request and request != viewport:
        st.session_state[state_key] = request
        st.rerun()


def _matrix_frame(data, rows, columns):
    return pd.DataFrame(
        _dense(data.X[rows, columns]),
        index=data.obs_names[rows],
        columns=data.var_names[columns],
    )


def _matplotlib_plotly_bytes(figure, *, redraw=None, **params):
    from scMM.i18n import localize_figure
    from scMM.plot.export import render_figure

    figure = localize_figure(figure, english_export=True)
    params.setdefault("title", figure.layout.title.text or "")
    return (redraw or render_figure)(figure, **params)


def _image_filename(key, file_format, *, figure=None, title=""):
    labels = {
        "preview_chromatogram": "TIC_EIC", "preview_ms1_spectrum": "MS1质谱图",
        "preview_cell_extraction": "细胞提取预览", "processed_summed_spectrum": "叠加质谱图",
        "cell_gate": "细胞圈门图", "qc_histogram": "质控分布图",
        "differential_volcano": "差异分析火山图", "differential_distribution": "差异特征分布图",
        "targeted_distribution": "靶向特征组间比较", "differential_heatmap": "差异特征热图",
        "correlation_heatmap": "特征相关性热图", "file_qc_heatmap": "文件质控热图",
        "numeric_association": "相关性图",
        "correlation_distribution": "特征相关系数分布图",
        "supervised_roc": "ROC", "supervised_latent": "监督学习得分图",
        "precision_recall": "PR曲线", "calibration": "校正曲线", "confusion_matrix": "混淆矩阵",
        "msms_mirror": "MSMS镜像谱", "annotation_coverage": "注释覆盖率", "annotation_categories": "注释物质类别",
        "annotation_cell_spectrum": "辅助注释叠加谱", "annotation_isotope_deconvolution": "同位素解卷积",
    }
    label = labels.get(key, key)
    if key.startswith(("processed_eic_", "processed_chrom_", "preview_chromatogram_", "preview_cell_extraction_")):
        label = "色谱图"
    if key.startswith("embedding_"):
        label = key.removeprefix("embedding_").removeprefix("X_").upper() + "降维图"
    parts = [label]
    if figure is not None:
        title = title or figure.layout.title.text or ""
        metadata = figure.layout.meta
        if isinstance(metadata, dict) and metadata.get("scmm_color_label"):
            parts.append(str(metadata["scmm_color_label"]))
        facets = [a.text for a in figure.layout.annotations or [] if re.match(r"(?:feature(?:_label)?|mz)\s*=", a.text or "", re.I)]
        parts.extend(facets[:3])
        if key == "preview_chromatogram":
            parts.extend(list(dict.fromkeys(trace.name for trace in figure.data if trace.name))[:4])
        if key in {"cell_gate", "numeric_association"}:
            parts.extend([figure.layout.xaxis.title.text or "X", figure.layout.yaxis.title.text or "Y"])
    if title and title != label:
        parts.append(title)
    name = html.unescape(re.sub(r"<[^>]*>", "", "_".join(parts)))
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = re.sub(r"\s+", " ", name).strip(" ._")[:140].rstrip(" ._")
    return f"SCMeTA_{name}.{file_format}"


def _save_image(st, payload, default_filename):
    from scMM.file.dialogs import choose_save_path

    try:
        selected = choose_save_path(default_filename, st.session_state.get("image_save_directory"))
        if not selected:
            return
        destination = Path(selected)
        handle = tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                handle.write(payload)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        st.session_state.image_save_directory = str(destination.parent)
        st.success(f"图片已保存至 {destination}")
    except Exception as exc:
        st.error(f"图片保存失败：{exc}")


def _heatmap_color_controls(st, figure, key, *, configured=False):
    from scMM.plot.heatmap import heatmap_limits, with_heatmap_limits

    vmin, vmax = heatmap_limits(figure)
    left, right = st.columns(2)
    limits = []
    for column, name, label, fallback in (
        (left, "vmin", "色标最小值（vmin）", vmin),
        (right, "vmax", "色标最大值（vmax）", vmax),
    ):
        value, help_text = _parameter(f"heatmap.{name}", None)
        default = value if configured and value is not None else fallback
        limits.append(column.number_input(label, value=float(default) if default is not None else None,
                                           format="%.6g", help=help_text, key=f"{key}_{name}"))
    return with_heatmap_limits(figure, *limits)


def _plotly_with_export(st, figure, key, *, container=None, height=None, render=True, redraw=None,
                        inline_export=False, zoom_constrained=False):
    """Render a chart and return the figure with its display settings applied."""
    from scMM.i18n import english_plot_label
    from scMM.plot.interaction import constrain_zoom
    if redraw is None and not zoom_constrained:
        constrain_zoom(figure)
    target = container or st
    is_heatmap = any(trace.type == "heatmap" for trace in figure.data)
    if is_heatmap:
        try:
            figure = _heatmap_color_controls(target, figure, f"{key}_color", configured=True)
        except ValueError as exc:
            target.error(str(exc))
            return
    if render:
        target.plotly_chart(figure, width="stretch", key=f"{key}_plotly", height=height or "content")
    opener = target.toggle if inline_export else target.button
    if not opener("图片导出", key=f"{key}_export_open"):
        return figure

    default_titles = {
        "preview_chromatogram": "TIC and EIC chromatograms",
        "preview_cell_extraction": "Cell extraction preview",
        "cell_gate": "Cell gating",
        "differential_distribution": "Differential feature distributions",
    }
    metadata = figure.layout.meta if isinstance(figure.layout.meta, dict) else {}
    default_title = metadata.get("scmm_export_title") or english_plot_label(figure.layout.title.text) or default_titles.get(key, "")

    def export_dialog():
        controls, preview = st.columns([1, 1.2])
        preview, render_button, save_button = figure_preview(preview)
        with controls:
            a, b = st.columns(2)
            file_format = a.selectbox("格式", ["svg", "png"], key=f"{key}_format")
            dpi = b.number_input("DPI", 72, 1200, 300, key=f"{key}_dpi")
            width = a.number_input("宽度（inch）", 2.0, 30.0, 8.0, .5, key=f"{key}_width")
            suggested_height = max(6., (figure.layout.height or 600) / 100) if redraw else 6.
            default_height = min(30., float(metadata.get("scmm_export_height", suggested_height)))
            height_value = b.number_input("高度（inch）", 2.0, 30.0, default_height, .5, key=f"{key}_height")
            font_family = a.selectbox("字体", ["Arial", "Times New Roman", "SimHei", "Microsoft YaHei", "sans-serif"], key=f"{key}_font")
            font_size = b.number_input("刻度字号", 6.0, 40.0, 10.0, 1.0, key=f"{key}_fontsize")
            title = st.text_input("标题", value=default_title, key=f"{key}_title")
            def common_axis_title(dimension):
                titles = {english_plot_label(figure.layout[name].title.text) or ""
                          for name in figure.layout if name.startswith(dimension + "axis")}
                return titles.pop() if len(titles) == 1 else ""
            xlabel = st.text_input("X 轴标题", value=english_plot_label(metadata.get("scmm_export_xlabel")) or common_axis_title("x"),
                                   key=f"{key}_xlabel")
            ylabel = st.text_input("Y 轴标题", value=english_plot_label(metadata.get("scmm_export_ylabel")) or common_axis_title("y"),
                                   key=f"{key}_ylabel")
            if redraw is None:
                with section(st, "点、线、分布与坐标细节"):
                    a, b = st.columns(2)
                    marker_size = a.number_input("点面积（pt²）", 0.1, 1000.0, 20.0, key=f"{key}_markersize")
                    line_width = b.number_input("线宽（pt）", 0.1, 20.0, 1.5, .1, key=f"{key}_linewidth")
                    markers = ["o", ".", "s", "^", "D", "x", "+"]
                    cell_frames = key.startswith(("processed_eic_", "preview_chromatogram_", "preview_cell_extraction_"))
                    marker = a.selectbox("点形状", markers, index=markers.index("x") if cell_frames else 0,
                                         key=f"{key}_marker")
                    alpha_default = .75 if isinstance(figure.layout.meta, dict) and figure.layout.meta.get("scmm_plot") == "volcano" else .8
                    alpha = b.number_input("透明度", .05, 1.0, alpha_default, .05, key=f"{key}_alpha")
                    active_color = None
                    if key == "cell_gate" and figure.layout.meta.get("scmm_color_label") == "status":
                        active_color = a.color_picker("active 细胞颜色", value="#2563eb", key=f"{key}_active_color")
                    cmap_options = ["viridis", "plasma", "inferno", "magma", "cividis", "turbo", "RdBu", "RdBu_r", "Spectral", "Spectral_r", "coolwarm", "tab20"]
                    original_cmap = (figure.layout.meta or {}).get("scmm_cmap", "viridis") if isinstance(figure.layout.meta, dict) else "viridis"
                    cmap_index = next((i for i, name in enumerate(cmap_options) if name.lower() == str(original_cmap).lower()), 0)
                    cmap = a.selectbox("cmap", cmap_options, index=cmap_index, key=f"{key}_cmap")
                    jitter = b.number_input("散点水平抖动", 0.0, .5, .08, .01, key=f"{key}_jitter")
                    violin_width = a.number_input("小提琴/箱体宽度", .1, 1.5, .75, .05, key=f"{key}_violin_width")
                    bins = b.number_input("直方图箱数", 5, 500, 40, key=f"{key}_bins")
                    label_size = a.number_input("轴标题与标注字号", 6, 40, 10, key=f"{key}_label_size")
                    annotation_size = None
                    if isinstance(figure.layout.meta, dict) and figure.layout.meta.get("scmm_plot") == "volcano":
                        annotation_size = b.number_input("火山图标注字号（pt）", 6., 48.,
                                                        float(figure.layout.meta.get("scmm_volcano_annotation_size", 10.)),
                                                        key=f"{key}_annotation_size")
                    if isinstance(figure.layout.meta, dict) and figure.layout.meta.get("scmm_plot") == "correlation_distribution":
                        annotation_size = b.number_input("相关图标注字号（pt）", 6., 48.,
                                                        float(figure.layout.meta.get("scmm_annotation_size", 10.)),
                                                        key=f"{key}_annotation_size")
                    title_size = b.number_input("标题字号", 6, 48, 12, key=f"{key}_title_size")
                    legend_size = a.number_input("图例字号", 6, 40, 9, key=f"{key}_legend_size")
                    legend_location = b.selectbox("图例位置", ["best", "upper right", "upper left", "lower right", "lower left"], key=f"{key}_legend_location")
                    scales = ["linear", "log", "symlog"]
                    xscale = a.selectbox("X 轴尺度", scales, index=int(figure.layout.xaxis.type == "log"), key=f"{key}_xscale")
                    yscale = b.selectbox("Y 轴尺度", scales, index=int(figure.layout.yaxis.type == "log"), key=f"{key}_yscale")
                    xlim = ylim = None
                    if a.checkbox("指定 X 轴范围", key=f"{key}_xlim_on"):
                        xlim = (a.number_input("X 最小值", value=0.0, key=f"{key}_xmin"), a.number_input("X 最大值", value=1.0, key=f"{key}_xmax"))
                    if b.checkbox("指定 Y 轴范围", key=f"{key}_ylim_on"):
                        ylim = (b.number_input("Y 最小值", value=0.0, key=f"{key}_ymin"), b.number_input("Y 最大值", value=1.0, key=f"{key}_ymax"))
                    grid = a.checkbox("网格", value=False, key=f"{key}_grid")
                    legend = b.checkbox("图例", value=figure.layout.showlegend is not False, key=f"{key}_legend")
                distribution_kind = distribution_colors = significance_mode = None
                if metadata.get("scmm_plot") == "distribution":
                    original_kind = next((trace.type for trace in figure.data if trace.type in {"violin", "box"}), "violin")
                    distribution_kind = st.selectbox("重绘分布图类型", ["violin", "box"],
                                                     index=int(original_kind == "box"),
                                                     format_func=lambda kind: "小提琴图" if kind == "violin" else "箱线图",
                                                     key=f"{key}_distribution_kind")
                    distribution_colors, significance_mode = _distribution_controls(
                        st, list(metadata["scmm_distribution_colors"]), f"{key}_export",
                        colors=metadata["scmm_distribution_colors"], mode=metadata["scmm_significance_mode"])
                params = dict(width=width, height=height_value, dpi=dpi, font_family=font_family,
                              font_size=font_size, title=title, xlabel=xlabel, ylabel=ylabel, cmap=cmap,
                              marker_size=marker_size, alpha=alpha, line_width=line_width, grid=grid,
                              legend=legend, marker=marker, jitter=jitter, violin_width=violin_width,
                              bins=bins, label_size=label_size, title_size=title_size, legend_size=legend_size,
                              legend_location=legend_location, xscale=xscale, yscale=yscale, xlim=xlim, ylim=ylim,
                              annotation_size=annotation_size, active_color=active_color,
                              distribution_kind=distribution_kind, distribution_colors=distribution_colors,
                              significance_mode=significance_mode)
            else:
                a, b = st.columns(2)
                palette = ["viridis", "plasma", "magma", "RdBu_r", "Spectral_r", "coolwarm", "tab20"]
                if metadata.get("scmm_density_style") == "Contour":
                    from scMM.plot.density import CONTOUR_PALETTES

                    palette = CONTOUR_PALETTES
                original = metadata.get("scmm_cmap", "viridis")
                cmap = original
                spectrum = metadata.get("scmm_plot") == "cell_spectrum"
                if not spectrum and (key != "numeric_association" or metadata.get("scmm_density_style")):
                    cmap = a.selectbox("cmap", palette, index=palette.index(original) if original in palette else 0,
                                       key=f"{key}_cmap")
                params = dict(width=width, height=height_value, dpi=dpi, font_family=font_family,
                              font_size=font_size, title=title, xlabel=xlabel, ylabel=ylabel, cmap=cmap,
                              xlim=None, ylim=None, marker_size=20, alpha=.8)
                if spectrum:
                    params["line_color"] = a.color_picker("谱峰颜色", "#2563eb", key=f"{key}_line_color")
                    params["line_width"] = b.number_input("线宽（pt）", .1, 20., .9, .1, key=f"{key}_linewidth")
                if metadata.get("scmm_trend_colors"):
                    line, point = metadata["scmm_trend_colors"]
                    params["line_width"] = b.number_input("线宽（pt）", .1, 20., 1.5, .1, key=f"{key}_linewidth")
                    params["line_color"] = a.color_picker("趋势线颜色", line, key=f"{key}_export_line")
                    params["point_color"] = point
                    if metadata.get("scmm_overlay_points") or metadata.get("scmm_trend_style") == "Scatter":
                        params["point_color"] = b.color_picker("散点颜色", point, key=f"{key}_export_points")
                    elif key == "trend_cluster_panels":
                        params["point_color"] = b.color_picker("成员曲线颜色", point, key=f"{key}_export_points")
                if key == "numeric_association":
                    params["line_width"] = b.number_input("线宽（pt）", .1, 20., 1.5, .1, key=f"{key}_linewidth")
                    params["legend"] = a.checkbox("图例", value=any(trace.showlegend for trace in figure.data),
                                                  key=f"{key}_legend")
                    params["grid"] = b.checkbox("网格", value=True, key=f"{key}_grid")
                    if metadata.get("scmm_overlay_points"):
                        params["marker"] = a.selectbox("点形状", ["o", ".", "s", "^", "D", "x", "+"], key=f"{key}_marker")
                        params["alpha"] = b.number_input("透明度", .05, 1., .6, .05, key=f"{key}_alpha")
                if (metadata.get("scmm_overlay_points") or metadata.get("scmm_trend_style") == "Scatter"
                        or key in {"shap_dependence", "shap_beeswarm"}):
                    params["marker_size"] = a.number_input("点面积（pt²）", .1, 1000., 20., key=f"{key}_markersize")
                if key in {"shap_dependence", "shap_beeswarm"}:
                    params["alpha"] = b.number_input("透明度", .05, 1., .8, .05, key=f"{key}_alpha")
            export_figure = figure
            if is_heatmap:
                try:
                    export_figure = _heatmap_color_controls(st, figure, f"{key}_export_color")
                except ValueError as exc:
                    st.error(str(exc))
                    return
            signature = repr(params) + file_format + export_figure.to_json()
            cache_key = f"{key}_matplotlib_preview"
            if render_button.button("预览", key=f"{key}_preview", type="primary", width="stretch"):
                try:
                    png = _matplotlib_plotly_bytes(export_figure, redraw=redraw, file_format="png", **params)
                    payload = png if file_format == "png" else _matplotlib_plotly_bytes(
                        export_figure, redraw=redraw, file_format="svg", **params)
                    st.session_state[cache_key] = dict(signature=signature, png=png, payload=payload)
                except Exception as exc:
                    st.error(f"重绘失败：{exc}")
            cached = st.session_state.get(cache_key, {})
            current = cached.get("signature") == signature
            if save_button.button("下载", disabled=not current, key=f"{key}_download", width="stretch"):
                filename = _image_filename(key, file_format, figure=figure, title=title)
                _save_image(st, cached["payload"], filename)
        with preview:
            if current:
                st.image(cached["png"], width="stretch")
            else:
                st.caption("调整参数后点击预览，再下载对应图像。SVG 保留可编辑文字。")

    if inline_export:
        export_dialog()
    else:
        persistent_dialog(st, "图片设置与预览", width="large")(export_dialog)()
    return figure


def _plot_embedding(
    st,
    data,
    key,
    color_mode,
    color_key,
    feature,
    cmap,
    categorical_palette,
    color_scale="linear",
    linthresh=1.0,
    *,
    chart_key=None,
    dimensions=None,
    axis_labels=None,
):
    import plotly.express as px
    from scMM.plot.diagnostics import color_coordinates

    values = np.asarray(data.obsm[key])
    if values.shape[1] == 0:
        st.info("此结果没有可绘制的成分。")
        return
    dimensions = list(range(min(2, values.shape[1]))) if dimensions is None else dimensions
    one_dimension = len(dimensions) == 1
    y = np.random.default_rng(42).uniform(-.12, .12, len(values)) if one_dimension else values[:, dimensions[1]]
    frame = pd.DataFrame(
        {"dimension 1": values[:, dimensions[0]], "dimension 2": y},
        index=data.obs_names,
    )
    color = None
    if color_mode == "obs":
        color = color_key
        frame[color] = data.obs[color_key].to_numpy()
    elif color_mode == "feature":
        color = f"intensity: {feature}"
        frame[color] = _dense(data[:, feature].X).ravel()
    row_column = "__scmm_row"
    while row_column in frame.columns:
        row_column += "_"
    frame[row_column] = np.arange(data.n_obs)
    if data.uns.get("analysis_source_files") is not None:
        frame = frame.loc[data.cell_keep_mask()]
    continuous = color is not None and pd.api.types.is_numeric_dtype(frame[color])
    valid = np.ones(len(frame), dtype=bool)
    plot_color = color
    if continuous and color_scale != "linear":
        frame["__scaled_color"] = color_coordinates(frame[color].to_numpy(dtype=float), color_scale, linthresh)
        valid = np.isfinite(frame["__scaled_color"].to_numpy())
        plot_color = "__scaled_color"
    figure = px.scatter(
        frame.loc[valid],
        x="dimension 1",
        y="dimension 2",
        color=plot_color,
        hover_name=frame.index[valid],
        custom_data=[row_column],
        hover_data={color: True, "__scaled_color": False} if continuous and color_scale != "linear" else None,
        render_mode="webgl",
        color_continuous_scale=cmap,
        color_discrete_sequence=getattr(
            px.colors.qualitative,
            categorical_palette,
        ),
    )
    if continuous:
        raw_values = frame.loc[valid, color].to_numpy(dtype=float)
        for trace in figure.data:
            trace.meta = {"scmm_color_values": raw_values.tolist()}
        if len(raw_values) and color_scale != "linear":
            raw_ticks = np.geomspace(raw_values.min(), raw_values.max(), 5) if color_scale == "log10" else np.linspace(raw_values.min(), raw_values.max(), 7)
            raw_ticks = np.unique(raw_ticks)
            figure.update_coloraxes(colorbar=dict(title=f"{color} ({color_scale})",
                                                  tickvals=color_coordinates(raw_ticks, color_scale, linthresh),
                                                  ticktext=[f"{value:.4g}" for value in raw_ticks]))
        if not valid.all():
            gray = px.scatter(frame.loc[~valid], x="dimension 1", y="dimension 2", hover_name=frame.index[~valid],
                              hover_data=[color], custom_data=[row_column])
            for trace in gray.data:
                trace.marker.color = "#b8b8b8"
                trace.name = "非正值 / 缺失值" if color_scale == "log10" else "缺失值"
                trace.showlegend = True
                figure.add_trace(trace)
            st.caption("log10 上色仅对正值有效；非正值和缺失值以灰色显示。" if color_scale == "log10" else "缺失值以灰色显示。")
    method = key.removeprefix("X_").lower()
    if method == "palantir_diffusion":
        export_title = "Palantir diffusion embedding"
    elif method in {"pca", "umap", "tsne", "isomap", "diffmap"}:
        export_title = f"{method.upper()} embedding"
    else:
        export_title = "2D embedding"
    figure.update_layout(meta={"scmm_color_scale": color_scale if continuous else "linear", "scmm_linthresh": linthresh,
                               "scmm_color_label": color, "scmm_cmap": cmap, "scmm_export_title": export_title})
    if axis_labels is not None:
        figure.update_xaxes(title_text=axis_labels[0])
        if not one_dimension:
            figure.update_yaxes(title_text=axis_labels[1])
    if one_dimension:
        figure.update_yaxes(title_text="", showticklabels=False, showgrid=False, zeroline=False)
    figure.update_layout(height=650, margin=dict(l=10, r=10, t=30, b=10))
    name = chart_key or f"embedding_{_safe_filter_suffix(key, 'embedding')}"
    if not hasattr(st, "plotly_chart"):
        return _plotly_with_export(st, figure, name)
    from scMM.cell_view import inspect_embedding
    inspect_embedding(st, data, figure, name)
    _plotly_with_export(st, figure, name, render=False, zoom_constrained=True)


def _mass_axis_downloads(st, name, payload, *, key):
    from scMM.file.mass_axis import mass_axis_csv

    stem = re.sub(r"[^\w.-]+", "_", str(name)).strip(" .") or "MS1"
    left, right = st.columns(2)
    left.download_button(
        "下载叠加谱（CSV）",
        data=lambda: mass_axis_csv(payload["mz"], payload["intensity"]),
        file_name=f"{stem}_summed_spectrum.csv", mime="text/csv",
        key=f"{key}_summed_spectrum_csv", on_click="ignore",
    )
    candidates = payload.get("candidate_mz", ())
    retained = payload.get("retained_feature_mz", ())
    choices = {}
    if len(candidates):
        choices["提峰候选 m/z"] = candidates
    if len(retained):
        choices["最终保留 m/z"] = retained
    if choices:
        selected = right.selectbox("m/z 清单内容", list(choices), key=f"{key}_mz_download_kind")
        suffix = "candidate" if selected == "提峰候选 m/z" else "retained"
        right.download_button(
            "下载 m/z 清单（CSV）", data=lambda: mass_axis_csv(choices[selected]),
            file_name=f"{stem}_{suffix}_mz.csv", mime="text/csv",
            key=f"{key}_mz_axis_csv", on_click="ignore",
        )


def _data_file_tools(st, data):
    _file_label_tool(st, data)
    spectra = data.uns.get("summed_spectra", {})
    if spectra:
        with section(st, "下载提峰结果"):
            name = st.selectbox("叠加谱来源", list(spectra), key="data_spectrum_download_source")
            _mass_axis_downloads(st, name, spectra[name], key="data")
            if "candidate_mz_union" in data.uns:
                from scMM.file.mass_axis import mass_axis_csv

                st.download_button("下载候选 m/z 并集（CSV）", lambda: mass_axis_csv(data.uns["candidate_mz_union"]),
                                   "candidate_mz_union.csv", "text/csv", key="data_download_mz_union", on_click="ignore")


def _show_data_result(state, data, path, source):
    state.update(data=data, h5ad_path=path, result_source=source, open_data_results=True, data_result_notified=False,
                 preview_chrom=None, preview_spectrum=None, preview_cells=None,
                 last_preview_path="", preview_locations={}, preview_sections={}, saved_signal_views={})
    for key in ("preview_selected_source", "preview_source_file", "preview_path", "preview_view",
                "preview_tic_sections", "preview_events_sections", "preview_frame_target"):
        state.pop(key, None)


def _data_view(st):
    from scMM.i18n import tr

    state = st.session_state
    labels = ["文件处理", "结果查看"]
    if state.pop("open_data_results", False):
        state.data_view = tr(labels[1])
        state.preview_view = tr("TIC / EIC" if state.data.uns.get("eic_preview") else "处理后叠加谱 / 特征")
    elif state.get("data_view") not in [tr(label) for label in labels]:
        state.data_view = tr(labels[int(state.get("data_results_active", False))])
    editor, results = st.tabs(labels, key="data_view", on_change="rerun")
    state.data_results_active = results.open
    return editor, results


def _result_heading(st, data):
    from scMM.i18n import tr

    summary, back = st.columns([5, 1.2], vertical_alignment="center")
    if data is None:
        summary.caption("选择原始质谱文件查看 TIC、EIC、MS1 质谱及细胞脉冲。")
    else:
        count = len(data.uns.get("files", {}))
        if not count and "source_file" in data.obs:
            count = data.obs["source_file"].nunique()
        source = st.session_state.get("result_source") or data.uns.get("file_meta", {}).get("name", "")
        summary.caption(tr("{0} · {1} 个源文件 · {2} 个细胞 · {3} 个特征").format(
            source or tr("当前数据"), count or "—", f"{data.n_obs:,}", f"{data.n_vars:,}"))
    back.button("返回文件处理", key="back_to_processing", width="stretch",
                on_click=lambda: st.session_state.update(data_view=tr("文件处理")))


def page_data():
    import streamlit as streamlit
    from scMM.i18n import localize
    st = localize(streamlit)

    st.header("数据导入与峰提取")
    editor, results = _data_view(st)
    if results.open:
        with results:
            _result_heading(st, st.session_state.data)
            page_preview()
    else:
        with editor:
            _processing_editor(st)


def _processing_editor(st):
    from scMM.processing_graph import DEFAULT_WORKFLOW_TEMPLATE

    for key, value in st.session_state.pop("workflow_widget_snapshot", {}).items():
        st.session_state[key] = value

    st.caption("选择数据文件或文件夹开始分析，也可打开已有结果。")
    _pipeline_status(st)
    terminal = _terminal(st)
    data = st.session_state.data

    modes = {
        "加载已有 H5AD": "h5ad",
        "处理单个 mzML / mzXML / RAW 文件": "single",
        "批量文件 / 文件夹": "batch",
    }
    configured_mode, mode_help = _parameter("data.input_mode", next(iter(modes)))
    configured_mode = str(configured_mode).replace("批量目录：", "批量文件 / 文件夹：", 1)
    legacy_batch_templates = {
        "批量文件 / 文件夹：统一质量轴（先累加所有文件，再用共同 m/z 特征提取）": "all",
        "批量文件 / 文件夹：独立质量轴（每个文件单独寻峰，再按 ppm 合并并保留特有峰）": "independent",
    }
    default_template = legacy_batch_templates.get(configured_mode, DEFAULT_WORKFLOW_TEMPLATE)
    if configured_mode in legacy_batch_templates:
        configured_mode = "批量文件 / 文件夹"
    configured_mode = st.session_state.get("formal_input_mode", configured_mode)
    mode_index = list(modes).index(configured_mode) if configured_mode in modes else 0
    label = st.radio("输入模式", list(modes), index=mode_index, help=mode_help, key="data_input_mode_widget", horizontal=True)
    mode = modes[label]
    batch = mode == "batch"
    browse, path_field, action = st.columns([2.4 if batch else 1.35, 4, 1.4], vertical_alignment="bottom")
    if browse.button("📁 选择文件夹或多个质谱文件" if batch else "📄 选择文件", width="stretch"):
        _browse_data_inputs(st) if batch else _browse(st, "file", "input_path")
    if batch:
        input_path = path_field.text_area("已选择路径（每行一个文件或文件夹）", key="input_path",
                                          help=_parameter("data.input_path", "")[1], height=88)
    else:
        input_path = path_field.text_input("已选择路径", key="input_path", help=_parameter("data.input_path", "")[1])

    st.session_state.formal_input_mode = label
    st.session_state.formal_input_path = input_path
    if mode == "h5ad":
        uploaded = st.file_uploader("也可以从浏览器上传 H5AD", type=["h5ad"], help=_parameter("data.upload_h5ad", None)[1])

        def load_h5ad(progress):
            progress(0.15, "Reading H5AD")
            from scMM.file.data import CyESIData

            if uploaded is not None:
                with tempfile.NamedTemporaryFile(suffix=".h5ad", delete=False) as handle:
                    handle.write(uploaded.getbuffer())
                    temporary = Path(handle.name)
                try:
                    result = CyESIData.read(temporary)
                finally:
                    temporary.unlink(missing_ok=True)
            else:
                if not input_path:
                    raise ValueError("请选择 H5AD 文件")
                result = CyESIData.read(input_path)
            progress(0.9, f"Loaded {result.n_obs} cells × {result.n_vars} features")
            return result

        if action.button("加载 H5AD", type="primary", width="stretch"):
            source_path = str(Path(input_path).expanduser().resolve()) if input_path and uploaded is None else None
            source = uploaded.name if uploaded else source_path
            result = _execute(st, terminal, "加载 H5AD", load_h5ad, "data",
                              on_success=lambda result: _show_data_result(st.session_state, result, source_path, source))
            if result is not None:
                st.rerun()
        if data is not None:
            _data_file_tools(st, data)
        return

    from scMM.file._acceleration import require_gui_kernels
    from scMM.trim_ui import input_snapshot, render_trim_tool
    from scMM.workflow_ui import render_processing_workflow

    fallback, output_help = _parameter("data.output_path", "results/SCMeTA_result.h5ad")
    crop_paths = [p.strip().strip('"') for p in input_path.splitlines() if p.strip()]
    snapshot = input_snapshot(crop_paths if batch else crop_paths[:1])
    sources = snapshot[0]
    output_default = str(sources[0].with_suffix(".h5ad") if sources else Path(fallback).expanduser().resolve())
    state = st.session_state
    if not state.get("processing_output_manual", False):
        state.processing_output_path = output_default
    elif "processing_output_path" not in state:
        state.processing_output_path = state.get("formal_output_path", output_default)
    def mark_output_path():
        state.processing_output_manual = True

    graph, assets = render_processing_workflow(
        st, crop_paths, batch=batch, parameter=_parameter, acquisition_defaults=_acquisition_defaults,
        default_template=default_template if batch else DEFAULT_WORKFLOW_TEMPLATE, snapshot=snapshot,
    )
    options, crop = st.columns(2, gap="medium")
    with crop:
        file_ranges = render_trim_tool(st, crop_paths, terminal, snapshot=snapshot)
        state.formal_file_ranges = file_ranges
    with section(options, "输出与运行设置"):
        output_tools, output_reset = st.columns(2)
        if output_tools.button("📁 选择 H5AD 输出文件夹"):
            _browse_h5ad_output(st)
        if state.get("processing_output_manual") and output_reset.button("恢复默认输出路径", key="processing_output_reset"):
            state.processing_output_manual = False
            state.processing_output_path = output_default
        output_path = st.text_input("H5AD 输出路径", key="processing_output_path", help=output_help,
                                    on_change=mark_output_path)
        state.formal_output_path = output_path
        metadata_default, metadata_help = _parameter("data.metadata_path", "")
        metadata = st.text_input("样本元数据 CSV（可选）", value=state.get("formal_metadata_csv", str(metadata_default)),
                                 key="data_metadata_csv", help=metadata_help)
        state.formal_metadata_csv = metadata
        try:
            require_gui_kernels()
            ready = True
        except RuntimeError:
            ready = False
            st.error("峰提取组件缺失或版本过旧。请关闭软件并运行 setup_scmm.cmd，便携版请重新完整解压最新安装包。")

    def process(progress):
        from scMM.background import run_processing_job
        from scMM.workflows import ProcessingConfig

        if not input_path.strip():
            raise ValueError("请选择输入文件或目录")
        config = ProcessingConfig(
            input_path=crop_paths if batch else crop_paths[0],
            output_path=output_path,
            metadata_path=metadata,
            file_ranges=file_ranges,
            reference_mz=[],
            parallel_workers=1,
            backend="native",
        )
        return run_processing_job(config, workflow=graph, workflow_assets=assets, progress_callback=progress)

    if action.button("开始峰提取", type="primary", width="stretch", disabled=not ready or bool(state.get("workflow_plugin_error"))):
        result = _execute(st, terminal, "CyESI 峰提取", process, "data", workflow=graph,
                          on_success=lambda result: _show_data_result(st.session_state, result[0],
                                                                      str(result[1].resolve()), str(result[1])))
        if result is not None:
            st.rerun()

    from scMM import plugin_ui
    plugin_ui.sections(st, "data", "extraction")
    if data is not None:
        _data_file_tools(st, data)

def _preview_source_paths(state):
    from scMM.file.acquisition import resolve_ms_files

    data = state.data
    files = {}
    if data is not None:
        excerpt = data.uns.get("eic_preview", {})
        if excerpt.get("source_file"):
            files[excerpt["source_file"]] = excerpt.get("source_path", "")
        for name, metadata in data.uns.get("files", {}).items():
            files[name] = metadata.get("path") or files.get(name, "")
        if "source_file" in data.obs:
            for name in data.obs["source_file"].dropna().unique():
                files.setdefault(str(name), "")
    if not files:
        paths = [p.strip().strip('"') for p in state.get("input_path", "").splitlines() if p.strip()]
        files = {str(path): str(path) for path in resolve_ms_files(paths)}
    return files


def _preview_source(st):
    state = st.session_state
    files = _preview_source_paths(state)
    if files:
        source, field, browse = st.columns([1.3, 2, 1.2], vertical_alignment="bottom")
        previous = state.get("preview_selected_source", _parameter("preview.directory_file", "")[0])
        if target := state.get("preview_frame_target"):
            matches = [name for name in files if Path(name).name.casefold() == Path(target[0]).name.casefold()]
            if matches:
                state.preview_source_file = matches[0]
        selected = source.selectbox("来源文件", list(files), key="preview_source_file",
                                    index=list(files).index(previous) if previous in files else 0)
        if previous != selected or not state.get("preview_path"):
            state.preview_path = state.get("preview_locations", {}).get(selected, files[selected])
        state.preview_selected_source = selected
    else:
        field, browse = st.columns([3, 1.2], vertical_alignment="bottom")
    if browse.button("重新定位原始文件" if files else "📄 选择质谱文件", width="stretch"):
        _browse(st, "file", "preview_path")
    path = field.text_input("预览文件", key="preview_path", help=_parameter("preview.file", "")[1])
    state.last_preview_path = path
    if files:
        if not path or not Path(path).exists():
            st.info("请重新定位原始质谱文件后读取。已保存的预览和质控结果仍可查看。")
            return ""
        if Path(path).name.casefold() == Path(selected).name.casefold():
            state.setdefault("preview_locations", {})[selected] = path
    return path


def _preview_workflow_eic(st, data):
    from scMM.processing_graph import (
        EIC_DEFAULTS, OVERLAP_DEFAULTS, PRESET_EIC_SETTINGS, execution_order, feature_eic_settings, feature_path,
        upgrade_pulse_settings,
    )

    graph = st.session_state.get("workflow_graph")
    source_name = Path(st.session_state.get("preview_path", "")).name
    files = data.uns.get("files", {}) if data is not None else {}
    if source_name and files and source_name not in files:
        data = None
    if data is not None and (data.uns.get("processing_workflow") or st.session_state.get("h5ad_path")
                             or str(st.session_state.get("input_path", "")).lower().endswith(".h5ad")):
        graph = None
    saved_frames, saved_eic = {}, {}
    if graph is None and data is not None:
        processing = data.uns.get("processing", {})
        for key in (*OVERLAP_DEFAULTS, "ppm_tol", "cell_region", "feature_aggregation", "reference_mode"):
            if key in processing:
                value = processing[key]
                if key == "overlap_interference_mz" and not isinstance(value, str):
                    value = ", ".join(map(str, np.atleast_1d(value)))
                saved_eic[key] = value.item() if isinstance(value, np.generic) else value
        if "mz_range" in processing:
            saved_frames["mz_min"], saved_frames["mz_max"] = processing["mz_range"]
        for key in ("resolution", "centroid_profile"):
            if key in processing:
                saved_frames[key] = processing[key]
        if "lockmass" in data.uns:
            saved_frames["lockmass"] = data.uns["lockmass"].get("parameters")
    try:
        if graph is None and data is not None and (saved := data.uns.get("processing_workflow")):
            graph = json.loads(saved)
        if graph is not None:
            graph = upgrade_pulse_settings(graph)
            eic, frames = feature_eic_settings(graph)
            plan = execution_order(graph)
            nodes = {node["id"]: (node, inputs) for node, inputs in plan}
            denoise, inputs, *_ = feature_path(plan)
            cells, _ = nodes[inputs["cells"]]

            def setting(node, key):
                effective = graph.get("effective_node_parameters", {}).get(node["id"], {})
                return effective.get(key, node.get("parameters", {}).get(key, eic.get(key)))

            if aggregation := setting(denoise, "feature_aggregation"):
                eic["feature_aggregation"] = aggregation
            if cells["kind"] == "cells":
                eic["reference_mode"] = setting(cells, "reference_mode") or "union"

            def upstream(key):
                node, ports = nodes[key]
                if node["kind"] == "cells":
                    yield node
                elif node["kind"] == "cell_logic":
                    for port in ("a", "b"):
                        yield from upstream(ports[port])

            branches = list(upstream(inputs["cells"]))
            effective = graph.get("effective_node_parameters", {})
            channels = {}
            for branch in branches:
                signal, _ = nodes[nodes[branch["id"]][1]["eic"]]
                if signal["kind"] == "reference_signal":
                    channels[branch["id"]] = {
                        "signal": {**signal["parameters"], **effective.get(signal["id"], {})},
                        "cells": {**branch["parameters"], **effective.get(branch["id"], {})},
                        "feature_snr": setting(denoise, "feature_snr"),
                    }
            if channels:
                eic["reference_branches"] = channels
            regions = {setting(branch, "cell_region") for branch in branches}
            if len(regions) > 1:
                eic["cell_region"] = "combined"
            elif regions and None not in regions:
                eic["cell_region"] = regions.pop()
            return {**EIC_DEFAULTS, **eic}, {**saved_frames, **frames}
    except (ValueError, KeyError, TypeError):
        pass
    return {**EIC_DEFAULTS, **PRESET_EIC_SETTINGS, **saved_eic}, saved_frames


def _preview_tabs(st, labels, key, *, plugins=False):
    from scMM import plugin_ui
    from scMM.i18n import tr

    state = st.session_state
    active = state.setdefault("preview_sections", {})
    if key not in state or (not plugins and state[key] not in [tr(label) for label in labels]):
        state[key] = tr(active.get(key, labels[0]))
    if plugins:
        tabs = plugin_ui.tabs(st, "preview", labels, key=key, on_change="rerun")
    else:
        tabs = st.tabs(labels, key=key, on_change="rerun")
    for label, tab in zip(labels, tabs):
        if tab.open:
            active[key] = label
    return tabs


def page_preview():
    import streamlit
    from scMM import plugin_ui
    from scMM.eic_ui import processed_eic_panel, lockmass_report
    from scMM.i18n import localize

    st = localize(streamlit)
    data = st.session_state.data
    tic_tab, spectrum_tab, cell_tab, processed_tab, lockmass_tab = _preview_tabs(
        st, ["TIC / EIC", "MS1 质谱", "细胞提取预览", "处理后叠加谱 / 特征", "Lockmass 质控"],
        "preview_view", plugins=True,
    )
    if processed_tab.open:
        with processed_tab:
            _processed_spectrum(st, data)
            plugin_ui.sections(st, "preview", "processed")
        return
    if lockmass_tab.open:
        with lockmass_tab:
            lockmass_report(st, data)
            plugin_ui.sections(st, "preview", "lockmass")
        return
    if not (tic_tab.open or spectrum_tab.open or cell_tab.open):
        return

    terminal = _terminal(st)
    if spectrum_tab.open:
        with spectrum_tab:
            _raw_spectrum(st, data, _preview_source(st), terminal)
            plugin_ui.sections(st, "preview", "spectrum")
        return

    if data is not None and data.uns.get("eic_preview"):
        parent = tic_tab if tic_tab.open else cell_tab
        key = "preview_tic_sections" if tic_tab.open else "preview_events_sections"
        with parent:
            saved, query = _preview_tabs(st, ["已处理信号", "读取与预览"], key)
            if saved.open:
                with saved:
                    processed_eic_panel(st, data, chromatogram=tic_tab.open)
            else:
                with query:
                    st.caption("临时重算 · 当前结果保持不变。")
                    draw = _raw_chromatogram if tic_tab.open else _raw_cells
                    draw(**_preview_options(st, terminal))
            plugin_ui.sections(st, "preview", "chromatogram" if tic_tab.open else "cells")
    else:
        if data is not None:
            st.caption("临时重算 · 当前结果保持不变。")
        options = _preview_options(st, terminal)
        with tic_tab:
            _raw_chromatogram(**options)
            plugin_ui.sections(st, "preview", "chromatogram")
        with cell_tab:
            _raw_cells(**options)
            plugin_ui.sections(st, "preview", "cells")


def _preview_options(st, terminal):
    path = _preview_source(st)
    _acquisition_defaults(st, [path] if path else [], "cell_preview", {
        "mz_min": "preview.processing_mz_min", "mz_max": "preview.processing_mz_max",
        "resolution": "preview.resolution"})
    c1, c2 = st.columns(2)
    exclude_default, _ = _parameter("data.exclude_ms2", True)
    data = st.session_state.data
    workflow_eic, workflow_frames = _preview_workflow_eic(st, data)
    value, help_text = _parameter("preview.ppm", 10.0)
    ppm = c2.number_input("EIC ppm", 0.01, 1000.0, float(workflow_eic.get("ppm_tol", value)), help=help_text)
    processing = data.uns.get("processing", {}) if data is not None else {}
    if "ms_levels" in processing or "ms_level" in processing:
        exclude_default = 2 not in processing.get("ms_levels", [processing.get("ms_level")])
    exclude_ms2 = c1.checkbox("排除 MS2 帧", value=st.session_state.get("data_exclude_ms2", bool(exclude_default)),
                              key="preview_exclude_ms2", help="适用于 TIC、EIC 和细胞提取预览。")
    return dict(st=st, terminal=terminal, path=path, workflow_eic=workflow_eic, workflow_frames=workflow_frames,
                exclude_ms2=exclude_ms2, ppm=ppm)


def _raw_chromatogram(st, terminal, path, workflow_eic, workflow_frames, exclude_ms2, ppm):
    from scMM.analysis import chromatogram_preview
    from scMM.eic_ui import chromatogram_figure, frame_chart
    from scMM.i18n import tr
    from scMM.processing_graph import EIC_DEFAULTS
    from scMM.workflow_ui import FIELDS, _field, eic_fields, eic_more_settings, reference_input, is_ion_signal
    from scMM.workflows import parse_reference_mz

    preview_ref_default, preview_ref_help = _parameter("preview.eic_mz", st.session_state.get("extraction_reference", "734.5929"))
    if branches := workflow_eic.get("reference_branches"):
        preview_ref_default = ", ".join(str(entry["signal"]["reference_mz"]) for entry in branches.values()
                                        if is_ion_signal(entry["signal"]) and "reference_mz" in entry["signal"])
    tic_references = reference_input(st, "preview_references", preview_ref_default,
                                     label="EIC m/z（逗号分隔）", help_text=preview_ref_help)
    eic_settings = {name: workflow_eic[name] for name in EIC_DEFAULTS}
    if "algorithms" in workflow_eic:
        eic_settings["algorithms"] = deepcopy(workflow_eic["algorithms"])
    eic_settings.update(prominence_ratio=workflow_eic.get("prominence_ratio"),
                        peak_distance=workflow_eic.get("peak_distance", 3))
    eic_resolution = float(workflow_frames.get("resolution", st.session_state.cell_preview_resolution))
    eic_bounds = ((float(workflow_frames["mz_min"]), float(workflow_frames["mz_max"]))
                  if "mz_min" in workflow_frames and "mz_max" in workflow_frames else None)
    centroid_profile = workflow_frames.get("centroid_profile")
    eic_lockmass = workflow_frames.get("lockmass")
    custom = st.checkbox("自定义 EIC 计算方法", key="preview_custom_eic",
                         help="默认沿用数据导入流程的特征 EIC 提取设置。")
    if custom:
        fields = eic_fields(st, eic_settings, "preview_eic", _parameter)
        for name in fields:
            if name != "ppm_tol":
                eic_settings[name] = _field(st, name, eic_settings[name], f"preview_eic_{name}", _parameter)
        eic_resolution = st.number_input("分辨率 @ m/z 200", 100., 2_000_000., eic_resolution,
                                         key="preview_eic_resolution")
        eic_more_settings(st, eic_settings, "preview_eic", _parameter)
    else:
        algorithm = eic_settings.get("algorithms", {}).get("eic")
        method = algorithm["id"] if algorithm else tr(FIELDS["extraction_method"][3][eic_settings["extraction_method"]])
        if not algorithm and eic_settings["extraction_method"] == "centroid":
            method = tr(FIELDS["centroid_match"][3][eic_settings["centroid_match"]])
            if eic_settings["reuse_file_centroids"]:
                method += " · " + tr("复用原始 Profile 帧附带的质心峰表")
        if eic_settings["overlap_deconvolution"]:
            method += " · " + tr("重叠峰联合定量")
        st.caption(method)
    request = (path, exclude_ms2, tic_references, ppm, eic_resolution, eic_bounds,
               repr(centroid_profile), repr(eic_lockmass), tuple(eic_settings.items()))
    if st.button("读取 TIC / EIC", type="primary", disabled=not path):
        result = _execute(
            st,
            terminal,
            "读取 TIC/EIC",
            lambda progress: chromatogram_preview(
                path,
                parse_reference_mz(tic_references) if tic_references.strip() else (),
                backend="native",
                ppm=ppm,
                exclude_ms2=exclude_ms2,
                msconvert_path=None,
                progress_callback=progress,
                eic_settings=eic_settings,
                resolution=eic_resolution,
                mz_range=eic_bounds,
                centroid_profile=centroid_profile,
                lockmass=eic_lockmass,
            ),
            on_success=lambda result, signature=request: st.session_state.update(preview_chrom=(signature, result[0])),
        )
        if result is not None:
            st.rerun()
    saved = st.session_state.preview_chrom
    if isinstance(saved, tuple) and saved[0] == request and not saved[1].empty:
        frame = saved[1]
        start, stop = frame.rt.min() / 60, frame.rt.max() / 60
        if np.isfinite([start, stop]).all() and stop > start:
            low, high = st.slider("预览时间范围（分钟）", float(start), float(stop), (float(start), float(stop)),
                                  key=f"preview_time_{path}_{start}_{stop}", step=max((stop-start) / 10000, 1e-6),
                                  format="%.4f")
            frame = frame[(frame.rt / 60).between(low, high)]
            if frame.empty:
                st.info("当前时间范围内没有质谱帧。")
                return
        marked = np.zeros(len(frame), dtype=bool)
        confirmed = None
        data = st.session_state.data
        if data is not None and {"source_file", "frame_id"} <= set(data.obs.columns):
            source_name = Path(path).name
            source_stem = Path(path).stem
            source_mask = data.obs["source_file"].astype(str).map(
                lambda value: (
                    value.casefold() == source_name.casefold()
                    or Path(value).stem.casefold() == source_stem.casefold()
                )
            )
            cell_frames = set(
                data.obs.loc[source_mask, "frame_id"].dropna().astype(int)
            )
            marked = frame["frame_id"].isin(cell_frames).to_numpy()
            if "reference_status" in data.obs:
                accepted = data.obs.loc[source_mask & data.obs["reference_status"].eq("confirmed"), "frame_id"]
                confirmed = frame["frame_id"].isin(accepted).to_numpy()
            st.caption(
                f"已从当前结果标记 {int(marked.sum())} 个细胞帧"
                f"（源文件：{source_name}）。"
            )
        x_index, x_help = _choice("preview.x_axis", ["rt", "scan"])
        x_axis = st.radio("横轴", ["rt", "scan"], index=x_index, horizontal=True, help=x_help)
        trace_default, trace_help = _parameter("preview.traces", [])
        trace_options = [
            column for column in frame
            if column not in {"rt", "scan", "frame_id"}
        ]
        trace_default = [item for item in trace_default if item in trace_options] or trace_options
        traces = st.multiselect(
            "显示曲线", trace_options, default=trace_default, help=trace_help
        )
        x_label = "采集时间（s）" if x_axis == "rt" else ("MS1 扫描序号" if exclude_ms2 else "扫描序号")
        for trace in traces:
            title = "TIC" if trace == "tic" else f"EIC · m/z {trace.removeprefix('eic_')}"
            figure = chromatogram_figure(frame[x_axis], frame[trace], frame.frame_id, marked,
                                         title=title, x_label=x_label, confirmed=confirmed)
            frame_chart(st, figure, f"preview_chromatogram_{trace}", path)


def _raw_spectrum(st, data, path, terminal):
    from scMM.analysis import spectrum_preview
    from scMM.i18n import tr

    cell_id, frame_id, native_id = None, None, None
    scan = 0
    spectrum_path = path
    modes = ["按 MS1 扫描序号", "按原始帧号"]
    if data is not None and data.n_obs and {"source_file", "frame_id"} <= set(data.obs):
        modes.append("按细胞 ID")
    target = st.session_state.pop("preview_frame_target", None)
    if target is not None:
        st.session_state.preview_spectrum_mode = "按原始帧号"
        st.session_state.preview_frame_id = target[1]
    mode = st.radio("质谱定位方式", modes, horizontal=True, key="preview_spectrum_mode")
    by_cell = mode == "按细胞 ID"
    if by_cell:
        cell_id = st.selectbox("细胞 ID", data.obs_names, key="preview_spectrum_cell",
                               help="可输入细胞 ID 搜索。谱图取自该细胞记录的原始帧。")
        cell = data.obs.loc[cell_id]
        spectrum_path = ""
        if isinstance(cell, pd.DataFrame):
            st.warning("此细胞 ID 在当前结果中重复，无法定位唯一的原始帧。")
        else:
            original_frame = pd.to_numeric(cell["frame_id"], errors="coerce")
            if pd.isna(cell["source_file"]) or not np.isfinite(original_frame) or original_frame % 1 or original_frame < 0:
                st.warning("该细胞缺少源文件或有效的原始帧序号。")
            else:
                source = str(cell["source_file"])
                frame_id = int(original_frame)
                native_id = cell.get("native_id")
                saved_path = st.session_state.get("preview_locations", {}).get(source)
                saved_path = saved_path or data.uns.get("files", {}).get(source, {}).get("path", "")
                if saved_path and Path(saved_path).is_file():
                    spectrum_path = str(saved_path)
                elif path and Path(path).name.casefold() == Path(source).name.casefold() and Path(path).is_file():
                    spectrum_path = path
                else:
                    st.warning(tr("找不到源文件 {0}。如果文件已移动，请在上方选择该文件。").format(source))
                st.caption(tr("{0} · 帧 {1}").format(source, frame_id))
    elif mode == "按原始帧号":
        frame_id = st.number_input("原始帧号（从 0 开始）", min_value=0, step=1, key="preview_frame_id")
    else:
        value, help_text = _parameter("preview.scan", 0)
        scan = st.number_input("MS1 scan 序号", 0, 10_000_000, int(value), help=help_text)

    _acquisition_defaults(st, [spectrum_path] if spectrum_path else [], "spectrum",
                          {"mz_min": "preview.mz_min", "mz_max": "preview.mz_max"})
    a, b = st.columns(2)
    _, help_text = _parameter("preview.mz_min", 100.0); mz_min = a.number_input("m/z 下限", 0.0, 100000.0, key="spectrum_mz_min", help=help_text)
    _, help_text = _parameter("preview.mz_max", 1000.0); mz_max = b.number_input("m/z 上限", 0.0, 100000.0, key="spectrum_mz_max", help=help_text)
    value, help_text = _parameter("preview.max_points", 10000)
    max_points = st.number_input("最大绘图点数（保留峰顶）", 100, 100000, int(value), help=help_text)
    value, help_text = _parameter("preview.line_color", "#1f77b4"); line_color = st.color_picker("谱线颜色", str(value), help=help_text)
    request = (spectrum_path, scan, frame_id, cell_id)
    if st.button("读取质谱", disabled=not spectrum_path) or (target is not None and spectrum_path
            and Path(spectrum_path).name.casefold() == Path(target[0]).name.casefold()):
        result = _execute(
            st,
            terminal,
            "读取 MS1 质谱",
            lambda progress: (
                progress(0.2, "定位并读取 MS1 质谱"),
                spectrum_preview(spectrum_path, scan, frame_id=frame_id, native_id=native_id),
            )[1],
            on_success=lambda result: st.session_state.update(preview_spectrum=(request, result)),
        )
        if result is not None:
            st.rerun()
    saved = st.session_state.preview_spectrum
    if saved is not None and saved[0] == request:
        frame, rt, count, metadata = saved[1]
        subset = frame[frame["mz"].between(mz_min, mz_max)]
        if subset.empty:
            st.info("当前 m/z 范围内没有质谱数据。")
        else:
            from scMM.cell_view import raw_spectrum_panel

            if frame_id is None:
                title = f"MS1 scan {metadata['ms1_scan_index']}/{count - 1} · RT={rt:g} s"
            else:
                prefix = f"Cell {cell_id} · " if by_cell else ""
                title = f"{prefix}{metadata['source_file']} · Frame {frame_id} · RT={rt:g} s"
            position = data.obs_names.get_loc(cell_id) if by_cell else None
            original = metadata.get("frame_id", frame_id)
            if not by_cell and original is not None and data is not None and {"source_file", "frame_id"} <= set(data.obs):
                matches = (data.obs["source_file"] == metadata["source_file"]) & (data.obs["frame_id"] == original)
                rows = np.flatnonzero(matches.fillna(False))
                if len(rows) == 1:
                    position = int(rows[0])
                    title = f"Cell {data.obs_names[position]} · {title}"
            resolution = st.session_state.spectrum_acquisition.get("resolution") or 35000.
            raw_spectrum_panel(st, subset, title, metadata.get("centroided", False), resolution,
                               max_points, line_color, data if position is not None else None, position,
                               centroids=metadata.get("centroids"))


def _raw_cells(st, terminal, path, workflow_eic, workflow_frames, exclude_ms2, ppm):
    from scMM.analysis import cell_detection_preview
    from scMM.analysis.raw_preview import reference_signal_preview
    from scMM.eic_ui import chromatogram_figure, frame_chart, lockmass_controls, mark_confirmed_ranges, reference_qc_controls
    from scMM.processing_graph import NODE_DEFAULTS, OVERLAP_DEFAULTS
    from scMM.workflow_ui import (
        _field, _reference_height_controls, _reference_height_report, _reference_rule_note,
        default_cell_region, eic_more_settings, reference_input, signal_fields, _signal_label,
    )
    from scMM.workflows import parse_reference_mz

    branches = workflow_eic.get("reference_branches", {})
    if len(branches) > 1:
        selected = st.selectbox("预览参考支路", list(branches), key="cell_preview_branch",
                                format_func=lambda k: f"{_signal_label(branches[k]['signal'])} · {k}")
        branch = branches[selected]
    else:
        selected, branch = next(iter(branches.items()), ("", {}))
    pulse = branch.get("cells", {})
    key = f"cell_preview_{selected}" if selected else "cell_preview"
    signal = {k: NODE_DEFAULTS[k] for k in ("signal_kind", "range_min", "range_max")}
    signal["window_reduction"] = "sum"
    signal.update(branch.get("signal", {}))
    plugin = signal.get("algorithms", {}).get("reference_signal")
    if plugin:
        st.caption(_signal_label(signal))
        mode = "plugin"
    else:
        mode = signal_fields(st, signal, key, _parameter)
    value, help_text = _parameter("preview.cell_reference", st.session_state.get("extraction_reference", "734.5929"))
    references = []
    if mode == "single_mz":
        value = signal.get("reference_mz", value)
        if branch:
            signal["reference_mz"] = reference_input(st, f"{key}_refs", value, single=True, help_text=help_text)
        else:
            text = reference_input(st, f"{key}_refs", value, help_text=help_text)
            references = parse_reference_mz(text) if text else []
    multiple = len(references) > 1
    ref_mode = "intersection" if workflow_eic.get("reference_mode") == "intersection" else "union"
    if multiple:
        _reference_rule_note(st, ref_mode)
    b, c = st.columns(2)
    value, help_text = _parameter("preview.cell_threshold", 5.0)
    threshold = b.number_input("Reference/基线阈值", 0.0, 100000.0, float(pulse.get("cell_threshold", value)),
                               key=f"{key}_threshold", help=help_text)
    value, help_text = _parameter("preview.feature_snr", 3.0)
    default_snr = branch.get("feature_snr")
    feature_snr = c.number_input("Feature SNR", 0.0, 1000.0, float(value if default_snr is None else default_snr),
                                 key=f"{key}_snr", help=help_text)
    reference_snr, reference_floor = reference_qc_controls(st, "preview", key, pulse)
    a, b, c = st.columns(3)
    value, help_text = _parameter("preview.baseline_window", 51)
    baseline = a.number_input("基线窗口", 3, 10001, int(pulse.get("baseline_window", value)), step=2,
                              key=f"{key}_baseline", help=help_text)
    value, help_text = _parameter("preview.noise_window", 51)
    noise = b.number_input("噪声窗口", 3, 10001, int(pulse.get("noise_window", value)), step=2,
                           key=f"{key}_noise", help=help_text)
    _, help_text = _parameter("preview.resolution", 35000.0); resolution = c.number_input("分辨率", 100.0, 2_000_000.0, key="cell_preview_resolution", help=help_text)
    d, e = st.columns(2)
    _, help_text = _parameter("preview.processing_mz_min", 100.0); cell_mz_min = d.number_input("预览处理 m/z 下限", 0.000001, 100000.0, key="cell_preview_mz_min", help=help_text)
    _, help_text = _parameter("preview.processing_mz_max", 1000.0); cell_mz_max = e.number_input("预览处理 m/z 上限", 0.000001, 100000.0, key="cell_preview_mz_max", help=help_text)
    region = pulse.get("cell_region", workflow_eic.get("cell_region", default_cell_region(_parameter)))
    if region == "combined":
        st.caption("各支路保留的细胞帧范围不同。请为本次单支路预览选择范围。")
        region = default_cell_region(_parameter)
    region = _field(st, "cell_region", region, f"{key}_region", _parameter)
    reference_height = _reference_height_controls(st, pulse.get("reference_height"), key, _parameter,
                                                   multiple=multiple, single_ion=mode == "single_mz")
    preview_lockmass = lockmass_controls(st, "preview_lockmass", settings=workflow_frames.get("lockmass"),
                                        configured=bool(branch))
    cell_overlap = {name: signal.get(name, workflow_eic[name]) for name in OVERLAP_DEFAULTS}
    if mode == "single_mz":
        eic_more_settings(st, cell_overlap, key, _parameter)
    preview_options = dict(
        reference_mode=ref_mode, msconvert_path=None, ppm_tol=ppm, frame_metadata=("rt",),
        mz_range=(cell_mz_min, cell_mz_max), resolution=resolution,
        centroid_profile=workflow_frames.get("centroid_profile"),
        cell_signal_threshold=threshold, cell_region=region,
        feature_aggregation=workflow_eic.get("feature_aggregation", _parameter("data.feature_aggregation", "max")[0]),
        reference_height=reference_height, feature_snr_threshold=feature_snr,
        reference_snr_threshold=reference_snr, reference_noise_floor=reference_floor,
        exclude_ms2=exclude_ms2, baseline_window=baseline, noise_window=noise,
        lockmass=preview_lockmass,
    )
    cell_request = (path, references, signal, preview_options, cell_overlap, pulse.get("algorithms"))

    use_signal = mode != "single_mz" or bool(branch)

    def preview(progress):
        if use_signal:
            return reference_signal_preview(
                path, {**signal, **cell_overlap}, backend="native", progress_callback=progress,
                cell_algorithms=pulse.get("algorithms"), **preview_options,
            )
        return cell_detection_preview(path, references, backend="native", progress_callback=progress,
                                      **preview_options, **cell_overlap)

    def save_preview(result):
        frame, qc = result
        if not use_signal:
            qc = qc.uns["processing"].get("reference_height_qc") if reference_height else None
        st.session_state.preview_cells = (cell_request, frame, qc)

    if st.button("运行细胞提取预览", type="primary"):
        result = _execute(
            st,
            terminal,
            "细胞提取预览",
            preview,
            on_success=save_preview,
        )
        if result is not None:
            st.rerun()
    saved = st.session_state.preview_cells
    if isinstance(saved, tuple) and saved[0] == cell_request:
        if saved[2]:
            _reference_height_report(st, saved[2])
        frame = saved[1]
        signals = frame.attrs.get("signals") or [column for column in frame if column.startswith("m/z ")]
        if not signals:
            return
        x = frame.x.to_numpy()
        use_frames = not (np.isfinite(x).all() and np.all(np.diff(x) > 0))
        if use_frames:
            x = frame.index.to_numpy()
        for label in signals:
            figure = chromatogram_figure(x, frame[label], frame.index, frame.cell_apex,
                                         title=f"EIC · {label}" if label.startswith("m/z ") else label,
                                         x_label="原始帧号" if use_frames else "RT (s)",
                                         confirmed=frame.get("confirmed_apex"))
            mark_confirmed_ranges(figure, x, frame.attrs.get("confirmed_ranges", []))
            frame_chart(st, figure, f"preview_cell_extraction_{label}", path)


def _processed_spectrum(st, data):
    import plotly.graph_objects as go
    from scMM.trial_ui import _saved_assessment

    spectra = {} if data is None else data.uns.get("summed_spectra", {})
    if not spectra:
        st.info("当前结果没有保存叠加谱。")
    else:
        names = list(spectra)
        configured, help_text = _parameter("preview.processed_spectrum", "")
        selected_name = st.selectbox(
            "叠加谱来源",
            names,
            index=names.index(configured) if configured in names else 0,
            help=help_text,
        )
        payload = spectra[selected_name]
        _mass_axis_downloads(st, selected_name, payload, key="preview")
        summed_mz = np.asarray(payload["mz"], dtype=float)
        summed_intensity = np.asarray(payload["intensity"], dtype=float)
        value, help_text = _bounded_default(
            "preview.summed_max_points", 30000, 1000, 200000
        )
        max_points = st.number_input(
            "叠加谱最大绘图点数", 1000, 200000, int(value), help=help_text
        )
        from scMM.annotation_labels import peak_annotations
        from scMM.cell_view import peak_selector
        from scMM.plot.cell_spectrum import label_spectrum, peak_masses
        from scMM.plot.diagnostics import spectrum_curve

        a, b = st.columns(2)
        value, help_text = _parameter("preview.show_candidates", False)
        show_candidates = a.checkbox("标记候选峰", bool(value), help=help_text)
        value, help_text = _parameter("preview.show_retained", True)
        show_retained = b.checkbox("标记最终保留特征", bool(value), help=help_text)
        marker_sets = []
        if show_candidates:
            marker_sets.append(("candidate peaks", payload.get("candidate_mz", []), "#f2a900", "circle-open"))
        if show_retained:
            marker_sets.append(("retained features", payload.get("retained_feature_mz", data.var.get("mz", ())), "#d62728", "x"))
        all_marker_mz = np.concatenate([np.asarray(values, dtype=float) for _, values, _, _ in marker_sets]) if marker_sets else np.array([])
        peaks = np.asarray(payload.get("candidate_mz", []), float)
        peaks = peaks[(peaks >= summed_mz[0]) & (peaks <= summed_mz[-1])]
        plot_mz, plot_intensity = spectrum_curve(summed_mz, summed_intensity, max_points,
                                                 np.union1d(all_marker_mz, peaks))
        if not len(peaks):
            peaks = peak_masses(plot_mz, plot_intensity)
        labels = peak_annotations(data, peaks)
        selected = peak_selector(st, peaks, np.interp(peaks, plot_mz, plot_intensity), labels,
                                 f"processed_spectrum_peak_{id(data)}_{selected_name}")
        figure = go.Figure(go.Scattergl(
            x=plot_mz, y=plot_intensity, mode="lines", line=dict(width=1.1, color="#14181D"),
            name="summed MS1 spectrum", hovertemplate="m/z %{x:.6f}<br>%{y:.6g}<extra></extra>"))
        if selected >= 0:
            figure.update_xaxes(range=[peaks[selected] - .5, peaks[selected] + .5])
        for label, marker_mz, color, symbol in marker_sets:
            marker_mz = np.asarray(marker_mz, dtype=float)
            marker_mz = marker_mz[(marker_mz >= plot_mz[0]) & (marker_mz <= plot_mz[-1])]
            if marker_mz.size:
                figure.add_scatter(
                    x=marker_mz,
                    y=np.interp(marker_mz, plot_mz, plot_intensity),
                    mode="markers",
                    marker=dict(size=8, color=color, symbol=symbol),
                    name=label,
                    hovertemplate="m/z=%{x:.6f}<br>intensity=%{y:.6g}<extra></extra>",
                )
        figure.update_layout(
            height=520,
            margin=dict(l=65, r=22, t=55, b=55),
            legend=dict(orientation="h", x=1., xanchor="right", y=1.01, yanchor="bottom"),
            title=f"处理后叠加 MS1 谱：{selected_name}",
            xaxis_title="m/z",
            yaxis_title="Summed intensity",
        )
        label_spectrum(figure, plot_mz, plot_intensity, peaks=peaks, names=labels,
                       selected=selected if selected >= 0 else None)
        st.plotly_chart(figure, theme=None, width="stretch", key="processed_summed_spectrum_plotly",
                        config={"scrollZoom": True, "displaylogo": False})
        _plotly_with_export(st, figure, "processed_summed_spectrum", render=False, zoom_constrained=True)
    if data is not None:
        _saved_assessment(st, data)
        st.subheader(f"最终特征表（{data.n_vars} 个）")
        feature_table = data.var.copy()
        if "feature_id" not in feature_table:
            feature_table.insert(0, "feature_id", data.var_names.astype(str))
        st.dataframe(feature_table, width="stretch", height=420, hide_index=True)


def _gate_coordinates(data):
    options = {}
    for key in data.obsm:
        values = np.asarray(data.obsm[key])
        if values.ndim == 2:
            for component in range(values.shape[1]):
                options[f"{key} · component {component + 1}"] = (
                    "obsm",
                    str(key),
                    component,
                )
    for column in data.obs:
        if pd.api.types.is_numeric_dtype(data.obs[column]):
            options[f"obs · {column}"] = ("obs", str(column), None)
    feature_ids = data.var_names.astype(str)
    for feature, mz in zip(feature_ids, data.var.get("mz", feature_ids)):
        name = f"feature · {mz}"
        options[name if name not in options else f"{name} [{feature}]"] = ("feature", feature, None)
    return options


def _gate_values(data, descriptor):
    source, key, component = descriptor
    if source == "obsm":
        return np.asarray(np.asarray(data.obsm[key])[:, int(component)], dtype=float)
    if source == "obs":
        return pd.to_numeric(data.obs[key], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return _dense(data[:, key].X).ravel().astype(float, copy=False)


def _gate_selected_cells(selection, plotted_positions=None):
    if not selection:
        return np.array([], dtype=int)
    state = (
        selection.get("selection")
        if hasattr(selection, "get")
        else getattr(selection, "selection", None)
    )
    if not state:
        return np.array([], dtype=int)
    plotted_positions = (
        np.asarray(plotted_positions, dtype=int)
        if plotted_positions is not None
        else None
    )
    positions = []
    for point in state.get("points", []):
        custom = point.get("customdata")
        value = None
        if hasattr(custom, "get"):
            value = custom.get("cell_position")
            if value is None and len(custom) == 1:
                value = next(iter(custom.values()))
        elif isinstance(custom, (list, tuple, np.ndarray)) and len(custom):
            value = custom[0]
        elif custom is not None:
            value = custom
        if value is None and plotted_positions is not None:
            point_index = point.get("point_index", point.get("pointNumber"))
            if point_index is not None and 0 <= int(point_index) < len(plotted_positions):
                value = plotted_positions[int(point_index)]
        if value is not None:
            positions.append(int(value))
    return np.unique(positions).astype(int)


def _safe_filter_suffix(value, fallback):
    text = re.sub(r"[^0-9A-Za-z_]+", "_", str(value).strip()).strip("_")
    return text or fallback


def _derived_feature_controls(st, data, options):
    from scMM.analysis.feature_engineering import derive_feature

    st.subheader("特征工程")
    selected = st.multiselect("公式输入列", list(options), key="derived_operands")
    aliases = {f"v{i}": options[name] for i, name in enumerate(selected, 1)}
    if selected:
        st.dataframe(pd.DataFrame({"公式变量": list(aliases), "输入列": selected}), hide_index=True)
    a, b = st.columns([2, 1])
    expression = a.text_input("特征公式", placeholder="(v1 / v2) * sqrt(v3)", max_chars=512, key="derived_formula",
                              help="可使用 +、-、*、/、**、括号以及 abs、sqrt、log10、log1p。")
    name = b.text_input("输出 obs 列名", key="derived_name").strip()
    if st.button("计算并写入 obs", disabled=not aliases or not expression.strip() or not name, key="derived_compute"):
        if name in data.obs or name.startswith(data.CELL_FILTER_PREFIX) or "/" in name:
            st.error("请输入新的 obs 列名。斜线和 cell_keep_ 前缀为保留格式。")
            return
        try:
            values = derive_feature(expression, {key: _gate_values(data, desc) for key, desc in aliases.items()}, data.n_obs)
        except ValueError as exc:
            st.error(str(exc))
        else:
            with edit(st, data, "写入 obs", obs=[name]):
                data.obs[name] = values
            st.success(f"已写入 obs 列 {name}，{int(np.isnan(values).sum())} 个值为缺失。")


def _range_filter_controls(st, data, options):
    from scMM.analysis.feature_engineering import range_keep

    if not options:
        return
    st.markdown("##### 按数值范围筛选细胞")
    source = st.selectbox("筛选依据", list(options), key="outlier_range_source")
    values = _gate_values(data, options[source])
    valid = values[np.isfinite(values)]
    if not len(valid):
        st.info("此输入列没有可筛选的有限数值。")
        return
    a, b, c = st.columns(3)
    lower = a.number_input("范围下限", value=float(valid.min()), format="%.8g", key=f"outlier_min_{source}")
    upper = b.number_input("范围上限", value=float(valid.max()), format="%.8g", key=f"outlier_max_{source}")
    mode = c.selectbox("范围筛选方向", ["排除范围外", "排除范围内"], key="outlier_range_mode")
    a, b = st.columns(2)
    label = a.text_input("范围筛选标签名", "value_range", key="outlier_range_label")
    missing = b.checkbox("排除缺失值", key="outlier_range_missing")
    if st.button("应用范围筛选并写入 obs", key="outlier_range_apply"):
        try:
            keep = range_keep(values, lower, upper, exclude_inside=mode == "排除范围内", exclude_missing=missing)
        except ValueError as exc:
            st.error(str(exc))
        else:
            suffix = _safe_filter_suffix(label, "value_range")
            column = suffix if suffix.startswith(data.CELL_FILTER_PREFIX) else data.CELL_FILTER_PREFIX + suffix
            with edit(st, data, "按数值范围筛选细胞", obs=[column], uns=["active_cell_filters"]):
                data.set_cell_filter(column, keep, enabled=True)
            st.rerun()


def _cell_filter_controls(st, data):
    columns = data.cell_filter_columns()
    if not columns:
        return
    st.markdown("##### 细胞标签管理")
    active = list(data.uns.get("active_cell_filters", columns))
    active = [name for name in active if name in columns]
    summary = pd.DataFrame(
        {
            "标签": columns,
            "值为 1": [int((data.obs[name] == 1).sum()) for name in columns],
            "值为 0": [int((data.obs[name] == 0).sum()) for name in columns],
            "启用筛选": [name in active for name in columns],
        }
    )
    edited = st.data_editor(
        summary, hide_index=True, use_container_width=True,
        disabled=["标签", "值为 1", "值为 0"],
        column_config={"启用筛选": st.column_config.CheckboxColumn(
            "启用筛选", help="启用后，该标签值为 0 的细胞在后续分析中被忽略。关闭后标签用于标记与分组。")},
        key=f"cell_filter_table_{id(data)}_{tuple(columns)}_{tuple(active)}_{st.session_state.get('_edit_revision', 0)}",
    )
    selected = edited.loc[edited["启用筛选"], "标签"].tolist()
    if selected != active:
        with edit(st, data, "细胞标签管理", uns=["active_cell_filters"]):
            data.set_active_cell_filters(selected)
        st.rerun()
    st.caption("勾选“启用筛选”后按标签筛选细胞，多个启用标签按逻辑与组合。关闭筛选时保留 0/1 标记，可用于分组和上色。")
    restore = st.selectbox("选择要还原的细胞标签", columns, key="restore_cell_filter")
    if st.button("将该标签全部还原为 1", key="restore_cell_filter_button"):
        with edit(st, data, "还原细胞标签", obs=[restore]):
            data.restore_cell_filter(restore)
        st.rerun()


def _feature_filter_controls(st, data):
    columns = data.feature_filter_columns()
    if not columns:
        return
    st.markdown("##### 特征标签管理")
    active = list(data.uns.get("active_feature_filters", columns))
    active = [name for name in active if name in columns]
    selected = st.multiselect(
        "参与后续分析的特征筛选标签",
        columns,
        default=active,
        key=f"feature_filters_{id(data)}_{st.session_state.get('_edit_revision', 0)}_{tuple(active)}",
        help="启用的标签按逻辑与组合；任一标签为 0 的特征会在后续分析中被忽略。",
    )
    if selected != active:
        with edit(st, data, "特征标签管理", uns=["active_feature_filters"]):
            data.set_active_feature_filters(selected)
    summary = pd.DataFrame(
        {
            "标签": columns,
            "保留": [int(data.var[name].sum()) for name in columns],
            "忽略": [int((data.var[name] == 0).sum()) for name in columns],
            "启用": [name in selected for name in columns],
        }
    )
    st.dataframe(summary, hide_index=True, use_container_width=True)
    restore = st.selectbox("选择要还原的特征标签", columns, key="restore_feature_filter")
    if st.button("将该标签全部还原为 1", key="restore_feature_filter_button"):
        with edit(st, data, "还原特征标签", var=[restore]):
            data.restore_feature_filter(restore)
        st.rerun()


def page_preprocess():
    import streamlit as streamlit
    from scMM.i18n import localize
    st = localize(streamlit)

    st.header("归一化、插补与质量控制")
    _pipeline_status(st)
    terminal = _terminal(st)
    data = st.session_state.data
    if data is None:
        st.warning("请先在“数据导入”页面加载或处理数据。")
        return
    import plotly.express as px
    from scMM.analysis.quality import cell_quality_metrics
    from scMM import plugin_ui

    data.ensure_matrix_layers()
    normalize, impute, batch, derive, cells, features, quality = st.tabs(["归一化", "插补", "批次校正", "特征工程", "细胞筛选", "特征筛选", "交互式 QC"], key="preprocess_sections")

    with normalize:
        st.subheader("归一化与标准化")
        st.caption(f"当前数据层：{data.uns['active_layer']}。切换后可重新运行降维。")
        options = ["total", "max", "quantile", "pqn", "zscore", "log", "minmax"]
        index, help_text = _choice("preprocess.normalize_method", options); method = st.selectbox("方法", options, index=index, help=help_text)
        a, b, c = st.columns(3)
        value, help_text = _parameter("preprocess.total_scale", 1.0); scale = a.number_input("Total scale", value=float(value), format="%.6g", help=help_text)
        index, help_text = _choice("preprocess.axis", [0, 1]); axis = b.selectbox("Axis", [0, 1], index=index, help=help_text)
        value, help_text = _parameter("preprocess.log_pseudo", 1e-6); pseudo = c.number_input("Log pseudo", value=float(value), format="%.8g", help=help_text)
        index, help_text = _choice("preprocess.pqn_reference", ["median", "mean"]); pqn_reference = a.selectbox("PQN reference", ["median", "mean"], index=index, help=help_text)
        layer_name = st.text_input("归一化结果数据层名称", value=f"normalized_{method}", key=f"normalize_output_{method}", help="同名层已存在时自动追加编号，保留之前的结果。")
        if st.button("应用归一化与标准化", type="primary"):
            params = {"total": {"scale": scale}, "zscore": {"axis": axis}, "minmax": {"axis": axis}, "log": {"pseudo": pseudo}, "pqn": {"reference": pqn_reference}}.get(method, {})
            result = _execute(st, terminal, "归一化与标准化", lambda progress: (progress(0.15, "Preparing selected layer"), data.normalize(method, layer_key=layer_name, **params), progress(0.9, "Saving output layer"))[1], "preprocess")
            if result is not None: st.rerun()
        plugin_ui.sections(st, "preprocess", "normalize")

    with impute:
        st.subheader("缺失值插补")
        options = ["knn", "mean", "median", "most_frequent", "constant"]
        index, help_text = _choice("preprocess.impute_method", options); method = st.selectbox("插补方法", options, index=index, help=help_text)
        a, b = st.columns(2)
        value, help_text = _parameter("preprocess.knn_neighbors", 5); neighbors = a.number_input("KNN 邻居", 1, 100, int(value), help=help_text)
        value, help_text = _parameter("preprocess.constant_fill", 0.0); fill = b.number_input("Constant 填充值", value=float(value), help=help_text)
        impute_layer = st.text_input("插补结果数据层名称", value=f"imputed_{method}", key=f"impute_output_{method}")
        if st.button("应用插补"):
            kwargs = {"n_neighbors": neighbors} if method == "knn" else ({"fill_value": fill} if method == "constant" else {})
            result = _execute(st, terminal, "缺失值插补", lambda progress: (progress(0.1, "Fitting imputer"), data.impute(method, layer_key=impute_layer, **kwargs), progress(0.9, "Saving imputed layer"))[1], "preprocess")
            if result is not None: st.rerun()
        plugin_ui.sections(st, "preprocess", "impute")

    with batch:
        from scMM.batch_ui import render_batch
        render_batch(st, data, terminal, plugin_ui.registry(st).algorithms("batch"))
        plugin_ui.sections(st, "preprocess", "batch")

    with derive:
        if not {"detected_features", "raw_total_intensity"}.issubset(data.obs.columns):
            data.ensure_cell_quality_metrics()
        coordinate_options = _gate_coordinates(data)
        numeric_options = {name: descriptor for name, descriptor in coordinate_options.items()
                           if descriptor[0] != "obsm"}
        original_count = data.obs.shape[1]
        _derived_feature_controls(st, data, numeric_options)
        for column in data.obs.columns[original_count:]:
            coordinate_options[f"obs · {column}"] = numeric_options[f"obs · {column}"] = ("obs", column, None)

    with cells:
        ranges, gating, tags = st.tabs(["异常与范围筛选", "二维圈门", "筛选标签"], key="preprocess_cell_sections")
        with ranges:
            st.subheader("细胞异常点与可逆圈门")
            value, help_text = _parameter("preprocess.outlier_contamination", 0.05); contamination = st.number_input("Isolation Forest contamination", 0.001, 0.5, float(value), help=help_text)
            value, help_text = _parameter("preprocess.outlier_label", "isolation_forest"); isolation_key = st.text_input("Isolation Forest 标签名", value=str(value), help=help_text)
            if st.button("检测并标记异常细胞"):
                suffix = _safe_filter_suffix(isolation_key, "isolation_forest")
                column = suffix if suffix.startswith(data.CELL_FILTER_PREFIX) else data.CELL_FILTER_PREFIX + suffix
                with edit(st, data, "检测并标记异常细胞", obs=[column], uns=["active_cell_filters"]):
                    result = _execute(st, terminal, "异常细胞检测", lambda progress: (progress(0.15, "Fitting Isolation Forest"), data.remove_outlier(key=suffix, contamination=contamination, random_state=42), progress(0.9, "Writing uint8 obs label"))[1], "preprocess")
                if result is not None:
                    terminal.write(f"已标记 {(data.obs[column] == 0).sum()} 个细胞。")
                    st.rerun()

            _range_filter_controls(st, data, numeric_options)
        with gating:
            if coordinate_options:
                st.markdown("##### 二维圈门")
                labels = list(coordinate_options)
                default_x = next((name for name in labels if "X_pca" in name and "component 1" in name), labels[0])
                default_y = next((name for name in labels if "X_pca" in name and "component 2" in name), labels[min(1, len(labels) - 1)])
                a, b = st.columns(2)
                configured, x_help = _parameter("preprocess.gate_x", ""); x_label = a.selectbox("横坐标", labels, index=labels.index(configured) if configured in labels else labels.index(default_x), key="gate_x", help=x_help)
                configured, y_help = _parameter("preprocess.gate_y", ""); y_label = b.selectbox("纵坐标", labels, index=labels.index(configured) if configured in labels else labels.index(default_y), key="gate_y", help=y_help)
                x_log = a.checkbox("X 轴使用对数尺度", key="gate_x_log")
                y_log = b.checkbox("Y 轴使用对数尺度", key="gate_y_log")
                x = _gate_values(data, coordinate_options[x_label])
                y = _gate_values(data, coordinate_options[y_label])
                gate_frame = pd.DataFrame(
                    {
                        "x": x,
                        "y": y,
                        "cell": data.obs_names.astype(str),
                        "cell_position": np.arange(data.n_obs),
                        "status": np.where(data.cell_keep_mask(), "active", "ignored"),
                    }
                ).replace([np.inf, -np.inf], np.nan).dropna(subset=["x", "y"])
                if x_log or y_log:
                    positive = (gate_frame.x.gt(0) | (not x_log)) & (gate_frame.y.gt(0) | (not y_log))
                    if not positive.all():
                        st.caption(f"对数轴隐藏了 {int((~positive).sum())} 个非正值细胞，它们不参与本次圈选。")
                    gate_frame = gate_frame.loc[positive].copy()
                a, b = st.columns(2)
                color_modes = ["有效状态", "特征 / obs 数值", "二维点密度"]
                index, help_text = _choice("preprocess.gate_color_mode", color_modes)
                gate_color_mode = a.selectbox("圈门上色方式", color_modes, index=index, help=help_text, key="gate_color_mode")
                cmap_options = ["Viridis", "Turbo", "Plasma", "Inferno", "Cividis", "RdBu", "Spectral"]
                index, help_text = _choice("preprocess.gate_cmap", cmap_options)
                gate_cmap = b.selectbox("圈门 cmap", cmap_options, index=index, help=help_text, key="gate_cmap")
                color_column = "status"
                if gate_color_mode == "特征 / obs 数值":
                    color_options = {name: descriptor for name, descriptor in coordinate_options.items() if descriptor[0] in {"feature", "obs"}}
                    color_name = st.selectbox("圈门颜色数值", list(color_options), key="gate_color_value")
                    gate_frame["color_value"] = _gate_values(data, color_options[color_name])[gate_frame["cell_position"].to_numpy()]
                    color_column = "color_value"
                elif gate_color_mode == "二维点密度":
                    from scMM.plot.diagnostics import point_density
                    value, help_text = _parameter("preprocess.gate_density_smoothing", 2.0)
                    smoothing = st.number_input("密度平滑带宽（网格单位）", .5, 10.0, float(value), .5, help=help_text, key="gate_density_smoothing")
                    gate_frame["density"] = point_density(np.log10(gate_frame.x) if x_log else gate_frame.x,
                                                         np.log10(gate_frame.y) if y_log else gate_frame.y, smoothing=smoothing)
                    gate_frame = gate_frame.sort_values("density")
                    color_column = "density"
                    st.caption("颜色表示细胞密度，便于识别密集区域和离群点。")
                index, help_text = _choice("discovery.color_scale", ["linear", "log10", "symlog"])
                gate_scale = st.selectbox("圈门伪色 colorbar 尺度", ["linear", "log10", "symlog"], index=index,
                                         disabled=color_column == "status", help=help_text, key="gate_color_scale")
                gate_threshold = st.number_input("圈门对称对数阈值", min_value=1e-12, value=1.0, format="%.6g") if gate_scale == "symlog" and color_column != "status" else 1.0
                from scMM.plot.diagnostics import color_coordinates
                color_valid = np.ones(len(gate_frame), dtype=bool)
                plotted_color = color_column
                if color_column != "status" and gate_scale != "linear":
                    gate_frame["__gate_scaled"] = color_coordinates(gate_frame[color_column].to_numpy(float), gate_scale, gate_threshold)
                    color_valid = np.isfinite(gate_frame["__gate_scaled"].to_numpy())
                    plotted_color = "__gate_scaled"
                gate_figure = px.scatter(
                    gate_frame.loc[color_valid],
                    x="x",
                    y="y",
                    color=plotted_color,
                    color_continuous_scale=gate_cmap,
                    hover_name="cell",
                    custom_data=["cell_position"],
                    color_discrete_map={"active": "#2563eb", "ignored": "#b8b8b8"},
                    render_mode="webgl",
                )
                if color_column != "status":
                    raw_color = gate_frame.loc[color_valid, color_column].to_numpy(float)
                    for trace in gate_figure.data:
                        trace.meta = {"scmm_color_values": raw_color.tolist()}
                    if len(raw_color) and gate_scale != "linear":
                        ticks = np.unique(np.geomspace(raw_color.min(), raw_color.max(), 5) if gate_scale == "log10" else np.linspace(raw_color.min(), raw_color.max(), 7))
                        gate_figure.update_coloraxes(colorbar=dict(title=f"{color_column} ({gate_scale})",
                                                                  tickvals=color_coordinates(ticks, gate_scale, gate_threshold), ticktext=[f"{value:.4g}" for value in ticks]))
                    if not color_valid.all():
                        gray = px.scatter(gate_frame.loc[~color_valid], x="x", y="y", hover_name="cell", custom_data=["cell_position"])
                        for trace in gray.data:
                            trace.marker.color = "#b8b8b8"
                            trace.name = "非正值 / 缺失值"
                            trace.showlegend = True
                            gate_figure.add_trace(trace)
                gate_figure.update_layout(
                    height=650,
                    dragmode="lasso",
                    xaxis_title=x_label,
                    yaxis_title=y_label,
                    meta={"scmm_cmap": gate_cmap, "scmm_color_scale": gate_scale if color_column != "status" else "linear",
                          "scmm_color_label": color_column, "scmm_linthresh": gate_threshold,
                          "scmm_plot": "cell_gate"},
                )
                gate_figure.update_xaxes(type="log" if x_log else "linear")
                gate_figure.update_yaxes(type="log" if y_log else "linear")
                from scMM.plot.interaction import constrain_zoom
                constrain_zoom(gate_figure)
                selection = st.plotly_chart(
                    gate_figure,
                    use_container_width=True,
                    key=f"cell_gate_plot_{int(x_log)}{int(y_log)}" if x_log or y_log else "cell_gate_plot",
                    on_select="rerun",
                    selection_mode=("lasso", "box", "points"),
                )
                selected_cells = _gate_selected_cells(
                    selection,
                    gate_frame["cell_position"].to_numpy(dtype=int),
                )
                selected_fraction = len(selected_cells) / data.n_obs if data.n_obs else 0.0
                st.caption(f"选定细胞：{len(selected_cells)} / {data.n_obs}（{selected_fraction:.2%}，占数据集总细胞数）。可使用套索、矩形框或点选。")
                _plotly_with_export(st, gate_figure, "cell_gate", render=False)
                a, b = st.columns(2)
                configured, gate_help = _parameter("preprocess.gate_label", "manual_gate"); gate_name = a.text_input("圈门标签名", value=str(configured), help=gate_help)
                mode_options = ["正选：圈中细胞标记为 0", "负选：圈外细胞标记为 0"]
                configured, mode_help = _parameter("preprocess.gate_mode", mode_options[0])
                gate_mode = b.radio(
                    "圈门方向",
                    mode_options,
                    index=mode_options.index(configured) if configured in mode_options else 0,
                    horizontal=False,
                    help=mode_help,
                )
                if st.button("写入圈门标签", type="primary"):
                    if not len(selected_cells):
                        st.warning("请先在二维图中圈选细胞。")
                    else:
                        keep = np.ones(data.n_obs, dtype=np.uint8)
                        if gate_mode.startswith("正选"):
                            keep[selected_cells] = 0
                        else:
                            if x_log or y_log:
                                keep[gate_frame["cell_position"].to_numpy(dtype=int)] = 0
                            else:
                                keep[:] = 0
                            keep[selected_cells] = 1
                        name = _safe_filter_suffix(gate_name, "manual_gate")
                        column = name if name.startswith(data.CELL_FILTER_PREFIX) else f"{data.CELL_FILTER_PREFIX}{name}"
                        active = list(data.uns.get("active_cell_filters", data.cell_filter_columns()))
                        with edit(st, data, "写入圈门标签", obs=[column], uns=["active_cell_filters"]):
                            column = data.set_cell_filter(name, keep, enabled=column in active)
                        terminal.write("细胞标签已保存。")
                        st.rerun()
        with tags:
            _cell_filter_controls(st, data)

            plugin_ui.sections(st, "preprocess", "cell_filters")

    with features:
        st.subheader("特征检出率筛选")
        a, b, c = st.columns(3)
        scope_options = ["全部细胞", "指定文件"]
        configured, scope_help = _parameter("preprocess.detection_scope", scope_options[0]); detection_scope = a.radio("检出率范围", scope_options, index=scope_options.index(configured) if configured in scope_options else 0, horizontal=True, help=scope_help)
        source_file = None
        if detection_scope == "指定文件":
            files = sorted(data.obs["source_file"].dropna().astype(str).unique()) if "source_file" in data.obs else []
            source_file = b.selectbox("文件", files) if files else None
        configured, threshold_help = _parameter("preprocess.detection_threshold", 0.1); threshold = c.number_input("最低检出率", 0.0, 1.0, float(configured), step=0.01, help=threshold_help)
        configured, label_help = _parameter("preprocess.detection_label", "detection_rate"); feature_key = st.text_input("特征筛选标签名", value=str(configured), help=label_help)
        if st.button("计算检出率并写入特征标签"):
            suffix = _safe_filter_suffix(feature_key, "detection_rate")
            column = suffix if suffix.startswith(data.FEATURE_FILTER_PREFIX) else data.FEATURE_FILTER_PREFIX + suffix
            with edit(st, data, "特征检出率筛选", var=[column], uns=["active_feature_filters"]):
                result = _execute(st, terminal, "特征检出率筛选", lambda progress: (
                    progress(.1, "计算特征检出率"),
                    data.label_features_by_detection(threshold, source_file=source_file, key=suffix))[1])
            if result is not None:
                terminal.write("特征筛选结果已保存。")
                st.rerun()
        _feature_filter_controls(st, data)

        plugin_ui.sections(st, "preprocess", "feature_filters")

    with quality:
        st.subheader("交互式 QC")
        metrics = cell_quality_metrics(data)
        selected_files = data.uns.get("analysis_source_files")
        if selected_files is not None:
            metrics = metrics.loc[metrics["source_file"].astype("string").isin(selected_files)]
        metric_options = [column for column in metrics if pd.api.types.is_numeric_dtype(metrics[column])]
        configured, help_text = _parameter("preprocess.qc_metric", "")
        metric = st.selectbox("指标", metric_options, index=metric_options.index(configured) if configured in metric_options else 0, help=help_text)
        color = "source_file" if "source_file" in metrics else None
        from scMM.plot.diagnostics import qc_distribution
        value, help_text = _parameter("preprocess.qc_bins", 40)
        bins = st.number_input("QC 直方图箱数", 5, 200, int(value), help=help_text, key="qc_bins")
        figure = qc_distribution(metrics, metric, bins=bins)
        _plotly_with_export(st, figure, "qc_histogram")
        _heatmap_ui(st, data, "file_qc")
        from scMM.group_sets_ui import render_group_sets
        render_group_sets(st, data, key="qc_sets", annotation=data.uns.get("annotation"))

        plugin_ui.sections(st, "preprocess", "quality")


def page_discovery():
    import streamlit as streamlit
    from scMM.i18n import localize
    st = localize(streamlit)

    st.header("降维、聚类与轨迹分析")
    _pipeline_status(st)
    terminal = _terminal(st)
    data = st.session_state.data
    if data is None:
        st.warning("请先加载数据。")
        return
    from scMM import plugin_ui
    from scMM.clustering_ui import render_cluster_evaluation

    plugins = plugin_ui.registry(st)
    reductions = plugins.algorithms("reduction")
    clusters = plugins.algorithms("clustering")
    reduction_tab, cluster_tab, trajectory_tab, plot_tab, evaluation_tab = plugin_ui.tabs(
        st, "discovery", ["降维", "聚类", "轨迹", "嵌入图", "聚类评估"])
    with reduction_tab:
        method_options = ["pca", "umap", "tsne", "isomap", "lle", *reductions]
        index, help_text = _choice("discovery.reduction_method", method_options); method = st.selectbox("降维方法", method_options, index=index, help=help_text)
        reps = ["当前 X（所选 layer）"]
        if method != "pca" or method in reductions:
            reps.extend(data.obsm.keys())
        configured, help_text = _parameter("discovery.reduction_rep", "当前 X（所选 layer）")
        fallback_index = 0 if method == "pca" else (reps.index("X_pca") if "X_pca" in reps else 0)
        use_rep_label = st.selectbox("输入表示", reps, index=reps.index(configured) if configured in reps else fallback_index, help=help_text)
        use_rep = None if use_rep_label == "当前 X（所选 layer）" else use_rep_label
        a, b, c = st.columns(3)
        value, help_text = _parameter("discovery.components", 2); components = a.number_input("输出维数", 1, 100, int(value), help=help_text)
        value, help_text = _parameter("discovery.scale", True); scale = b.checkbox("标准化输入", bool(value), help=help_text)
        value, help_text = _parameter("discovery.seed", 42); seed = c.number_input("随机种子", 0, 2_147_483_647, int(value), help=help_text)
        params = {}
        if method == "umap":
            upper = max(2, data.n_obs - 1); value, help_text = _bounded_default("discovery.neighbors", min(30, upper), 2, upper); params["n_neighbors"] = a.number_input("n_neighbors", 2, upper, int(value), help=help_text)
            value, help_text = _parameter("discovery.umap_min_dist", 0.3); params["min_dist"] = b.number_input("min_dist", 0.0, 1.0, float(value), help=help_text)
            options = ["euclidean", "cosine", "correlation", "manhattan"]; index, help_text = _choice("discovery.metric", options); params["metric"] = c.selectbox("metric", options, index=index, help=help_text)
        elif method == "tsne":
            upper = float(max(2, data.n_obs - 1)); value, help_text = _bounded_default("discovery.tsne_perplexity", min(30.0, upper), 1.0, upper); params["perplexity"] = a.number_input("perplexity", 1.0, upper, float(value), help=help_text)
            value, help_text = _parameter("discovery.tsne_exaggeration", 12.0); params["early_exaggeration"] = b.number_input("early_exaggeration", 1.0, 100.0, float(value), help=help_text)
            value, help_text = _parameter("discovery.tsne_learning_rate", 200.0); params["learning_rate"] = c.number_input("learning_rate", 1.0, 10000.0, float(value), help=help_text)
            options = ["pca", "random"]; index, help_text = _choice("discovery.tsne_init", options); params["init"] = a.selectbox("init", options, index=index, help=help_text)
            options = ["euclidean", "cosine", "correlation", "manhattan"]; index, help_text = _choice("discovery.metric", options); params["metric"] = b.selectbox("t-SNE metric", options, index=index, help=help_text)
            value, help_text = _parameter("discovery.tsne_iterations", 1000); params["max_iter"] = c.number_input("max_iter", 250, 10000, int(value), help=help_text)
        elif method == "isomap":
            upper = max(2, data.n_obs - 1); value, help_text = _bounded_default("discovery.neighbors", min(15, upper), 2, upper); params["n_neighbors"] = a.number_input("n_neighbors", 2, upper, int(value), key="isomap_neighbors", help=help_text)
            options = ["euclidean", "manhattan", "cosine"]; index, help_text = _choice("discovery.metric", options); params["metric"] = b.selectbox("Isomap metric", options, index=index, help=help_text)
            options = ["auto", "FW", "D"]; index, help_text = _choice("discovery.isomap_path", options); params["path_method"] = c.selectbox("path_method", options, index=index, help=help_text)
        elif method == "lle":
            upper = max(2, data.n_obs - 1); value, help_text = _bounded_default("discovery.neighbors", min(15, upper), 2, upper); params["n_neighbors"] = a.number_input("n_neighbors", 2, upper, int(value), key="lle_neighbors", help=help_text)
            options = ["standard", "modified", "hessian", "ltsa"]; index, help_text = _choice("discovery.lle_method", options); params["method"] = b.selectbox("LLE method", options, index=index, help=help_text)
            options = ["auto", "arpack", "dense"]; index, help_text = _choice("discovery.eigen_solver", options); params["eigen_solver"] = c.selectbox("eigen_solver", options, index=index, help=help_text)
        extension = reductions.get(method)
        if extension and extension.parameters:
            params = extension.parameters(st, data, f"plugin_reduction_{method}")
        configured, help_text = _parameter("discovery.store_key", ""); store_key = st.text_input("写入 obsm 的键", value=str(configured or f"X_{method}"), key=f"store_{method}", help=help_text) or f"X_{method}"
        if store_key in data.obsm:
            st.caption(f"重新运行将覆盖 obsm 中的 {store_key}。")
        if st.button("运行降维", type="primary"):
            result = _execute(
                st,
                terminal,
                f"{method.upper()} 降维",
                lambda progress: (
                    progress(0.1, "Preparing representation"),
                    _engine(data).reduce_dimension(method, use_rep=use_rep, n_components=components, scale=scale, random_state=seed, store_key=store_key, algorithm=extension.run if extension else None, **params),
                    progress(0.92, "保存降维结果"),
                )[1],
                "embedding",
            )
            if result is not None: st.rerun()
        plugin_ui.sections(st, "discovery", "reduction")
    with cluster_tab:
        options = ["leiden", "louvain", "kmeans", "agglomerative", "dbscan", *clusters]; index, help_text = _choice("discovery.cluster_method", options); method = st.selectbox("聚类算法", options, index=index, help=help_text)
        rep_options = ["当前 X（所选 layer）", *data.obsm.keys()]; index, help_text = _choice("discovery.cluster_rep", rep_options); representation = st.selectbox("聚类输入", rep_options, index=index, key="cluster_rep", help=help_text)
        configured, help_text = _parameter("discovery.cluster_key", ""); key_added = st.text_input("写入 obs 的标签列名", value=str(configured or f"{method}_cluster"), key=f"cluster_output_{method}", help=help_text)
        if key_added in data.obs:
            st.caption(f"重新运行将覆盖 obs 中的 {key_added}。")
        a, b, c = st.columns(3)
        value, help_text = _parameter("discovery.cluster_count", 4); cluster_count = a.number_input("聚类数", 2, 200, int(value), help=help_text)
        upper = max(2, data.n_obs - 1); value, help_text = _bounded_default("discovery.graph_neighbors", min(15, upper), 2, upper); graph_neighbors = b.number_input("图邻居数", 2, upper, int(value), help=help_text)
        value, help_text = _parameter("discovery.resolution", 1.0); resolution = c.number_input("Leiden/Louvain resolution", 0.01, 20.0, float(value), help=help_text)
        value, help_text = _parameter("discovery.dbscan_eps", 0.5); eps = a.number_input("DBSCAN eps", 0.001, 100.0, float(value), help=help_text)
        value, help_text = _parameter("discovery.dbscan_min_samples", 5); min_samples = b.number_input("DBSCAN min_samples", 1, 1000, int(value), help=help_text)
        value, help_text = _parameter("discovery.cluster_seed", 42); seed = c.number_input("聚类随机种子", 0, 2_147_483_647, int(value), help=help_text)
        cluster_extension = clusters.get(method)
        extension_params = cluster_extension.parameters(st, data, f"plugin_clustering_{method}") if cluster_extension and cluster_extension.parameters else {}
        if st.button("运行聚类并写入 obs", type="primary"):
            kwargs = extension_params if cluster_extension else ({"n_clusters": cluster_count} if method in {"kmeans", "agglomerative"} else ({"eps": eps, "min_samples": min_samples} if method == "dbscan" else {"n_neighbors": graph_neighbors, "resolution": resolution}))
            use_rep = None if representation == "当前 X（所选 layer）" else representation
            result = _execute(st, terminal, f"{method} 聚类", lambda progress: (progress(0.1, "Preparing graph / matrix"), _engine(data).cluster_cells(method, use_rep=use_rep, key_added=key_added, random_state=seed, algorithm=cluster_extension.run if cluster_extension else None, **kwargs), progress(0.9, "保存细胞标签"))[1], "cluster")
            if result is not None:
                terminal.write(f"已识别 {result.nunique()} 个聚类。")
                st.session_state.pop("cluster_evaluation", None)
                st.session_state.pop("cluster_scan", None)
                st.session_state.cluster_qc_label = key_added
                st.rerun()
        plugin_ui.sections(st, "discovery", "clustering")
    with trajectory_tab:
        methods = {
            "Diffusion pseudotime (DPT)": "diffusion_pseudotime",
            "kNN graph geodesic pseudotime": "graph_pseudotime",
            "PCA pseudotime": "pca_pseudotime",
            "PAGA-like cluster graph pseudotime": "paga_pseudotime",
        }
        method_options = list(methods); index, help_text = _choice("discovery.trajectory_method", method_options); method_label = st.selectbox("轨迹方法", method_options, index=index, help=help_text)
        method = methods[method_label]
        rep_options = ["当前 X（所选 layer）", *data.obsm.keys()]; index, help_text = _choice("discovery.trajectory_rep", rep_options); representation = st.selectbox("轨迹输入", rep_options, index=index, key="trajectory_rep", help=help_text)
        configured, help_text = _parameter("discovery.pseudotime_key", ""); key_added = st.text_input("写入 obs 的伪时间列", value=str(configured or f"{method}_value"), help=help_text)
        if key_added in data.obs:
            st.caption(f"重新运行将覆盖 obs 中的 {key_added}。")
        if method == "diffusion_pseudotime" and "X_diffmap" in data.obsm:
            st.caption("重新运行将覆盖 obsm 中的 X_diffmap。")
        a, b, c = st.columns(3)
        upper = max(2, data.n_obs - 1); value, help_text = _bounded_default("discovery.trajectory_neighbors", min(15, upper), 2, upper); neighbors = a.number_input("轨迹图邻居数", 2, upper, int(value), help=help_text)
        value, help_text = _parameter("discovery.diffusion_components", 10); components = b.number_input("Diffusion components", 1, 50, int(value), help=help_text)
        cluster_columns = [column for column in data.obs if not pd.api.types.is_numeric_dtype(data.obs[column])]
        cluster_options = cluster_columns or data.obs.columns.tolist(); configured, help_text = _parameter("discovery.paga_cluster_key", ""); cluster_key = c.selectbox("PAGA 聚类列", cluster_options, index=cluster_options.index(configured) if configured in cluster_options else 0, help=help_text)
        root_options = ["第一细胞", "指定 cell ID", "按 obs 分组选代表细胞"]; index, help_text = _choice("discovery.root_mode", root_options); root_mode = st.radio("根细胞定义", root_options, index=index, horizontal=True, help=help_text)
        root_cell = None; root_obs = None; root_value = None
        if root_mode == "指定 cell ID":
            options = data.obs_names.astype(str).tolist(); configured, help_text = _parameter("discovery.root_cell", ""); root_cell = st.selectbox("Root cell", options, index=options.index(configured) if configured in options else 0, help=help_text)
        elif root_mode == "按 obs 分组选代表细胞":
            options = data.obs.columns.astype(str).tolist(); configured, help_text = _parameter("discovery.root_obs", ""); root_obs = st.selectbox("Root obs", options, index=options.index(configured) if configured in options else 0, help=help_text)
            options = sorted(data.obs[root_obs].dropna().astype(str).unique()); configured, help_text = _parameter("discovery.root_value", ""); root_value = st.selectbox("Root value", options, index=options.index(configured) if configured in options else 0, help=help_text)
        if st.button("运行轨迹并写入 obs", type="primary"):
            use_rep = None if representation == "当前 X（所选 layer）" else representation
            result = _execute(st, terminal, method_label, lambda progress: (progress(0.1, "Building trajectory graph"), _engine(data).trajectory(method, use_rep=use_rep, key_added=key_added, root_cell=root_cell, root_obs=root_obs, root_value=root_value, n_neighbors=neighbors, n_components=components, cluster_key=cluster_key), progress(0.92, "保存细胞标签"))[1], "trajectory")
            if result is not None:
                terminal.write("伪时间已保存。")
                if method == "diffusion_pseudotime": terminal.write("扩散成分已保存。")
                st.rerun()
        from scMM.trajectory_ui import render_trajectory_inference

        if st.toggle("轨迹推断与分支", key="trajectory_inference_open"):
            render_trajectory_inference(st, data, terminal)
        plugin_ui.sections(st, "discovery", "trajectory")
    with plot_tab:
        from scMM.embedding_ui import render_embedding

        embeddings = list(data.obsm.keys())
        if not embeddings:
            st.info("请先运行降维。")
        else:
            configured, help_text = _parameter("discovery.embedding", ""); embedding = st.selectbox("嵌入", embeddings, index=embeddings.index(configured) if configured in embeddings else 0, help=help_text)
            render_embedding(st, data, embedding)

        plugin_ui.sections(st, "discovery", "embedding")
    with evaluation_tab:
        render_cluster_evaluation(st, data, clusters)
        plugin_ui.sections(st, "discovery", "evaluation")


def _bh_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted[order] = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.clip(adjusted, 0.0, 1.0)


def _var_labels(data, feature_ids, key):
    identifiers = pd.Index(feature_ids).astype(str)
    if key == "feature_id":
        return identifiers.to_numpy()
    values = data.var.reindex(identifiers)[key]
    return np.asarray([str(identifier) if pd.isna(value) or not str(value).strip() else str(value)
                       for identifier, value in zip(identifiers, values)])


def _volcano_selection_changed(st, plot_key, feature_ids, visible, mode, *, state_key="volcano_annotation_state"):
    from scMM.plot.volcano import selected_features
    state = st.session_state[state_key]
    chosen = selected_features(st.session_state.get(plot_key, {}), feature_ids)
    previous = state["selection"]
    added = [feature for feature in chosen if feature not in previous]
    removed = [feature for feature in previous if feature not in chosen]
    state["selection"] = chosen
    if mode == "仅自动":
        return
    with edit(st, st.session_state.get("data"), "手动标注", ui=[(state_key, "overrides")]):
        for feature in added or removed:
            state["overrides"].pop(feature, None)
            state["overrides"][feature] = feature not in visible


def _clear_markers(st, key):
    with edit(st, st.session_state.get("data"), "重置手动标注", ui=[(key, "overrides")]):
        st.session_state[key]["overrides"].clear()


def _render_differential_plots(st, data):
    import plotly.express as px
    from scipy import stats

    result = st.session_state.differential_result
    context = st.session_state.differential_context
    if result is None or result.empty or not context:
        return
    st.divider()
    st.subheader("差异代谢物可视化")
    a, b, c = st.columns(3)
    fdr_default, fdr_help = _parameter("analysis.diff_fdr", 0.05)
    fold_default, fold_help = _parameter("analysis.diff_log2fc", 1.0)
    labels_default, labels_help = _parameter("analysis.diff_label_count", 10)
    fdr_limit = a.number_input("FDR 阈值", 0.0, 1.0, float(fdr_default), help=fdr_help)
    fold_limit = b.number_input("|log2 FC| 阈值", 0.0, 100.0, float(fold_default), help=fold_help)
    st.session_state.enrichment_limits = (fdr_limit, fold_limit)
    label_count = c.number_input("最大标注数量", 0, 500, int(labels_default), help=labels_help, key="volcano_label_count")
    label_options = ["feature_id", *data.var.columns.astype(str)]
    index, help_text = _choice("analysis.volcano_var_label", label_options)
    label_key = st.selectbox("火山图文字使用的 var 标签", label_options, index=index, help=help_text, key="volcano_var_label")
    a, b, c = st.columns(3)
    label_size, label_help = _parameter("analysis.volcano_label_size", 10.)
    label_size = a.number_input("标注字号（pt）", 6., 48., float(label_size), help=label_help, key="volcano_label_size")
    modes = ["自动＋手动", "仅手动", "仅自动"]
    index, help_text = _choice("analysis.volcano_label_mode", modes)
    label_mode = b.selectbox("标注方式", modes, index=index, help=help_text, key="volcano_label_mode")
    scope = (id(data), id(result))
    state = st.session_state.get("volcano_annotation_state", {})
    if state.get("scope") != scope:
        state = dict(scope=scope, overrides={}, selection=[])
        st.session_state.volcano_annotation_state = state
    c.button("重置手动标注", key="volcano_reset_labels", on_click=_clear_markers, args=(st, "volcano_annotation_state"))
    from scMM.analysis.statistics import differential_summary
    summary = differential_summary(result, fdr_limit=fdr_limit, log2fc_limit=fold_limit)
    summary.insert(1, "feature_label", _var_labels(data, summary["feature_id"], label_key))
    first_columns = ["feature_id", "feature_label", "mz", "direction", "regulation", "FC", "log2_fold_change", "FDR"]
    first_columns = [name for name in first_columns if name in summary]
    summary = summary[first_columns + [name for name in summary if name not in first_columns]]
    st.markdown("##### 非靶向差异分析明细")
    st.caption(f"以 {context['group_b']} 为参照：FC = {context['group_a']} / {context['group_b']}。"
               f"方向表示均值变化；差异判定要求 FDR ≤ {fdr_limit:g} 且 |log2 FC| ≥ {fold_limit:g}。"
               "样本不足或 FC 无法解释时显示“无法判定”。")
    st.dataframe(summary, hide_index=True, use_container_width=True, height=420,
                 column_config={"feature_id": "特征 ID", "feature_label": "特征标签", "direction": "变化方向", "regulation": "差异判定",
                                "FC": st.column_config.NumberColumn("FC (A/B)", format="%.4g"),
                                "FDR": st.column_config.NumberColumn("FDR", format="%.4g")})
    st.download_button("下载非靶向差异分析明细 CSV", summary.to_csv(index=False).encode("utf-8-sig"),
                       "SCMeTA_untargeted_differential.csv", "text/csv", key="untargeted_summary_csv")
    current = st.session_state.result_table
    if current is not None and "log2_fold_change" in current and "cluster" not in current:
        st.session_state.result_table = summary
    volcano = result.copy()
    significant = summary["regulation"].isin(["上调", "下调"])
    volcano["label"] = ""
    from scMM.plot.volcano import volcano_figure, labelled_features
    automatic = volcano.loc[significant].sort_values("fdr")["feature_id"].astype(str).tolist()
    visible = labelled_features(automatic, state["overrides"], int(label_count), label_mode)
    labelled = volcano["feature_id"].astype(str).isin(visible)
    volcano.loc[labelled, "label"] = _var_labels(data, volcano.loc[labelled, "feature_id"], label_key)
    figure = volcano_figure(volcano, volcano["label"], group_a=context["group_a"], group_b=context["group_b"], annotation_size=label_size)
    figure.update_layout(clickmode="event+select", dragmode="pan", uirevision=str(scope))
    figure.update_traces(selectedpoints=[], selected=dict(marker=dict(opacity=.75)), unselected=dict(marker=dict(opacity=.75)))
    from scMM.plot.interaction import constrain_zoom
    constrain_zoom(figure)
    plot_key = f"volcano_selection_{id(data)}_{id(result)}"
    plotted_ids = [str(row[0]) for row in figure.data[0].customdata]
    plot_signature = (tuple(zip(volcano.loc[labelled, "feature_id"].astype(str), volcano.loc[labelled, "label"])), label_size)
    if state.get("plot_signature") != plot_signature:
        state["selection"] = []
        state["plot_signature"] = plot_signature
    st.plotly_chart(figure, use_container_width=True, key=plot_key, selection_mode="points",
                    on_select=lambda: _volcano_selection_changed(st, plot_key, plotted_ids, visible, label_mode))
    _plotly_with_export(st, figure, "differential_volcano", render=False)
    st.caption("直接点击数据点切换标注，可连续点选多个点；Shift＋点击可调整选点。手动标注优先，超过上限时保留最近选择的标注。重绘与导出使用当前标注。")

    options = result["feature_id"].astype(str).tolist()
    selection_default, selection_help = _parameter("analysis.diff_features", [])
    selected_default = [value for value in selection_default if value in options] or options[: min(4, len(options))]
    selected = st.multiselect("用于分布图的代谢物", options, default=selected_default, help=selection_help)
    a, b, c, d = st.columns(4)
    plot_index, plot_help = _choice("analysis.diff_plot_type", ["小提琴图", "箱线图"])
    plot_type = a.selectbox("分布图类型", ["小提琴图", "箱线图"], index=plot_index, help=plot_help)
    points_default, points_help = _parameter("analysis.diff_show_points", True)
    show_points = b.checkbox("显示散点", bool(points_default), help=points_help)
    zeros_default, zeros_help = _parameter("analysis.diff_remove_zeros", False)
    remove_zeros = c.checkbox("删除零值", bool(zeros_default), help=zeros_help)
    test_index, test_help = _choice("analysis.diff_plot_test", ["mannwhitney", "welch"])
    plot_test = d.selectbox("图中统计检验", ["mannwhitney", "welch"], index=test_index, help=test_help)
    if not selected:
        return
    groups = data.obs[context["group_key"]].astype(str)
    keep = groups.isin([str(context["group_a"]), str(context["group_b"])]).to_numpy()
    if hasattr(data, "cell_keep_mask"):
        keep &= data.cell_keep_mask()
    indices = [data.var_names.get_loc(feature) for feature in selected]
    values = _dense(data.X[np.ix_(keep, indices)])
    wide = pd.DataFrame(values, columns=selected)
    wide["group"] = groups.to_numpy()[keep]
    long = wide.melt(id_vars="group", var_name="feature", value_name="intensity").dropna()
    if remove_zeros:
        long = long[long["intensity"] != 0]
    test_rows = []
    for feature in selected:
        left = long.loc[(long["feature"] == feature) & (long["group"] == str(context["group_a"])), "intensity"]
        right = long.loc[(long["feature"] == feature) & (long["group"] == str(context["group_b"])), "intensity"]
        if len(left) and len(right):
            if plot_test == "mannwhitney":
                statistic, p_value = stats.mannwhitneyu(left, right, alternative="two-sided")
            else:
                statistic, p_value = stats.ttest_ind(left, right, equal_var=False, nan_policy="omit")
        else:
            statistic, p_value = np.nan, np.nan
        test_rows.append({"feature": feature, "n_A": len(left), "n_B": len(right), "statistic": statistic, "p_value": p_value})
    test_frame = pd.DataFrame(test_rows)
    finite = test_frame["p_value"].notna()
    test_frame["fdr"] = np.nan
    if finite.any():
        test_frame.loc[finite, "fdr"] = _bh_adjust(test_frame.loc[finite, "p_value"])
    points = "all" if show_points else False
    if plot_type == "小提琴图":
        distribution = px.violin(long, x="group", y="intensity", color="group", facet_col="feature", facet_col_wrap=3, box=True, points=points, color_discrete_sequence=px.colors.qualitative.Plotly, custom_data=["feature", "group"])
    else:
        distribution = px.box(long, x="group", y="intensity", color="group", facet_col="feature", facet_col_wrap=3, points=points, color_discrete_sequence=px.colors.qualitative.Plotly, custom_data=["feature", "group"])
    _match_distribution_colors(distribution)
    distribution.update_yaxes(matches=None)
    distribution.update_layout(height=max(460, 300 * ((len(selected) + 2) // 3)), showlegend=False)
    colors, significance_mode = _distribution_controls(st, list(dict.fromkeys(long.group)), "diff_distribution")
    _style_distribution(distribution, colors)
    from scMM.plot.distribution import annotate_distribution
    comparisons = [dict(feature=row["feature"], groups=[str(context["group_a"]), str(context["group_b"])],
                        p_value=row["p_value"]) for row in test_rows]
    annotate_distribution(distribution, comparisons, significance_mode)
    _plotly_with_export(st, distribution, "differential_distribution")
    st.caption("统计检验针对当前图中数据重新计算；选择“删除零值”时样本量会随特征变化。")
    st.dataframe(test_frame, use_container_width=True, hide_index=True)


def _file_label_rows(obs, files, column):
    labels = {}
    if column in obs:
        grouped = obs[column].groupby(obs["source_file"].astype(str), sort=False, observed=True)
        for name, group in grouped:
            values = group.dropna().astype(str).unique()
            if len(values) == 1:
                labels[name] = values[0]
    return [{"source_file": name, "label": labels.get(name, "")} for name in files]


def _file_label_tool(st, data):
    if "source_file" not in data.obs:
        st.info("当前数据缺少源文件信息，请重新导入原始文件。")
        return
    with section(st, "按质谱文件赋予实验标签"):
        column = st.text_input("写入 obs 的列名", value="experimental_group", key="file_label_column")
        files = sorted(data.obs["source_file"].dropna().astype(str).unique())
        selected = data.uns.get("analysis_source_files")
        selected = files if selected is None else [name for name in selected if name in files]
        if files:
            chosen = st.multiselect("纳入后续分析的文件", files, default=selected, key=f"analysis_files_{id(data)}")
            if st.button("应用文件选择", key="apply_analysis_files", disabled=not chosen):
                with edit(st, data, "应用文件选择", uns=["analysis_source_files"]):
                    if set(chosen) == set(files):
                        data.uns.pop("analysis_source_files", None)
                    else:
                        data.uns["analysis_source_files"] = list(chosen)
                st.session_state.update(supervised=None, result_table=pd.DataFrame(),
                                        differential_result=pd.DataFrame(), differential_context=None)
                for key in ("correlation_distribution_result", "differential_heatmap_result",
                            "correlation_heatmap_result", "file_qc_heatmap_result", "cluster_evaluation", "cluster_scan", "association_result"):
                    st.session_state.pop(key, None)
                st.rerun()
            st.caption("选择全部文件并应用可恢复完整文件范围。其他细胞筛选规则叠加生效。")
        rows = _file_label_rows(data.obs, files, column)
        labels = draft_editor(st, pd.DataFrame(rows, columns=["source_file", "label"]), title="文件标签",
                                disabled=["source_file"], hide_index=True,
                                use_container_width=True, key=f"file_labels_{column}")
        if st.button("将文件标签写入对应细胞", key="apply_file_labels"):
            if not column.strip() or column in {"source_file", "frame_id"} or column.startswith("cell_keep_"):
                st.error("请填写实验标签列名，例如 group、diagnosis 或 treatment。")
            else:
                mapping = labels.set_index("source_file")["label"].replace("", pd.NA).dropna().to_dict()
                mapped = data.obs["source_file"].astype(str).map(mapping)
                existing = data.obs[column].astype(object) if column in data.obs else pd.Series(pd.NA, index=data.obs_names)
                paths = [("files", source, column) for source in mapping]
                with edit(st, data, "将文件标签写入对应细胞", obs=[column], uns=paths):
                    data.obs[column] = mapped.where(mapped.notna(), existing)
                    for source, value in mapping.items():
                        data.uns.setdefault("files", {}).setdefault(source, {})[column] = str(value)
                st.success(f"已为 {int(mapped.notna().sum())} 个细胞保存标签 {column}。")


def _match_distribution_colors(figure):
    for trace in figure.data:
        if trace.type in {"violin", "box"}:
            color = trace.line.color or trace.marker.color
            if isinstance(color, str):
                trace.line.color = color
                trace.marker.color = color
                trace.fillcolor = color
    return figure


def _distribution_controls(st, groups, key, *, colors=None, mode="stars"):
    import plotly.express as px

    a, b = st.columns(2)
    show = a.checkbox("显示统计检验标注", value=mode != "none", key=f"{key}_statistics")
    label_mode = b.selectbox("显著性表示", ["星号", "p 值"], index=int(mode == "p"), key=f"{key}_significance",
                            help="星号按原始 p 值标注：* ≤ 0.05，** ≤ 0.01，*** ≤ 0.001，**** ≤ 0.0001；ns 表示 p > 0.05。")
    styles = {}
    with section(st, "分组形状与散点颜色"):
        for index, group in enumerate(groups):
            defaults = (colors or {}).get(group, {})
            default = px.colors.qualitative.Plotly[index % len(px.colors.qualitative.Plotly)]
            a, b = st.columns(2)
            shape = a.color_picker(f"{group} · 形状", defaults.get("shape", default), key=f"{key}_shape_{group}")
            points = b.color_picker(f"{group} · 散点", defaults.get("points", default), key=f"{key}_points_{group}")
            styles[group] = dict(shape=shape, points=points)
    return styles, ("stars" if label_mode == "星号" else "p") if show else "none"


def _style_distribution(figure, colors):
    for trace in figure.data:
        style = colors.get(trace.name, {})
        if trace.type in {"violin", "box"}:
            trace.update(fillcolor=style["shape"], line_color=style["shape"], marker_color=style["points"])
            if trace.type == "violin":
                trace.spanmode = "hard"
        elif trace.type in {"scatter", "scattergl"}:
            trace.marker.color = style["points"]
    figure.update_layout(meta=dict(figure.layout.meta or {}, scmm_distribution_colors=colors))


def _targeted_analysis(st, data, group_key):
    import plotly.express as px
    from scMM.analysis.statistics import compare_groups

    available = data.var_names[data.feature_keep_mask()].astype(str).tolist()
    selected = st.multiselect("靶向特征", available, default=available[:min(3, len(available))], key="target_features")
    group_values = sorted(data.obs[group_key].dropna().astype(str).unique())
    groups = st.multiselect("展示的实验组", group_values, default=group_values, key="target_groups")
    a, b, c = st.columns(3)
    include_zeros = a.checkbox("靶向分析使用零值", value=True)
    show_points = b.checkbox("靶向图显示散点", value=True)
    method = c.selectbox("靶向统计检验", ["ANOVA", "Kruskal-Wallis", "Welch", "Mann-Whitney"])
    pairwise = method in {"Welch", "Mann-Whitney"}
    if pairwise:
        pair = st.multiselect("两组比较（选择两个实验组）", groups, default=groups[:2], max_selections=2, key="target_pair")
    else:
        pair = groups
    if not selected or len(groups) < 2:
        st.info("请选择特征及至少两个实验组。")
        return
    from itertools import combinations
    extra_pairs = st.multiselect("附加两两组间检验", list(combinations(groups, 2)),
                                 format_func=lambda pair: f"{pair[0]} vs {pair[1]}", key="target_extra_pairs")
    plot_type = st.selectbox("靶向分布图类型", ["小提琴图", "箱线图"], key="target_plot_type")
    colors, significance_mode = _distribution_controls(st, groups, "target_distribution")
    keep = data.cell_keep_mask() & data.obs[group_key].notna().to_numpy() & data.obs[group_key].astype(str).isin(groups).to_numpy()
    positions = data.var_names.get_indexer(selected)
    matrix = _dense(data.X[np.ix_(keep, positions)])
    frame = pd.DataFrame(matrix, columns=selected)
    frame["group"] = data.obs.loc[keep, group_key].astype(str).to_numpy()
    long = frame.melt(id_vars="group", var_name="feature", value_name="intensity").dropna()
    if not include_zeros:
        long = long[long.intensity != 0]

    st.markdown("##### 两分布比较")
    pending = st.session_state.pop("target_pending_pairs", None)
    if pending:
        for suffix, (feature, group) in zip(["a", "b"], pending):
            st.session_state[f"target_compare_feature_{suffix}"] = feature
            st.session_state[f"target_compare_group_{suffix}"] = group
    defaults = {
        "target_compare_feature_a": (selected, selected[0]),
        "target_compare_feature_b": (selected, selected[0]),
        "target_compare_group_a": (groups, groups[0]),
        "target_compare_group_b": (groups, groups[1]),
    }
    for key, (options, fallback) in defaults.items():
        if st.session_state.get(key) not in options:
            st.session_state[key] = fallback
    a, b = st.columns(2)
    feature_a = a.selectbox("A：特征", selected, key="target_compare_feature_a")
    group_a = a.selectbox("A：实验组", groups, key="target_compare_group_a")
    feature_b = b.selectbox("B：特征", selected, key="target_compare_feature_b")
    group_b = b.selectbox("B：实验组", groups, key="target_compare_group_b")
    compare_method = st.selectbox("两分布检验方法", ["Welch", "Mann-Whitney"], key="target_compare_method")
    signature = (feature_a, group_a, feature_b, group_b, compare_method, include_zeros, group_key)
    identical = (feature_a, group_a) == (feature_b, group_b)
    if st.button("运行两分布比较", key="target_compare_run", disabled=identical):
        st.session_state.target_comparison = signature
    if identical:
        st.caption("请为 A、B 选择不同的特征或实验组。")
    comparison = None
    if st.session_state.get("target_comparison") == signature and not identical:
        sample_a = long.loc[(long.feature == feature_a) & (long.group == group_a), "intensity"]
        sample_b = long.loc[(long.feature == feature_b) & (long.group == group_b), "intensity"]
        statistic, pvalue = compare_groups([sample_a, sample_b], compare_method)
        comparison = dict(feature_a=feature_a, group_a=group_a, feature_b=feature_b, group_b=group_b,
                          n_a=len(sample_a), n_b=len(sample_b), test=compare_method, statistic=statistic, p_value=pvalue)
        if np.isfinite(pvalue):
            st.success(f"A: {feature_a} / {group_a} (n={len(sample_a)})；B: {feature_b} / {group_b} (n={len(sample_b)})；{compare_method} p={pvalue:.4g}")
        else:
            st.info("当前两个分布的有效数据不足以计算 p 值，请检查组别、零值设置和样本数。")
    rows = []
    comparisons = []
    for feature in selected:
        samples = [long.loc[(long.feature == feature) & (long.group == group), "intensity"] for group in pair]
        statistic, pvalue = compare_groups(samples, method) if len(pair) >= 2 else (np.nan, np.nan)
        rows.append({"feature": feature, "test": method, "groups": " / ".join(pair), "statistic": statistic, "p_value": pvalue})
        comparisons.append(dict(feature=feature, groups=pair, p_value=pvalue,
                                prefix=f"{method}: " if len(pair) > 2 else ""))
        for group_left, group_right in extra_pairs:
            if pairwise and set(pair) == {group_left, group_right} and method == compare_method:
                continue
            samples = [long.loc[(long.feature == feature) & (long.group == group), "intensity"]
                       for group in (group_left, group_right)]
            statistic, pvalue = compare_groups(samples, compare_method)
            rows.append(dict(feature=feature, test=compare_method, groups=f"{group_left} / {group_right}",
                             statistic=statistic, p_value=pvalue))
            comparisons.append(dict(feature=feature, groups=[group_left, group_right], p_value=pvalue))
    result = pd.DataFrame(rows)
    result["fdr"] = np.nan
    finite = result.p_value.notna()
    if finite.any():
        result.loc[finite, "fdr"] = _bh_adjust(result.loc[finite, "p_value"])
    plotter = px.violin if plot_type == "小提琴图" else px.box
    figure = plotter(long, x="group", y="intensity", color="group", facet_col="feature", facet_col_wrap=3,
                       **({"box": True} if plot_type == "小提琴图" else {}), points=False,
                       color_discrete_sequence=px.colors.qualitative.Plotly,
                       category_orders={"group": groups, "feature": selected}, custom_data=["feature", "group"])
    _match_distribution_colors(figure)
    if show_points:
        for trace in list(figure.data):
            figure.add_scatter(x=trace.x, y=trace.y, xaxis=trace.xaxis, yaxis=trace.yaxis,
                               mode="markers", marker=dict(size=4, opacity=.65, color=trace.line.color),
                               line=dict(color=trace.line.color), legendgroup=trace.legendgroup,
                               customdata=trace.customdata, name=trace.name, showlegend=False,
                               hovertemplate="%{customdata[0]} · %{customdata[1]}<br>%{y}<extra></extra>")
    figure.update_yaxes(matches=None)
    if comparison is not None:
        if feature_a == feature_b:
            if not any(row["feature"] == feature_a and set(row["groups"]) == {group_a, group_b}
                       and row["p_value"] == comparison["p_value"] for row in comparisons):
                comparisons.append(dict(feature=feature_a, groups=[group_a, group_b], p_value=comparison["p_value"]))
        else:
            for feature, group in [(feature_a, group_a), (feature_b, group_b)]:
                comparisons.append(dict(feature=feature, groups=[group], p_value=comparison["p_value"], prefix="A vs B: "))
    _style_distribution(figure, colors)
    from scMM.plot.distribution import annotate_distribution
    annotate_distribution(figure, comparisons, significance_mode)
    figure.update_layout(title="靶向特征分组比较", height=max(520, 350 * ((len(selected) + 2) // 3)), showlegend=True)
    # Point selection identifies feature/group combinations directly on the plot.
    from scMM.plot.interaction import constrain_zoom
    constrain_zoom(figure)
    event = st.plotly_chart(figure, key="targeted_selection", use_container_width=True,
                            on_select="rerun", selection_mode=("points", "box", "lasso"))
    _plotly_with_export(st, figure, "targeted_distribution", render=False)
    st.dataframe(result, hide_index=True, use_container_width=True)
    if comparison is not None:
        st.dataframe(pd.DataFrame([comparison]), hide_index=True, use_container_width=True)
    state = event.get("selection", {}) if hasattr(event, "get") else {}
    chosen = []
    for point in state.get("points", []):
        custom = point.get("customdata", [])
        if hasattr(custom, "get"):
            values = list(custom.values())
            feature = custom.get("feature", custom.get("0", values[0] if values else None))
            group = custom.get("group", custom.get("1", values[1] if len(values) > 1 else None))
        else:
            feature, group = custom[:2] if len(custom) >= 2 else (None, None)
        if feature in selected and group in groups and (feature, group) not in chosen:
            chosen.append((feature, group))
    if chosen:
        st.caption("图中已选分布：" + "；".join(f"{feature} / {group}" for feature, group in chosen))
    if st.button("将图选的两个分布填入比较栏", disabled=len(chosen) != 2, key="target_apply_selection"):
        st.session_state.target_pending_pairs = chosen
        st.rerun()
    st.caption(
        "使用方法：① 在上方选择要展示的特征和实验组。② 在“两分布比较”中分别指定 A、B 的特征与实验组，"
        "选择 Welch 或 Mann–Whitney 后点击“运行两分布比较”。同一特征配两个实验组可比较组间差异；"
        "两个特征配相同实验组可比较该组中两个特征的强度。③ 图选方式：打开散点，按住 Shift 连续点选两个分布中的"
        "任意细胞点，或使用框选/套索圈出两个分布，再点击“将图选的两个分布填入比较栏”，随后运行比较。"
        "检验使用所选分布的全部有效细胞；零值是否纳入由“靶向分析使用零值”决定。跨特征比较请使用可比较的强度尺度。"
        "“附加两两组间检验”可添加多组比较，使用“两分布检验方法”指定的检验。星号对应原始 p 值："
        "* ≤ 0.05，** ≤ 0.01，*** ≤ 0.001，**** ≤ 0.0001；ns 表示 p > 0.05。"
    )


def _heatmap_ui(st, data, kind, *, group_key=None):
    from scMM.analysis.heatmaps import expression_matrix, heatmap_figure

    titles = {"differential": "差异特征表达热图", "correlation": "特征相关性热图", "file_qc": "测量文件 pseudobulk 质控热图"}
    with section(st, "差异特征多组比较" if kind == "differential" else titles[kind]):
        available = data.var_names[data.feature_keep_mask()].astype(str).tolist()
        defaults = available[:min(30, len(available))]
        if kind == "differential":
            differential = st.session_state.differential_result
            fdr_limit = st.number_input("热图差异特征 FDR 上限", 0.0, 1.0, .05, key=f"{kind}_fdr")
            if differential is not None and not differential.empty:
                defaults = [name for name in differential.loc[differential.fdr <= fdr_limit, "feature_id"].astype(str) if name in available][:50]
            else:
                defaults = [name for name in st.session_state.get("target_features", []) if name in available]
            st.caption("默认选择当前差异分析中满足 FDR 阈值的特征；也可手动选择靶向特征。")
        features = st.multiselect("热图特征", available, default=defaults, key=f"{kind}_features")
        if kind == "differential":
            from scMM.group_comparison_ui import render_group_comparison

            plot_kind = st.radio("多组比较图形", ["表达热图", "分组气泡图", "森林图矩阵"], horizontal=True, key="differential_compare_kind")
            if plot_kind != "表达热图":
                render_group_comparison(st, data, features, group_key, plot_kind)
                return
        a, b, c = st.columns(3)
        sample_mode = a.selectbox("样本单位", ["单个细胞", "质谱文件 pseudobulk"], index=1 if kind == "file_qc" else 0,
                                  disabled=kind == "file_qc", key=f"{kind}_sample_mode")
        value, help_text = _parameter("heatmap.cell_limit", 500)
        cell_limit = st.number_input("最多展示细胞数（0=全部）", 0, 1000000, int(value), step=100, help=help_text, key=f"{kind}_cell_limit") if kind == "differential" and sample_mode == "单个细胞" else 0
        index, help_text = _choice("heatmap.aggregate", ["mean", "sum", "median"])
        aggregate = b.selectbox("文件聚合", ["mean", "sum", "median"], index=index, help=help_text, key=f"{kind}_aggregate")
        cmap_options = ["Viridis", "RdBu", "Spectral", "Turbo", "Plasma", "Cividis", "Inferno"]
        index, help_text = _choice("heatmap.cmap", cmap_options)
        cmap = c.selectbox("热图 cmap", cmap_options, index=index, help=help_text, key=f"{kind}_cmap")
        a, b = st.columns(2)
        obs_key = a.selectbox("样本/组别文字使用的 obs", ["cell/file ID", *data.obs.columns.astype(str)], key=f"{kind}_obs_label")
        var_key = b.selectbox("特征文字使用的 var", ["feature_id", *data.var.columns.astype(str)], key=f"{kind}_var_label")
        annotation_keys = st.multiselect("样本分组色条使用的 obs（可多选）", data.obs.columns.astype(str).tolist(),
                                         help="每个字段显示一条分组色条。关闭样本层次聚类时，按所选字段的先后顺序分组，组别按首次出现的顺序排列，同组内保留样本原始顺序。",
                                         key=f"{kind}_annotation_keys") if kind == "differential" else []
        show_features = a.checkbox("显示特征文字", value=True, key=f"{kind}_show_features")
        show_samples = b.checkbox("显示样本/组别文字", value=kind == "file_qc", key=f"{kind}_show_samples")
        cluster_rows = a.checkbox("行层次聚类", value=True, key=f"{kind}_cluster_rows")
        cluster_columns = b.checkbox("列层次聚类", value=True, key=f"{kind}_cluster_columns")
        methods = ["average", "complete", "single", "ward"]
        index, help_text = _choice("heatmap.linkage", methods)
        method = a.selectbox("Linkage 方法", methods, index=index, help=help_text, key=f"{kind}_linkage")
        metrics = ["euclidean", "correlation", "cosine"]
        index, help_text = _choice("heatmap.distance", metrics)
        metric = b.selectbox("聚类距离", metrics, index=index, help=help_text, disabled=method == "ward", key=f"{kind}_distance")
        transforms = ["none", "log1p", "feature z-score"]
        index, help_text = _choice("heatmap.transform", transforms)
        transform = a.selectbox("表达值变换", transforms, index=index, help=help_text, key=f"{kind}_transform")
        correlation_method = b.selectbox("相关系数", ["pearson", "spearman", "kendall"], disabled=kind != "correlation", key=f"{kind}_correlation")
        annotate = st.checkbox("在格内显示 R²" if kind == "file_qc" else "在格内显示数值", value=kind == "file_qc", key=f"{kind}_annotate")
        if kind == "file_qc":
            st.caption("按来源文件聚合有效细胞，计算文件间的 Pearson 相关系数，并显示 R²=r²。不同实验标签混在同一文件时，标签显示 mixed。")
        if st.button("绘制热图", key=f"{kind}_run"):
            def build_heatmap(progress):
                progress(.1, "准备热图矩阵")
                if not features:
                    raise ValueError("请至少选择一个特征。")
                metadata_keys = list(dict.fromkeys(([obs_key] if obs_key != "cell/file ID" else []) + annotation_keys))
                matrix, sample_metadata = expression_matrix(data, features, pseudobulk=sample_mode != "单个细胞" or kind == "file_qc",
                                                            aggregate=aggregate, obs_key=metadata_keys)
                sample_labels = sample_metadata[obs_key].astype(str) if obs_key != "cell/file ID" else pd.Series(matrix.index, index=matrix.index)
                if cell_limit and len(matrix) > cell_limit:
                    indices = np.sort(np.random.default_rng(42).choice(len(matrix), size=cell_limit, replace=False))
                    matrix = matrix.iloc[indices]
                    sample_labels = sample_labels.reindex(matrix.index)
                if transform == "log1p":
                    if (matrix.to_numpy() < 0).any():
                        raise ValueError("log1p 表达热图使用非负强度，请选择 none 或 feature z-score。")
                    matrix = np.log1p(matrix)
                elif transform == "feature z-score":
                    matrix = (matrix - matrix.mean()) / matrix.std(ddof=0).replace(0, 1)
                feature_labels = _var_labels(data, matrix.columns, var_key)
                if kind == "differential":
                    values = matrix.T
                    row_labels, column_labels = feature_labels, sample_labels.to_numpy()
                    show_rows, show_columns = show_features, show_samples
                    value_range = None
                elif kind == "correlation":
                    values = matrix.corr(method=correlation_method)
                    row_labels = column_labels = feature_labels
                    show_rows = show_columns = show_features
                    value_range = (-1, 1)
                else:
                    values = matrix.T.corr(method="pearson") ** 2
                    row_labels = column_labels = sample_labels.reindex(values.index).to_numpy()
                    show_rows = show_columns = show_samples
                    value_range = (0, 1)
                progress(.65, "层次聚类与热图布局")
                figure = heatmap_figure(values, title=titles[kind] + (" · R²" if kind == "file_qc" else ""), row_labels=row_labels, column_labels=column_labels,
                                        show_rows=show_rows, show_columns=show_columns,
                                        cluster_rows=cluster_rows, cluster_columns=cluster_columns,
                                        method=method, metric="euclidean" if method == "ward" else metric,
                                        cmap=cmap, annotate=annotate, value_range=value_range,
                                        column_annotations=sample_metadata[annotation_keys] if annotation_keys else None)
                figure.update_layout(meta={**(figure.layout.meta or {}), "scmm_cmap": cmap})
                return figure, values
            _execute(st, _terminal(st), titles[kind], build_heatmap,
                     on_success=lambda result: st.session_state.update({f"{kind}_heatmap_result": result}))
        result = st.session_state.get(f"{kind}_heatmap_result")
        if result is not None:
            figure, values = result
            _plotly_with_export(st, figure, f"{kind}_heatmap")
            st.download_button("下载热图数值 CSV", values.to_csv().encode("utf-8-sig"), f"{kind}_heatmap.csv", key=f"{kind}_csv")


def _correlation_distribution_ui(st, data):
    from scMM.analysis.statistics import feature_correlations
    from scMM.plot.correlation import correlation_figure
    from scMM.plot.volcano import labelled_features
    from scMM.plot.interaction import constrain_zoom

    st.subheader("一个变量与所有特征的相关系数分布")
    active_features = set(data.var_names[data.feature_keep_mask()])
    coordinates = {name: descriptor for name, descriptor in _gate_coordinates(data).items()
                   if descriptor[0] == "obs" or (descriptor[0] == "feature" and descriptor[1] in active_features)}
    if not coordinates:
        return
    a, b, c = st.columns(3)
    options = list(coordinates)
    first_feature = next((i for i, descriptor in enumerate(coordinates.values()) if descriptor[0] == "feature"), 0)
    index, help_text = _choice("analysis.correlation_target", options, first_feature)
    target = a.selectbox("相关分布的目标 obs / 特征", options, index=index, key="corr_target", help=help_text)
    methods = ["pearson", "spearman", "kendall"]
    index, help_text = _choice("analysis.distribution_correlation_method", methods)
    method = b.selectbox("分布图相关系数", methods, index=index, key="corr_method", help=help_text)
    value, help_text = _parameter("analysis.correlation_include_zeros", True)
    include_zeros = c.checkbox("分布图计算使用零值", value, key="corr_zeros", help=help_text)
    if st.button("计算所有特征的相关系数", key="corr_compute"):
        descriptor = coordinates[target]
        values = _gate_values(data, descriptor)
        _execute(st, _terminal(st), "逐特征相关性", lambda progress: feature_correlations(
            data, values, method=method, include_zeros=include_zeros,
            exclude_feature=descriptor[1] if descriptor[0] == "feature" else None, progress=progress),
            on_success=lambda result: st.session_state.update(correlation_distribution_result={
                "data_id": id(data), "result": result, "target": target, "method": method,
                "layer": data.uns.get("active_layer", "X")}))
    stored = st.session_state.get("correlation_distribution_result")
    if not stored or stored["data_id"] != id(data):
        return
    result = stored["result"]
    valid = result.loc[np.isfinite(result.correlation)].copy()
    if valid.empty:
        st.info("当前细胞中没有可计算相关系数的特征，需要至少 3 个有效观测且变量具有变化。")
        return
    st.caption(f"目标 {stored['target']}，数据层 {stored['layer']}。可计算 {len(valid)} 个特征，"
               f"样本不足或常量特征 {len(result) - len(valid)} 个。")
    a, b, c = st.columns(3)
    label_options = ["feature_id", *data.var.columns.astype(str)]
    index, help_text = _choice("analysis.correlation_var_label", label_options)
    label_key = a.selectbox("相关图名称使用的 var 字段", label_options, index=index, key="corr_var_label", help=help_text)
    value, help_text = _parameter("analysis.correlation_label_count", 10)
    maximum = b.number_input("相关图最大标注数量", 0, 500, int(value), key="corr_label_count", help=help_text)
    value, help_text = _parameter("analysis.correlation_label_size", 10.)
    size = c.number_input("相关图标注字号（pt）", 6., 48., float(value), key="corr_label_size", help=help_text)
    modes = ["自动＋手动", "仅手动", "仅自动"]
    index, help_text = _choice("analysis.correlation_label_mode", modes)
    mode = a.selectbox("相关图标注方式", modes, index=index, key="corr_label_mode", help=help_text)
    scope = (id(data), id(result))
    state_key = "correlation_annotation_state"
    state = st.session_state.get(state_key, {})
    if state.get("scope") != scope:
        state = dict(scope=scope, overrides={}, selection=[], chosen=[])
        st.session_state[state_key] = state
    chosen = st.multiselect("指定标注的特征", valid.feature_id.tolist(), default=state.get("chosen", []),
                            format_func=lambda feature: str(_var_labels(data, [feature], label_key)[0]),
                            key=f"corr_named_features_{id(result)}")
    if chosen != state.get("chosen", []):
        with edit(st, data, "指定标注的特征", ui=[(state_key, "chosen")]):
            state["chosen"] = chosen
    c.button("重置相关图手动标注", on_click=_clear_markers, args=(st, state_key), key="corr_reset")
    ranked = valid.iloc[np.argsort(-np.abs(valid.correlation.to_numpy()), kind="stable")].feature_id.tolist()
    automatic = list(dict.fromkeys([*chosen, *(ranked if mode != "仅手动" else [])]))
    overrides = {**{feature: True for feature in chosen}, **state["overrides"]}
    visible = labelled_features(automatic, overrides, int(maximum), mode)
    valid["label"] = ""
    mask = valid.feature_id.isin(visible)
    valid.loc[mask, "label"] = _var_labels(data, valid.loc[mask, "feature_id"], label_key)
    figure = correlation_figure(valid, valid.label, target=stored["target"], method=stored["method"], annotation_size=size)
    signature = (tuple(valid.label), size)
    if state.get("plot_signature") != signature:
        state["selection"] = []
        state["plot_signature"] = signature
    figure.update_layout(clickmode="event+select", dragmode="pan", uirevision=str(scope))
    figure.update_traces(selectedpoints=[], selected=dict(marker=dict(opacity=.8)), unselected=dict(marker=dict(opacity=.8)))
    constrain_zoom(figure)
    plot_key = f"corr_distribution_plot_{id(result)}"
    ids = valid.feature_id.astype(str).tolist()
    st.plotly_chart(figure, use_container_width=True, key=plot_key, selection_mode="points",
                    on_select=lambda: _volcano_selection_changed(st, plot_key, ids, visible, mode, state_key=state_key))
    _plotly_with_export(st, figure, "correlation_distribution", render=False)
    st.caption("点击点可切换名称标注，Shift＋点击可多选，也可在上方指定特征。背景及百分比表示正、负相关特征的占比。")
    st.download_button("下载逐特征相关系数 CSV", result.to_csv(index=False).encode("utf-8-sig"),
                       "SCMeTA_feature_correlations.csv", "text/csv", key="corr_csv")


def _association_ui(st, data):
    from functools import partial

    from scMM.analysis.statistics import numeric_association
    from scMM.plot.association import association_figure, redraw_association
    from scMM.plot.density import CONTOUR_PALETTES

    st.subheader("两变量相关性：特征 / 数值型 obs")
    active_features = set(data.var_names[data.feature_keep_mask()].astype(str))
    coordinates = {name: descriptor for name, descriptor in _gate_coordinates(data).items()
                   if descriptor[0] == "obs" or (descriptor[0] == "feature" and descriptor[1] in active_features)}
    variables = sorted(coordinates, key=lambda name: coordinates[name][0] != "feature")
    if len(variables) < 2:
        return

    modes = ["单个变量对", "按 obs 分组比较", "叠加多个变量对"]
    mode = st.selectbox("相关性比较方式", modes, key="association_mode")
    group_key, selected_groups, groups = None, [], None
    n_pairs = 1
    if mode == modes[1]:
        if not len(data.obs.columns):
            st.info("请先在 obs 中保存分组标签。")
            return
        a, b = st.columns(2)
        group_keys = sorted(data.obs.columns, key=lambda key: pd.api.types.is_numeric_dtype(data.obs[key]))
        group_key = a.selectbox("分组 obs 字段", group_keys, key="association_group_key")
        groups = data.obs[group_key].astype("string")
        levels = groups[data.cell_keep_mask()].dropna().unique().tolist()
        selected_groups = b.multiselect("比较的组别", levels, default=levels[:2], max_selections=10,
                                       key=f"association_groups_{group_key}")
    elif mode == modes[2]:
        n_pairs = st.number_input("变量对数量", 2, 10, 2, key="association_pair_count")

    pairs = []
    for i in range(n_pairs):
        a, b = st.columns(2)
        x_label, y_label = ("相关性 X", "相关性 Y") if n_pairs == 1 else (f"第 {i+1} 对 X", f"第 {i+1} 对 Y")
        xname = a.selectbox(x_label, variables, key=f"association_x_{i}")
        yname = b.selectbox(y_label, variables, index=min(i + 1, len(variables) - 1), key=f"association_y_{i}")
        pairs.append((xname, yname))
    pairs = list(dict.fromkeys(pairs))

    a, b, c = st.columns(3)
    log_x = a.checkbox("X 轴使用对数尺度", key="association_log_x")
    log_y = b.checkbox("Y 轴使用对数尺度", key="association_log_y")
    show_fit = c.checkbox("显示拟合线与置信区间", value=True, key="association_show_fit")
    include_zeros = a.checkbox("相关性使用零值", value=True, key="association_include_zeros")
    confidence = b.number_input("拟合均值置信水平", .8, .999, .95, key="association_confidence")
    permutations = c.number_input("置换检验次数", 99, 99999, 999, step=100, key="association_permutations")
    seed = c.number_input("相关性随机种子", 0, 2147483647, 42, key="association_seed")
    if log_x or log_y:
        st.caption("对数轴只纳入正值。相关系数、置换检验、拟合和边缘分布均按选定的坐标尺度计算。")

    marginal_styles = {"None": "无", "KDE": "核密度曲线", "Histogram": "概率密度直方图"}
    x_distribution = a.selectbox("X 轴边缘分布", list(marginal_styles), format_func=marginal_styles.get,
                                 key="association_x_distribution")
    y_distribution = b.selectbox("Y 轴边缘分布", list(marginal_styles), format_func=marginal_styles.get,
                                 key="association_y_distribution")
    bins = c.number_input("边缘直方图箱数", 5, 100, 25, key="association_marginal_bins") if "Histogram" in (
        x_distribution, y_distribution) else 25
    x_bandwidth = y_bandwidth = 1.
    if x_distribution == "KDE":
        value, help_text = _bounded_default("association.x_bandwidth", 1., .1, 5.)
        x_bandwidth = a.number_input("X 轴核密度带宽倍率", .1, 5., float(value), .1, help=help_text,
                                     key="association_x_bandwidth")
    if y_distribution == "KDE":
        value, help_text = _bounded_default("association.y_bandwidth", 1., .1, 5.)
        y_bandwidth = b.number_input("Y 轴核密度带宽倍率", .1, 5., float(value), .1, help=help_text,
                                     key="association_y_bandwidth")

    style = "Scatter"
    cmap, gridsize, filled, contour_points = "viridis", 35, True, True
    contour_bandwidth, contour_bands, contour_cutoff = 1.2, 8, .07
    if mode == modes[0]:
        a, b, c = st.columns(3)
        style = a.selectbox("相关性图样式", ["Scatter", "Hexbin", "Contour"], key="association_style")
    if style != "Scatter":
        palettes = CONTOUR_PALETTES if style == "Contour" else ["viridis", "plasma", "magma", "cividis"]
        cmap = b.selectbox("密度色图", palettes, key=f"association_cmap_{style}")
        value, help_text = _bounded_default("association.hexbin_grid" if style == "Hexbin" else "association.contour_grid",
                                            35, 8, 150)
        gridsize = c.slider("六边形网格数" if style == "Hexbin" else "等高线网格分辨率", 8, 150, int(value),
                            help=help_text, key=f"association_density_grid_{style}")
        if style == "Contour":
            value, help_text = _bounded_default("association.contour_bandwidth", 1.2, .2, 8.)
            contour_bandwidth = a.number_input("等高线平滑带宽（网格单位）", .2, 8., float(value), .1,
                                              help=help_text, key="association_contour_bandwidth")
            value, help_text = _bounded_default("association.contour_bands", 8, 2, 24)
            contour_bands = b.number_input("等高线分级数", 2, 24, int(value), help=help_text,
                                          key="association_contour_bands")
            value, help_text = _bounded_default("association.contour_cutoff_pct", 7, 1, 60)
            contour_cutoff = c.slider("等高线最低相对密度（%）", 1, 60, int(value), help=help_text,
                                      key="association_contour_cutoff") / 100
            filled = b.checkbox("填充等高线色带", value=True, key="association_contour_fill")
            contour_points = c.checkbox("叠加原始散点", value=True, key="association_contour_points")

    settings = dict(mode=mode, pairs=pairs, group_key=group_key, groups=selected_groups, log_x=log_x, log_y=log_y,
                    include_zeros=include_zeros, confidence=confidence, permutations=permutations, seed=seed)
    if st.button("计算相关性与置换检验", disabled=groups is not None and not selected_groups):
        x_names, y_names = zip(*pairs)
        xlabel = x_names[0] if len(set(x_names)) == 1 else "X variable"
        ylabel = y_names[0] if len(set(y_names)) == 1 else "Y variable"
        active = data.cell_keep_mask()

        def calculate(progress):
            series = ([(str(group), *pairs[0], (groups == group).to_numpy(dtype=bool, na_value=False))
                       for group in selected_groups] if groups is not None else
                      [(f"{yname} vs {xname}" if n_pairs > 1 else "Cells", xname, yname, active)
                       for xname, yname in pairs])
            values = {name: _gate_values(data, coordinates[name]) for name in set(x_names + y_names)}
            results, skipped = {}, []
            for i, (name, xname, yname, group_mask) in enumerate(series):
                progress(i / len(series), name)
                x, y = values[xname], values[yname]
                keep = active & group_mask
                if not include_zeros:
                    keep &= (x != 0) & (y != 0)
                try:
                    results[name] = numeric_association(
                        x[keep], y[keep], permutations=permutations, confidence=confidence,
                        seed=seed, log_x=log_x, log_y=log_y)
                except ValueError:
                    if len(series) == 1:
                        raise
                    skipped.append(name)
            if not results:
                raise ValueError("相关分析需要至少 3 个有效观测，且两个变量均有变化。")
            return results, skipped

        _execute(st, _terminal(st), "相关性与置换检验", calculate,
                 on_success=lambda result: st.session_state.update(
                     association_result=(xlabel, ylabel, result, settings)))

    stored = st.session_state.get("association_result")
    if not stored:
        return
    xlabel, ylabel, (results, skipped), computed = stored
    if settings != computed:
        st.caption("计算设置已更改。点击计算以更新当前显示的结果。")
    if skipped:
        from scMM.i18n import tr

        st.warning(tr("有效观测不足或变量恒定，已跳过：{0}").format(", ".join(skipped)))
    plot_options = dict(style=style if computed["mode"] == modes[0] else "Scatter",
                        gridsize=gridsize, filled=filled, contour_points=contour_points, show_fit=show_fit,
                        log_x=computed["log_x"], log_y=computed["log_y"], x_distribution=x_distribution,
                        y_distribution=y_distribution, bins=bins, x_bandwidth=x_bandwidth, y_bandwidth=y_bandwidth,
                        contour_bandwidth=contour_bandwidth, contour_bands=contour_bands, contour_cutoff=contour_cutoff)
    figure = association_figure(results, xlabel, ylabel, cmap=cmap, **plot_options)
    redraw = partial(redraw_association, results=results, **plot_options)
    _plotly_with_export(st, figure, "numeric_association", redraw=redraw)
    st.caption(f"Pearson r 双侧置换检验，{computed['permutations']} 次置换。")
    if show_fit:
        st.caption("阴影为 OLS 拟合均值的置信区间。")


def _render_shap_plots(st, analyzer):
    from functools import partial
    from scMM.i18n import tr
    from scMM.plot.shap_view import interactive_shap, redraw_shap

    if not hasattr(analyzer, "shap_explanation_"):
        return
    st.subheader("SHAP 可视化")
    outputs = analyzer.shap_output_names()
    a, b = st.columns(2)
    output_index = a.selectbox("SHAP 解释类别", range(len(outputs)),
                                index=1 if len(outputs) == 2 else 0,
                                format_func=lambda index: outputs[index], key="shap_output")
    kinds = {"特征重要性条形图": "bar", "蜂群图": "beeswarm", "特征依赖图": "dependence", "单细胞瀑布图": "waterfall", "SHAP 贡献热图": "heatmap"}
    index, help_text = _choice("supervised.shap_plot", list(kinds))
    plot_label = b.selectbox("SHAP 图形", list(kinds), index=index, help=help_text, key="shap_plot_kind")
    value, help_text = _parameter("supervised.shap_top", 20)
    top = st.number_input("SHAP Top N", 1, len(analyzer.feature_names), min(int(value), len(analyzer.feature_names)), help=help_text)
    feature = color_feature = None
    if kinds[plot_label] == "dependence":
        a, b = st.columns(2)
        feature = a.selectbox("依赖图特征", analyzer.feature_names, key="shap_dependence_feature")
        color_feature = b.selectbox("依赖图颜色特征", [None, *analyzer.feature_names],
                                    format_func=lambda value: value if value is not None else "同一特征",
                                    key="shap_dependence_color") or feature
    kind = kinds[plot_label]
    sample = st.selectbox("解释的细胞", range(len(analyzer.shap_obs_names_)),
                          format_func=lambda i: str(analyzer.shap_obs_names_[i]),
                          key="shap_cell") if kind == "waterfall" else 0
    cmap = b.selectbox("SHAP cmap", ["RdBu_r", "viridis", "plasma", "coolwarm"], key="shap_cmap")
    explanation = analyzer.shap_explanation_
    if np.asarray(explanation.values).ndim == 3:
        explanation = explanation[..., output_index]
    fig = interactive_shap(explanation, analyzer.shap_obs_names_, kind, top, feature=feature,
                           color_feature=color_feature, sample=sample, cmap=cmap)
    description = f"{tr(plot_label)} · {outputs[output_index]}"
    if kind == "waterfall":
        description += f" · {analyzer.shap_obs_names_[sample]}"
    fig.update_layout(title=description, meta=dict(scmm_cmap=cmap))
    if kind in {"beeswarm", "dependence"}:
        fig.update_layout(margin=dict(l=100, b=85))
    redraw = partial(redraw_shap, analyzer=analyzer, kind=kind, class_index=output_index,
                     top=top, feature=feature, color_feature=color_feature, sample=sample)
    _plotly_with_export(st, fig, "shap_" + kind, redraw=redraw)
    st.caption("SHAP 解释最终拟合的模型。特征值采用模型输入尺度。")
    if not analyzer.has_holdout_:
        st.caption("SHAP 使用训练细胞。模型性能图使用交叉验证的折外预测。")
    table = pd.DataFrame({"feature": analyzer.feature_names,
                          "mean_abs_shap": np.abs(explanation.values).mean(axis=0)})
    st.dataframe(table.nlargest(top, "mean_abs_shap"), hide_index=True)


def _render_supervised_plots(st, analyzer):
    import plotly.express as px
    import plotly.graph_objects as go
    from scMM.analysis.linear import linear_result
    from scMM.plot.linear import component_labels

    result = analyzer.result_
    qc = result["model_qc"]
    columns = st.columns(4)
    for column, (name, value) in zip(columns, [("R²", qc["r2"]), ("Q²", qc["q2"]), ("Macro AP", qc["pr_auc_macro"]), ("Brier", qc["brier_macro"])]):
        column.metric(name, f"{value:.3f}")
    st.caption("性能图使用独立测试集预测。" if analyzer.has_holdout_ else "性能图使用交叉验证的折外预测。")
    st.caption(qc["definition"])

    roc = go.Figure()
    for name, values in analyzer.roc_curves().items():
        roc.add_scatter(x=values["fpr"], y=values["tpr"], mode="lines", name=f"{name} (AUC={values['auc']:.3f})")
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="random")
    roc.update_layout(title="ROC", xaxis_title="False positive rate", yaxis_title="True positive rate", height=500)
    _plotly_with_export(st, roc, "supervised_roc")

    key = getattr(analyzer, "latent_key_", None)
    if key is not None:
        record = linear_result(analyzer.data, key)
        scores = np.asarray(analyzer.data.obsm[key])[analyzer.valid_mask]
        labels = component_labels(record)
        y = scores[:, 1]
        if len(labels) == 1:
            y = pd.Categorical(analyzer.y, categories=analyzer.classes_).codes.astype(float)
            y += np.random.default_rng(analyzer.random_state).uniform(-.12, .12, len(y))
        latent = pd.DataFrame({"component 1": scores[:, 0], "component 2": y, "class": analyzer.y, "cell": analyzer.obs_names.astype(str)})
        figure = px.scatter(latent, x="component 1", y="component 2", color="class", hover_name="cell",
                            title=f"{record['method']} 潜变量得分图")
        figure.update_xaxes(title_text=labels[0])
        if len(labels) > 1:
            figure.update_yaxes(title_text=labels[1])
        else:
            figure.update_yaxes(title_text="Class", tickvals=list(range(len(analyzer.classes_))), ticktext=analyzer.classes_)
        figure.update_layout(height=540)
        _plotly_with_export(st, figure, "supervised_latent")

    left, right = st.columns(2)
    pr_figure = go.Figure()
    for name, values in analyzer.precision_recall_curves().items():
        pr_figure.add_scatter(x=values["recall"], y=values["precision"], mode="lines", name=f"{name} (AP={values['average_precision']:.3f})")
    pr_figure.update_layout(title="Precision–Recall", xaxis_title="Recall", yaxis_title="Precision", height=470)
    pr_figure.update_xaxes(range=[0, 1])
    pr_figure.update_yaxes(range=[0, 1])
    _plotly_with_export(st, pr_figure, "precision_recall", container=left)
    calibration_figure = go.Figure()
    calibration_figure.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="ideal")
    for name, values in analyzer.calibration_curves().items():
        calibration_figure.add_scatter(x=values["mean_predicted_probability"], y=values["fraction_positive"], mode="lines+markers", name=name)
    calibration_figure.update_layout(title="校准曲线", xaxis_title="Mean predicted probability", yaxis_title="Fraction positive", height=470)
    calibration_figure.update_xaxes(range=[0, 1])
    calibration_figure.update_yaxes(range=[0, 1])
    _plotly_with_export(st, calibration_figure, "calibration", container=right)
    confusion = px.imshow(result["confusion_matrix"], x=analyzer.classes_.astype(str), y=analyzer.classes_.astype(str), text_auto=True, labels={"x": "Predicted", "y": "True"}, title="混淆矩阵")
    confusion.update_layout(height=470, xaxis_type="category", yaxis_type="category")
    _plotly_with_export(st, confusion, "confusion_matrix")


def page_analysis():
    import streamlit as streamlit
    from scMM.i18n import localize
    st = localize(streamlit)

    st.header("统计分析与监督学习")
    _pipeline_status(st)
    terminal = _terminal(st)
    data = st.session_state.data
    if data is None:
        st.warning("请先加载数据。")
        return
    from scMM.analysis.enrichment import contrast_scope
    from scMM.enrichment_ui import render_enrichment

    analysis = st.container()
    _file_label_tool(st, data)
    from scMM import plugin_ui

    estimators = plugin_ui.registry(st).algorithms("supervised")
    with analysis:
        stats_tab, enrichment_tab, wgcna_tab, correlation_tab, supervised_tab, trend_tab = plugin_ui.tabs(
            st, "analysis", ["差异与 Marker", "代谢物富集分析", "WGCNA", "相关性分析", "监督学习 / SHAP", "趋势分析"])
    with trend_tab:
        from scMM.trends_ui import render_trends
        render_trends(st, data, terminal)
        plugin_ui.sections(st, "analysis", "trends")
    with stats_tab:
        tests, effects = st.tabs(["差异检验与绘图", "差异热图与效应量"], key="analysis_statistics_sections")
        with tests:
            group_options = data.obs.columns.astype(str).tolist()
            group_index, group_help = _choice("analysis.group_key", group_options)
            group_key = st.selectbox("分组列", group_options, index=group_index, help=group_help)
            mode = st.radio("差异分析模式", ["非靶向差异分析", "靶向差异分析"], horizontal=True)
            include_zeros = st.checkbox("非靶向检验使用零值", value=True, disabled=mode == "靶向差异分析")
            values = sorted(data.obs[group_key].dropna().astype(str).unique())
            a, b = st.columns(2)
            configured, help_text = _parameter("analysis.group_a", ""); group_a = a.selectbox("Group A", values, index=values.index(configured) if configured in values else 0, help=help_text)
            configured, help_text = _parameter("analysis.group_b", ""); group_b = b.selectbox("Group B", values, index=values.index(configured) if configured in values else min(1, len(values) - 1), help=help_text)
            test_index, test_help = _choice("analysis.diff_test", ["mannwhitney", "welch"])
            test = st.selectbox("检验", ["mannwhitney", "welch"], index=test_index, help=test_help)
            context = {"group_key": group_key, "group_a": group_a, "group_b": group_b, "test": test, "include_zeros": include_zeros}
            if st.button("差异分析（BH-FDR）", type="primary", disabled=mode == "靶向差异分析"):
                scope = contrast_scope(data, group_key)
                result = _execute(st, terminal, "差异分析", lambda progress: (progress(0.1, "Testing features"), _engine(data).differential_features(group_key, group_a, group_b, method=test, include_zeros=include_zeros), progress(0.92, "Applying BH-FDR"))[1], "analysis",
                                  on_success=lambda result: st.session_state.update(result_table=result, differential_result=result, differential_context=context, enrichment_scope=scope))
                if result is not None:
                    st.rerun()
            if st.button("聚类 Marker 分析", disabled=mode == "靶向差异分析"):
                scope = contrast_scope(data, group_key)
                result = _execute(st, terminal, "Marker 分析", lambda progress: (progress(0.1, "Comparing clusters"), _engine(data).marker_features(group_key, method=test, include_zeros=include_zeros), progress(0.92, "Combining marker tables"))[1], "analysis",
                                  on_success=lambda result: st.session_state.update(
                                      result_table=result, enrichment_marker=dict(frame=result, scope=scope, **context)))
                if result is not None:
                    st.rerun()
            if mode == "靶向差异分析":
                _targeted_analysis(st, data, group_key)
            else:
                _render_differential_plots(st, data)
        with effects:
            _heatmap_ui(st, data, "differential", group_key=group_key)
        plugin_ui.sections(st, "analysis", "differential")
    with enrichment_tab:
        render_enrichment(st, data, terminal)
        plugin_ui.sections(st, "analysis", "enrichment")
    with wgcna_tab:
        from scMM.wgcna_ui import render_wgcna

        render_wgcna(st, data, terminal)
        plugin_ui.sections(st, "analysis", "wgcna")
    with correlation_tab:
        heatmap, pair, ranking = st.tabs(["相关性热图", "两变量相关性", "逐特征相关性"], key="analysis_correlation_sections")
        with heatmap:
            _heatmap_ui(st, data, "correlation")
        with pair:
            _association_ui(st, data)
        with ranking:
            _correlation_distribution_ui(st, data)
        plugin_ui.sections(st, "analysis", "network")
    with supervised_tab:
        from scMM.prediction_ui import model_controls, prediction_panel, training_report, validation_controls
        previous = st.session_state.supervised
        if previous is not None and previous.data is not data:
            st.session_state.supervised = None
        training, prediction, reports, shap = st.tabs(["模型训练", "预测", "训练报告", "SHAP 可视化"], key="analysis_supervised_sections")
        with training:
            label_options = data.obs.columns.astype(str).tolist()
            label_index, label_help = _choice("supervised.label", label_options)
            label = st.selectbox("标签列", label_options, index=label_index, help=label_help)
            active_features = data.var_names[data.feature_keep_mask()].astype(str).tolist()
            with section(st, "模型输入特征"):
                all_features = st.checkbox("使用全部有效质谱特征", value=True, key="ml_all_spectral")
                selected_features = None if all_features else st.multiselect(
                    "选择质谱特征", active_features, key="ml_spectral_features")
                obs_predictors = st.multiselect("加入模型的 obs 字段", [key for key in label_options if key != label],
                                                 key="ml_obs_features",
                                                 help="数值字段在训练折内处理缺失值，分类字段在训练折内做独热编码。")
            n_predictors = len(active_features if selected_features is None else selected_features) + len(obs_predictors)
            models = ["logistic", "random_forest", "lda", "plsda", "extra_trees", "gradient_boosting", "knn", "gaussian_nb", *estimators]
            model_index, model_help = _choice("supervised.model", models)
            model = st.selectbox("模型", models, index=model_index, help=model_help)
            a, b, c = st.columns(3)
            cv_default, cv_help = _parameter("supervised.cv", 5)
            cv = a.number_input("CV folds", 2, 20, int(cv_default), help=cv_help)
            split_default, split_help = _parameter("supervised.test_size", 0.2)
            use_holdout = b.checkbox("划分独立测试集", value=True, key="ml_use_holdout")
            test_size = b.number_input("测试集比例", 0.05, 0.5, float(split_default), help=split_help, disabled=not use_holdout)
            smote_default, smote_help = _parameter("supervised.smote", False)
            smote = c.checkbox("SMOTE", bool(smote_default), help=smote_help)
            tree_default, tree_help = _parameter("supervised.rf_trees", 500)
            trees = a.number_input("RF trees", 10, 5000, int(tree_default), help=tree_help, disabled=model not in {"random_forest","extra_trees"})
            seed_default, seed_help = _parameter("supervised.seed", 42)
            seed = b.number_input("随机种子", 0, 2_147_483_647, int(seed_default), help=seed_help)
            bins_default, bins_help = _parameter("supervised.calibration_bins", 10)
            calibration_bins = c.number_input("校正曲线分箱数", 2, 50, int(bins_default), help=bins_help)
            model_params = model_controls(st, model)
            pls_permutations = 0
            if model == "plsda":
                pls_default, pls_help = _parameter("supervised.pls_components", 2)
                max_components = max(1, min(100, n_predictors))
                model_params["n_components"] = a.number_input("PLS components", 1, max_components,
                                                              min(int(pls_default), max_components), help=pls_help)
                permutations_default, permutations_help = _bounded_default("supervised.pls_permutations", 49, 0, 9999)
                pls_permutations = b.number_input("PLS-DA 标签置换次数（0=跳过）", 0, 9999, int(permutations_default),
                                                  help=permutations_help, key="ml_pls_permutations")
            elif model == "lda":
                solver_index, solver_help = _choice("supervised.lda_solver", ["svd", "lsqr", "eigen"])
                solver = a.selectbox("LDA solver", ["svd", "lsqr", "eigen"], index=solver_index, help=solver_help)
                model_params["solver"] = solver
                if solver in {"lsqr", "eigen"}:
                    shrink_index, shrink_help = _choice("supervised.lda_shrinkage", ["none", "auto"])
                    shrinkage = b.selectbox("LDA shrinkage", ["none", "auto"], index=shrink_index, help=shrink_help)
                    model_params["shrinkage"] = None if shrinkage == "none" else shrinkage
            if model in estimators and estimators[model].parameters:
                model_params = estimators[model].parameters(st, data, f"plugin_supervised_{model}")
            group_key, heldout, objective, grid_text, can_split = validation_controls(st,data,label,model,use_holdout=use_holdout)
            if st.button("训练、交叉验证并生成质控", type="primary", disabled=not can_split or not n_predictors):
                def train(progress):
                    from scMM.analysis import SupervisedAnalyzer
                    from scMM.analysis.model_diagnostics import fitted_importance, plsda_permutation_test

                    progress(0.05, "Preparing labels and matrix")
                    analyzer = SupervisedAnalyzer(data, label, random_state=seed, estimators=estimators,
                                                   features=selected_features, obs_features=obs_predictors)
                    params = dict(model_params)
                    if model in {"random_forest","extra_trees"}: params["n_estimators"] = trees
                    progress(0.1, "Cross-validation and fitting")
                    result = analyzer.evaluate(model, cv=cv, test_size=test_size if use_holdout else None, smote=smote, model_params=params, calibration_bins=calibration_bins,
                                               group_key=group_key,heldout_groups=heldout,selection_metric=objective,param_grid=json.loads(grid_text),
                                                progress=lambda fraction, message: progress(.1 + .6 * fraction, message))
                    if model in {"lda", "plsda"} and getattr(analyzer.model_.named_steps["model"],"solver","") != "lsqr":
                        progress(0.72, "保存模型结果")
                        analyzer.store_latent_scores()
                    progress(0.75, "特征重要性解释")
                    analyzer.feature_importance_ = fitted_importance(
                        analyzer, progress=lambda fraction, message: progress(.75 + .09 * fraction, message))
                    if pls_permutations:
                        progress(0.85, "PLS-DA 置换检验")
                        analyzer.plsda_permutation_ = plsda_permutation_test(
                            analyzer, pls_permutations, progress=lambda fraction, message: progress(.85 + .13 * fraction, message))
                        data.uns[f"{analyzer.latent_key_}_linear"]["permutation_test"] = analyzer.plsda_permutation_
                    progress(0.99, "Generating QC, PR and calibration reports")
                    test_metrics = pd.DataFrame([result["test_metrics"]], index=[result["evaluation_source"]])
                    qc_metrics = pd.DataFrame([{key: value for key, value in result["model_qc"].items() if isinstance(value, (int, float))}], index=["model_qc"])
                    return analyzer, pd.concat([test_metrics, qc_metrics, pd.DataFrame(result["classification_report"]).T])
                result = _execute(st, terminal, "监督学习", train, "analysis",
                                  on_success=lambda result: st.session_state.update(supervised=result[0], result_table=result[1]))
                if result is not None: st.rerun()
        with shap:
            shap_default, shap_help = _parameter("supervised.shap_samples", 100)
            shap_samples = st.number_input("SHAP 最大样本数", 1, 1000, int(shap_default), help=shap_help)
            if st.button("计算 SHAP", disabled=st.session_state.supervised is None):
                analyzer = st.session_state.supervised
                def store_shap(result):
                    values = np.asarray(result.values)
                    values = np.mean(np.abs(values), axis=(0, 2)) if values.ndim == 3 else np.mean(np.abs(values), axis=0)
                    st.session_state.result_table = pd.DataFrame({"feature": analyzer.feature_names, "mean_abs_shap": values}).sort_values("mean_abs_shap", ascending=False)
                result = _execute(st, terminal, "SHAP", lambda progress: (progress(0.1, "Selecting background and samples"), analyzer.explain_shap(max_samples=shap_samples), progress(0.92, "Aggregating SHAP values"))[1], "analysis", on_success=store_shap)
                if result is not None:
                    st.rerun()
        analyzer = st.session_state.supervised
        with prediction:
            prediction_panel(st, data, analyzer, terminal)
        if analyzer is not None and hasattr(analyzer, "model_"):
            with reports:
                training_report(st, analyzer, terminal)
            with shap:
                _render_shap_plots(st, analyzer)
            with reports:
                _render_supervised_plots(st, analyzer)
        plugin_ui.sections(st, "analysis", "supervised")


def page_results():
    import streamlit as streamlit
    from scMM.i18n import localize
    st = localize(streamlit)

    st.header("结果表、报告与导出")
    data = st.session_state.data
    if data is None:
        st.warning("暂无数据。")
        return
    st.caption(f"{data.n_obs:,} cells × {data.n_vars:,} features")
    if hasattr(data, "cell_keep_mask"):
        st.caption(
            f"当前后续分析使用 {int(data.cell_keep_mask().sum()):,} 个细胞 × "
            f"{int(data.feature_keep_mask().sum()):,} 个特征。"
        )
    matrix, results, exports = st.tabs(["数据矩阵", "分析结果", "导出完整数据"], key="results_sections")
    from scMM import plugin_ui

    with matrix:
        options = ["X", "obs", "var"]; index, help_text = _choice("results.table", options); table_name = st.radio("数据表", options, index=index, horizontal=True, help=help_text, format_func=lambda key: {"X": "强度矩阵", "obs": "细胞信息", "var": "特征信息"}[key])
        if table_name == "X":
            configured, enhanced_help = _parameter("results.enhanced_table", True); enhanced = st.checkbox("显示并冻结 obs 列和 var 行", value=bool(configured), help=enhanced_help)
            if enhanced:
                a, b = st.columns(2)
                obs_key = a.selectbox("最左列显示的 obs", data.obs.columns.astype(str).tolist())
                var_key = b.selectbox("最上行显示的 var", data.var.columns.astype(str).tolist())
                _sticky_matrix_table(st, data, obs_key, var_key)
            else:
                _sticky_matrix_table(st, data, None, None)
        else:
            st.dataframe(getattr(data, table_name), use_container_width=True, height=420)
    with results:
        st.subheader("分析结果")
        result = st.session_state.result_table
        if result is not None and not result.empty:
            st.dataframe(result, use_container_width=True, height=400)
            st.download_button("下载分析结果 CSV", result.to_csv(index=True).encode("utf-8-sig"), "SCMeTA_analysis_result.csv", "text/csv")
        else:
            st.info("尚无统计或模型结果。")
        plugin_ui.sections(st, "results", "table")
    with exports:
        st.subheader("导出完整数据")
        _h5ad_save_controls(st, data)
        a, b = st.columns(2)
        if a.button("生成 H5AD 下载文件", use_container_width=True):
            _execute(st, _terminal(st), "生成 H5AD 下载文件", lambda progress: (
                progress(.1, "写入完整 H5AD"), _h5ad_bytes(data))[1],
                on_success=lambda result: st.session_state.update(h5ad_download=(id(data), result)))
        h5ad_download = st.session_state.get("h5ad_download")
        if h5ad_download and h5ad_download[0] == id(data):
            a.download_button("下载已生成的 H5AD", h5ad_download[1], "SCMeTA_result.h5ad", "application/octet-stream", on_click="ignore", use_container_width=True)
        if b.button("生成 CSV 下载包", use_container_width=True):
            _execute(st, _terminal(st), "生成 CSV 下载包", lambda progress: (
                progress(.1, "生成数据表格"), _csv_zip(data))[1],
                on_success=lambda result: st.session_state.update(csv_download=(id(data), result)))
        csv_download = st.session_state.get("csv_download")
        if csv_download and csv_download[0] == id(data):
            b.download_button("下载数据表格", csv_download[1], "SCMeTA_tables.zip", "application/zip", on_click="ignore", use_container_width=True)

        plugin_ui.sections(st, "results", "export")

def page_terminal():
    import streamlit as streamlit
    from scMM.i18n import localize
    st = localize(streamlit)

    st.header("任务进度与运行报告")
    a, b = st.columns(2)
    if a.button("清空终端日志"):
        st.session_state.logs = [f"[{_now()}] Terminal cleared"]
        st.session_state.pop("last_error_report", None)
        st.session_state.pop("last_error_traceback", None)
        st.rerun()
    if b.button("清空任务报告"):
        st.session_state.tasks = []
        st.rerun()
    _terminal(st)
    if report := st.session_state.get("last_error_report"):
        st.subheader("最近一次错误详情")
        st.download_button("下载最近一次错误详情", report, "SCMeTA-error.txt", "text/plain", on_click="ignore")
        streamlit.code(st.session_state.get("last_error_traceback", report), language=None, height=280)


def page_annotation():
    from scMM.annotation_ui import render_annotation_page
    render_annotation_page()


def page_optimization():
    import streamlit
    from scMM.i18n import localize
    from scMM.trial_ui import render_optimization

    render_optimization(localize(streamlit), _terminal)


def render_app():
    import streamlit as streamlit
    from scMM.i18n import localize
    st = localize(streamlit)

    st.set_page_config(page_title=_WORKBENCH_TITLE, page_icon="🧬", layout="wide")
    _state(st)
    st.session_state.workflow_background_monitor = True
    from scMM.i18n import language_selector
    language_selector(streamlit)
    apply_styles(st)
    pages = [
        st.Page(page_optimization, title="参数优化", icon="📈", url_path="page_preview"),
        st.Page(page_data, title="数据导入与峰提取", icon="📥", default=True),
        st.Page(page_preprocess, title="预处理与质量控制", icon="🧹"),
        st.Page(page_discovery, title="降维、聚类与轨迹", icon="🧭"),
        st.Page(page_analysis, title="统计与监督学习", icon="🧪"),
        st.Page(page_annotation, title="物质注释", icon="🔎"),
        st.Page(page_results, title="结果与导出", icon="📦"),
        st.Page(page_terminal, title="运行记录", icon="🖥️"),
    ]
    from scMM import plugin_ui
    from scMM.plugins import PAGE_IDS

    builtin_pages = {page.url_path: page_id for page, page_id in zip(pages, PAGE_IDS)}
    navigation = st.navigation([*pages, *plugin_ui.pages(st)], position="sidebar", expanded=True)
    _task_header(st)
    st.sidebar.markdown(f"**{_WORKBENCH_TITLE}**")
    if st.session_state.get("background_job") is not None:
        plugin_ui.controls(st)
        if st.session_state.background_job.cancelled:
            st.header("正在停止…")
            st.caption("正在结束计算并清理临时文件。")
        else:
            st.header("任务正在运行")
            st.caption("任务正在进行。可在左侧选择接下来查看的页面。")

        @st.fragment(run_every=.5)
        def monitor_job():
            job = st.session_state.get("background_job")
            if job is None:
                return
            st.markdown("#### 任务进度")
            workflow = getattr(job, "workflow", None)
            progress, substep = st.empty(), st.empty()
            flow = st.container()
            report = section(st, "运行记录").empty()
            terminal = Terminal(st, progress, substep, report, log_height=220)
            _poll_background(st, terminal)
            if st.session_state.get("background_job") is None:
                st.rerun(scope="app")
            if workflow is not None:
                from scMM.workflow_ui import render_workflow_progress

                with flow:
                    render_workflow_progress(st, workflow, st.session_state.tasks[job.task_index].get("workflow_nodes", {}))

        monitor_job()
        st.stop()
    page_id = builtin_pages.get(navigation.url_path)
    if page_id != "data" and st.session_state.get("open_data_results") and not st.session_state.get("data_result_notified"):
        st.toast("处理完成，可在「数据导入与峰提取」查看结果。")
        st.session_state.data_result_notified = True
    if page_id != "terminal":
        notice, content, diagnostics = st.empty(), st.container(), st.container()
        token = _page_log.set((diagnostics, [], notice))
        try:
            with content:
                _run_page(st, navigation, page_id, plugin_ui)
        finally:
            _page_log.reset(token)
    else:
        _run_page(st, navigation, page_id, plugin_ui)


def _run_page(st, navigation, page_id, plugin_ui):
    st.session_state["_dialog_rendered"] = False
    shortcuts(st)
    history_slot = st.sidebar.empty()
    tasks = st.session_state.tasks
    if tasks and tasks[-1]["status"] == "failed" and st.session_state.get("last_error_report"):
        _show_failure(st, tasks[-1]["message"])
    data = st.session_state.data
    if data is not None:
        _layer_selector(st, data)
        _h5ad_save_controls(st, data, sidebar=True)
        st.sidebar.success(f"{data.n_obs:,} cells × {data.n_vars:,} features")
        if hasattr(data, "cell_keep_mask"):
            st.sidebar.caption(
                f"Active: {int(data.cell_keep_mask().sum()):,} cells × "
                f"{int(data.feature_keep_mask().sum()):,} features"
            )
    plugin_ui.controls(st)
    navigation.run()
    toolbar(st, history_slot)
    resume_dialog(st)
    if page_id is not None and page_id not in {"discovery", "analysis", "annotation", "preview"}:
        plugin_ui.sections(st, page_id)


def main():
    target = str(Path(__file__).resolve())
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        target,
        "--server.address=127.0.0.1",
        "--server.port=8501",
        "--server.disconnectedSessionTTL=28800",
        "--browser.gatherUsageStats=false",
    ]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    render_app()
