"""Processing workflow editor embedded in the data import page."""
from copy import deepcopy
import json
import math
from pathlib import Path
from uuid import uuid4

from .i18n import current_language, tr
from .overlap_settings import FIT_DEFAULTS, FIT_LIMITS, validate_fit_settings
from .ui_layout import section
from .processing_graph import (
    CENTROID_PROFILE_DEFAULTS, DEFAULT_WORKFLOW_TEMPLATE, PORT_LABELS, WORKFLOW_TEMPLATES, feature_path, node_types,
    apply_parameters, config_json, execution_order,
    format_mass_expression, mass_expression_inputs, mass_port_label, parse_mass_expression, read_workflow,
    reference_height_settings, reference_sources, resolve_node_settings, upgrade_pulse_settings, workflow_template,
)
from .workflow.editor import choose, clear, node_controls
from .workflow.registry import describe, verify


FIT_GROUPS = {
    "峰形": {
        "overlap_peak_shape": "拟合峰形",
        "overlap_width_factor": "峰宽倍数（0 自动）",
        "overlap_shape_threshold": "经验峰形启用阈值",
        "overlap_shape_smoothing": "峰形平滑 σ（点）",
    },
    "标定": {
        "overlap_calibration_frames": "标定帧数",
        "overlap_peaks_per_frame": "每帧候选峰上限",
        "overlap_width_min": "峰宽比下限",
        "overlap_width_max": "峰宽比上限",
        "overlap_min_calibration_peaks": "最少标定峰数",
    },
    "筛选": {
        "overlap_calibration_exclusion": "最小峰距（FWHM）",
        "overlap_calibration_window": "单侧取样（FWHM）",
        "overlap_edge_fraction": "边缘高度上限",
        "overlap_fit_fraction": "拟合高度下限",
        "overlap_min_fit_points": "最少拟合点数",
        "overlap_log_residual": "对数残差上限",
    },
    "拟合": {
        "overlap_fit_window_fwhm": "单侧扩展（FWHM）",
        "overlap_center_offset_ppm": "峰位偏移（ppm）",
        "overlap_baseline": "局部基线",
        "overlap_condition_limit": "条件数上限",
        "overlap_min_response": "最低峰顶覆盖率",
    },
    "诊断": {
        "overlap_audit_ppm": "峰位扰动（±ppm）",
        "overlap_audit_width_percent": "峰宽扰动（±%）",
        "overlap_area_percentile": "背景百分位（%）",
    },
}
FIT_OPTIONS = {
    **FIT_LIMITS,
    "overlap_peak_shape": {"auto": "自动", "gaussian": "高斯峰", "empirical": "经验峰形"},
    "overlap_baseline": {"none": "零基线", "constant": "常量", "linear": "线性"},
}
FIT_STEPS = {
    "overlap_shape_threshold": .001, "overlap_log_residual": .001,
    "overlap_calibration_exclusion": .1, "overlap_calibration_window": .1, "overlap_shape_smoothing": .1,
    "overlap_fit_window_fwhm": .1, "overlap_center_offset_ppm": .1, "overlap_condition_limit": 1.,
    "overlap_audit_ppm": .1, "overlap_audit_width_percent": .1, "overlap_area_percentile": 1.,
}
FIELDS = {
    "signal_kind": ("参考信号", "signal_kind", "single_mz", {
        "single_mz": "单个 m/z", "tic": "总离子流（TIC）", "range_eic": "宽窗口 EIC"}),
    "range_min": ("窗口 m/z 下限", "range_min", 700., (.000001, 100000.)),
    "range_max": ("窗口 m/z 上限", "range_max", 900., (.000001, 100000.)),
    "reference_mz": ("参考离子 m/z", "reference_mz", "734.5929"),
    "feature_merge_ppm": ("文件间合并 ppm", "merge_ppm", 10., (.01, 1000.)),
    "merge_file_candidates": ("逐文件提峰后合并候选 m/z 清单", "merge_file_candidates", False),
    "target_merge_ppm": ("目标 m/z 合并容差（ppm）", "target_merge_ppm", 10., (0., 1000.)),
    "logic_operation": ("逻辑运算", "logic_operation", "OR", {"OR": "OR（并集）", "AND": "AND（交集）"}),
    "mz_min": ("处理 m/z 下限", "mz_min", 100., (.000001, 100000.)),
    "mz_max": ("处理 m/z 上限", "mz_max", 1000., (.000001, 100000.)),
    "ppm_tol": ("特征匹配 ppm", "ppm", 10., (.01, 1000.)),
    "resolution": ("仪器分辨率", "resolution", 35000., (100., 2_000_000.)),
    "resample_points_per_fwhm": ("每 FWHM 重采样点", "resample_points", 5., (1., 50.)),
    "ms_peak_snr_threshold": ("总谱峰 SNR", "spectrum_snr", 10., (0., 1000.)),
    "prominence_ratio": ("峰 prominence ratio（0=自动）", "prominence", 0., (0., 1.)),
    "peak_distance": ("峰最小点距", "peak_distance", 3, (1, 1000)),
    "cell_threshold": ("Reference/基线阈值", "cell_threshold", 5., (0., 100000.)),
    "feature_snr": ("Feature SNR 阈值", "feature_snr", 3., (0., 1000.)),
    "max_zero_fraction": ("特征最大零比例", "max_zero", .995, (0., 1.)),
    "feature_enrichment_min": ("细胞增强分数 S 下限", "feature_enrichment_min", .1, (-1., 1.)),
    "baseline_window": ("基线滑窗", "baseline_window", 51, (3, 10001)),
    "noise_window": ("噪声滑窗", "noise_window", 51, (3, 10001)),
    "compute_threads": ("计算线程", "compute_threads", 0, (0, 2**53 - 1)),
    "denoise_execution": ("降噪执行方式", "denoise_execution", "auto", {
        "auto": "自动", "inline": "优先在 EIC 进程中降噪", "separate": "独立降噪进程"}),
    "feature_block_size": ("Feature block size", "block_size", 256, (1, 100000)),
    "reference_snr_threshold": ("参考信号最低 SNR", "reference_snr", None, (0., 1000.)),
    "reference_noise_floor": ("参考信号最小噪声", "reference_noise_floor", 1., (.000001, 1e12)),
    "frame_metadata": ("写入 obs 的帧元数据", "frame_metadata", ["rt"], ("rt", "ms_level", "native_id")),
    "cell_region": ("细胞帧保留范围", "cell_region", "half_height", {
        "half_height": "保留半峰高以上的连续帧", "full": "保留整个脉冲", "apex": "只保留参考峰顶一帧"}),
    "feature_aggregation": ("多帧特征定量", "feature_aggregation", "max", {
        "max": "各特征分别取最大值", "sum": "各特征逐帧累加强度", "reference": "所有特征取参考峰顶帧"}),
    "exclude_ms2": ("排除 MS2 帧", "exclude_ms2", True),
    "extraction_method": ("EIC 提取方法", "extraction_method", "centroid", {
        "centroid": "质心匹配", "window": "窗口提取", "linear": "Profile 线性插值"}),
    "window_reduction": ("窗口强度算法", "window_reduction", "sum", {
        "sum": "求和", "max": "最大值", "bartlett": "Bartlett 加权求和", "gaussian": "Gaussian 加权求和"}),
    "gaussian_sigma_fraction": ("Gaussian σ / 窗口半宽", "gaussian_sigma_fraction", .5, (.01, 10.)),
    "centroid_match": ("质心匹配规则", "centroid_match", "legacy_max", {
        "nearest": "每个目标取最近质心", "legacy_max": "峰分配给最近目标，再取最高峰"}),
    "overlap_deconvolution": ("重叠峰联合定量", "overlap_deconvolution", False),
    "overlap_distance_fwhm": ("分组峰距上限（FWHM）", "overlap_distance_fwhm", 2., (.1, 10.)),
    "overlap_interference_mz": ("辅助干扰离子 m/z（可选）", "overlap_interference_mz", ""),
    **{name: (label, name, FIT_DEFAULTS[name], FIT_OPTIONS[name])
       for group in FIT_GROUPS.values() for name, label in group.items()},
    "reuse_file_centroids": ("复用原始 Profile 帧附带的质心峰表", "reuse_file_centroids", False),
    "centroid_intensity_mode": ("质心峰强度", "centroid_intensity_mode", "apex", {"apex": "峰顶强度", "sum": "峰内强度之和"}),
}
CENTROID_FIELDS = {
    name: (label, f"centroid_profile.{name}", CENTROID_PROFILE_DEFAULTS[name], options)
    for name, (label, options) in {
        "peak_shape": ("重建峰形", {"gaussian": "高斯峰", "lorentzian": "洛伦兹峰", "pseudo_voigt": "伪 Voigt 峰"}),
        "intensity_mode": ("原始强度含义", {"apex": "峰顶高度", "area": "积分面积"}),
        "eta": ("洛伦兹峰占比 η", (0., 1.)),
        "resolution_model": ("分辨率模型", {"orbitrap": "Orbitrap", "constant": "恒定分辨率", "custom": "自定义幂律"}),
        "reference_mz": ("分辨率参考 m/z", (1., 100000.)),
        "exponent": ("分辨率指数 α", (-1., 1.)),
        "width_factor": ("峰宽倍数", (0.1, 10.)),
        "radius": ("单侧计算范围（FWHM）", (1., 20.)),
        "points_per_fwhm": ("每 FWHM 采样点数", (2., 20.)),
    }.items()
}
ACQUISITION = {name: f"data.{name}" for name in ("mz_min", "mz_max", "resolution")}
EDITOR_HEIGHT = 400
WORKFLOW_WIDGETS = {"input_path", "processing_output_path", "data_input_mode_widget", "data_metadata_csv",
                    "workflow_selected", "workflow_template_choice"}


def default_cell_region(parameter):
    legacy = parameter("data.trim_half_height", True)[0]
    return parameter("data.cell_region", "half_height" if legacy else "full")[0]


def _read_defaults(parameter):
    values = {name: parameter(f"data.{id_}", fallback)[0] for name, (_, id_, fallback, *_) in FIELDS.items()}
    values["cell_region"] = default_cell_region(parameter)
    values["centroid_profile"] = {name: parameter(f"data.{id_}", fallback)[0]
                                  for name, (_, id_, fallback, _) in CENTROID_FIELDS.items()}
    if values["prominence_ratio"] == 0:
        values["prominence_ratio"] = None
    values["lockmass"] = ({name: parameter(f"lockmass.{name}", fallback)[0] for name, fallback in
                           {"mz": "", "positive_mz": "", "negative_mz": "", "search_ppm": 20.,
                            "min_intensity": 0., "min_hits": 1, "agreement_ppm": 3.}.items()}
                          if parameter("lockmass.enabled", False)[0] else None)
    return values


def _text(value):
    return ", ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)


REFERENCE_PRESETS = {
    "PC 36:8": 774.506832,
    "PC 34:2": 758.569432,
    "PC 34:1": 760.585082,
    "DGTS 34:3": 734.592930,
    "叶绿素 a": 893.542590,
}


def reference_input(st, key, value, *, single=False, label="参考离子 m/z", help_text=None):
    """Use one editable choice field and store only m/z values in the workflow."""
    from .workflows import parse_reference_mz

    names = {mz: f"{tr(name)} · {mz:.6f}" for name, mz in REFERENCE_PRESETS.items()}
    current = parse_reference_mz(_text(value)) if _text(value).strip() else []
    default = [names.get(mz, str(mz)) for mz in current]
    options = list(dict.fromkeys([*names.values(), *default]))
    help_text = tr("选择 [M+H]⁺ 预设，或输入 m/z 后点击下拉列表中的新增项。") + (" " + tr(help_text) if help_text else "")
    by_mass = {f"{mz:.6f}": title for mz, title in names.items()}

    def display(item):
        return by_mass.get(item.rsplit(" · ", 1)[-1], item) if " · " in item else item

    kwargs = dict(key=key, accept_new_options=True, format_func=display,
                  placeholder=tr("选择预设或输入 m/z"), help=help_text)
    if single:
        choice = st.selectbox(label, options, index=options.index(default[0]), **kwargs)
        selected = [choice] if choice else []
    else:
        selected = st.multiselect(label, options, default=default, **kwargs)
    try:
        masses = [mz for item in selected for mz in parse_reference_mz(item.rsplit(" · ", 1)[-1])]
        if single and len(masses) != 1:
            raise ValueError
    except ValueError:
        st.error("请为每个参考离子输入一个有效的 m/z。")
        st.stop()
    return masses[0] if single else _text(list(dict.fromkeys(masses)))


def _field(st, name, value, key, parameter, *, on_change=None, disabled=False, fields=FIELDS):
    label, id_, fallback, *options = fields[name]
    custom_help = {
        "extraction_method": "选择在原始采样点上做窗口提取、匹配峰质心，或在相邻 Profile 采样点之间线性插值。",
        "gaussian_sigma_fraction": "高斯权重的 σ 与 ppm 窗口半宽之比。权重在窗口边界截断。",
        "centroid_match": "最近质心按目标独立选择。兼容规则先把峰分配给最近目标，同一目标命中多峰时取最高强度。",
    }
    help_text = parameter(f"data.{id_}", fallback, custom_help.get(name, ""))[1]
    shared = {"key": key, "help": help_text, "on_change": on_change, "disabled": disabled}
    if isinstance(fallback, bool):
        return st.checkbox(label, value=bool(value), **shared)
    if name == "frame_metadata":
        return st.multiselect(label, options[0], default=value, **shared)
    if options and isinstance(options[0], dict):
        choices = list(options[0])
        return st.selectbox(label, choices, index=choices.index(value), format_func=options[0].get, **shared)
    if name == "reference_mz" and fields is FIELDS:
        return reference_input(st, key, value, label=label, help_text=help_text)
    if name == "overlap_interference_mz":
        return st.text_input(label, value=value, placeholder="760.63157, 760.67395", **shared).strip()
    if name == "reference_snr_threshold":
        return st.number_input(label, *options[0], value=None if value is None else float(value),
                               placeholder=tr("沿用特征 SNR 阈值"), **shared)
    lower, upper = options[0]
    kwargs = {"step": 2} if name in {"baseline_window", "noise_window"} else {}
    if name == "overlap_distance_fwhm":
        kwargs["step"] = 0.1
    if name in {"range_min", "range_max"}:
        kwargs.update(format="%.6f", step=1.)
    if name in FIT_LIMITS and isinstance(fallback, float):
        kwargs.update(step=FIT_STEPS.get(name, .01), format="%.6g")
    if name in {"feature_snr", "reference_noise_floor"}:
        kwargs["format"] = "%.6g"
    if name in {"max_zero_fraction", "feature_enrichment_min"}:
        kwargs.update(format="%.4f", step=.001 if name == "max_zero_fraction" else .01)
    value = st.number_input(label, lower, upper, type(fallback)(0 if value is None else value),
                            **shared, **kwargs)
    return None if name == "prominence_ratio" and value == 0 else value


def _load_config(data, graph):
    original = json.loads(data.decode("utf-8-sig"))
    doc = upgrade_pulse_settings(original)
    if doc.get("format") == "scmm-parameters":
        entries = doc.get("nodes", {})
        changed_graph, values, changed, skipped = apply_parameters(graph, doc)
        result = changed_graph, values, (changed, skipped), False, entries
    else:
        result = read_workflow(doc), doc.get("parameters", {}), None, True, {}
    updated, values, _, _, _ = result
    _validate_settings(values)
    for node in updated["nodes"]:
        if "." not in node["kind"]:
            _validate_settings(node.get("parameters", {}))
        if "auto_acquisition" in node:
            names = node["auto_acquisition"]
            if not isinstance(names, list) or not all(name in ACQUISITION for name in names):
                raise ValueError("Invalid automatic acquisition fields.")

    def heights(document):
        nodes = document.get("nodes", [])
        if isinstance(nodes, dict):
            nodes = nodes.values()
        return [entry.get("parameters", {}).get("reference_height") for entry in (document, *nodes)]

    return (*result, doc is not original and heights(doc) != heights(original))


def _validate_settings(values, fields=FIELDS):
    for name, value in values.items():
        if name in {"file_workers", "reference_mode", "algorithms"}:
            continue
        if value is None and name in {"reference_snr_threshold", "prominence_ratio", "lockmass", "files", "centroid_profile"}:
            continue
        if name == "centroid_profile":
            _validate_settings(value, CENTROID_FIELDS)
            continue
        if name == "lockmass":
            valid = isinstance(value, dict)
        elif name == "reference_mz" and fields is FIELDS:
            valid = isinstance(value, (str, list)) or (type(value) in {int, float} and math.isfinite(value) and value > 0)
        elif name == "overlap_interference_mz":
            from .workflows import parse_reference_mz

            valid = isinstance(value, str)
            if valid and value.strip():
                try:
                    parse_reference_mz(value)
                except ValueError:
                    valid = False
        elif name == "files":
            valid = isinstance(value, list) and all(isinstance(item, str) and item for item in value)
        elif name == "reference_height":
            reference_height_settings(value)
            valid = True
        elif name == "mass_expression":
            valid = isinstance(value, str)
        else:
            _, _, default, *options = fields[name]
            if options and isinstance(options[0], dict):
                valid = value in options[0]
            elif name == "frame_metadata":
                valid = isinstance(value, list) and all(item in options[0] for item in value)
            elif isinstance(default, bool):
                valid = isinstance(value, bool)
            else:
                lower, upper = options[0]
                numeric_type = (int,) if isinstance(default, int) else (int, float)
                valid = type(value) in numeric_type and math.isfinite(value) and lower <= value <= upper
        if not valid:
            raise ValueError(f"Invalid value for {tr(fields[name][0]) if name in fields else name}.")
    if "overlap_width_min" in values or "overlap_width_max" in values:
        validate_fit_settings(values)


def _canvas(graph, *, revision=0, selected=None, result=None, progress=None, height=EDITOR_HEIGHT):
    import streamlit.components.v1 as components

    component = components.declare_component("scmm_processing_graph", path=str(Path(__file__).with_name("components") / "processing_graph"))
    types = {
        kind: {"label": tr(label), "output": output, "outputLabel": tr(PORT_LABELS[output]),
               "inputs": {name: {"type": type_, "label": tr(PORT_LABELS["signal" if kind == "cells" else type_])
                          + (f" {name.upper()}" if kind == "cell_logic" else f" · {name}" if "." in kind and len(inputs) > 1 else "")}
                          for name, type_ in inputs.items()}}
        for kind, (label, output, inputs, _) in node_types(graph, language=current_language()).items()
    }
    completed = []
    if result is not None and (saved := result.uns.get("processing_workflow")):
        saved = json.loads(saved)
        if saved["nodes"] == graph["nodes"] and saved["connections"] == graph["connections"]:
            completed = [node["id"] for node, _ in execution_order(graph)]
    return component(
        nodes=graph["nodes"], connections=graph["connections"], types=types, selected=selected, title=tr(graph["name"]),
        revision=revision, completed=completed, progress=progress or {}, readOnly=progress is not None,
        height=382 if progress is not None else height,
        key="processing_workflow_progress" if progress is not None else "processing_workflow_canvas",
        labels={"hint": tr("拖动节点排列。拖线或依次点击输出端和输入端即可连接。"),
                "choose": tr("选择高亮的输入端完成连线，按 Esc 取消。"),
                "disconnect": tr("点击断开"), "referenceEic": tr("参考离子 EIC"), "featureEic": tr("特征 EIC"),
                "targetMz": tr("目标 m/z"), "massExpression": tr("组合运算"),
                "parallelAuto": tr("自动进程"), "parallelLimit": tr("进程 ×{0}"),
                "threadAuto": tr("自动线程"), "threadLimit": tr("线程 ×{0}"), "threadOff": tr("单线程"),
                "export": tr("导出流程图 SVG"), "fit": tr("适应画布"),
                "direction": tr("流程图导出方向"), "right": tr("从左到右"), "down": tr("从上到下"),
                "exporting": tr("正在布局流程图…"), "exportFailed": tr("流程图导出失败，请重试。")},
    )


def render_workflow_progress(st, graph, progress):
    st.subheader("处理流程")
    _canvas(graph, progress=progress)


def _edit_graph(graph, event):
    graph = deepcopy(graph)
    kind = event["type"]
    key = event.get("key")
    if kind == "move":
        node = next(node for node in graph["nodes"] if node["id"] == key)
        node.update(x=int(event["x"]), y=int(event["y"]))
    elif kind in {"connect", "disconnect"}:
        target, port = event["target"], event["port"]
        graph["connections"] = [wire for wire in graph["connections"] if (wire["target"], wire["port"]) != (target, port)]
        if kind == "connect":
            graph["connections"].append({"source": event["source"], "target": target, "port": port})
        key = target
    return read_workflow(graph), key


def _saved_pulse_preview(result, key, preview):
    """Recover old node previews only from the branch used for final quantification."""
    import numpy as np
    from .file.eic import eic_trace

    saved = result.uns.get("eic_preview", {})
    if "cell_window_id" not in saved or "confirmed_apex" not in saved or saved["source_file"] != preview["source"]:
        return preview
    graph = json.loads(result.uns.get("processing_workflow", "{}"))
    denoise = {node["id"] for node in graph.get("nodes", []) if node["kind"] == "denoise"}
    if not any(w["target"] in denoise and w["port"] == "cells" and w["source"] == key
               for w in graph.get("connections", [])):
        return preview
    rt = np.asarray(saved["rt_seconds"]) / 60.
    peaks = np.flatnonzero(saved["confirmed_apex"])
    if not np.array_equal(rt[peaks], preview["confirmed_rt"]):
        return preview
    labels = saved["cell_window_id"]
    changed = np.flatnonzero(np.diff(labels)) + 1
    segments = np.column_stack((np.r_[0, changed], np.r_[changed, len(rt)] - 1))
    ranges = segments[np.searchsorted(changed, peaks, side="right")]
    curves = {str(i): dict(rt=rt, intensity=eic_trace(saved, [col]), mz=saved["local_mz"][col])
              for i, col in enumerate(saved["reference_columns"])}
    for curve, label in zip(curves.values(), saved.get("reference_labels", [])):
        curve["label"] = label
    return dict(preview, curves=curves, frame_id=saved["frame_id"],
                confirmed_indices=peaks, confirmed_ranges=ranges)


def _node_eic_figure(preview):
    import numpy as np
    import plotly.graph_objects as go
    from .eic_ui import mark_confirmed_ranges

    fig = go.Figure()
    frames = preview.get("frame_id")
    curves = preview["curves"].values()
    rt = next(iter(curves))["rt"]
    use_frames = frames is not None and not (np.isfinite(rt).all() and np.all(np.diff(rt) > 0))
    for curve in curves:
        x = frames if use_frames else curve["rt"]
        label = curve.get("label") or f"m/z {curve['mz']:.6f}"
        fig.add_scatter(x=x, y=curve["intensity"], mode="lines", name=label,
                        line=dict(width=1.3), customdata=frames,
                        hovertemplate=("%{x:.6g} · %{y:.5g}" + ("<br>Frame %{customdata}" if frames is not None else "")))
    if "confirmed_ranges" in preview:
        indices = preview["confirmed_indices"]
        x = frames if use_frames else rt
        mark_confirmed_ranges(fig, x, preview["confirmed_ranges"])
        if len(indices):
            height = np.fmax.reduce([c["intensity"][indices] for c in curves])
            fig.add_scatter(x=x[indices], y=height, mode="markers", name=tr("确认细胞"),
                            customdata=frames[indices], marker=dict(size=4, color="#bd5127", opacity=.78),
                            hovertemplate="%{x:.6g} · %{y:.5g}<br>Frame %{customdata}")
    else:
        times = preview.get("confirmed_rt", [])
        if len(times):
            path = " ".join(f"M {x},0 L {x},1" for x in times)
            fig.add_shape(type="path", path=path, xref="x", yref="y domain", layer="below",
                          line=dict(color="#527e96", width=1), opacity=.45)
        axis_values = np.concatenate([times, *(curve["rt"] for curve in curves)])
        valid = axis_values[np.isfinite(axis_values)]
        if len(valid) and valid.min() < valid.max():
            fig.update_xaxes(range=[valid.min(), valid.max()], minallowed=valid.min(), maxallowed=valid.max())
    values = np.concatenate([c["intensity"] for c in curves])
    values = values[np.isfinite(values)]
    lo, hi = (min(0., values.min()), max(0., values.max())) if values.size else (0., 1.)
    hi += .08 * (hi - lo) or 1.
    axis = dict(automargin=True, tickfont_size=11, title_font_size=12, title_standoff=6)
    fig.update_xaxes(title_text=tr("原始帧号") if use_frames else "RT (min)", **axis)
    fig.update_yaxes(range=[lo, hi], minallowed=lo, maxallowed=hi, title_text=tr("强度"), **axis)
    fig.update_layout(height=280, margin=dict(l=55, r=16, t=36, b=42),
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font_size=11))
    return fig


def _node_preview(st, result, node):
    if result is None or "workflow_preview" not in result.uns:
        return
    preview = result.uns["workflow_preview"].get(node["id"])
    if not preview:
        return
    import plotly.graph_objects as go

    st.caption("上次运行的节点预览")
    if "source" in preview:
        st.caption(preview["source"])
    if reports := preview.get("reference_height_qc"):
        _reference_height_report(st, reports)
    if "curves" in preview:
        if not preview["curves"]:
            return
        if "confirmed_rt" in preview:
            if "confirmed_ranges" not in preview:
                preview = _saved_pulse_preview(result, node["id"], preview)
            st.caption(tr("共确认 {0} 个细胞 · 本图显示 {1} 个").format(preview["count"], len(preview["confirmed_rt"])))
            if "confirmed_ranges" in preview:
                st.caption("阴影为已确认的细胞窗口，圆点为对应的细胞帧。")
            else:
                st.caption("旧版预览中的竖线标出确认帧，重新处理后可查看完整窗口。")
        fig = _node_eic_figure(preview)
    elif "intensity" in preview:
        from .plot.cell_spectrum import label_spectrum
        fig = go.Figure(go.Scattergl(x=preview["mz"], y=preview["intensity"], mode="lines",
                                     line=dict(color="#14181D", width=1.1),
                                     hovertemplate="m/z %{x:.6f}<br>%{y:.6g}<extra></extra>"))
        fig.update_yaxes(title_text=tr("强度"))
        label_spectrum(fig, preview["mz"], preview["intensity"], width=360, height=145, limit=4)
        fig.update_layout(height=240, margin=dict(l=55, r=16, t=10, b=42))
    else:
        st.metric("m/z 数量", preview["count"])
        st.dataframe({"m/z": preview["mz"]}, height=170)
        return
    style = dict(theme=None, config={"scrollZoom": True, "displaylogo": False})
    if "curves" in preview:
        style["config"].update(displayModeBar=False, doubleClick="reset")
    st.plotly_chart(fig, key=f"workflow_preview_{node['id']}", **style)


def _reference_height_report(st, reports):
    sources = {"manual": "手动", "quantile": "非零信号分位数", "noise": "仪器噪声倍数", "off": "关闭（无噪声数据）"}
    rows = []
    for report in reports.values():
        for entry in report["references"].values():
            source = entry["source"]
            signal = entry.get("label") or f"m/z {entry['mz']:.6f}"
            row = {tr("文件"): Path(report["path"]).name, tr("参考信号"): signal,
                   tr("阈值来源"): tr(sources.get(source, source)), tr("应用前确认数"): report["before"],
                   tr("应用后确认数"): report["after"]}
            if source == "noise":
                row[tr("阈值中位数")] = entry["minimum"]
                row[tr("阈值下限")] = entry["minimum_low"]
                row[tr("阈值上限")] = entry["minimum_high"]
            elif source != "off":
                row[tr("最低参考峰高")] = entry["minimum"]
            if "positive_frames" in entry:
                row[tr("非零参考帧数")] = entry["positive_frames"]
            if "quantile" in entry:
                row[tr("分位数（%）")] = 100 * entry["quantile"]
            if "multiplier" in entry:
                row[tr("噪声倍数")] = entry["multiplier"]
                row[tr("缺少噪声的非零参考帧数")] = entry["missing_frames"]
            rows.append(row)
    st.dataframe(rows, hide_index=True)


def _reference_height_controls(st, settings, key, parameter=None, *, multiple=True, single_ion=True):
    if parameter is None:
        from .webapp import _parameter as parameter

    settings = dict(settings or {})
    modes = {"off": "关闭", "manual": "手动赋值", "quantile": "非零信号分位数", "noise": "仪器噪声倍数"}
    if not single_ion:
        modes.pop("noise")
        if settings.get("mode") == "noise":
            settings.clear()
        st.caption("仪器噪声倍数仅适用于单个 m/z。")
    select, value = st.columns(2)
    mode = select.selectbox("细胞脉冲最低强度", list(modes), index=list(modes).index(settings.get("mode", "off")),
                            format_func=lambda name: tr(modes[name]), key=f"{key}_height_mode",
                            help=tr("按参考信号扣除基线后的峰顶强度筛选。关闭时保留所有通过比值和 SNR 阈值的脉冲。"))
    if mode == "off":
        return None
    if mode == "quantile":
        default, help_text = parameter("data.reference_height_quantile", 25.,
                                       "每个文件、每个参考离子分别计算非零 EIC 强度的指定百分位数。")
        percentile = value.number_input("分位数（%）", min_value=0., max_value=100.,
            value=100 * settings["quantile"] if "quantile" in settings else float(default),
            step=1., format="%.8g", key=f"{key}_height_quantile", help=tr(help_text))
        return {"mode": mode, "quantile": percentile / 100}
    if mode == "noise":
        default, help_text = parameter("data.reference_height_multiplier", 5.,
                                       "使用峰顶帧在参考 m/z 处的仪器噪声乘以设定倍数，作为该脉冲的最低强度。")
        initial = float(settings.get("multiplier", default))
        multiplier = value.number_input("噪声倍数", min_value=min(1e-6, initial),
            value=initial, step=0.5, format="%.8g",
            key=f"{key}_height_multiplier", help=tr(help_text))
        st.caption("缺少噪声数据时，自动关闭相应的最低强度限制，仍按比值和 SNR 判定。")
        return {"mode": mode, "multiplier": multiplier}
    height = value.number_input("最低参考峰高",
        min_value=0., value=float(settings["height"]) if settings.get("height") is not None else None,
        format="%.8g", key=f"{key}_height", help=tr("一般值适用于没有单独指定峰高的参考离子。"))
    overrides = settings.get("overrides", "") if single_ion else ""
    if multiple or overrides:
        overrides = st.text_area("按 m/z 单独设置峰高（可选）", value=overrides,
            placeholder="760.5851 = 150000", key=f"{key}_height_overrides",
            help=tr("每行一组 m/z = 峰高。"))
    settings = {"mode": mode, "height": height, "overrides": overrides}
    try:
        reference_height_settings(settings)
    except ValueError as error:
        st.error(str(error))
    return settings


def _centroid_controls(st, settings, key, parameter):
    with st.popover("更多设置", width="stretch"):
        st.markdown("**Centroid 谱图重建**")
        st.caption("自动识别每帧谱图。Centroid 帧先重建为 Profile，再参与叠加与 EIC 提取。原始 Profile 帧保留采样值。")
        columns = st.columns(2)
        i = 0
        for name in CENTROID_FIELDS:
            if name == "eta" and settings["peak_shape"] != "pseudo_voigt":
                continue
            if name == "reference_mz" and settings["resolution_model"] == "constant":
                continue
            if name == "exponent" and settings["resolution_model"] != "custom":
                continue
            settings[name] = _field(columns[i % 2], name, settings[name], f"{key}_centroid_profile_{name}",
                                    parameter, fields=CENTROID_FIELDS)
            i += 1


def signal_fields(st, settings, key, parameter):
    """Edit the channel itself. Single-ion EIC options use the regular EIC editor."""
    kind = _field(st, "signal_kind", settings["signal_kind"], f"{key}_signal_kind", parameter)
    settings["signal_kind"] = kind
    if kind == "tic":
        st.caption("每帧取整张质谱的总离子强度。")
    elif kind == "range_eic":
        for column, name in zip(st.columns(2), ("range_min", "range_max")):
            settings[name] = _field(column, name, settings[name], f"{key}_{name}", parameter)
        if settings["range_min"] >= settings["range_max"]:
            st.error("窗口 m/z 下限须小于上限。")
        methods = {"sum": "窗口内强度之和", "max": "窗口内最大强度"}
        settings["window_reduction"] = st.selectbox(
            "每帧信号", list(methods), index=int(settings["window_reduction"] == "max"),
            format_func=methods.get, key=f"{key}_range_reduction",
            help="使用有效质谱帧的处理范围内、包含两端的 m/z 窗口。")
    return kind


def is_ion_signal(params):
    return params.get("signal_kind", "single_mz") == "single_mz" and not params.get("algorithms", {}).get("reference_signal")


def _signal_label(params):
    if plugin := params.get("algorithms", {}).get("reference_signal", {}).get("id"):
        return plugin
    kind = params.get("signal_kind", "single_mz")
    if kind == "tic":
        return "TIC"
    if kind == "range_eic":
        reducer = tr(FIELDS["window_reduction"][3][params.get("window_reduction", "sum")])
        return f"EIC · m/z {params['range_min']:.10g}–{params['range_max']:.10g} · {reducer}"
    return f"m/z {params['reference_mz']}" if "reference_mz" in params else tr("单个 m/z")


def eic_fields(st, settings, key, parameter):
    if choose(st, settings, key, "eic"):
        clear(settings, "centroid")
        return ["ppm_tol"]
    method = _field(st, "extraction_method", settings["extraction_method"], f"{key}_extraction_method", parameter)
    settings["extraction_method"] = method
    if method != "centroid":
        clear(settings, "centroid")
    fields = ["ppm_tol"]
    if method == "linear":
        st.caption("线性插值使用相邻的 Profile 采样点，超出采样范围时取 0。ppm 仅用于下游匹配参考 m/z 与特征列。")
    elif method == "window":
        reduction = _field(st, "window_reduction", settings["window_reduction"], f"{key}_window_reduction", parameter)
        settings["window_reduction"] = reduction
        if reduction == "gaussian":
            fields.append("gaussian_sigma_fraction")
    else:
        settings["centroid_match"] = _field(st, "centroid_match", settings["centroid_match"], f"{key}_centroid_match", parameter)
        if not choose(st, settings, key, "centroid"):
            fields.extend(("centroid_intensity_mode", "prominence_ratio", "peak_distance"))
            settings["reuse_file_centroids"] = _field(
                st, "reuse_file_centroids", settings["reuse_file_centroids"], f"{key}_reuse_file_centroids", parameter,
            )
    return fields


def eic_more_settings(st, settings, key, parameter):
    with st.popover("更多设置", key=f"{key}_more_settings", width="stretch"):
        name = "overlap_deconvolution"
        settings[name] = _field(st, name, settings[name], f"{key}_{name}", parameter)
        st.caption("在原始 Profile 帧上按已知 m/z 联合拟合重叠峰。孤立峰沿用所选 EIC 方法。")
        if not settings[name]:
            return
        for name in ("overlap_distance_fwhm", "overlap_interference_mz"):
            settings[name] = _field(st, name, settings[name], f"{key}_{name}", parameter)
        st.caption("单个参考离子需要填写已知邻峰的 m/z 才能联合拟合。")
        try:
            _validate_settings({"overlap_interference_mz": settings["overlap_interference_mz"]})
        except ValueError:
            st.error("请填写正数 m/z，多个值用逗号分隔。")
        tabs = st.tabs(list(FIT_GROUPS), key=f"{key}_fit_tabs")
        for tab, (title, group) in zip(tabs, FIT_GROUPS.items()):
            if title == "筛选":
                tab.caption("这些条件用于挑选标定峰。目标离子的定量条件见「拟合」。")
            columns = tab.columns(2)
            for i, name in enumerate(group):
                settings[name] = _field(
                    columns[i % 2], name, settings.get(name, FIT_DEFAULTS[name]), f"{key}_{name}", parameter,
                    disabled=(name == "overlap_shape_threshold" and settings["overlap_peak_shape"] != "auto")
                             or (name == "overlap_shape_smoothing" and settings["overlap_peak_shape"] == "gaussian"),
                )
            if title == "诊断":
                tab.caption("每组仅在拟合峰高总和最大的帧上检查敏感性，定量结果保持不变。")
        if settings["overlap_width_min"] > settings["overlap_width_max"]:
            st.error("标定峰宽比下限不能大于上限。")
        max_peaks = settings["overlap_calibration_frames"] * settings["overlap_peaks_per_frame"]
        if settings["overlap_min_calibration_peaks"] > max_peaks:
            st.warning("最少标定峰数超过候选峰总数上限，将采用高斯峰形。")
        method = settings.get("extraction_method")
        if ((method == "window" and settings["window_reduction"] != "max")
                or (method == "centroid" and settings["centroid_intensity_mode"] == "sum")):
            st.warning("重叠峰输出拟合峰高，孤立峰输出强度之和。建议选择质心匹配和峰顶强度，统一定量单位。")


def _single_file_input(graph, nodes, selected):
    inputs = {(edge["target"], edge["port"]): edge["source"] for edge in graph["connections"]}
    source = inputs.get((selected, "eic"), selected)
    frames = nodes.get(inputs.get((source, "frames")))
    return frames is not None and len(frames["parameters"].get("files") or []) == 1


def _quantification_controls(graph):
    """Return the active nodes that can use file alignment and pipelined denoising."""
    try:
        plan = execution_order(graph)
        denoise, inputs, feature_node, eic_inputs, _ = feature_path(plan)
    except ValueError:
        return None, None
    nodes = {node["id"]: (node, inputs) for node, inputs in plan}
    output = plan[-1][0]
    features, cells = inputs["eic"], inputs["cells"]
    independent = set()
    for node, wires in plan:
        kind, params = node["kind"], node.get("parameters", {})
        if kind == "sum_file_spectra" and not params.get("merge_file_candidates"):
            independent.add(node["id"])
        elif "." in kind or kind in {"pick_mz", "target_merge"} or (kind == "merge_mz" and len(wires) == 1):
            ports = wires
            if expression := params.get("mass_expression"):
                ports = mass_expression_inputs(parse_mass_expression(expression, wires))
            if any(wires[p] in independent for p in ports):
                independent.add(node["id"])
    if eic_inputs["mz"] in independent:
        return output["id"], None
    order = list(nodes)
    if (features == feature_node["id"] and nodes[cells][0]["kind"] == "cells" and order.index(cells) < order.index(features)
            and order.index(features) + 1 == order.index(denoise["id"])
            and sum(features in ports.values() for _, ports in plan) == 1):
        return None, denoise["id"]
    return None, None


def _single_frame_events(graph, nodes, selected):
    def parents(node):
        return [nodes[edge["source"]] for edge in graph["connections"] if edge["target"] == node["id"]
                and edge["port"] in ("cells", "a", "b")]

    def single(node, seen):
        if node["kind"] == "cells":
            return node["parameters"].get("cell_region") == "apex"
        if node["kind"] != "cell_logic" or node["id"] in seen:
            return False
        branches = parents(node)
        combine = any if node["parameters"]["logic_operation"] == "AND" else all
        return len(branches) == 2 and combine(single(n, seen | {node["id"]}) for n in branches)

    inputs = parents(nodes[selected])
    return bool(inputs) and single(inputs[0], set())


def _reference_rule_note(st, mode):
    if mode == "intersection":
        st.caption("此流程沿用全部参考离子同时达标的判定。若要分别识别脉冲，请用「细胞窗口逻辑运算」合并支路。")
    else:
        st.caption("同一支路内任一参考离子达标即可。需要对各离子的脉冲取交集或并集时，请分别识别，再连接「细胞窗口逻辑运算」。")


def _parallel_controls(st, settings, key, parameter, *, single):
    def control(column, name, mode_key, label, manual, limit, help_text, limit_help):
        threads = name == "compute_threads"
        modes = {"auto": "自动分配", "manual": manual} if threads else {"off": "关闭", "auto": "自动", "manual": manual}
        count_key = f"{key}_{name}"
        workers = settings[name]
        mode = {1: "off", 0: "auto"}.get(workers, "manual")

        def update():
            selected = st.session_state[mode_key]
            settings[name] = {"off": 1, "auto": 0}.get(selected, st.session_state.get(count_key, 2))

        mode = column.selectbox(label, list(modes), index=list(modes).index(mode), format_func=modes.get,
                                key=mode_key, on_change=update, help=help_text,
                                label_visibility="collapsed" if threads else "visible")
        if mode == "manual":
            column.number_input(limit, min_value=2, value=max(2, workers), step=1,
                                key=count_key, on_change=update, help=limit_help)

    threads = st
    if "file_workers" in settings and not single:
        files, threads = st.columns(2)
        control(files, "file_workers", f"{key}_file_mode", "按文件并行", "指定进程数", "进程数上限",
                "自动模式按文件数和可用内存分配进程。手动设置的进程数受文件数和逻辑处理器数限制。",
                "每个进程处理一个文件，增加进程数会提高内存占用。")
    enabled_key = f"{key}_thread_enabled"
    paused_key = f"{key}_paused_threads"

    def toggle_threads():
        if st.session_state[enabled_key]:
            settings["compute_threads"] = st.session_state.pop(paused_key, 0)
        else:
            st.session_state[paused_key] = settings["compute_threads"]
            settings["compute_threads"] = 1

    if threads.toggle("线程并行", settings["compute_threads"] != 1, key=enabled_key,
                      on_change=toggle_threads, help=parameter("data.compute_threads", 0)[1]):
        control(threads, "compute_threads", f"{key}_thread_mode", "计算线程", "指定线程数", "每进程线程数上限",
                None, "实际线程数取决于可用 CPU、内存和任务量。")


def _inspector(st, graph, acquired, parameter, paths, *, batch, snapshot=None, draft=None):
    state = st.session_state if draft is None else draft
    prefix = "" if draft is None else "trial_"
    nodes = {node["id"]: node for node in graph["nodes"]}
    if not nodes:
        st.info("添加节点后可在这里编辑参数。")
        return
    special = {"reference_eic": "参考离子 EIC", "features": "特征 EIC"}
    catalog = node_types(graph, language=current_language())
    names = {id_: special.get(id_, catalog[node["kind"]][0]) for id_, node in nodes.items()}
    duplicates = list(names.values())
    toolbar = st.container(horizontal=True, vertical_alignment="bottom")
    selected = toolbar.selectbox("选中节点", options=list(nodes), key=prefix+"workflow_selected",
                                format_func=lambda id_: tr(names[id_]) + (f" · {list(nodes).index(id_) + 1}"
                                                                          if duplicates.count(names[id_]) > 1 else ""))
    node = nodes[selected]
    if draft is not None:
        draft.workflow_selected = selected
    if toolbar.button("删除节点", key=f"{prefix}workflow_delete_{selected}"):
        graph["nodes"] = [item for item in graph["nodes"] if item["id"] != selected]
        graph["connections"] = [wire for wire in graph["connections"] if selected not in (wire["source"], wire["target"])]
        state.workflow_assets.pop(selected, None)
        if draft is not None:
            draft.pop("workflow_selected", None)
        state.workflow_revision += 1
        st.rerun()

    with st.container(height=EDITOR_HEIGHT,
                      key=f"workflow_parameters_{selected}", autoscroll=False):
        if node["kind"] in {"import_spectrum", "import_mz"}:
            label = "选择叠加谱文件" if node["kind"] == "import_spectrum" else "选择 m/z 清单文件"
            upload = st.file_uploader(label, type=["csv", "tsv", "txt"], key=f"{prefix}workflow_asset_{state.workflow_generation}_{selected}")
            if upload is not None:
                state.workflow_assets[selected] = (upload.name, upload.getvalue())
            if selected in state.workflow_assets:
                st.caption(state.workflow_assets[selected][0])
                if st.button("移除文件", key=f"workflow_remove_asset_{selected}"):
                    state.workflow_assets.pop(selected)
                    state.workflow_generation += 1
                    st.rerun()

        original = node["parameters"]
        key = f"{prefix}workflow_node_{state.workflow_generation}_{selected}"
        fields = [name for name in catalog[node["kind"]][3] if name in FIELDS and "." not in node["kind"]]
        node_controls(st, node, key)
        if original.get("algorithms", {}).get("peak_picker"):
            fields = [name for name in fields if name not in ("prominence_ratio", "peak_distance")]
        reference = node["kind"] == "reference_signal"
        mode = None
        if reference and original.get("algorithms", {}).get("reference_signal"):
            fields = ["compute_threads"]
        elif reference:
            mode = signal_fields(st, original, key, parameter)
            if mode == "single_mz":
                original["reference_mz"] = reference_input(st, f"{key}_reference_mz", original["reference_mz"], single=True)
            else:
                clear(original, "eic", "centroid")
                fields = ["compute_threads"]
        single = (not batch or len(state.get("processing_acquisition", {}).get("files", [])) == 1
                  or _single_file_input(graph, nodes, selected))
        if "compute_threads" in fields:
            fields.remove("compute_threads")
            _parallel_controls(st, original, key, parameter, single=single)
            if "denoise_execution" in fields and (single or draft is not None or
                                                   _quantification_controls(graph)[1] != selected):
                fields.remove("denoise_execution")
        if node["kind"] == "quantify" and (single or _quantification_controls(graph)[0] != selected):
            fields.remove("feature_merge_ppm")
        if node["kind"] == "merge_mz" and sum(w["target"] == selected for w in graph["connections"]) < 2:
            fields.remove("feature_merge_ppm")
            st.caption("接入两张或更多候选 m/z 清单后，可设置合并容差。")
        if node["kind"] == "frames" and st.button("使用文件的采集参数", key=f"{key}_reset_acquisition"):
            original.update(acquired)
            state.setdefault("workflow_auto_acquisition", {}).pop(selected, None)
            state.workflow_generation += 1
            st.rerun()
        if node["kind"] == "target_merge":
            fields = ["target_merge_ppm"]
            options = {"OR": "OR（并集）", "AND": "AND（交集）", "custom": "组合运算"}
            current = "custom" if original["mass_expression"] else original["logic_operation"]
            mode = st.selectbox("逻辑运算", list(options), index=list(options).index(current),
                                format_func=options.get, key=f"{key}_mass_mode")
            if mode != "custom":
                original.update(logic_operation=mode, mass_expression="")
            else:
                ports = {wire["port"]: wire["source"] for wire in graph["connections"] if wire["target"] == selected}
                ordered = sorted(ports, key=lambda port: 1 if port == "mz" else int(port[3:]))
                labels = [(mass_port_label(port), ports[port]) for port in ordered]
                for alias, src in labels:
                    st.caption(f"{alias} · {tr(names[src])} · {list(nodes).index(src) + 1}")
                base = f" {original['logic_operation']} ".join(alias for alias, _ in labels)
                expression = st.text_area("m/z 组合运算式", original["mass_expression"] or base,
                                          placeholder="(A OR B) EXCEPT C", key=f"{key}_mass_expression",
                                          help="使用 AND、OR、EXCEPT 和括号。AND 和 EXCEPT 同级，从左至右计算，优先于 OR。").strip()
                original["mass_expression"] = expression or " "
                try:
                    st.code(format_mass_expression(parse_mass_expression(expression, ports)), language=None)
                except ValueError as error:
                    st.info(str(error))
        if node["kind"] == "sum_file_spectra" and not batch:
            fields.remove("merge_file_candidates")
            fields.remove("feature_merge_ppm")
        elif node["kind"] == "sum_file_spectra":
            name = "merge_file_candidates"
            original[name] = _field(st, name, original[name], f"{key}_{name}", parameter)
            fields.remove(name)
            if not original[name]:
                fields.remove("feature_merge_ppm")
        edit_eic = node["kind"] == "eic" or mode == "single_mz"
        if edit_eic:
            fields = eic_fields(st, original, key, parameter)
        if node["kind"] == "denoise" and _single_frame_events(graph, nodes, selected):
            fields.remove("feature_aggregation")
            st.caption("每个细胞仅保留参考峰顶帧，所有特征均在该帧定量。恢复多帧后沿用原有定量方式。")
        multiple = False
        single_ion = True
        if node["kind"] == "cells" and (sources := reference_sources(graph, selected)):
            source = sources[0]
            signal = source["kind"] != "reference_mz"
            multiple = len(sources) > 1
            fields.remove("reference_mz")
            if signal:
                single_ion = source["kind"] == "reference_signal" and is_ion_signal(source["parameters"])
                label = (_signal_label(source["parameters"]) if source["kind"] == "reference_signal"
                         else tr(names[source["id"]]))
                st.caption(f"{tr('参考信号')} · {label}")
            else:
                st.caption(tr("参考 m/z 来自已连接的参考离子节点：{0}").format(
                    _text([item["parameters"]["reference_mz"] for item in sources])))
            if st.button("编辑参考信号" if signal else "前往参考 m/z 节点", key=f"{key}_edit_reference",
                         on_click=lambda: st.session_state.update({prefix+"workflow_selected": sources[0]["id"]})):
                st.rerun()
        columns = st.columns(2) if len(fields) > 1 else [st]
        for i, name in enumerate(fields):
            widget_key = f"{key}_{state.get('workflow_acquisition_revision', 0)}_{name}" if name in ACQUISITION else f"{key}_{name}"
            callback = None
            if node["kind"] == "frames" and name in ACQUISITION:
                def mark_manual(name=name):
                    auto = state.setdefault("workflow_auto_acquisition", {})
                    auto.setdefault(selected, dict.fromkeys(ACQUISITION)).pop(name, None)
                callback = mark_manual
            column = columns[i % len(columns)]
            if node["kind"] == "sum_file_spectra" and name == "feature_merge_ppm":
                original[name] = column.number_input(
                    "候选 m/z 合并容差（ppm）", *FIELDS[name][3], value=float(original[name]), key=widget_key,
                    help="提取 EIC 前，将容差内的候选 m/z 合并为一个目标。独立定量后的特征对齐容差在输出节点设置。")
                continue
            if name == "reference_mz" and node["kind"] == "reference_mz":
                original[name] = reference_input(column, widget_key, original[name], single=True)
                continue
            original[name] = _field(column, name, original[name], widget_key, parameter, on_change=callback)
            if name == "reference_mz":
                from .workflows import parse_reference_mz

                try:
                    masses = parse_reference_mz(original[name])
                except ValueError:
                    st.caption("请填写有效的 m/z。可用逗号、分号或换行分隔多个值。")
                else:
                    multiple = len(masses) > 1
                    st.caption(tr("已识别 {0} 个参考离子").format(len(masses)))
        if original.get("cell_region") == "apex" or (
                "feature_aggregation" in fields and original["feature_aggregation"] == "reference"):
            st.caption("多条参考信号通过判定时，先将各自峰高缩放到 1，再逐帧相加，选总分最高的帧。并列时优先考虑信噪比高的信号。")
        if edit_eic:
            eic_more_settings(st, original, key, parameter)

        if node["kind"] == "frames":
            from .eic_ui import lockmass_controls

            if batch:
                from .file.acquisition import resolve_ms_files

                files = resolve_ms_files(paths) if snapshot is None else snapshot[0]
                choices = [str(path) for path in files]
                prior = original.get("files")
                if st.checkbox("使用全部导入文件", value=prior is None, key=f"{key}_all_files"):
                    original["files"] = None
                else:
                    picked = choices if prior is None else prior
                    missing = set(picked) - set(choices)
                    if missing:
                        st.warning(tr("部分已保存的文件不在当前输入中，请重新选择。"))
                    original["files"] = st.multiselect(
                        "此节点使用的文件", list(dict.fromkeys([*choices, *picked])), default=picked,
                        key=f"{key}_files",
                    )
            original["lockmass"] = lockmass_controls(st, f"{key}_lockmass", settings=original.get("lockmass"), configured=True)
            _centroid_controls(st, original["centroid_profile"], key, parameter)

        if node["kind"] == "cells":
            if multiple:
                _reference_rule_note(st, original.get("reference_mode"))
            original["reference_height"] = _reference_height_controls(
                st, original.get("reference_height"), key, parameter, multiple=multiple, single_ion=single_ion)
        if draft is None:
            _node_preview(st, state.data, node)


def _reusable_workflow(graph, auto_acquisition):
    """Keep the saved values and identify the fields that follow the input file."""
    method = deepcopy(describe(graph))
    for node in method["nodes"]:
        if node["kind"] == "frames":
            node["auto_acquisition"] = sorted(auto_acquisition.get(node["id"], ACQUISITION))
    return method


def _refresh_acquisition(graph, state, acquired):
    detected = state.get("processing_acquisition", {})
    automatic = state.get("workflow_auto_acquisition", {})
    for node in graph["nodes"]:
        if node["kind"] == "frames":
            fields = automatic.get(node["id"], dict.fromkeys(ACQUISITION))
            for name, saved in fields.items():
                node["parameters"][name] = acquired[name] if name in detected or saved is None else saved


def render_processing_workflow(st, paths, *, batch, parameter, acquisition_defaults,
                               default_template=DEFAULT_WORKFLOW_TEMPLATE, snapshot=None, draft=None):
    state = st.session_state if draft is None else draft
    prefix = "" if draft is None else "trial_"
    selected_key = prefix + "workflow_selected"
    for key, value in {"workflow_graph": workflow_template(default_template, modern=True), "workflow_generation": 0, "workflow_revision": 0,
                       "workflow_assets": {}}.items():
        state.setdefault(key, value)
    defaults = _read_defaults(parameter)
    previous_signature = state.get("processing_acquisition_signature")
    acquisition_defaults(st, paths, prefix+"processing", ACQUISITION,
                         **({"snapshot": snapshot} if snapshot is not None else {}))
    if draft is not None:
        for field in ("acquisition", "acquisition_signature", *ACQUISITION):
            draft["processing_"+field] = st.session_state["trial_processing_"+field]
        if selected_key not in st.session_state and draft.get("workflow_selected"):
            st.session_state[selected_key] = draft.workflow_selected
    if selected_key in st.session_state and st.session_state[selected_key] not in {n["id"] for n in state.workflow_graph["nodes"]}:
        st.session_state.pop(selected_key)
    acquisition_changed = previous_signature != state.get("processing_acquisition_signature")
    acquired = {name: state[f"processing_{name}"] for name in ACQUISITION}
    defaults.update(acquired)
    graph = resolve_node_settings(state.workflow_graph, defaults)
    if acquisition_changed:
        _refresh_acquisition(graph, state, acquired)
        state.workflow_acquisition_revision = state.get("workflow_acquisition_revision", 0) + 1
    state.workflow_graph = graph

    heading, name_column, save_method = st.columns([1.2, 4, 1], vertical_alignment="center")
    heading.subheader("处理流程", anchor=False)
    name_key = f"{prefix}workflow_name_{state.workflow_generation}"

    def rename():
        state.workflow_graph = {**state.workflow_graph, "name": st.session_state[name_key].strip() or "SCMeTA"}

    name_column.text_input("流程名称", value=tr(graph["name"]), key=name_key, on_change=rename)
    editor = st.container(key="workflow_editor")
    with section(st, "模板与方法文件"):
        presets, apply, upload, load = st.columns([2.5, 1, 3, 1], vertical_alignment="center")
        templates = list(WORKFLOW_TEMPLATES)
        template = presets.selectbox("内置流程", options=templates, index=templates.index(default_template),
                                format_func=WORKFLOW_TEMPLATES.get, key=prefix+"workflow_template_choice")
        if apply.button("应用模板", key="workflow_apply_template"):
            state.workflow_graph = workflow_template(template, modern=True)
            state.workflow_generation += 1
            state.workflow_revision += 1
            state.workflow_assets = {}
            state.workflow_auto_acquisition = {}
            state.pop("workflow_selected", None)
            st.session_state.pop(selected_key, None)
            st.rerun()
        uploaded = upload.file_uploader("流程文件", type=["json"], key=prefix+"workflow_upload_config",
                                        help="加载流程图和所有节点参数。也可导入旧版参数文件，更新当前流程中的对应节点。")
        if load.button("加载流程", disabled=uploaded is None, key="workflow_load_config"):
            try:
                loaded, values, summary, replace, entries, upgraded = _load_config(uploaded.getvalue(), graph)
                if draft is not None and "optimization_controls" in loaded:
                    from .trial_ions import restore_ions
                    restore_ions(draft, loaded.pop("optimization_controls"))
            except (ValueError, TypeError, AttributeError, KeyError) as exc:
                st.error(str(exc))
            else:
                if replace:
                    state.workflow_auto_acquisition = {}
                auto = state.setdefault("workflow_auto_acquisition", {})
                for node in loaded["nodes"]:
                    if node["kind"] == "frames":
                        if replace:
                            settings = {**values, **node.get("parameters", {})}
                            names = node.pop("auto_acquisition", ACQUISITION.keys() - settings.keys())
                            auto[node["id"]] = {name: settings.get(name) for name in names}
                        else:
                            node_profile = entries.get(node["id"], {})
                            fields = auto.setdefault(node["id"], dict.fromkeys(ACQUISITION))
                            for name in values.keys() | node_profile.get("parameters", {}).keys():
                                fields.pop(name, None)
                state.workflow_graph = resolve_node_settings(loaded, defaults)
                if replace:
                    _refresh_acquisition(state.workflow_graph, state, acquired)
                    state.workflow_assets = {}
                    state.pop("workflow_selected", None)
                    st.session_state.pop(selected_key, None)
                state.workflow_generation += 1
                state.workflow_revision += 1
                state.workflow_load_summary = summary, upgraded
                st.rerun()

    if "workflow_load_summary" in state:
        summary, upgraded = state.pop("workflow_load_summary")
        if upgraded:
            st.warning(tr("旧版最低强度设置已更新。沿用原有的手动回退值或逐离子阈值，未指定强度的离子仅按比值和 SNR 判定。"))
        if summary is None:
            st.success("已加载流程和节点参数。")
        else:
            changed, skipped = summary
            st.success(tr("已加载参数，更新 {0} 个节点。").format(len(changed)))
            if skipped:
                st.warning(tr("当前流程中找不到对应节点：{0}").format(", ".join(skipped)))

    canvas_column, inspector_column = editor.columns([3, 2], gap="medium")
    with canvas_column:
        toolbar = st.container(horizontal=True, vertical_alignment="bottom")
        catalog = node_types(language=current_language())
        kind = toolbar.selectbox("节点类型", options=list(catalog),
                                format_func=lambda key: catalog[key][0], key="workflow_node_kind")
        if toolbar.button("添加节点", key="workflow_add_node"):
            id_ = f"node_{uuid4().hex[:10]}"
            settings = {}
            if kind in {"reference_mz", "reference_signal"}:
                from .workflows import parse_reference_mz

                settings["reference_mz"] = parse_reference_mz(_text(defaults["reference_mz"]))[0]
            graph["nodes"].append({"id": id_, "kind": kind, "parameters": settings,
                                   "x": 30 + 24 * (len(graph["nodes"]) % 6), "y": 45 + 18 * (len(graph["nodes"]) % 6)})
            st.session_state[selected_key] = id_
            state.workflow_revision += 1
            st.rerun()

        node_ids = [node["id"] for node in graph["nodes"]]
        selected = st.session_state.get(selected_key)
        if selected not in node_ids:
            selected = node_ids[0] if node_ids else None
        events = _canvas(graph, revision=state.workflow_revision, selected=selected, result=state.get("data"))
        if events and events.get("nonce") != state.get("workflow_event"):
            state.workflow_event = events["nonce"]
            if events.get("revision") == state.workflow_revision:
                try:
                    updated, selected = _edit_graph(graph, events)
                except (ValueError, KeyError, StopIteration) as exc:
                    st.error(str(exc))
                else:
                    state.workflow_graph = updated
                    if selected:
                        st.session_state[selected_key] = selected
                    state.workflow_revision += 1
                    st.rerun()

    with inspector_column:
        _inspector(st, graph, acquired, parameter, paths, batch=batch,
                   snapshot=snapshot if draft is None else None, draft=draft)
    graph = state.workflow_graph = describe(graph)
    state.workflow_plugin_error = None
    try:
        plan = execution_order(graph)
    except ValueError as exc:
        st.info(str(exc))
    else:
        try:
            verify(plan, graph)
        except ValueError as exc:
            state.workflow_plugin_error = str(exc)
            st.error(str(exc))
        attached = [node for node, _ in plan if node["kind"] in {"import_spectrum", "import_mz"}]
        if attached and batch:
            st.caption("批量处理时，导入的叠加谱或 m/z 清单由各文件共用。")

    method = _reusable_workflow(graph, state.get("workflow_auto_acquisition", {}))
    if draft is not None:
        from .trial_ions import ion_snapshot
        method["optimization_controls"] = ion_snapshot(draft)
    save_method.download_button("保存流程", config_json(method), "method.SCMeTA-workflow.json", "application/json",
                                key=prefix+"workflow_save", help="将流程图和所有节点参数保存到同一个 JSON 文件。")
    references = [node["parameters"]["reference_mz"] for node in graph["nodes"]
                  if node["kind"] == "reference_mz" or
                  (node["kind"] == "reference_signal" and is_ion_signal(node["parameters"]))]
    fallback = "" if any(n["kind"] == "reference_signal" for n in graph["nodes"]) else _text(defaults["reference_mz"])
    state.extraction_reference = (_text(references) if references else
                                  next((_text(node["parameters"]["reference_mz"]) for node in graph["nodes"]
                                        if node["kind"] == "cells" and "reference_mz" in node["parameters"]), fallback))
    state.data_exclude_ms2 = next((node["parameters"]["exclude_ms2"] for node in graph["nodes"] if node["kind"] == "frames"),
                                  defaults["exclude_ms2"])
    return deepcopy(graph), {key: content for key, (_, content) in state.workflow_assets.items()}
