"""Serializable processing graphs shared by the web editor and the runner."""
from collections import defaultdict, deque
from copy import deepcopy
import json
from math import isfinite
import re

from .overlap_settings import FIT_DEFAULTS
from .workflow.registry import HOOKS, available


OVERLAP_DEFAULTS = {"overlap_deconvolution": False, "overlap_distance_fwhm": 2.0,
                    "overlap_interference_mz": "", **FIT_DEFAULTS}

NODE_TYPES = {
    "frames": ("有效质谱帧", "frames", {}, ("mz_min", "mz_max", "resolution", "exclude_ms2", "lockmass", "centroid_profile", "files")),
    "reference_mz": ("参考 m/z", "mz", {}, ("reference_mz",)),
    "sum_spectra": ("跨文件叠加质谱", "spectrum", {"frames": "frames", "cells": "cells"},
                    ("resample_points_per_fwhm", "file_workers", "compute_threads")),
    "sum_file_spectra": ("逐文件叠加质谱", "spectrum", {"frames": "frames", "cells": "cells"},
                         ("resample_points_per_fwhm", "merge_file_candidates", "feature_merge_ppm", "file_workers", "compute_threads")),
    "import_spectrum": ("导入叠加谱", "spectrum", {}, ()),
    "import_mz": ("导入 m/z 清单", "mz", {}, ()),
    "pick_mz": ("提取候选 m/z", "mz", {"spectrum": "spectrum"}, ("ms_peak_snr_threshold", "prominence_ratio", "peak_distance", "compute_threads")),
    "merge_mz": ("合并候选 m/z", "mz", {"mz": "mz"}, ("feature_merge_ppm",)),
    "target_merge": ("目标 m/z 合并", "mz", {}, ("logic_operation", "target_merge_ppm", "mass_expression")),
    "eic": ("提取 EIC", "eic", {"frames": "frames", "mz": "mz"},
            ("extraction_method", "ppm_tol", "window_reduction", "gaussian_sigma_fraction", "centroid_match",
             "reuse_file_centroids", "centroid_intensity_mode", "prominence_ratio", "peak_distance",
             *OVERLAP_DEFAULTS, "file_workers", "compute_threads")),
    "cells": ("识别细胞脉冲", "cells", {"eic": "eic"}, ("reference_mz", "reference_mode", "cell_threshold", "reference_snr_threshold", "reference_noise_floor", "baseline_window", "noise_window", "cell_region", "reference_height")),
    "cell_logic": ("细胞窗口逻辑运算", "cells", {"a": "cells", "b": "cells"}, ("logic_operation",)),
    "denoise": ("特征降噪", "peaks", {"eic": "eic", "cells": "cells"},
                ("feature_aggregation", "feature_snr", "baseline_window", "noise_window", "feature_block_size", "file_workers", "compute_threads", "denoise_execution")),
    "quantify": ("定量并输出 H5AD", "result", {"peaks": "peaks"},
                 ("max_zero_fraction", "feature_enrichment_min", "feature_merge_ppm", "frame_metadata")),
}
NODE_TYPES["reference_signal"] = (
    "提取参考信号", "signal", {"frames": "frames"},
    ("signal_kind", "reference_mz", "range_min", "range_max", *NODE_TYPES["eic"][3]),
)
PORT_LABELS = {"frames": "质谱帧", "spectrum": "质谱图", "mz": "目标 m/z", "eic": "EIC", "signal": "参考信号",
               "cells": "细胞窗口", "peaks": "降噪后的特征", "result": "H5AD"}

COMMON_PARAMETERS = (
    "reference_mz", "reference_mode", "feature_merge_ppm", "ppm_tol",
    "mz_min", "mz_max", "resolution", "resample_points_per_fwhm", "ms_peak_snr_threshold",
    "prominence_ratio", "peak_distance", "cell_threshold", "feature_snr", "baseline_window",
    "noise_window", "max_zero_fraction", "feature_enrichment_min", "feature_block_size", "frame_metadata",
    "reference_snr_threshold", "reference_noise_floor", "cell_region", "feature_aggregation", "reference_height",
    "exclude_ms2", "lockmass", "centroid_profile",
)
CENTROID_PROFILE_DEFAULTS = {
    "peak_shape": "gaussian", "intensity_mode": "apex", "width_factor": 1.0, "eta": 0.2, "radius": 2.5,
    "resolution_model": "orbitrap", "reference_mz": 200.0, "exponent": 0.5, "points_per_fwhm": 5.0,
}
# Honor the historical defaults when a saved method omits these settings.
EIC_DEFAULTS = {"extraction_method": "centroid", "window_reduction": "sum", "gaussian_sigma_fraction": 0.5,
                "centroid_match": "legacy_max", "reuse_file_centroids": False, "centroid_intensity_mode": "apex",
                **OVERLAP_DEFAULTS}
PRESET_EIC_SETTINGS = {"extraction_method": "centroid", "centroid_match": "nearest", "reuse_file_centroids": True}
NODE_DEFAULTS = {"cell_region": "half_height", "feature_aggregation": "max",
                 "signal_kind": "single_mz", "range_min": 700., "range_max": 900.,
                 "files": None, "merge_file_candidates": False, "logic_operation": "OR", "target_merge_ppm": 10., "reference_height": None,
                 "mass_expression": "", "file_workers": 1, "compute_threads": 0, "denoise_execution": "auto"}
MASS_LIST_NODES = {"merge_mz", "target_merge"}


def node_types(graph=None, *, language="zh_CN"):
    """Include installed nodes and the saved ports of unavailable extensions."""
    catalog = NODE_TYPES.copy()
    entries = {item.id: item.descriptor() for item in available("node").values()}
    for token, spec in (graph or {}).get("extensions", {}).items():
        if token.startswith("node/") and "." in token and spec:
            entries.setdefault(token[5:], spec)
    for key, spec in entries.items():
        label = spec.get("label", key)
        if isinstance(label, dict):
            label = label.get(language, label.get("en", key))
        catalog[key] = label, spec["output"], spec["inputs"], tuple(spec.get("parameters", {}))
    return catalog


def feature_path(plan):
    """Trace feature inputs through plugin transformations on the output path."""
    nodes = {node["id"]: (node, inputs) for node, inputs in plan}

    def ancestor(key, kind):
        pending = deque([key])
        seen = set()
        while pending:
            current = pending.popleft()
            node, wires = nodes[current]
            if node["kind"] == kind:
                return node, wires
            if current not in seen:
                seen.add(current)
                pending.extend(wires.values())
        raise ValueError(f"{key} 缺少上游节点 / Missing upstream node: {kind}")

    denoise, inputs = ancestor(plan[-1][1]["peaks"], "denoise")
    eic, sources = ancestor(inputs["eic"], "eic")
    frames, _ = ancestor(sources["frames"], "frames")
    return denoise, inputs, eic, sources, frames


THREADED_NODES = {kind for kind, spec in NODE_TYPES.items() if "compute_threads" in spec[3]}


def uses_compute_threads(nodes, default=None):
    """Only computational nodes inherit a thread limit when loading a sparse workflow."""
    if default is None:
        default = NODE_DEFAULTS["compute_threads"]
    return any(node.get("parameters", {}).get("compute_threads",
               default if node.get("kind") in THREADED_NODES else 1) != 1 for node in nodes)


def _upgrade_reference_height(settings):
    """Keep only explicit thresholds from a legacy blank calibration."""
    if not isinstance(settings, dict):
        return settings
    if settings.get("mode") == "auto":
        height, overrides = settings.get("height"), settings.get("overrides", "").strip()
        if height is None and not overrides:
            return None
        return {"mode": "manual", "height": 0. if height is None else height, "overrides": overrides}
    if "blank_files" in settings or "background_minutes" in settings:
        return {k: v for k, v in settings.items() if k not in ("blank_files", "background_minutes")}
    return settings


def graph_parameters(config, graph):
    """Resolve the same defaults in trial runs and full processing."""
    common = {name: getattr(config, name) for name in COMMON_PARAMETERS}
    if common["cell_region"] is None:
        common["cell_region"] = "half_height" if config.trim_half_height else "full"
    return {**EIC_DEFAULTS, **common, **graph.get("parameters", {})}


def upgrade_pulse_settings(document):
    """Upgrade workflow and parameter files without changing the caller's document."""
    def entries(doc):
        nodes = doc.get("nodes", [])
        yield doc
        yield from nodes.values() if isinstance(nodes, dict) else nodes

    upgraded = {}
    for i, entry in enumerate(entries(document)):
        if not isinstance(entry, dict) or not isinstance(entry.get("parameters", {}), dict):
            raise ValueError("Invalid workflow node or parameters.")
        params = entry.get("parameters", {})
        original = params.get("reference_height")
        current = _upgrade_reference_height(original)
        if current is not original or "trim_half_height" in params or "create_qc" in params:
            values = params.copy()
            values.pop("create_qc", None)
            if current is not original:
                values["reference_height"] = current
            if "trim_half_height" in values:
                trim = values.pop("trim_half_height")
                values.setdefault("cell_region", "half_height" if trim else "full")
            upgraded[i] = values
    if upgraded:
        document = deepcopy(document)
        for i, entry in enumerate(entries(document)):
            if i in upgraded:
                entry["parameters"] = upgraded[i]
    return document


def reference_height_settings(settings):
    """Parse the optional pulse-height gate from an editor or saved method."""
    settings = _upgrade_reference_height(settings)
    settings = {} if settings is None else settings
    if not isinstance(settings, dict):
        raise ValueError("Invalid reference peak height settings.")
    mode, height = settings.get("mode", "off"), settings.get("height")
    if mode in {"quantile", "noise"}:
        if mode == "quantile":
            q = settings.get("quantile", .25)
            if type(q) not in {int, float} or not 0 <= q <= 1:
                raise ValueError("Reference intensity quantile must be between 0 and 1.")
            return mode, float(q), {}
        multiplier = settings.get("multiplier", 5.)
        if type(multiplier) not in {int, float} or not isfinite(multiplier) or multiplier <= 0:
            raise ValueError("Reference noise multiplier must be finite and positive.")
        return mode, float(multiplier), {}
    if mode not in {"off", "manual"}:
        raise ValueError("Invalid reference peak height mode.")
    if mode == "off":
        return mode, None, {}
    if height is not None and (type(height) not in {int, float} or not isfinite(height) or height < 0):
        raise ValueError("Minimum reference peak height must be finite and nonnegative.")

    overrides = {}
    for line in settings.get("overrides", "").splitlines():
        if not line.strip():
            continue
        try:
            mass, cutoff = map(float, re.split(r"\s*[=,，]\s*", line.strip()))
        except ValueError as error:
            raise ValueError("Enter one m/z = height pair per line.") from error
        if not isfinite(mass) or mass <= 0 or not isfinite(cutoff) or cutoff < 0 or mass in overrides:
            raise ValueError("Use distinct positive m/z values and nonnegative finite heights.")
        overrides[mass] = cutoff

    return mode, height, overrides


WORKFLOW_TEMPLATES = {
    "cells": "先找细胞，再提特征",
    "all": "先叠总谱，再找细胞",
    "union": "逐文件寻峰，取候选 m/z 并集",
    "independent": "逐文件寻峰与定量，再合并结果",
}
DEFAULT_WORKFLOW_TEMPLATE = "cells"


def workflow_template(template=DEFAULT_WORKFLOW_TEMPLATE, *, modern=False):
    if template == "cells":
        nodes = [
            ("frames", "frames", 24, 181), ("reference", "reference_mz", 24, 24),
            ("reference_eic", "eic", 210, 24), ("cells", "cells", 396, 24),
            ("spectrum", "sum_spectra", 210, 181), ("candidates", "pick_mz", 396, 181),
            ("features", "eic", 582, 181), ("denoise", "denoise", 768, 40),
            ("output", "quantify", 954, 40),
        ]
        wires = [
            ("frames", "reference_eic", "frames"), ("reference", "reference_eic", "mz"),
            ("reference_eic", "cells", "eic"), ("cells", "spectrum", "cells"),
            ("frames", "spectrum", "frames"), ("spectrum", "candidates", "spectrum"),
            ("candidates", "features", "mz"), ("frames", "features", "frames"),
            ("features", "denoise", "eic"), ("cells", "denoise", "cells"),
            ("denoise", "output", "peaks"),
        ]
    else:
        nodes = [
            ("frames", "frames", 24, 35), ("spectrum", "sum_spectra", 210, 35),
            ("candidates", "pick_mz", 396, 35), ("features", "eic", 582, 35),
            ("cells", "cells", 582, 179), ("denoise", "denoise", 768, 65),
            ("output", "quantify", 954, 65),
        ]
        wires = [
            ("frames", "spectrum", "frames"), ("spectrum", "candidates", "spectrum"),
            ("frames", "features", "frames"), ("candidates", "features", "mz"),
            ("features", "cells", "eic"), ("features", "denoise", "eic"),
            ("cells", "denoise", "cells"), ("denoise", "output", "peaks"),
        ]
    if modern and template == "cells":
        nodes = [nodes[0], ("reference", "reference_signal", 210, 24), *nodes[3:]]
        wires = [("frames", "reference", "frames"), ("reference", "cells", "eic"), *wires[3:]]
    if template in {"union", "independent"}:
        nodes = [(key, "sum_file_spectra" if kind == "sum_spectra" else kind, x, y)
                 for key, kind, x, y in nodes]
    settings = {"frames": {"files": None}, "eic": PRESET_EIC_SETTINGS, "reference_signal": PRESET_EIC_SETTINGS,
                "sum_file_spectra": {"merge_file_candidates": template == "union"}}
    return {
        "format": "scmm-workflow", "version": 1,
        "name": WORKFLOW_TEMPLATES[template],
        "nodes": [{"id": key, "kind": kind, "x": x, "y": y,
                   "parameters": settings.get(kind, {}).copy()} for key, kind, x, y in nodes],
        "connections": [{"source": src, "target": dst, "port": port} for src, dst, port in wires],
    }


def _check_parameters(values, allowed):
    if not isinstance(values, dict) or values.keys() - set(allowed):
        raise ValueError("Unknown or invalid processing parameters.")
    for name, lower in (("max_zero_fraction", 0), ("feature_enrichment_min", -1)):
        if name in values and (type(values[name]) not in (int, float) or not lower <= values[name] <= 1):
            raise ValueError(f"{name} must be a number between {lower} and 1.")
    for name in ("file_workers", "compute_threads"):
        if name in values and (type(values[name]) is not int or not 0 <= values[name] < 2**53):
            raise ValueError(f"{name} must be 0 (auto), 1 (serial), or a positive integer limit.")
    if values.get("denoise_execution", "auto") not in ("auto", "separate", "inline"):
        raise ValueError("denoise_execution must be auto, separate or inline.")
    if values.get("reference_mode", "union") not in ("union", "intersection"):
        raise ValueError("reference_mode must be union or intersection.")
    if values.get("cell_region", "half_height") not in ("full", "half_height", "apex"):
        raise ValueError("cell_region must be full, half_height or apex.")
    if values.get("feature_aggregation", "max") not in ("max", "sum", "reference"):
        raise ValueError("feature_aggregation must be max, sum or reference.")
    if (profile := values.get("centroid_profile")) is not None and (
        not isinstance(profile, dict) or profile.keys() - CENTROID_PROFILE_DEFAULTS.keys()
    ):
        raise ValueError("Unknown or invalid Centroid reconstruction parameters.")


def _move_legacy_feature_snr(graph, settings):
    kinds = {node["id"]: node["kind"] for node in graph["nodes"]}
    for wire in graph["connections"]:
        src, dst = wire["source"], wire["target"]
        old = settings.get(dst, {})
        if wire["port"] == "peaks" and kinds.get(src) == "denoise" and kinds.get(dst) == "quantify" and "feature_snr" in old:
            settings.setdefault(src, {}).setdefault("feature_snr", old.pop("feature_snr"))


def _legacy_zero_filter(parameters, common):
    # Saved methods with only a zero-fraction gate should reproduce their original feature set.
    return ("max_zero_fraction" in parameters or "max_zero_fraction" in common) and (
        "feature_enrichment_min" not in parameters and "feature_enrichment_min" not in common)


def _reference_masses(value):
    from .workflows import parse_reference_mz

    return parse_reference_mz(" ".join(map(str, value)) if isinstance(value, (tuple, list)) else value)


def _split_legacy_reference(graph, node, masses):
    key = node["id"]
    used = {item["id"] for item in graph["nodes"]}

    def available_id(suffix):
        prefix = f"{key[:49]}_{suffix}"
        candidate, sequence = prefix, 1
        while candidate in used:
            candidate = f"{prefix}_{sequence}"
            sequence += 1
        used.add(candidate)
        return candidate

    merge = available_id("targets")
    # Leave room between the original reference and its destinations for the new node.
    for item in graph["nodes"]:
        if item["x"] > node["x"]:
            item["x"] += 186
    for wire in graph["connections"]:
        if wire["source"] == key:
            wire["source"] = merge
    graph["nodes"].append({"id": merge, "kind": "target_merge", "x": node["x"] + 186, "y": node["y"],
                           "parameters": {"logic_operation": "OR", "target_merge_ppm": 0.}})
    for i, mass in enumerate(masses, 1):
        source = key if i == 1 else available_id(f"ref{i}")
        if i > 1:
            bottom = max(item["y"] for item in graph["nodes"] if item["x"] == node["x"])
            graph["nodes"].append({"id": source, "kind": "reference_mz", "x": node["x"], "y": bottom + 88,
                                   "parameters": {"reference_mz": mass}})
        graph["connections"].append({"source": source, "target": merge, "port": f"mz_{i}"})


def _move_legacy_file_unions(graph):
    """Fold a dedicated one-input merge into its unbranched per-file spectrum node."""
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for wire in graph["connections"]:
        incoming[wire["target"]].append(wire["source"])
        outgoing[wire["source"]].append(wire["target"])
    nodes = {node["id"]: node for node in graph["nodes"]}
    bypass = {}
    for key, node in nodes.items():
        if node["kind"] != "merge_mz" or len(incoming[key]) != 1:
            continue
        pick = incoming[key][0]
        if nodes[pick]["kind"] != "pick_mz" or not incoming[pick] or len(outgoing[pick]) != 1:
            continue
        source = incoming[pick][0]
        if nodes[source]["kind"] != "sum_file_spectra" or len(outgoing[source]) != 1:
            continue
        params = nodes[source].setdefault("parameters", {})
        if "merge_file_candidates" in params:
            continue
        params["merge_file_candidates"] = True
        if "feature_merge_ppm" in node.get("parameters", {}):
            params["feature_merge_ppm"] = node["parameters"]["feature_merge_ppm"]
        bypass[key] = pick
    if bypass:
        graph["nodes"] = [node for key, node in nodes.items() if key not in bypass]
        graph["connections"] = [dict(wire, source=bypass.get(wire["source"], wire["source"]))
                                for wire in graph["connections"] if wire["target"] not in bypass]


def read_workflow(graph, *, reference_mz=None):
    """Validate the saved structure, allowing incomplete connections while editing."""
    if not isinstance(graph, dict) or graph.get("format") != "scmm-workflow" or graph.get("version") != 1:
        raise ValueError("Unsupported SCMeTA workflow file or version.")
    if not isinstance(graph.get("name"), str) or not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("connections"), list):
        raise ValueError("A workflow must include a name, nodes and connections.")
    graph = upgrade_pulse_settings(graph)
    catalog = node_types(graph)
    _check_parameters(graph.get("parameters", {}), COMMON_PARAMETERS)
    nodes = {}
    for node in graph["nodes"]:
        key, kind = node.get("id"), node.get("kind")
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", key) or key in nodes or kind not in catalog:
            raise ValueError("Invalid or duplicate workflow node.")
        if any(type(node.get(axis)) not in {int, float} or not isfinite(node[axis]) or node[axis] < 0 for axis in ("x", "y")):
            raise ValueError("Workflow nodes require valid canvas positions.")
        nodes[key] = node
        allowed = catalog[kind][3] + (("feature_snr",) if kind == "quantify" else ())
        if kind in HOOKS:
            allowed += ("algorithms",)
        params = node.get("parameters", {})
        if "." in kind:
            if params.keys() - set(allowed):
                raise ValueError(f"Unknown settings for {kind}.")
            continue
        _check_parameters(params, allowed)
        if "merge_file_candidates" in params and not isinstance(params["merge_file_candidates"], bool):
            raise ValueError("Invalid per-file candidate merge setting.")
        if "mass_expression" in params and not isinstance(params["mass_expression"], str):
            raise ValueError("The target m/z expression must be text.")
        if (files := params.get("files")) is not None and (
            not isinstance(files, list) or not all(isinstance(path, str) and path for path in files)
        ):
            raise ValueError("Frame file selection requires a list of file paths.")
    connected = set()
    for wire in graph["connections"]:
        src, dst, port = (wire.get(field) for field in ("source", "target", "port"))
        if src not in nodes or dst not in nodes:
            raise ValueError("A connection references a missing node.")
        source_kind, target_kind = nodes[src]["kind"], nodes[dst]["kind"]
        source_type = catalog[source_kind][1]
        expected = catalog[target_kind][2].get(port)
        if target_kind == "cells" and port == "eic" and source_type == "signal":
            expected = "signal"
        if target_kind in MASS_LIST_NODES and isinstance(port, str) and re.fullmatch(r"mz_[1-9][0-9]{0,5}", port):
            if target_kind != "merge_mz" or port != "mz_1":
                expected = "mz"
        if source_type != expected or (dst, port) in connected:
            raise ValueError(f"Invalid connection to {dst}.{port}.")
        connected.add((dst, port))
    inherited = graph.get("parameters", {}).get("reference_mz", reference_mz)
    refs = {}
    for node in nodes.values():
        if node["kind"] == "reference_mz":
            value = node.get("parameters", {}).get("reference_mz", inherited)
            if value is not None and value != [] and type(value) is not float:
                refs[node["id"]] = _reference_masses(value)
            elif type(value) is float and (not isfinite(value) or value <= 0):
                raise ValueError("Reference m/z must be positive and finite.")
    legacy_snr = any(node["kind"] == "quantify" and "feature_snr" in node.get("parameters", {}) for node in nodes.values())
    legacy_union = any(node["kind"] == "sum_file_spectra" and "merge_file_candidates" not in node.get("parameters", {})
                       for node in nodes.values()) and any(node["kind"] == "merge_mz" for node in nodes.values())
    legacy_filters = [key for key, node in nodes.items() if node["kind"] == "quantify"
                      and _legacy_zero_filter(node.get("parameters", {}), graph.get("parameters", {}))]
    if refs or legacy_snr or legacy_union or legacy_filters:
        graph = deepcopy(graph)
        if legacy_union:
            _move_legacy_file_unions(graph)
        settings = {node["id"]: node.setdefault("parameters", {}) for node in graph["nodes"]}
        _move_legacy_feature_snr(graph, settings)
        for key in legacy_filters:
            settings[key]["feature_enrichment_min"] = -1.
        for node in list(graph["nodes"]):
            if masses := refs.get(node["id"]):
                node["parameters"]["reference_mz"] = masses[0]
                if len(masses) > 1:
                    _split_legacy_reference(graph, node, masses)
    return graph


def execution_order(graph):
    graph = read_workflow(graph)
    catalog = node_types(graph)
    nodes = {node["id"]: node for node in graph["nodes"]}
    parents, children = defaultdict(dict), defaultdict(list)
    for wire in graph["connections"]:
        src, dst = wire["source"], wire["target"]
        parents[dst][wire["port"]] = src
        children[src].append(dst)
    counts = {key: len(parents[key]) for key in nodes}
    ready = deque(key for key, count in counts.items() if count == 0)
    ordered = []
    while ready:
        key = ready.popleft()
        ordered.append(key)
        for child in children[key]:
            counts[child] -= 1
            if counts[child] == 0:
                ready.append(child)
    if len(ordered) != len(nodes):
        raise ValueError("The processing workflow contains a cycle.")
    outputs = [key for key, node in nodes.items() if node["kind"] == "quantify"]
    if len(outputs) != 1:
        raise ValueError("Connect the workflow to one H5AD output node.")
    active = {outputs[0]}
    for key in reversed(ordered):
        if key in active:
            active.update(parents[key].values())
    plan = []
    for key in ordered:
        if key not in active:
            continue
        node = nodes[key]
        required = set(catalog[node["kind"]][2])
        if node["kind"] in {"sum_spectra", "sum_file_spectra"}:
            required.remove("cells")
        if node["kind"] == "merge_mz" and parents[key]:
            required.clear()
        if missing := required - parents[key].keys():
            ports = ", ".join(PORT_LABELS[catalog[node["kind"]][2][port]] for port in sorted(missing))
            raise ValueError(f"{catalog[node['kind']][0]}缺少输入：{ports}")
        minimum = {"target_merge": 2, "cell_logic": 2, "merge_mz": 1}.get(node["kind"])
        if minimum is not None and (len(parents[key]) < minimum or len(set(parents[key].values())) != len(parents[key])):
            label = NODE_TYPES[node["kind"]][0]
            raise ValueError(f"{label} requires at least {minimum} input(s) from distinct nodes.")
        if node["kind"] in MASS_LIST_NODES:
            parents[key] = dict(sorted(parents[key].items(), key=lambda item: _mass_port_number(item[0])))
        if node["kind"] == "target_merge" and (expression := node.get("parameters", {}).get("mass_expression")):
            parse_mass_expression(expression, parents[key])
        plan.append((node, parents[key]))
    return plan


def parameters_file(graph, common):
    catalog = node_types(graph)
    return {"format": "scmm-parameters", "version": 1, "parameters": common,
            "nodes": {node["id"]: {"kind": node["kind"], "parameters": node.get("parameters", {})}
                       for node in graph["nodes"] if catalog[node["kind"]][3]}}


def feature_eic_settings(graph):
    """Return the feature EIC and frame settings of the active extraction path."""
    plan = execution_order(graph)
    _, _, eic, _, frames = feature_path(plan)
    common = graph.get("parameters", {})
    effective = graph.get("effective_node_parameters", {})
    return tuple({**common, **node.get("parameters", {}), **effective.get(node["id"], {})}
                 for node in (eic, frames))


def _mass_port_number(port):
    return 1 if port == "mz" else int(port[3:])


def mass_port_label(port):
    number = _mass_port_number(port)
    return chr(64 + number) if number <= 26 else f"M{number}"


def parse_mass_expression(expression, ports):
    """Parse AND / OR / EXCEPT over stable input ports."""
    aliases = {mass_port_label(port): port for port in ports}
    tokens = deque(re.findall(r"[A-Z][A-Z0-9]*|[^\s]", expression.upper()))

    def operand():
        token = tokens.popleft() if tokens else ""
        if token == "(":
            value = parse_or()
            if not tokens or tokens.popleft() != ")":
                raise ValueError("Close every group in the target m/z expression.")
            return value
        if token not in aliases:
            raise ValueError(f"Unknown or disconnected target m/z input: {token or 'end of expression'}.")
        return aliases[token]

    def combine(operators, read):
        value = read()
        while tokens and tokens[0] in operators:
            operation = tokens.popleft()
            right = read()
            if operation in {"AND", "OR"} and isinstance(value, tuple) and value[0] == operation:
                value = (*value, right)
            else:
                value = (operation, value, right)
        return value

    def parse_and():
        return combine({"AND", "EXCEPT"}, operand)

    def parse_or():
        return combine({"OR"}, parse_and)

    try:
        tree = parse_or()
    except RecursionError as exc:
        raise ValueError("The target m/z expression has too many nested groups.") from exc
    if tokens or len(mass_expression_inputs(tree)) < 2:
        raise ValueError("Combine at least two connected inputs with AND, OR or EXCEPT.")
    return tree


def mass_expression_inputs(tree, *, included_only=False):
    if isinstance(tree, str):
        return {tree}
    operation, *operands = tree
    if included_only and operation == "EXCEPT":
        operands = operands[:1]
    return set().union(*(mass_expression_inputs(child, included_only=included_only) for child in operands))


def format_mass_expression(tree):
    if isinstance(tree, str):
        return mass_port_label(tree)
    operation, *operands = tree
    return "(" + f" {operation} ".join(map(format_mass_expression, operands)) + ")"


def reference_sources(graph, node_id):
    """Find explicitly connected references when the axis consists only of reference nodes."""
    incoming = defaultdict(dict)
    for wire in graph["connections"]:
        incoming[wire["target"]][wire["port"]] = wire["source"]
    nodes = {node["id"]: node for node in graph["nodes"]}

    def collect(key, seen):
        if key not in nodes or key in seen:
            return []
        node = nodes[key]
        if node["kind"] == "reference_mz":
            return [node]
        if node["kind"] not in MASS_LIST_NODES:
            return []
        inputs = incoming[key]
        ports = inputs
        if expression := node.get("parameters", {}).get("mass_expression"):
            try:
                ports = mass_expression_inputs(parse_mass_expression(expression, inputs), included_only=True)
            except ValueError:
                return []
        ports = sorted(ports, key=_mass_port_number)
        groups = [collect(inputs[port], seen | {key}) for port in ports]
        return [item for group in groups for item in group] if all(groups) else []

    source = incoming[node_id].get("eic")
    if source in nodes and node_types(graph)[nodes[source]["kind"]][1] == "signal":
        return [nodes[source]]
    return collect(incoming[source].get("mz"), set())


def resolve_node_settings(graph, defaults):
    """Fill node settings using current defaults and any values in older method files."""
    graph = deepcopy(read_workflow(graph))
    common = graph.pop("parameters", {})
    if "trim_half_height" in defaults:
        defaults = upgrade_pulse_settings({"parameters": defaults})["parameters"]
    inherited = {**NODE_DEFAULTS, **OVERLAP_DEFAULTS, **defaults, **common}
    catalog = node_types(graph)
    for node in graph["nodes"]:
        individual = node.get("parameters", {})
        if "." in node["kind"]:
            spec = available("node").get(node["kind"])
            node["parameters"] = {**(spec.defaults if spec else {}), **individual}
            continue
        settings = {name: inherited[name] for name in catalog[node["kind"]][3] if name in inherited}
        if node["kind"] == "cells" and reference_sources(graph, node["id"]) and "reference_mz" not in individual:
            settings.pop("reference_mz", None)
        node["parameters"] = {**settings, **individual}
        if node["kind"] == "reference_signal":
            params = node["parameters"]
            if params.get("reference_mz"):
                masses = _reference_masses(params["reference_mz"])
                if len(masses) != 1:
                    raise ValueError("每个参考信号节点可指定一个 m/z。")
                params["reference_mz"] = masses[0]
        if node["kind"] == "frames":
            node["parameters"]["centroid_profile"] = {
                **CENTROID_PROFILE_DEFAULTS, **(defaults.get("centroid_profile") or {}),
                **(common.get("centroid_profile") or {}), **(individual.get("centroid_profile") or {}),
            }
    return read_workflow(graph)


def _legacy_reference_pair(graph, reference):
    """Keep simultaneous multi-ion detection when importing an older parameter file."""
    settings = reference["parameters"]
    reference.update(id="reference_eic", kind="eic",
                     parameters={k: v for k, v in settings.items() if k in NODE_TYPES["eic"][3]})
    for edge in graph["connections"]:
        for endpoint in ("source", "target"):
            if edge[endpoint] == "reference":
                edge[endpoint] = "reference_eic"
    graph["nodes"].insert(graph["nodes"].index(reference), {
        "id": "reference", "kind": "reference_mz", "x": max(0, reference["x"] - 186),
        "y": reference["y"], "parameters": {},
    })
    graph["connections"].insert(1, {"source": "reference", "target": "reference_eic", "port": "mz"})


def apply_parameters(graph, profile):
    if not isinstance(profile, dict) or profile.get("format") != "scmm-parameters" or profile.get("version") != 1:
        raise ValueError("Unsupported SCMeTA parameter file or version.")
    profile = upgrade_pulse_settings(profile)
    common = profile.get("parameters", {})
    _check_parameters(common, COMMON_PARAMETERS)
    graph = deepcopy(graph)
    entries = profile.get("nodes", {})
    catalog = node_types(graph)
    reference = next((n for n in graph["nodes"] if n["id"] == "reference" and n["kind"] == "reference_signal"), None)
    if reference and entries.get("reference", {}).get("kind") == "reference_mz":
        settings = entries["reference"]["parameters"]
        masses = settings.get("reference_mz", common.get("reference_mz"))
        if masses and len(_reference_masses(masses)) > 1:
            _legacy_reference_pair(graph, reference)
        else:
            entries = entries.copy()
            entries["reference"] = {"kind": "reference_signal", "parameters": {
                **entries.pop("reference_eic", {}).get("parameters", {}), **settings, "signal_kind": "single_mz"}}
    explicit = {}
    skipped = set(entries)
    for node in graph["nodes"]:
        key, kind = node["id"], node["kind"]
        entry = entries.get(key, {})
        if entry.get("kind") == kind:
            allowed = catalog[kind][3] + (("feature_snr",) if kind == "quantify" else ())
            if kind in HOOKS:
                allowed += ("algorithms",)
            _check_parameters(entry["parameters"], allowed)
            explicit[key] = entry["parameters"].copy()
            skipped.discard(key)
    # Older union presets stored their tolerance on the removed mass_union node.
    if ("mass_union" in skipped and entries["mass_union"].get("kind") == "merge_mz"
            and entries.get("spectrum", {}).get("kind") == "sum_file_spectra" and "spectrum" in explicit
            and "merge_file_candidates" not in explicit["spectrum"]):
        explicit["spectrum"]["merge_file_candidates"] = True
        old = entries["mass_union"].get("parameters", {})
        if "feature_merge_ppm" in old:
            explicit["spectrum"]["feature_merge_ppm"] = old["feature_merge_ppm"]
        skipped.remove("mass_union")
    _move_legacy_feature_snr(graph, explicit)
    changed = []
    for node in graph["nodes"]:
        key, kind = node["id"], node["kind"]
        current = node.get("parameters", {})
        overrides = explicit.get(key, {})
        inherited = {name: common[name] for name in catalog[kind][3] if name in common and "." not in kind}
        if kind == "quantify" and _legacy_zero_filter(overrides, inherited):
            inherited["feature_enrichment_min"] = -1.
        if kind == "cells" and reference_sources(graph, key) and "reference_mz" not in overrides:
            inherited.pop("reference_mz", None)
        values = {**current, **inherited, **overrides}
        if values != current:
            changed.append(key)
        node["parameters"] = values
    return read_workflow(graph), dict(common), changed, sorted(skipped)


def config_json(document):
    if document.get("format") == "scmm-workflow":
        from .workflow.registry import describe
        document = describe(document)
    return json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
