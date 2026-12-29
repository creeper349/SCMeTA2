"""Topological workflow dispatch. Numerical work stays in the acquisition kernels."""
from collections import Counter
from dataclasses import dataclass
import os

import numpy as np
import pyopenms as oms

from ..file.compute import prefer_inline
from ..file.graph_processing import (
    FrameSource, MassAxis, Spectrum, Traces, Windows, _candidate_union, _frame_source,
    _merge_candidate_axes, _merge_mass_axes, _merge_mass_expression, _preview, _reference_values,
)
from ..file.trim import ranges_for_file
from ..processing_graph import NODE_DEFAULTS, feature_path, node_types
from .algorithms import use_centroid_table
from .reference import extract_reference
from .registry import lookup


@dataclass(frozen=True)
class NodeContext:
    node_id: str
    progress: object
    trial: bool
    files: tuple


def _plugin_node(spec, ctx, inputs, params):
    expected = {"frames": FrameSource, "spectrum": Spectrum, "mz": MassAxis, "eic": Traces,
                "signal": Traces, "cells": Windows, "peaks": tuple}[spec.output]

    def run(values):
        value = spec.run(ctx, values, params)
        items = value.values() if isinstance(value, dict) else [value]
        if not all(isinstance(item, expected) for item in items):
            raise TypeError(f"{spec.id}: expected {spec.output} ({expected.__name__})")
        return value

    # A per-file spectrum/axis must keep its source key until the merge step.
    groups = [v for v in inputs.values() if isinstance(v, dict)]
    if groups and spec.output in {"spectrum", "mz"}:
        if any(group.keys() != groups[0].keys() for group in groups[1:]):
            raise ValueError(f"{spec.id}: file selections differ between inputs.")
        return {path: run({k: v[path] if isinstance(v, dict) else v for k, v in inputs.items()})
                for path in groups[0]}
    return run(inputs)


def execute_plan(plan, context, files, common, *, batch, report):
    outputs, previews, effective = {}, {}, {}
    summed, picked = [], {}
    consumers = Counter(parent for _, wires in plan for parent in wires.values())
    logic_consumers = Counter(parent for node, wires in plan if node["kind"] == "cell_logic" for parent in wires.values())
    catalog = node_types()
    origins = {}
    output_node = plan[-1][0]
    max_zero_fraction = output_node.get("parameters", {}).get("max_zero_fraction", common["max_zero_fraction"])
    denoise_node, denoise_inputs, feature_node, feature_eic, feature_frames = feature_path(plan)
    denoise_params = {**NODE_DEFAULTS, **common, **denoise_node.get("parameters", {})}
    denoise_params["feature_enrichment_min"] = output_node.get("parameters", {}).get(
        "feature_enrichment_min", common["feature_enrichment_min"])
    denoise_workers = denoise_params["file_workers"]
    feature_snr = denoise_params["feature_snr"]
    pipeline_enabled = os.getenv("SCMM_V12", "1").lower() not in {"0", "false", "off"}

    def frame_source(node):
        individual = node.get("parameters", {})
        params = {**NODE_DEFAULTS, **common, **individual}
        params["centroid_profile"] = {**(common.get("centroid_profile") or {}),
                                      **(individual.get("centroid_profile") or {})}
        try:
            source = _frame_source(files, params, batch=batch)
            if context.trial:
                source.eic_padding = context.padding
            return source
        except Exception as error:
            if hasattr(error, "add_note"):
                error.add_note(f"有效质谱帧 ({node['id']}) · 检查文件选择、质量范围与重建参数")
            raise

    output_source = frame_source(feature_frames)
    feature_params = {**NODE_DEFAULTS, **common, **feature_node.get("parameters", {})}
    prefetch = (context.save_preview and use_centroid_table(feature_params) and not feature_params["overlap_deconvolution"])
    if prefetch and feature_params["compute_threads"] != 1:
        context.tic_source = output_source
    want_inline = prefer_inline(denoise_params, feature_params)
    pipeline_enabled = (pipeline_enabled and not context.trial and (denoise_workers != 1 or want_inline)
                        and denoise_inputs["eic"] == feature_node["id"] and consumers[denoise_inputs["eic"]] == 1)
    if context.trial:
        plan = context.active_plan

    def run_frames():
        value = output_source if node is feature_frames else frame_source(node)
        params["files"] = [str(path) for path in value.files]
        params["centroid_profile"] = value.centroid_profile
        step(1., f"{len(value.files)} 个文件 · m/z {value.bounds[0]:g}–{value.bounds[1]:g} · R={value.resolution:g}"
             f" · {'MS1' if value.exclude_ms2 else 'MS1 + MS2'} · lockmass={'on' if value.lockmass else 'off'}"
             f" · pyOpenMS {oms.__version__}")
        return value

    def run_reference_mz():
        references = _reference_values(params["reference_mz"], (0, np.inf))
        if len(references) != 1:
            raise ValueError("A reference m/z node requires exactly one mass.")
        return MassAxis(np.unique(references), "reference", reference_mz=references.tolist())

    def run_sum_spectra():
        return context.summed_spectrum(inputs["frames"], inputs.get("cells"), params, step,
                                       per_file=kind == "sum_file_spectra")

    def run_import_spectrum():
        return context.import_axis(key, kind == "import_spectrum", output_source)

    def run_pick_mz():
        if prefetch and feature_params["file_workers"] != 1 and feature_eic["mz"] == key:
            if context.tic_source is not None:
                path = output_source.files[0]
                selection = ranges_for_file(path, context.config.file_ranges, rt_range=context.config.rt_range,
                                            frame_range=context.config.frame_range)
                context.workers.prefetch_tic(path, not output_source.exclude_ms2, selection)
            if (pipeline_enabled and not want_inline and plan[i + 1][0] is feature_node
                    and not isinstance(inputs["spectrum"], dict)
                    and context.workers.limit(feature_params["file_workers"], output_source.files) > 1):
                context.workers.prepare_quantification(denoise_workers, output_source.files)
        value = context.pick_masses(inputs["spectrum"], params)
        step(.99, f"计算线程上限 {context.thread_counts[key]}")
        count = sum(len(axis.mz) for axis in value.values()) if isinstance(value, dict) else len(value.mz)
        origin = origins.get(wires["spectrum"], {})
        message = f"{count} 个候选 m/z · SNR ≥ {params['ms_peak_snr_threshold']}"
        if origin.get("merge_file_candidates"):
            ppm = origin["feature_merge_ppm"]
            value = _candidate_union(value.values(), ppm, value)
            message += f" · 合并后 {len(value.mz)} 个 m/z（{ppm:g} ppm）"
        step(1., message)
        return value

    def run_merge_mz():
        return _merge_candidate_axes(list(inputs.values()), params["feature_merge_ppm"])

    def run_target_merge():
        if expression := params["mass_expression"]:
            value, excluded = _merge_mass_expression(inputs, expression, params["target_merge_ppm"], files)
            kept = sum(len(axis.mz) for axis in value.values()) if isinstance(value, dict) else len(value.mz)
            step(1., f"{kept} m/z, {excluded} excluded")
        else:
            value = _merge_mass_axes(list(inputs.values()), params["logic_operation"], params["target_merge_ppm"])
        return value

    def run_eic():
        final_eic = node is feature_node
        pipeline = None
        if (pipeline_enabled and final_eic and plan[i + 1][0] is denoise_node
                and denoise_inputs["cells"] in outputs):
            pipeline = (outputs[denoise_inputs["cells"]], denoise_params, max_zero_fraction)
        return context.eic(inputs["frames"], inputs["mz"], key, params, step,
                           collect_tic=final_eic, denoise_workers=denoise_workers if final_eic else 1,
                           pipeline=pipeline)

    def run_cells():
        if params["reference_snr_threshold"] is None:
            params["reference_snr_threshold"] = feature_snr
        params["cell_region"] = params.get("cell_region") or (
            "half_height" if params.get("trim_half_height", True) else "full")
        axis = inputs["eic"].axis
        if isinstance(axis, MassAxis) and axis.reference_mz is not None:
            params["reference_mz"] = axis.reference_mz
        return context.cells(inputs["eic"], params, step, allow_unobserved=consumers[key] == logic_consumers[key])

    def run_cell_logic():
        return context.combine_windows(inputs, wires, params["logic_operation"], step)

    def run_denoise():
        params["feature_enrichment_min"] = denoise_params["feature_enrichment_min"]
        return context.denoise(inputs["eic"], inputs["cells"], params, step, max_zero_fraction=max_zero_fraction)

    def run_quantify():
        return context.make_result(inputs["peaks"], params, feature_snr=feature_snr,
                                   feature_aggregation=denoise_params["feature_aggregation"], batch=batch, report=step)

    def run_signal():
        return extract_reference(context, inputs["frames"], key, params, step)

    handlers = {
        "reference_signal": run_signal,
        "frames": run_frames,
        "reference_mz": run_reference_mz,
        "sum_spectra": run_sum_spectra,
        "sum_file_spectra": run_sum_spectra,
        "import_spectrum": run_import_spectrum,
        "import_mz": run_import_spectrum,
        "pick_mz": run_pick_mz,
        "merge_mz": run_merge_mz,
        "target_merge": run_target_merge,
        "eic": run_eic,
        "cells": run_cells,
        "cell_logic": run_cell_logic,
        "denoise": run_denoise,
        "quantify": run_quantify,
    }

    for i, (node, wires) in enumerate(plan):
        key, kind = node["id"], node["kind"]
        spec = lookup("node", kind) if "." in kind else None
        context.active_path = None
        context.node_id = key
        label = {"reference_eic": "参考离子 EIC", "features": "特征 EIC"}.get(key, catalog[kind][0])
        last_percent, last_message = -1, ""

        def step(fraction, message=""):
            nonlocal last_percent, last_message
            percent = min(100, int(fraction * 100))
            if percent < last_percent or (percent == last_percent and (not message or message == last_message)):
                return
            last_percent, last_message = percent, message
            report((i + float(fraction)) / len(plan), f"[workflow:{key}] {label}: {percent}/100"
                   + (f" · {message}" if message else ""))

        step(0.)
        params = {**NODE_DEFAULTS, **common, **node.get("parameters", {})}
        inputs = {port: outputs[parent] for port, parent in wires.items()}
        try:
            if context.trial and key in context.reuse:
                value, params = context.reuse[key]
                step(1., "复用试算结果")
            elif spec:
                params = spec.settings(node.get("parameters", {}))
                ctx = NodeContext(key, step, context.trial, tuple(files))
                value = _plugin_node(spec, ctx, inputs, params)
            else:
                value = handlers[kind]()
        except Exception as error:
            if hasattr(error, "add_note"):
                error.add_note(f"节点 {label} ({key}) · {i + 1}/{len(plan)} · {last_percent}%")
                if context.active_path is not None:
                    error.add_note(f"文件 {context.active_path}")
            raise
        effective[key] = {name: params[name] for name in catalog[kind][3]}
        if not spec and params.get("algorithms"):
            effective[key]["algorithms"] = params["algorithms"]
        if kind == "sum_file_spectra":
            origins[key] = effective[key]
        elif spec and spec.output == "spectrum":
            origins[key] = next((origins[parent] for parent in wires.values() if parent in origins), {})
        outputs[key] = value
        if context.trial:
            context.capture(node, wires, value, params)
        elif context.save_preview:
            if kind in {"sum_spectra", "sum_file_spectra"}:
                windows = inputs.get("cells")
                summed.append((key, inputs["frames"], windows.reference_mz if windows is not None else (), value))
            elif kind == "pick_mz":
                local = value if isinstance(value, dict) else value.local_axes
                for axis in (local.values() if local else [value]):
                    picked.setdefault(id(axis.spectrum), []).append(axis.mz)
            if preview := (spec.preview(value) if spec and callable(spec.preview) else _preview(value)):
                previews[key] = preview
        for parent in wires.values():
            consumers[parent] -= 1
            if not consumers[parent]:
                outputs.pop(parent)
        step(1.)
    if not context.trial:
        context.retain_spectra(value, summed, picked)
    return value, previews, effective
