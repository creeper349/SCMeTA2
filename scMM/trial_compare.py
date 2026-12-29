"""Parameter sweeps on an isolated processing workflow."""

import re
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from .processing_graph import execution_order
from .trial_metrics import (
    detections,
    evaluate,
    feature_mask,
    filter_nodes,
    match_ions,
    sweep,
    thresholds,
)

FAST = ("snr", "max_zero", "min_score")
PARAMETERS = {
    "min_score": ("S 下限", -1.0, 1.0, "0:0.2:0.005"),
    "snr": ("Feature SNR", 0.0, 1000.0, "2:8:1"),
    "max_zero": ("最大零值比例", 0.0, 1.0, "0.95, 0.98, 0.99, 0.995, 0.9985, 0.9999"),
    "cell_threshold": ("细胞与基线比值", 0.0, 100000.0, "3, 5, 7, 10"),
    "reference_snr_threshold": ("参考信号最低 SNR", 0.0, 1000.0, "2, 3, 4, 5"),
    "multiplier": ("仪器噪声倍数", 1.0e-6, np.inf, "3, 5, 7"),
    "quantile": ("非零信号分位数", 0.0, 1.0, "0.1, 0.25, 0.5"),
    "height": ("最低脉冲强度", 0.0, np.inf, "0, 1000, 5000"),
    "ppm_tol": ("EIC 匹配容差 (ppm)", 0.01, 1000.0, "5, 10, 15"),
    "ms_peak_snr_threshold": ("总谱峰 SNR", 0.0, 1000.0, "5, 10, 15"),
}
NODE_KINDS = {
    "cells": ("cell_threshold", "reference_snr_threshold", "multiplier", "quantile", "height"),
    "pick_mz": ("ms_peak_snr_threshold",),
    "eic": ("ppm_tol",),
    "reference_signal": ("ppm_tol",),
}
HEIGHT = {"multiplier": "noise", "quantile": "quantile", "height": "manual"}


def grid_values(text, lo, hi):
    """Parse lists and inclusive start:stop:step ranges without floating-point endpoint drift."""
    from .i18n import tr

    values = []
    for part in re.split(r"[,;，；、\s]+", text.strip()):
        if not part:
            continue
        if ":" in part:
            start, end, step = map(float, part.split(":"))
            if not (step > 0 and np.isfinite(step) and 0 <= (end - start) / step < 1000):
                raise ValueError(tr("请使用起点:终点:正步长，每个范围至多 1000 个值。"))
            n = int(np.floor((end - start) / step + 1e-10)) + 1
            values.extend(round(start + i * step, 12) for i in range(n))
        else:
            values.append(float(part))
    if not values or any(not np.isfinite(v) or not lo <= v <= hi for v in values):
        raise ValueError(tr("阈值超出范围。"))
    return list(dict.fromkeys(values))


def _snr_limit(snr, intensity, confirmed_hits, max_zero):
    """Keep enough valid events for the zero filter and one confirmed positive event."""
    valid = np.isfinite(snr)
    n = int(valid.sum())
    allowed = int(np.floor(max_zero * n))
    if allowed < n and (allowed + 1) / n <= max_zero:
        allowed += 1
    limit = np.max(snr[confirmed_hits])
    k = n - allowed
    if k:
        values = snr[valid & (intensity != 0)]
        limit = min(limit, np.partition(values, -k)[-k])
    return limit


def control_limits(files, ions, ppm, settings):
    """First loss of a currently detected control when tightening one filter at a time."""
    snr_min, max_zero, min_score = settings
    limits = {k: {} for k in FAST}
    for path, record in files.items():
        matched = match_ions(record, ions, ppm)
        matched = matched[matched.status.eq("matched")]
        if matched.empty:
            continue
        columns = matched.column.to_numpy(int)
        confirmed = np.asarray(record["confirmed"], dtype=bool)
        data = {k: record[k][np.ix_(confirmed, columns)] for k in ("snr", "intensity")}
        data["algorithms"] = record.get("algorithms", {})
        hits, _, zeros = detections(data, snr_min)
        scores = record["score"][columns]
        called = feature_mask(scores, zeros, max_zero, min_score) & hits.any(axis=0)
        for i in np.flatnonzero(called):
            group = (path, matched.role.iloc[i])
            limit = _snr_limit(data["snr"][:, i], data["intensity"][:, i], hits[:, i], max_zero)
            for key, value in (("snr", limit), ("min_score", scores[i]), ("max_zero", zeros[i])):
                _, lo, hi, _ = PARAMETERS[key]
                if key == "max_zero":
                    if value > lo:
                        limits[key][group] = max(limits[key].get(group, lo), float(value))
                elif value < hi:
                    limits[key][group] = min(limits[key].get(group, hi), float(value))
    return limits


def scan_default(field, limits, dimensions=1):
    """Keep local resolution and extend the comparison beyond control plateaus."""
    default = PARAMETERS[field][3]
    if dimensions == 3:
        if not limits:
            return dict(snr="5, 7", max_zero="0.9985, 0.9999", min_score="0.05, 0.15")[field]
        _, lo, hi, _ = PARAMETERS[field]
        grid = sorted(grid_values(scan_default(field, limits), lo, hi))
        if field == "max_zero":
            stricter = max(v for v in grid if v < min(limits.values()))
            return f"{stricter:g}, 0.9985"
        lower = next(v for v in grid if v > min(limits.values()))
        upper = next(v for v in grid if v > max(limits.values()))
        return f"{lower:g}, {upper:g}" if lower != upper else f"{grid[0]:g}, {upper:g}"
    if field == "min_score" and dimensions == 2:
        default = "0:0.2:0.025"
    if not limits:
        return default
    edge = max(limits.values())
    if field == "min_score" and edge >= 0.2:
        if dimensions == 2:
            return "0:0.9:0.1, 0.95, 0.99, 0.999, 1"
        return "0:0.2:0.005, 0.225:0.95:0.025, 0.96:0.99:0.01, 0.995, 0.999, 1"
    if field == "snr" and edge >= 8:
        extra = [10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 750, 1000]
        stop = np.searchsorted(extra, min(2 * edge, 1000))
        return default + ", " + ", ".join(map(str, extra[: stop + 1]))
    if field == "max_zero":
        default = "0.95, 0.98, 0.99, 0.995, 0.996, 0.997, 0.9985, 0.9999"
        if min(limits.values()) <= 0.95:
            default = "0:0.9:0.1, " + default
    return default


def scan_nodes(graph):
    from .processing_graph import node_types

    catalog = node_types(graph)
    choices = {}
    aggregate = set()
    for node, inputs in execution_order(graph):
        params = node["parameters"]
        if catalog[node["kind"]][1] == "signal" and (
            node["kind"] != "reference_signal" or params.get("signal_kind", "single_mz") != "single_mz"
            or params.get("algorithms", {}).get("reference_signal")
        ):
            aggregate.add(node["id"])
            continue
        for name in NODE_KINDS.get(node["kind"], ()):
            if name == "multiplier" and inputs["eic"] in aggregate:
                continue
            choices.setdefault(name, []).append(node["id"])
    return choices


def current_value(graph, field, node_id=None):
    if field in FAST:
        return thresholds(graph)[FAST.index(field)]
    params = next(n["parameters"] for n in graph["nodes"] if n["id"] == node_id)
    if field in HEIGHT:
        settings = params.get("reference_height") or {}
        return settings.get(field) if settings.get("mode") == HEIGHT[field] else None
    if field == "reference_snr_threshold" and params.get(field) is None:
        return thresholds(graph)[0]
    return params.get(field)


def method_for_row(graph, row, field=None, node_id=None, *, linked=False):
    changed = deepcopy(graph)
    source_snr, _, _ = thresholds(changed)
    if row.snr != source_snr and not linked:
        for node in changed["nodes"]:
            if node["kind"] == "cells" and node["parameters"].get("reference_snr_threshold") is None:
                node["parameters"]["reference_snr_threshold"] = float(source_snr)
    denoise, out = filter_nodes(changed)
    denoise["parameters"]["feature_snr"] = float(row.snr)
    out["parameters"].update(
        max_zero_fraction=float(row.max_zero), feature_enrichment_min=float(row.min_score)
    )
    if node_id:
        params = next(n["parameters"] for n in changed["nodes"] if n["id"] == node_id)
        if field in HEIGHT:
            params["reference_height"] = {"mode": HEIGHT[field], field: float(row[field])}
        else:
            params[field] = float(row[field])
    return changed


def rerun(snapshot, graph, progress, previous=None):
    from .file.trial import run_trial
    from .workflows import ProcessingConfig

    config = ProcessingConfig(
        list(snapshot["paths"]),
        "",
        [],
        backend="native",
        file_ranges=snapshot["ranges"],
        parallel_workers=1,
    )
    assets = {k: content for k, (_, content) in snapshot["assets"].items()}
    result = run_trial(config, graph, assets, previous=previous, progress_callback=progress)
    if previous:
        for path, record in result["files"].items():
            sign = previous["files"].get(path, {}).get("polarity")
            if sign:
                record["polarity"] = sign
    return result


def summary_rows(files, graph, ions, ppm, marks, sparse_limit):
    settings = thresholds(graph)
    for path, record in files.items():
        if "intensity" not in record:
            continue
        ev = evaluate(
            record, ions, ppm, settings, marks.get(path), sparse_limit=sparse_limit, include_hist=True
        )
        yield {"file": path, **ev["summary"]}


def compare(snapshot, original, ions, ppm, marks, sparse_limit, values, field, node_id, linked, progress):
    """Retain summaries only. Reuse unchanged graph nodes when an upstream parameter changes."""
    graph = snapshot["graph"]
    if not (node_id or linked):
        result = sweep(
            original["files"],
            ions,
            ppm,
            *(values[k] for k in FAST),
            marks=marks,
            sparse_limit=sparse_limit,
            progress=progress,
            by_file=True,
            include_hist=True,
        )
        result["setting"] = result.groupby(list(FAST), sort=False).ngroup() + 1
        return result, []
    rows, skipped = [], []
    for i, value in enumerate(values[field]):
        params = dict(zip(FAST, thresholds(graph)))
        params[field] = value
        modified = method_for_row(graph, pd.Series(params), field, node_id, linked=linked)

        def update(fraction, message, i=i, value=value):
            progress((i + fraction) / len(values[field]), f"{field} = {value:g} · {message}")

        result = rerun(snapshot, modified, update, previous=original)
        results = list(summary_rows(result["files"], modified, ions, ppm, marks, sparse_limit))
        if not results or set(r["file"] for r in results) != set(original["files"]):
            skipped.append(f"{field} = {value:g} · " + (result["warning"] or "Incomplete result"))
        else:
            for summary in results:
                rows.append(dict(setting=i + 1, **params, **summary))
        del result
    return pd.DataFrame(rows), skipped


def independent_inputs(paths, training):
    """Only allow samples outside the tuning set, including when paths are aliases."""
    used = {Path(p).resolve() for p in training}
    selected = list(dict.fromkeys(Path(p).resolve() for p in paths))
    overlap = used.intersection(selected)
    if overlap:
        from .i18n import tr

        raise ValueError(
            tr("验证文件已参与调参。请选择独立文件。") + " " + ", ".join(p.name for p in overlap)
        )
    return list(map(str, selected))


def validate(snapshot, graph, paths, ions, ppm, marks, sparse_limit, progress):
    """Run each held-out file separately. Neither training nor other validation files define its mass axis."""
    from .i18n import tr

    paths = independent_inputs(paths, snapshot["paths"])
    rows, skipped = [], []
    for i, path in enumerate(paths):

        def update(fraction, message, i=i, path=path):
            progress((i + fraction) / len(paths), f"{Path(path).name} · {message}")

        test = dict(snapshot, paths=[path], ranges={})
        result = rerun(test, graph, update)
        summaries = list(summary_rows(result["files"], graph, ions, ppm, marks, sparse_limit))
        if summaries:
            rows.extend(summaries)
        else:
            skipped.append(Path(path).name + " · " + (result["warning"] or tr("未得到可定量结果。")))
        del result
    return pd.DataFrame(rows), skipped


def control_changes(a, b):
    """Match controls by the selected library row even when the candidate axes differ."""
    cols = ["status", "outcome", "observed", "S", "zero_fraction", "confirmed_hits"]
    left, right = a["ions"].reset_index(drop=True), b["ions"].reset_index(drop=True)
    table = left[["role", "name", "target"]].copy()
    for label, frame in (("A", left), ("B", right)):
        table[label] = frame.status.eq("matched") & frame.outcome.eq("detected")
        for col in cols:
            table[label + "_" + col] = frame[col]
    return table
