"""Evaluate trial settings on the unfiltered per-file candidate axis."""

import json
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .processing_graph import execution_order, feature_path


@lru_cache(maxsize=1)
def ion_library():
    path = Path(__file__).with_name("config") / "optimization_ions.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))


def filter_nodes(graph):
    plan = execution_order(graph)
    return feature_path(plan)[0], plan[-1][0]


def thresholds(graph):
    denoise, output = filter_nodes(graph)
    common = graph.get("parameters", {})
    opts = {**common, **output["parameters"]}
    return (
        denoise["parameters"].get("feature_snr", common.get("feature_snr", 3.0)),
        opts.get("max_zero_fraction", 0.995),
        opts.get("feature_enrichment_min", 0.1),
    )


def uses_feature_snr(graph):
    return any(
        node["kind"] == "cells" and node["parameters"].get("reference_snr_threshold") is None
        for node, _ in execution_order(graph)
    )


def match_ions(record, ions, ppm):
    """Match controls before feature filtering. Count each measured peak once."""
    mz = np.asarray(record["mz"], dtype=float)
    refs = np.asarray(record.get("ref_mz", []), dtype=float)
    refs = refs[np.isfinite(refs)]
    lower, upper = record.get("mz_range", (0.0, np.inf))
    polarity = record.get("polarity")
    rows = []
    for ion in ions:
        if not ion.get("enabled", True):
            continue
        target = float(ion["mz"])
        status, idx, error = "absent", -1, np.nan
        if polarity in ("+", "-") and ion.get("polarity", polarity) != polarity:
            status = "polarity"
        elif not lower <= target <= upper:
            status = "outside"
        elif mz.size:
            i = int(np.argmin(abs(mz - target)))
            delta = (mz[i] - target) * 1e6 / target
            if abs(delta) <= ppm:
                idx, error, status = i, delta, "matched"
                if np.any(
                    (abs(target - refs) <= refs * ppm * 1e-6) | (abs(mz[i] - refs) <= refs * ppm * 1e-6)
                ):
                    status = "reference"
                elif "eic" in record and not np.any(record["eic"][:, i] > 0):
                    status = "no_signal"
        if status == "absent" and np.any(abs(target - refs) <= refs * ppm * 1e-6):
            status = "reference"
        rows.append(
            dict(
                role=ion["role"],
                name=ion["name"],
                evidence=ion.get("evidence", "candidate"),
                target=target,
                column=idx,
                observed=mz[idx] if idx >= 0 else np.nan,
                ppm=error,
                status=status,
            )
        )
    result = pd.DataFrame(rows, columns=["role", "name", "evidence", "target", "column", "observed", "ppm", "status"])
    for _, group in result[result.column >= 0].groupby("column"):
        if (group.status == "reference").any():
            result.loc[group.index, "status"] = "reference"
        elif group.role.nunique() > 1:
            result.loc[group.index, "status"] = "ambiguous"
        elif len(group) > 1:
            closest = group.ppm.abs().idxmin()
            result.loc[group.index.drop(closest), "status"] = "duplicate"
    absent = result[result.status.eq("absent")]
    for _, group in absent[absent.target.duplicated(keep=False)].groupby("target"):
        if group.role.nunique() > 1:
            result.loc[group.index, "status"] = "ambiguous"
        else:
            result.loc[group.index[1:], "status"] = "duplicate"
    return result


def control_signal(record, matches):
    """Review raw, pre-denoising EICs independently of the feature selection thresholds."""
    selected = matches.loc[matches.status.eq("matched"), "column"]
    if selected.empty or "eic" not in record:
        return pd.DataFrame(index=selected.index)
    frames = np.asarray(record["frames"])
    ranges = np.asarray(record["ranges"]).reshape(-1, 2)

    def covered(intervals):
        started = np.searchsorted(np.sort(intervals[:, 0]), frames, side="right")
        ended = np.searchsorted(np.sort(intervals[:, 1]), frames, side="left")
        return started > ended

    inside = covered(ranges[np.asarray(record["confirmed"], dtype=bool)])
    outside = ~(covered(ranges) | np.asarray(record.get("noise_exclusion_mask", False), dtype=bool))
    eic = record["eic"][:, selected.to_numpy(int)]
    finite = np.isfinite(eic)
    positive = finite & (eic > 0)

    def average(data, mask):
        n = finite[mask].sum(axis=0)
        total = np.sum(data[mask], axis=0, where=finite[mask], dtype=float)
        return np.divide(total, n, out=np.full(n.shape, np.nan), where=n > 0)

    pulse, background = average(positive, inside), average(positive, outside)
    off_mean = average(eic, outside)
    fold = np.divide(average(eic, inside), off_mean, out=np.full_like(off_mean, np.nan), where=off_mean > 0)
    first = np.arange(len(frames)) < len(frames) // 2
    enriched = (pulse >= 0.05) & (pulse >= 3 * background)
    for half in (first, ~first):
        enriched &= average(positive, inside & half) > average(positive, outside & half)
    return pd.DataFrame(dict(pulse_rate=pulse, outside_rate=background, pulse_fold=fold, pulse_enriched=enriched),
                        index=selected.index)


def event_controls(record, marks):
    """Trusted/weak event IDs are raw frame numbers. Background intervals are inclusive."""
    frames = np.asarray(record["frames"])
    peaks = np.asarray(record["cell_frames"])
    confirmed = np.asarray(record["confirmed"], dtype=bool)
    bounds = np.asarray(record["ranges"]).reshape(-1, 2)
    rows, used = {}, set()
    for name in ("trusted", "weak"):
        targets = np.intersect1d(frames, marks.get(name, []))
        found = 0
        for frame in targets:
            for j in np.flatnonzero(confirmed & (bounds[:, 0] <= frame) & (bounds[:, 1] >= frame)):
                if j not in used:
                    found += 1
                    used.add(j)
                    break
        rows[name] = found
        rows[name + "_total"] = len(targets)
    mask = np.zeros(len(frames), bool)
    for start, stop in marks.get("background", []):
        mask |= (frames >= start) & (frames <= stop)
    rows["blank_events"] = int(np.isin(peaks[confirmed], frames[mask]).sum())
    rows["blank_frames"] = int(mask.sum())
    return rows


def detections(record, snr_min):
    from .util.peak import zero_fraction
    from .workflow.algorithms import detection_mask

    snr = record["snr"]
    passed = detection_mask(record["intensity"], snr, snr_min, record)
    valid = np.isfinite(snr)
    zeros = zero_fraction(passed & (record["intensity"] != 0), None if valid.all() else valid,
                          record.get("confirmed"))
    hits = passed & (record["intensity"] > 0)
    return hits, hits.sum(axis=0), zeros


def feature_mask(score, zeros, max_zero, min_score):
    keep = zeros <= max_zero
    if min_score > -1:
        keep &= score >= min_score
    return keep


def control_columns(matches, role):
    return matches.loc[matches.status.eq("matched") & matches.role.eq(role), "column"].to_numpy(dtype=int)


def _controls(matches):
    eligible = matches[matches.status.isin(("matched", "absent", "no_signal"))]
    verified = eligible[(eligible.role == "cell") & (eligible.evidence == "confirmed")]
    denominators = dict(
        bg_eligible=int((eligible.role == "background").sum()),
        cell_eligible=int((eligible.role == "cell").sum()),
        confirmed_total=len(verified),
    )
    return (
        control_columns(matches, "background"),
        control_columns(matches, "cell"),
        control_columns(verified, "cell"),
        denominators,
    )


def _quartiles(hist):
    """Linear sample quantiles from integer counts, without expanding pooled histograms."""
    cumulative = np.cumsum(hist)
    if not len(cumulative) or not cumulative[-1]:
        return np.full(3, np.nan)
    ranks = (cumulative[-1] - 1) * np.array([.25, .50, .75])
    lower = np.searchsorted(cumulative, np.floor(ranks), side="right")
    upper = np.searchsorted(cumulative, np.ceil(ranks), side="right")
    return lower + (upper - lower) * (ranks % 1)


def _summary(counts, n, keep, controls, sparse_limit, include_hist):
    bg, targets, verified, denominators = controls
    called = keep & (n > 0)
    hist = np.bincount(counts, minlength=1)
    q1, median, q3 = _quartiles(hist)
    result = dict(
        cells=len(counts),
        features=int(keep.sum()),
        empty=int((counts == 0).sum()),
        sparse=int((counts <= sparse_limit).sum()),
        Q1=q1, median=median, Q3=q3,
        bg_hits=int(called[bg].sum()),
        bg_total=len(bg),
        cell_hits=int(called[targets].sum()),
        cell_total=len(targets),
        confirmed_hits=int(called[verified].sum()),
        unlabelled=int(keep.sum() - keep[bg].sum() - keep[targets].sum()),
        **denominators,
    )
    if include_hist:
        result["_count_hist"] = tuple(hist.tolist())
    return result


_RATES = {
    "bg_rate": ("bg_hits", "bg_total"),
    "cell_rate": ("cell_hits", "cell_total"),
    "ctrl_fdp": ("bg_hits", "discoveries"),
    "precision": ("cell_hits", "discoveries"),
    "coverage": ("matched", "eligible"),
    "bg_coverage": ("bg_total", "bg_eligible"),
    "cell_coverage": ("cell_total", "cell_eligible"),
    "confirmed_rate": ("confirmed_hits", "confirmed_total"),
    "empty_rate": ("empty", "cells"),
    "sparse_rate": ("sparse", "cells"),
    "trusted_rate": ("trusted", "trusted_total"),
    "weak_rate": ("weak", "weak_total"),
    "blank_per_1000": ("blank_events", "blank_frames"),
}


def with_rates(values):
    values["discoveries"] = values["bg_hits"] + values["cell_hits"]
    values["matched"] = values["bg_total"] + values["cell_total"]
    values["eligible"] = values["bg_eligible"] + values["cell_eligible"]
    for name, (numerator, denominator) in _RATES.items():
        total = values[denominator]
        divisor = total.replace(0, np.nan) if isinstance(total, pd.Series) else (total or np.nan)
        values[name] = values[numerator] / divisor
    values["blank_per_1000"] *= 1000
    return values


def evaluate(record, ions, ppm, settings, marks=None, *, sparse_limit=3, include_hist=False):
    """Replicate the production per-file filter, then summarize confirmed events."""
    snr, max_zero, min_score = settings
    matches = match_ions(record, ions, ppm)
    confirmed = np.asarray(record["confirmed"], dtype=bool)
    hits, n, zeros = detections(record, snr)
    score = np.asarray(record["score"])
    keep = feature_mask(score, zeros, max_zero, min_score)
    cell_counts = hits[:, keep].sum(axis=1)
    n_conf = hits[confirmed].sum(axis=0)
    summary = _summary(cell_counts[confirmed], n_conf, keep, _controls(matches), sparse_limit, include_hist)
    summary.update(event_controls(record, marks or {}))
    summary.update(candidates=len(n), windows=len(confirmed))
    reasons = np.select(
        [n == 0, n_conf == 0, ~(zeros <= max_zero), ~keep],
        ["no_hit", "unconfirmed", "zero", "score"],
        default="detected",
    )
    features = pd.DataFrame(
        dict(
            mz=record["mz"],
            S=score,
            zero_fraction=zeros,
            hits=n,
            confirmed_hits=n_conf,
            kept=keep,
            outcome=reasons,
        )
    )
    for k in ("outcome", "S", "confirmed_hits", "zero_fraction"):
        matches[k] = matches.column.map(features[k])
    cells = pd.DataFrame(dict(frame=record["cell_frames"], confirmed=confirmed, count=cell_counts))
    cells["start"], cells["end"] = np.asarray(record["ranges"]).reshape(-1, 2).T
    if "rt" in record:
        cells["min"] = pd.Series(record["rt"], index=record["frames"]).reindex(cells.frame).to_numpy() / 60
    if "ref_snr" in record:
        for i, mass in enumerate(record["ref_mz"]):
            label = record["ref_labels"][i] if "ref_labels" in record else f"{mass:.6f}"
            cells[f"Ref SNR {label}"] = record["ref_snr"][:, i]
            if len(n) and np.isfinite(mass):
                j = int(np.argmin(abs(features.mz.to_numpy() - mass)))
                if abs(features.mz.iloc[j] - mass) <= mass * record.get("ppm_tol", ppm) * 1e-6:
                    cells[f"Quant SNR {features.mz.iloc[j]:.6f}"] = record["snr"][:, j]
    return dict(summary=with_rates(summary), cells=cells, features=features, ions=matches)


def paired_changes(a, b, ppm):
    """One-to-one matches of overlapping event windows and nearby m/z values."""
    events = [ev["cells"].loc[ev["cells"].confirmed].sort_values("frame") for ev in (a, b)]
    axes = [np.sort(ev["features"].loc[ev["features"].kept, "mz"].to_numpy()) for ev in (a, b)]

    def unmatched(x, y, lo, hi, y_left, y_right):
        used = np.zeros(len(y), bool)
        missing = []
        for value, start, stop in zip(x, lo, hi):
            left = np.searchsorted(y_right, start)
            right = np.searchsorted(y_left, stop, side="right")
            choices = np.flatnonzero(~used[left:right]) + left
            if len(choices):
                used[choices[np.argmin(abs(y[choices] - value))]] = True
            else:
                missing.append(value)
        return missing, y[~used]

    x, y = events
    frames = unmatched(
        x.frame.to_numpy(), y.frame.to_numpy(), x.start, x.end, y.start.to_numpy(), y.end.to_numpy()
    )
    u, v = axes
    masses = unmatched(u, v, u * (1 - ppm * 1e-6), u * (1 + ppm * 1e-6), v, v)
    return list(zip(frames, masses))


def sweep(files, ions, ppm, snr_values, zero_values, score_values, progress=None, *,
          marks=None, sparse_limit=3, by_file=False, average="pooled", include_hist=False):
    """Scan thresholds on fixed windows. Only add or subtract columns changed by a new cutoff."""
    combinations = list(product(zero_values, score_values))
    rows = []
    controls = {path: _controls(match_ions(record, ions, ppm)) for path, record in files.items()}
    events = {path: event_controls(record, (marks or {}).get(path, {})) for path, record in files.items()}
    keep_hist = include_hist or (not by_file and average == "pooled" and len(files) > 1)
    for i, minimum in enumerate(snr_values):
        for j, (path, record) in enumerate(files.items()):
            hits, _, zeros = detections(record, minimum)
            mask = np.asarray(record["confirmed"], dtype=bool)
            confirmed = hits if mask.all() else hits[mask]
            n = confirmed.sum(axis=0)
            previous = np.zeros(len(n), dtype=bool)
            counts = np.zeros(len(confirmed), dtype=np.int64)
            for k, (max_zero, score) in enumerate(combinations):
                keep = feature_mask(record["score"], zeros, max_zero, score)
                added, removed = keep & ~previous, previous & ~keep
                if added.any():
                    counts += confirmed[:, added].sum(axis=1)
                if removed.any():
                    counts -= confirmed[:, removed].sum(axis=1)
                previous = keep
                result = _summary(counts, n, keep, controls[path], sparse_limit, keep_hist)
                result.update(events[path], windows=len(mask), candidates=len(n))
                rows.append(dict(file=path, snr=minimum, max_zero=max_zero, min_score=score, **with_rates(result)))
                if progress:
                    fraction = (i + (j + (k + 1) / len(combinations)) / len(files)) / len(snr_values)
                    progress(fraction, f"Feature SNR {minimum:g} · {k + 1}/{len(combinations)}")
    detail = pd.DataFrame(rows)
    if by_file or detail.empty:
        return detail
    return aggregate_grid(detail, average=average)


def _pooled_quartiles(histograms):
    combined = np.zeros(max(map(len, histograms)), dtype=np.int64)
    for hist in histograms:
        combined[:len(hist)] += hist
    return _quartiles(combined)


def aggregate_grid(detail, average="macro", *, by=None):
    """Sum counts across files. Pool ratios/quantiles or average their per-file values."""
    if detail.empty:
        return detail.copy()
    if by is None:
        by = [key for key in ("setting", "snr", "max_zero", "min_score") if key in detail]
    if not by:
        detail = detail.assign(_all=0)
    groups = detail.groupby(by or ["_all"], sort=False, dropna=False)
    counts = ["cells", "features", "empty", "sparse", "candidates", "windows", "unlabelled",
              "bg_hits", "bg_total", "bg_eligible", "cell_hits", "cell_total", "cell_eligible",
              "confirmed_hits", "confirmed_total", "trusted", "trusted_total", "weak", "weak_total",
              "blank_events", "blank_frames", "discoveries", "matched", "eligible"]
    quantiles = ["Q1", "median", "Q3"]
    result = groups[counts].sum()
    if average == "macro":
        metrics = [*_RATES, *quantiles]
        result[metrics] = groups[metrics].mean()
    elif average == "pooled":
        with_rates(result)
        if "_count_hist" in detail:
            result[quantiles] = np.asarray([_pooled_quartiles(hist) for _, hist in groups["_count_hist"]])
        else:
            result[quantiles] = groups[quantiles].first()
            result.loc[groups.size() > 1, quantiles] = np.nan
    else:
        raise ValueError(f"Unknown averaging method: {average}")
    return result.reset_index(drop=not by)


def score_curves(matches):
    """Discriminate matched cell and background controls using S before all three cutoffs."""
    scored = matches[matches.status.eq("matched") & np.isfinite(matches.S)]
    labels = scored.role.eq("cell").to_numpy()
    positives = int(labels.sum())
    negatives = len(labels) - positives
    result = dict(positives=positives, negatives=negatives, auc=np.nan, ap=np.nan,
                  roc=pd.DataFrame(columns=["FPR", "TPR", "cutoff"]),
                  pr=pd.DataFrame(columns=["recall", "precision", "cutoff"]))
    if not positives or not negatives:
        return result
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    scores = scored.S.to_numpy()
    fpr, tpr, cutoff = roc_curve(labels, scores, drop_intermediate=False)
    precision, recall, pr_cutoff = precision_recall_curve(labels, scores)
    result.update(
        auc=float(roc_auc_score(labels, scores)),
        ap=float(average_precision_score(labels, scores)),
        roc=pd.DataFrame(dict(FPR=fpr, TPR=tpr, cutoff=cutoff)),
        pr=pd.DataFrame(dict(recall=recall, precision=precision, cutoff=np.r_[pr_cutoff, np.nan])),
    )
    return result


def validation_summary(detail, groups=None):
    """Evaluate one fixed setting on held-out files. Bootstrap whole independent units."""
    eligible = detail[(detail.bg_total > 0) & (detail.cell_total > 0)]
    total = eligible.bg_hits + eligible.cell_hits
    fdp = eligible.bg_hits / total.clip(lower=1)
    unit = eligible.file.map(lambda path: (groups or {}).get(path, path))
    blocks = fdp.groupby(unit, sort=False).agg(["sum", "size"])
    low, high = np.nan, np.nan
    if len(blocks) >= 5:
        rng = np.random.default_rng(0)
        indices = rng.integers(len(blocks), size=(2000, len(blocks)))
        means = blocks["sum"].to_numpy()[indices].sum(axis=1) / blocks["size"].to_numpy()[indices].sum(axis=1)
        low, high = np.quantile(means, [.025, .975])
    return dict(fdr=float(fdp.mean()), low=low, high=high, files=len(eligible), groups=len(blocks),
                excluded=len(detail) - len(eligible), no_discoveries=int((total == 0).sum()))
