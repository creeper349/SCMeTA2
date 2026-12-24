"""Read existing SCMeTA2 annotations without modifying or re-identifying features."""
from collections.abc import Mapping
import re

import numpy as np
import pandas as pd

from scMM.analysis.group_sets import annotation_isotope_mask


_EMPTY = {"", "-", "nan", "none", "null", "<na>", "na", "n/a", "unknown", "unidentified",
          "unannotated", "unmatched", "filtered", "isotope", "同位素", "未注释", "未鉴定", "未匹配"}
_INVALID_STATES = {"unmatched", "filtered", "isotope", "同位素", "未匹配", "未鉴定", "未注释"}
_AUTO_NAMES = ("annotation", "annotation_name")
_OTHER_NAMES = ("identification", "compound_name", "metabolite_name", "lipid_name", "name",
                "compound", "metabolite", "lipid", "注释", "物质名称", "化合物名称", "代谢物名称", "脂质名称", "名称")


def _text(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if not isinstance(value, str):
        return ""
    value = value.strip()
    return "" if value.casefold() in _EMPTY else value


def _checked(value):
    return str(value).strip().casefold() in {"1", "1.0", "true", "yes", "是"}


def _key(value):
    return re.sub(r"[\s_-]+", "", str(value).casefold())


def _annotation(data):
    value = getattr(data, "uns", {}).get("annotation", {})
    return value if isinstance(value, Mapping) else {}


def _tolerance(data):
    params = _annotation(data).get("parameters")
    try:
        saved = float(params["ppm"])
    except (KeyError, TypeError, ValueError):
        return 5.
    return min(5., saved) if np.isfinite(saved) and saved > 0 else 5.


def _masses(var):
    if "mz" not in var:
        return np.full(len(var), np.nan)
    return pd.to_numeric(var["mz"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _label(name, level):
    return f"{name} [{level}]" if level and not name.endswith(f"[{level}]") else name


def _accepted(data, ids):
    """Bind the saved table by feature ID only, never by table row order."""
    table = _annotation(data).get("table")
    labels = {}
    if not isinstance(table, pd.DataFrame) or not {"feature_id", "name", "accepted"} <= set(table):
        return labels, set()
    # A deselected candidate can still have an older copy in var['annotation'].
    managed = set(table["feature_id"].astype(str))
    position = {key: i for i, key in enumerate(ids) if key in managed}
    for duplicate in ids[ids.duplicated()]:
        position.pop(duplicate, None)
    masses = _masses(data.var)
    tolerance = _tolerance(data) * 1e-6
    fields = ["feature_id", "name", "is_isotope", "match_level", "observed_mz", "report_level"]
    accepted = table["accepted"].map(_checked).fillna(False).astype(bool)
    rows = table.loc[accepted].reindex(columns=fields)
    for feature, name, isotope, level, observed, report in rows.itertuples(index=False, name=None):
        feature, name = str(feature), _text(name)
        if feature not in position or not name or _checked(isotope):
            continue
        if str(isotope).strip().casefold() in {"isotope", "同位素"}:
            continue
        if str(level).strip().casefold() in _INVALID_STATES:
            continue
        # Reject stale IDs from another feature axis when the stored mass disagrees.
        if pd.notna(observed):
            reference = masses[position[feature]]
            try:
                observed = float(observed)
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(reference) and reference > 0 and abs(observed - reference) <= reference * tolerance):
                continue
        # Manual renaming need not preserve the original library assignment.
        label = _label(name, "手动" if _text(report) == "manual" else _text(level))
        labels.setdefault(feature, {})[label] = None
    return {k: " | ".join(values) for k, values in labels.items()}, managed


def feature_annotations(data) -> list[str]:
    """Return one plain-text label per var row. Empty means no usable assignment.

    Manual imports override the accepted table. Keep multiple accepted names and
    original evidence levels, never infer a more specific name from candidate data.
    """
    var = data.var
    ids = pd.Index(getattr(data, "var_names", var.index)).astype(str)
    accepted, managed = _accepted(data, ids)
    columns = {_key(c): c for c in var.columns}
    flags = annotation_isotope_mask(data).to_numpy(bool) if any(
        k in var for k in ("annotation_isotope", "deisotope_role", "isotope_order")
    ) else np.zeros(len(var), dtype=bool)

    def fields(names):
        return [var[columns[_key(name)]].to_numpy() for name in names if _key(name) in columns]

    manual = fields(("manual_annotation", "手动注释"))
    automatic = fields(_AUTO_NAMES)
    other = fields(_OTHER_NAMES)
    auto_levels = fields(("annotation_match_level", "annotation_level", "match_level"))
    other_levels = fields(("match_level", "identification_level"))
    acceptance = fields(("annotation_accepted", "accepted"))
    result = [""] * len(var)
    if not (manual or automatic or other or accepted):
        return result
    for i, feature in enumerate(ids):
        if flags[i]:
            continue

        def first(values):
            return next((s for col in values if (s := _text(col[i]))), "")

        label = first(manual) or accepted.get(feature, "")
        if not label:
            if acceptance and not _checked(acceptance[0][i]):
                continue
            name = first(automatic) if feature not in managed else ""
            levels = auto_levels if name else other_levels
            name = name or first(other)
            if levels and str(levels[0][i]).strip().casefold() in _INVALID_STATES:
                continue
            if name and name != feature:
                label = _label(name, first(levels))
        result[i] = label
    return result


def peak_annotations(data, mz, *, ppm=None) -> list[str]:
    """Transfer existing labels only for mutually unique centroid-feature matches.

    Absolute mass error is relative to the matrix feature. The default is 5 ppm
    or a smaller tolerance saved during annotation. Unlabelled features also
    count when assessing ambiguity. Matching never uses theoretical masses.
    """
    observed = np.asarray(mz, dtype=float)
    if observed.ndim != 1:
        raise ValueError("质心 m/z 需要一维数组。")
    try:
        limit = _tolerance(data) if ppm is None else float(ppm)
    except (TypeError, ValueError) as exc:
        raise ValueError("质量误差需要有效的正数 ppm。") from exc
    if isinstance(ppm, (bool, np.bool_)) or not 0 < limit < 1e6:
        raise ValueError("质量误差需要有效的正数 ppm。")
    result = [""] * len(observed)
    labels = feature_annotations(data)
    if not any(labels) or not len(observed):
        return result
    masses = _masses(data.var)
    features = np.flatnonzero(np.isfinite(masses) & (masses > 0))
    peaks = np.flatnonzero(np.isfinite(observed) & (observed > 0))
    peaks = peaks[np.argsort(observed[peaks])]
    sorted_mz = observed[peaks]
    center = masses[features]
    delta = center * (limit * 1e-6)
    left = np.searchsorted(sorted_mz, np.nextafter(center - delta, -np.inf))
    right = np.searchsorted(sorted_mz, np.nextafter(center + delta, np.inf), side="right")
    # Interval coverage counts features per peak without a peaks x features matrix.
    counts = np.bincount(left, minlength=len(peaks) + 1) - np.bincount(right, minlength=len(peaks) + 1)
    coverage = np.cumsum(counts)
    for j in np.flatnonzero(right - left == 1):
        if coverage[left[j]] == 1:
            result[peaks[left[j]]] = labels[features[j]]
    return result

