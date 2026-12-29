from pathlib import Path
import numpy as np

from ..processing_graph import reference_height_settings
from ..util.peak import reference_matches
from .reference_noise import read_reference_noise


def reference_limits(path, data, refs, settings, ppm, *, native_ids=None, factors=None):
    """Return one minimum per reference or a frame-by-reference matrix in file order."""
    mode, value, overrides = reference_height_settings(settings)
    if mode == "off":
        return None, {}
    if refs is None:
        if mode == "noise":
            return None, {}
        columns = np.arange(data.shape[1])
        channels = [{"label": str(name)} for name in data.columns]
    else:
        refs = np.atleast_1d(np.asarray(refs, dtype=float))
        columns, _, matched = reference_matches(np.asarray(data.columns), refs, ppm)
        if not matched.all():
            raise ValueError(f"{Path(path).name}: reference m/z outside EIC matching tolerance: {refs[~matched].tolist()}.")
        channels = [{"mz": float(mz)} for mz in refs]
    if mode in ("quantile", "noise"):
        signal = data.iloc[:, columns].to_numpy(dtype=float)
        positive = np.isfinite(signal) & (signal > 0)
        if mode == "noise":
            return _noise_limits(path, data.index, refs, positive, value, ppm, native_ids, factors)
        limits = np.zeros(len(channels))
        records = {}
        for i, channel in enumerate(channels):
            values = signal[positive[:, i], i]
            if values.size:
                limits[i] = np.quantile(values, value)
            records[str(i)] = dict(**channel, source=mode, minimum=float(limits[i]),
                                   quantile=value, positive_frames=len(values))
        return limits, records

    limits, records = [], {}
    for i, channel in enumerate(channels):
        mz = channel.get("mz", np.nan)
        cutoff = next((h for mass, h in overrides.items() if abs(mass - mz) <= 5e-7), value)
        if cutoff is None:
            label = channel.get("label", f"m/z {mz:g}")
            raise ValueError(f"{Path(path).name}: {label} — Enter a minimum peak height.")
        limits.append(float(cutoff))
        records[str(i)] = dict(**channel, minimum=float(cutoff), source=mode)
    return np.asarray(limits), records


def _noise_limits(path, index, refs, positive, multiplier, ppm, native_ids, factors):
    # Only frames with a positive reference can be a pulse apex.
    rows = positive.any(axis=1)
    ids = np.asarray(index)[rows]
    targets = refs
    if factors:
        targets = refs * np.array([factors.get(frame, 1.) for frame in ids])[:, None]
    noise = read_reference_noise(path, ids, targets, ppm_tolerance=ppm,
                                 native_ids=None if native_ids is None else np.asarray(native_ids)[rows])
    limits = np.zeros(positive.shape)
    if noise is not None:
        limits[rows] = np.where(np.isfinite(noise) & (noise > 0), noise * multiplier, 0.)
    records = {}
    for i, mz in enumerate(refs):
        values = limits[positive[:, i], i]
        valid = values[values > 0]
        records[str(i)] = dict(mz=float(mz), source="noise" if valid.size else "off",
                               minimum=float(np.median(valid)) if valid.size else 0.,
                               minimum_low=float(valid.min()) if valid.size else 0.,
                               minimum_high=float(valid.max()) if valid.size else 0.,
                               multiplier=multiplier, missing_frames=len(values)-len(valid),
                               positive_frames=len(values))
    return limits, records


def height_report(path, detection, records):
    before, after = detection["reference_height_counts"]
    return dict(path=str(path), references=records, before=before, after=after)


def height_message(report):
    message = f"最低峰高筛选 {report['before']} → {report['after']}"
    for rec in report["references"].values():
        if rec.get("missing_frames"):
            message += f" · m/z {rec['mz']:g} 缺少可用噪声的 {rec['missing_frames']} 帧已关闭强度限制"
        if rec["source"] == "noise":
            message += f" · m/z {rec['mz']:g} 噪声 × {rec['multiplier']:g}"
        elif rec["source"] == "quantile":
            label = rec.get("label") or f"m/z {rec['mz']:g}"
            message += f" · {label} P{rec['quantile']*100:g} = {rec['minimum']:.6g}"
    return message
