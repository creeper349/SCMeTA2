"""Reference traces on the original frame index, independent of the feature axis."""
import numpy as np
import pandas as pd

from ..file.trim import selected_frames


def extract_reference(context, frames, key, params, report):
    from ..file.graph_processing import MassAxis, Traces, _reference_values

    plugin_id = params.get("algorithms", {}).get("reference_signal", {}).get("id")
    kind = "plugin" if plugin_id else params["signal_kind"]
    signal = {"id": key, "kind": kind}
    if kind == "single_mz":
        masses = _reference_values(params["reference_mz"], frames.bounds)
        if len(masses) != 1:
            raise ValueError("每个参考信号节点可指定一个 m/z。")
        mass = float(masses[0])
        signal.update(mz=mass, label=f"m/z {mass:.6f}".rstrip("0").rstrip("."))
        axis = MassAxis(masses, "reference", reference_mz=[mass])
        traces = context.eic(frames, axis, key, params, report, collect_tic=False)
    else:
        if kind == "range_eic":
            lo, hi = float(params["range_min"]), float(params["range_max"])
            mode = params["window_reduction"]
            if not frames.bounds[0] <= lo < hi <= frames.bounds[1] or mode not in ("sum", "max"):
                raise ValueError("宽窗口需在有效帧 m/z 范围内，下限小于上限，强度可选求和或最大值。")
            signal.update(range_min=lo, range_max=hi, window_reduction=mode,
                          label=f"EIC {lo:.10g}–{hi:.10g} ({mode})")
        elif kind == "tic":
            signal["label"] = "TIC"
        elif kind == "plugin":
            signal.update(label=plugin_id, algorithm=plugin_id)
        else:
            raise ValueError(f"Unknown reference signal: {kind}")
        traces = Traces(MassAxis(np.empty(0), "reference_signal"), {}, {},
                        float(params.get("ppm_tol", 10.)), frames, params)
        jobs = {path: (frames, signal, params, context.trial) for path in frames.files}
        for path, pair in context._files("_signal_file", jobs, params, report):
            traces.frames[path], traces.metadata[path] = pair
    traces.reference_signals = [signal]
    return traces


def _window_value(mz, intensity, signal):
    lo, hi = signal["range_min"], signal["range_max"]
    if len(mz) > 1 and np.any(mz[1:] < mz[:-1]):
        values = intensity[(mz >= lo) & (mz <= hi)]
    else:
        values = intensity[mz.searchsorted(lo):mz.searchsorted(hi, side="right")]
    if signal["window_reduction"] == "sum":
        return values.sum(dtype=np.float64)
    return values.max() if len(values) else 0.


def signal_file(context, path, frames, signal, params, preview, report):
    from .algorithms import resolve_algorithm

    algorithm = resolve_algorithm("reference_signal", params)
    tic_only = signal["kind"] == "tic"
    experiment, selection = context.source(path, frames, lambda x, msg: report(.12 * x, msg),
                                           threads=params["compute_threads"], eic=True)
    if hasattr(experiment, "need_profile"):
        experiment.need_profile = not tic_only
    factors = selection.pop("lockmass_factors", None) or {}
    values, rows, tics = [], [], []
    count = experiment.getNrSpectra()
    message = f"{path.name} · {signal['label']}"
    for frame_id, spectrum in selected_frames(experiment, **selection):
        rt = spectrum.getRT()
        if tic_only:
            value = spectrum.calculateTIC()
        else:
            mz, intensity = spectrum.get_peaks()
            divisor = factors.get(frame_id, 1.)
            if divisor != 1.:
                mz = mz / divisor
            value = (algorithm(mz, intensity, frame_id=frame_id, rt_seconds=rt)
                     if algorithm else _window_value(mz, intensity, signal))
            if preview:
                tics.append(spectrum.calculateTIC())
        values.append(float(value))
        rows.append((frame_id, rt, spectrum.getMSLevel(), spectrum.getNativeID()))
        if len(rows) % 128 == 0:
            report(.12 + .86 * (frame_id + 1) / count, message)
    if not rows:
        raise ValueError(f"{path.name} · 所选范围没有可用的质谱帧。")
    meta = pd.DataFrame(rows, columns=["frame", "rt", "ms_level", "native_id"]).set_index("frame")
    data = pd.DataFrame({signal["label"]: np.asarray(values, dtype=np.float32)}, index=meta.index)
    if tic_only or preview:
        meta["tic"] = values if tic_only else tics
    report(1., f"{message} · {len(data)} 帧")
    return data, meta
