"""Render the parameter declarations of trusted workflow plugins."""
from ..i18n import current_language
from .registry import available


LABELS = {
    "reference_signal": ("参考信号来源", "Reference signal source"),
    "eic": ("EIC 提取算法", "EIC extraction"),
    "centroid": ("质心提取算法", "Centroiding"),
    "peak_picker": ("候选峰提取算法", "Peak picking"),
    "cell_detection": ("脉冲判定算法", "Pulse detection"),
    "denoise": ("特征降噪算法", "Feature denoising"),
    "baseline": ("基线估计方法", "Baseline estimation"),
    "noise": ("噪声估计方法", "Noise estimation"),
    "detection": ("特征检出判定", "Feature detection"),
}


def _text(label):
    if isinstance(label, dict):
        return label.get(current_language(), label.get("en", next(iter(label.values()))))
    return label


def fields(st, spec, settings, key):
    for name, field in spec.parameters.items():
        value = settings.get(name, field["default"])
        label = _text(field.get("label", name))
        shared = {"key": f"{key}_{spec.id}_{name}", "help": _text(field.get("help"))}
        if "options" in field:
            options = list(field["options"])
            value = st.selectbox(label, options, index=options.index(value), **shared)
        elif isinstance(value, bool):
            value = st.checkbox(label, value=value, **shared)
        elif isinstance(value, (int, float)):
            number = float if field.get("type") == "float" else type(field["default"])
            limits = {arg: number(field[name_]) for name_, arg in
                      (("min", "min_value"), ("max", "max_value"), ("step", "step")) if name_ in field}
            if number is float:
                limits["format"] = "%.8g"
            value = st.number_input(label, value=number(value), **limits, **shared)
        else:
            value = st.text_input(label, value=value, **shared)
        settings[name] = value


def choose(st, settings, key, hook):
    specs = available(hook)
    current = settings.get("algorithms", {}).get(hook, {})
    selected = current.get("id", "")
    if not specs and not selected:
        return False
    en = current_language() == "en"
    labels = {"": "Built-in" if en else "内置方法", **{k: _text(s.label) for k, s in specs.items()}}
    if selected and selected not in specs:
        labels[selected] = f"{selected} ({'missing' if en else '尚未导入'})"
    choice = st.selectbox(LABELS[hook][int(en)], list(labels), index=list(labels).index(selected),
                          format_func=labels.get, key=f"{key}_algorithm_{hook}")
    if not choice:
        clear(settings, hook)
        return False
    if choice in specs:
        values = current.get("parameters", {}).copy() if choice == selected else {}
        fields(st, specs[choice], values, f"{key}_{hook}")
        settings.setdefault("algorithms", {})[hook] = {"id": choice, "parameters": values}
    return True


def clear(settings, *hooks):
    for hook in hooks:
        settings.get("algorithms", {}).pop(hook, None)
    if not settings.get("algorithms"):
        settings.pop("algorithms", None)


def node_controls(st, node, key):
    kind, settings = node["kind"], node["parameters"]
    if "." in kind:
        if spec := available("node").get(kind):
            fields(st, spec, settings, key)
        else:
            st.warning(f"请导入插件 / Load plugin: {kind}")
    elif kind == "reference_signal":
        if choose(st, settings, key, "reference_signal"):
            clear(settings, "eic", "centroid")
    elif kind == "denoise":
        if choose(st, settings, key, "denoise"):
            clear(settings, "baseline", "noise")
        else:
            choose(st, settings, key, "baseline")
            choose(st, settings, key, "noise")
        choose(st, settings, key, "detection")
    elif kind in {"pick_mz", "cells"}:
        choose(st, settings, key, "peak_picker" if kind == "pick_mz" else "cell_detection")
