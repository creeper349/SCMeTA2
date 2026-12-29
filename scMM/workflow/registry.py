"""Session-local registration and portable, data-only workflow requirements."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import re


HOOKS = {
    "reference_signal": ("reference_signal", "eic", "centroid"),
    "eic": ("eic", "centroid"),
    "pick_mz": ("peak_picker",),
    "cells": ("cell_detection",),
    "denoise": ("denoise", "baseline", "noise", "detection"),
}
PORTS = {"frames", "spectrum", "mz", "signal", "eic", "cells", "peaks"}
_active = ContextVar("workflow_registry", default=None)


def bind(registry):
    return _active.set(registry)


@contextmanager
def activate(registry):
    token = bind(registry)
    try:
        yield registry
    finally:
        _active.reset(token)


@dataclass(frozen=True)
class Extension:
    id: str
    run: object
    label: object
    parameters: dict
    version: str
    inputs: dict | None = None
    output: str | None = None
    preview: object = None

    @property
    def defaults(self):
        return {key: field["default"] for key, field in self.parameters.items()}

    def settings(self, overrides):
        if unknown := overrides.keys() - self.parameters.keys():
            raise ValueError(f"{self.id}: unknown settings {sorted(unknown)}")
        result = {**self.defaults, **overrides}
        for name, value in result.items():
            field = self.parameters[name]
            if (("options" in field and value not in field["options"])
                    or ("min" in field and value < field["min"])
                    or ("max" in field and value > field["max"])):
                raise ValueError(f"{self.id}: {name} is outside the available range.")
        return result

    def descriptor(self):
        record = {"version": self.version, "label": self.label, "parameters": self.parameters}
        if self.output:
            record.update(inputs=self.inputs, output=self.output)
        return record


def register(plugin, hook, name, run, label, parameters, version, *, inputs=None, output=None, preview=None):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or not callable(run):
        raise ValueError(f"Invalid extension {name}")
    key = f"{plugin.id}.{name}"
    if hook == "node" and (not isinstance(inputs, dict) or output not in PORTS or set(inputs.values()) - PORTS):
        raise ValueError(f"Invalid input or output for {key}")
    spec = Extension(key, run, label or name, parameters or {}, str(version or plugin.version), inputs, output, preview)
    if (hook, key) in plugin.workflow:
        raise ValueError(f"Already registered: {hook} {key}")
    spec.settings({})
    plugin.workflow[hook, key] = spec


def available(hook):
    registry = _active.get()
    return {key: spec for plugin in registry.plugins.values()
            for (category, key), spec in plugin.workflow.items() if category == hook} if registry else {}


def lookup(hook, key):
    spec = available(hook).get(key)
    if not spec:
        raise ValueError(f"请先导入流程所需的插件 / Load the required plugin: {key} ({hook})")
    return spec


def get_algorithm(kind, params):
    entry = params.get("algorithms", {}).get(kind)
    return lookup(kind, entry["id"]) if entry else None


def algorithm_params(kind, params):
    spec = get_algorithm(kind, params)
    return spec.settings(params["algorithms"][kind].get("parameters", {})) if spec else {}


def requirements(nodes):
    for node in nodes:
        kind, params = node["kind"], node.get("parameters", {})
        if "." in kind:
            yield "node", kind, params
            continue
        algorithms = params.get("algorithms", {})
        for hook, settings in algorithms.items():
            if hook not in HOOKS.get(kind, ()):
                raise ValueError(f"{kind}: unsupported algorithm {hook}")
            yield hook, settings["id"], settings.get("parameters", {})


def describe(graph):
    """Preserve ports even when a method is opened without its plugin installed."""
    records = {}
    saved = graph.get("extensions", {})
    for hook, key, _ in requirements(graph["nodes"]):
        spec = available(hook).get(key)
        token = f"{hook}/{key}"
        records[token] = saved.get(token) or (spec.descriptor() if spec else {})
    if records:
        return {**graph, "extensions": records}
    return {k: v for k, v in graph.items() if k != "extensions"} if saved else graph


def verify(plan, graph):
    for node, _ in plan:
        params = node.get("parameters", {})
        hooks = params.get("algorithms", {})
        if not hooks or "." in node["kind"]:
            continue
        if ("centroid" in hooks and ("eic" in hooks or params.get("extraction_method", "centroid") != "centroid")
                or "denoise" in hooks and ("baseline" in hooks or "noise" in hooks)
                or ("reference_signal" in hooks or params.get("signal_kind", "single_mz") != "single_mz")
                and ("eic" in hooks or "centroid" in hooks)):
            raise ValueError(f"{node['id']} 选择了不兼容的算法 / Incompatible algorithms: {', '.join(hooks)}")
    for hook, key, values in requirements(node for node, _ in plan):
        spec = lookup(hook, key)
        saved = graph.get("extensions", {}).get(f"{hook}/{key}", {})
        version = saved.get("version")
        if version and version != spec.version:
            raise ValueError(f"{key} 需要插件版本 / requires version {version} (installed: {spec.version})")
        spec.settings(values)


def packages(nodes):
    registry = _active.get()
    ids = {key.split(".", 1)[0] for _, key, _ in requirements(nodes)}
    if not ids:
        return ()
    result = []
    for key in sorted(ids):
        plugin = registry.plugins.get(key) if registry else None
        if not plugin or not plugin.archive:
            raise ValueError(f"后台处理需要导入插件包 / Load plugin ZIP for background processing: {key}")
        result.append(plugin.archive)
    return tuple(result)


def restore(archives):
    from ..plugins import PluginRegistry

    registry = PluginRegistry()
    for content in archives:
        registry.load(content)
    bind(registry)
    return registry


def cache_key(nodes):
    registry = _active.get()
    return tuple((hook, key, registry.plugins[key.split(".", 1)[0]].module_name, lookup(hook, key).version)
                 for hook, key, _ in requirements(nodes))
