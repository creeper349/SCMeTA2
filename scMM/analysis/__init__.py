"""Public analysis API, with dependencies imported only when first requested."""
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .quality import quality_metrics, render_quality_report
    from .raw_preview import cell_detection_preview, chromatogram_preview, spectrum_preview
    from .supervised import PLSDAClassifier, SupervisedAnalyzer

_EXPORTS = {
    "PLSDAClassifier": "supervised",
    "SupervisedAnalyzer": "supervised",
    "quality_metrics": "quality",
    "render_quality_report": "quality",
    "cell_detection_preview": "raw_preview",
    "chromatogram_preview": "raw_preview",
    "spectrum_preview": "raw_preview",
}
__all__ = list(_EXPORTS)
_SUBMODULES = frozenset(_EXPORTS.values())


def __getattr__(name):
    if name in _SUBMODULES:
        return import_module(f".{name}", __name__)
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__, _SUBMODULES))
