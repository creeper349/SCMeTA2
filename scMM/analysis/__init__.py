"""Public analysis functions, loaded independently of the extraction workers."""
_SUPERVISED = ("PLSDAClassifier", "SupervisedAnalyzer")
_QUALITY = ("quality_metrics", "render_quality_report")
_PREVIEW = ("cell_detection_preview", "chromatogram_preview", "spectrum_preview")
__all__ = [*_SUPERVISED, *_QUALITY, *_PREVIEW]


def __getattr__(name):
    if name in _SUPERVISED:
        from . import supervised as module
    elif name in _QUALITY:
        from . import quality as module
    elif name in _PREVIEW:
        from . import raw_preview as module
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value
