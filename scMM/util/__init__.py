from .normalize import normalize

__all__ = ["timer", "normalize", "SDFMzSearcher"]


def __getattr__(name):
    if name == "SDFMzSearcher":
        from .annotation import SDFMzSearcher

        return SDFMzSearcher
    if name == "timer":
        from .tool import timer

        return timer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
