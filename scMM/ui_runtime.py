"""Process-local GUI initialization. No session or user data is shared by the loader."""
import logging
import os
import sys
from threading import Lock, Thread

_lock = Lock()
_started = False


def _load_data_layer():
    try:
        from .file.data import CyESIData  # noqa: F401
    except Exception:
        # A foreground import will retry and report the underlying error in the UI.
        logging.getLogger(__name__).debug("Could not preload the data layer", exc_info=True)


def preload_data_layer():
    """Begin loading only after the first page is built. The import lock handles fast clicks."""
    global _started
    if os.getenv("SCMETA_GUI_PRELOAD", "1") == "0" or "scMM.file.data" in sys.modules:
        return
    with _lock:
        if _started:
            return
        try:
            worker = Thread(target=_load_data_layer, name="scmm-data-import", daemon=True)
            worker.start()
            _started = True
        except RuntimeError:
            logging.getLogger(__name__).debug("Preload thread unavailable", exc_info=True)


def input_snapshot(paths):
    """Share file discovery within one render only. Recheck the filesystem on every rerun."""
    from .file.acquisition import resolve_ms_files

    files = resolve_ms_files(paths)
    signatures = {}
    for path in files:
        info = path.stat()
        signatures[str(path)] = (info.st_size, info.st_mtime_ns)
    return files, signatures


def file_label_rows(obs, files, column):
    """Keep mixed labels blank and visit the source column only once."""
    values = {}
    if column in obs:
        grouped = obs[column].groupby(obs["source_file"].astype(str), sort=False, observed=True)
        for name, group in grouped:
            unique = group.dropna().astype(str).unique()
            if len(unique) == 1:
                values[name] = unique[0]
    return [{"source_file": name, "label": values.get(name, "")} for name in files]

