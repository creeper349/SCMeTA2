"""Optional no-TIC RAW centroid cache using persistent per-worker cursors."""
import logging
from pathlib import Path
from shutil import disk_usage

import numpy as np
import pandas as pd

from .thermo_raw import _load_api, _timestamp
from ..util.parallel import worker_count

_DLL = Path(__file__).with_name("SCMeTA.FastCentroids.dll")


def _read(store, workers):
    path = store.path
    adapter, device = _load_api()
    import clr
    clr.AddReference(str(_DLL.resolve()))
    from SCMeTALocal.V5 import FastCentroids
    source = str(path.resolve())
    manager = adapter.ThreadedFileFactory(source)
    try:
        raw = manager.CreateThreadAccessor()
        try:
            if not raw.IsOpen or raw.IsError or raw.InAcquisition:
                return None
            raw.SelectInstrument(device.MS, 1)
            first = int(raw.RunHeaderEx.FirstSpectrum)
            last = int(raw.RunHeaderEx.LastSpectrum)
            instrument = raw.GetInstrumentData()
            info = {"name": path.stem, "source_file": path.name, "path": source,
                    "converted_from_raw": False, "timestamp": _timestamp(raw.FileHeader.CreationDate),
                    "instrument": str(instrument.Model or "") or str(instrument.Name or ""),
                    "raw_reader": "Thermo RawFileReader", "thermo_first_scan": first,
                    "thermo_last_scan": last}
        finally:
            raw.Dispose()
        rows = FastCentroids.Read(manager, str(store.file.resolve()), first, last, workers)
    finally:
        manager.Dispose()

    n = int(rows.Count)
    if not n:
        return None
    scans = np.asarray(rows.Scans)[:n].tolist()
    fields = {"rt": np.asarray(rows.RT)[:n].copy(),
              "ms_level": np.ones(n, dtype=np.int8),
              "native_id": [f"controllerType=0 controllerNumber=1 scan={s}" for s in scans]}
    ids = np.asarray(rows.Frames, dtype=np.int64)[:n].copy()
    meta = pd.DataFrame(fields, index=ids)
    store.scans = scans
    store.lengths = np.asarray(rows.Lengths)[:n].tolist()
    return info if store.ready(meta) else None


def fast_centroids(store, workers):
    """Populate a fresh NativeFrames cache or return None to use the usual reader."""
    if not _DLL.is_file() or np.dtype(np.intp).itemsize != 8 or store.file.exists():
        return None
    count = min(16, worker_count(workers))
    try:
        if disk_usage(store.file.parent).free < store.version[0] + 128 * 1024**2:
            return None
        info = _read(store, count)
        if info is not None:
            return info
    except Exception:
        logging.getLogger(__name__).debug("Retrying standard RAW centroid read", exc_info=True)
    store.scans = []
    store.lengths = []
    store.meta = None
    store.file.unlink(missing_ok=True)
    return None
