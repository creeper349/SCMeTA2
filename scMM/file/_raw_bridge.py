"""Direct RAW MS1 read for the untrimmed native-centroid reference path.

The .NET bridge uses the same installed Thermo reader as thermo_raw.py.
Only confirmed cell frames later need full pyOpenMS spectra for summation.
"""
import logging
import os
from pathlib import Path
from shutil import disk_usage

import numpy as np
import pandas as pd
import pyopenms as oms

from .thermo_raw import _load_api, _open_thermo_raw, _timestamp
from ..util.parallel import ordered_map, worker_count


_BRIDGE = Path(__file__).resolve().with_name('SCMeTA.RawBridge.dll')


def _parallel(writer, path, first, last, tic, report, workers):
    adapter, _ = _load_api()
    manager = adapter.ThreadedFileFactory(str(path.resolve()))
    try:
        # ordered_map keeps at most one outstanding block per worker.
        def decode(start):
            return type(writer).DecodeBlock(manager, start, min(start + 63, last), bool(tic))

        for number, part in enumerate(ordered_map(decode, range(first, last + 1, 64), workers), 1):
            try:
                writer.AppendBlock(part)
            finally:
                part.Dispose()
            if report is not None:
                report(min(1., 64 * number / (last - first + 1)))
    finally:
        manager.Dispose()


def _read(store, collect_tic, report, workers=1):
    path = store.path
    if disk_usage(store.file.parent).free < store.version[0] + 128 * 1024**2:
        return None
    with _open_thermo_raw(path) as raw:
        import clr
        clr.AddReference(str(_BRIDGE))
        from SCMeTALocal.V2 import CentroidWriter
        first = int(raw.RunHeaderEx.FirstSpectrum)
        last = int(raw.RunHeaderEx.LastSpectrum)
        writer = CentroidWriter(str(store.file.resolve()), first, last, bool(collect_tic))
        try:
            if workers > 1 and last - first >= 64:
                _parallel(writer, path, first, last, collect_tic, report, workers)
            else:
                for start in range(first, last + 1, 256):
                    stop = min(start + 255, last)
                    if not writer.WriteThrough(raw, stop):
                        return None
                    if report is not None:
                        report((stop - first + 1) / (last - first + 1))
        finally:
            writer.Dispose()
        size = int(writer.Count)
        if not size:
            return None
        scans = np.asarray(writer.Scans)[:size].tolist()
        fields = {
            "rt": np.asarray(writer.RT)[:size].copy(),
            "ms_level": np.ones(size, dtype=np.int8),
            "native_id": [f"controllerType=0 controllerNumber=1 scan={n}" for n in scans],
        }
        if collect_tic:
            fields["tic"] = np.asarray(writer.TIC)[:size].copy()
        ids = np.asarray(writer.Frames, dtype=np.int64)[:size].copy()
        meta = pd.DataFrame(fields, index=ids)
        instrument = raw.GetInstrumentData()
        info = {"name": path.stem, "source_file": path.name, "path": str(path.resolve()),
                "converted_from_raw": False, "timestamp": _timestamp(raw.FileHeader.CreationDate),
                "instrument": str(instrument.Model or "") or str(instrument.Name or ""),
                "raw_reader": "Thermo RawFileReader", "thermo_first_scan": first, "thermo_last_scan": last}
        store.scans = scans
        store.lengths = np.asarray(writer.Lengths)[:size].tolist()
        return info if store.ready(meta) else None


def stream_native_reference(store, collect_tic, report=None, *, workers=1):
    """Return file metadata on success; otherwise leave the original reader in charge."""
    if (os.name != "nt" or not _BRIDGE.is_file() or np.dtype(np.intp).itemsize != 8
            or (collect_tic and getattr(oms, "__version__", "") != "3.5.0")):
        return None
    count = min(worker_count(workers), 16)
    if count > 1:
        try:
            info = _read(store, collect_tic, report, count)
            if info is not None:
                return info
        except Exception:
            logging.getLogger(__name__).debug("Retrying RAW stream serially", exc_info=True)
        store.file.unlink(missing_ok=True)
    try:
        info = _read(store, collect_tic, report)
    except Exception:
        logging.getLogger(__name__).debug("Using per-spectrum RAW reader", exc_info=True)
        info = None
    if info is None:
        store.scans = []
        store.lengths = []
        store.meta = None
        store.file.unlink(missing_ok=True)
    return info

