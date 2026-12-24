"""One Thermo file manager per RAW, with reference extraction and ordered profile reduction."""
import ctypes as ct
import logging
import os
from functools import lru_cache
from pathlib import Path
from shutil import disk_usage

import numpy as np
import pandas as pd
import pyopenms as oms

from . import _resample
from .io import build_orbitrap_grid
from .thermo_raw import _load_api, _timestamp

_CENTROIDS = Path(__file__).with_name("SCMeTA.ReferenceCentroids.dll")
_PROFILES = Path(__file__).with_name("SCMeTA.ProfilePipeline.dll")
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def bindings():
    adapter, device = _load_api()
    import clr
    clr.AddReference(str(_CENTROIDS.resolve()))
    clr.AddReference(str(_PROFILES.resolve()))
    from SCMeTALocal.V6 import ReferenceCentroids, ProfilePipeline
    return adapter, device, ReferenceCentroids, ProfilePipeline


def make_tables(store, targets, info, scans, lengths, ids, rt, x):
    store.scans = scans.tolist()
    store.lengths = lengths.tolist()
    fields = {"rt": rt, "ms_level": np.ones(len(scans), dtype=np.int8),
              "native_id": [f"controllerType=0 controllerNumber=1 scan={s}" for s in store.scans]}
    meta = pd.DataFrame(fields, index=ids)
    if not store.ready(meta):
        raise ValueError("Incomplete or stale centroid cache")
    data = pd.DataFrame(x.reshape(len(scans), 1), index=meta.index.copy(), columns=targets)
    data.index.name = "frame"
    return info, data, meta.copy(deep=False)


class SharedReader:
    """One owner for the manager. Workers create and dispose independent accessors."""
    def __init__(self, store, workers, api):
        self.store = store
        self.workers = workers
        self.used_lite = False
        self.pid = os.getpid()
        adapter, self.device, self.centroids, self.pipeline = api
        self.source = str(store.path.resolve())
        self.manager = adapter.ThreadedFileFactory(self.source)

    def close(self):
        if self.manager is not None:
            manager, self.manager = self.manager, None
            manager.Dispose()

    def read(self, targets, ppm):
        info, arrays = self.read_arrays(targets[0], ppm)
        return make_tables(self.store, targets, info, *arrays)

    def read_arrays(self, target, ppm):
        raw = self.manager.CreateThreadAccessor()
        try:
            if not raw.IsOpen or raw.IsError or raw.InAcquisition:
                raise ValueError("RAW file is unavailable or still acquiring")
            raw.SelectInstrument(self.device.MS, 1)
            first = int(raw.RunHeaderEx.FirstSpectrum)
            last = int(raw.RunHeaderEx.LastSpectrum)
            instrument = raw.GetInstrumentData()
            path = self.store.path
            info = {"name": path.stem, "source_file": path.name, "path": self.source,
                    "converted_from_raw": False, "timestamp": _timestamp(raw.FileHeader.CreationDate),
                    "instrument": str(instrument.Model or "") or str(instrument.Name or ""),
                    "raw_reader": "Thermo RawFileReader", "thermo_first_scan": first,
                    "thermo_last_scan": last}
        finally:
            raw.Dispose()
        args = (self.manager, str(self.store.file.resolve()), first, last,
                self.workers, float(target), float(ppm))
        if self.store.file.exists():
            raise FileExistsError(self.store.file)
        lite = getattr(self.centroids, "ReadLite", None)
        if lite is not None and os.getenv("SCMETA_RAW_READER", "auto") != "classic":
            try:
                rows = lite(*args)
                self.used_lite = True
            except Exception:
                log.debug("Retrying with complete centroid stream", exc_info=True)
                self.store.file.unlink(missing_ok=True)
        if not self.used_lite:
            rows = self.centroids.Read(*args)
        n = int(rows.Count)
        if not n:
            raise ValueError("No supported MS1 scans")
        arrays = (np.asarray(rows.Scans)[:n].copy(), np.asarray(rows.Lengths)[:n].copy(),
                  np.asarray(rows.Frames, dtype=np.int64)[:n].copy(), np.asarray(rows.RT)[:n].copy(),
                  np.asarray(rows.Signal, dtype=np.float32)[:n].copy())
        self.store.scans = arrays[0].tolist()
        return info, arrays

    def sum(self, selected, frames, points, include_tic):
        """Pin contiguous arrays through the synchronous call, never reuse a partial accumulator."""
        if not self.store.matches(frames):
            raise ValueError(f"RAW changed while processing {self.store.path.name}.")
        try:
            grid = np.require(build_orbitrap_grid(mz_range=frames.bounds, resolution_200=frames.resolution,
                                                   points_per_fwhm=points), dtype=np.float64,
                              requirements=["C", "A"])
            if grid.ndim != 1 or grid.size < 2:
                return None
            total = np.zeros_like(grid)
            kernel = ct.cast(_resample._lib.resample_add, ct.c_void_p).value
            # The arrays and CDLL stay alive for all producers and the sole ordered consumer.
            # The managed call joins every worker before returning, including on failure.
            tic = self.pipeline.Sum(self.manager, self.store.scans, selected, bool(include_tic),
                                    self.workers, grid.ctypes.data, grid.size, total.ctypes.data, kernel)
            if len(tic) != (len(self.store.scans) if include_tic else 0):
                return None
            return grid, total.astype(np.float32), np.asarray(tic).copy() if include_tic else None
        except Exception:
            log.debug("Retrying profile sum with the separate reader", exc_info=True)
            return None


def open_reference(lifetime, store, workers, targets, ppm, *, isolated=False):
    """Return the shared reader, record, EIC and metadata, or leave a clean V5 fallback."""
    if (os.name != "nt" or ct.sizeof(ct.c_void_p) != 8 or _resample._lib is None
            or getattr(oms, "__version__", "") != "3.5.0" or not store.version[0]
            or not _CENTROIDS.is_file() or not _PROFILES.is_file() or store.file.exists()
            or not isinstance(targets, np.ndarray) or targets.shape != (1,)
            or not np.isfinite(targets[0]) or targets[0] <= 0 or not np.isfinite(ppm) or ppm <= 0):
        return None
    reader = None
    try:
        if disk_usage(store.file.parent).free < store.version[0] + 128 * 1024**2:
            return None
        if isolated:
            from ._reader_pool import pool, ProcessReader
            try:
                worker = pool.acquire()
                if worker is not None:
                    reader = ProcessReader(worker, store, workers)
                    info, data, meta = reader.read(targets, ppm)
                    lifetime.callback(reader.close)
                    return reader, info, data, meta
            except BaseException as error:
                if reader is not None:
                    reader.close()
                if not isinstance(error, Exception):
                    raise
                log.warning("Retrying %s in the main process", store.path.name, exc_info=True)
                store.scans, store.lengths, store.meta = [], [], None
                store.file.unlink(missing_ok=True)
                reader = None
        reader = SharedReader(store, workers, bindings())
        lifetime.callback(reader.close)
        info, data, meta = reader.read(targets, ppm)
        return reader, info, data, meta
    except Exception:
        log.debug("Retrying with the separate reference reader", exc_info=True)
        if reader is not None:
            reader.close()
        store.scans, store.lengths, store.meta = [], [], None
        store.file.unlink(missing_ok=True)
        return None

