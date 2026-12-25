"""Batched Thermo RAW access for the processing graph, local to one file worker."""
from functools import lru_cache
import logging
import os

import numpy as np
import pyopenms as oms

from .thermo_raw import _assembly_directory, _load_api, _timestamp


@lru_cache(maxsize=2)
def _reader_type(v12=False):
    from ._build_thermo import build_reader

    _load_api()
    import clr
    clr.AddReference(str(build_reader(_assembly_directory(), v12=v12)))
    if v12:
        from Scmeta.V12.Raw import Reader
    else:
        from Scmeta.Raw import Reader
    return Reader


def open_batch(path, *, centroids, report, reference=None, workers=1):
    if os.name != "nt" or os.getenv("SCMM_RAW_READER", "").lower() == "python":
        return None
    source = str(path.resolve())
    if os.getenv("SCMM_V12", "1").lower() not in {"0", "false", "off"}:
        targets, ppm = reference if centroids and reference is not None else ([], 0.)
        targets = np.asarray(targets, dtype=np.float64)
        if targets.ndim != 1 or not np.all(np.isfinite(targets) & (targets > 0)) or not (np.isfinite(ppm) and ppm >= 0):
            targets, ppm = np.empty(0), 0.
        try:
            reader = _reader_type(v12=True)(source, int(workers), targets.tolist(), float(ppm))
        except Exception as exc:
            message = f"C# V12 RAW reader unavailable, using classic reader: {exc}"
            logging.warning(message)
            report(0., message)
        else:
            return RawExperiment(reader, path, centroids, report, reference=(targets, ppm) if targets.size else None)
    try:
        reader = _reader_type()
    except Exception as exc:
        message = f"C# RAW reader unavailable, using Python: {exc}"
        logging.warning(message)
        report(0., message)
        return None
    return RawExperiment(reader(source), path, centroids, report)


def _peaks(batch, prefix):
    offsets = np.asarray(getattr(batch, prefix + "Offsets"))
    mz = np.asarray(getattr(batch, prefix + "Mz"))
    signal = np.asarray(getattr(batch, prefix + "I"))
    return [(mz[a:b], signal[a:b]) for a, b in zip(offsets[:-1], offsets[1:])]


class RawExperiment:
    """Index the scans once. Keep centroid rows and read Profile blocks on demand."""

    def __init__(self, reader, path, centroids, report, *, reference=None):
        self.reader = reader
        self.centroids = {}
        self.has_tables = centroids
        self.need_profile = not centroids
        self._v12 = hasattr(reader, "ReadIndex")
        self._retried = False
        self._lite_count = self._profile_workers = self._index_workers = 0
        self._reference = None
        self._pending_tic = None
        try:
            self.metadata = {
                "name": path.stem, "source_file": path.name, "path": str(path.resolve()),
                "converted_from_raw": False, "timestamp": _timestamp(reader.CreationDate),
                "instrument": reader.Model or reader.Name, "raw_reader": "Thermo RawFileReader",
                "thermo_first_scan": reader.First, "thermo_last_scan": reader.Last,
                "raw_backend": "C# batch",
            }
            parts = {k: [] for k in ("Numbers", "Levels", "Polarity", "Rt", "IsCentroid")}
            total = reader.Last - reader.First + 1
            done = 0
            signals = []
            for block in self._index(centroids):
                for key in parts:
                    parts[key].append(np.asarray(getattr(block, key)))
                if self._v12 and reference is not None:
                    if block.Reference is None:
                        reference = None
                    else:
                        signals.append(np.asarray(block.Reference))
                done += len(block.Numbers)
                report(.35 * done / total, f"{path.name} · C# RAW · {done}/{total}")
            self.numbers, self.levels, self.polarity, self.rt, self.types = (
                np.concatenate(chunks) for chunks in parts.values()
            )
            self.tic = np.full(len(self.numbers), np.nan)
            if self._v12:
                if reference is not None:
                    targets, ppm = reference
                    self._reference = (targets.copy(), ppm, np.concatenate(signals).reshape(len(self.numbers), len(targets)))
                report(.35, f"{path.name}{self.reader_status}")
        except BaseException:
            self.close()
            raise

    def _read_v12(self, operation, *args):
        try:
            return operation(*args)
        except Exception as exc:
            path = self.metadata["path"]
            logging.warning("RAW V12 read failed for %s, retrying this block with the classic reader: %s", path, exc)
            self.close()
            self.reader = _reader_type()(path)
            self._v12 = False
            self._retried = True
            self._reference = None
            return None

    def _index(self, centroids):
        for first in range(self.reader.First, self.reader.Last + 1, 512):
            last = min(first + 511, self.reader.Last)
            block = self._read_v12(self.reader.ReadIndex, first, last, centroids) if self._v12 else None
            if self._v12:
                self._lite_count += block.LiteCount
                self._index_workers = max(self._index_workers, block.Workers)
            else:
                block = self.reader.Read(first, last, centroids, False, False)
            if centroids:
                self.centroids.update(zip(np.asarray(block.Numbers), _peaks(block, "" if self._v12 else "Centroid")))
            yield block

    def set_worker_limit(self, count):
        """Apply the next node's limit without reopening the file or discarding its index."""
        if self._v12 and hasattr(self.reader, "WorkerLimit"):
            self.reader.WorkerLimit = count

    @property
    def reader_status(self):
        if not self._v12:
            return " · C# V12 → C# batch" if self._retried else " · C# batch"
        return (f" · C# V12 · lite={self._lite_count}/{len(self.numbers)} · inline={int(self._reference is not None)}"
                f" · index ×{self._index_workers} · Profile ×{self._profile_workers}")

    def inline_reference(self, targets, ppm):
        """Return full-file rows only for the exact target order and ppm used at index time."""
        if self._reference is not None:
            masses, tolerance, signal = self._reference
            if ppm == tolerance and np.array_equal(targets, masses):
                return signal
        return None

    def centroid_peaks(self, number):
        if not self.has_tables:
            for _ in self._index(True):
                pass
            self.has_tables = True
        x, y = self.centroids[number]
        return (x, y) if len(x) else None

    def getNrSpectra(self):
        return len(self.numbers)

    size = getNrSpectra

    def _blocks(self, indices, ms_level, include_ms2, rt_range):
        ids = np.asarray(indices, dtype=np.intp)
        valid = self.levels[ids] == ms_level
        if include_ms2:
            valid |= self.levels[ids] == 2
        if rt_range is not None:
            valid &= (self.rt[ids] >= rt_range[0]) & (self.rt[ids] <= rt_range[1])
        ids = ids[valid]
        for start in range(0, len(ids), 128):
            yield _ProfileBlock(self, ids[start:start + 128])

    def iter_spectra(self, indices, ms_level, include_ms2, rt_range):
        for block in self._blocks(indices, ms_level, include_ms2, rt_range):
            for row, index in enumerate(block.ids):
                yield int(index), _Scan(block, row, int(index))

    def _tic_blocks(self, include_ms2, frame_range, rt_range):
        indices = range(self.getNrSpectra())
        if frame_range is not None:
            indices = indices[int(np.ceil(frame_range[0])):int(frame_range[1])+1]
        return self._blocks(indices, 1, include_ms2, rt_range)

    def start_tic(self, selected, threads, *, include_ms2, frame_range, rt_range):
        """Decode only the complement of the summed scans using a separate RAW reader."""
        if not self._v12 or self._pending_tic is not None or not selected:
            return False
        from concurrent.futures import ThreadPoolExecutor

        ids = np.fromiter((i for block in self._tic_blocks(include_ms2, frame_range, rt_range)
                           for i in block.ids if i not in selected and np.isnan(self.tic[i])), dtype=np.intp)
        if not len(ids):
            return False
        numbers = self.numbers[ids]
        reader_type = _reader_type(v12=True)

        def fetch():
            reader = reader_type(self.metadata["path"], threads, [], 0.)
            try:
                batch = reader.ReadProfiles(numbers.tolist(), False)
                if not np.array_equal(np.asarray(batch.Numbers), numbers):
                    raise RuntimeError("The scan list changed while reading RAW data.")
                return np.asarray(batch.Tic).copy()
            finally:
                reader.Dispose()

        pool = ThreadPoolExecutor(1, thread_name_prefix="scmeta-tic")
        self._pending_tic = pool, pool.submit(fetch), ids
        return True

    def finish_tic(self):
        if self._pending_tic is None:
            return
        pool, future, ids = self._pending_tic
        self._pending_tic = None
        try:
            self.tic[ids] = future.result()
        except Exception:
            logging.exception("TIC prefetch failed. Retrying missing scans on demand.")
        finally:
            pool.shutdown()

    def prefetch_tic(self, include_ms2, *, frame_range, rt_range):
        self.finish_tic()
        for block in self._tic_blocks(include_ms2, frame_range, rt_range):
            block.read(False)

    def release_batch_buffers(self):
        """Release spent CLR profile batches before allocating a large feature matrix."""
        from System import GC

        GC.Collect()

    def close(self):
        self.finish_tic()
        if self.reader is not None:
            self.reader.Dispose()
            self.reader = None


class _ProfileBlock:
    def __init__(self, experiment, ids):
        self.exp = experiment
        self.ids = ids
        self.peaks = None

    def read(self, profile):
        ids = self.ids
        if not profile:
            ids = ids[np.isnan(self.exp.tic[ids])]
        if not len(ids):
            return
        scans = self.exp.numbers[ids]
        numbers = scans.tolist()
        batch = self.exp._read_v12(self.exp.reader.ReadProfiles, numbers, profile) if self.exp._v12 else None
        if self.exp._v12:
            self.exp._profile_workers = max(self.exp._profile_workers, batch.Workers)
        else:
            batch = self.exp.reader.ReadSelected(numbers, False, profile, True)
        if not np.array_equal(np.asarray(batch.Numbers), scans):
            raise RuntimeError("The scan list changed while reading RAW data.")
        self.exp.tic[ids] = np.asarray(batch.Tic)
        if profile:
            self.peaks = _peaks(batch, "" if self.exp._v12 else "Profile")


class _Scan:
    """Spectrum methods used by frame selection, lockmass, summation and EIC."""

    __slots__ = ("block", "row", "index", "exp")

    def __init__(self, block, row, index):
        self.block, self.row, self.index = block, row, index
        self.exp = block.exp

    def getMSLevel(self):
        return int(self.exp.levels[self.index])

    def getRT(self):
        return float(self.exp.rt[self.index])

    def getType(self):
        types = oms.SpectrumSettings.SpectrumType
        return types.CENTROID if self.exp.types[self.index] else types.PROFILE

    def getNativeID(self):
        return f"controllerType=0 controllerNumber=1 scan={self.exp.numbers[self.index]}"

    def metaValueExists(self, key):
        return key == "thermo_scan_number"

    def getMetaValue(self, key):
        if not self.metaValueExists(key):
            raise KeyError(key)
        return int(self.exp.numbers[self.index])

    def getInstrumentSettings(self):
        settings = oms.InstrumentSettings()
        polarity = self.exp.polarity[self.index]
        if polarity:
            settings.setPolarity(oms.IonSource.Polarity.POSITIVE if polarity > 0 else oms.IonSource.Polarity.NEGATIVE)
        return settings

    def get_peaks(self):
        if self.block.peaks is None:
            self.block.read(True)
        return self.block.peaks[self.row]

    def size(self):
        return len(self.get_peaks()[0])

    def isSorted(self):
        x, _ = self.get_peaks()
        return bool(np.all(x[1:] >= x[:-1]))

    def calculateTIC(self):
        if np.isnan(self.exp.tic[self.index]):
            self.block.read(self.exp.need_profile)
        return float(self.exp.tic[self.index])
