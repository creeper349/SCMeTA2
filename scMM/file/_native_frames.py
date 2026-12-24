"""Run-local, lossless Thermo centroid replay for reference-first workflows."""
from contextlib import contextmanager
from pathlib import Path
from shutil import disk_usage

import numpy as np
import pandas as pd

from .io import _nearest_peak_signal
from ..util.parallel import batches, ordered_map, worker_count


def _version(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns


class NativeFrames:
    """One sequential file of float64 mass / float32 intensity pairs.

    Only the RAW scans actually visited by the reference EIC are saved. Never
    substitute vendor centroids for a profile required to form a summed spectrum.
    """
    def __init__(self, directory, index, path, source):
        self.file = Path(directory) / f"native-{index}.bin"
        self.source = source
        self.path = path
        self.version = _version(path)
        self.scans = []
        self.lengths = []
        self.meta = None

    @contextmanager
    def capture(self, read):
        # On low disk space, missing centroids or an unsupported scan, the
        # workflow simply retains its normal file-reading path.
        try:
            enough = disk_usage(self.file.parent).free >= self.version[0] + 128 * 1024**2
            stream = self.file.open("wb", buffering=1024 * 1024) if enough else None
        except OSError:
            stream = None
        if stream is None:
            yield read
            return
        valid = True

        def visit(number):
            nonlocal valid
            pair = read(number)
            if pair is None:
                valid = False
            if valid:
                mz, intensity = pair
                if (mz.dtype != np.float64 or intensity.dtype != np.float32
                        or mz.ndim != 1 or mz.shape != intensity.shape or not len(mz)
                        or not np.isfinite(mz).all() or np.any(mz[1:] < mz[:-1])):
                    valid = False
                else:
                    try:
                        stream.write(mz.tobytes())
                        stream.write(intensity.tobytes())
                    except OSError:
                        valid = False
                    self.scans.append(number)
                    self.lengths.append(len(mz))
            return pair

        try:
            yield visit
        finally:
            try:
                stream.close()
            except OSError:
                valid = False
            if not valid:
                self.scans.clear()
                self.lengths.clear()
                self.file.unlink(missing_ok=True)

    def ready(self, meta):
        if (not self.scans or len(meta) != len(self.scans)
                or self.file.stat().st_size != sum(self.lengths) * 12
                or self.version != _version(self.path)):
            return False
        self.meta = meta
        return True

    def matches(self, source):
        return self.source is source and self.version == _version(self.path)

    def selected_scans(self, ids):
        indices = self.meta.index.get_indexer(sorted(ids))
        if np.any(indices < 0):
            return None
        return [self.scans[i] for i in indices]

    def align(self, targets, ppm, *, collect_tic, progress_callback, parallel_workers):
        """Repeat the original nearest-centroid kernel without loading profiles."""
        targets = np.asarray(targets, dtype=np.float64)
        if targets.ndim != 1 or not targets.size or not np.isfinite(targets).all() or np.any(targets <= 0):
            raise ValueError("Centroid EIC requires positive, finite target masses and ppm tolerance.")
        n = len(self.lengths)
        x = np.empty((n, targets.size), dtype=np.float32)

        def rows(stream):
            for row, length in enumerate(self.lengths):
                data = stream.read(12 * length)
                yield (row, np.frombuffer(data, dtype=np.float64, count=length),
                       np.frombuffer(data, dtype=np.float32, count=length, offset=8 * length))

        def align_block(block):
            for i, mass, height in block:
                x[i] = _nearest_peak_signal(mass, height, targets, ppm)
            return block[-1][0] + 1

        from ._native_match import align_cached
        workers = worker_count(parallel_workers)
        if not align_cached(self.file, self.lengths, targets, ppm, x, workers, progress_callback):
            with self.file.open("rb", buffering=1024 * 1024) as stream:
                for end in ordered_map(align_block, batches(rows(stream), 24), workers):
                    if progress_callback is not None:
                        progress_callback(end / n)
        meta = self.meta.copy(deep=False)
        if not collect_tic and "tic" in meta:
            meta = meta.drop(columns="tic")
        data = pd.DataFrame(x, index=meta.index.copy(), columns=targets)
        data.index.name = "frame"
        return data, meta

