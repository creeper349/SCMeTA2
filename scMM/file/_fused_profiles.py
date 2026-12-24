"""Obtain exact MS1 TIC and confirmed-frame profile sum from one RAW read."""
from contextlib import closing
import logging
from pathlib import Path

import numpy as np
import pyopenms as oms

from . import _resample
from .io import build_orbitrap_grid
from .thermo_raw import _load_api
from ..util.parallel import ordered_map, worker_count

_DLL = Path(__file__).with_name("SCMeTA.FusedProfiles.dll")


def fused_profile_sum(path, all_scans, selected_scans, bounds, resolution, points, workers, progress):
    """Return grid, summed intensity, TIC or None to retry the original path."""
    n = len(all_scans)
    if (not n or not len(selected_scans) or _resample._lib is None or not _DLL.is_file()
            or getattr(oms, "__version__", "") != "3.5.0"):
        return None
    try:
        _load_api()
        import clr
        clr.AddReference(str(_DLL.resolve()))
        from SCMeTALocal.V5 import FusedReader
        grid = build_orbitrap_grid(mz_range=bounds, resolution_200=resolution,
                                   points_per_fwhm=points)
        total = np.zeros_like(grid, dtype=np.float64)
        tic = np.empty(n, dtype=np.float64)
        consumed = 0
        threads = min(16, worker_count(workers))
        reader = FusedReader(str(Path(path).resolve()), all_scans, selected_scans)
        try:
            def decode(first):
                return first, reader.Read(first, min(64, n-first))

            # Keep at most one block per worker in flight. Drain all jobs before
            # disposing the Thermo manager, including on a rejected spectrum.
            with closing(ordered_map(decode, range(0, n, 64), threads)) as blocks:
                for first, block in blocks:
                    end = min(n, first+64)
                    tic[first:end] = np.asarray(block.TIC)
                    mass, height = block.Mass, block.Height
                    for i in range(block.Count):
                        status = _resample.add_spectrum(
                            grid, np.asarray(mass[i]), np.asarray(height[i]), total)
                        if status < 0:
                            return None
                        consumed += status
                    if progress is not None:
                        progress(end / n)
        finally:
            reader.Dispose()
        if consumed:
            return grid, total.astype(np.float32), tic
    except Exception:
        logging.getLogger(__name__).debug("Retrying separate RAW reads", exc_info=True)
    return None
