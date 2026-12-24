"""Parallel profile reads with a single deterministic accumulation order."""
import logging
from pathlib import Path
import numpy as np

from .io import build_orbitrap_grid
from . import _resample
from .thermo_raw import _load_api

_DLL = Path(__file__).with_name("SCMeTA.ParallelProfiles.dll")


def ordered_profile_sum(path, scans, bounds, resolution, points, workers, progress):
    if workers < 2 or len(scans) < 32 or _resample._lib is None or not _DLL.exists():
        return None
    try:
        _load_api()
        import clr
        clr.AddReference(str(_DLL.resolve()))
        from SCMeTALocal.V4 import ProfileBatch
        grid = build_orbitrap_grid(mz_range=bounds, resolution_200=resolution,
                                   points_per_fwhm=points)
        total = np.zeros_like(grid, dtype=np.float64)
        consumed = 0
        threads = min(4, workers, max(1, len(scans)//32))
        reader = ProfileBatch(str(path.resolve()), scans, threads)
        try:
            chunk = min(64, threads * 12)
            for first in range(0, len(scans), chunk):
                length = min(len(scans)-first, chunk)
                reader.Read(first, length)
                mass, intensity = reader.Mass, reader.Height
                for i in range(length):
                    status = _resample.add_spectrum(grid, np.asarray(mass[i]),
                                                    np.asarray(intensity[i]), total)
                    if status < 0:
                        return None
                    consumed += status
                progress((first+length) / len(scans))
        finally:
            reader.Dispose()
        if consumed:
            return grid, total.astype(np.float32)
    except Exception:
        logging.getLogger(__name__).debug("Falling back to standard RAW summation", exc_info=True)
    return None

