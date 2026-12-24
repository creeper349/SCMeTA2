"""Lossless display transport for the virtual matrix. Never modifies the AnnData."""
import zlib

import numpy as np


def _metadata(series):
    return series.astype(object).where(series.notna(), None).tolist()


def matrix_payload(data, x, obs_key, var_key, request):
    """Send the first window quickly. Only preload bounded in-memory matrices."""
    nr, nc = data.n_obs, data.n_vars
    preload = (isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)
               and x.dtype.kind == "f" and x.itemsize in (4, 8)
               and 0 < x.nbytes <= 40 * 1024**2 and nr + nc <= 100_000)
    full = preload and request.get("full") is True
    row = 0 if full else min(max(0, int(request.get("row", 0))), max(0, nr - 1))
    col = 0 if full else min(max(0, int(request.get("col", 0))), max(0, nc - 1))
    rows = slice(row, nr if full else row + 256)
    cols = slice(col, nc if full else col + 64)
    result = dict(
        nrows=nr, ncols=nc, row=row, col=col, preload=preload,
        observations=_metadata(data.obs[obs_key].iloc[rows]) if obs_key else data.obs_names[rows].tolist(),
        annotations=_metadata(data.var[var_key].iloc[cols]) if var_key else [""] * len(data.var_names[cols]),
        cell_ids=data.obs_names[rows].tolist(), features=data.var_names[cols].tolist(),
        ticket=request.get("ticket", 0),
    )
    if full:
        # Streamlit's binary argument avoids JSON rounding and Base64 expansion.
        array = np.ascontiguousarray(x, dtype=x.dtype.newbyteorder("<"))
        result.update(packed=zlib.compress(memoryview(array).cast("B"), 1), itemsize=x.itemsize)
    else:
        block = x[rows, cols]
        if hasattr(block, "toarray"):
            block = block.toarray()
        values = np.asarray(block, dtype=float)
        result["values"] = np.where(np.isfinite(values), values, None).tolist()
    return result

