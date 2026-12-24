"""Compare cell selections using original H5AD rows and feature order."""
import numpy as np
from scipy import sparse


# About 8 MiB of float64 values. Median partitioning needs at least one full column.
_BLOCK_SIZE = 1 << 20


def _selected_rows(data, groups, n_obs, active_only):
    mask = None
    if active_only:
        keep = getattr(data, "cell_keep_mask", None)
        if not callable(keep):
            raise ValueError("当前数据没有可用的细胞筛选信息。")
        mask = np.asarray(keep())
        if mask.shape != (n_obs,) or mask.dtype.kind != "b":
            raise ValueError("细胞筛选掩码与原始行号不匹配。")
    try:
        groups = list(groups)
    except TypeError as exc:
        raise ValueError("请提供细胞群行号列表。") from exc
    if not groups:
        raise ValueError("请至少选择一个细胞群。")

    selected = []
    for i, group in enumerate(groups, 1):
        try:
            rows = np.asarray(group)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"第 {i} 组细胞行号格式无效。") from exc
        if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
            raise ValueError(f"第 {i} 组需要一维整数行号。")
        if rows.size and (rows.min() < 0 or rows.max() >= n_obs):
            raise ValueError(f"第 {i} 组细胞行号超出矩阵范围，请重新圈选。")
        rows = np.unique(rows.astype(np.intp, copy=False))
        if mask is not None:
            rows = rows[mask[rows]]
        if not rows.size:
            raise ValueError(f"第 {i} 组没有可用细胞，请检查圈选和筛选条件。")
        selected.append(rows)
    return selected


def _row_blocks(matrix, rows, normalize, *, raw_mean):
    width = matrix.shape[1]
    step = max(1, _BLOCK_SIZE // width)
    for pos in range(0, len(rows), step):
        # Advanced row indexing provides an independent copy, safe for in-place scaling.
        part = matrix[rows[pos:pos + step], :]
        if sparse.issparse(part):
            part = part.astype(np.float64, copy=False)
            part.sum_duplicates()
            values = part.data
        else:
            part = np.asarray(part, dtype=None if raw_mean and not pos else np.float64)
            values = part
        if not np.isfinite(values).all():
            raise ValueError("选中细胞的强度含缺失值或无穷值，请检查原始数据。")
        if normalize and np.any(values < 0):
            raise ValueError("强度含负数，不能按总强度归一化，请检查原始数据层。")
        yield pos, part


def _totals(part):
    totals = np.asarray(part.sum(axis=1, dtype=np.float64)).ravel()
    if not np.isfinite(totals).all():
        raise ValueError("细胞总强度超出计算范围。")
    totals[totals == 0] = 1.0  # Zero rows stay zero, still counting towards both denominators.
    return totals


def _median_tile(matrix, rows, cols):
    if not sparse.issparse(matrix):
        return np.asarray(matrix[rows, cols], dtype=np.float64)
    # CSR fancy indexing can copy every selected row before applying the column slice.
    # Bound that intermediate too, even for a very narrow output tile.
    step = max(1, _BLOCK_SIZE // matrix.shape[1])
    result = np.empty((len(rows), cols.stop - cols.start), dtype=np.float64)
    for pos in range(0, len(rows), step):
        result[pos:pos + step] = matrix[rows[pos:pos + step], cols].toarray()
    return result


def _summarize(matrix, rows, statistic, normalize, intensity, detected):
    width = matrix.shape[1]
    # Large medians are partitioned by feature. Row totals must still include every feature.
    tiled = statistic == "median" and len(rows) * width > _BLOCK_SIZE
    totals = np.empty(len(rows)) if normalize and tiled else None
    raw_mean = statistic == "mean" and not normalize
    for pos, part in _row_blocks(matrix, rows, normalize, raw_mean=raw_mean):
        is_sparse = sparse.issparse(part)
        if is_sparse:
            detected += np.asarray((part > 0).sum(axis=0)).ravel()
        else:
            detected += np.count_nonzero(part > 0, axis=0)
        if tiled:
            if normalize:
                totals[pos:pos + part.shape[0]] = _totals(part)
            continue
        if statistic == "median" and is_sparse:
            part = part.toarray()
            is_sparse = False
        if normalize:
            denom = _totals(part)
            if is_sparse:
                part = part.tocsr()
                part.data /= np.repeat(denom, np.diff(part.indptr))
                part.data *= 1e6
            else:
                part /= denom[:, None]
                part *= 1e6
        if statistic == "mean":
            if is_sparse:
                intensity += np.asarray(part.sum(axis=0)).ravel()
            else:
                # Seed each block with the previous subtotal to retain the original
                # row-by-row float64 summation order across chunk boundaries.
                if pos:
                    part[0] += intensity
                intensity[:] = part.sum(axis=0, dtype=np.float64)
        else:
            intensity[:] = np.median(part, axis=0, overwrite_input=True)

    if statistic == "mean":
        intensity /= len(rows)
    elif tiled:
        step = max(1, _BLOCK_SIZE // len(rows))
        for start in range(0, width, step):
            cols = slice(start, min(start + step, width))
            part = _median_tile(matrix, rows, cols)
            if normalize:
                part /= totals[:, None]
                part *= 1e6
            intensity[cols] = np.median(part, axis=0, overwrite_input=True)
    detected /= len(rows)


def summarize_groups(data, groups, *, statistic="mean", normalize=False, active_only=False):
    """Return m/z, group intensities, positive fractions and sorted unique rows.

    Groups are independent and may overlap. The raw layer takes precedence over X.
    Per-cell normalization scales all features to a sum of 1e6, retaining all-zero
    rows. Only the cell filter is applied when requested, never the feature filter.
    """
    if not isinstance(statistic, str) or statistic not in ("mean", "median"):
        raise ValueError("汇总方式只支持均值 mean 或中位数 median。")
    if not all(isinstance(x, (bool, np.bool_)) for x in (normalize, active_only)):
        raise ValueError("归一化和筛选选项必须为布尔值。")
    layers = getattr(data, "layers", None) or {}
    matrix = layers["raw"] if "raw" in layers else getattr(data, "X", None)
    dtype = getattr(matrix, "dtype", None)
    if (getattr(matrix, "ndim", None) != 2 or 0 in matrix.shape
            or dtype is None or dtype.kind not in "iuf"):
        raise ValueError("需要非空的二维数值强度矩阵。")
    if sparse.issparse(matrix) and matrix.format not in ("csr", "csc"):
        matrix = matrix.tocsr()
    try:
        mz = np.array(data.var["mz"], dtype=np.float64, copy=True)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("特征表需要数值型 mz 列。") from exc
    if mz.shape != (matrix.shape[1],) or not np.isfinite(mz).all():
        raise ValueError("特征 mz 缺失或与矩阵列数不符。")
    used = _selected_rows(data, groups, matrix.shape[0], active_only)
    intensities = np.zeros((len(used), len(mz)), dtype=np.float64)
    detection = np.zeros_like(intensities)
    for i, rows in enumerate(used):
        _summarize(matrix, rows, statistic, normalize, intensities[i], detection[i])
    return mz, intensities, detection, used

