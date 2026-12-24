"""Rank tests for selected cell populations, with explicit replicate units."""
from itertools import combinations
from numbers import Integral

import numpy as np
import pandas as pd
from scipy import sparse, stats

from scMM.group_comparison import _median_tile, _row_blocks, _selected_rows, _totals, summarize_groups


def _pairs(count, requested):
    if count < 2:
        raise ValueError("显著性检验至少需要两个细胞群。")
    if requested is None:
        return list(combinations(range(count), 2))
    try:
        pairs = [tuple(p) for p in requested]
    except TypeError as exc:
        raise ValueError("请提供成对的细胞群编号。") from exc
    if not pairs:
        raise ValueError("请至少指定一对细胞群。")
    seen = set()
    for p in pairs:
        if len(p) != 2 or any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < count for i in p):
            raise ValueError("比较的细胞群编号无效或超出范围。")
        if p[0] == p[1] or frozenset(p) in seen:
            raise ValueError("不能比较同一群或重复指定同一对细胞群。")
        seen.add(frozenset(p))
    return [(int(a), int(b)) for a, b in pairs]


def _unit_groups(data, unit, groups):
    if not isinstance(unit, str) or unit not in getattr(data, "obs", {}):
        raise ValueError("请选择存在于细胞信息表中的独立样本字段。")
    labels = data.obs[unit]
    # Missing and blank names must never constitute a shared replicate.
    valid = labels.notna() & labels.astype("string").str.strip().ne("")
    codes, _ = pd.factorize(labels.where(valid), sort=True)
    result = []
    for rows in groups:
        ids = rows[codes[rows] >= 0]
        order = np.argsort(codes[ids], kind="stable")
        ids = ids[order]
        boundaries = np.flatnonzero(np.diff(codes[ids])) + 1
        result.append({codes[r[0]]: r for r in np.split(ids, boundaries) if len(r)})
    return result


def _eligible(a, b, groups, units, method):
    if np.intersect1d(groups[a], groups[b], assume_unique=True).size:
        return "两群含有相同细胞，请先去除重叠细胞。"
    if method == "cell":
        if min(len(groups[a]), len(groups[b])) < 2:
            return "每群至少需要两个细胞。"
    elif method == "paired":
        if len(units[a].keys() & units[b].keys()) < 2:
            return "配对检验至少需要两个同时包含两群细胞的有效样本。"
    elif units[a].keys() & units[b].keys():
        return "非配对检验要求两群样本独立，检测到共享样本。"
    elif min(len(units[a]), len(units[b])) < 2:
        return "非配对检验要求每群至少有两个独立样本。"
    return None


def _small_signed_rank(diff):
    # Exact two-sided sign permutations for tied absolute ranks / zeros, n <= 13.
    # Doubled ranks are integers, so tail boundaries have no floating-point ambiguity.
    n = len(diff)
    ranks = stats.rankdata(np.where(diff == 0, np.nan, np.abs(diff)), axis=0, nan_policy="omit")
    ranks = np.nan_to_num(2 * ranks).astype(np.int16)
    observed = (ranks * (diff > 0)).sum(axis=0)
    signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.int16)
    sums = signs @ ranks
    tail = np.minimum(observed, ranks.sum(axis=0) - observed)
    return np.minimum(1., 2 * (sums <= tail).mean(axis=0))


def _pvalues(x, y, paired):
    # SciPy's vectorized "auto" checks ties jointly. Split columns so one tied
    # feature cannot force an asymptotic test for an unrelated feature.
    width = max(1, 262144 // (len(x) + len(y)))
    if paired and len(x) <= 13:
        width = min(width, 256)
    if x.shape[1] > width:
        return np.concatenate([_pvalues(x[:, i:i+width], y[:, i:i+width], paired)
                               for i in range(0, x.shape[1], width)])
    p = np.ones(x.shape[1], dtype=np.float64)
    if paired:
        diff = x - y
        test = np.any(diff != 0, axis=0)
        if len(x) <= 50:
            ordered = np.sort(np.abs(diff), axis=0)
            ties = (ordered[0] == 0) | np.any(np.diff(ordered, axis=0) == 0, axis=0)
            tied = test & ties
            if tied.any():
                if len(x) <= 13:
                    p[tied] = _small_signed_rank(diff[:, tied])
                else:
                    p[tied] = stats.wilcoxon(diff[:, tied], axis=0, alternative="two-sided",
                                               zero_method="wilcox", correction=False).pvalue
            test &= ~ties
        if test.any():
            p[test] = stats.wilcoxon(diff[:, test], axis=0, alternative="two-sided",
                                      zero_method="wilcox", correction=False).pvalue
    else:
        test = (np.minimum(x.min(axis=0), y.min(axis=0)) != np.maximum(x.max(axis=0), y.max(axis=0)))
        # Avoid the quadratic exact distribution on very unbalanced large cell samples.
        if min(len(x), len(y)) <= 8 and max(len(x), len(y)) <= 2048:
            ordered = np.sort(np.concatenate((x, y)), axis=0)
            exact = ~np.any(np.diff(ordered, axis=0) == 0, axis=0)
            if exact.any():
                p[exact] = stats.mannwhitneyu(x[:, exact], y[:, exact], axis=0, method="exact",
                                              alternative="two-sided").pvalue
            test &= ~exact
        if test.any():
            p[test] = stats.mannwhitneyu(x[:, test], y[:, test], axis=0, method="asymptotic",
                                         alternative="two-sided", use_continuity=True).pvalue
    if not np.isfinite(p).all():
        raise ValueError("存在无法计算的检验结果，请检查所选数据。")
    return p


def _cell_totals(matrix, rows, normalize):
    totals = np.empty(len(rows)) if normalize else None
    for pos, part in _row_blocks(matrix, rows, normalize, raw_mean=not normalize):
        if not normalize and np.any((part.data if sparse.issparse(part) else part) < 0):
            raise ValueError("原始强度含负数，不能计算强度比。")
        if normalize:
            totals[pos:pos + part.shape[0]] = _totals(part)
    return totals


def _cell_tests(matrix, left, right, totals_a, totals_b):
    n = matrix.shape[1]
    mean_a, mean_b, p = np.empty((3, n))
    # Bound temporary rank arrays, even when comparing all cells at once.
    width = max(1, 262144 // (len(left) + len(right)))
    for start in range(0, n, width):
        cols = slice(start, min(start + width, n))
        x = _median_tile(matrix, left, cols)
        y = _median_tile(matrix, right, cols)
        if totals_a is not None:
            x /= totals_a[:, None]
            y /= totals_b[:, None]
            x *= 1e6
            y *= 1e6
        mean_a[cols] = x.mean(axis=0)
        mean_b[cols] = y.mean(axis=0)
        p[cols] = _pvalues(x, y, False)
    return mean_a, mean_b, p


def _effects(x, y):
    if not np.isfinite([x, y]).all() or (x < 0).any() or (y < 0).any():
        raise ValueError("均值含负数或非有限值，无法计算强度比。")
    one_zero = (x == 0) ^ (y == 0)
    fill = np.zeros_like(x)
    if one_zero.any():
        values = np.concatenate([x, y])
        fill[one_zero] = max(values[values > 0].min() / 2, np.nextafter(0., 1.))
    # Two zeros have a neutral effect. Positive values are never shifted.
    a = np.where(x == 0, fill, x)
    b = np.where(y == 0, fill, y)
    both_zero = (x == 0) & (y == 0)
    a[both_zero] = b[both_zero] = 1.
    return np.log2(a) - np.log2(b), fill


def population_tests(data, groups, *, method="paired", unit="source_file", normalize=False, pairs=None):
    """Compare original, zero-based row selections using the raw layer, or X.

    Paired and unpaired tests weight each nonmissing sample equally after averaging
    its cells. Paired means use only matched samples. Cell tests are exploratory.
    Per-cell normalization includes all features, even when feature filters exist.
    log2fc is log2(A/B). A lone zero takes half the pair's smallest positive
    feature mean, recorded as pseudocount. Two zeros have a neutral effect.
    fdr adjusts within each pair and fdr_global over all tested pair-feature rows.
    Ineligible comparisons are listed in attrs["skipped"]. If none are valid, raise.
    """
    if not isinstance(method, str) or method not in ("paired", "unpaired", "cell"):
        raise ValueError("检验方式必须是 paired、unpaired 或 cell。")
    if not isinstance(normalize, (bool, np.bool_)):
        raise ValueError("归一化选项必须为布尔值。")
    layers = getattr(data, "layers", None) or {}
    matrix = layers["raw"] if "raw" in layers else getattr(data, "X", None)
    dtype = getattr(matrix, "dtype", None)
    if (getattr(matrix, "ndim", None) != 2 or 0 in matrix.shape
            or dtype is None or dtype.kind not in "iuf"):
        raise ValueError("需要非空的二维数值强度矩阵。")
    if sparse.issparse(matrix) and matrix.format not in ("csr", "csc"):
        matrix = matrix.tocsr()
    groups = _selected_rows(data, groups, matrix.shape[0], False)
    selections = _pairs(len(groups), pairs)
    try:
        mz = np.asarray(data.var["mz"], dtype=np.float64)
        names = np.asarray(data.var_names, dtype=str)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("需要特征名称和数值型 mz 列。") from exc
    if mz.shape != (matrix.shape[1],) or names.shape != mz.shape or not np.isfinite(mz).all():
        raise ValueError("特征名称或 mz 缺失或与矩阵列数不符。")
    if method != "cell" and len(getattr(data, "obs", [])) != matrix.shape[0]:
        raise ValueError("细胞信息表与强度矩阵行数不符。")
    units = None if method == "cell" else _unit_groups(data, unit, groups)
    valid, skipped = [], []
    needed = [set() for _ in groups]
    for a, b in selections:
        reason = _eligible(a, b, groups, units, method)
        if reason:
            skipped.append(dict(a=a, b=b, reason=reason))
            continue
        valid.append((a, b))
        if method == "paired":
            matched = units[a].keys() & units[b].keys()
            needed[a].update(matched)
            needed[b].update(matched)
    if not valid:
        raise ValueError("；".join(f"第 {s['a']+1} 组与第 {s['b']+1} 组：{s['reason']}" for s in skipped))

    cache, tables = {}, []
    for a, b in valid:
        if method == "cell":
            for i in (a, b):
                if i not in cache:
                    cache[i] = _cell_totals(matrix, groups[i], normalize)
            n_a, n_b = len(groups[a]), len(groups[b])
            ma, mb, p = _cell_tests(matrix, groups[a], groups[b], cache[a], cache[b])
        else:
            for i in (a, b):
                if i not in cache:
                    keys = [k for k in units[i] if method != "paired" or k in needed[i]]
                    rows = [units[i][k] for k in keys]
                    if not normalize:
                        _cell_totals(matrix, np.sort(np.concatenate(rows)), False)
                    means = summarize_groups(data, rows, normalize=normalize)[1]
                    cache[i] = pd.DataFrame(means, index=keys)
            x, y = cache[a], cache[b]
            if method == "paired":
                shared = x.index.intersection(y.index)
                x, y = x.loc[shared], y.loc[shared]
            n_a, n_b = len(x), len(y)
            x, y = x.to_numpy(), y.to_numpy()
            ma, mb = x.mean(axis=0), y.mean(axis=0)
            p = _pvalues(x, y, method == "paired")
        effect, offset = _effects(ma, mb)
        tables.append(pd.DataFrame(dict(
            a=a, b=b, feature_index=np.arange(len(mz)), feature_id=names, mz=mz,
            n_a=n_a, n_b=n_b, mean_a=ma, mean_b=mb, log2fc=effect, pseudocount=offset,
            p_value=p, fdr=stats.false_discovery_control(p, method="bh"),
        )))
    table = pd.concat(tables, ignore_index=True)
    table["fdr_global"] = stats.false_discovery_control(table.p_value.to_numpy(), method="bh")
    table.attrs["skipped"] = skipped
    return table

