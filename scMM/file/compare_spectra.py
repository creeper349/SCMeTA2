"""Lossless, one-to-one alignment of native cell centroid spectra."""
from __future__ import annotations

from heapq import heappop, heappush
from typing import Sequence

import numpy as np

from .cell_spectrum import CellSpectrum


def _split_conflicts(mass, upper, owner):
    """Partition one ambiguous interval, considering closest pairs first.

    Each left endpoint contributes a monotonically increasing sequence of
    distances. Keep just its next edge in the heap, not a dense distance matrix.
    Roots are always the leftmost peak. Tracking the rightmost peak and the set
    of occupied spectra makes both merge constraints independent of path length.
    """
    size = len(mass)
    parent = list(range(size))
    end = parent.copy()
    occupied = [1 << int(row) for row in owner]
    all_rows = 0
    for row in occupied:
        all_rows |= row

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = []

    def enqueue(i, j):
        if j < size and mass[j] <= upper[i] and occupied[root(i)] != all_rows:
            heappush(edges, ((mass[j] - mass[i]) / mass[i], i, j))

    for i in range(size - 1):
        enqueue(i, i + 1)
    while edges:
        _, i, j = heappop(edges)
        a, b = root(i), root(j)
        if not occupied[a] & occupied[b]:
            left, right = min(a, b), max(a, b)
            last = max(end[left], end[right])
            if mass[last] <= upper[left]:
                parent[right] = left
                end[left] = last
                occupied[left] |= occupied[right]
        enqueue(i, j + 1)
    return np.fromiter((root(i) for i in range(size)), dtype=np.intp, count=size)


def _groups(mass, owner, n_rows, ppm):
    # A gap beyond tolerance splits independent intervals. Most intervals fit
    # the bound as a whole and contain no repeated row, so align them in bulk.
    upper = mass + mass * (ppm * 1e-6)
    starts = np.r_[0, 1 + np.flatnonzero(mass[1:] > upper[:-1])]
    stops = np.r_[starts[1:], len(mass)]
    interval = np.repeat(np.arange(len(starts)), stops - starts)
    conflicts = mass[stops - 1] > upper[starts]
    keys = np.sort(interval * n_rows + owner)
    conflicts[keys[1:][keys[1:] == keys[:-1]] // n_rows] = True
    groups = starts[interval]
    for k in np.flatnonzero(conflicts):
        section = slice(starts[k], stops[k])
        groups[section] = starts[k] + _split_conflicts(mass[section], upper[section], owner[section])
    return groups


def align_spectra(spectra: Sequence[CellSpectrum], *, ppm=10.0, subtract=False):
    """Return the sorted mean m/z axis, intensities, and exact observed masses.

    A column contains at most one peak per spectrum. Its full m/z range must
    satisfy max <= min + min * ppm / 1e6, inclusive. In competing assignments
    prefer the closest relative pair first, breaking ties by m/z, then source
    file and scan. This is a deterministic greedy rule, not global assignment.
    Unmatched peaks remain on the union axis. Missing values in each row are
    0 for intensity and NaN for observed m/z, including after subtraction.
    No rescaling, interpolation or filtering of zero-height peaks is performed.
    """
    spectra = tuple(spectra)
    n_rows = len(spectra)
    if n_rows < 2:
        raise ValueError("请选择至少两个细胞进行谱图比较。")
    ppm = float(ppm)
    if not np.isfinite(ppm) or ppm < 0:
        raise ValueError("ppm 容差必须为有限的非负数。")

    axes, signals = [], []
    for spectrum in spectra:
        mass = np.asarray(spectrum.mz, dtype=np.float64)
        if mass.ndim != 1 or not np.isfinite(mass).all() or (mass <= 0).any():
            raise ValueError("质心谱的 m/z 必须为正的有限数值。")
        if subtract:
            if spectrum.background is None or spectrum.corrected is None:
                raise ValueError("所选细胞缺少背景谱，请取消扣背景或重新选择。")
            background = np.asarray(spectrum.background, dtype=np.float64)
            if background.shape != mass.shape or not np.isfinite(background).all():
                raise ValueError("所选细胞的背景谱不完整。")
        height = np.asarray(spectrum.corrected if subtract else spectrum.intensity, dtype=np.float64)
        if height.shape != mass.shape or not np.isfinite(height).all():
            raise ValueError("每个 m/z 必须有对应的有限强度值。")
        axes.append(mass)
        signals.append(height)

    # The canonical secondary order is independent of selected row order and
    # of the raw/corrected toggle. Preserve original row numbers for output.
    order = sorted(range(n_rows), key=lambda k: (spectra[k].source_file, spectra[k].scan, axes[k].tobytes()))
    mass = np.concatenate([axes[k] for k in order])
    height = np.concatenate([signals[k] for k in order])
    owner = np.repeat(order, [len(axes[k]) for k in order])
    if not len(mass):
        return mass, np.zeros((n_rows, 0)), np.full((n_rows, 0), np.nan)
    sort = np.argsort(mass, kind="stable")
    mass, height, owner = mass[sort], height[sort], owner[sort]
    groups = _groups(mass, owner, n_rows, ppm)

    # Average offsets from the leftmost member: identical masses stay exact.
    roots, cols, counts = np.unique(groups, return_inverse=True, return_counts=True)
    centers = mass[roots] + np.bincount(cols, weights=mass - mass[groups]) / counts
    order = np.argsort(centers, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    cols = rank[cols]
    intensity = np.zeros((n_rows, len(order)), dtype=np.float64)
    observed = np.full_like(intensity, np.nan)
    intensity[owner, cols] = height
    observed[owner, cols] = mass
    return centers[order], intensity, observed
