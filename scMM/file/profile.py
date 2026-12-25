"""Prepare acquired frames on demand, without holding a dense profile for every scan."""
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import pyopenms as oms

from ..processing_graph import CENTROID_PROFILE_DEFAULTS


def frame_summary(path, centroid, profile, settings):
    detail = f"{Path(path).name} · Profile {profile} · Centroid → Profile {centroid}"
    if centroid:
        p = centroid_profile_settings(settings)
        detail += f" · {p['peak_shape']} / {p['intensity_mode']} / {p['resolution_model']}"
    return detail


def centroid_profile_settings(settings=None):
    p = {**CENTROID_PROFILE_DEFAULTS, **(settings or {})}
    if p["peak_shape"] not in {"gaussian", "lorentzian", "pseudo_voigt"} or p["intensity_mode"] not in {"apex", "area"}:
        raise ValueError(f"Unknown Centroid peak shape or intensity mode: {p['peak_shape']} / {p['intensity_mode']}")
    if p["resolution_model"] not in {"orbitrap", "constant", "custom"} or not -1 <= p["exponent"] <= 1:
        raise ValueError("Check the Centroid resolution model and exponent (−1 to 1).")
    if not (0 <= p["eta"] <= 1 and 1 <= p["radius"] <= 20 and 2 <= p["points_per_fwhm"] <= 20):
        raise ValueError("Check the Centroid peak mixture (0–1), radius (1–20) and points per FWHM (2–20).")
    return p


def orbitrap_resolution_at_mz(mz, resolution_200):
    return resolution_200 * np.sqrt(200.0 / mz)


def orbitrap_fwhm_at_mz(mz, resolution_200):
    return mz / orbitrap_resolution_at_mz(mz, resolution_200)


def is_centroid_scan(spectrum, resolution_200):
    types = oms.SpectrumSettings.SpectrumType
    kind = spectrum.getType()
    if kind == types.UNKNOWN and spectrum.size():
        mz, signal = spectrum.get_peaks()
        # A regular series including baseline samples is a profile, even for short scans.
        if mz.size >= 3 and np.any(signal <= 0):
            gaps = np.diff(mz)
            if gaps.min() > 0 and gaps.max() <= 1.05 * gaps.min():
                return False
        kind = oms.PeakTypeEstimator().estimateType(spectrum)
        if kind == types.UNKNOWN:
            # Short mzXML scans may contain only a few isolated ions.
            if not spectrum.isSorted():
                mz = np.sort(mz)
            widths = orbitrap_fwhm_at_mz((mz[1:] + mz[:-1]) / 2, resolution_200)
            return bool(np.all(np.diff(mz) > 3 * widths))
    return kind == types.CENTROID


@lru_cache(maxsize=4)
def _mass_grid(low, high, resolution, points, reference=200., exponent=.5, factor=1.):
    if not 0 < low < high or not all(math.isfinite(x) and x > 0 for x in
                                    (high, resolution, points, reference, factor)):
        raise ValueError("Check the m/z range, resolution, peak width and sampling density.")
    # Estimate the allocation before stepping through the grid, including custom resolution laws.
    scale = ((reference / low) ** exponent - (reference / high) ** exponent) / exponent if exponent else math.log(high / low)
    estimated = resolution * points * scale / factor
    if not math.isfinite(estimated) or estimated > 10_000_000:
        raise ValueError(f"Profile grid too dense ({estimated:,.0f} points). Reduce points per FWHM or narrow the m/z range.")
    grid = np.empty(int(estimated * 1.01) + 32, dtype=np.float64)
    mz = low
    index = 0
    while mz < high:
        grid[index] = mz
        mz += mz / (resolution * (reference / mz) ** exponent) * factor / points
        index += 1
    grid[index] = high
    grid = grid[:index + 1]
    grid.flags.writeable = False
    return grid


def build_orbitrap_grid(mz_range=(100., 1000.), resolution_200=70000., points_per_fwhm=5.):
    return _mass_grid(*map(float, mz_range), float(resolution_200), float(points_per_fwhm), 200., .5, 1.)


class FrameProfiles:
    """Use one mass axis per frame source. Only centroid scans need a new signal."""

    def __init__(self, bounds, resolution, settings, factors=None):
        self.bounds = tuple(map(float, bounds))
        self.resolution = float(resolution)
        self.options = centroid_profile_settings(settings)
        self.factors = factors or {}
        self.grid = None
        self.centroid_count = self.profile_count = 0

    def _prepare_grid(self):
        p = self.options
        self.exponent = {"orbitrap": .5, "constant": 0., "custom": p["exponent"]}[p["resolution_model"]]
        self.mix = {"gaussian": 0., "lorentzian": 1., "pseudo_voigt": p["eta"]}[p["peak_shape"]]
        self.grid = _mass_grid(*self.bounds, self.resolution, p["points_per_fwhm"],
                               p["reference_mz"], self.exponent, p["width_factor"])
        if p["intensity_mode"] == "area":
            self.weights = np.gradient(self.grid)
            self.weights[[0, -1]] *= .5

    def selected(self, frames):
        for frame_id, spectrum in frames:
            try:
                centroid = is_centroid_scan(spectrum, self.resolution)
                if centroid:
                    if self.grid is None:
                        self._prepare_grid()
                    self.centroid_count += 1
                else:
                    self.profile_count += 1
            except Exception as error:
                if hasattr(error, "add_note"):
                    error.add_note(f"有效质谱帧 · 谱图类型识别与网格设置 · frame_id={frame_id}")
                raise
            yield frame_id, spectrum, centroid

    def samples(self, frame_id, spectrum, centroid):
        mass, intensity = spectrum.get_peaks()
        divisor = self.factors.get(frame_id, 1.)
        if divisor != 1.:
            mass = mass / divisor
        if not centroid or not mass.size:
            return mass, intensity
        valid = np.isfinite(intensity) & (intensity != 0) & (mass >= self.bounds[0]) & (mass <= self.bounds[1])
        return self.grid, self._reconstruct(mass[valid], intensity[valid])

    def _reconstruct(self, mass, intensity):
        p = self.options
        grid = self.grid
        signal = np.zeros_like(grid)
        widths = mass / self.resolution * (mass / p["reference_mz"]) ** self.exponent * p["width_factor"]
        left = np.searchsorted(grid, mass - p["radius"] * widths)
        right = np.searchsorted(grid, mass + p["radius"] * widths, side="right")
        # Visit only the samples inside each peak. Peak tails add where supports overlap.
        for start in range(0, len(mass), 4096):
            part = slice(start, start + 4096)
            counts = right[part] - left[part]
            offsets = np.cumsum(counts) - counts
            ions = np.repeat(np.arange(len(counts)), counts)
            pos = np.arange(ions.size) + (left[part] - offsets)[ions]
            squared = ((grid[pos] - mass[part][ions]) / widths[part][ions]) ** 2
            kernel = np.exp((-4 * math.log(2)) * squared)
            if self.mix:
                kernel *= 1. - self.mix
                kernel += self.mix / (1. + 4. * squared)
            if p["intensity_mode"] == "area":
                norm = np.add.reduceat(kernel * self.weights[pos], offsets)
            else:
                norm = np.maximum.reduceat(kernel, offsets)
            np.add.at(signal, pos, kernel * (intensity[part] / norm)[ions])
        return signal.astype(np.float32)
