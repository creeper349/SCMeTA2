"""On-demand, read-only MS1 inspection. Never infer native peaks from matrix values."""
from __future__ import annotations

from dataclasses import dataclass
import operator
import os
from pathlib import Path, PureWindowsPath
import stat

import numpy as np


_RADIUS = 30  # original scan numbers, including any intervening MS2
_PER_SIDE = 5


class SpectrumUnavailable(ValueError):
    """The original RAW scan cannot be identified or read safely."""


@dataclass(frozen=True)
class CellSpectrum:
    source_file: str
    frame_id: int
    scan: int
    rt: float  # seconds
    mz: np.ndarray
    intensity: np.ndarray
    background: np.ndarray | None
    corrected: np.ndarray | None
    background_scans: tuple[int, ...]
    background_note: str
    ppm: float


def _local_raw_path(source, info, raw_dir):
    # Never resolve an untrusted UNC name or a symlink before checking it.
    name = PureWindowsPath(source)
    if (name.name != source or name.suffix.lower() != ".raw" or ":" in source
            or source != info.get("source_file", source)):
        raise SpectrumUnavailable("缺少可信的 Thermo RAW 文件名。")
    path = Path(raw_dir) / source if raw_dir else Path(info.get("path", ""))
    if (not path.is_absolute() or str(path).startswith(("\\", "//")) or ".." in path.parts
            or path.name.casefold() != source.casefold() or "\0" in str(path)):
        raise SpectrumUnavailable("仅支持本机 RAW 绝对路径，请指定原始文件目录。")
    if os.name == "nt":
        import ctypes
        reserved = getattr(os.path, "isreserved", lambda part: PureWindowsPath(part).is_reserved())
        if (not (len(path.drive) == 2 and path.drive[0].isalpha())
                or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) not in (2, 3, 5, 6)
                or any(":" in part or part.endswith((".", " ")) or reserved(part)
                       for part in path.parts[1:])):
            raise SpectrumUnavailable("请选择本机磁盘上的 RAW 文件。")
    try:
        for item in (*reversed(path.parents), path):
            entry = item.lstat()
            if (stat.S_ISLNK(entry.st_mode)
                    or getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise SpectrumUnavailable("请直接指定本机 RAW 路径，不能通过链接读取。")
        if stat.S_ISREG(entry.st_mode):
            return path
    except OSError:
        pass
    raise SpectrumUnavailable(f"找不到原始文件 {source}，请指定 RAW 所在目录。")


def _centroids(raw, scan):
    stream = raw.GetCentroidStream(scan, False)
    if stream is None or not stream.Length:
        raise SpectrumUnavailable(f"扫描 {scan} 没有原始质心谱。")
    # Own both buffers after the .NET reader is disposed.
    mz = np.array(stream.Masses, dtype=np.float64, copy=True)
    intensity = np.array(stream.Intensities, dtype=np.float64, copy=True)
    if (mz.shape != (int(stream.Length),) or intensity.shape != mz.shape
            or not np.all(np.isfinite(mz) & (mz > 0)) or not np.isfinite(intensity).all()):
        raise SpectrumUnavailable(f"扫描 {scan} 的质心数据不完整。")
    if np.any(mz[1:] < mz[:-1]):
        order = np.argsort(mz, kind="stable")
        mz, intensity = mz[order], intensity[order]
    return mz, intensity


def _neighbors(raw, obs, info, source, scan, first, last, polarity):
    # Use every candidate in this file, including QC failures and gated-out cells.
    if "cell_window_frames" not in obs:
        raise SpectrumUnavailable("缺少细胞窗口宽度")
    rows = obs.loc[obs["source_file"] == source, ["frame_id", "cell_window_frames"]]
    if info.get("n_cells") != len(rows) or not rows["frame_id"].is_unique:
        raise SpectrumUnavailable("请加载包含该文件全部候选细胞的 H5AD")
    a = rows.to_numpy(dtype=np.float64)
    if (not np.isfinite(a).all() or not np.equal(a, np.floor(a)).all() or np.any(a[:, 0] < 0)
            or np.any(a[:, 0] > last - first) or np.any(a[:, 1] < 1) or np.any(a[:, 1] > last - first + 1)):
        raise SpectrumUnavailable("候选细胞帧号或窗口宽度无效")
    peaks, widths = a.astype(np.int64).T
    peaks += first

    # V8 stores widths but no exact bounds for all files. Any window containing
    # its apex is contained in apex ± (width - 1) in *MS1* order. Check extra
    # filters at each edge for windows extending into the search interval.
    guard = int(widths.max()) - 1
    ms1, eligible = [scan], set()
    for direction in (-1, 1):
        outside = 0
        for distance in range(1, _RADIUS * 4 + 1):
            number = scan + direction * distance
            if number < first or number > last or (distance > _RADIUS and outside >= guard):
                break
            filt = raw.GetFilterForScanNumber(number)
            if int(filt.MSOrder) != 1:
                continue
            ms1.append(number)
            if distance > _RADIUS:
                outside += 1
            elif str(filt.Polarity) == polarity:
                eligible.add(number)
        else:
            raise SpectrumUnavailable("无法在邻近扫描内核实细胞窗口")
    ms1.sort()
    local = (peaks >= ms1[0]) & (peaks <= ms1[-1])
    apex_indices = np.searchsorted(ms1, peaks[local])
    if not np.array_equal(np.asarray(ms1)[apex_indices], peaks[local]):
        raise SpectrumUnavailable("邻近细胞的峰顶与 RAW 中的 MS1 扫描不符")
    for i, width in zip(apex_indices, widths[local]):
        eligible.difference_update(ms1[max(0, i - width + 1):i + width])
    return (sorted((n for n in eligible if n < scan), reverse=True),
            sorted(n for n in eligible if n > scan))


def _background(raw, obs, info, source, scan, first, last, polarity, mz, ppm):
    from .io import _nearest_peak_signal

    sides = _neighbors(raw, obs, info, source, scan, first, last, polarity)
    signals = {}
    skipped = 0
    for candidates in sides:
        used = 0
        for number in candidates:
            try:
                mass, height = _centroids(raw, number)
            except SpectrumUnavailable:
                skipped += 1
                continue
            signals[number] = _nearest_peak_signal(mass, height, mz, ppm)
            used += 1
            if used == _PER_SIDE:
                break
    if not signals:
        raise SpectrumUnavailable("邻近扫描没有可用的非细胞 MS1 质心谱")
    scans = tuple(sorted(signals))
    before = sum(s < scan for s in scans)
    note = f"背景取前 {before} 帧、后 {len(scans) - before} 帧（±{_RADIUS} 个扫描，排除候选细胞窗口）"
    if skipped:
        note += f"，跳过 {skipped} 帧无效质心谱"
    return np.mean([signals[s] for s in scans], axis=0), scans, note


def read_cell_spectrum(adata, position, *, raw_dir=None, ppm=None):
    """Read a single detected cell apex by its original, zero-based obs position.

    A cell's frame_id is the maximum reference score in its window, indexed in
    the complete source sequence. It can differ from a reference ion's own apex.
    Background subtraction is a local display option, independent of the matrix
    denoising pipeline. Absent background is represented by None, never zeros.
    """
    try:
        row = operator.index(position)
        obs = adata.obs
        if not 0 <= row < len(obs):
            raise SpectrumUnavailable("细胞行号超出范围。")
        source = str(obs["source_file"].iloc[row])
        info = adata.uns["files"][source]
        frame = operator.index(obs["frame_id"].iloc[row])
        recorded_rt = float(obs["rt"].iloc[row])
        path = _local_raw_path(source, info, raw_dir)
        if info.get("converted_from_raw", False):
            raise SpectrumUnavailable("转码数据无法直接定位原始扫描。")
        if ppm is None:
            ppm = adata.uns.get("processing", {}).get("ppm_tol", 10.0)
        ppm = float(ppm)
        if not np.isfinite(ppm) or ppm <= 0:
            raise SpectrumUnavailable("无效的 ppm 匹配容差。")
    except SpectrumUnavailable:
        raise
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise SpectrumUnavailable("缺少定位 RAW 扫描所需的文件、帧号或保留时间信息。") from exc

    try:
        from .thermo_raw import _open_thermo_raw, _timestamp
        with _open_thermo_raw(path) as raw:
            first, last = int(raw.RunHeaderEx.FirstSpectrum), int(raw.RunHeaderEx.LastSpectrum)
            if (info.get("thermo_first_scan") != first or info.get("thermo_last_scan") != last
                    or not 0 <= frame <= last - first
                    or ("timestamp" in info and info["timestamp"] != _timestamp(raw.FileHeader.CreationDate))):
                raise SpectrumUnavailable(f"{source} 的扫描范围或采集时间与 H5AD 不符。")
            scan = first + frame
            filt = raw.GetFilterForScanNumber(scan)
            rt = float(raw.RetentionTimeFromScanNumber(scan)) * 60.0
            if int(filt.MSOrder) != 1 or not np.isclose(rt, recorded_rt, rtol=0, atol=0.001):
                raise SpectrumUnavailable(f"{source} 扫描 {scan} 的 MS 级别或保留时间与 H5AD 不符。")
            mz, intensity = _centroids(raw, scan)
            try:
                background, scans, note = _background(
                    raw, obs, info, source, scan, first, last, str(filt.Polarity), mz, ppm
                )
                corrected = np.maximum(intensity - background, 0.0)
            except Exception as exc:
                background = corrected = None
                scans = ()
                note = "无法扣背景，" + (str(exc) if isinstance(exc, SpectrumUnavailable) else "邻近扫描读取失败")
    except SpectrumUnavailable:
        raise
    except Exception as exc:
        raise SpectrumUnavailable(f"无法读取 {source}，请检查原始文件和 Thermo 读取器。") from exc
    for values in (mz, intensity, background, corrected):
        if values is not None:
            values.setflags(write=False)
    return CellSpectrum(source, frame, scan, rt, mz, intensity, background, corrected, scans, note, ppm)
