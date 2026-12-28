"""Random access to original scans, including MS2 positions in frame numbering."""
from datetime import datetime
from functools import cached_property, lru_cache
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pyopenms as oms


def _embedded_offsets(stream, tag, size):
    stream.seek(max(0, size - 4096))
    match = re.search(rb"<index(?:List)?Offset>\s*(\d+)", stream.read(4096))
    if not match or not 0 < (start := int(match[1])) < size:
        return []
    stream.seek(start)
    if not stream.read(64).lstrip().startswith(b"<index"):
        return []
    stream.seek(start)
    index = re.search(rb"""<index\s+[^>]*name\s*=\s*['"]""" + tag + rb"""['"][^>]*>(.*?)</index>""",
                      stream.read(size - start), re.S)
    if index:
        offsets = [int(n) for n in re.findall(rb"<offset\s[^>]*>\s*(\d+)", index[1])]
        if offsets and offsets[-1] < start and all(a < b for a, b in zip(offsets, offsets[1:])):
            return offsets
    return []


def _scan_offsets(stream, tag):
    """Unindexed XML needs one bounded-memory pass over the byte stream."""
    stream.seek(0)
    start = re.compile(b"<" + tag + rb"(?=\s)")
    offsets, tail = [], b""
    while chunk := stream.read(2 ** 20):
        data = tail + chunk
        base = stream.tell() - len(data)
        offsets.extend(base + m.start() for m in start.finditer(data))
        tail = data[-len(tag) - 1:]
    return offsets


class XMLScans:
    """Cache only the byte offsets and file header, without retaining an open handle."""
    def __init__(self, path, size):
        self.path = path
        self.mzml = path.suffix.lower() == ".mzml"
        self.tag = b"spectrum" if self.mzml else b"scan"
        with path.open("rb") as stream:
            offsets = _embedded_offsets(stream, self.tag, size)
            if offsets:
                stream.seek(offsets[0])
            if not offsets or not stream.read(64).lstrip().startswith(b"<" + self.tag):
                offsets = _scan_offsets(stream, self.tag)
            if not offsets:
                raise ValueError(f"No spectra found in {path.name}")
            stream.seek(0)
            header = stream.read(offsets[0])
        self.offsets = offsets + [size]
        self.header = re.sub(rb'(<(?:spectrumList|msRun)\b[^>]*?\b(?:count|scanCount)\s*=\s*["\x27])\d+',
                             rb'\g<1>1', header)

    def getNrSpectra(self):
        return len(self.offsets) - 1

    @cached_property
    def ms1_frames(self):
        # A manual MS1 ordinal requires the levels of all scans. Cell lookups
        # use the original frame and bypass this list entirely.
        level = re.compile(rb"""(?:<cvParam\b(?=[^>]*MS:1000511)[^>]*\bvalue|\bmsLevel)\s*=\s*['"](\d+)""")
        ms1 = []
        with self.path.open("rb") as stream:
            for frame, start in enumerate(self.offsets[:-1]):
                stream.seek(start)
                found = level.search(stream.read(min(4096, self.offsets[frame + 1] - start)))
                if (int(found[1]) if found else self.getSpectrum(frame).getMSLevel()) == 1:
                    ms1.append(frame)
        return ms1

    def getSpectrum(self, frame, metadata=None):
        start, stop = self.offsets[frame:frame + 2]
        closing = b"</" + self.tag + b">"
        with self.path.open("rb") as stream:
            stream.seek(start)
            data = bytearray()
            while stream.tell() < stop:
                chunk = stream.read(min(stop - stream.tell(), 65536))
                if not chunk:
                    break
                pos = len(data) - len(closing)
                data.extend(chunk)
                end = data.find(closing, max(0, pos))
                if end >= 0:
                    del data[end:]
                    break
        if not data.lstrip().startswith(b"<" + self.tag):
            raise ValueError(f"Invalid frame offset in {self.path.name}: {frame}")
        exp = oms.MSExperiment()
        if self.mzml:
            footer = b"</spectrum></spectrumList></run></mzML>"
            if b"<indexedmzML" in self.header:
                footer += b"</indexedmzML>"
            oms.MzMLFile().loadBuffer(self.header + data + footer, exp)
        else:
            # mzXML may nest product scans inside a parent scan. Stop at
            # the next indexed scan and close just the requested parent.
            # PyOpenMS exposes mzXML decoding only through its path API.
            with TemporaryDirectory() as tmp:
                part = Path(tmp) / "scan.mzXML"
                part.write_bytes(self.header + data + b"</scan></msRun></mzXML>")
                oms.MzXMLFile().load(str(part), exp)
        if metadata is not None:
            metadata["instrument"] = exp.getInstrument().getName()
            try:
                metadata["timestamp"] = datetime.strptime(exp.getDateTime().get(), "%Y-%m-%d %H:%M:%S").timestamp()
            except (TypeError, ValueError):
                metadata["timestamp"] = float("nan")
        return exp.getSpectrum(0)


@lru_cache(maxsize=12)
def _xml_index(path, size, modified_ns):
    return XMLScans(path, size)


def xml_scans(path):
    stat = path.stat()
    return _xml_index(path, stat.st_size, stat.st_mtime_ns)


def _select_frame(frame_id, scan_index, count, ms1_frames, meta):
    if frame_id is not None:
        frame = int(frame_id)
        if not 0 <= frame < count:
            raise ValueError(f"Original frame {frame} is outside the source file (0–{count - 1}).")
    else:
        positions = ms1_frames()
        count = len(positions)
        if not count:
            raise ValueError("No MS1 spectra were found")
        index = min(max(0, int(scan_index)), count - 1)
        frame = positions[index]
        meta["ms1_scan_index"] = index
    meta["frame_id"] = frame
    return frame, count


def _check_level(frame, level):
    if level != 1:
        raise ValueError(f"Original frame {frame} is MS{level}. This view shows MS1 spectra.")


def read_ms1(path, scan_index, frame_id, native_id=None):
    from .profile import is_centroid_scan

    path = Path(path).absolute()
    meta = dict(name=path.stem, source_file=path.name, path=str(path), converted_from_raw=False)
    recorded = re.search(r"\bscan=(\d+)", str(native_id))
    if path.suffix.lower() == ".raw":
        from .reference_noise import _optional_array, _raw_file
        from .thermo_raw import _timestamp

        with _raw_file(path) as raw:
            first, last = int(raw.RunHeaderEx.FirstSpectrum), int(raw.RunHeaderEx.LastSpectrum)

            def ms1_frames():
                return [n - first for n in range(first, last + 1) if int(raw.GetFilterForScanNumber(n).MSOrder) == 1]

            frame, count = _select_frame(frame_id, scan_index, last - first + 1, ms1_frames, meta)
            scan = int(recorded[1]) if recorded else first + frame
            if not first <= scan <= last:
                raise ValueError(f"Scan {scan} is outside {path.name}.")
            _check_level(frame, int(raw.GetFilterForScanNumber(scan).MSOrder))
            stats = raw.GetScanStatsForScanNumber(scan)
            if stats.IsCentroidScan and str(stats.SpectrumPacketType) == "FtCentroid":
                stream = raw.GetCentroidStream(scan, False)
                masses = stream.Masses
            else:
                stream = raw.GetSegmentedScanFromScanNumber(scan, stats)
                masses = stream.Positions
                if not stats.IsCentroidScan:
                    centroids = _optional_array(getattr(raw, "GetCentroidStream", None), scan, False)
                    if centroids is not None and centroids.Length:
                        meta["centroids"] = (np.array(centroids.Masses, dtype=float),
                                             np.array(centroids.Intensities, dtype=float))
            instrument = raw.GetInstrumentData()
            meta.update(thermo_first_scan=first, thermo_last_scan=last, centroided=bool(stats.IsCentroidScan),
                        native_id=f"scan={scan}", instrument=str(instrument.Model or instrument.Name or ""),
                        raw_reader="Thermo RawFileReader", timestamp=_timestamp(raw.FileHeader.CreationDate))
            peaks = np.array(masses, dtype=float), np.array(stream.Intensities, dtype=np.float32)
            return peaks, float(raw.RetentionTimeFromScanNumber(scan)) * 60, count, meta
    if path.suffix.lower() not in {".mzml", ".mzxml"}:
        raise ValueError(f"Unsupported MS file format: {path.suffix or path}")
    scans = xml_scans(path)
    frame, count = _select_frame(frame_id, scan_index, scans.getNrSpectra(), lambda: scans.ms1_frames, meta)
    spectrum = scans.getSpectrum(frame, meta)
    _check_level(frame, spectrum.getMSLevel())
    found = re.search(r"\bscan=(\d+)", spectrum.getNativeID())
    if recorded and (not found or int(found[1]) != int(recorded[1])):
        raise ValueError(f"Native ID mismatch for {path.name} at frame {frame}.")
    meta.update(centroided=is_centroid_scan(spectrum, 35000.), native_id=spectrum.getNativeID())
    return spectrum.get_peaks(), float(spectrum.getRT()), count, meta
