"""Read local spectral noise on the original (untrimmed) file frame index."""
from contextlib import contextmanager
from pathlib import Path
import base64
import re
import xml.etree.ElementTree as ET
import zlib

import numpy as np


def _sample_noise(masses, noise, targets, ppm=None):
    if not len(masses) or len(masses) != len(noise):
        return np.nan
    if not np.all(np.isfinite(masses)):
        return np.nan
    if np.any(np.diff(masses) < 0):
        order = np.argsort(masses)
        masses, noise = masses[order], noise[order]
    if ppm is None:
        # Sampled noise is a curve independent of the centroid mass list.
        levels = np.where(noise > 0, noise, np.nan)
        return np.interp(targets, masses, levels, left=np.nan, right=np.nan)
    right = np.searchsorted(masses, targets).clip(max=len(masses) - 1)
    left = (right - 1).clip(min=0)
    closest = np.where(abs(masses[left] - targets) <= abs(masses[right] - targets), left, right)
    return np.where(abs(masses[closest] - targets) <= targets * ppm * 1e-6, noise[closest], np.nan)


@contextmanager
def _raw_file(path):
    from . import thermo_raw

    if hasattr(thermo_raw, "_open_thermo_raw"):
        with thermo_raw._open_thermo_raw(path) as raw:
            yield raw
        return
    # The portable launcher exposes the same licensed SDK via _load_api.
    adapter, device = thermo_raw._load_api()
    raw = adapter.FileFactory(str(path.resolve()))
    try:
        raw.SelectInstrument(device.MS, 1)
        yield raw
    finally:
        raw.Dispose()


def _optional_array(method, *args):
    if method is None:
        return None
    try:
        return method(*args)
    except Exception as error:
        # Some RawFileReader versions signal missing instrument support via the CLR.
        if type(error).__name__ in {"NotSupportedException", "NotImplementedException", "NotImplementedError"}:
            return None
        raise


def _raw_noise(path, frames, targets, native_ids, ppm, result):
    with _raw_file(path) as raw:
        first = int(raw.RunHeaderEx.FirstSpectrum)
        scans = frames + first
        if native_ids is not None:
            for i, label in enumerate(native_ids):
                scan = re.search(r"\bscan=(\d+)", str(label))
                if scan:
                    scans[i] = int(scan.group(1))
        get_packet = getattr(raw, "GetAdvancedPacketData", None)
        get_centroids = getattr(raw, "GetCentroidStream", None)
        for i, scan in enumerate(scans.tolist()):
            packet = _optional_array(get_packet, scan)
            samples = getattr(packet, "NoiseData", None)
            if samples is not None and len(samples):
                masses, noise = np.array([(p.Mass, p.Noise) for p in samples], dtype=float).T
                result[i] = _sample_noise(masses, noise, targets[i])
            missing = ~np.isfinite(result[i]) | (result[i] <= 0)
            if missing.any():
                stream = _optional_array(get_centroids, scan, False)
                levels = getattr(stream, "Noises", None)
                if levels is not None and len(levels):
                    result[i, missing] = _sample_noise(np.asarray(stream.Masses), np.asarray(levels), targets[i, missing], ppm)


_MZ, _NOISE = "MS:1000514", "MS:1002742"
_SAMPLE_MZ, _SAMPLE_NOISE = "MS:1002743", "MS:1002744"
_NUMPRESS = {"MS:1002312": "LINEAR", "MS:1002313": "PIC", "MS:1002314": "SLOF",
             "MS:1002746": "LINEAR", "MS:1002747": "PIC", "MS:1002748": "SLOF"}


def _decode(array):
    terms, encoded = array
    if not encoded:
        return np.empty(0)
    compression = terms.intersection(_NUMPRESS)
    if compression:
        import pyopenms as oms
        name = compression.pop()
        cfg = oms.NumpressConfig()
        cfg.np_compression = getattr(oms.MSNumpressCoder.NumpressCompression, _NUMPRESS[name])
        out = []
        compressed = "MS:1000574" in terms or name.startswith("MS:100274")
        oms.MSNumpressCoder().decodeNP(encoded, out, compressed, cfg)
        return np.asarray(out)
    dtype = "<f8" if "MS:1000523" in terms else "<f4"
    raw = base64.b64decode(encoded)
    if "MS:1000574" in terms:
        raw = zlib.decompress(raw)
    return np.frombuffer(raw, dtype=dtype)


def _spectrum_noise(spectrum, groups, targets, ppm):
    arrays = {}
    for array in spectrum.iterfind(".//{*}binaryDataArray"):
        terms = {p.get("accession") for p in array}
        for ref in array.iterfind("{*}referenceableParamGroupRef"):
            terms.update(groups.get(ref.get("ref"), ()))
        for kind in terms.intersection((_MZ, _NOISE, _SAMPLE_MZ, _SAMPLE_NOISE)):
            arrays[kind] = terms, array.findtext("{*}binary")
    levels = np.full(targets.shape, np.nan)
    if _SAMPLE_MZ in arrays and _SAMPLE_NOISE in arrays:
        levels[:] = _sample_noise(_decode(arrays[_SAMPLE_MZ]), _decode(arrays[_SAMPLE_NOISE]), targets)
    missing = ~np.isfinite(levels) | (levels <= 0)
    if missing.any() and _MZ in arrays and _NOISE in arrays:
        levels[missing] = _sample_noise(_decode(arrays[_MZ]), _decode(arrays[_NOISE]), targets[missing], ppm)
    return levels


def _mzml_noise(path, frames, targets, ppm, result):
    rows = {frame: i for i, frame in enumerate(frames)}
    groups = {}
    frame = -1
    with path.open("rb") as stream:
        for _, element in ET.iterparse(stream):
            tag = element.tag.rsplit("}", 1)[-1]
            if tag == "referenceableParamGroup":
                groups[element.get("id")] = {p.get("accession") for p in element}
            elif tag == "spectrum":
                # Include skipped MS2 spectra in the original file frame count.
                frame += 1
                row = rows.pop(frame, None)
                if row is not None:
                    result[row] = _spectrum_noise(element, groups, targets[row], ppm)
                    if not rows:
                        break
                element.clear()


def read_reference_noise(path, frame_ids, references, *, native_ids=None, ppm_tolerance=10.):
    """Return one noise level per frame and m/z, NaN where absent, or None if unavailable.

    References are masses in the file's coordinates, optionally per frame for lockmass.
    Supply EIC native IDs for RAW to preserve hardware scan numbers even across gaps.
    """
    path = Path(path)
    frames = np.asarray(frame_ids, dtype=np.int64)
    refs = np.atleast_1d(np.asarray(references, dtype=np.float64))
    targets = np.broadcast_to(refs, (len(frames), refs.shape[-1]))
    result = np.full(targets.shape, np.nan)
    if result.size and path.suffix.lower() == ".raw":
        _raw_noise(path, frames, targets, native_ids, ppm_tolerance, result)
    elif result.size and path.suffix.lower() == ".mzml":
        _mzml_noise(path, frames, targets, ppm_tolerance, result)
    valid = np.isfinite(result) & (result > 0)
    result[~valid] = np.nan
    return result if valid.any() else None
