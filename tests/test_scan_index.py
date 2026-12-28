from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyopenms as oms
import pytest

from scMM.analysis.raw_preview import spectrum_preview
from scMM.file import scan_index, thermo_raw
from scMM.file.cell_spectrum import read_cell_spectrum


def _xml(path, indexed):
    exp = oms.MSExperiment()
    for frame, level in enumerate((1, 2, 1, 1)):
        spec = oms.MSSpectrum()
        spec.setMSLevel(level)
        spec.setNativeID(f"scan={frame + 100}")
        spec.setRT(5. + frame)
        spec.setType(oms.SpectrumSettings.SpectrumType.CENTROID)
        spec.set_peaks((np.array([200., 300.]), np.array([3., 40. + frame])))
        exp.addSpectrum(spec)
    writer = oms.MzMLFile() if path.suffix == ".mzML" else oms.MzXMLFile()
    options = writer.getOptions()
    options.setWriteIndex(indexed)
    writer.setOptions(options)
    writer.store(str(path), exp)


@pytest.mark.parametrize("ext", [".mzML", ".mzXML"])
@pytest.mark.parametrize("indexed", [False, True])
def test_original_frame_lookup_reads_only_one_spectrum(tmp_path, ext, indexed, monkeypatch):
    path = tmp_path / ("scans" + ext)
    _xml(path, indexed)
    decoded, rebuilt = [], []
    decode = scan_index.XMLScans.getSpectrum
    find = scan_index._scan_offsets

    def trace_decode(self, frame, *args):
        decoded.append(frame)
        return decode(self, frame, *args)

    def trace_build(stream, tag):
        rebuilt.append(tag)
        return find(stream, tag)

    monkeypatch.setattr(scan_index.XMLScans, "getSpectrum", trace_decode)
    monkeypatch.setattr(scan_index, "_scan_offsets", trace_build)
    monkeypatch.setattr("scMM.file.io.load_single_file", lambda *a, **k: pytest.fail("Loaded whole experiment"))
    frame, rt, count, metadata = spectrum_preview(path, frame_id=2, native_id="scan=102")
    assert (rt, count, metadata["frame_id"]) == (7., 4, 2)
    assert frame.intensity.tolist() == [3., 42.]
    assert decoded == [2]
    data = SimpleNamespace(obs=pd.DataFrame({"source_file": [path.name], "frame_id": [3], "rt": [8.]}),
                           uns={"files": {path.name: {"path": str(path)}}})
    result = read_cell_spectrum(data, 0, include_background=False)
    assert result.scan == 103 and result.background is None
    assert decoded == [2, 3]
    assert len(rebuilt) == int(not indexed)
    _, rt, count, metadata = spectrum_preview(path, 1)
    assert (rt, count, metadata["frame_id"]) == (7., 3, 2)
    with pytest.raises(ValueError, match="is MS2"):
        spectrum_preview(path, frame_id=1)
    with pytest.raises(ValueError, match="Native ID mismatch"):
        spectrum_preview(path, frame_id=2, native_id="scan=103")


def test_raw_uses_hardware_scan_without_querying_other_scans(tmp_path, monkeypatch):
    path = tmp_path / "source.raw"
    path.touch()
    reads = []
    raw = SimpleNamespace(
        RunHeaderEx=SimpleNamespace(FirstSpectrum=100, LastSpectrum=500),
        FileHeader=SimpleNamespace(CreationDate=None),
        GetInstrumentData=lambda: SimpleNamespace(Model="QE"),
        GetFilterForScanNumber=lambda n: reads.append(n) or SimpleNamespace(MSOrder=1, Polarity="Positive"),
        GetScanStatsForScanNumber=lambda n: SimpleNamespace(IsCentroidScan=False),
        GetSegmentedScanFromScanNumber=lambda n, _: SimpleNamespace(Positions=[200., 201.], Intensities=[1., n]),
        GetCentroidStream=lambda n, _: SimpleNamespace(Length=1, Masses=[201.], Intensities=[n]),
        RetentionTimeFromScanNumber=lambda n: n / 60.,
    )

    @contextmanager
    def opened(source):
        assert source == path
        yield raw

    monkeypatch.setattr(thermo_raw, "_open_thermo_raw", opened)
    frame, rt, count, metadata = spectrum_preview(path, frame_id=10)
    assert (rt, count, metadata["frame_id"]) == (110., 401, 10)
    assert frame.intensity.tolist() == [1., 110.]
    np.testing.assert_array_equal(metadata["centroids"], [[201.], [110.]])
    # A missing hardware filter can create a gap between frame and scan numbers.
    _, rt, _, _ = spectrum_preview(path, frame_id=10, native_id="scan=111")
    assert rt == 111.
    data = SimpleNamespace(obs=pd.DataFrame({"source_file": [path.name], "frame_id": [10],
                                             "native_id": ["scan=111"], "rt": [111.]}),
                           uns={"files": {path.name: metadata}})
    result = read_cell_spectrum(data, 0, include_background=False)
    assert (result.frame_id, result.scan, result.background_scans) == (10, 111, ())
    assert reads == [110, 111, 111]
