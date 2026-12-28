import base64
from contextlib import nullcontext
from types import SimpleNamespace
import zlib

import numpy as np
import pyopenms as oms

from scMM.file import thermo_raw
from scMM.file.io import load_single_file
from scMM.file.reference_noise import read_reference_noise


def test_raw_original_scan_numbers_lockmass_and_missing_noise(monkeypatch):
    visits = []

    def packet(scan):
        visits.append(scan)
        data = [SimpleNamespace(Mass=x, Noise=x/10) for x in (100., 200.)] if scan == 32 else []
        return SimpleNamespace(NoiseData=data)

    def centroid(scan, profile):
        if scan == 31:
            return SimpleNamespace(Masses=[100., 200.], Noises=[0., 20.])
        return None

    raw = SimpleNamespace(RunHeaderEx=SimpleNamespace(FirstSpectrum=25),
                          GetAdvancedPacketData=packet, GetCentroidStream=centroid)
    monkeypatch.setattr(thermo_raw, "_open_thermo_raw", lambda path: nullcontext(raw))
    result = read_reference_noise("X.RAW", [5, 6, 8], [[150., 200.], [150., 210.], [155., 190.]],
                                  native_ids=["scan=31", "controllerType=0 controllerNumber=1 scan=32", "scan=34"])
    assert visits == [31, 32, 34]
    np.testing.assert_allclose(result, [[np.nan, 20.], [15., np.nan], [np.nan, np.nan]])
    assert read_reference_noise("X.raw", [5], [150.]) is None
    assert visits[-1] == 30


def test_raw_unsupported_packet_and_partial_noise(monkeypatch):
    def packet(scan):
        if scan == 1:
            raise NotImplementedError
        return SimpleNamespace(NoiseData=[SimpleNamespace(Mass=x, Noise=7.) for x in (100., 150.)])

    def centroid(scan, profile):
        return SimpleNamespace(Masses=[100., 200.], Noises=[3., 20.])

    raw = SimpleNamespace(RunHeaderEx=SimpleNamespace(FirstSpectrum=1),
                          GetAdvancedPacketData=packet, GetCentroidStream=centroid)
    monkeypatch.setattr(thermo_raw, "_open_thermo_raw", lambda path: nullcontext(raw))
    result = read_reference_noise("X.RAW", [0, 1], [100., 200.])
    np.testing.assert_array_equal(result, [[3., 20.], [7., 20.]])


def _array(accession, name, values, dtype="<f8"):
    blob = zlib.compress(np.asarray(values, dtype=dtype).tobytes())
    encoded = base64.b64encode(blob).decode()
    code, label = ("1000523", "64-bit") if dtype == "<f8" else ("1000521", "32-bit")
    return (f'<binaryDataArray arrayLength="{len(values)}" encodedLength="{len(encoded)}">'
            f'<cvParam cvRef="MS" accession="MS:{code}" name="{label} float"/>'
            '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/>'
            f'<cvParam cvRef="MS" accession="MS:{accession}" name="{name}"/>'
            f'<binary>{encoded}</binary></binaryDataArray>')


def test_mzml_noise_arrays_survive_ms2_and_crop(tmp_path):
    path = tmp_path / "source.mzML"
    exp = oms.MSExperiment()
    for i, level in enumerate([1, 2, 1, 1]):
        sp = oms.MSSpectrum()
        sp.setMSLevel(level)
        sp.setRT(i * .05)
        sp.setNativeID(f"scan={31+i}")
        sp.set_peaks(([100., 200., 300.], [10., 50., 63.]))
        exp.addSpectrum(sp)
    writer = oms.MzMLFile()
    opts = writer.getOptions()
    opts.setWriteIndex(False)
    writer.setOptions(opts)
    writer.store(str(path), exp)
    assert read_reference_noise(path, [0, 2], 100.) is None
    text = path.read_text(encoding="utf-8").split("</binaryDataArrayList>")
    for index in (1, 2):
        text[index] = text[index].replace('binaryDataArrayList count="2"', 'binaryDataArrayList count="4"')
        text[index] += _array("1002743", "sampled noise m/z array", [100., 300.])
        text[index] += _array("1002744", "sampled noise intensity array", [index, 3 * index], "<f4")
    text[3] = text[3].replace('binaryDataArrayList count="2"', 'binaryDataArrayList count="3"')
    text[3] += _array("1002742", "noise array", [3., 7., 8.], "<f4")
    path.write_text("</binaryDataArrayList>".join(text), encoding="utf-8")
    experiment, _ = load_single_file(str(path))
    assert experiment.getNrSpectra() == 4
    result = read_reference_noise(path, [2, 3], [100., 200., 250., 310.])
    np.testing.assert_allclose(result, [[2., 4., 5., np.nan], [3., 7., np.nan, np.nan]])
    np.testing.assert_allclose(read_reference_noise(path, [3, 0, 2], 200.001), [[7.], [np.nan], [4.00002]])
    assert read_reference_noise(path, [3], 200.001, ppm_tolerance=2.) is None


def test_mzml_group_references_numpress_and_no_metadata(tmp_path):
    path = tmp_path / "test.mzML"
    path.write_text("""<mzML>
        <referenceableParamGroup id="axis"><cvParam accession="MS:1002743"/></referenceableParamGroup>
        <spectrum><binaryDataArrayList>
        <binaryDataArray><referenceableParamGroupRef ref="axis"/>
        <cvParam accession="MS:1002312"/><binary>QVdn3MAAAADYkSRJOv//fwQXvWvR56OKMA==</binary></binaryDataArray>
        <binaryDataArray><cvParam accession="MS:1002744"/>
        <cvParam accession="MS:1002747"/><binary>eJzLOPpUlFP0jAAAEH0DIg==</binary></binaryDataArray>
        </binaryDataArrayList></spectrum></mzML>""")
    np.testing.assert_allclose(read_reference_noise(path, [0], [300., 425.]), [[300., 425.]])
    assert read_reference_noise(path, [], 300.) is None
    assert read_reference_noise(path.with_suffix(".mzXML"), [0], 300.) is None
