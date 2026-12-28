"""Original-scan lookup and background selection without vendor files."""
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyopenms as oms
import pytest

from scMM.file import cell_spectrum as spectra
from scMM.file import thermo_raw


class FakeRaw:
    RunHeaderEx = SimpleNamespace(FirstSpectrum=100, LastSpectrum=200)

    def __init__(self):
        self.ms2 = {144, 146}
        self.negative = {152}
        self.empty = {153}
        self.reads = []
        self.closed = False

    def GetFilterForScanNumber(self, scan):
        assert 100 <= scan <= 200
        return SimpleNamespace(MSOrder=2 if scan in self.ms2 else 1,
                               Polarity="Negative" if scan in self.negative else "Positive")

    def RetentionTimeFromScanNumber(self, scan):
        return scan / 60.

    def GetCentroidStream(self, scan, flag):
        assert not flag
        self.reads.append(scan)
        if scan in self.empty:
            return None
        if scan == 150:
            return SimpleNamespace(Length=3, Masses=[300., 100., 200.], Intensities=[3., 9., 4.])
        # At 100 the nearest peak is weaker. At 200 the usual peak misses 10 ppm.
        if scan == 148:
            return SimpleNamespace(Length=2, Masses=[200., 300.], Intensities=[7., 6.])
        return SimpleNamespace(Length=4, Masses=[100.0009, 100.0001, 200.0021, 300.],
                               Intensities=[900., 2., 7., 6.])


@pytest.fixture
def case(tmp_path, monkeypatch):
    source = tmp_path / "a.raw"
    source.touch()
    raw = FakeRaw()

    @contextmanager
    def open_reader(path):
        assert path == source
        try:
            yield raw
        finally:
            raw.closed = True

    monkeypatch.setattr(thermo_raw, "_open_thermo_raw", open_reader)
    info = dict(path=str(source), n_cells=3, thermo_first_scan=100, thermo_last_scan=200)
    obs = pd.DataFrame({
        "source_file": pd.Categorical(["a.raw", "b.raw", "a.raw", "a.raw"]),
        "frame_id": [45, 48, 50, 81],
        "reference_peak_frame_id_100": [45, 48, 51, 81],
        "rt": [145., 148., 150., 181.],
        "cell_window_frames": [2, 1, 2, 4],
        "cell_keep_reference_snr": [0, 1, 1, 1],
    }, index=["failed", "other", "selected", "far"])
    data = SimpleNamespace(obs=obs, uns={"files": {"a.raw": info}, "processing": {"ppm_tol": 10.}})
    return data, raw, info


def test_apex_mapping_background_and_no_mutation(case):
    data, raw, info = case
    before = deepcopy(data)
    result = spectra.read_cell_spectrum(data, np.int64(2))
    assert (result.frame_id, result.scan, result.rt) == (50, 150, 150.)
    # 143, 145 and 147 are the failed candidate and its adjacent MS1 scans.
    # 148 belongs to a different file, 152 has opposite polarity, 153 is empty.
    assert result.background_scans == (139, 140, 141, 142, 148, 154, 155, 156, 157, 158)
    assert "跳过 1 帧" in result.background_note
    assert raw.closed and sorted(raw.reads) == sorted((150, 153, *result.background_scans))
    np.testing.assert_array_equal(result.mz, [100., 200., 300.])
    np.testing.assert_array_equal(result.intensity, [9., 4., 3.])
    np.testing.assert_array_equal(result.background, [1.8, .7, 6.])
    np.testing.assert_array_equal(result.corrected, [7.2, 3.3, 0.])
    assert not result.intensity.flags.writeable and not result.corrected.flags.writeable
    pd.testing.assert_frame_equal(data.obs, before.obs)
    assert data.uns == before.uns


def test_guard_outside_30_scans_and_one_sided_mean(case):
    data, raw, _ = case
    # A cell at 181 (31 scans away) covers 178..180. Only 177 is eligible.
    raw.negative = set(range(120, 177)) - {150}
    result = spectra.read_cell_spectrum(data, 2, ppm=11)
    assert result.background_scans == (177,)
    assert "前 0 帧、后 1 帧" in result.background_note
    np.testing.assert_array_equal(result.background, [2., 7., 6.])


@pytest.mark.parametrize("reason", ["subset", "width_missing", "width_invalid", "stale_neighbor", "no_ms1"])
def test_missing_background_does_not_replace_a_measured_spectrum(case, reason):
    data, raw, _ = case
    if reason == "subset":
        data.obs = data.obs.iloc[:-1]
    elif reason == "width_missing":
        del data.obs["cell_window_frames"]
    elif reason == "width_invalid":
        data.obs.loc["selected", "cell_window_frames"] = 0
    elif reason == "stale_neighbor":
        raw.ms2.add(145)
    else:
        raw.negative = set(range(120, 181)) - {150}
    result = spectra.read_cell_spectrum(data, 2)
    assert result.scan == 150 and raw.reads == [150]
    assert result.background is None and result.corrected is None
    assert not result.background_scans and "无法扣背景" in result.background_note


@pytest.mark.parametrize("reason", ["wrong_order", "wrong_time", "wrong_file", "empty", "negative", "missing"])
def test_missing_or_inconsistent_target_is_never_substituted(case, reason):
    data, raw, info = case
    if reason == "wrong_order":
        raw.ms2.add(150)
    elif reason == "wrong_time":
        data.obs.loc["selected", "rt"] += 1.
    elif reason == "wrong_file":
        info["thermo_last_scan"] = 201
    elif reason == "empty":
        raw.empty.add(150)
    elif reason == "missing":
        info["path"] = str(spectra.Path(info["path"]).parent / "moved" / "a.raw")
    with pytest.raises(spectra.SpectrumUnavailable):
        spectra.read_cell_spectrum(data, -1 if reason == "negative" else 2)
    assert raw.reads == ([150] if reason == "empty" else [])
    if reason not in {"negative", "missing"}:
        assert raw.closed


@pytest.mark.parametrize("path", [r"\\host\share\a.raw", "//host/share/a.raw",
                                  r"\\?\UNC\host\share\a.raw", "../a.raw", "file://host/a.raw"])
def test_network_and_relative_paths_are_rejected_before_filesystem_access(case, monkeypatch, path, tmp_path):
    data, raw, info = case
    info["path"] = path
    with monkeypatch.context() as patch:
        patch.setattr(spectra.Path, "lstat", lambda *_: pytest.fail("unsafe path was probed"))
        with pytest.raises(spectra.SpectrumUnavailable):
            spectra.read_cell_spectrum(data, 2)
    assert raw.reads == []
    assert spectra.read_cell_spectrum(data, 2, raw_dir=tmp_path).scan == 150

@pytest.mark.parametrize("ext, centroid", [(".mzML", True), (".mzML", False), (".mzXML", True)])
def test_original_xml_frame_and_local_centroids(tmp_path, ext, centroid):
    from test_lockmass_eic import spectrum

    path = tmp_path / ("spectra" + ext)
    experiment = oms.MSExperiment()
    for i in range(10):
        sp = spectrum([200., 210.], [50. if i == 4 else 3., 25.], i,
                      centroid=centroid, level=2 if i == 3 else 1)
        sp.setNativeID(f"scan={i + 100}")
        experiment.addSpectrum(sp)
    writer = oms.MzMLFile() if ext == ".mzML" else oms.MzXMLFile()
    writer.store(str(path), experiment)
    data = SimpleNamespace(
        obs=pd.DataFrame({"source_file": [path.name], "frame_id": [4], "cell_window_frames": [1],
                          "native_id": ["scan=104"]}),
        uns={"files": {path.name: {"path": str(path)}}, "processing": {"n_cells": 1, "ppm_tol": 20.}},
    )
    result = spectra.read_cell_spectrum(data, 0)
    assert (result.frame_id, result.scan, result.rt, result.ppm) == (4, 104, 4., 20.)
    assert result.background_scans == (100, 101, 102, 105, 106, 107, 108, 109)
    assert result.centroided_locally is not centroid
    assert (result.profile_mz is None) is centroid
    np.testing.assert_allclose(result.mz, [200., 210.], atol=.0002)
    np.testing.assert_allclose(result.intensity, [50., 25.])
    np.testing.assert_allclose(result.corrected, [47., 0.])
    if not centroid:
        np.testing.assert_array_equal(result.profile_intensity, experiment.getSpectrum(4).get_peaks()[1])
        assert not result.profile_mz.flags.writeable and not result.profile_intensity.flags.writeable
    data.obs.loc[0, "native_id"] = "scan=103"
    with pytest.raises(spectra.SpectrumUnavailable):
        spectra.read_cell_spectrum(data, 0)


def test_portable_bridge_profile_and_license(case, monkeypatch):
    data, raw, _ = case
    monkeypatch.delattr(thermo_raw, "_open_thermo_raw")
    def blocked():
        raise RuntimeError("RawFileReader license")
    monkeypatch.setattr(thermo_raw, "_load_api", blocked)
    with pytest.raises(spectra.SpectrumUnavailable, match="RawFileReader license"):
        spectra.read_cell_spectrum(data, 2)
    assert not raw.reads
    adapter = SimpleNamespace(FileFactory=lambda path: raw)
    monkeypatch.setattr(thermo_raw, "_load_api", lambda: (adapter, SimpleNamespace(MS=1)))
    raw.SelectInstrument = lambda ms, number: None
    raw.Dispose = lambda: setattr(raw, "closed", True)
    raw.GetScanStatsForScanNumber = lambda scan: SimpleNamespace(IsCentroidScan=False)
    raw.GetSegmentedScanFromScanNumber = lambda scan, stats: SimpleNamespace(
        Positions=[99., 100., 101.], Intensities=[1., 9., 3.])
    result = spectra.read_cell_spectrum(data, 2)
    assert raw.closed and not result.centroided_locally
    np.testing.assert_array_equal(result.profile_mz, [99., 100., 101.])
    np.testing.assert_array_equal(result.profile_intensity, [1., 9., 3.])
    np.testing.assert_array_equal(result.intensity, [9., 4., 3.])
