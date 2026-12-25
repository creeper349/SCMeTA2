import os
from types import SimpleNamespace

import numpy as np
import pytest

from scMM.file.eic import align_file_eic
from scMM.file import raw_batch
from scMM.file.raw_batch import RawExperiment, open_batch
from scMM.file.trim import selected_frames
from scMM.processing_graph import EIC_DEFAULTS


class Reader:
    First, Last = 101, 105
    Model, Name, CreationDate = "Orbitrap", "", None

    def __init__(self):
        self.calls = []
        self.closed = False

    def Read(self, first, last, centroid, profile, tic):
        return self.ReadSelected([101, 102, 104, 105], centroid, profile, tic)

    def ReadSelected(self, numbers, centroid, profile, tic):
        self.calls.append((numbers, centroid, profile, tic))
        n = len(numbers)
        # One MS2, a gap in scan numbering and one MS1 frame without a stored table.
        return SimpleNamespace(
            Numbers=numbers, Levels=[2 if i == 102 else 1 for i in numbers], Polarity=[1]*n,
            Rt=[float(i-100) for i in numbers], IsCentroid=[0]*n,
            CentroidMz=[200., 200., 200.], CentroidI=[8., 9., 7.],
            CentroidOffsets=[0, 1, 2, 2, 3], Tic=np.full(n, 5.),
            ProfileMz=np.tile([199.99, 200., 200.01], n),
            ProfileI=np.tile(np.array([0., 5., 0.], dtype=np.float32), n),
            ProfileOffsets=np.arange(n+1)*3,
        )

    def Dispose(self):
        self.closed = True


def extract(path, experiment, **extra):
    settings = dict(EIC_DEFAULTS, reuse_file_centroids=True, centroid_match="nearest",
                    peak_distance=3, prominence_ratio=None)
    return align_file_eic(path, experiment, [200.], 10., settings=settings, resolution=30000., **extra)


def test_centroid_table_missing_frame_rt_and_original_scan_mapping(tmp_path):
    path = tmp_path / "sample.raw"
    reader = Reader()
    exp = RawExperiment(reader, path, True, lambda *_: None)
    data, meta = extract(path, exp, frame_range=(1, 3), rt_range=(2., 5.))
    assert data.index.tolist() == [2, 3]
    assert data.iloc[:,0].tolist() == [5., 7.]
    assert meta.native_id.str.split("=").str[-1].tolist() == ["104", "105"]
    assert reader.calls[1][0] == [104, 105]
    assert [i for i, _ in selected_frames(exp, include_ms2=True)] == [0, 1, 2, 3]
    exp.close()
    assert reader.closed


def test_tic_reuses_selected_scans_and_centroid_cache(tmp_path):
    path = tmp_path / "sample.raw"
    reader = Reader()
    exp = RawExperiment(reader, path, True, lambda *_: None)
    data, _ = extract(path, exp, frame_range=(0, 0))
    assert data.iat[0, 0] == 8.
    assert len(reader.calls) == 1
    _, scan = next(selected_frames(exp, frame_ids={0}))
    scan.get_peaks()
    exp.prefetch_tic(False, frame_range=(0, 3), rt_range=None)
    assert reader.calls[-1] == ([104, 105], False, False, True)
    _, meta = extract(path, exp, frame_range=(3, 3), collect_tic=True)
    assert meta.tic.tolist() == [5.]
    assert len(reader.calls) == 3
    exp.close()


def test_reader_disposed_even_when_indexing_fails(tmp_path):
    def fail(*_):
        raise RuntimeError("cancelled")
    reader = Reader()
    with pytest.raises(RuntimeError, match="cancelled"):
        RawExperiment(reader, tmp_path / "sample.raw", False, fail)
    assert reader.closed


def test_reader_opt_out(monkeypatch, tmp_path):
    monkeypatch.setenv("SCMM_RAW_READER", "python")
    assert open_batch(tmp_path / "file.raw", centroids=True, report=None) is None


class ParallelReader(Reader):
    def ReadIndex(self, first, last, centroid):
        data = self.Read(first, last, centroid, False, False)
        data.Mz = np.full(4, 200.)
        data.I = np.array([8., 9., 5., 7.], dtype=np.float32)
        data.Offsets = np.arange(5)
        data.Reference = data.I.copy()
        data.Workers = 2
        data.LiteCount = 4
        return data

    def ReadProfiles(self, numbers, profile):
        data = self.ReadSelected(numbers, False, profile, True)
        data.Mz, data.I = data.ProfileMz, data.ProfileI
        data.Offsets = data.ProfileOffsets
        data.Workers = 2
        return data


def test_inline_reference_uses_original_frames_and_exact_match_parameters(tmp_path):
    path = tmp_path / "sample.raw"
    exp = RawExperiment(ParallelReader(), path, True, lambda *_: None, reference=(np.array([200.]), 10.))
    signal = exp.inline_reference([200.], 10.)
    assert signal.dtype == np.float32
    assert signal.tolist() == [[8.], [9.], [5.], [7.]]
    assert exp.inline_reference([200.00001], 10.) is None
    assert exp.inline_reference([200.], 11.) is None
    data, meta = extract(path, exp, frame_range=(1, 3), rt_range=(2., 5.), collect_tic=True)
    assert data.index.tolist() == [2, 3]
    assert data.iloc[:, 0].tolist() == [5., 7.]
    assert meta.tic.tolist() == [5., 5.]
    assert "lite=4/4" in exp.reader_status and "Profile ×2" in exp.reader_status
    exp.close()


def test_incomplete_table_disables_inline(tmp_path):
    class Incomplete(ParallelReader):
        def ReadIndex(self, first, last, centroid):
            batch = super().ReadIndex(first, last, centroid)
            batch.Reference = None
            batch.Offsets = batch.CentroidOffsets
            batch.I = batch.CentroidI
            return batch

    path = tmp_path / "sample.raw"
    exp = RawExperiment(Incomplete(), path, True, lambda *_: None, reference=(np.array([200.]), 10.))
    assert exp.inline_reference([200.], 10.) is None
    assert extract(path, exp)[0].iloc[:, 0].tolist() == [8., 5., 7.]
    exp.close()


@pytest.mark.parametrize("operation", ["ReadIndex", "ReadProfiles"])
def test_reader_retries_failed_block_with_classic_reader(tmp_path, monkeypatch, operation):
    fast, classic = ParallelReader(), Reader()
    def fail(*_):
        raise IOError("unsupported RAW")
    monkeypatch.setattr(fast, operation, fail)
    monkeypatch.setattr(raw_batch, "_reader_type", lambda: lambda path: classic)
    path = tmp_path / "sample.raw"
    exp = RawExperiment(fast, path, True, lambda *_: None, reference=(np.array([200.]), 10.))
    exp.prefetch_tic(False, frame_range=None, rt_range=None)
    assert fast.closed and exp.reader is classic
    assert exp.inline_reference([200.], 10.) is None
    np.testing.assert_array_equal(exp.tic[[0, 2, 3]], [5., 5., 5.])
    exp.close()
    assert classic.closed


@pytest.mark.skipif(os.name != "nt", reason="Thermo reader requires Windows")
@pytest.mark.parametrize("setting", ["0", "False", "OFF"])
def test_v12_switch_retains_classic_reader(tmp_path, monkeypatch, setting):
    monkeypatch.setenv("SCMM_V12", setting)
    monkeypatch.delenv("SCMM_RAW_READER", raising=False)
    monkeypatch.setattr(raw_batch, "_reader_type", lambda: lambda path: Reader())
    exp = open_batch(tmp_path / "sample.raw", centroids=True, report=lambda *_: None,
                     reference=(np.array([200.]), 10.), workers=4)
    assert type(exp.reader) is Reader
    assert exp.inline_reference([200.], 10.) is None
    exp.close()
