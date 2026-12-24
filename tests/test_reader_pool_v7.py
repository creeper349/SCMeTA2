"""Pipe integrity, reader ownership and compatibility without vendor files or processes."""
from contextlib import ExitStack
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from scMM.file import _reader_pool as ipc, _shared_raw as raw
from scMM.file._native_frames import NativeFrames


def test_pipe_preserves_bits_and_message_boundaries():
    vectors = [
        np.array([5, 7, 8], dtype="<i4"),
        np.array([2**42 + 1], dtype="<i8"),
        np.array([0x80000000, 1, 0x7fc12345], dtype="<u4").view("<f4")[::-1],
        np.array([0x7ff8000000001234, 1, 0x8000000000000000], dtype="<u8").view("<f8"),
        np.empty(0, dtype="<f8"),
    ]
    stream = BytesIO()
    ipc.send(stream, {"name": "测试 1.raw"}, vectors)
    ipc.send(stream, {"op": "close"})
    stream.seek(0)
    header = ipc.receive(stream)
    assert header["name"] == "测试 1.raw"
    assert len(header["vectors"]) == len(vectors)
    for args, expected in zip(header["vectors"], vectors):
        actual = ipc.receive_vector(stream, *args)
        assert actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()
    assert ipc.receive(stream)["op"] == "close"
    with pytest.raises(EOFError):
        ipc.receive(stream)


def test_pipe_rejects_truncation_and_invalid_layout():
    with pytest.raises(EOFError):
        ipc.receive_vector(BytesIO(b"\0" * 15), "<f8", 2)
    for args in [("<f4", -1), ("O", 0), ("<u8", 0)]:
        with pytest.raises(ValueError):
            ipc.receive_vector(BytesIO(), *args)


class FakeWorker:
    def __init__(self):
        self.broken = False
        self.stops = 0
        self.exit_code = None
        self.process = SimpleNamespace(pid=100, poll=lambda: self.exit_code)

    def signal_stop(self):
        pass

    def stop(self):
        self.stops += 1


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setenv("SCMETA_RAW_PROCESSES", "2")
    monkeypatch.setattr(ipc, "_Worker", FakeWorker)
    monkeypatch.setattr(ipc, "pool", ipc.ReaderPool())
    return ipc.pool


def test_reuse_capacity_and_shutdown(pool):
    first, second = pool.acquire(), pool.acquire()
    assert first is not second and pool.acquire() is None
    pool.release(first)
    assert pool.acquire() is first
    first.broken = True
    pool.release(first)
    assert first.stops == 1
    pool.release(second)
    second.exit_code = 1
    third = pool.acquire()
    assert third not in (first, second) and second.stops == 1
    pool.release(third)
    pool.shutdown()
    pool.shutdown()
    assert third.stops == 1 and not pool.busy and not pool.idle


def test_close_failure_discards_worker_once(pool):
    worker = pool.acquire()

    def fail(op):
        assert op == "close"
        raise EOFError

    worker.call = fail
    reader = ipc.ProcessReader(worker, None, 2)
    reader.close()
    reader.close()
    assert worker.broken and worker.stops == 1 and not pool.busy and not pool.idle


@pytest.fixture
def cache(tmp_path):
    path = tmp_path / "small.raw"
    path.write_bytes(b"mock")
    frames = SimpleNamespace(bounds=(100., 1200.), resolution=30000.)
    return NativeFrames(tmp_path, 0, path, frames)


@pytest.mark.parametrize("mode,fail,expected", [
    ("auto", False, ["lite"]),
    ("auto", True, ["lite", "classic"]),
    ("classic", False, ["classic"]),
])
def test_lite_compatibility(cache, monkeypatch, mode, fail, expected):
    monkeypatch.setenv("SCMETA_RAW_READER", mode)
    monkeypatch.setattr(raw, "_timestamp", lambda date: 1.)
    calls = []
    rows = SimpleNamespace(Count=1, Scans=[2], Lengths=[1], Frames=[0], RT=[1.], Signal=[3.25])

    def lite(*args):
        calls.append("lite")
        if fail:
            cache.file.write_bytes(b"incomplete")
            raise RuntimeError("unsupported scan")
        cache.file.write_bytes(bytes(12))
        return rows

    def classic(*args):
        calls.append("classic")
        assert not cache.file.exists()
        cache.file.write_bytes(bytes(12))
        return rows

    accessor = SimpleNamespace(
        IsOpen=True, IsError=False, InAcquisition=False, SelectInstrument=lambda *_: None,
        RunHeaderEx=SimpleNamespace(FirstSpectrum=2, LastSpectrum=2),
        FileHeader=SimpleNamespace(CreationDate=None), Dispose=lambda: None,
        GetInstrumentData=lambda: SimpleNamespace(Model="Mock"),
    )
    manager = SimpleNamespace(CreateThreadAccessor=lambda: accessor, Dispose=lambda: None)
    api = (SimpleNamespace(ThreadedFileFactory=lambda _: manager), SimpleNamespace(MS=1),
           SimpleNamespace(ReadLite=lite, Read=classic), None)
    reader = raw.SharedReader(cache, 2, api)
    try:
        _, data, _ = reader.read(np.array([758.]), 10.)
    finally:
        reader.close()
    assert calls == expected and reader.used_lite == (expected == ["lite"])
    assert cache.scans == [2] and cache.lengths == [1] and data.iat[0, 0] == 3.25


def test_failed_worker_retries_locally_without_partial_file(pool, cache, monkeypatch):
    if raw.os.name != "nt" or raw.ct.sizeof(raw.ct.c_void_p) != 8:
        pytest.skip("Windows x64 reader")
    monkeypatch.setattr(raw, "_CENTROIDS", cache.path)
    monkeypatch.setattr(raw, "_PROFILES", cache.path)
    monkeypatch.setattr(raw.oms, "__version__", "3.5.0")
    monkeypatch.setattr(raw._resample, "_lib", object())
    monkeypatch.setattr(raw, "disk_usage", lambda _: SimpleNamespace(free=2**32))
    worker = pool.acquire()
    pool.release(worker)

    def fail(op, **kwargs):
        assert op == "read"
        worker.broken = True
        cache.file.write_bytes(b"incomplete")
        raise EOFError

    worker.call = fail
    closed = []
    manager = SimpleNamespace(Dispose=lambda: closed.append(True))
    adapter = SimpleNamespace(ThreadedFileFactory=lambda _: manager)
    monkeypatch.setattr(raw, "bindings", lambda: (adapter, None, None, None))

    def local_read(self, targets, ppm):
        assert not cache.file.exists()
        return "ok", None, None

    monkeypatch.setattr(raw.SharedReader, "read", local_read)
    with ExitStack() as lifetime:
        result = raw.open_reference(lifetime, cache, 2, np.array([758.]), 10., isolated=True)
        assert isinstance(result[0], raw.SharedReader) and result[1] == "ok"
    assert worker.stops == 1 and not pool.busy and not pool.idle and closed == [True]


