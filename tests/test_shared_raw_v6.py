"""Failure and ownership tests for the shared RAW bridge."""
from contextlib import ExitStack
from types import SimpleNamespace
import ctypes as ct

import numpy as np
import pytest

from scMM.file import _shared_raw as raw
from scMM.file._native_frames import NativeFrames


@pytest.fixture
def cache(tmp_path):
    path = tmp_path / "test.raw"
    path.write_bytes(b"test")
    frames = SimpleNamespace(bounds=(100.,1200.), resolution=30000.)
    return NativeFrames(tmp_path,0,path,frames)


def test_close_once(cache):
    calls = []
    manager = SimpleNamespace(Dispose=lambda: calls.append("close"))
    adapter = SimpleNamespace(ThreadedFileFactory=lambda source: manager)
    owner = raw.SharedReader(cache,2,(adapter,None,None,None))
    with ExitStack() as stack:
        stack.callback(owner.close)
        owner.close()
    assert calls == ["close"]


@pytest.mark.parametrize("targets,ppm", [([],10.),([1.,2.],10.),([np.nan],10.),([1.],0.),([1.],np.inf)])
def test_unsupported_targets(cache,targets,ppm,monkeypatch):
    monkeypatch.setattr(raw,"bindings",lambda: pytest.fail("unsupported input must not open a reader"))
    with ExitStack() as stack:
        assert raw.open_reference(stack,cache,3,np.array(targets),ppm) is None
    assert not cache.file.exists()


def test_partial_cache_discarded(cache,monkeypatch):
    if raw.os.name != "nt" or ct.sizeof(ct.c_void_p) != 8:
        pytest.skip("Windows x64 reader")
    calls = []
    manager = SimpleNamespace(Dispose=lambda: calls.append("closed"))
    adapter = SimpleNamespace(ThreadedFileFactory=lambda source: manager)
    monkeypatch.setattr(raw, "bindings", lambda: (adapter,None,None,None))
    monkeypatch.setattr(raw, "_CENTROIDS", cache.path)
    monkeypatch.setattr(raw, "_PROFILES", cache.path)
    monkeypatch.setattr(raw.oms, "__version__", "3.5.0")
    monkeypatch.setattr(raw._resample, "_lib", object())
    monkeypatch.setattr(raw,"disk_usage",lambda path: SimpleNamespace(free=2**32))
    def fail(self,targets,ppm):
        cache.file.write_bytes(b"partial")
        cache.scans = [1]
        cache.lengths = [1]
        raise ValueError("simulated corrupt scan")
    monkeypatch.setattr(raw.SharedReader, "read", fail)
    with ExitStack() as stack:
        assert raw.open_reference(stack,cache,3,np.array([758.]),10.) is None
    assert not cache.file.exists() and not cache.scans and not cache.lengths
    assert calls == ["closed"]


@pytest.mark.parametrize("mode",["first","other","truncated","failure","changed"])
def test_private_accumulator_and_tic(cache,mode,monkeypatch):
    class Pipeline:
        def Sum(self,manager,scans,selected,tic,n,grid,size,total,kernel):
            assert manager == "same" and scans == [2,4,5] and selected == [4]
            assert size==4 and n==3 and kernel==1
            values=(ct.c_double*size).from_address(total)
            assert not any(values)
            values[1]=2.25
            if mode=="failure":
                raise RuntimeError("failed after partial sum")
            return np.arange(2 if mode=="truncated" else (3 if tic else 0),dtype=np.float64)
    cache.scans=[2,4,5]
    adapter=SimpleNamespace(ThreadedFileFactory=lambda path:"same")
    owner=raw.SharedReader(cache,3,(adapter,None,None,Pipeline()))
    monkeypatch.setattr(raw._resample,"_lib",SimpleNamespace(resample_add=ct.c_void_p(1)))
    monkeypatch.setattr(raw,"build_orbitrap_grid",lambda **kw: np.arange(4,dtype=np.float64))
    if mode=="changed":
        cache.path.write_bytes(b"changed")
        with pytest.raises(ValueError,match="changed"):
            owner.sum([4],cache.source,5.,True)
        return
    result=owner.sum([4],cache.source,5.,mode!="other")
    if mode in ("failure","truncated"):
        assert result is None
        return
    grid,intensity,tic=result
    assert intensity.dtype==np.float32
    np.testing.assert_equal(intensity,[0,2.25,0,0])
    if mode=="first":
        np.testing.assert_equal(tic,np.arange(3.))
    else:
        assert tic is None

