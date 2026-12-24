"""Regression tests for RAW ordering, atomic fallback and TIC replay."""
from types import SimpleNamespace
from threading import Event, get_ident

import numpy as np
import pandas as pd
import pytest

from scMM.file import _batch_pipeline as pipe
from scMM.file import _fused_profiles as fused
from scMM.file.graph_processing import FrameSource, MassAxis, Traces, Windows
from scMM.processing_graph import execution_order, workflow_template


def test_exact_dependencies_only():
    plan = execution_order(workflow_template())
    assert pipe.eligible_chain(plan)
    assert not pipe.eligible_chain(plan[:-1])
    plan[7][1]["eic"] = plan[2][0]["id"]
    assert not pipe.eligible_chain(plan)


def test_missing_dll(monkeypatch,tmp_path):
    monkeypatch.setattr(fused, "_DLL", tmp_path/"absent.dll")
    assert fused.fused_profile_sum(tmp_path/"sample.raw",[7, 9],[7],(100., 1200.),30000.,5.,4,None) is None


@pytest.fixture
def sample(tmp_path,monkeypatch):
    files = [tmp_path/(name+".raw") for name in ("z", "b", "a")]
    for path in files:
        path.touch()
    frames = FrameSource(files,(100., 1200.),30000.,True,None)
    axis = MassAxis(np.array([758.5659]),"reference",reference_mz=[758.5659])
    settings = dict(extraction_method="centroid",reuse_file_centroids=True,centroid_match="nearest")
    traces = Traces(axis, {}, {}, 10., frames, settings)
    last = Event()
    def read(cache,collect_tic,threads):
        assert not collect_tic
        cache.scans = [2, 4, 7, 9]
        cache.meta = pd.DataFrame({"rt":[1.,2.,3.,4.]},index=[1,3,6,8])
        return {"name":cache.path.stem}, "simulated"
    def align(cache,targets,ppm,**kw):
        return pd.DataFrame({targets[0]: np.ones(4,dtype=np.float32)},index=cache.meta.index),cache.meta.copy()
    def cells(local,params,report,*,allow_unobserved):
        path = next(iter(local.frames))
        result = dict(reference_signal=np.ones(4),window_ranges=[(0,1),(1,2),(3,3)],
                      reference_confirmed=[True,True,False])
        return Windows(local,axis.mz,"union",{path:result},height_qc={})
    def profile(path,scans,*args):
        assert scans == [2,4,7]
        if path == files[-1]:
            last.set()
        return np.arange(3.),np.full(3, [-1e20, 1.0][files.index(path)-1],dtype=np.float32)
    def fusion(path,all_scans,scans,*args):
        assert all_scans == [2,4,7,9] and scans == [2,4,7]
        assert last.wait(5)
        return np.arange(3.),np.full(3,1e20,dtype=np.float32),np.arange(4.)
    monkeypatch.setattr(pipe,"_read",read)
    monkeypatch.setattr(pipe.NativeFrames,"align",align)
    monkeypatch.setattr(pipe,"fused_profile_sum",fusion)
    monkeypatch.setattr(pipe,"ordered_profile_sum",profile)
    run = SimpleNamespace(directory=tmp_path,inner=16,save_preview=True,records={},native_frames={},
                          config=SimpleNamespace(rt_range=None,file_ranges=None,frame_range=None),cells=cells)
    return run,traces


def test_original_order_and_tic(sample):
    run,traces = sample
    files = traces.source.files
    callbacks = []
    out,windows,spectrum = pipe.reference_and_sum(run,traces,{},5.,lambda f,m: callbacks.append((m,get_ident())))
    assert out is windows.eic
    for mapping in (windows.detected,out.frames,out.metadata,run.records,run.native_frames):
        assert list(mapping) == files
    assert callbacks == [(x.name,get_ident()) for x in files]
    assert spectrum.intensity.tobytes() == np.ones(3,dtype=np.float32).tobytes()
    np.testing.assert_array_equal(out.metadata[files[0]]["tic"],np.arange(4.))
    np.testing.assert_array_equal(run.native_frames[files[0]].meta["tic"],np.arange(4.))
    assert all("tic" not in out.metadata[path] for path in files[1:])


@pytest.mark.parametrize("reason",["trim", "profile", "threads", "centroid", "missing", "lockmass", "ms2", "duplicate"])
def test_fallback_without_publication(sample,monkeypatch,reason):
    run,traces = sample
    if reason == "trim":
        run.config.frame_range = (1,3)
    if reason == "profile":
        monkeypatch.setattr(pipe,"ordered_profile_sum",lambda *a: None if a[0]==traces.source.files[1]
                            else (np.arange(3.),np.ones(3,dtype=np.float32)))
        monkeypatch.setattr(pipe,"fused_profile_sum",lambda *a: (np.arange(3.),np.ones(3,dtype=np.float32),np.arange(4.)))
    if reason == "threads":
        run.inner = 1
    if reason == "centroid":
        traces.settings["centroid_match"] = "sum"
    if reason == "missing":
        monkeypatch.setattr(pipe,"fused_profile_sum",lambda *a: None)
    if reason == "lockmass":
        traces.source.lockmass = object()
    if reason == "ms2":
        traces.source.exclude_ms2 = False
    if reason == "duplicate":
        traces.source.files.append(traces.source.files[0])
    assert pipe.reference_and_sum(run,traces,{},5.,lambda *a:None) is None
    assert not run.records and not run.native_frames
    assert not traces.frames and not traces.metadata

