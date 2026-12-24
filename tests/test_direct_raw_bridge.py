"""Verify rollback at the optional full-file MS1 bridge boundary."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scMM.file import _raw_bridge as bridge
from scMM.file._native_frames import NativeFrames


@pytest.mark.parametrize("failure",["missing","space","exception","incomplete","other_openms"])
def test_ms1_bridge_falls_back_without_partial_cache(tmp_path, monkeypatch, failure):
    raw_path=tmp_path/"test.raw"
    raw_path.touch()
    store=NativeFrames(tmp_path,0,raw_path,object())
    if failure=="missing":
        monkeypatch.setattr(bridge,"_BRIDGE",tmp_path/"absent.dll")
    elif failure=="other_openms":
        monkeypatch.setattr(bridge.oms,"__version__","unknown")
    elif failure=="space":
        monkeypatch.setattr(bridge,"disk_usage",lambda p:SimpleNamespace(free=0))
    else:
        def interrupted(cache,*args):
            cache.file.write_bytes(b'truncated')
            cache.lengths.append(5)
            cache.scans.append(1)
            cache.meta=pd.DataFrame(index=[0])
            if failure=="exception": raise OSError("simulated RAW read interruption")
            return None
        monkeypatch.setattr(bridge,"_read",interrupted)
    assert bridge.stream_native_reference(store, True) is None
    assert not store.file.exists()
    assert not store.scans and not store.lengths and store.meta is None


@pytest.mark.parametrize("restrict",["rt_range","frame_range","include_ms2","lockmass","profile","legacy"])
def test_nondefault_raw_keeps_original_path(tmp_path,monkeypatch,restrict):
    from scMM.file import graph_processing as gp
    from scMM.processing_graph import EIC_DEFAULTS, PRESET_EIC_SETTINGS
    from scMM.workflows import ProcessingConfig
    path=tmp_path/"s.raw"
    path.touch()
    config=ProcessingConfig(str(path), str(tmp_path/"out.h5ad"),[200.])
    if restrict in ('rt_range','frame_range'):
        setattr(config, restrict, (0,255))
    run=gp.ProcessingRun(config,{},tmp_path,save_preview=True,metadata=None)
    frames=gp.FrameSource([path],(100.,500.),30000.,restrict!='include_ms2',object() if restrict=='lockmass' else None)
    axis=gp.MassAxis(np.array([200.]),"reference")
    params={**EIC_DEFAULTS,**PRESET_EIC_SETTINGS,"ppm_tol":10.}
    if restrict=='profile': params["reuse_file_centroids"]=False
    if restrict=='legacy': params["centroid_match"]="legacy_max"
    def reject(*a,**k):
        pytest.fail("Untrimmed native-only path used for different settings")
    calls=[]
    def source(*a,**k):
        calls.append(a[0])
        return None, {}
    monkeypatch.setattr(bridge,'stream_native_reference',reject)
    monkeypatch.setattr(run,'source',source)
    monkeypatch.setattr(run,'_align_eic',lambda *a,**k: (pd.DataFrame([[0.]]),pd.DataFrame(index=[0])))
    run.eic(frames,axis,'reference_eic',params,lambda *a: None)
    assert calls==[path]

