import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scMM.file.eic import extraction_preview, select_preview_features
from scMM.file import _parallel_profiles as profile
from scMM.file import _raw_bridge as reader
from scMM.file._native_frames import NativeFrames
from scMM.util.peak import _centered_statistic, _median_deviation


@pytest.mark.parametrize("density", [.04, .65])
@pytest.mark.parametrize("irregular", [True,False])
@pytest.mark.parametrize("selected", [[],[1,4,7,8,15]])
def test_deferred_preview(tmp_path,density,irregular,selected):
    rng=np.random.default_rng(702)
    a=rng.random((301,60)).astype("f4")
    a[a>density]=0
    data=pd.DataFrame(a,columns=np.arange(60)+100.3)
    rt=np.linspace(0.,1900.,301)
    if irregular:
        rt[5::37]=np.nan
    detection=dict(peak_frames=np.array([0,57]),reference_confirmed=np.array([True,False]),
        cell_mask=np.arange(len(a))<5,reference_indices=np.array([0,1]),
        kept_columns=pd.Series([False]*60))
    keys=data.columns.astype(str)[selected]
    retain={k:k for k in keys}
    def preview(cols):
        info=extraction_preview(data,rt,detection,tmp_path/'test.raw',shared_axis=True,
             reference_trace=data.iloc[:,:2],tic=a.sum(axis=1),final_features=cols)
        return select_preview_features(info,retain)
    expected,actual=preview(None),preview(set(keys))
    assert expected.keys()==actual.keys()
    for key,x in expected.items():
        y=actual[key]
        if sparse.issparse(x):
            assert sparse.isspmatrix_csc(y)
            assert x.shape==y.shape
            for name in ('indices','indptr','data'):
                assert getattr(x,name).tobytes()==getattr(y,name).tobytes()
        elif isinstance(x,np.ndarray):
            np.testing.assert_array_equal(x,y)
        else:
            assert x==y


def test_serial_retry_after_partial_blocks(tmp_path,monkeypatch):
    file=tmp_path/'file.raw'
    file.touch()
    store=NativeFrames(tmp_path,0,file,object())
    calls=[]
    def fail_once(store,tic,report,workers=1):
        calls.append(workers)
        assert not store.file.exists()
        store.file.write_bytes(b'abcd')
        if workers>1:
            raise RuntimeError("unavailable independent RAW reader")
        return {"name":"source"}
    monkeypatch.setattr(reader,"_BRIDGE",file)
    monkeypatch.setattr(reader,"_read",fail_once)
    if reader.os.name!="nt":
        pytest.skip("Windows RAW reader only")
    assert reader.stream_native_reference(store,False,workers=16)=={"name":"source"}
    assert calls==[16,1]


def test_profile_fallback_before_open(monkeypatch,tmp_path):
    monkeypatch.setattr(profile,"_DLL",tmp_path/'missing.dll')
    assert profile.ordered_profile_sum(tmp_path/'sample.raw',list(range(1,130)),
                                      (100.,1200.),30000.,5.,4,None) is None


@pytest.mark.parametrize("workers",[2,4,6])
def test_spectrum_statistic_preserves_partitions(workers):
    v=np.random.default_rng(758).normal(size=19983)
    idx=np.arange(v.size)
    expected=_centered_statistic(v,101,idx,_median_deviation)
    other=_centered_statistic(v,101,idx,_median_deviation,workers)
    assert other.tobytes()==expected.tobytes()

