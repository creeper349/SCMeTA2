"""Exercise native centroid replay, preserving metadata, selection and exact masses."""
from contextlib import contextmanager
import numpy as np
import pandas as pd
import pyopenms as oms
import pytest
from scMM.file import eic, _native_frames as native
from scMM.processing_graph import EIC_DEFAULTS, PRESET_EIC_SETTINGS


@pytest.mark.parametrize('workers',[1,3])
@pytest.mark.parametrize('include_ms2',[False,True])
def test_replay_selection_tic_and_targets(tmp_path,monkeypatch,workers,include_ms2):
    path=tmp_path/'sample.raw'
    path.touch()
    exp=oms.MSExperiment()
    rows={}
    for i in range(90):
        scan=103+i*3
        spec=oms.MSSpectrum()
        spec.setMetaValue('thermo_scan_number',scan)
        spec.setNativeID('scan='+str(scan))
        spec.setMSLevel(2 if i%3==0 else 1)
        spec.setRT(i*0.5)
        spec.set_peaks((np.asarray([199.,200.,201.]),np.asarray([0.,400.+i,0.],dtype=np.float32)))
        exp.addSpectrum(spec)
        rows[scan]=(np.asarray([199.,200.,200.,201.,220.]),np.array([0.,33.+i,34.+i,44.+i,1.],np.float32))
    @contextmanager
    def read(_):
        yield rows.get
    monkeypatch.setattr(eic,'open_thermo_centroids',read)
    monkeypatch.setattr(native,'disk_usage',lambda p: type('D',(),{'free':2**32}))
    settings={**EIC_DEFAULTS,**PRESET_EIC_SETTINGS}
    source=object()
    store=native.NativeFrames(tmp_path,0,path,source)
    params=dict(ppm=10.,resolution=30000.,settings=settings,include_ms2=include_ms2,
                frame_range=(12,81),rt_range=(9.,32.),collect_tic=True,parallel_workers=workers)
    _,meta=eic.align_file_eic(path,exp,[200.],capture=store,**params)
    assert store.ready(meta)
    assert store.matches(source) and not store.matches(object())
    assert store.selected_scans({22,20}) == [163,169]
    assert store.selected_scans([1]) is None
    for keep_tic in [False,True]:
        params['collect_tic']=keep_tic
        targets=np.array([220.,200.,199.999,199.,200.001,201.,199.99,210.,201.])
        ref,mref=eic.align_file_eic(path,exp,targets,**params)
        out,mout=eic.align_file_eic(path,None,targets,replay=store,**params)
        pd.testing.assert_frame_equal(mref,mout,check_exact=True)
        pd.testing.assert_frame_equal(ref,out,check_exact=True)
        assert ref.values.tobytes()==out.values.tobytes()
    path.write_bytes(b'change')
    assert not store.matches(source)


@pytest.mark.parametrize('reason',['missing','unsorted','space','invalid'])
def test_no_cache_on_incomplete_or_unusable(tmp_path,monkeypatch,reason):
    path=tmp_path/'mock.raw'
    path.touch()
    store=native.NativeFrames(tmp_path,0,path,object())
    monkeypatch.setattr(native,'disk_usage',lambda p: type('D',(),{'free':0 if reason=='space' else 2**32}))
    def read(number):
        if number==1 and reason=='missing':
            return None
        mz=np.array([2.,1.] if reason=='unsorted' else [1.,2.])
        if reason=='invalid': mz[0]=np.nan
        return mz,np.ones(2,np.float32)
    with store.capture(read) as get:
        for n in range(3): get(n)
    assert not store.ready(pd.DataFrame(index=[1,2,3]))

