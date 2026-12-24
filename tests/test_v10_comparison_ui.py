from types import SimpleNamespace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import anndata as ad

from scMM.comparison_ui import (comparison_state, difference_table, load_apex,
                               membership, peak_order, save_selection, _csv)
from scMM.cell_view import _validated


def sample():
    return ad.AnnData(np.ones((4, 3)), obs=pd.DataFrame(
        dict(source_file=['1.raw'] * 4, frame_id=list(range(4))), index=list("abcd")))


def test_session_storage_isolated_and_frozen():
    st = SimpleNamespace(session_state={})
    data = sample()
    state = comparison_state(st, data)
    rows = np.array([2, 0, 2])
    assert save_selection(state, rows, "") == "群 A"
    rows[:] = 3
    assert state["groups"]["群 A"].tolist() == [0, 2]
    assert comparison_state(st, data) is state
    with pytest.raises(ValueError):
        save_selection(state, [2, 0], "new")
    with pytest.raises(ValueError):
        save_selection(state, [0], "群 A")
    with pytest.raises(ValueError):
        save_selection(state, [2], "=0")
    assert not comparison_state(st, data.copy())["groups"]
    state = comparison_state(st, data)
    save_selection(state, [1, 3], "other")
    data.obs_names = list("dcba")
    assert not comparison_state(st, data)["groups"]


def test_apex_cache_is_bounded_and_reuses_single_preview(monkeypatch):
    st = SimpleNamespace(session_state={})
    data = sample()
    state = comparison_state(st, data)
    calls = []
    def read_cell(data, position, raw_dir=None):
        calls.append((position, raw_dir))
        return object()
    monkeypatch.setattr("scMM.file.cell_spectrum.read_cell_spectrum", read_cell)
    first = load_apex(state, data, 0)
    assert load_apex(state, data, 0) is first
    assert load_apex(state, data, 0, refresh=True) is not first
    assert len(calls) == 2
    for i in range(30):
        load_apex(state, data, 0, directory=str(i))
    assert len(state["cache"]) == 24


def test_delta_members_and_ratios():
    data = sample()
    mz = np.array([500., 501., 502., 503.])
    mat = np.array([[4., 1., 0., 0.], [2., 0., 5., 0.]])
    df = difference_table(mz, mat, ["a","b"], (0,1), detection=mat/5, features=list("wxyz"))
    assert df["m/z"].tolist() == [502.,500.,501.,503.]
    assert df["A − B"].tolist() == [-5., 2., 1., 0.]
    assert np.isnan(df["A / B"].iloc[2:]).all()
    assert df["检出率差 (百分点)"].tolist() == [-100.,40.,20.,0.]
    assert df["A / B"].iloc[:2].tolist() == [0.,2.]
    reverse = difference_table(mz, mat, ["a","b"], (1,0))
    np.testing.assert_array_equal(reverse["A − B"], -df["A − B"])
    m = membership(data, ["a","b"], [np.array([0,2]), np.array([1,2])])
    assert m["矩阵行号"].tolist() == [1,3,2,3]
    assert m["细胞 ID"].tolist() == list("acbc")
    np.testing.assert_array_equal(pd.read_csv(BytesIO(_csv(df)))["A − B"], df["A − B"])


def test_multiselect_preserves_order_and_gates_keep_sorted_rows():
    event = {"multi":True, "ids":[3, 1, 1, 0], "token":"t"}
    assert _validated(event,"t",np.arange(4)).tolist() == [3, 1, 0]
    event["multi"]=False
    assert _validated(event,"t",np.arange(4)).tolist() == [0, 1, 3]


@pytest.mark.parametrize("name,expected",[
    ("全部",[1,2,0,3]), ("A 较高",[1,0]), ("B 较高",[2]),
    ("仅 A 检出",[1]), ("仅 B 检出",[2]), ("共同检出",[0])])
def test_subset(name,expected):
    a = np.array([2.,4.,0.,0.])
    b = np.array([1.,0.,3.,0.])
    assert peak_order(a-b,a,b,a-b,name).tolist()==expected

