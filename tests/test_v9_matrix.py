"""The virtual table must preserve both values and their row/column identities."""
import json
import zlib

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

from scMM.matrix_view import matrix_payload


def _fixture():
    x = np.arange(320 * 90, dtype=np.float32).reshape(320, 90) / 7
    x[289, 63:66] = [np.nan, np.inf, -np.inf]
    obs = pd.DataFrame({"group": pd.Categorical(["A", None] * 160)}, index=[f"id{i}" for i in range(320)])
    var = pd.DataFrame({"mz": np.arange(90) + 0.5}, index=[f"v{i}" for i in range(90)])
    return AnnData(x, obs=obs, var=var)


@pytest.mark.parametrize("dtype", ["<f4", ">f8"])
def test_preload_exact(dtype):
    data = _fixture()
    x = np.asfortranarray(data.X, dtype=dtype)
    x.flags.writeable = False
    initial = matrix_payload(data, x, "group", "mz", {})
    assert initial["preload"] and "packed" not in initial
    assert np.shape(initial["values"]) == (256, 64)
    packet = matrix_payload(data, x, "group", "mz", {"full": True, "ticket": 7})
    assert packet["ticket"] == 7
    assert packet["observations"] == ["A", None] * 160
    assert packet["annotations"] == data.var.mz.tolist()
    assert packet["cell_ids"] == data.obs_names.tolist()
    assert packet["features"] == data.var_names.tolist()
    assert zlib.decompress(packet.pop("packed")) == x.astype(f"<f{packet['itemsize']}").tobytes()
    json.dumps(packet, allow_nan=False)


@pytest.mark.parametrize("sparse", [False, True])
def test_window_matches_source(sparse):
    data = _fixture()
    x = csr_matrix(data.X) if sparse else data.X
    req = {"row": 288, "col": 62, "full": sparse}
    block = matrix_payload(data, x, None, None, req)
    assert block["cell_ids"] == block["observations"] == data.obs_names[288:].tolist()
    assert block["features"] == data.var_names[62:].tolist()
    assert block["annotations"] == [""] * 28
    vals = data.X[288:, 62:]
    assert block["values"] == np.where(np.isfinite(vals), vals.astype(float), None).tolist()
    json.dumps(block, allow_nan=False)


def test_large_matrix_stays_windowed():
    data = _fixture()
    x = np.broadcast_to(np.float32(1), (200_000, 90))
    packet = matrix_payload(data, x, None, None, {"full": True})
    assert not packet["preload"] and "packed" not in packet
    assert np.shape(packet["values"]) == (256, 64)

