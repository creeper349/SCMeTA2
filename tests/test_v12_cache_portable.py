"""Portable coordinate snapshots: exact replay, validation and per-session eviction."""
from io import BytesIO
import json
import zipfile

import numpy as np
import pytest

from scMM.analysis import embedding_cache as cache


X = np.arange(15., dtype="<f8").reshape(5, 3)
ROWS = ["a", "b", "c", "d", "细胞五"]
FEATURES = ["PC1", "PC2", "PC3"]
PARAMS = {"seed": 42, "mode": "exact", "algorithm": "unit-v1", "kwargs": {"n_neighbors": 3}}


def _digest(matrix=X, rows=ROWS, features=FEATURES, layer="raw", representation="X_pca"):
    return cache.data_fingerprint(matrix, rows, features, layer, representation)


def _entry(seed=42, coordinates=X[:, :2]):
    return cache.make_entry(_digest(), "umap", {**PARAMS, "seed": seed}, coordinates,
                            environment={"system": "origin", "worker_count": 2})


def test_fingerprint_covers_every_value_and_both_ordered_axes():
    baseline = _digest()
    assert _digest(np.asfortranarray(X)) == _digest(X.astype(">f8")) == baseline
    assert _digest(X.copy(), np.asarray(ROWS), tuple(FEATURES)) == baseline
    changed = X.copy()
    changed[3, 2] = np.nextafter(changed[3, 2], np.inf)
    assert _digest(changed) != baseline
    changed[:] = X
    changed[0, 0] = -0.
    assert _digest(changed) != baseline
    assert _digest(rows=ROWS[::-1]) != baseline
    assert _digest(features=FEATURES[::-1]) != baseline
    assert _digest(representation="X_other") != baseline
    assert _digest(representation=None) != baseline
    assert _digest(layer="log") != baseline
    assert _digest(rows=["ab", "c", "d", "e", "f"]) != _digest(rows=["a", "bc", "d", "e", "f"])
    assert _digest(X + 1) != baseline  # same obsm key, changed representation


def test_parameter_fingerprint_is_canonical_and_independent_of_input():
    expected = cache.parameter_fingerprint("umap", PARAMS)
    reordered = {"kwargs": {"n_neighbors": np.int64(3)}, "algorithm": "unit-v1",
                 "mode": "exact", "seed": np.int32(42)}
    assert cache.parameter_fingerprint("umap", reordered) == expected
    assert cache.canonical_json({"v": (np.float64(.25), np.bool_(True))}) == b'{"v":[0.25,true]}'
    assert cache.canonical_json(np.array([2, 3])) == b"[2,3]"
    for field, value in (("seed", 43), ("mode", "fast"), ("algorithm", "unit-v2"),
                         ("kwargs", {"n_neighbors": 4})):
        assert cache.parameter_fingerprint("umap", {**PARAMS, field: value}) != expected
    assert cache.parameter_fingerprint("tsne", PARAMS) != expected
    assert cache.make_entry(_digest(layer="other"), "umap", PARAMS, X).parameter_digest == expected


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_npz_round_trip_is_exact_and_machine_independent(monkeypatch, dims):
    coordinates = np.asfortranarray(X[:, :dims].astype(">f8"))
    coordinates[0, 0] = -0.
    coordinates[-1, -1] = np.nextafter(1., 2.)
    entry = _entry(coordinates=coordinates)
    expected = coordinates.astype("<f8").tobytes()
    payload = cache.save_cache(entry)
    assert payload == cache.save_cache(entry)
    assert "细胞五".encode() not in payload
    with np.load(BytesIO(payload), allow_pickle=False) as package:
        assert set(package.files) == {"metadata", "coordinates"}
        assert package["metadata"].dtype == np.uint8
        assert package["coordinates"].dtype.str == "<f8"
        assert package["coordinates"].tobytes() == expected
        info = json.loads(package["metadata"].tobytes())
        assert info["parameter_digest"] == entry.parameter_digest
        assert info["data_digest"] == entry.data_digest
    monkeypatch.setattr(cache, "_source_environment", lambda: {"system": "different machine"})
    uploaded = BytesIO(payload)
    uploaded.seek(17)
    result = cache.load_cache(uploaded, _digest(), expected_rows=5)
    assert uploaded.tell() == 17
    assert result.coordinates.shape == (len(ROWS), dims)
    assert result.coordinates.tobytes() == expected
    assert result.environment["system"] == "origin"
    assert result.environment["worker_count"] == 2
    assert result.method == "umap" and result.params == PARAMS
    assert cache.save_cache(result) == payload
    with pytest.raises(cache.CacheError, match="输入数据不匹配"):
        cache.load_cache(payload, _digest(rows=ROWS[::-1]))
    with pytest.raises(cache.CacheError, match="行数"):
        cache.load_cache(payload, _digest(), expected_rows=4)


def test_snapshot_cannot_be_modified_by_callers():
    params = {"seed": 42, "settings": {"mode": "exact"}}
    source = X.copy()
    entry = cache.make_entry(_digest(), "test", params, source)
    params["settings"]["mode"] = "fast"
    source.fill(0.)
    entry.params["settings"]["mode"] = "other"
    entry.environment.clear()
    assert entry.params["settings"]["mode"] == "exact" and "python" in entry.environment
    np.testing.assert_array_equal(entry.coordinates, X)
    assert entry.coordinates.flags.c_contiguous
    with pytest.raises(ValueError):
        entry.coordinates.setflags(write=True)
    with pytest.raises(ValueError):
        entry.coordinates[0, 0] = 3


@pytest.mark.parametrize("bad", [
    {"matrix": np.zeros((5, 3, 1))}, {"matrix": np.full((5, 3), np.nan)},
    {"features": FEATURES[:-1]}, {"rows": "abcde"}, {"rows": set(ROWS)},
])
def test_invalid_inputs_do_not_create_keys(bad):
    with pytest.raises(cache.CacheError):
        _digest(**bad)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, {1: "number key"}, object()])
def test_invalid_parameters_fail_early(invalid):
    with pytest.raises(cache.CacheError):
        cache.parameter_fingerprint("umap", {"param": invalid})


def _members():
    with zipfile.ZipFile(BytesIO(cache.save_cache(_entry()))) as z:
        return {name: z.read(name) for name in z.namelist()}


def _npy(array):
    stream = BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def _pack(members, compression=zipfile.ZIP_STORED):
    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=compression) as z:
        for name, body in members.items():
            z.writestr(name, body)
    return output.getvalue()


@pytest.mark.parametrize("item", ["parameter_digest", "data_digest", "environment", "params",
                                  "method", "version", "format", "shape", "checksum", "new_key"])
def test_modified_metadata_is_rejected_even_with_valid_zip_crc(item):
    contents = _members()
    meta = json.loads(np.load(BytesIO(contents["metadata.npy"]), allow_pickle=False).tobytes())
    meta[item] = {"system": "changed"} if item in {"environment", "params"} else "changed"
    contents["metadata.npy"] = _npy(np.frombuffer(cache.canonical_json(meta), dtype="u1"))
    with pytest.raises(cache.CacheError):
        cache.load_cache(_pack(contents), _digest())


def test_wrong_coordinate_type_content_shape_and_unsafe_array_headers_are_rejected():
    contents = _members()
    for array in (X[:, :2] + 1, X[:, :2].astype("float32"), X[:, :2].T.copy(),
                  np.ones((5, 2, 1)), np.full((5, 2), np.inf)):
        contents["coordinates.npy"] = _npy(array)
        with pytest.raises(cache.CacheError):
            cache.load_cache(_pack(contents), _digest())
    for descr, shape in (("|O", (5, 2)), ("<f8", (10**12, 2))):
        stream = BytesIO()
        np.lib.format.write_array_header_1_0(stream, dict(descr=descr, fortran_order=False, shape=shape))
        contents["coordinates.npy"] = stream.getvalue()
        with pytest.raises(cache.CacheError):
            cache.load_cache(_pack(contents), _digest())


def test_bounded_package_reader_and_size_limits(monkeypatch):
    contents = _members()
    payload = _pack(contents)
    wrong = (b"unknown", payload[:-5], payload + b"unexpected",
             _pack({**contents, "unexpected": b""}), _pack(contents, zipfile.ZIP_DEFLATED),
             _pack({"bad/path": b"", "coordinates.npy": contents["coordinates.npy"]}))
    for package in wrong:
        with pytest.raises(cache.CacheError):
            cache.load_cache(package, _digest())
    monkeypatch.setattr(cache, "_MAX_COORD", 16)
    with pytest.raises(cache.CacheError):
        _entry()
    with pytest.raises(cache.CacheError):
        cache.load_cache(payload, _digest())
    monkeypatch.setattr(cache, "MAX_PACKAGE_BYTES", len(payload) - 1)
    with pytest.raises(cache.CacheError, match="大小"):
        cache.load_cache(payload, _digest())


def test_lru_is_session_local_bounded_and_uses_both_digests():
    a, b, c = _entry(31), _entry(32), _entry(33)
    one, two = cache.EmbeddingCache(max_entries=2), cache.EmbeddingCache()
    assert one.put(a) and one.put(b) and len(one) == 2
    assert two.get(a.data_digest, a.parameter_digest) is None
    assert one.get(_digest(layer="other"), a.parameter_digest) is None
    assert one.get(a.data_digest, a.parameter_digest) is a
    assert one.put(c) and one.get(b.data_digest, b.parameter_digest) is None
    assert one.nbytes == a.nbytes + c.nbytes
    replacement = _entry(31, X[:, 1:])
    assert one.put(replacement) and len(one) == 2
    assert one.get(a.data_digest, a.parameter_digest) is replacement
    one.clear()
    assert len(one) == one.nbytes == 0
    bounded = cache.EmbeddingCache(max_bytes=a.nbytes)
    assert bounded.put(a) and bounded.put(b) and len(bounded) == 1
    assert not bounded.put(_entry(33, X)) and len(bounded) == 1
    assert not cache.EmbeddingCache(max_entries=0).put(c)
