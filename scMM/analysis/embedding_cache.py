"""Portable exact coordinate replay and a bounded per-session embedding cache.

The NPZ contains exactly two stored, pickle-free NPY arrays. The input digest
binds the coordinates to ordered fitting data, without including the observations
or their names in the file. Checksums detect mismatches and accidental damage,
not the identity of the person who prepared a package.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from importlib import metadata
from io import BytesIO
import json
import math
import operator
import platform
import re
import struct
import zipfile

import numpy as np


_FORMAT = "SCMeTA2.embedding"
_VERSION = 1
_MAX_META = 1024 * 1024
_MAX_COORD = 64 * 1024 * 1024
MAX_PACKAGE_BYTES = _MAX_META + _MAX_COORD + 4096
_DIGEST = re.compile(r"[0-9a-f]{64}")
_MEMBERS = {"metadata.npy", "coordinates.npy"}


class CacheError(ValueError):
    """An invalid input, a damaged coordinate package, or a data mismatch."""


def _normal(value):
    if isinstance(value, (np.bool_, np.integer, np.floating, np.str_)):
        if isinstance(value, np.floating) and value.dtype.itemsize > 8:
            raise CacheError("参数不支持超过 64 位的浮点数。")
        return value.item()
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise CacheError("参数键必须是字符串。")
        return {key: _normal(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _normal(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_normal(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise CacheError("参数必须能表示为有限的 JSON 数值、字符串、列表或字典。")


def canonical_json(value):
    """Return deterministic UTF-8 bytes for parameter dictionaries and ID lists."""
    try:
        return json.dumps(_normal(value), ensure_ascii=False, sort_keys=True, allow_nan=False,
                          separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise CacheError("无法编码参数或标识符，请检查类型、非有限值及嵌套深度。") from exc


def _matrix(values):
    array = np.asarray(values)
    if array.ndim != 2 or min(array.shape) < 1 or array.dtype.kind not in "iuf":
        raise CacheError("输入或坐标应为非空二维数值矩阵。")
    array = np.ascontiguousarray(array, dtype="<f8")
    if not np.isfinite(array).all():
        raise CacheError("输入或坐标包含非有限值。")
    return array


def _ids(ids, count):
    if isinstance(ids, (str, bytes, set, frozenset, Mapping)):
        raise CacheError("请按拟合矩阵顺序提供行列标识符。")
    values = list(ids)
    if len(values) != count or any(not isinstance(v, (str, int, np.integer)) for v in values):
        raise CacheError("行列标识符应为字符串或整数，且数量须与拟合矩阵一致。")
    return values


def data_fingerprint(X, row_ids, feature_ids, layer, representation):
    """Hash all float64 input values and their ordered axes, independent of memory layout."""
    matrix = _matrix(X)
    identity = dict(shape=matrix.shape, layer=layer, representation=representation,
                    rows=_ids(row_ids, matrix.shape[0]), features=_ids(feature_ids, matrix.shape[1]))
    digest = sha256(b"SCMeTA2.input.v1\0")
    digest.update(canonical_json(identity))
    digest.update(memoryview(matrix).cast("B"))
    return digest.hexdigest()


def parameter_fingerprint(method, params):
    if not isinstance(method, str) or not method.strip() or not isinstance(params, Mapping):
        raise CacheError("请提供降维方法和完整参数字典。")
    return sha256(b"SCMeTA2.parameters.v1\0" + canonical_json([method, params])).hexdigest()


@lru_cache(maxsize=1)
def _source_environment():
    from scMM import __version__

    versions = {"python": platform.python_version(), "system": platform.system(),
                "machine": platform.machine(), "numpy": np.__version__, "scMM": __version__}
    for package in ("scipy", "scikit-learn", "umap-learn", "pynndescent", "numba", "llvmlite"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """Immutable snapshot. Dict access returns a copy and arrays view immutable bytes."""
    data_digest: str
    parameter_digest: str
    method: str
    _shape: tuple[int, int]
    _metadata: bytes = field(repr=False)
    _values: bytes = field(repr=False)

    @property
    def coordinates(self):
        return np.frombuffer(self._values, dtype="<f8").reshape(self._shape)

    @property
    def params(self):
        return json.loads(self._metadata)["params"]

    @property
    def environment(self):
        return json.loads(self._metadata)["environment"]

    @property
    def nbytes(self):
        return len(self._values) + len(self._metadata)


def _entry(data_digest, method, params, shape, values, environment):
    if not isinstance(data_digest, str) or not _DIGEST.fullmatch(data_digest):
        raise CacheError("输入数据摘要格式错误。")
    if not isinstance(environment, Mapping):
        raise CacheError("缺少来源环境信息。")
    parameter_digest = parameter_fingerprint(method, params)
    info = dict(format=_FORMAT, version=_VERSION, data_digest=data_digest,
                parameter_digest=parameter_digest, method=method, params=params,
                environment=environment, shape=shape)
    checksum = sha256(canonical_json(info))
    checksum.update(values)
    header = canonical_json(dict(info, checksum=checksum.hexdigest()))
    if len(header) > _MAX_META or len(values) > _MAX_COORD:
        raise CacheError("坐标包超过大小限制（坐标 64 MiB，元数据 1 MiB）。")
    return CacheEntry(data_digest, parameter_digest, method, shape, header, values)


def make_entry(data_digest, method, params, coordinates, environment=None):
    """Snapshot one completed embedding without retaining the input or the model."""
    if environment is not None and not isinstance(environment, Mapping):
        raise CacheError("来源环境必须是字典。")
    coords = _matrix(coordinates)
    if coords.nbytes > _MAX_COORD:
        raise CacheError("降维坐标超过 64 MiB，无法缓存。")
    env = {**_source_environment(), **(environment or {})}
    return _entry(data_digest, method, params, coords.shape, coords.tobytes(), env)


def save_cache(entry):
    """Serialize one entry to a deterministic, uncompressed NPZ byte string."""
    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for key, array in (("metadata.npy", np.frombuffer(entry._metadata, dtype="u1")),
                           ("coordinates.npy", entry.coordinates)):
            with archive.open(zipfile.ZipInfo(key), "w") as stream:
                np.lib.format.write_array(stream, array, version=(1, 0), allow_pickle=False)
    return output.getvalue()


def _package_bytes(payload):
    if hasattr(payload, "getbuffer"):
        payload = payload.getbuffer()
    elif hasattr(payload, "read"):
        payload = payload.read(MAX_PACKAGE_BYTES + 1)
    view = memoryview(payload)
    if not 22 <= view.nbytes <= MAX_PACKAGE_BYTES:
        raise CacheError("坐标包大小超出允许范围。")
    # Bound the directory before opening it. Our writer always emits two
    # members, without a comment, disk spanning, or a ZIP64 directory.
    magic, disk, start, local, total, size, offset, comment = struct.unpack("<4s4H2IH", view[-22:])
    if ((magic, disk, start, local, total, comment) != (b"PK\x05\x06", 0, 0, 2, 2, 0)
            or size > 1024 or offset + size + 22 != view.nbytes):
        raise CacheError("不是支持的降维 NPZ 坐标包。")
    return BytesIO(view)


def _read_array(archive, name, dtype, ndim, limit):
    member = archive.getinfo(name)
    if (member.compress_type != zipfile.ZIP_STORED or member.flag_bits & 1
            or member.file_size != member.compress_size or member.file_size > limit + 1024):
        raise CacheError("坐标包成员格式或大小不合法。")
    with archive.open(member) as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise CacheError("不支持的 NPY 版本。")
        shape, fortran, found = np.lib.format.read_array_header_1_0(stream, max_header_size=512)
        if (len(shape) != ndim or any(type(n) is not int or n <= 0 for n in shape)
                or fortran or found.str != dtype or found.hasobject):
            raise CacheError("坐标包数组类型、形状或排列错误。")
        size = math.prod(shape) * found.itemsize
        if size > limit or stream.tell() + size != member.file_size:
            raise CacheError("坐标包数组大小与声明不符。")
        # Never ask NumPy to allocate a shape from a file or deserialize objects.
        values = stream.read(size + 1)
        if len(values) != size:
            raise CacheError("坐标包数组不完整。")
        return shape, values


def load_cache(payload, expected_data_digest, *, expected_rows=None):
    """Validate a package against current fitting data, not local algorithm settings."""
    try:
        with zipfile.ZipFile(_package_bytes(payload)) as archive:
            if len(archive.infolist()) != 2 or set(archive.namelist()) != _MEMBERS:
                raise CacheError("坐标包成员不完整或不唯一。")
            _, raw = _read_array(archive, "metadata.npy", "|u1", 1, _MAX_META)
            info = json.loads(raw.decode("utf-8"))
            if info["format"] != _FORMAT or info["version"] != _VERSION:
                raise CacheError("不支持的降维坐标包版本。")
            if info["data_digest"] != expected_data_digest:
                raise CacheError("输入数据不匹配，请核对拟合矩阵、行列顺序、数据层和输入表示。")
            shape, values = _read_array(archive, "coordinates.npy", "<f8", 2, _MAX_COORD)
        if expected_rows is not None and shape[0] != expected_rows:
            raise CacheError("坐标行数与参与拟合的细胞数不符。")
        entry = _entry(expected_data_digest, info["method"], info["params"], shape,
                       values, info["environment"])
        # Reconstructing the canonical metadata checks the shape, all parameters,
        # digest fields, extra/duplicate keys and the exact coordinate bytes.
        if entry._metadata != raw or not np.isfinite(entry.coordinates).all():
            raise CacheError("坐标包内容校验失败，请重新导出。")
        return entry
    except CacheError:
        raise
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, RuntimeError,
            EOFError, OverflowError, struct.error, zipfile.BadZipFile) as exc:
        raise CacheError("坐标包无法读取或内容已损坏。") from exc


class EmbeddingCache:
    """Per-session LRU, bounded by both entry count and stored payload bytes."""

    def __init__(self, max_entries=4, max_bytes=64 * 1024**2):
        self.max_entries = operator.index(max_entries)
        self.max_bytes = operator.index(max_bytes)
        if self.max_entries < 0 or self.max_bytes < 0:
            raise CacheError("缓存上限不能为负数。")
        self._items = OrderedDict()

    def __len__(self):
        return len(self._items)

    @property
    def nbytes(self):
        return sum(entry.nbytes for entry in self._items.values())

    def get(self, data_digest, parameter_digest):
        key = (data_digest, parameter_digest)
        entry = self._items.get(key)
        if entry is not None:
            self._items.move_to_end(key)
        return entry

    def put(self, entry):
        if not self.max_entries or entry.nbytes > self.max_bytes:
            return False
        key = (entry.data_digest, entry.parameter_digest)
        self._items[key] = entry
        self._items.move_to_end(key)
        while len(self) > self.max_entries or self.nbytes > self.max_bytes:
            self._items.popitem(last=False)
        return True

    def clear(self):
        self._items.clear()
