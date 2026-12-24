"""Session-local embedding pipeline. Never use a stored obsm name as a cache key."""
from __future__ import annotations
from hashlib import sha256
import json
import time
import weakref
from dataclasses import dataclass
import numpy as np

from .embedding_cache import (EmbeddingCache, data_fingerprint, parameter_fingerprint,
                              canonical_json, make_entry, load_cache)
from .embedding_worker import Worker


@dataclass
class Result:
    entry: object
    info: dict
    seconds: float


def _input(engine, use_rep):
    data = engine.adata
    rows = engine._cell_index()
    if use_rep is None:
        X = engine._get_X()
        col_ids = data.var_names.take(engine._feature_index_array()).tolist()
    else:
        if use_rep not in data.obsm:
            raise ValueError("所选输入表示已不存在。")
        X = engine._get_rep(use_rep)
        col_ids = [str(i) for i in range(X.shape[1])]
    if len(rows) < 2 or not X.shape[1]:
        raise ValueError("降维至少需要两个有效细胞和一个特征。")
    layer = str(data.uns.get("active_layer","X"))
    identity = data_fingerprint(X, data.obs_names.take(rows), col_ids, layer, use_rep)
    return X, identity


def _saved_result(engine, key, method, config, identity):
    """Accept an existing V12 fit only for identical active inputs and scientific settings."""
    data = engine.adata
    raw = data.uns.get(f"{key}_reproducibility")
    if key not in data.obsm or not isinstance(raw, str):
        return None
    try:
        meta = json.loads(raw)
        if (meta["method"] != method or meta["data_digest"] != identity
                or meta["params"]["protocol"] != config["protocol"]):
            return None
        saved = meta["params"]
        if parameter_fingerprint(method,saved) != meta["parameter_digest"]:
            raise ValueError("invalid parameters")
        # Execution hardware is irrelevant when using already verified coordinates.
        skip = {"implementation","neighbors","profile"}
        if any(config.get(k) != saved.get(k) for k in (config.keys() | saved.keys()) - skip):
            return None
        mask = engine._cell_mask()
        full = np.asarray(data.obsm[key], dtype="<f8")
        if full.shape != (len(mask), config["n_components"]) or not np.isnan(full[~mask]).all():
            raise ValueError("invalid saved layout")
        values = full[mask]
        if sha256(values.tobytes()).hexdigest() != meta["coordinate_digest"]:
            raise ValueError("invalid coordinates")
        return make_entry(identity,method,saved,values,environment=meta["environment"])
    except (ValueError,TypeError,KeyError,AttributeError,RecursionError,OverflowError) as exc:
        raise ValueError("已有坐标或复现记录已变动。为保留原结果，请换一个写入键重新计算。") from exc


class ReductionSession:
    def __init__(self, data):
        self.data = weakref.ref(data)
        self.cache = EmbeddingCache()
        self.worker = None
        self.last = None

    def _worker(self, profile):
        if self.worker is None or self.worker.profile != profile:
            if self.worker is not None:
                self.worker.close()
            self.worker = Worker(profile)
        return self.worker

    def close(self):
        if self.worker is not None:
            self.worker.close()
        self.cache.clear()
        self.last = None

    def run(self, method, *, use_rep=None, n_components=2, random_state=42, scale=True,
            store_key=None, params=None, mode="ordered", threads=16, gpu=False, reuse=True,
            payload=None, umap_profile="SkylakeX", respect_saved=False, progress=lambda *_:None):
        from scMM.plot.engine import PlotEngine
        data = self.data()
        if data is None:
            raise ValueError("请重新选择数据。")
        if method not in ("umap","tsne","lle","isomap") or mode not in ("ordered","legacy","replay"):
            raise ValueError("不支持此降维方法或运行方式。")
        started = time.perf_counter()
        engine = PlotEngine.from_adata(data, copy=False)
        key = store_key or f"X_{method}"
        if use_rep == key:
            raise ValueError("请把结果保存到与输入表示不同的键，避免覆盖用于重放的输入。")
        progress(.05,"核对输入矩阵、筛选和顺序")
        X, identity = _input(engine,use_rep)
        info = {}
        reference = None
        if mode == "replay" and payload is None:
            raise ValueError("请先选择坐标包。")
        if mode == "replay":
            entry = load_cache(payload,identity,expected_rows=len(X))
            if entry.method != method:
                raise ValueError(f"坐标包和当前降维方法不匹配，请选择 {entry.method}。")
            if entry.params.get("n_components") != entry.coordinates.shape[1]:
                raise ValueError("坐标维数与保存的参数不匹配。")
            info = dict(kernel="replay")
        else:
            options = dict(params or {})
            options.update(random_state=int(random_state),n_components=int(n_components),scale=bool(scale))
            if method == "umap":
                # V11's dedicated UMAP path consumes its representation without StandardScaler.
                options["scale"] = False
                options["n_neighbors"] = min(options.get("n_neighbors",30),max(2,len(X)-1))
            else:
                options["n_components"] = min(int(n_components), X.shape[1], len(X)-1)
            if method == "tsne":
                if mode == "ordered" and options["n_components"] != 2:
                    raise ValueError("原生 t-SNE 需要二维输出、至少三个有效细胞和两个输入特征。")
                options["perplexity"] = max(1.,min(float(options.get("perplexity",30)),len(X)-1.))
            profile = umap_profile if method == "umap" else "Haswell"
            if profile not in ("SkylakeX","Haswell"):
                raise ValueError("UMAP 数值配置不受支持。")
            if method == "umap":
                threads = 1
            config = dict(**options, implementation=mode, protocol="V12.1", source=use_rep or "X",
                          profile=profile if mode == "ordered" else "local",
                          neighbors="cuda" if gpu else "cpu")
            if respect_saved and reuse and payload is None:
                previous = _saved_result(engine,key,method,config,identity)
                if previous is not None:
                    result = Result(previous,dict(kernel="saved"),time.perf_counter()-started)
                    self.last = (key,result)
                    return result
            if payload is not None:
                reference = load_cache(payload, identity, expected_rows=len(X))
                # Only UI settings are executed. Treat the uploaded metadata as data.
                if reference.method != method:
                    raise ValueError("核对坐标包的降维方法不匹配。")
                ignored = {"profile", "implementation", "protocol", "neighbors"}
                saved = reference.params
                different = [k for k in sorted((config.keys() | saved.keys()) - ignored)
                             if k not in config or k not in saved or config[k] != saved[k]]
                if different:
                    raise ValueError("请先将这些参数调至坐标包保存的值：" + "、".join(different)[:300])
                reuse = False
            pid = parameter_fingerprint(method,config)
            entry = self.cache.get(identity,pid) if reuse else None
            if entry is not None:
                info = dict(kernel="cache")
            else:
                if mode == "ordered":
                    progress(.14,"准备固定数值环境")
                    Y,info = self._worker(profile).fit(X,method,options,identity,int(threads),gpu,
                                                     progress,reuse=reuse)
                else:
                    progress(.14,"使用原版算法")
                    if method in ("lle","isomap"):
                        from .manifold_safe import memory_estimate, _check_memory
                        needed = memory_estimate(len(X),method,n_features=X.shape[1],**options)
                        if method == "isomap":
                            needed += 16*len(X)**2
                        _check_memory(needed, method)
                    # Fit on an isolated active matrix. Never publish an unfinished fit.
                    from anndata import AnnData
                    fit = PlotEngine(AnnData(X=X),copy=False)
                    Y = fit.reduce_dimension(method,use_rep=None,store_key="X_fit",
                                                n_components=n_components,scale=scale,
                                                random_state=random_state,**(params or {}))
                    info = dict(kernel="legacy")
                if Y.shape != (len(X),options["n_components"]):
                    raise ValueError("拟合输出的形状和请求的细胞或维数不匹配。")
                entry = make_entry(identity,method,config,Y,
                                   environment=dict(kernel=info["kernel"],
                                                    threads=threads if mode=="ordered" else "library",
                                                    **info.get("runtime",{})))
                if reference is not None:
                    a, b = entry.coordinates, reference.coordinates
                    if a.shape != b.shape:
                        raise ValueError("核对未通过，坐标形状不一致。未覆盖原结果。")
                    changed = int(np.count_nonzero(np.any(a != b, axis=1)))
                    if changed:
                        worst = np.max(np.abs(a-b))
                        raise ValueError(f"复算核对未通过，{changed:,} 个细胞的坐标有差异，"
                                         f"最大绝对偏差为 {worst:.8g}。未覆盖原结果，可选择重放坐标包。")
                    info.update(verified=True, max_abs=0., reference_digest=reference.parameter_digest)
        progress(.96,"核对结果并保存坐标")
        # Check for changes made in the GUI while this job was running.
        if _input(engine,use_rep)[1] != identity:
            raise ValueError("降维期间输入发生变化，请按当前数据重新运行。")
        engine._store_embedding(key,entry.coordinates)
        data.uns[f"{key}_params"] = {k:v for k,v in entry.params.items()
                                    if type(v) in (str,bool,int,float)}
        data.uns[f"{key}_reproducibility"] = canonical_json(dict(
            data_digest=entry.data_digest,parameter_digest=entry.parameter_digest,
            method=method,params=entry.params,environment=entry.environment,
            operation=info["kernel"],verified=info.get("verified",False),
            coordinate_digest=sha256(entry.coordinates.tobytes()).hexdigest())).decode("utf-8")
        if mode != "replay" and reuse and info["kernel"] != "cache":
            self.cache.put(entry)
        result = Result(entry,info,time.perf_counter()-started)
        self.last = (key,result)
        return result

