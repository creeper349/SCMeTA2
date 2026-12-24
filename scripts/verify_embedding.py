"""Refit a V12 ordered UMAP or t-SNE on CPU. Input files remain read-only."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def _options(entry, use_rep):
    """Only pass known V12 UI options to the worker. Never execute package metadata."""
    p = entry.params
    common = {"source", "profile", "implementation", "protocol", "neighbors", "n_components",
              "metric", "random_state", "scale"}
    if (entry.coordinates.shape[1] != 2 or type(p.get("n_components")) is not int
            or p["n_components"] != 2 or p.get("metric", "euclidean") != "euclidean"
            or p.get("implementation") != "ordered" or p.get("protocol") != "V12.1"
            or p.get("source") != (use_rep or "X") or type(p.get("scale")) is not bool):
        raise ValueError("需要与当前输入表示匹配的 V12.1 二维欧氏距离原生坐标包。")

    def number(key, lo, hi, integer=False):
        value = p.get(key)
        types = (int,) if integer else (int, float)
        if type(value) not in types or not lo <= value <= hi or not math.isfinite(value):
            raise ValueError(f"参数 {key} 必须在 {lo} 至 {hi} 范围内。")

    number("random_state", 0, 2**31 - 1, integer=True)
    n = len(entry.coordinates)
    if entry.method == "umap":
        allowed = {"metric", "n_neighbors", "min_dist"}
        if p["scale"] or p.get("profile") not in ("Haswell", "SkylakeX") or p.get("neighbors") != "cpu":
            raise ValueError("不支持此 UMAP 数值配置。")
        number("n_neighbors", 2, min(n - 1, 512), integer=True)
        if "min_dist" in p:
            number("min_dist", 0., 1.)
    elif entry.method == "tsne":
        allowed = {"metric", "perplexity", "early_exaggeration", "learning_rate", "init", "max_iter"}
        if (p.get("profile") != "Haswell" or p.get("neighbors") not in ("cpu", "cuda")
                or p.get("init", "pca") not in ("pca", "random")):
            raise ValueError("不支持此 t-SNE 数值配置。")
        number("perplexity", 1., min(n - 1, 500.))
        if "early_exaggeration" in p:
            number("early_exaggeration", 1., 100.)
        if "learning_rate" in p and p["learning_rate"] != "auto":
            number("learning_rate", 1., 10000.)
        if "max_iter" in p:
            number("max_iter", 250, 10000, integer=True)
    else:
        raise ValueError("仅支持 UMAP 或 t-SNE 坐标包。")
    if p.keys() - common - allowed:
        raise ValueError("坐标包含未支持的参数。")
    return dict(random_state=p["random_state"], scale=p["scale"], umap_profile=p["profile"],
                params={key: p[key] for key in allowed if key in p})


def verify(args):
    import numpy as np

    # Resolve the copy shipped beside scripts/ even when launched from another directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scMM.analysis.embedding_cache import MAX_PACKAGE_BYTES, load_cache, save_cache
    from scMM.analysis.reduction import ReductionSession, _input, _saved_result
    from scMM.file.data import CyESIData
    from scMM.plot.engine import PlotEngine

    data = CyESIData.read(args.h5ad)
    engine = PlotEngine.from_adata(data, copy=False)
    layer, use_rep = args.layer, args.use_rep
    if args.key:
        raw = data.uns.get(f"{args.key}_reproducibility")
        if not isinstance(raw, str) or len(raw) > 1024**2 or args.key not in data.obsm:
            raise ValueError("该 obsm 键不存在或缺少 V12 复现记录。")
        record = json.loads(raw)
        layer = layer or data.uns.get(f"{args.key}_source_layer")
        source = record["params"]["source"]
        if use_rep is None and source != "X":
            use_rep = source
    if layer and layer != data.uns.get("active_layer", "X"):
        data.set_active_layer(layer)
    x, identity = _input(engine, use_rep)
    rows = len(x)
    del x
    if args.key:
        saved = _saved_result(engine, args.key, record["method"], record["params"], identity)
        if saved is None:
            raise ValueError("H5AD 中的输入与原拟合记录不一致，请检查筛选、数据层和输入表示。")
    if args.package is None:
        entry = saved
        payload = save_cache(entry)  # In memory only, never written to the H5AD directory.
    else:
        with args.package.open("rb") as fp:
            payload = fp.read(MAX_PACKAGE_BYTES + 1)
        entry = load_cache(payload, identity, expected_rows=rows)
        if args.key and (saved.parameter_digest != entry.parameter_digest
                         or not np.array_equal(saved.coordinates, entry.coordinates)):
            raise ValueError("指定的 H5AD 嵌入与坐标包的参数或坐标不一致。")
    options = _options(entry, use_rep)

    print(f"输入和参数通过校验，开始从头复算 {entry.method.upper()}（CPU，无缓存）。",
          file=sys.stderr, flush=True)
    session = ReductionSession(data)
    try:
        result = session.run(entry.method, use_rep=use_rep, mode="ordered", n_components=2,
                             store_key="__verify_only__" if use_rep != "__verify_only__" else "__verify_result__", threads=args.threads, gpu=False,
                             reuse=False, payload=payload, **options)
    finally:
        session.close()

    actual = result.entry.coordinates
    if (not result.info.get("verified") or result.info.get("knn_hit")
            or result.info.get("kernel") in ("cache", "replay")
            or not np.array_equal(actual, entry.coordinates)):
        raise ValueError("未能完成逐值一致的独立复算。")
    return dict(verified=True, method=entry.method, kernel=result.info["kernel"],
                profile=entry.params["profile"], rows=len(actual), values=actual.size,
                max_abs=0., byte_equal=actual.tobytes() == entry.coordinates.tobytes(),
                input_sha256=identity, reference_parameter_sha256=entry.parameter_digest,
                coordinate_sha256=sha256(actual.tobytes()).hexdigest(), seconds=round(result.seconds, 4))


def main():
    parser = argparse.ArgumentParser(description="只读 H5AD，可选配 V12 坐标包，用 CPU 重新拟合并逐值核对。"
                                     "支持二维欧氏 UMAP 和 t-SNE，成功退出码为 0。")
    parser.add_argument("h5ad", type=Path, help="原始 H5AD，须保留相同的细胞和特征筛选")
    parser.add_argument("package", nargs="?", type=Path, help="可选的 V12.1 原生坐标包 NPZ")
    parser.add_argument("--layer", help="指定数据层，默认使用所选键的来源层或 H5AD 当前层")
    parser.add_argument("--use-rep", help="指定拟合输入的 obsm 键，默认沿用复现记录或使用当前 X")
    parser.add_argument("--key", help="H5AD 中保存的 obsm 键，如 X_umap。未提供 NPZ 时必填")
    parser.add_argument("--threads", type=int, default=8, help="t-SNE 线程上限，1 到 32，默认 8")
    args = parser.parse_args()
    if not args.key and args.package is None:
        parser.error("请使用 --key X_umap 指定已保存的结果，或提供坐标包 NPZ。")
    if not 1 <= args.threads <= 32:
        parser.error("线程数必须在 1 到 32 之间。")
    try:
        print(json.dumps(verify(args), ensure_ascii=False))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError, MemoryError, OverflowError) as exc:
        print(f"核验失败，{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

