"""Isolated, versioned numeric environment. No global changes in the RAW reader or GUI."""
from __future__ import annotations

import contextlib
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from time import perf_counter

import numpy as np


def process_env(profile="Haswell"):
    from numpy._core._multiarray_umath import __cpu_features__ as cpu
    if not (cpu.get("AVX2") and cpu.get("FMA3")):
        raise RuntimeError("固定指令集模式需要 AVX2 和 FMA3。可导入坐标包或选择原版算法。")
    if profile not in ("Haswell","SkylakeX"):
        raise ValueError("未知的矩阵库指令集。")
    if profile == "SkylakeX" and not all(cpu.get("AVX512"+s) for s in ("F","DQ","CD","BW","VL")):
        raise RuntimeError("此 UMAP 数值配置需要 AVX-512。请使用坐标重放，或明确选择其他配置重新拟合。")
    env = os.environ.copy()
    cache = Path(env.get("LOCALAPPDATA") or tempfile.gettempdir()) / "SCMeTA2/cache/v12-haswell"
    cache.mkdir(parents=True, exist_ok=True)
    env.update(PYTHONPATH=str(Path(__file__).resolve().parents[2]), PYTHONHASHSEED="0", PYTHONUTF8="1",
               OPENBLAS_CORETYPE=profile, NUMBA_CPU_NAME="haswell", NUMBA_CACHE_DIR=str(cache),
               NUMBA_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", NPY_DISABLE_CPU_FEATURES="AVX512F", PYTHONNOUSERSITE="1")
    env.pop("NUMBA_CPU_FEATURES", None)
    return env


class Worker:
    """One local subprocess per active session. Cache modules and one kNN, never a full dataset."""
    def __init__(self,profile="Haswell"):
        self.profile = profile
        self._process = None
        self._timer = None
        self._lock = threading.Lock()
        self._warming = None
        self._warm_handle = None

    def _start(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._process is None or self._process.poll() is not None:
            self._process = subprocess.Popen(
                [sys.executable, "-u", "-m", "scMM.analysis.embedding_worker"],
                cwd=Path(__file__).resolve().parents[2], env=process_env(self.profile),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return self._process

    def close(self):
        with self._lock:
            if self._timer:
                self._timer.cancel()
                self._timer = None
            self._stop()

    def _stop(self):
        p, self._process = self._process, None
        if p:
            p.stdin.close()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait()
            p.stdout.close()

    def _expire(self):
        with self._lock:
            if self._timer is threading.current_thread():
                self._stop()
                self._timer = None

    def _request(self, command, progress):
        with self._lock:
            p = self._start()
            try:
                p.stdin.write(json.dumps(command, ensure_ascii=True, allow_nan=False)+"\n")
                p.stdin.flush()
                while True:
                    line = p.stdout.readline()
                    if not line:
                        raise RuntimeError("降维子进程意外结束，请检查内存及环境。")
                    reply = json.loads(line)
                    if "progress" in reply:
                        progress(*reply["progress"])
                    elif "error" in reply:
                        raise ValueError(reply["error"])
                    else:
                        return reply
            except (OSError, RuntimeError, json.JSONDecodeError):
                self._stop()
                raise
            finally:
                self._timer = threading.Timer(300., self._expire)
                self._timer.daemon = True
                self._timer.start()

    def preheat(self):
        if self._warming is not None and self._warming.is_alive():
            return
        if self._warm_handle is self._process and self._process and self._process.poll() is None:
            return
        def load():
            try:
                self._request(dict(method="warm"), lambda *_:None)
                self._warm_handle = self._process
            except Exception:
                # An explicit fit will report errors to the UI.
                self._warm_handle = None
        self._warming = threading.Thread(target=load, daemon=True, name="UMAP-preload")
        self._warming.start()

    def fit(self, X, method, options, digest, threads, gpu, progress, reuse=True):
        with tempfile.TemporaryDirectory(prefix="scmm-fit-") as temp:
            src = Path(temp)/"input.npy"
            dst = Path(temp)/"coordinates.npy"
            np.save(src, X, allow_pickle=False)
            info = self._request(dict(method=method, path=temp, options=options, digest=digest,
                                      threads=threads, gpu=gpu, reuse=reuse), progress)
            return np.load(dst,allow_pickle=False),info


class Computation:
    def __init__(self):
        self.graph = self.key = None

    def fit(self, request, progress):
        method = request["method"]
        if method == "warm":
            import umap  # noqa: F401
            return {"ready": True}
        path = Path(request["path"])
        stamp = perf_counter()
        X = np.load(path/"input.npy", mmap_mode="r", allow_pickle=False)
        opt = request["options"].copy()
        scale = opt.pop("scale")
        threads = int(request["threads"])
        if not 1 <= threads <= 64:
            raise ValueError("计算线程数超出范围。")
        if scale:
            from sklearn.preprocessing import StandardScaler
            X = StandardScaler().fit_transform(X)
        from threadpoolctl import threadpool_info
        # Never silently accept a different numerical backend on another computer.
        import scipy.linalg
        expected = os.getenv("OPENBLAS_CORETYPE")
        paths = [p.get("architecture") for p in threadpool_info() if p["user_api"] == "blas"]
        if not paths or any(s != expected for s in paths):
            raise RuntimeError(f"矩阵库实际指令集 {paths} 与请求的 {expected} 不同，请重放已保存坐标。")
        shared = {"umap":["_umap_native.dll"], "tsne":["_tsne_ordered.dll","_tsne_neighbors.dll"]}
        binaries = {}
        for name in shared.get(method,[]):
            binary = Path(__file__).with_name(name)
            if binary.is_file():
                binaries[name] = sha256(binary.read_bytes()).hexdigest()
        runtime = dict(blas=[dict(core=p.get("architecture"),version=p.get("version"),
                                  threads=p["num_threads"]) for p in threadpool_info()
                             if p["user_api"]=="blas"], numba_cpu=os.getenv("NUMBA_CPU_NAME"),
                       native_sha256=binaries)
        timings = {"blas":expected,"runtime":runtime}
        if method == "umap":
            from scMM.analysis.umap_native import run_native_umap
            progress(.23, "UMAP · 加载依赖与编译缓存")
            import umap
            progress(.34, "UMAP · 构建近邻图和优化布局")
            Y = run_native_umap(X, **opt)
            kernel = "umap-cpp-ordered"
        elif method == "tsne":
            from scMM.analysis.tsne_ordered import run_ordered_tsne
            from scMM.analysis.tsne_neighbors import exact_neighbors
            backend = "cuda" if request["gpu"] else "cpu"
            def graph(matrix,k):
                key = (request["digest"],bool(scale),backend,k)
                t = perf_counter()
                if request["reuse"] and self.key == key and self.graph is not None:
                    G = self.graph.copy()
                    timings["knn_hit"] = True
                else:
                    progress(.24, "t-SNE · 构建精确近邻图 " + backend.upper())
                    G = exact_neighbors(matrix,k,backend=backend,threads=threads)
                    timings["knn_hit"] = False
                    if request["reuse"] and G.data.nbytes+G.indices.nbytes+G.indptr.nbytes <= 64*1024**2:
                        self.graph, self.key = G.copy(), key
                timings["neighbors_s"] = perf_counter()-t
                progress(.32, "t-SNE · 按固定顺序合并多核计算结果")
                return G
            Y = run_ordered_tsne(X, threads=threads, neighbor_graph=graph, progress=progress, **opt)
            kernel = "tsne-cpp-ordered-" + backend
        elif method in ("isomap","lle"):
            from scMM.analysis.manifold_safe import run_manifold
            progress(.25, "核查可用内存与邻居数")
            Y = run_manifold(X,method,threads=threads,**opt)
            kernel = "bounded-" + method
        else:
            raise ValueError("不支持的降维方法。")
        np.save(path/"coordinates.npy", Y, allow_pickle=False)
        return dict(kernel=kernel, compute_s=perf_counter()-stamp, **timings)


def _serve():
    channel = sys.stdout
    def send(**reply):
        channel.write(json.dumps(reply,ensure_ascii=True)+"\n")
        channel.flush()
    worker = Computation()
    with contextlib.redirect_stdout(sys.stderr):
        for line in sys.stdin:
            try:
                reply = worker.fit(json.loads(line), lambda a,b: send(progress=[a,b]))
                send(**reply)
            except Exception as exc:
                send(error=f"{type(exc).__name__} · {exc}")


if __name__ == "__main__":
    _serve()

