"""Keep execution details separate from scientific parameters."""
import os
from functools import partial

from .analysis.reduction import ReductionSession


def _session(st, data):
    current = st.session_state.get("_embedding_session")
    if current is None or current.data() is not data:
        if current is not None:
            current.close()
        current = ReductionSession(data)
        st.session_state["_embedding_session"] = current
    return current


def _strategy(method, dims, params):
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as cpu
    except ImportError:
        cpu = {}
    native = os.name == "nt" and cpu.get("AVX2") and cpu.get("FMA3")
    if method in ("umap","tsne"):
        native = native and dims == 2 and params.get("metric","euclidean") == "euclidean"
    has512 = all(cpu.get("AVX512"+s) for s in ("F","DQ","CD","BW","VL"))
    # A shared analysis can pin AVX2 even on an AVX-512 workstation.
    preferred = os.getenv("SCMETA_UMAP_PROFILE","").strip().lower()
    profile = "Haswell" if preferred == "avx2" or (not has512 and not preferred) else "SkylakeX"
    return "ordered" if native else "legacy", profile


def reduction_controls(st, data, terminal, method, use_rep, components, scale, seed,
                       store_key, params, execute):
    session = _session(st,data)
    mode, profile = _strategy(method,components,params)
    if (method == "umap" and mode == "ordered" and store_key not in data.obsm
            and os.environ.get("SCMETA_UMAP_PREHEAT","1") != "0"):
        session._worker(profile).preheat()
    if use_rep == store_key:
        st.warning("输入和输出不能同名，请更换写入键。")
    if st.button("运行降维",type="primary",disabled=use_rep == store_key,key="start_nonlinear"):
        run = partial(session.run,method,use_rep=use_rep,n_components=components,random_state=seed,
                      scale=scale,store_key=store_key,params=params,mode=mode,
                      threads=min(16,os.cpu_count() or 1),umap_profile=profile,
                      gpu=method=="tsne" and mode=="ordered" and os.getenv("SCMETA_TSNE_CUDA")=="1",
                      respect_saved=True)
        result = execute(st,terminal,method.upper()+" 降维",lambda progress:run(progress=progress),
                         "embedding")
        if result is not None:
            st.session_state["_new_embedding"] = store_key
            st.rerun()
    if session.last and session.last[0]==store_key and session.last[1].entry.method==method:
        key, result = session.last
        reused = result.info["kernel"] in ("cache","saved")
        action = "已复用" if reused else "已完成"
        st.success(f"{action}　{key}　·　{len(result.entry.coordinates):,} 个细胞　·　{result.seconds:.2f} 秒")
        if (not reused and method=="umap" and result.info.get("blas")=="Haswell"
                and not os.environ.get("SCMETA_UMAP_PROFILE")):
            st.caption("本机采用通用配置，新计算的布局可能与其他电脑不同。保存并共享这份 H5AD 可保留相同坐标。")

