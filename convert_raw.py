"""SCMeTA2 V12 local RAW conversion and Windows preflight."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parent
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.update(SCMETA_PIPELINE="full", SCMETA_DENOISE="asm")
threads = int(os.environ.get("SCMETA_NATIVE_THREADS", "16"))
os.environ["SCMETA_NATIVE_THREADS"] = str(min(max(1,threads),16,os.cpu_count() or 1))

def check():
    import scMM, pyopenms
    if not Path(scMM.__file__).resolve().is_relative_to(ROOT):
        raise RuntimeError("Unexpected scMM installation. Open the launchers in this package.")
    if sys.version_info[:2] != (3,11) or sys.maxsize <= 2**32:
        raise RuntimeError("Python 3.11 x64 is required.")
    print("SCMeTA2 V12   /   Python",sys.version.split()[0],"  /  pyOpenMS",pyopenms.__version__)
    if pyopenms.__version__!="3.5.0":
        raise RuntimeError("Run 01_Setup.cmd to install pyOpenMS 3.5.0.")
    from scMM.file import _native_match, _shared_raw, _resample
    from scMM.util import _denoise_fast
    if not (_native_match._kernel() and _resample._lib and _denoise_fast._lib):
        raise RuntimeError("V12 native modules are missing. Extract the full Windows x64 package.")
    try:
        if not hasattr(_shared_raw.bindings()[2], "ReadLite"):
            raise RuntimeError("V12 ReadLite is missing. Extract the complete archive.")
    except Exception as e:
        raise RuntimeError("Thermo RAW reader unavailable. Run 01_Setup.cmd and review the RAW license. "+str(e)) from e
    print("Thermo RawFileReader / V12 DLL OK.   Reader threads:",os.environ["SCMETA_NATIVE_THREADS"],
          "  AVX2:",bool(_denoise_fast._lib.has_avx2()),flush=True)

def pick():
    task=subprocess.run(["powershell.exe","-NoLogo","-NoProfile","-STA","-ExecutionPolicy",
                         "Bypass","-File",str(ROOT/"choose_raw.ps1")],
                        stdout=subprocess.PIPE,check=True)
    if not task.stdout.strip():
        return None
    return json.loads(task.stdout.decode("utf-8-sig"))

def run(files,mz,dest):
    import logging
    if len(files) >= 4 and int(os.environ["SCMETA_NATIVE_THREADS"]) >= 4:
        from scMM.file._reader_pool import pool, process_limit
        if process_limit() > 1:
            pool.warmup(int(os.environ["SCMETA_NATIVE_THREADS"]) // 2)
    check()
    from scMM.file.acquisition import read_acquisition_settings
    from scMM.processing_graph import workflow_template
    from scMM.workflows import ProcessingConfig, run_processing
    paths=[Path(x).expanduser().resolve() for x in files]
    if not paths or any(p.suffix.lower()!=".raw" or not p.is_file() for p in paths):
        raise ValueError("请选择有效的 Thermo RAW 文件。")
    if len({p.name.casefold() for p in paths})!=len(paths):
        raise ValueError("不同文件夹里有同名 RAW 文件。请分批处理或更改文件名。")
    if not math.isfinite(mz) or mz<=0:
        raise ValueError("参考离子 m/z 应为正数。")
    dest=Path(dest).expanduser().resolve()
    if dest.suffix.lower()!=".h5ad" or dest.exists():
        raise ValueError("请使用尚不存在的 .h5ad 文件名。原文件将保留。")
    dest.parent.mkdir(exist_ok=True,parents=True)
    seen=set()
    def progress(f,msg):
        if msg.startswith("[workflow:"):
            node=msg.split(":",1)[1].split("]")[0]
            if node not in seen:
                print(msg.split("]",1)[-1].split(":")[0].strip(),flush=True)
                seen.add(node)
    class Status(logging.Handler):
        detail=None
        def emit(self, record):
            if hasattr(record,"batch_timings"):
                self.detail=record.batch_timings
    status=Status()
    log=logging.getLogger("scMM.file._batch_pipeline")
    log.setLevel(logging.INFO)
    log.addHandler(status)
    log.propagate=False
    source=str(paths[0]) if len(paths)==1 else [str(p) for p in paths]
    print(f"正在处理 {len(paths)} 个文件，参考离子 m/z {mz}",flush=True)
    t=perf_counter()
    acq=read_acquisition_settings(source)
    fails=[x for x in acq["files"] if x.get("error")]
    if fails or len(acq["files"])!=len(paths) or not all(k in acq for k in ("mz_min","mz_max","resolution")):
        raise ValueError("无法读取完整的采集设置，请在完整界面中检查文件和参数。"+str(fails[:1]))
    if not acq["mz_min"] <= mz <= acq["mz_max"]:
        raise ValueError("参考离子超出采集范围，请检查 m/z。")
    graph=workflow_template("cells")
    for node in graph["nodes"]:
        if node["kind"]=="quantify":
            node.setdefault("parameters",{})["create_qc"]=False
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix="scmeta-work-") as staging:
        tmp=Path(staging)/dest.name
        cfg=ProcessingConfig(input_path=source,output_path=str(tmp),reference_mz=[mz],
            parallel_workers=1,frame_metadata=("rt",),create_qc=False,
            **{k:acq[k] for k in ("mz_min","mz_max","resolution")})
        data,_,_=run_processing(cfg,workflow=graph,progress_callback=progress)
        # On Windows rename fails if a destination appeared while processing.
        tmp.rename(dest)
    runtime=perf_counter()-t
    fast=sum(bool(r.get("native_pipeline") and r.get("inline_reference")) for r in (status.detail or []))
    print(f"完成，用时 {runtime:.2f} 秒。V12 加速文件 {fast}/{len(paths)}。")
    lite=sum(bool(r.get("lightweight")) for r in (status.detail or []))
    pids={r["reader_pid"] for r in (status.detail or []) if r.get("isolated")}
    print(f"轻量读取 {lite}/{len(paths)}，独立读取进程 {len(pids)}。")
    print(f"候选事件 {data.n_obs}，通过参考判定 {int(data.cell_keep_mask().sum())}，特征 {data.n_vars}。")
    print("已保存",dest)
    print("文件保留所有候选事件。通过参考判定的行满足 cell_keep_reference_snr = 1。")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--mz",type=float)
    parser.add_argument("--out")
    parser.add_argument("files",nargs="*")
    args=parser.parse_args()
    if args.check:
        import streamlit
        check()
        return
    if args.files:
        if not args.out or args.mz is None:
            parser.error("Supply --mz and --out with RAW files.")
        run(args.files,args.mz,args.out)
    else:
        config=pick()
        if config:
            def sort_key(path):
                return [int(v) if v.isdigit() else v.casefold() for v in re.split(r"(\d+)",path)]
            run(sorted(config["files"],key=sort_key),float(config["mz"]),config["output"])

if __name__=="__main__":
    try:
        main()
    except Exception as error:
        print("处理未完成。",error,file=sys.stderr)
        sys.exit(1)

