"""Optional CUDA driver FP64 dot-product screen for tsne_neighbors."""
from __future__ import annotations

import ctypes as ct
import os

import numpy as np


def _ptx():
    # Eight queries per thread, one column per lane. Padded queries allow
    # vector loads at the right edge. Only true rows are copied to the host.
    body = """
.version 7.0
.target sm_70
.address_size 64
.visible .entry dots(
    .param .u64 X, .param .u64 O,
    .param .u32 N, .param .u32 Stride, .param .u32 D, .param .u32 First
) {
    .reg .u32 %r<12>;
    .reg .u64 %a<9>;
    .reg .pred %p;
    .reg .f64 %f<20>;
    ld.param.u64 %a0, [X];
    ld.param.u64 %a1, [O];
    ld.param.u32 %r0, [N];
    ld.param.u32 %r1, [Stride];
    ld.param.u32 %r2, [D];
    ld.param.u32 %r3, [First];
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r4, %r4, 128, %r5;
    setp.ge.u32 %p, %r4, %r0;
    @%p bra END;
    mov.u32 %r6, %ctaid.y;
    shl.b32 %r6, %r6, 3;
    add.u32 %r7, %r6, %r3;
    mul.wide.u32 %a2, %r7, 8;
    mul.wide.u32 %a3, %r4, 8;
    add.u64 %a2, %a2, %a0;
    add.u64 %a3, %a3, %a0;
    mul.wide.u32 %a4, %r1, 8;
    mul.wide.u32 %a5, %r0, 8;
    mad.lo.u32 %r8, %r6, %r0, %r4;
    mul.wide.u32 %a6, %r8, 8;
    add.u64 %a6, %a1, %a6;
"""
    body += "".join(f"mov.f64 %f{i}, 0d0000000000000000;\n" for i in range(8))
    body += "LOOP: ld.global.f64 %f8, [%a3];\n"
    for i in range(0, 8, 2):
        body += f"ld.global.v2.f64 {{%f{9+i},%f{10+i}}}, [%a2+{i*8}];\n"
    for i in range(8):
        body += f"fma.rn.f64 %f{i}, %f{9+i}, %f8, %f{i};\n"
    body += """
    add.u64 %a2, %a2, %a4;
    add.u64 %a3, %a3, %a4;
    sub.u32 %r2, %r2, 1;
    setp.ne.u32 %p, %r2, 0;
    @%p bra LOOP;
"""
    for i in range(8):
        body += f"st.global.f64 [%a6], %f{i}; add.u64 %a6, %a6, %a5;\n"
    return (body + "END: ret;\n}\n").encode("ascii")


def cuda_dots(x):
    """Yield row blocks using a private CUDA context on device 0."""
    if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("CUDA 近邻搜索仅支持 Windows x64。请手动选择 CPU。")
    try:
        driver = ct.WinDLL("nvcuda.dll", winmode=0x800)
    except OSError as exc:
        raise RuntimeError("找不到 NVIDIA CUDA 驱动，请检查显卡驱动或手动选择 CPU。") from exc

    def call(name, *args):
        try:
            status = getattr(driver, name)(*args)
        except AttributeError as exc:
            raise RuntimeError(f"当前 NVIDIA 驱动缺少 {name} 接口，请检查驱动或手动选择 CPU。") from exc
        if status:
            reason = {2: "可用显存不足", 100: "未检测到 NVIDIA 显卡", 101: "无法使用指定显卡",
                      209: "显卡架构不支持", 218: "驱动无法编译 PTX 指令",
                      222: "驱动不支持所需的 PTX 版本"}.get(status, "NVIDIA 驱动调用失败")
            raise RuntimeError(f"CUDA 近邻搜索失败，{reason}（{name}，错误码 {status}）。请手动选择 CPU。")

    n, d = x.shape
    stride = (n + 7) // 8 * 8
    rows = min(512, max(8, (96 << 20) // (64 * n) * 8), stride)
    padded = np.zeros((d, stride), dtype=np.float64)
    padded[:, :n] = x.T
    dev, ctx, module, kernel = ct.c_int(), ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    src, dst = ct.c_uint64(), ct.c_uint64()
    call("cuInit", 0)
    call("cuDeviceGet", ct.byref(dev), 0)
    major = ct.c_int()
    call("cuDeviceGetAttribute", ct.byref(major), 75, dev)  # COMPUTE_CAPABILITY_MAJOR
    if major.value < 7:
        raise RuntimeError("CUDA 近邻搜索要求计算能力至少为 7.0，请手动选择 CPU。")
    call("cuCtxCreate_v2", ct.byref(ctx), 0, dev)
    try:
        call("cuModuleLoadData", ct.byref(module), ct.c_char_p(_ptx()))
        call("cuModuleGetFunction", ct.byref(kernel), module, b"dots")
        call("cuMemAlloc_v2", ct.byref(src), ct.c_size_t(padded.nbytes))
        call("cuMemAlloc_v2", ct.byref(dst), ct.c_size_t(n * rows * 8))
        call("cuMemcpyHtoD_v2", src, ct.c_void_p(padded.ctypes.data), ct.c_size_t(padded.nbytes))
        del padded
        host = np.empty((rows, n), dtype=np.float64)
        for first in range(0, n, rows):
            count = min(n-first, rows)
            params = (src, dst, ct.c_uint(n), ct.c_uint(stride), ct.c_uint(d), ct.c_uint(first))
            args = (ct.c_void_p * len(params))(*(ct.addressof(v) for v in params))
            call("cuLaunchKernel", kernel, (n+127)//128, (count+7)//8, 1, 128, 1, 1, 0, None, args, None)
            call("cuMemcpyDtoH_v2", ct.c_void_p(host.ctypes.data), dst, ct.c_size_t(count * n * 8))
            yield first, host[:count]
    finally:
        call("cuCtxDestroy_v2", ctx)
