; Windows x64 ABI. Four independent features per YMM register.
; RCX incoming float[], RDX outgoing float[], R8 sum[], R9 sumsq[].
; Argument 5 is a positive multiple of 4. No FMA, no horizontal reduction.
; The square rounds as float32 before promotion, matching residual * residual.
option casemap:none
.code
PUBLIC step_avx2
step_avx2 PROC
    mov r10, qword ptr [rsp+40]
    xor eax, eax
    align 16
roll:
    vmovups xmm0, xmmword ptr [rcx+rax*4]
    vmovups xmm1, xmmword ptr [rdx+rax*4]
    vmulps xmm2, xmm0, xmm0
    vmulps xmm3, xmm1, xmm1
    vcvtps2pd ymm0, xmm0
    vcvtps2pd ymm1, xmm1
    vcvtps2pd ymm2, xmm2
    vcvtps2pd ymm3, xmm3
    vsubpd ymm0, ymm0, ymm1
    vsubpd ymm2, ymm2, ymm3
    vaddpd ymm0, ymm0, ymmword ptr [r8+rax*8]
    vaddpd ymm2, ymm2, ymmword ptr [r9+rax*8]
    vmovupd ymmword ptr [r8+rax*8], ymm0
    vmovupd ymmword ptr [r9+rax*8], ymm2
    add rax, 4
    cmp rax, r10
    jb roll
    vzeroupper
    ret
step_avx2 ENDP
END
