/* Windows x64 ABI. Accumulate four features in parallel with float32
   rounding of squares before float64 promotion. */
.intel_syntax noprefix
.text
.globl step_avx2
step_avx2:
    mov r10, qword ptr [rsp+40]
    xor eax, eax
    .p2align 4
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
