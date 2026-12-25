default rel

section .rodata
align 16
att_neg_inf: dd -1.0e30
att_exp_lo:  dd -88.0
att_log2e:   dd 1.44269504
att_ln2_hi:  dd 0.693359375
att_ln2_lo:  dd -2.12194440e-4
att_c6:      dd 1.38888889e-3
att_c5:      dd 8.33333377e-3
att_c4:      dd 4.16666679e-2
att_c3:      dd 1.66666672e-1
att_c2:      dd 0.5
att_one:     dd 1.0
att_i127:    dd 127

section .bss
alignb 64
att_args:     resq 6        ; [0]=Q, [8]=K, [16]=V, [24]=O, [32]=kv_len, [40]=hd
att_kv_buf:   resq 1        ; persistent packed [2, H, kv_pad, hd] float32 buffer
att_kv_cap:   resq 1        ; allocated bytes
att_k_pack:   resq 1        ; packed K [H, kv_pad, hd]
att_v_pack:   resq 1        ; packed V [H, kv_pad, hd]
att_kv_pad:   resd 1        ; (kv_len + 7) & ~7
att_q_tiles:  resd 1        ; ceil(seq / 3)
att_k_chunks: resd 1        ; ceil(kv_pad / 64)
att_active:   resd 1        ; 0=off, 1=flash_attn, 2=pack_kv

section .text

; Fast 8-wide FP32 exp(x) for x <= 0 (Cody-Waite + degree-6 Horner, <1 ULP).
; Input/Output: ymm0. Clobbers: ymm1, ymm2, ymm3.
%macro exp8_ps 0
 vbroadcastss ymm3, [att_exp_lo]
 vmaxps ymm0, ymm0, ymm3
 vbroadcastss ymm3, [att_log2e]
 vmulps ymm1, ymm0, ymm3
 vroundps ymm1, ymm1, 0
 vbroadcastss ymm2, [att_ln2_hi]
 vfnmadd231ps ymm0, ymm1, ymm2
 vbroadcastss ymm2, [att_ln2_lo]
 vfnmadd231ps ymm0, ymm1, ymm2
 vbroadcastss ymm2, [att_c6]
 vbroadcastss ymm3, [att_c5]
 vfmadd213ps ymm2, ymm0, ymm3
 vbroadcastss ymm3, [att_c4]
 vfmadd213ps ymm2, ymm0, ymm3
 vbroadcastss ymm3, [att_c3]
 vfmadd213ps ymm2, ymm0, ymm3
 vbroadcastss ymm3, [att_c2]
 vfmadd213ps ymm2, ymm0, ymm3
 vbroadcastss ymm3, [att_one]
 vfmadd213ps ymm2, ymm0, ymm3
 vfmadd213ps ymm2, ymm0, ymm3
 vcvtps2dq ymm1, ymm1
 vpbroadcastd ymm3, [att_i127]
 vpaddd ymm1, ymm1, ymm3
 vpslld ymm1, ymm1, 23
 vmulps ymm0, ymm2, ymm1
%endmacro

; Horizontal reduce 4 YMM dot-product accumulators (a,b,c,d) -> xmm(a) = [dot0,dot1,dot2,dot3]
%macro hsum4_ymm 4
 vhaddps %1, %1, %2
 vhaddps %3, %3, %4
 vhaddps %1, %1, %3
 vextractf128 xmm0, %1, 1
 vaddps %1, %1, ymm0
%endmacro

; attention(rdi=Q, rsi=K, rdx=V, rcx=O, r8d=kv_len, r9d=hd)
; Q,O: [seq, heads, hd], K,V: [kv_len, heads, hd]
global attention
attention:
 save
 cmp r9d, 512
 ja fatal
 mov [att_args], rdi
 mov [att_args+8], rsi
 mov [att_args+16], rdx
 mov [att_args+24], rcx
 mov [att_args+32], r8d
 mov [att_args+40], r9d

 ; Compute padded kv_len (multiple of 8) and ensure persistent head-major KV buffer
 mov eax, r8d
 add eax, 7
 and eax, -8
 mov [att_kv_pad], eax

 mov r12d, [heads]
 imul r12, rax              ; heads * kv_pad
 mov eax, r9d
 shl rax, 2                 ; hd_bytes
 imul r12, rax              ; bytes for one of K or V (always 32B aligned since kv_pad%8==0)
 lea r13, [r12*2]           ; total bytes for K_pack + V_pack
 cmp r13, [att_kv_cap]
 jbe .buf_ok
 cmp qword [att_kv_buf], 0
 je .alloc_kv
 mov rdi, [att_kv_buf]
 mov rsi, [att_kv_cap]
 call deallocate
.alloc_kv:
 mov rsi, r13
 call allocate
 mov [att_kv_buf], rax
 mov [att_kv_cap], r13
.buf_ok:
 mov rax, [att_kv_buf]
 mov [att_k_pack], rax
 add rax, r12
 mov [att_v_pack], rax

 ; Phase 1: Parallel transpose K,V [kv_len, H, hd] -> [H, kv_pad, hd] (64 keys/ticket)
 mov eax, [att_kv_pad]
 add eax, 63
 shr eax, 6
 mov [att_k_chunks], eax
 imul eax, [heads]
 mov [jobs], eax
 mov dword [att_active], 2
 call run_jobs

 ; Phase 2: Parallel Tiled FlashAttention-2 (Bq=3 queries x Bk=64 keys)
 mov eax, [seq]
 add eax, 2
 xor edx, edx
 mov ecx, 3
 div ecx
 mov [att_q_tiles], eax
 imul eax, [heads]
 mov [jobs], eax
 mov dword [att_active], 1
 call run_jobs
 mov dword [att_active], 0
 restore

; ============================================================================
; Worker entry (called from steal when att_active != 0)
; ============================================================================
att_worker:
 cmp dword [att_active], 2
 je att_pack_worker
 jmp att_flash_worker

; ----------------------------------------------------------------------------
; Phase 1 Worker: head-major KV packing (64 keys per ticket)
; ----------------------------------------------------------------------------
att_pack_worker:
 save
 mov r12d, [att_args+32]    ; kv_len
 mov r13d, [att_kv_pad]     ; kv_pad
 mov r14d, [att_args+40]
 shl r14, 2                 ; hd_bytes
 mov r15d, [heads]
 imul r15, r14              ; row_stride = heads * hd_bytes
.next:
 mov eax, 1
 lock xadd [ticket], eax
 cmp eax, [jobs]
 jae .done
 xor edx, edx
 div dword [att_k_chunks]   ; eax = h, edx = chunk
 shl edx, 6                 ; k0 = chunk * 64
 lea ebx, [edx + 64]
 cmp ebx, r13d
 cmova ebx, r13d            ; k1 = min(k0 + 64, kv_pad)

 ; dst offset = (h * kv_pad + k0) * hd_bytes
 mov rcx, rax
 imul rcx, r13
 add rcx, rdx
 imul rcx, r14
 mov rdi, [att_k_pack]
 add rdi, rcx               ; dst_k
 mov r8, [att_v_pack]
 add r8, rcx                ; dst_v

 ; src offset = (k0 * heads + h) * hd_bytes
 mov rcx, rdx
 mov ebp, [heads]
 imul rcx, rbp
 add rcx, rax
 imul rcx, r14
 mov rsi, [att_args+8]
 add rsi, rcx               ; src_k
 mov r9, [att_args+16]
 add r9, rcx                ; src_v

 vxorps ymm1, ymm1, ymm1
.kloop:
 cmp edx, ebx
 jae .next
 cmp edx, r12d
 jae .zero_row
 xor ecx, ecx
.copy:
 vmovups ymm0, [rsi + rcx]
 vmovups [rdi + rcx], ymm0
 vmovups ymm0, [r9 + rcx]
 vmovups [r8 + rcx], ymm0
 add ecx, 32
 cmp ecx, r14d
 jb .copy
 add rsi, r15
 add r9, r15
 jmp .kadv
.zero_row:
 xor ecx, ecx
.zloop:
 vmovups [rdi + rcx], ymm1
 vmovups [r8 + rcx], ymm1
 add ecx, 32
 cmp ecx, r14d
 jb .zloop
.kadv:
 add rdi, r14
 add r8, r14
 inc edx
 jmp .kloop
.done:
 restore

; ----------------------------------------------------------------------------
; Phase 2 Worker: Tiled FlashAttention-2 (Bq=3, Bk=64, 3Qx4K + 3Qx32D AVX2)
; Supports hd <= 512 (covers Wan DiT hd=64/128 and Wan2.1_VAE hd=384).
; Stack frame (32B aligned, rbp preserves pre-aligned rsp):
;   [rsp +     0 ..  6143]  q_tile[3][512] (scaled Q * inv_sqrt_d)
;   [rsp +  6144 .. 12287]  o_tile[3][512] (running output accumulator)
;   [rsp + 12288 .. 13055]  s_tile[3][64]  (scores / softmax weights)
;   [rsp + 13056 .. 13067]  m_old[3]
;   [rsp + 13072 .. 13083]  l_old[3]
;   [rsp + 13088 .. 13099]  alpha[3]
;   [rsp + 13104]           inv_sqrt_d (float)
;   [rsp + 13112]           hd_bytes (qword)
;   [rsp + 13120]           row_stride (qword)
;   [rsp + 13128]           kv_len (dword)
;   [rsp + 13132]           kv_pad (dword)
;   [rsp + 13136]           q_count (dword, 1..3)
;   [rsp + 13140]           k_base (dword)
;   [rsp + 13144]           bk_len (dword, 8..64 multiple of 8)
;   [rsp + 13152]           k_head_ptr (qword)
;   [rsp + 13160]           v_head_ptr (qword)
;   [rsp + 13168]           o_dst_ptr (qword)
; ----------------------------------------------------------------------------
%define ATT_Q1       2048
%define ATT_Q2       4096
%define ATT_O0       6144
%define ATT_O1       8192
%define ATT_O2      10240
%define ATT_S0      12288
%define ATT_S1      12544
%define ATT_S2      12800
%define ATT_MOLD    13056
%define ATT_LOLD    13072
%define ATT_ALPHA   13088
%define ATT_INVSD   13104
%define ATT_HDB     13112
%define ATT_RSTRIDE 13120
%define ATT_KVLEN   13128
%define ATT_KVPAD   13132
%define ATT_QCNT    13136
%define ATT_KBASE   13140
%define ATT_BKLEN   13144
%define ATT_KHPTR   13152
%define ATT_VHPTR   13160
%define ATT_ODST    13168
%define ATT_FRAME   13312

att_flash_worker:
 save
 mov rbp, rsp
 sub rsp, ATT_FRAME
 and rsp, -32

 ; Precompute invariants
 mov eax, [att_args+40]     ; hd
 vcvtsi2ss xmm0, xmm0, eax
 vsqrtss xmm0, xmm0, xmm0
 vmovss xmm1, [att_one]
 vdivss xmm1, xmm1, xmm0
 vmovss [rsp + ATT_INVSD], xmm1

 shl rax, 2
 mov [rsp + ATT_HDB], rax
 mov ecx, [heads]
 imul rcx, rax
 mov [rsp + ATT_RSTRIDE], rcx
 mov eax, [att_args+32]
 mov [rsp + ATT_KVLEN], eax
 mov eax, [att_kv_pad]
 mov [rsp + ATT_KVPAD], eax

.ticket_loop:
 mov eax, 1
 lock xadd [ticket], eax
 cmp eax, [jobs]
 jae .done

 ; Decode ticket: h = t / att_q_tiles, qt = t % att_q_tiles, q0 = qt * 3
 xor edx, edx
 div dword [att_q_tiles]    ; eax = h, edx = qt
 mov r12d, eax              ; h
 lea r13d, [edx + edx*2]    ; q0 = qt * 3
 mov eax, [seq]
 sub eax, r13d
 cmp eax, 3
 jbe .qcnt_ok
 mov eax, 3
.qcnt_ok:
 mov [rsp + ATT_QCNT], eax

 ; Compute base pointers for head h
 mov r14, [rsp + ATT_HDB]
 mov r15, [rsp + ATT_RSTRIDE]

 mov eax, [rsp + ATT_KVPAD]
 imul rax, r12              ; h * kv_pad
 imul rax, r14              ; h * kv_pad * hd_bytes
 mov rcx, [att_k_pack]
 add rcx, rax
 mov [rsp + ATT_KHPTR], rcx
 mov rcx, [att_v_pack]
 add rcx, rax
 mov [rsp + ATT_VHPTR], rcx

 ; Q/O base offset = (q0 * heads + h) * hd_bytes
 mov eax, [heads]
 imul rax, r13
 add rax, r12
 imul rax, r14
 mov rsi, [att_args]
 add rsi, rax               ; q_src0
 mov rdi, [att_args+24]
 add rdi, rax
 mov [rsp + ATT_ODST], rdi

 ; Load & prescale Q[0..2] into q_tile[0..2], and zero o_tile[0..2]
 vbroadcastss ymm15, [rsp + ATT_INVSD]
 vxorps ymm14, ymm14, ymm14
 mov ebx, [rsp + ATT_QCNT]
 xor r8d, r8d               ; qi = 0..2
.load_q:
 mov eax, r8d
 cmp eax, ebx
 jb .q_valid
 lea eax, [ebx - 1]         ; clamp tail dummy slot to last valid query
.q_valid:
 imul rax, r15
 lea rdx, [rsi + rax]       ; src Q row
 mov r9, r8
 shl r9, 11                 ; qi * 2048
 lea rdi, [rsp + r9]        ; q_tile[qi]
 lea r10, [rsp + ATT_O0 + r9] ; o_tile[qi]
 xor ecx, ecx
.q_copy:
 vmovups ymm0, [rdx + rcx]
 vmulps ymm0, ymm0, ymm15
 vmovaps [rdi + rcx], ymm0
 vmovaps [r10 + rcx], ymm14
 add ecx, 32
 cmp ecx, r14d
 jb .q_copy
 inc r8d
 cmp r8d, 3
 jb .load_q

 ; Initialize m_old[0..2] = -1e30, l_old[0..2] = 0
 vmovss xmm0, [att_neg_inf]
 vmovss [rsp + ATT_MOLD], xmm0
 vmovss [rsp + ATT_MOLD + 4], xmm0
 vmovss [rsp + ATT_MOLD + 8], xmm0
 vxorps xmm0, xmm0, xmm0
 vmovss [rsp + ATT_LOLD], xmm0
 vmovss [rsp + ATT_LOLD + 4], xmm0
 vmovss [rsp + ATT_LOLD + 8], xmm0

 ; ==========================================================================
 ; Outer K-tile loop (Bk = 64 keys per tile)
 ; ==========================================================================
 mov dword [rsp + ATT_KBASE], 0
.ktile_loop:
 mov eax, [rsp + ATT_KBASE]
 cmp eax, [rsp + ATT_KVPAD]
 jae .epilogue

 mov ecx, [rsp + ATT_KVPAD]
 sub ecx, eax
 cmp ecx, 64
 jbe .bk_ok
 mov ecx, 64
.bk_ok:
 mov [rsp + ATT_BKLEN], ecx

 ; K_tile_ptr = k_head_ptr + k_base * hd_bytes
 mov r14, [rsp + ATT_HDB]
 mov edx, eax
 imul rdx, r14
 mov r12, [rsp + ATT_KHPTR]
 add r12, rdx               ; r12 = K_tile base
 mov r13, [rsp + ATT_VHPTR]
 add r13, rdx               ; r13 = V_tile base

 ; --------------------------------------------------------------------------
 ; Step A: Compute S[3][bk_len] = Q_tile[3, hd] @ K_tile[bk_len, hd]^T (3Q x 4K)
 ; --------------------------------------------------------------------------
 xor ebx, ebx               ; kk = 0 .. bk_len-4 step 4
 mov r10, r12               ; cur_k = K_tile + kk * hd_bytes
.qk_loop:
 mov rsi, r10               ; k0
 lea rdi, [rsi + r14]       ; k1
 lea r8,  [rdi + r14]       ; k2
 lea r9,  [r8  + r14]       ; k3

 vxorps ymm4,  ymm4,  ymm4
 vxorps ymm5,  ymm5,  ymm5
 vxorps ymm6,  ymm6,  ymm6
 vxorps ymm7,  ymm7,  ymm7
 vxorps ymm8,  ymm8,  ymm8
 vxorps ymm9,  ymm9,  ymm9
 vxorps ymm10, ymm10, ymm10
 vxorps ymm11, ymm11, ymm11
 vxorps ymm12, ymm12, ymm12
 vxorps ymm13, ymm13, ymm13
 vxorps ymm14, ymm14, ymm14
 vxorps ymm15, ymm15, ymm15

 xor eax, eax
%macro qk_step 1
 vmovaps ymm0, [rsp + rax + %1]
 vmovaps ymm1, [rsp + ATT_Q1 + rax + %1]
 vmovaps ymm2, [rsp + ATT_Q2 + rax + %1]

 vmovups ymm3, [rsi + rax + %1]
 vfmadd231ps ymm4,  ymm0, ymm3
 vfmadd231ps ymm8,  ymm1, ymm3
 vfmadd231ps ymm12, ymm2, ymm3

 vmovups ymm3, [rdi + rax + %1]
 vfmadd231ps ymm5,  ymm0, ymm3
 vfmadd231ps ymm9,  ymm1, ymm3
 vfmadd231ps ymm13, ymm2, ymm3

 vmovups ymm3, [r8 + rax + %1]
 vfmadd231ps ymm6,  ymm0, ymm3
 vfmadd231ps ymm10, ymm1, ymm3
 vfmadd231ps ymm14, ymm2, ymm3

 vmovups ymm3, [r9 + rax + %1]
 vfmadd231ps ymm7,  ymm0, ymm3
 vfmadd231ps ymm11, ymm1, ymm3
 vfmadd231ps ymm15, ymm2, ymm3

%endmacro
 ; An odd count of 8-float vectors needs a single leading step.
 test r14d, 32
 jz .qk_d
 qk_step 0
 add eax, 32
 cmp eax, r14d
 je .reduce
align 16
.qk_d:
 qk_step 0
 qk_step 32
 add eax, 64
 cmp eax, r14d
 jb .qk_d
.reduce:
 ; Reduce 12 YMMs -> 3 x 4 floats in s_tile[0..2][kk..kk+3]
 hsum4_ymm ymm4,  ymm5,  ymm6,  ymm7
 vmovups [rsp + ATT_S0 + rbx*4], xmm4
 hsum4_ymm ymm8,  ymm9,  ymm10, ymm11
 vmovups [rsp + ATT_S1 + rbx*4], xmm8
 hsum4_ymm ymm12, ymm13, ymm14, ymm15
 vmovups [rsp + ATT_S2 + rbx*4], xmm12

 lea r10, [r9 + r14]        ; advance cur_k by 4 * hd_bytes
 add ebx, 4
 cmp ebx, [rsp + ATT_BKLEN]
 jb .qk_loop

 ; --------------------------------------------------------------------------
 ; Step B: Mask padded tail keys (only on final tile if kv_pad > kv_len)
 ; --------------------------------------------------------------------------
 mov eax, [rsp + ATT_KBASE]
 mov ecx, [rsp + ATT_BKLEN]
 add eax, ecx
 mov edx, [rsp + ATT_KVLEN]
 cmp eax, edx
 jbe .no_mask
 sub edx, [rsp + ATT_KBASE] ; first invalid key index in tile
 vmovss xmm0, [att_neg_inf]
.mask_loop:
 cmp edx, ecx
 jae .no_mask
 vmovss [rsp + ATT_S0 + rdx*4], xmm0
 vmovss [rsp + ATT_S1 + rdx*4], xmm0
 vmovss [rsp + ATT_S2 + rdx*4], xmm0
 inc edx
 jmp .mask_loop
.no_mask:

 ; --------------------------------------------------------------------------
 ; Step C: Vectorized online softmax (8-wide exp8_ps) for qi = 0, 1, 2
 ; --------------------------------------------------------------------------
 mov ecx, [rsp + ATT_BKLEN]
 xor r8d, r8d               ; qi = 0..2
.soft_q:
 mov r9, r8
 shl r9, 8                  ; qi * 256
 lea rsi, [rsp + ATT_S0 + r9] ; s_tile[qi]

 ; 1. Row max across 0..bk_len-1
 vmovaps ymm0, [rsi]
 mov eax, 8
.max_loop:
 cmp eax, ecx
 jae .max_reduce
 vmaxps ymm0, ymm0, [rsi + rax*4]
 add eax, 8
 jmp .max_loop
.max_reduce:
 vextractf128 xmm1, ymm0, 1
 vmaxps xmm0, xmm0, xmm1
 vpermilps xmm1, xmm0, 0x4E
 vmaxps xmm0, xmm0, xmm1
 vpermilps xmm1, xmm0, 0xB1
 vmaxss xmm0, xmm0, xmm1    ; xmm0 = m_tile

 ; 2. m_new = max(m_old[qi], m_tile); alpha = exp(m_old - m_new)
 vmovss xmm5, [rsp + ATT_MOLD + r8*4]
 vmaxss xmm6, xmm5, xmm0
 vmovss [rsp + ATT_MOLD + r8*4], xmm6
 ; Most tiles keep the running maximum. exp(0) is exactly one.
 vucomiss xmm5, xmm6
 vmovss xmm0, [att_one]
 je .alpha_ready
 vsubss xmm0, xmm5, xmm6
 vbroadcastss ymm0, xmm0
 exp8_ps
.alpha_ready:
 vmovss [rsp + ATT_ALPHA + r8*4], xmm0
 vmovaps xmm7, xmm0

 ; 3. P[k] = exp(S[k] - m_new) and l_tile = sum(P)
 vbroadcastss ymm14, xmm6
 vxorps ymm13, ymm13, ymm13
 xor eax, eax
.exp_loop:
 vmovaps ymm0, [rsi + rax*4]
 vsubps ymm0, ymm0, ymm14
 exp8_ps
 vmovaps [rsi + rax*4], ymm0
 vaddps ymm13, ymm13, ymm0
 add eax, 8
 cmp eax, ecx
 jb .exp_loop

 ; Horizontal sum ymm13 -> xmm13
 vextractf128 xmm1, ymm13, 1
 vaddps xmm13, xmm13, xmm1
 vhaddps xmm13, xmm13, xmm13
 vhaddps xmm13, xmm13, xmm13
 ; l_old[qi] = l_old[qi] * alpha[qi] + l_tile
 vmovss xmm2, [rsp + ATT_LOLD + r8*4]
 vfmadd213ss xmm2, xmm7, xmm13
 vmovss [rsp + ATT_LOLD + r8*4], xmm2

 inc r8d
 cmp r8d, 3
 jb .soft_q

 ; --------------------------------------------------------------------------
 ; Step D: Register-blocked O_tile = alpha * O_tile + P @ V_tile (3Q x 32D)
 ; --------------------------------------------------------------------------
 mov r14, [rsp + ATT_HDB]
 mov r15d, [rsp + ATT_BKLEN]
 xor eax, eax               ; d_off (bytes)
.pv_d32:
 lea edx, [eax + 128]
 cmp edx, r14d
 ja .pv_d8_chk

 ; Load and rescale O[0..2, d..d+31] into ymm4..ymm15
 vbroadcastss ymm0, [rsp + ATT_ALPHA]
 vmulps ymm4,  ymm0, [rsp + ATT_O0 + rax]
 vmulps ymm5,  ymm0, [rsp + ATT_O0 + rax + 32]
 vmulps ymm6,  ymm0, [rsp + ATT_O0 + rax + 64]
 vmulps ymm7,  ymm0, [rsp + ATT_O0 + rax + 96]

 vbroadcastss ymm1, [rsp + ATT_ALPHA + 4]
 vmulps ymm8,  ymm1, [rsp + ATT_O1 + rax]
 vmulps ymm9,  ymm1, [rsp + ATT_O1 + rax + 32]
 vmulps ymm10, ymm1, [rsp + ATT_O1 + rax + 64]
 vmulps ymm11, ymm1, [rsp + ATT_O1 + rax + 96]

 vbroadcastss ymm2, [rsp + ATT_ALPHA + 8]
 vmulps ymm12, ymm2, [rsp + ATT_O2 + rax]
 vmulps ymm13, ymm2, [rsp + ATT_O2 + rax + 32]
 vmulps ymm14, ymm2, [rsp + ATT_O2 + rax + 64]
 vmulps ymm15, ymm2, [rsp + ATT_O2 + rax + 96]

 lea rsi, [r13 + rax]       ; V_tile + d_off
 xor ecx, ecx               ; k = 0..bk_len-1
align 16
.pv_k32:
 ; The padded key count is a multiple of eight.
%rep 2
 vbroadcastss ymm0, [rsp + ATT_S0 + rcx*4]
 vbroadcastss ymm1, [rsp + ATT_S1 + rcx*4]
 vbroadcastss ymm2, [rsp + ATT_S2 + rcx*4]

 vmovups ymm3, [rsi]
 vfmadd231ps ymm4,  ymm0, ymm3
 vfmadd231ps ymm8,  ymm1, ymm3
 vfmadd231ps ymm12, ymm2, ymm3

 vmovups ymm3, [rsi + 32]
 vfmadd231ps ymm5,  ymm0, ymm3
 vfmadd231ps ymm9,  ymm1, ymm3
 vfmadd231ps ymm13, ymm2, ymm3

 vmovups ymm3, [rsi + 64]
 vfmadd231ps ymm6,  ymm0, ymm3
 vfmadd231ps ymm10, ymm1, ymm3
 vfmadd231ps ymm14, ymm2, ymm3

 vmovups ymm3, [rsi + 96]
 vfmadd231ps ymm7,  ymm0, ymm3
 vfmadd231ps ymm11, ymm1, ymm3
 vfmadd231ps ymm15, ymm2, ymm3

 add rsi, r14
 inc ecx
%endrep
 cmp ecx, r15d
 jb .pv_k32

 vmovaps [rsp + ATT_O0 + rax],      ymm4
 vmovaps [rsp + ATT_O0 + rax + 32], ymm5
 vmovaps [rsp + ATT_O0 + rax + 64], ymm6
 vmovaps [rsp + ATT_O0 + rax + 96], ymm7
 vmovaps [rsp + ATT_O1 + rax],      ymm8
 vmovaps [rsp + ATT_O1 + rax + 32], ymm9
 vmovaps [rsp + ATT_O1 + rax + 64], ymm10
 vmovaps [rsp + ATT_O1 + rax + 96], ymm11
 vmovaps [rsp + ATT_O2 + rax],      ymm12
 vmovaps [rsp + ATT_O2 + rax + 32], ymm13
 vmovaps [rsp + ATT_O2 + rax + 64], ymm14
 vmovaps [rsp + ATT_O2 + rax + 96], ymm15

 add eax, 128
 jmp .pv_d32

 ; Tail for hd_bytes not multiple of 128 (8 floats at a time)
.pv_d8_chk:
 cmp eax, r14d
 jae .ktile_next
 vbroadcastss ymm0, [rsp + ATT_ALPHA]
 vmulps ymm4, ymm0, [rsp + ATT_O0 + rax]
 vbroadcastss ymm1, [rsp + ATT_ALPHA + 4]
 vmulps ymm8, ymm1, [rsp + ATT_O1 + rax]
 vbroadcastss ymm2, [rsp + ATT_ALPHA + 8]
 vmulps ymm12, ymm2, [rsp + ATT_O2 + rax]
 lea rsi, [r13 + rax]
 xor ecx, ecx
.pv_k8:
 vbroadcastss ymm0, [rsp + ATT_S0 + rcx*4]
 vbroadcastss ymm1, [rsp + ATT_S1 + rcx*4]
 vbroadcastss ymm2, [rsp + ATT_S2 + rcx*4]
 vmovups ymm3, [rsi]
 vfmadd231ps ymm4,  ymm0, ymm3
 vfmadd231ps ymm8,  ymm1, ymm3
 vfmadd231ps ymm12, ymm2, ymm3
 add rsi, r14
 inc ecx
 cmp ecx, r15d
 jb .pv_k8
 vmovaps [rsp + ATT_O0 + rax], ymm4
 vmovaps [rsp + ATT_O1 + rax], ymm8
 vmovaps [rsp + ATT_O2 + rax], ymm12
 add eax, 32
 jmp .pv_d8_chk

.ktile_next:
 add dword [rsp + ATT_KBASE], 64
 jmp .ktile_loop

 ; ==========================================================================
 ; Epilogue: Normalize O_tile[0..q_count-1] by 1/l_old and write to O
 ; ==========================================================================
.epilogue:
 mov r14, [rsp + ATT_HDB]
 mov r15, [rsp + ATT_RSTRIDE]
 mov rdi, [rsp + ATT_ODST]
 mov ebx, [rsp + ATT_QCNT]
 vmovss xmm5, [att_one]
 xor r8d, r8d
.store_q:
 vdivss xmm0, xmm5, [rsp + ATT_LOLD + r8*4]
 vbroadcastss ymm0, xmm0
 mov r9, r8
 shl r9, 11                 ; qi * 2048
 lea rsi, [rsp + ATT_O0 + r9]
 xor ecx, ecx
.store_d:
 vmulps ymm1, ymm0, [rsi + rcx]
 vmovups [rdi + rcx], ymm1
 add ecx, 32
 cmp ecx, r14d
 jb .store_d
 add rdi, r15
 inc r8d
 cmp r8d, ebx
 jb .store_q
 jmp .ticket_loop

.done:
 mov rsp, rbp
 restore
