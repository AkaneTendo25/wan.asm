default rel
section .rodata
align 16
quant_order: dd 0,4,1,5,2,6,3,7
abs_mask: dd 0x7fffffff
f32_127: dd 127.0
i32_128: dd 128

section .bss
alignb 64
src: resq 1
weights: resq 1
dst: resq 1
i8_buf: resq 1
i8_cap: resq 1
i8_a: resq 1
i8_scale: resq 1
rows: resd 1
cols: resd 1
depth: resd 1
panels: resd 1
jobs: resd 1
mode: resd 1
i8_kpad: resd 1
i8_vnni: resd 1
i8_probed: resd 1

section .text
%macro vpdpbusd_vex 3
 db 0xC4, (0x42 | ((((%1)>>3)^1)<<7) | ((((%3)>>3)^1)<<5)), (0x05 | (((~(%2))&15)<<3)), 0x50, (0xC0 | (((%1)&7)<<3) | ((%3)&7))
%endmacro

; (A, W, C, M, N, K)
; W: raw FP32 [N,K] (gemm32), packed FP16 [ceil(N/16),even(K),16] (gemm_avx2),
;    or packed INT8 [ceil(N/16),ceil(K/4),16,4] + w_scale[N_pad] + w_zp[N_pad] (gemm_i8)
global gemm32,gemm_avx2,gemm_i8
gemm32:
 save
 ; Transpose raw FP32 weights to the same panel order, retaining precision.
 mov r12,rdi
 mov r13,rsi
 mov r14,rdx
 mov ebp,ecx
 mov ebx,r8d
 mov [rsp],r9d
 lea esi,[r8+15]
 and esi,-16
 imul rsi,r9
 jo fatal
 imul rsi,4
 jo fatal
 mov r15,rsi
 call allocate
 mov rdi,rax
 lea rsi,[rax+r15]
 mov rdx,r15
 call arena_take
 mov r15,rax
 mov r9d,[rsp]
 xor ecx,ecx
.pack:
 mov eax,ecx
 and eax,-16
 imul rax,r9
 mov edx,ecx
 and edx,15
 add rax,rdx
 lea rdi,[r15+rax*4]
 mov edx,r9d
.k:
 mov eax,[r13]
 mov [rdi],eax
 add r13,4
 add rdi,64
 dec edx
 jnz .k
 inc ecx
 cmp ecx,ebx
 jb .pack
 mov rdi,r12
 mov rsi,r15
 mov rdx,r14
 mov ecx,ebp
 mov r8d,ebx
 mov dword [mode],1
 call dispatch
 mov rdi,r15
 lea esi,[rbx+15]
 and esi,-16
 mov eax,[rsp]
 imul rsi,rax
 shl rsi,2
 call deallocate
 restore

; Single producer. Each ticket owns a 48x16 rectangle.
gemm_avx2:
 mov dword [mode],0
dispatch:
 save
 mov [src],rdi
 mov [weights],rsi
 mov [dst],rdx
 mov [rows],ecx
 mov [cols],r8d
 mov [depth],r9d
 add r8d,15
 shr r8d,4
 mov [panels],r8d
 lea eax,[rcx+47]
 xor edx,edx
 mov ecx,48
 div ecx
 imul eax,r8d
 mov [jobs],eax
 call run_jobs
 restore

; Dynamic per-row UINT8 activation quantization + per-channel INT8 weight GEMM (AVX-VNNI / exact AVX2 fallback).
probe_vnni:
 push rbx
 cmp dword [i8_probed],0
 jne .probed
 mov dword [i8_probed],1
 xor eax,eax
 cpuid
 cmp eax,7
 jb .probed
 mov eax,7
 mov ecx,1
 cpuid
 bt eax,4
 setc al
 movzx eax,al
 mov [i8_vnni],eax
.probed:
 pop rbx
 ret

gemm_i8:
 save
 mov [src],rdi
 mov [weights],rsi
 mov [dst],rdx
 mov [rows],ecx
 mov [cols],r8d
 mov [depth],r9d
 call probe_vnni
 mov eax,[depth]
 add eax,3
 and eax,-4
 mov [i8_kpad],eax
 mov r12d,[rows]
 imul r12,rax
 add r12,63
 and r12,-64             ; a_bytes (64B aligned)
 mov eax,[rows]
 shl rax,2
 lea rsi,[r12+rax+64]
 cmp rsi,[i8_cap]
 jbe .buf_ok
 mov r13,rsi
 cmp qword [i8_buf],0
 je .alloc
 mov rdi,[i8_buf]
 mov rsi,[i8_cap]
 call deallocate
.alloc:
 mov rsi,r13
 call allocate
 mov [i8_buf],rax
 mov [i8_cap],r13
.buf_ok:
 mov rax,[i8_buf]
 mov [i8_a],rax
 add rax,r12
 mov [i8_scale],rax
 cmp dword [nh_fused],0
 jne .multiply
 ; Phase 1: parallel per-row dynamic UINT8 quantization (16 rows/ticket).
 mov dword [mode],2
 mov eax,[rows]
 add eax,15
 shr eax,4
 mov [jobs],eax
 call run_jobs
.multiply:
 ; Phase 2: K-blocked 96x16 INT8 GEMM with fused scale/zp epilogue.
 mov dword [mode],3
 mov eax,[cols]
 add eax,15
 shr eax,4
 mov [panels],eax
 mov r8d,eax
 mov eax,[rows]
 add eax,95
 xor edx,edx
 mov ecx,96
 div ecx
 imul eax,r8d
 mov [jobs],eax
 call run_jobs
 restore

steal:
 cmp dword [q4_active],0
 jne q4_worker
 cmp qword [row_task],0
 jne row_worker
 cmp qword [wg_action],0
 jne wg_worker
 cmp dword [nh_fused],0
 jne nh_gemm_worker
 cmp qword [nh_task],0
 jne nh_worker
 cmp dword [act_active],0
 jne act_worker
 cmp dword [att_active],0
 jne att_worker
 mov eax,[mode]
 cmp eax,2
 je quant_worker
 cmp eax,3
 je i8_worker
 save
.next:
 mov eax,1
 lock xadd [ticket],eax
 cmp eax,[jobs]
 jae .end
 xor edx,edx
 div dword [panels]
 call fp_tile
 jmp .next
.end:
 restore

; eax = 48-row block number, edx = 16-column panel
fp_tile:
 save
 sub rsp,3200
 imul ebp,eax,48
 mov [rsp+3136],rbp       ; row0
 mov eax,[rows]
 sub eax,ebp
 cmp eax,48
 jbe .m_ok
 mov eax,48
.m_ok:
 mov [rsp+3144],rax       ; m_rem (1..48)
 mov [rsp+3176],rdx       ; panel
 mov r14d,[depth]
 lea rax,[r14+1]
 and rax,-2
 shl rax,5                ; even(K) * 32 bytes (FP16)
 cmp dword [mode],0
 je .bstride
 mov rax,r14
 shl rax,6                ; K * 64 bytes (FP32)
.bstride:
 imul rax,rdx
 add rax,[weights]
 mov [rsp+3160],rax       ; b_base
 shl edx,4
 mov eax,[cols]
 sub eax,edx
 cmp eax,16
 jbe .n_ok
 mov eax,16
.n_ok:
 mov [rsp+3152],rax       ; n_rem (1..16)
 ; Zero C_tile[m_rem, 16] at [rsp+64]
 vxorps ymm0,ymm0,ymm0
 lea rdi,[rsp+64]
 mov rcx,[rsp+3144]
.zero_c:
 vmovups [rdi],ymm0
 vmovups [rdi+32],ymm0
 add rdi,64
 dec rcx
 jnz .zero_c
 ; Outer K-block loop: Kc = 256 floats (8 KB FP16 B-panel stays hot in L1d).
 mov qword [rsp+3168],0   ; k0 = 0
.kblock:
 mov rax,[rsp+3168]
 mov ecx,[depth]
 cmp rax,rcx
 jae .epilogue
 sub rcx,rax
 cmp rcx,256
 jbe .klen_ok
 mov rcx,256
.klen_ok:
 shl rcx,2                ; k_len_bytes
 mov [rsp+3184],rcx
 mov qword [rsp+3192],0   ; r = 0
.rtile:
 mov r15,[rsp+3192]
 mov rbx,[rsp+3144]
 cmp r15,rbx
 jae .knext
 sub rbx,r15              ; rows remaining in this sub-tile
 mov r14d,[depth]
 shl r14,2                ; row_stride_bytes = K * 4
 mov rax,[rsp+3136]
 add rax,r15              ; row0 + r
 imul rax,r14
 mov rcx,[rsp+3168]
 lea rax,[rax+rcx*4]
 add rax,[src]
 mov r8,rax
 lea r9,[r8+r14]
 lea r10,[r9+r14]
 lea r11,[r10+r14]
 lea rdx,[r11+r14]
 lea rax,[rdx+r14]
 cmp rbx,6
 cmovb rax,r8
 cmp rbx,5
 cmovb rdx,r8
 cmp rbx,4
 cmovb r11,r8
 cmp rbx,3
 cmovb r10,r8
 cmp rbx,2
 cmovb r9,r8
 ; Load C_tile[r..r+5]
 mov rsi,r15
 shl rsi,6
 lea rdi,[rsp+64+rsi]
%assign j 0
%rep 12
 vmovups ymm%+j,[rdi+j*32]
%assign j j+1
%endrep
 ; B pointer for this k0
 mov rsi,[rsp+3168]
 cmp dword [mode],0
 je .b_fp16
 shl rsi,6
 jmp .b_ptr
.b_fp16:
 shl rsi,5
.b_ptr:
 add rsi,[rsp+3160]
 mov rbx,[rsp+3184]       ; k_len_bytes
 xor ecx,ecx
%macro product 1
%%inner:
%if %1 = 32
 vcvtph2ps ymm12,[rsi]
 vcvtph2ps ymm13,[rsi+16]
%else
 vmovups ymm12,[rsi]
 vmovups ymm13,[rsi+32]
%endif
 vbroadcastss ymm14,[r8+rcx]
 vfmadd231ps ymm0,ymm12,ymm14
 vfmadd231ps ymm1,ymm13,ymm14
 vbroadcastss ymm14,[r9+rcx]
 vfmadd231ps ymm2,ymm12,ymm14
 vfmadd231ps ymm3,ymm13,ymm14
 vbroadcastss ymm14,[r10+rcx]
 vfmadd231ps ymm4,ymm12,ymm14
 vfmadd231ps ymm5,ymm13,ymm14
 vbroadcastss ymm14,[r11+rcx]
 vfmadd231ps ymm6,ymm12,ymm14
 vfmadd231ps ymm7,ymm13,ymm14
 vbroadcastss ymm14,[rdx+rcx]
 vfmadd231ps ymm8,ymm12,ymm14
 vfmadd231ps ymm9,ymm13,ymm14
 vbroadcastss ymm14,[rax+rcx]
 vfmadd231ps ymm10,ymm12,ymm14
 vfmadd231ps ymm11,ymm13,ymm14
 add rsi,%1
 add rcx,4
 cmp rcx,rbx
 jb %%inner
%endmacro
 cmp dword [mode],0
 jne .full
 product 32
 jmp .save_c
.full:
 product 64
.save_c:
%assign j 0
%rep 12
 vmovups [rdi+j*32],ymm%+j
%assign j j+1
%endrep
 add qword [rsp+3192],6
 jmp .rtile
.knext:
 add qword [rsp+3168],256
 jmp .kblock
.epilogue:
 mov rax,[rsp+3136]       ; row0
 mov r15d,[cols]
 imul rax,r15
 mov rdx,[rsp+3176]       ; panel
 shl rdx,4
 add rax,rdx
 mov r12,[dst]
 lea r12,[r12+rax*4]
 shl r15,2                ; dst row stride bytes
 mov rbx,[rsp+3152]       ; n_rem
 mov rbp,[rsp+3144]       ; m_rem
 lea rsi,[rsp+64]
 cmp rbx,16
 jne .edge_row
.full_row:
 vmovups ymm0,[rsi]
 vmovups ymm1,[rsi+32]
 vmovups [r12],ymm0
 vmovups [r12+32],ymm1
 add rsi,64
 add r12,r15
 dec rbp
 jnz .full_row
 jmp .end
.edge_row:
 mov rdi,r12
 mov rcx,rbx
 mov rax,rsi
 rep movsd
 lea rsi,[rax+64]
 add r12,r15
 dec rbp
 jnz .edge_row
 .end:
 add rsp,3200
 restore

; Parallel dynamic per-row UINT8 activation quantization (16 rows per ticket).
quant_worker:
 save
.next:
 mov eax,1
 lock xadd [ticket],eax
 cmp eax,[jobs]
 jae .end
 shl eax,4                ; r0 = ticket * 16
 mov ebp,[rows]
 sub ebp,eax
 cmp ebp,16
 jbe .cnt_ok
 mov ebp,16
.cnt_ok:
 call quant_rows
 jmp .next
.end:
 restore

; eax = first row, ebp = row count
quant_rows:
 save
 vbroadcastss ymm5,[abs_mask]
 vbroadcastss ymm6,[f32_127]
 vpbroadcastd ymm7,[i32_128]
 vmovdqu ymm12,[quant_order]
 mov r12d,eax
 mov r13d,[depth]         ; K
 mov r14d,[i8_kpad]       ; K_pad
.row:
 mov rax,r12
 imul rax,r13
 shl rax,2
 add rax,[src]
 mov rsi,rax              ; src_row
 mov rax,r12
 imul rax,r14
 add rax,[i8_a]
 mov rdi,rax              ; dst_row
 ; Pass 1: find amax = max(|src_row[0..K-1]|)
 vxorps ymm0,ymm0,ymm0
 xor ecx,ecx
 mov edx,r13d
 and edx,-8
 mov eax,edx
 and eax,-32
 jz .short
 vxorps ymm8,ymm8,ymm8
 vxorps ymm9,ymm9,ymm9
 vxorps ymm10,ymm10,ymm10
.max32:
%assign j 0
%rep 4
 vandps ymm1,ymm5,[rsi+rcx*4+j*32]
%if j = 0
 vmaxps ymm0,ymm0,ymm1
%else
%assign t 7+j
 vmaxps ymm%+t,ymm%+t,ymm1
%endif
%assign j j+1
%endrep
 add ecx,32
 cmp ecx,eax
 jb .max32
 vmaxps ymm0,ymm0,ymm8
 vmaxps ymm9,ymm9,ymm10
 vmaxps ymm0,ymm0,ymm9
.short:
 cmp ecx,edx
 jae .max_tail
.max_vec:
 vandps ymm1,ymm5,[rsi+rcx*4]
 vmaxps ymm0,ymm0,ymm1
 add ecx,8
 cmp ecx,edx
 jb .max_vec
.max_tail:
 vextractf128 xmm1,ymm0,1
 vmaxps xmm0,xmm0,xmm1
 vpermilps xmm1,xmm0,0x4E
 vmaxps xmm0,xmm0,xmm1
 vpermilps xmm1,xmm0,0xB1
 vmaxss xmm0,xmm0,xmm1
 cmp ecx,r13d
 jae .max_done
.max_sc:
 vmovss xmm1,[rsi+rcx*4]
 vandps xmm1,xmm1,xmm5
 vmaxss xmm0,xmm0,xmm1
 inc ecx
 cmp ecx,r13d
 jb .max_sc
.max_done:
 ; scale = amax / 127.0, inv = (amax > 0) ? 127.0 / amax : 0.0
 vdivss xmm1,xmm0,xmm6
 mov rax,[i8_scale]
 vmovss [rax+r12*4],xmm1
 vxorps xmm2,xmm2,xmm2
 vucomiss xmm0,xmm2
 jbe .zero_inv
 vdivss xmm2,xmm6,xmm0
.zero_inv:
 vbroadcastss ymm2,xmm2
 ; Pass 2: quantize to uint8 (round(x * inv) + 128)
 xor ecx,ecx
 mov eax,edx
 and eax,-32
 jz .q_short
.q32:
%assign j 8
%rep 4
 vmulps ymm%+j,ymm2,[rsi+rcx*4+(j-8)*32]
 vcvtps2dq ymm%+j,ymm%+j
 vpaddd ymm%+j,ymm%+j,ymm7
%assign j j+1
%endrep
 vpackusdw ymm8,ymm8,ymm9
 vpackusdw ymm10,ymm10,ymm11
 vpackuswb ymm8,ymm8,ymm10
 vpermd ymm8,ymm12,ymm8
 vmovdqu [rdi+rcx],ymm8
 add ecx,32
 cmp ecx,eax
 jb .q32
.q_short:
 cmp ecx,edx
 jae .q_tail
.q_vec:
 vmulps ymm0,ymm2,[rsi+rcx*4]
 vcvtps2dq ymm0,ymm0
 vpaddd ymm0,ymm0,ymm7
 vextracti128 xmm1,ymm0,1
 vpackusdw xmm0,xmm0,xmm1
 vpackuswb xmm0,xmm0,xmm0
 vmovq [rdi+rcx],xmm0
 add ecx,8
 cmp ecx,edx
 jb .q_vec
.q_tail:
 cmp ecx,r13d
 jae .q_pad
.q_sc:
 vmulss xmm0,xmm2,[rsi+rcx*4]
 vcvtss2si eax,xmm0
 add eax,128
 mov [rdi+rcx],al
 inc ecx
 cmp ecx,r13d
 jb .q_sc
.q_pad:
 cmp ecx,r14d
 jae .row_next
.pad_loop:
 mov byte [rdi+rcx],128
 inc ecx
 cmp ecx,r14d
 jb .pad_loop
.row_next:
 inc r12d
 dec ebp
 jnz .row
 restore

; K-blocked 96x16 INT8 GEMM worker (AVX-VNNI vpdpbusd + exact AVX2 fallback).
i8_worker:
 save
.next:
 mov eax,1
 lock xadd [ticket],eax
 cmp eax,[jobs]
 jae .end
 xor edx,edx
 div dword [panels]
 imul eax,96
 mov ecx,96
 call int_rows
 jmp .next
.end:
 restore

; NHWC entry: eax = 48-row block number, edx = 16-column panel
int_tile:
 imul eax,48
 mov ecx,48
int_rows:
 save
 sub rsp,6272
 mov ebp,eax
 mov [rsp+6208],rbp       ; row0
 mov eax,[rows]
 sub eax,ebp
 cmp eax,ecx
 jbe .m_ok
 mov eax,ecx
.m_ok:
 mov [rsp+6216],rax       ; m_rem (1..96)
 mov [rsp+6248],rdx       ; panel
 ; Weight offsets: b_base = weights + panel * K_pad * 16
 mov r14d,[i8_kpad]
 mov rax,r14
 shl rax,4
 imul rax,rdx
 add rax,[weights]
 mov [rsp+6232],rax       ; b_base
 ; w_scale_ptr = weights + N_pad * K_pad + panel * 64
 ; w_zp_ptr    = w_scale_ptr + N_pad * 4
 mov eax,[panels]
 shl rax,4                ; N_pad
 mov rcx,rax
 imul rcx,r14             ; N_pad * K_pad
 shl rdx,6                ; panel * 64
 add rcx,rdx
 add rcx,[weights]
 mov [rsp+6256],rcx       ; w_scale_ptr
 shl rax,2                ; N_pad * 4
 add rcx,rax              ; w_zp_ptr
 ; Initialize C_tile[m_rem, 16] at [rsp+64] with w_zp[0..15]
 vmovdqu ymm0,[rcx]
 vmovdqu ymm1,[rcx+32]
 lea rdi,[rsp+64]
 mov rcx,[rsp+6216]
.init_c:
 vmovdqu [rdi],ymm0
 vmovdqu [rdi+32],ymm1
 add rdi,64
 dec rcx
 jnz .init_c
 ; n_rem = min(16, cols - panel * 16)
 mov rdx,[rsp+6248]
 shl rdx,4
 mov eax,[cols]
 sub eax,edx
 cmp eax,16
 jbe .n_ok
 mov eax,16
.n_ok:
 mov [rsp+6224],rax       ; n_rem
 ; Outer K-block loop: Kc = 768 bytes (INT8 B-panel stays hot in L1d).
 mov qword [rsp+6240],0   ; k0 = 0
.kblock:
 mov rax,[rsp+6240]
 mov ecx,[i8_kpad]
 cmp rax,rcx
 jae .epilogue
 sub rcx,rax
 cmp rcx,768
 jbe .klen_ok
 mov rcx,768
.klen_ok:
 mov r12,rcx              ; k_len (multiple of 4)
 mov qword [rsp+6264],0   ; r = 0
.rtile:
 mov r15,[rsp+6264]
 mov rbx,[rsp+6216]
 cmp r15,rbx
 jae .knext
 sub rbx,r15              ; rows remaining in this sub-tile
 mov r14d,[i8_kpad]       ; row stride in A_u8
 mov rax,[rsp+6208]
 add rax,r15
 imul rax,r14
 add rax,[rsp+6240]
 add rax,[i8_a]
 mov r8,rax
 lea r9,[r8+r14]
 lea r10,[r9+r14]
 lea r11,[r10+r14]
 lea rdx,[r11+r14]
 lea rax,[rdx+r14]
 cmp rbx,6
 cmovb rax,r8
 cmp rbx,5
 cmovb rdx,r8
 cmp rbx,4
 cmovb r11,r8
 cmp rbx,3
 cmovb r10,r8
 cmp rbx,2
 cmovb r9,r8
 ; Load C_tile[r..r+5] (int32)
 mov rsi,r15
 shl rsi,6
 lea rdi,[rsp+64+rsi]
%assign j 0
%rep 12
 vmovdqu ymm%+j,[rdi+j*32]
%assign j j+1
%endrep
 ; b_k0 = b_base + k0 * 16
 mov rsi,[rsp+6240]
 shl rsi,4
 add rsi,[rsp+6232]
 xor ecx,ecx
 cmp dword [i8_vnni],0
 je .avx2_k
%macro vnni_step 1
 vmovdqu ymm12,[rsi+16*%1]
 vmovdqu ymm13,[rsi+32+16*%1]
 vpbroadcastd ymm14,[r8+rcx+%1]
 vpdpbusd_vex 0, 14, 12
 vpdpbusd_vex 1, 14, 13
 vpbroadcastd ymm14,[r9+rcx+%1]
 vpdpbusd_vex 2, 14, 12
 vpdpbusd_vex 3, 14, 13
 vpbroadcastd ymm14,[r10+rcx+%1]
 vpdpbusd_vex 4, 14, 12
 vpdpbusd_vex 5, 14, 13
 vpbroadcastd ymm14,[r11+rcx+%1]
 vpdpbusd_vex 6, 14, 12
 vpdpbusd_vex 7, 14, 13
 vpbroadcastd ymm14,[rdx+rcx+%1]
 vpdpbusd_vex 8, 14, 12
 vpdpbusd_vex 9, 14, 13
 vpbroadcastd ymm14,[rax+rcx+%1]
 vpdpbusd_vex 10, 14, 12
 vpdpbusd_vex 11, 14, 13
%endmacro
 test r12d,4
 jz .vnni_k
 vnni_step 0
 add rsi,64
 add rcx,4
 cmp rcx,r12
 je .save_c
align 16
.vnni_k:
 vnni_step 0
 vnni_step 4
 add rsi,128
 add rcx,8
 cmp rcx,r12
 jb .vnni_k
 jmp .save_c

; Exact bit-identical AVX2 fallback for CPUs without AVX-VNNI.
%macro dot4_avx2 2
 ; %1 = acc ymm index, %2 = mem offset in [rsi] (0 or 32), ymm14 = 4x4 uint16 of A
 vpmovsxbw ymm12,[rsi+%2]
 vpmovsxbw ymm13,[rsi+%2+16]
 vpmaddwd ymm12,ymm12,ymm14
 vpmaddwd ymm13,ymm13,ymm14
 vphaddd ymm12,ymm12,ymm13
 vpermq ymm12,ymm12,0xD8
 vpaddd ymm%+%1,ymm%+%1,ymm12
%endmacro
.avx2_k:
 vmovd xmm14,[r8+rcx]
 vpmovzxbw xmm14,xmm14
 vpbroadcastq ymm14,xmm14
 dot4_avx2 0, 0
 dot4_avx2 1, 32
 vmovd xmm14,[r9+rcx]
 vpmovzxbw xmm14,xmm14
 vpbroadcastq ymm14,xmm14
 dot4_avx2 2, 0
 dot4_avx2 3, 32
 vmovd xmm14,[r10+rcx]
 vpmovzxbw xmm14,xmm14
 vpbroadcastq ymm14,xmm14
 dot4_avx2 4, 0
 dot4_avx2 5, 32
 vmovd xmm14,[r11+rcx]
 vpmovzxbw xmm14,xmm14
 vpbroadcastq ymm14,xmm14
 dot4_avx2 6, 0
 dot4_avx2 7, 32
 vmovd xmm14,[rdx+rcx]
 vpmovzxbw xmm14,xmm14
 vpbroadcastq ymm14,xmm14
 dot4_avx2 8, 0
 dot4_avx2 9, 32
 vmovd xmm14,[rax+rcx]
 vpmovzxbw xmm14,xmm14
 vpbroadcastq ymm14,xmm14
 dot4_avx2 10, 0
 dot4_avx2 11, 32
 add rsi,64
 add rcx,4
 cmp rcx,r12
 jb .avx2_k
.save_c:
%assign j 0
%rep 12
 vmovdqu [rdi+j*32],ymm%+j
%assign j j+1
%endrep
 add qword [rsp+6264],6
 jmp .rtile
.knext:
 add qword [rsp+6240],768
 jmp .kblock
.epilogue:
 mov rcx,[rsp+6256]       ; w_scale_ptr
 vmovups ymm12,[rcx]
 vmovups ymm13,[rcx+32]
 mov rax,[rsp+6208]       ; row0
 mov r14,rax
 mov r15d,[cols]
 imul rax,r15
 mov rdx,[rsp+6248]       ; panel
 shl rdx,4
 add rax,rdx
 mov r12,[dst]
 lea r12,[r12+rax*4]
 shl r15,2
 mov r8,[i8_scale]
 lea r8,[r8+r14*4]
 mov rbx,[rsp+6224]       ; n_rem
 mov rbp,[rsp+6216]       ; m_rem
 lea rsi,[rsp+64]
 cmp rbx,16
 jne .edge_row
.full_row:
 vbroadcastss ymm14,[r8]
 vcvtdq2ps ymm0,[rsi]
 vcvtdq2ps ymm1,[rsi+32]
 vmulps ymm2,ymm14,ymm12
 vmulps ymm3,ymm14,ymm13
 vmulps ymm0,ymm0,ymm2
 vmulps ymm1,ymm1,ymm3
 vmovups [r12],ymm0
 vmovups [r12+32],ymm1
 add r8,4
 add rsi,64
 add r12,r15
 dec rbp
 jnz .full_row
 jmp .end
.edge_row:
 vbroadcastss ymm14,[r8]
 vcvtdq2ps ymm0,[rsi]
 vcvtdq2ps ymm1,[rsi+32]
 vmulps ymm2,ymm14,ymm12
 vmulps ymm3,ymm14,ymm13
 vmulps ymm0,ymm0,ymm2
 vmulps ymm1,ymm1,ymm3
 vmovups [rsp],ymm0
 vmovups [rsp+32],ymm1
 mov rdi,r12
 mov rcx,rbx
 mov rax,rsi
 mov rsi,rsp
 rep movsd
 lea rsi,[rax+64]
 add r8,4
 add r12,r15
 dec rbp
 jnz .edge_row
 .end:
 add rsp,6272
 restore
