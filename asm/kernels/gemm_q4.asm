default rel
section .rodata
q5_shifts: dd 0,1,2,3,4,5,6,7
q6_shifts: dq 0,2,4,6
q5_high: dd 0x10101010
q6_high: dd 0x30303030
q4_mask: dd 0x0f0f0f0f
q4_bias: dd 0x08080808
q4_ones: dd 0x00010001
q4_floor: dd 1.0e-30
section .bss
q4_buf: resq 1
q_block_bytes: resd 1
q4_stride: resd 1
q4_active: resd 1
global umt5_avx2_only
umt5_avx2_only: resd 1
section .text
; (A, W, C, M, N, K), 32 values per block, K divisible by 32.
; Scratch is owned by the encoder. Each ticket takes 16 output columns.
gemm_q4:
 save
 mov [src],rdi
 mov [weights],rsi
 mov [dst],rdx
 mov [rows],ecx
 mov [cols],r8d
 mov [depth],r9d
 shr r9d,5
 imul eax,r9d,36
 mov [q4_stride],eax
 imul ecx,r9d
 mov rsi,[q4_buf]
 vbroadcastss ymm7,[abs_mask]
 vbroadcastss ymm6,[f32_127]
.quant:
%assign j 0
%rep 4
 vmovups ymm%+j,[rdi+32*j]
 vandps ymm4,ymm%+j,ymm7
%if j = 0
 vmovaps ymm5,ymm4
%else
 vmaxps ymm5,ymm4,ymm5
%endif
%assign j j+1
%endrep
 vextractf128 xmm4,ymm5,1
 vmaxps xmm5,xmm5,xmm4
 vpermilps xmm4,xmm5,0x4e
 vmaxps xmm5,xmm5,xmm4
 vpermilps xmm4,xmm5,0xb1
 vmaxss xmm5,xmm5,xmm4
 vmaxss xmm5,xmm5,[q4_floor]
 vdivss xmm4,xmm5,xmm6
 vmovss [rsi+32],xmm4
 vdivss xmm5,xmm6,xmm5
 vbroadcastss ymm5,xmm5
%assign j 0
%rep 4
 vmulps ymm%+j,ymm%+j,ymm5
 vcvtps2dq ymm%+j,ymm%+j
%assign j j+1
%endrep
 vpackssdw ymm0,ymm0,ymm1
 vpackssdw ymm2,ymm2,ymm3
 vpacksswb ymm0,ymm0,ymm2
 vmovdqu ymm4,[quant_order]
 vpermd ymm0,ymm4,ymm0
 vmovdqu [rsi],ymm0
 add rsi,36
 sub rdi,-128
 dec ecx
 jnz .quant
 call probe_vnni
 mov dword [q4_active],1
 call run_jobs
 mov dword [q4_active],0
 restore

; r11 = bytes per group. High planes are interleaved by dword
; (Q5) or qword (Q6), so one variable shift separates all lanes.
%macro q_constants 0
 mov r11d,[q_block_bytes]
 vpbroadcastd ymm14,[q4_mask]
 vpbroadcastd ymm15,[q4_bias]
 cmp r11d,18
 je %%done
 vpaddb ymm15,ymm15,ymm15
 vpbroadcastd ymm12,[q5_high]
 cmp r11d,22
 je %%done
 vpaddb ymm15,ymm15,ymm15
 vpbroadcastd ymm12,[q6_high]
%%done:
%endmacro

%macro unpack_q 1
 vbroadcasti128 ymm4,[%1+2]
 vpsrlw ymm5,ymm4,4
 vperm2i128 ymm4,ymm4,ymm5,0x20
 vpand ymm4,ymm4,ymm14
 cmp r11d,18
 je %%signed
 cmp r11d,22
 jne %%six
 vpbroadcastd ymm5,[%1+18]
 vpsrlvd ymm5,ymm5,[q5_shifts]
 jmp %%merge
%%six:
 vpbroadcastq ymm5,[%1+18]
 vpsrlvq ymm5,ymm5,[q6_shifts]
%%merge:
 vpsllw ymm5,ymm5,4
 vpand ymm5,ymm5,ymm12
 vpor ymm4,ymm4,ymm5
%%signed:
 vpsubb ymm4,ymm4,ymm15
 vpxor xmm5,xmm5,xmm5
 vpinsrw xmm5,xmm5,[%1],0
 vcvtph2ps xmm5,xmm5
 vbroadcastss ymm5,xmm5
%endmacro

q4_worker:
 save
 q_constants
 vpbroadcastd ymm13,[q4_ones]
 mov r12d,[q4_stride]
 lea r13,[r12+r12*2]
 mov r14d,[cols]
.next:
 mov ebx,16
 lock xadd [ticket],ebx
 cmp ebx,r14d
 jae .done
 lea ebp,[rbx+16]
.column:
 mov eax,[depth]
 shr eax,5
 imul eax,r11d
 imul rax,rbx
 add rax,[weights]
 mov r15,rax
 mov rsi,[q4_buf]
 mov rdi,[dst]
 lea rdi,[rdi+rbx*4]
 mov r10d,[rows]
.tile:
 mov rdx,r15
 vxorps ymm0,ymm0,ymm0
 vxorps ymm1,ymm1,ymm1
 vxorps ymm2,ymm2,ymm2
 vxorps ymm3,ymm3,ymm3
 lea rcx,[rsi+r12]
 cmp dword [i8_vnni],0
 je .avx
 cmp dword [umt5_avx2_only],0
 jne .avx
%macro q4_loop 1
%%group:
 unpack_q rdx
 vpabsb ymm6,ymm4
%assign j 0
%rep 4
%if j = 3
 %define qa rsi+r13
%else
 %define qa rsi+r12*j
%endif
 vmovdqu ymm7,[qa]
 vpsignb ymm7,ymm7,ymm4
%if %1
 vpxor ymm8,ymm8,ymm8
 vpdpbusd_vex 8,6,7
%else
 vpmaddubsw ymm8,ymm6,ymm7
 vpmaddwd ymm8,ymm8,ymm13
%endif
 vcvtdq2ps ymm8,ymm8
 vbroadcastss ymm9,[qa+32]
 vmulps ymm9,ymm9,ymm5
 vfmadd231ps ymm%+j,ymm9,ymm8
%undef qa
%assign j j+1
%endrep
 add rdx,r11
 add rsi,36
 cmp rsi,rcx
 jb %%group
%endmacro
 q4_loop 1
 jmp .store
.avx:
 q4_loop 0
.store:
%assign j 0
%rep 4
 vextractf128 xmm4,ymm%+j,1
 vaddps xmm4,xmm4,xmm%+j
 vhaddps xmm4,xmm4,xmm4
 vhaddps xmm4,xmm4,xmm4
 vmovss [rdi],xmm4
 lea rdi,[rdi+r14*4]
 dec r10d
 jz .endcol
%assign j j+1
%endrep
 add rsi,r13
 jmp .tile
.endcol:
 inc ebx
 cmp ebx,ebp
 jb .column
 jmp .next
.done:
 restore
