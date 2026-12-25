; Winograd F(4,3), points 0, +/-sqrt(1/2), +/-sqrt(2), infinity.
; Transform only the spatial dimensions. Time slices remain adjacent in K.
default rel
section .rodata
wg_a: dd 0.7071067811865476
wg_b: dd 1.4142135623730951
wg_c: dd 2.5
wg_ga: dd -0.6666666666666666
wg_gb: dd 0.16666666666666666
wg_min: dd 1.e-20

section .bss
wg_residual: resq 1
wg_cached: resq 1
wg_weights: resq 1
wg_action: resq 1
wg_zero: resd 2048
wg_k: resd 1
wg_full_k: resd 1
wg_start: resd 1
wg_tw: resd 1
wg_total: resd 1
wg_base: resd 1
wg_blocks: resd 1
wg_limit: resd 1
wg_as: resd 1
wg_cs: resd 1
wg_bs: resd 1
wg_ws: resd 1
wg_jobs: resd 1
wg_slots: resd 1
wg_m: resd 1
wg_half: resd 1

section .text
; Allocate once per decode. At most 4*dim channels in Wan residuals,
; max(2*nf_i*nf_i, nf_i*nf_next) in TAEHV.
wg_reserve:
 sub rsp,8
 mov qword [wg_cached],0
 imul rsi,36
 call reserve
 mov [wg_weights],rax
 add rsp,8
 ret

%define WM 48  ; Maximum rows, including padding to a multiple of six.

wg_run:
 mov dword [wg_slots],0
 mov [wg_action],rax
 mov [wg_jobs],ecx
 sub rsp,8
 call run_jobs
 add rsp,8
 mov qword [wg_action],0
 ret

wg_worker:
 save
 mov r15d,-1
.next:
 mov eax,1
 lock xadd [ticket],eax
 cmp eax,[wg_jobs]
 jae .done
 call [wg_action]
 jmp .next
.done:
 restore

wg_conv:
 save
 mov rax,[wg_residual]
 test rax,rax
 jz .plain
 mov [nh_dst],rax
.plain:
 mov [nh_c],r8d
 ; At the start of a causal clip, omit the leading zero history
 ; from both transforms and the dot product. The wbin panel stride
 ; and the location of the per-channel scales still use full K.
 imul r8d,[nh_dt]
 mov [wg_full_k],r8d
 xor eax,eax
 lea rcx,[nh_frames]
.skip:
 cmp qword [rcx+rax*8],0
 jne .live
 sub r8d,[nh_c]
 inc eax
 jmp .skip
.live:
 mov [wg_start],eax
 cmp r8d,[wg_k]
 je .same_k
 mov qword [wg_cached],0
.same_k:
 mov [wg_k],r8d
 ; Keep a small spatial block for the high-resolution layers. Larger
 ; panels need more rows per pass to amortize the weight stream.
 ; Compress the large FP16 causal panels. Keep the small layers,
 ; 2D kernels and RGB path at full accumulator precision.
 mov dword [wg_half],0
 mov edx,6
 cmp r9d,192
 jb .size
 cmp dword [nh_type],2
 jne .bytes
 cmp dword [nh_dt],3
 jne .wide
 cmp dword [nh_c],192
 jb .wide
 mov dword [wg_half],1
 mov edx,24
 jmp .size
.bytes:
 cmp r9d,384
 jb .size
.wide:
 mov edx,48
.size:
 mov [wg_m],edx
 shl edx,2
 mov eax,r8d
 imul eax,edx
 add eax,64
 mov [wg_as],eax
 mov ecx,r9d
 imul ecx,edx
 add ecx,64
 mov [wg_cs],ecx
 add eax,ecx
 imul ecx,eax,36
 mov [wg_bs],ecx
 mov eax,WG_FLOATS*4
 xor edx,edx
 div ecx
 mov [wg_limit],eax
 mov ecx,r9d
 imul ecx,r8d
 shl ecx,2
 cmp dword [wg_half],0
 je .stride
 shr ecx,1
.stride:
 mov [wg_ws],ecx
 mov rax,[nh_weight]
 cmp [wg_cached],rax
 je .ready
 mov [wg_cached],rax
 ; One ticket per half panel of eight output channels.
 mov ecx,[nh_n]
 shr ecx,3
 lea rax,[wg_filter]
 call wg_run
 cmp dword [nh_type],3
 jne .ready
 cmp dword [nh_n],64
 je .ready
 mov ecx,[nh_n]
 imul ecx,36
 shr ecx,4
 lea rax,[wg_pack]
 call wg_run
.ready:
 mov eax,[wv_w]
 add eax,3
 shr eax,2
 mov [wg_tw],eax
 mov ecx,[wv_h]
 add ecx,3
 shr ecx,2
 imul eax,ecx
 mov [wg_total],eax
 xor ebx,ebx
 imul ecx,[wg_m],24
 cmp eax,ecx
 jb .batch
 mov ecx,[workers]
 cmp ecx,[wg_limit]
 jae .batch
 mov [wg_base],ebx
 mov ecx,[wg_m]
 lea eax,[rax+rcx-1]
 xor edx,edx
 div ecx
 mov ecx,eax
 lea rax,[wg_fused]
 call wg_run
 restore
.batch:
 mov [wg_base],ebx
 mov eax,[wg_total]
 sub eax,ebx
 mov ecx,[wg_m]
 lea eax,[rax+rcx-1]
 xor edx,edx
 div ecx
 cmp eax,[wg_limit]
 cmova eax,[wg_limit]
 mov [wg_blocks],eax
 mov ebp,eax
 imul ebp,[wg_m]
 mov ecx,ebp
 lea rax,[wg_input]
 call wg_run
 imul ecx,[wg_blocks],36
 lea rax,[wg_product]
 call wg_run
 mov ecx,ebp
 lea rax,[wg_output]
 call wg_run
 add ebx,ebp
 cmp ebx,[wg_total]
 jb .batch
 restore

; A worker keeps its own scratch block hot across spatial tickets.
wg_fused:
 test r15d,r15d
 jns .assigned
 mov r15d,1
 lock xadd [wg_slots],r15d
.assigned:
 mov ebx,eax
 imul ebx,[wg_m]
 imul ebp,eax,36
 xor r12d,r12d
.in:
 lea eax,[rbx+r12]
 call wg_input
 inc r12d
 cmp r12d,[wg_m]
 jb .in
 xor r12d,r12d
.multiply:
 lea eax,[rbp+r12]
 call wg_product
 inc r12d
 cmp r12d,36
 jb .multiply
 xor r12d,r12d
.out:
 lea eax,[rbx+r12]
 call wg_output
 inc r12d
 cmp r12d,[wg_m]
 jb .out
 ret

; Gg, inputs ymm0..2, outputs ymm0,3,4,5,6,2
%macro wg_g 0
 vmulps ymm7,ymm1,ymm12
 vmulps ymm8,ymm2,ymm13
 vaddps ymm8,ymm8,ymm0
 vaddps ymm3,ymm8,ymm7
 vsubps ymm4,ymm8,ymm7
 vmulps ymm3,ymm3,ymm14
 vmulps ymm4,ymm4,ymm14
 vaddps ymm7,ymm7,ymm7
 vaddps ymm8,ymm2,ymm2
 vaddps ymm8,ymm8,ymm0
 vaddps ymm5,ymm8,ymm7
 vsubps ymm6,ymm8,ymm7
 vmulps ymm5,ymm5,ymm15
 vmulps ymm6,ymm6,ymm15
%endmacro

wg_filter:
 save
 sub rsp,576
 vbroadcastss ymm12,[wg_a]
 vbroadcastss ymm13,[wv_half]
 vbroadcastss ymm14,[wg_ga]
 vbroadcastss ymm15,[wg_gb]
 mov ebx,eax
 and ebx,1
 shr eax,1
 mov r13d,eax
 imul eax,[wg_k]
 imul edx,eax,64
 mov rdi,[wg_weights]
 shl ebx,5
 lea r12,[rdx+rbx]
 cmp dword [wg_half],0
 je .full
 shr r12,1
.full:
 add rdi,r12
 mov r9d,[wg_ws]
 mov r10d,[nh_c]
 mov r11d,[nh_dt]
 sub r11d,[wg_start]
 mov eax,[wg_full_k]
 imul eax,r13d
 add eax,[wg_full_k]
 sub eax,[wg_k]
 imul eax,9
 mov rsi,[nh_weight]
 cmp dword [nh_type],3
 je .int
 shl eax,5
 add rsi,rax
 shr ebx,1
 add rsi,rbx
 mov r8d,r10d
 shl r8d,5
 jmp .frame
.int:
 mov edx,[wg_full_k]
 imul edx,[nh_n]
 imul edx,9
 add edx,ebx
 shl r13d,6
 add edx,r13d
 vmovups ymm11,[rsi+rdx]
 shl eax,4
 add rsi,rax
 add rsi,rbx
 imul r8d,r10d,16
.frame:
 xor ebp,ebp
.channel:
 mov r12,rsi
 mov r13,rsp
 mov ecx,3
.row:
 cmp dword [nh_type],3
 je .bytes
 vcvtph2ps ymm0,[r12]
 vcvtph2ps ymm1,[r12+r8]
 vcvtph2ps ymm2,[r12+r8*2]
 jmp .g
.bytes:
 ; Each consecutive group of four channels is interleaved by output.
 vmovd xmm9,ebp
 vpbroadcastd ymm9,xmm9
 vpslld ymm9,ymm9,3
 vpcmpeqd ymm10,ymm10,ymm10
 vpsrld ymm10,ymm10,27
 vpand ymm9,ymm9,ymm10
%assign i 0
%rep 3
 vmovdqu ymm%+i,[r12+r8*i]
 vpsrlvd ymm%+i,ymm%+i,ymm9
 vpslld ymm%+i,ymm%+i,24
 vpsrad ymm%+i,ymm%+i,24
 vcvtdq2ps ymm%+i,ymm%+i
%assign i i+1
%endrep
 cmp dword [nh_n],64
 jne .g
 vmulps ymm0,ymm0,ymm11
 vmulps ymm1,ymm1,ymm11
 vmulps ymm2,ymm2,ymm11
.g:
 wg_g
%assign i 0
%rep 6
%assign j (i+2)
%if i=0
%assign j 0
%elif i=5
%assign j 2
%endif
 vmovups [r13+i*32],ymm%+j
%assign i i+1
%endrep
 add r13,192
 lea r12,[r12+r8*2]
 add r12,r8
 dec ecx
 jnz .row
 mov r13,rsp
 mov r12,rdi
 mov ecx,6
.col:
 vmovups ymm0,[r13]
 vmovups ymm1,[r13+192]
 vmovups ymm2,[r13+384]
 wg_g
 mov rdx,r12
%macro wg_store_filter 1
%assign i 0
%rep 6
%assign j (i+2)
%if i=0
%assign j 0
%elif i=5
%assign j 2
%endif
%if %1
 vcvtps2ph [rdx],ymm%+j,0
%else
 vmovups [rdx],ymm%+j
%endif
 lea rdx,[rdx+r9*2]
 lea rdx,[rdx+r9*4]
%assign i i+1
%endrep
%endmacro
 cmp dword [wg_half],0
 jne .half
 wg_store_filter 0
 jmp .stored
.half:
 wg_store_filter 1
.stored:
 add r13,32
 add r12,r9
 dec ecx
 jnz .col
 add rdi,32
 cmp dword [wg_half],0
 jne .short
 add rdi,32
.short:
 inc ebp
 cmp dword [nh_type],3
 je .byte_next
 add rsi,32
 jmp .next
.byte_next:
 test ebp,3
 jnz .next
 add rsi,64
.next:
 cmp ebp,r10d
 jb .channel
 lea rsi,[rsi+r8*8]
 dec r11d
 jnz .frame
 add rsp,576
 restore

; Compress each transformed panel in place. Four signed bytes per dword,
; followed by 16 scales and the correction for unsigned activations.
wg_pack:
 save
 mov r14d,[wg_k]
 imul ecx,eax,16
 imul ecx,r14d
 mov rsi,[wg_weights]
 lea rsi,[rsi+rcx*4]
 mov ecx,[nh_n]
 shr ecx,4
 xor edx,edx
 div ecx
 shl edx,6
 mov eax,[wg_full_k]
 imul eax,[nh_n]
 imul eax,9
 add eax,edx
 add rax,[nh_weight]
 vbroadcastss ymm8,[abs_mask]
 vbroadcastss ymm9,[f32_127]
 vbroadcastss ymm10,[wg_min]
 mov rdi,rsi
 imul r8d,r14d,16
%macro wg_compress 0
 vmovaps ymm7,ymm10
 xor ecx,ecx
%%max:
 vandps ymm1,ymm8,[rsi+rcx*4]
 vmaxps ymm7,ymm7,ymm1
 add ecx,16
 cmp ecx,r8d
 jb %%max
 vdivps ymm6,ymm9,ymm7
 vdivps ymm7,ymm7,ymm9
 vmulps ymm7,ymm7,[rax]
 vpxor ymm5,ymm5,ymm5
 xor ecx,ecx
%%loop:
%assign i 0
%rep 4
 vmulps ymm0,ymm6,[rsi+rcx*4+i*64]
 vcvtps2dq ymm0,ymm0
 vpaddd ymm5,ymm5,ymm0
 vpslld ymm0,ymm0,24
%if i = 0
 vpsrld ymm1,ymm0,24
%else
 vpsrld ymm0,ymm0,24-i*8
 vpor ymm1,ymm1,ymm0
%endif
%assign i i+1
%endrep
 vmovdqu [rdi+rcx],ymm1
 add ecx,64
 cmp ecx,r8d
 jb %%loop
 vpslld ymm5,ymm5,7
 vpxor ymm1,ymm1,ymm1
 vpsubd ymm5,ymm1,ymm5
 ; Store metadata only after the last FP32 source row has been read.
 vmovups [rdi+r8],ymm7
 vmovdqu [rdi+r8+64],ymm5
 add rax,32
 add rdi,32
 add rsi,32
%endmacro
 wg_compress
 wg_compress
 restore

; B^T d. Input and output in registers 0..5.
%macro wg_b 0
 vaddps ymm6,ymm0,ymm4
 vfnmadd231ps ymm6,ymm2,ymm15
 vaddps ymm5,ymm5,ymm1
 vfnmadd231ps ymm5,ymm3,ymm15
 vaddps ymm7,ymm2,ymm2
 vsubps ymm7,ymm4,ymm7
 vaddps ymm8,ymm1,ymm1
 vsubps ymm8,ymm3,ymm8
 vmulps ymm8,ymm8,ymm12
 vmovaps ymm9,ymm4
 vfnmadd231ps ymm9,ymm2,ymm14
 vfnmadd231ps ymm3,ymm1,ymm14
 vmulps ymm10,ymm3,ymm13
 vmovaps ymm0,ymm6
 vaddps ymm1,ymm7,ymm8
 vsubps ymm2,ymm7,ymm8
 vaddps ymm3,ymm9,ymm10
 vsubps ymm4,ymm9,ymm10
%endmacro

; A^T m, using a^2=1/2, b^2=2.
%macro wg_a_transform 0
 vaddps ymm6,ymm1,ymm2
 vsubps ymm7,ymm1,ymm2
 vaddps ymm8,ymm3,ymm4
 vsubps ymm9,ymm3,ymm4
 vaddps ymm0,ymm0,ymm6
 vaddps ymm0,ymm0,ymm8
 vmulps ymm7,ymm7,ymm12
 vmulps ymm9,ymm9,ymm13
 vaddps ymm1,ymm7,ymm9
 vaddps ymm2,ymm8,ymm8
 vfmadd231ps ymm2,ymm6,ymm14
 vaddps ymm3,ymm9,ymm9
 vfmadd231ps ymm3,ymm7,ymm14
 vaddps ymm3,ymm3,ymm5
%endmacro

; Map one tile to its block, lane and pixel origin. Build a pointer
; table once, including zero padding / null pointers for skipped edge stores.
%macro wg_transform 2
%1:
 save
 sub rsp,1536
 mov ebx,eax
 add ebx,[wg_base]
 cmp ebx,[wg_total]
 jae %%done
 xor edx,edx
 mov ecx,[wg_m]
 div ecx
 test r15d,r15d
 cmovns eax,r15d
 imul eax,[wg_bs]
 mov rdi,[wv_scratch]
 add rdi,rax
%if %2=6
 mov r14d,[nh_c]
 mov r15d,[wg_as]
 imul edx,[wg_k]
 mov r11d,[wg_start]
%else
 mov r14d,[nh_n]
 mov r15d,[wg_cs]
 imul ecx,[wg_as],36
 add rdi,rcx
 imul edx,r14d
 mov r11,[nh_bias]
%endif
 lea rdi,[rdi+rdx*4]
 mov eax,ebx
 xor edx,edx
 div dword [wg_tw]
 lea ebx,[rdx*4]
 lea ebp,[rax*4]
%if %2=6
 dec ebx
 dec ebp
%endif
 vbroadcastss ymm12,[wg_a]
 vbroadcastss ymm13,[wg_b]
 vbroadcastss ymm14,[wv_half]
 vbroadcastss ymm15,[wg_c]
%%frame:
%if %2=6
 lea rax,[nh_frames]
 mov rsi,[rax+r11*8]
%else
 mov rsi,[nh_dst]
%endif
 mov rdx,rsp
 mov r8d,ebp
 mov r9d,%2
%%row:
 mov eax,r8d
 imul eax,[wv_w]
 add eax,ebx
 movsxd rax,eax
 imul rax,r14
 lea rax,[rsi+rax*4]
 mov ecx,ebx
%%col:
%if %2=6
 lea r10,[wg_zero]
 test rsi,rsi
 jz %%pad
%else
 xor r10d,r10d
%endif
 cmp r8d,[wv_h]
 jae %%pad
 cmp ecx,[wv_w]
 cmovb r10,rax
%%pad:
 mov [rdx],r10
 add rdx,8
 lea rax,[rax+r14*4]
 inc ecx
 mov r10d,ecx
 sub r10d,ebx
 cmp r10d,%2
 jb %%col
 inc r8d
 dec r9d
 jnz %%row
 xor r12d,r12d
%%channels:
 mov rsi,rsp
 lea rdx,[rsp+320]
 mov r8,rdi
 mov ecx,6
%%first:
%assign i 0
%rep 6
%if %2=6
 mov rax,[rsi+i*8]
 vmovups ymm%+i,[rax+r12*4]
%else
 vmovups ymm%+i,[r8]
 add r8,r15
%endif
%assign i i+1
%endrep
%if %2=6
 wg_b
 add rsi,48
%else
 wg_a_transform
%endif
%assign i 0
%rep %2
 vmovups [rdx+i*32],ymm%+i
%assign i i+1
%endrep
 add rdx,%2*32
 dec ecx
 jnz %%first
 lea rdx,[rsp+320]
 mov rsi,rsp
 mov r8,rdi
 mov ecx,%2
%if %2=4
 vxorps ymm11,ymm11,ymm11
 test r11,r11
 jz %%nobias
 vmovups ymm11,[r11+r12*4]
%%nobias:
%endif
%%second:
%assign i 0
%rep 6
 vmovups ymm%+i,[rdx+i*%2*32]
%assign i i+1
%endrep
%if %2=6
 wg_b
 mov r9,r8
%assign i 0
%rep 6
 vmovups [r9],ymm%+i
 lea r9,[r9+r15*2]
 lea r9,[r9+r15*4]
%assign i i+1
%endrep
 add r8,r15
%else
 wg_a_transform
%assign i 0
%rep 4
 mov rax,[rsi+i*32]
 vaddps ymm%+i,ymm%+i,ymm11
 test rax,rax
 jz %%skip%+i
 cmp qword [wg_residual],0
 je %%store%+i
 vaddps ymm%+i,ymm%+i,[rax+r12*4]
%%store%+i:
 vmovups [rax+r12*4],ymm%+i
%%skip%+i:
%assign i i+1
%endrep
 add rsi,8
%endif
 add rdx,32
 dec ecx
 jnz %%second
 add rdi,32
 add r12d,8
 cmp r12d,r14d
 jb %%channels
%if %2=6
 inc r11d
 cmp r11d,[nh_dt]
 jb %%frame
%endif
%%done:
 add rsp,1536
 restore
%endmacro
wg_transform wg_input,6
wg_transform wg_output,4

; A ticket consumes one coordinate of up to WM tiles, across all N.
wg_product:
 save
 sub rsp,WM*4+64
 xor edx,edx
 test r15d,r15d
 js .split
 mov ecx,36
 div ecx
 mov ebx,eax
 mov eax,r15d
 jmp .block
.split:
 ; Share the same weight coordinate across concurrently active blocks.
 div dword [wg_blocks]
 xchg eax,edx
 mov ebx,eax
.block:
 imul eax,[wg_bs]
 mov r12,[wv_scratch]
 add r12,rax
 imul ecx,[wg_as],36
 lea r13,[r12+rcx]
 mov ecx,[wg_cs]
 imul ecx,edx
 add r13,rcx
 mov ecx,[wg_as]
 imul ecx,edx
 add r12,rcx
 imul edx,[wg_ws]
 mov r14,[wg_weights]
 add r14,rdx
 imul ebx,[wg_m]
 add ebx,[wg_base]
 mov eax,[wg_total]
 sub eax,ebx
 mov ebp,[wg_m]
 cmp eax,ebp
 cmovb ebp,eax
 mov r15d,[wg_k]
 mov ebx,[nh_n]
 shl ebx,2
 mov [rsp+WM*4],rbx
 mov [rsp+WM*4+8],r13
 mov [rsp+WM*4+16],r12
 mov [rsp+WM*4+24],rbp
 cmp dword [nh_type],3
 jne .fp
 cmp dword [nh_n],64
 je .fp
 mov rsi,r12
 mov rdi,r12
 mov rdx,rsp
 mov ecx,r15d
 call wg_quant
 jmp .int
.fp:
 shl r15,2
%macro wg_multiply 1
%%panel:
 mov r12,[rsp+WM*4+16]
 mov r13,[rsp+WM*4+8]
 mov ebp,[rsp+WM*4+24]
 mov [rsp+WM*4+32],rsp
%%rows:
 lea r8,[r12+r15]
 lea r9,[r8+r15]
 lea r10,[r9+r15]
 lea r11,[r10+r15]
 lea rdx,[r11+r15]
 mov rsi,r14
%if %1=1
 mov rax,r15
 shl rax,4
 add rax,rsi
 vmovdqu ymm0,[rax+64]
 vmovdqu ymm1,[rax+96]
%assign i 2
%rep 10
%assign j i & 1
 vmovdqa ymm%+i,ymm%+j
%assign i i+1
%endrep
%else
%assign i 0
%rep 12
 vxorps ymm%+i,ymm%+i,ymm%+i
%assign i i+1
%endrep
%endif
 xor ecx,ecx
align 32
%%k:
%rep 2
%if %1=2
 vcvtph2ps ymm12,[rsi]
 vcvtph2ps ymm13,[rsi+16]
%else
 vmovups ymm12,[rsi]
 vmovups ymm13,[rsi+32]
%endif
%assign i 0
%rep 6
%assign j i+1
%if i=0
%xdefine areg r12
%elif i=10
%xdefine areg rdx
%else
%assign z (i/2+7)
%xdefine areg r%+z
%endif
%if %1=1
 vpbroadcastd ymm14,[areg+rcx]
 vpdpbusd_vex i,14,12
 vpdpbusd_vex j,14,13
%else
 vbroadcastss ymm14,[areg+rcx]
 vfmadd231ps ymm%+i,ymm12,ymm14
 vfmadd231ps ymm%+j,ymm13,ymm14
%endif
%assign i i+2
%endrep
%if %1=2
 add rsi,32
%else
 add rsi,64
%endif
 add ecx,4
%endrep
 cmp ecx,r15d
 jb %%k
%if %1=1
 mov rdi,[rsp+WM*4+32]
 vmovups ymm12,[rax]
 vmovups ymm13,[rax+32]
%endif
%assign i 0
%rep 6
%assign j i+1
%if %1=1
 vbroadcastss ymm14,[rdi+i*2]
 vcvtdq2ps ymm%+i,ymm%+i
 vcvtdq2ps ymm%+j,ymm%+j
 vmulps ymm%+i,ymm%+i,ymm12
 vmulps ymm%+j,ymm%+j,ymm13
 vmulps ymm%+i,ymm%+i,ymm14
 vmulps ymm%+j,ymm%+j,ymm14
%endif
 vmovups [r13],ymm%+i
 vmovups [r13+32],ymm%+j
 add r13,rbx
%assign i i+2
%endrep
 add qword [rsp+WM*4+32],24
 lea r12,[rdx+r15]
 sub ebp,6
 jg %%rows
%if %1=1
 mov eax,r15d
 shl eax,6
 add r14,rax
%else
 mov r14,rsi
%endif
 add qword [rsp+WM*4+8],64
 sub dword [rsp+WM*4],64
 jnz %%panel
 jmp .done
%endmacro
 cmp dword [wg_half],0
 jne .half
 wg_multiply 0
.half:
 wg_multiply 2
.int:
 wg_multiply 1
.done:
 add rsp,WM*4+64
 restore

; Symmetric per-coordinate, per-tile quantization. Compact A in place.
wg_quant:
 save
 mov r8,rdx
 mov r9d,ecx
 vbroadcastss ymm5,[abs_mask]
 vbroadcastss ymm6,[f32_127]
 vpbroadcastd ymm7,[i32_128]
.row:
 vbroadcastss ymm0,[wg_min]
 vmovaps ymm2,ymm0
 xor ecx,ecx
.max:
 vandps ymm1,ymm5,[rsi+rcx*4]
 vandps ymm3,ymm5,[rsi+rcx*4+32]
 vmaxps ymm0,ymm0,ymm1
 vmaxps ymm2,ymm2,ymm3
 add ecx,16
 cmp ecx,r9d
 jb .max
 vmaxps ymm0,ymm0,ymm2
 vextractf128 xmm1,ymm0,1
 vmaxps xmm0,xmm0,xmm1
 vpermilps xmm1,xmm0,0x4e
 vmaxps xmm0,xmm0,xmm1
 vpermilps xmm1,xmm0,0xb1
 vmaxss xmm0,xmm0,xmm1
 vdivss xmm1,xmm0,xmm6
 vmovss [r8],xmm1
 vdivss xmm2,xmm6,xmm0
 vbroadcastss ymm2,xmm2
 xor ecx,ecx
.pack:
 vmulps ymm0,ymm2,[rsi+rcx*4]
 vmulps ymm1,ymm2,[rsi+rcx*4+32]
 vcvtps2dq ymm0,ymm0
 vcvtps2dq ymm1,ymm1
 vpaddd ymm0,ymm0,ymm7
 vpaddd ymm1,ymm1,ymm7
 vpackusdw ymm0,ymm0,ymm1
 vpermq ymm0,ymm0,0xd8
 vextracti128 xmm1,ymm0,1
 vpackuswb xmm0,xmm0,xmm1
 vmovdqu [rdi+rcx],xmm0
 add ecx,16
 cmp ecx,r9d
 jb .pack
 lea rsi,[rsi+r9*4]
 add rdi,r9
 add r8,4
 dec ebp
 jnz .row
 restore
