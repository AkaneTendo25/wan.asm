; Fixed Wan 1.3B FP16/MXFP4 and TAEW2.1 profiles. All entry points use SysV,
; share one context and retain device storage for subsequent clips.
boundary wan64k_dit_taehv
section .bss
context: resq 1
module: resq 1
functions: resq kernel_count
dit_weights: resq 2883
dit_scales: resq 2883
weight_vram_bytes: resq 1
scratch: resq 1
aq: resq 1
ascale: resq 1
q_src: resq 1
q_m: resd 1
q_k: resd 1
tae_weights: resq 2148
staging: resq 1
section .text
%macro cuda 1
 extern %1
 call %1 wrt ..plt
 test eax,eax
 jnz cuda_error
%endmacro
cuda_error:
 mov ebx,eax
 mov edi,line
 mov esi,error_msg
 call metric
 call print_line
 jmp fatal

global wan64k_init_gpu
wan64k_init_gpu:
 save
 xor edi,edi
 cuda cuInit
 mov edi,context
 xor esi,esi
 xor edx,edx
 cuda cuCtxCreate_v2
 mov edi,module
 mov rsi,[sass_ptr]
 add rsi,1<<20
 cuda cuModuleLoadData
 xor ebx,ebx
 mov ebp,kernels
.resolve:
 lea edi,[functions+rbx*8]
 mov rsi,[module]
 mov rdx,[rbp]
 cuda cuModuleGetFunction
 add rbp,32
 inc ebx
 cmp ebx,kernel_count
 jb .resolve
 restore

; Each kernel takes one packed struct with eight-byte slots. Push it
; backwards, align the outbound CUDA call, discard slots in the caller.
%macro gpu 5-*
 mov esi,%2
%if %3 > 1
 add esi,%3-1
 shr esi,__?ilog2e?__(%3)
%endif
 mov edx,%4
 mov edi,%1
%rep %0-4
 %rotate -1
 push qword %1
%endrep
 call launch
 add rsp,8*(%0-4)
%endmacro
launch:
 push rbp
 mov rbp,rsp
 lea rax,[rbp+16]
 ; Linear appends activation and weight scales to the eleven GEMM slots.
 test edi,edi
 jnz .check_invalidate
 cmp qword [rax+12*8],0
 je .invalidate
 mov ecx,[rax+5*8]          ; K
 mov r8,[rax]               ; src
 mov r9d,[rax+3*8]          ; M
 cmp r8,[q_src]
 jne .do_quant
 cmp r9d,[q_m]
 jne .do_quant
 cmp ecx,[q_k]
 jne .do_quant
 cmp r8,[rax+2*8]
 je .do_quant
 mov edi,23
 cmp qword [arg_mxfp8],0
 je .launch_mx_gemm
 mov edi,25
 jmp .launch_mx_gemm
.do_quant:
 cmp r8,[rax+2*8]
 je .no_cache
 mov [q_src],r8
 mov [q_m],r9d
 mov [q_k],ecx
 jmp .run_quant
.no_cache:
 mov qword [q_src],0
.run_quant:
 lea edx,[rcx+1023]
 shr edx,10
 cmp qword [arg_mxfp8],0
 jne .launch_mxfp8
 gpu 22,[rax+3*8],1,edx,[rax],[aq],[ascale],rcx
 mov edi,23
 jmp .launch_mx_gemm
.launch_mxfp8:
 gpu 24,[rax+3*8],1,edx,[rax],[aq],[ascale],rcx
 mov edi,25
.launch_mx_gemm:
 lea rax,[rbp+16]
 mov rcx,[aq]
 mov [rax],rcx
 mov esi,[rax+4*8]
 mov edx,[rax+3*8]
 add esi,127
 add edx,127
 shr esi,7
 shr edx,7
 jmp launch_args
.check_invalidate:
 cmp edi,22
 je launch_args
 cmp edi,24
 je launch_args
.invalidate:
 mov qword [q_src],0
launch_args:
 and rsp,-16
 push rax
 mov rax,rsp
 push 0
 push rax
 push 0
 push 0
 push 1
 mov r8d,256
 cmp edi,23
 je .tile
 cmp edi,25
 je .tile
 cmp edi,2
 ja .normal
 je .ready
.tile:
 shr r8d,1
 jmp .ready
.normal:
 cmp edi,4
 ja .ready
.warp:
 mov r8d,32
.ready:
 mov rdi,[functions+rdi*8]
 mov ecx,1
 mov r9d,1
 cuda cuLaunchKernel
 leave
 ret

%macro device 2-3 1
 mov edi,%1
 mov esi,%2
%if %3 != 1
 imul rsi,%3
%endif
 call alloc_gpu
%endmacro
alloc_gpu:
 sub rsp,8
 cuda cuMemAlloc_v2
 add rsp,8
 ret

global wan64k_load_models
wan64k_load_models:
 save
 device staging,64<<20
 mov rax,[arg_mxfp4]
 or rax,[arg_mxfp8]
 jz .dense
 device scratch,64<<20
.dense:
 mov rdi,[arg_weights]
 mov r12d,dit_weights
 mov r13d,dit_profile
 call upload
 mov rdi,[arg_taehv]
 test rdi,rdi
 jz .ready
 mov r12d,tae_weights
 mov r13d,tae_profile
 call upload
 call allocate_tae
.ready:
 mov rdi,[staging]
 cuda cuMemFree_v2
 mov rdi,[scratch]
 test rdi,rdi
 jz .buffers
 cuda cuMemFree_v2
.buffers:
 call allocate_dit
 cuda cuCtxSynchronize
 restore

; Plan one aligned arena per model. Offsets plus one allow duplicate
; detection even for the first tensor at offset zero.
upload:
 save
 call map_file
 mov r15,rax
 mov rbp,rdx
 cmp rbp,128
 jb fatal
 mov rsi,r13
 mov rdi,rax
 mov ecx,68
 repe cmpsb
 jne fatal
 mov ebx,[r15+64]
 mov rax,rbx
 shl rax,6
 add rax,128
 cmp rbp,rax
 jb fatal
 lea r14,[r15+128]
 xor r13d,r13d
.size:
 mov eax,[r14]
 cmp eax,2882
 ja fatal
 cmp r12,tae_weights
 jne .slot
 cmp eax,2147
 ja fatal
.slot:
 cmp qword [r12+rax*8],0
 jne fatal
 mov rsi,[r14+8]
 mov rdx,[r14+16]
 test rdx,rdx
 jz fatal
 mov rcx,rbp
 sub rcx,rsi
 jc fatal
 cmp rdx,rcx
 ja fatal
 test sil,63
 jnz fatal
 lea rcx,[r13+1]
 mov [r12+rax*8],rcx
 cmp dword [r14+4],0
 jne .matrix
 call is_time
 jnc .append
 cmp rdx,64<<20
 ja fatal
 test dl,3
 jnz fatal
 shr rdx,1
 jmp .append
.matrix:
 cmp dword [r14+4],2
 jne fatal
 cmp rdx,64<<20
 ja fatal
 mov eax,[r14+28]
 add rax,15
 and rax,-16
 mov ecx,[r14+32]
 test cl,1
 jnz fatal
 imul rax,rcx
 jo fatal
 add rax,rax
 cmp rax,rdx
 jne fatal
 mov edi,[r14+28]
 imul rdx,rdi,2
 imul rdx,rcx
 mov eax,[r14]
 cmp r12,dit_weights
 jne .append
 cmp eax,1000
 jb .append
 cmp qword [arg_mxfp4],0
 je .check_mx8_mat
 add rcx,63
 shr rcx,6
 imul rcx,rdi
 imul rdx,rcx,34
 shl rcx,5
 add rcx,r13
 mov [dit_scales+rax*8],rcx
 jmp .append
.check_mx8_mat:
 cmp qword [arg_mxfp8],0
 je .append
 add rcx,31
 shr rcx,5
 imul rcx,rdi
 imul rdx,rcx,33
 shl rcx,5
 add rcx,r13
 mov [dit_scales+rax*8],rcx
.append:
 add rdx,63
 and rdx,-64
 add r13,rdx
 add r14,64
 dec ebx
 jnz .size
 cmp r12,dit_weights
 jne .alloc
 mov [weight_vram_bytes],r13
.alloc:
 mov rdi,r12
 mov rsi,r13
 mov rbx,[r12]
 call alloc_gpu
 mov r13,[r12]
 mov [r12],rbx
 lea r14,[r15+128]
 mov ebx,[r15+64]
.next:
 mov eax,[r14]
 mov rdi,[r12+rax*8]
 lea rdi,[rdi+r13-1]
 mov [r12+rax*8],rdi
 mov rsi,[r14+8]
 add rsi,r15
 mov rdx,[r14+16]
 cmp dword [r14+4],0
 jne .packed
 call is_time
 jc .convert
 cuda cuMemcpyHtoD_v2
 jmp .advance
.convert:
 mov rdi,[staging]
 cuda cuMemcpyHtoD_v2
 mov eax,[r14]
 mov rcx,[r12+rax*8]
 mov eax,[r14+16]
 shr eax,2
 gpu 10,eax,256,1,[staging],rcx,rax
 jmp .advance
.packed:
 mov rdi,[staging]
 cuda cuMemcpyHtoD_v2
 mov edx,[r14]
 mov rcx,[r12+rdx*8]
 cmp r12,dit_weights
 jne .unpack
 cmp qword [dit_scales+rdx*8],0
 je .unpack
 add [dit_scales+rdx*8],r13
 mov rcx,[scratch]
.unpack:
 mov eax,[r14+28]
 imul eax,[r14+32]
 gpu 16,eax,256,1,[staging],rcx,rax,[r14+32],2,0,0
 cmp r12,dit_weights
 jne .advance
 mov eax,[r14]
 mov rcx,[dit_scales+rax*8]
 test rcx,rcx
 jz .advance
 mov edx,[r14+32]
 add edx,1023
 shr edx,10
 cmp qword [arg_mxfp8],0
 jne .quant_w_mx8
 gpu 22,[r14+28],1,edx,[scratch],[r12+rax*8],rcx,[r14+32]
 jmp .advance
.quant_w_mx8:
 gpu 24,[r14+28],1,edx,[scratch],[r12+rax*8],rcx,[r14+32]
.advance:
 add r14,64
 dec ebx
 jnz .next
 mov rdi,r15
 mov rsi,rbp
 sys 11
 restore

; CF marks FP32 time matrices converted directly into their FP16 slots.
is_time:
 cmp r12,dit_weights
 jne .no
 cmp eax,10
 ja .no
 mov ecx,(1<<6)|(1<<8)|(1<<10)
 bt ecx,eax
 ret
.no:
 clc
 ret

section .rodata
dit_profile: dd 1095647575,825249107,1,1,1536,8960,12,30,16,16,256,4096,512,1,2,2,825
tae_profile: dd 1095647575,825249107,1,3,16,256,128,64,64,0,1,1,3,0,0,1,64

base: dq 10000.0
eps: dd 0.000001
att_scale: dd 0.08838834764831845
section .bss
dz: resq 1
dx0: resq 1
work: resq 1
dtext: resq 1
dctx: resq 1
kv_cache: resq 1
ck: resq 1
cv: resq 1
g_dx: resq 1
normed: resq 1
g_dq: resq 1
dk: resq 1
dv: resq 1
ffn: resq 1
att_lse: resq 1
dtimes: resq 1
de: resq 1
proj: resq 1
modulation: resq 1
rope_cos: resq 1
rope_sin: resq 1
velocity: resq 1
next_noise: resq 1
dnoise: resq 1
time_table: resq 1024
modptr: resq 6
pairs: resd 1
sigma: resd 1
dt_step: resd 1
g_mode: resd 1

section .text
allocate_dit:
 save
 mov eax,[seq]
 imul eax,768
 mov [pairs],eax
 device dz,[latent_count],4
 device velocity,[latent_count],4
 ; The timestep embedding also needs 256 half values.
 mov eax,128
 cmp eax,[latent_count]
 cmovb eax,[latent_count]
 device dx0,eax,4
 device g_dx,[pairs],4
 device normed,[pairs],4
 device g_dq,[pairs],4
 device dk,[pairs],4
 device dv,[pairs],4
 device att_lse,[seq],48
 device de,1536*4
 device proj,9216*4
 device modulation,9216*4
 device dctx,512*1536*2
 device kv_cache,30*512*1536*4
 device dtext,512*4096*4
 mov eax,512
 cmp eax,[seq]
 cmovb eax,[seq]
 mov ebx,eax
 device ffn,ebx,8960*2
 cmp qword [arg_mxfp4],0
 je .alloc_mx8
 device aq,ebx,8960/2
 device ascale,ebx,8960/32
 jmp .work
.alloc_mx8:
 cmp qword [arg_mxfp8],0
 je .work
 device aq,ebx,8960
 device ascale,ebx,8960/32
.work:
 mov eax,512*4096
 cmp eax,[latent_count]
 cmovb eax,[latent_count]
 device work,eax,4
 mov rax,[modulation]
 mov edi,modptr
 mov ecx,6
.ptrs:
 stosq
 add rax,6144
 loop .ptrs
 xor ebx,ebx
.times:
 cvtss2sd xmm0,[step_times+rbx*4]
 movsd [time_table+rbx*8],xmm0
 inc ebx
 cmp ebx,[steps]
 jb .times
 device dtimes,[steps],8
 mov rdi,[dtimes]
 mov esi,time_table
 imul edx,[steps],8
 cuda cuMemcpyHtoD_v2
 cmp qword [arg_dmd],0
 je .tables
 mov dword [g_mode],2
 mov ebp,[steps]
 dec ebp
 jz .tables
 imul ebp,[latent_count]
 jo fatal
 device dnoise,ebp,4
.tables:
 call prepare_rope
 restore

%macro angle 3
 mov [rsp-4],%1
 mov [rsp-8],%2
 mov [rsp-12],%3
 fild dword [rsp-8]
 fchs
 fidiv dword [rsp-12]
 fld qword [base]
 fyl2x
 fld st0
 frndint
 fxch
 fsub st0,st1
 f2xm1
 fld1
 faddp
 fscale
 fstp st1
 fimul dword [rsp-4]
 fsincos
%endmacro
prepare_rope:
 save
 mov ebp,[seq]
 shl ebp,6
 device rope_cos,ebp,8
 device rope_sin,ebp,8
 lea rsi,[rbp*8]
 add rsi,rsi
 call allocate
 mov r12,rax
 lea r13,[rax+rbp*8]
 mov rdi,r12
 mov rsi,r13
 mov r8d,128
 xor edx,edx
 mov eax,r8d
 mov ecx,6
 div ecx
 mov r8d,eax
 mov r9d,64
 sub r9d,eax
 sub r9d,eax
 xor ebx,ebx
.row:
 mov eax,ebx
 xor edx,edx
 div dword [grid_w]
 mov r14d,edx
 xor edx,edx
 div dword [grid_h]
 mov r15d,edx
 mov edx,eax
 mov ecx,r9d
 call .axis
 mov edx,r15d
 mov ecx,r8d
 call .axis
 mov edx,r14d
 call .axis
 inc ebx
 cmp ebx,[seq]
 jb .row
 mov rdi,[rope_cos]
 mov rsi,r12
 lea rdx,[rbp*8]
 cuda cuMemcpyHtoD_v2
 mov rdi,[rope_sin]
 mov rsi,r13
 lea rdx,[rbp*8]
 cuda cuMemcpyHtoD_v2
 mov rdi,r12
 lea rsi,[rbp*8]
 add rsi,rsi
 sys 11
 restore
.axis:
 xor r10d,r10d
.pair:
 angle edx,r10d,ecx
 fstp qword [rdi]
 fstp qword [rsi]
 add rdi,8
 add rsi,8
 inc r10d
 cmp r10d,ecx
 jb .pair
 ret

; R14 addresses the current layer's weight slots.
%macro linear 7-8 0
 mov r9d,%4
 add r9d,127
 shr r9d,7
%if %7 & 24
 %define %%res [g_dx]
%else
 %define %%res 0
%endif
%if %7 & 8
 %define %%gate [modptr+8*%8]
%else
 %define %%gate 0
%endif
 gpu 0,%6,128,r9d,[%1],[r14+8*%3],[%2],%4,%6,%5,1,%7,[r14+8*%3+8],%%gate,%%res,[ascale],[r14+dit_scales-dit_weights+8*%3]
%endmacro
%macro rms 3
 gpu 4,%3,1,1,[%1],[%1],1536,[eps],[r14+8*%2]
%endmacro
%macro norm 1
 gpu 3,[seq],1,1,[g_dx],[normed],1536,[eps],0,0,[modptr+8*(%1+1)],[modptr+8*%1]
%endmacro
%macro rotate 1
 gpu 5,[pairs],256,1,[%1],[%1],[rope_cos],[rope_sin],[pairs],12,64
%endmacro
%macro layers 0
 mov r14d,dit_weights+8000
 mov r15,[kv_cache]
%endmacro
%macro select_kv 0
 mov [ck],r15
 add r15,512*1536*2
 mov [cv],r15
 add r15,512*1536*2
%endmacro
%macro advance_layer 1
 add r14,512
 cmp r14,dit_weights+8000+30*512
 jb %1
%endmacro

global wan64k_run_dit
wan64k_run_dit:
 save
 mov rdi,[dz]
 mov rsi,[latent]
 mov edx,[latent_count]
 shl rdx,2
 cuda cuMemcpyHtoD_v2
 cmp qword [dnoise],0
 je .context
 mov ebp,[steps]
 dec ebp
 imul ebp,[latent_count]
 lea rsi,[rbp*4]
 call allocate
 mov r14,rax
 mov rdi,rax
 mov ecx,ebp
 call fill_normal
 mov rdi,[dnoise]
 mov rsi,r14
 lea rdx,[rbp*4]
 cuda cuMemcpyHtoD_v2
 mov rdi,r14
 lea rsi,[rbp*4]
 sys 11
.context:
 mov rdi,[dtext]
 mov esi,prompt
 mov edx,512*4096*4
 cuda cuMemcpyHtoD_v2
 gpu 10,512*4096,256,1,[dtext],[work],512*4096
 mov r14d,dit_weights
 linear work,ffn,2,512,4096,1536,3
 linear ffn,dctx,4,512,1536,1536,1
 layers
.cache:
 select_kv
 linear dctx,ck,15,512,1536,1536,1
 linear dctx,cv,17,512,1536,1536,1
 rms ck,22,512
 advance_layer .cache
 cuda cuCtxSynchronize
 call now
 mov [stamp],rax
 xor r12d,r12d
.step:
 mov r14d,dit_weights
 gpu 10,[latent_count],256,1,[dz],[work],[latent_count]
 gpu 7,[latent_count],256,1,[work],[dx0],[latent_count],[frames],[height],[pixels_w]
 linear dx0,g_dx,0,[seq],64,1536,1
 mov r8,[dtimes]
 lea r8,[r8+r12*8]
 gpu 6,128,256,1,r8,[work],128,128
 gpu 10,256,256,1,[work],[dx0],256
 linear dx0,work,6,1,256,1536,5
 linear work,de,8,1,1536,1536,33
 gpu 15,1536,256,1,[de],[work],1536
 linear work,proj,10,1,1536,9216,33
 layers
.layer:
 select_kv
 gpu 13,9216,256,1,[proj],[modulation],9216,[r14]
 norm 0
 linear normed,g_dq,1,[seq],1536,1536,1
 linear normed,dk,3,[seq],1536,1536,1
 linear normed,dv,5,[seq],1536,1536,1
 rms g_dq,9,[seq]
 rms dk,10,[seq]
 rotate g_dq
 rotate dk
 gpu 1,[seq],64,12,[g_dq],[dk],[dv],[normed],[att_lse],[seq],[seq],12,128,[att_scale]
 linear normed,g_dx,7,[seq],1536,1536,9,2
 gpu 3,[seq],1,1,[g_dx],[normed],1536,[eps],[r14+88],[r14+96],0,0
 linear normed,g_dq,13,[seq],1536,1536,1
 rms g_dq,21,[seq]
 gpu 1,[seq],64,12,[g_dq],[ck],[cv],[normed],[att_lse],[seq],512,12,128,[att_scale]
 linear normed,g_dx,19,[seq],1536,1536,17
 norm 3
 linear normed,ffn,23,[seq],1536,8960,3
 linear ffn,g_dx,25,[seq],8960,1536,9,5
 advance_layer .layer
 mov r14d,dit_weights
 gpu 13,1536,256,1,[de],[modulation],1536,[r14+96]
 mov r8,[r14+96]
 add r8,6144
 gpu 13,1536,256,1,[de],[modptr+8],1536,r8
 norm 0
 linear normed,work,13,[seq],1536,64,1
 gpu 8,[latent_count],256,1,[work],[dx0],[latent_count],[frames],[height],[pixels_w]
 gpu 9,[latent_count],256,1,[dx0],[velocity],[latent_count]
 movsd xmm0,[time_table+r12*8]
 divsd xmm0,[thousand]
 cvtsd2ss xmm0,xmm0
 movss [sigma],xmm0
 mov eax,[deltas+r12*4]
 mov [dt_step],eax
 mov qword [next_noise],0
 cmp qword [arg_one_step],0
 je .flow
 mov dword [g_mode],1
 jmp .update
.flow:
 cmp dword [g_mode],2
 jne .update
 lea eax,[r12+1]
 cmp eax,[steps]
 jae .update
 movsd xmm0,[time_table+r12*8+8]
 divsd xmm0,[thousand]
 cvtsd2ss xmm0,xmm0
 movss [dt_step],xmm0
 mov eax,[latent_count]
 imul rax,r12
 shl rax,2
 add rax,[dnoise]
 mov [next_noise],rax
.update:
 gpu 14,[latent_count],256,1,[dz],[velocity],[latent_count],0,[dx0],[next_noise],0,[dt_step],[sigma],[g_mode]
 cuda cuCtxSynchronize
 inc r12d
 cmp r12d,[steps]
 jb .step
 call elapsed
 mov [dit_ms],rax
 mov rdi,[latent]
 mov rsi,[dz]
 mov edx,[latent_count]
 shl rdx,2
 cuda cuMemcpyDtoH_v2
 restore

section .bss
vd_mm: resq 14
vd_args: resq 9
vd_a: resq 1
vd_b: resq 1
vd_c: resq 1
vd_col: resq 1
vd_src: resq 1
vd_out: resq 1
vd_skip: resq 1
vd_dst: resq 1
vd_ic: resd 1
vd_taps: resd 1
vd_up: resd 1
vd_n: resd 1
vd_hw: resd 1
vd_h: resd 1
vd_w: resd 1
vd_tile: resd 1
vd_count: resd 1
vd_pos: resd 1
vd_channels: resd 1
vd_original: resq 1
dyuv: resq 1
yuv_bytes: resq 1
video: resq 1
output_frames: resd 1
section .text
allocate_tae:
 save
 mov ebx,[frames]
 lea ebp,[rbx*4-3]
 mov [output_frames],ebp
 imul ebp,[height]
 imul ebp,[pixels_w]
 device vd_dst,ebp,768
 imul rsi,rbp,96
 mov [yuv_bytes],rsi
 mov edi,dyuv
 call alloc_gpu
 mov rsi,[yuv_bytes]
 call allocate
 mov [video],rax
 mov ebx,[volume]
 cmp ebp,ebx
 cmovb ebp,ebx
 device vd_a,ebp,8192
 device vd_original,ebx,8192
 device vd_c,ebx,8192
 device vd_col,1<<28
 restore

vd_matrix:
 mov esi,[r12+32]
 mov edx,[r12+24]
 add esi,127
 add edx,127
 shr esi,7
 shr edx,7
 mov rax,r12
 jmp vd_submit
vd_vector:
 mov edx,1
 mov rax,r13
vd_submit:
 push rbp
 mov rbp,rsp
 jmp launch_args

; rdi source, rsi destination, edx weight ID, ecx bias ID or -1,
; r8d input channels, r9d output channels, eax taps, ebx nearest.
vd_conv:
 sub rsp,8
 mov [vd_src],rdi
 mov [vd_out],rsi
 mov [vd_ic],r8d
 mov [vd_taps],eax
 mov [vd_up],ebx
 mov rdx,[r15+rdx*8]
 mov [r12+8],rdx
 mov [r12+32],r9d
 imul eax,r8d
 mov [r12+40],eax
 mov dword [r12+48],1
 xor eax,eax
 test ecx,ecx
 js .no_bias
 mov rdx,[r15+rcx*8]
 mov [r12+64],rdx
 inc eax
.no_bias:
 cmp qword [vd_skip],0
 je .plain
 or eax,16
.plain:
 mov [r12+56],eax
 cmp dword [vd_taps],1
 jne .gather
 mov [r12],rdi
 mov [r12+16],rsi
 mov eax,[vd_n]
 mov [r12+24],eax
 mov rax,[vd_skip]
 mov [r12+80],rax
 xor edi,edi
 call vd_matrix
 jmp .done
.gather:
 ; A full grid can read regular 3x3 neighborhoods directly. Channel
 ; tails and temporal pointwise kernels use materialized tiles below.
 mov ecx,[vd_ic]
 mov eax,[r12+32]
 or eax,ecx
 test eax,31
 jnz .materialize
 cmp dword [vd_up],0
 je .native
 ; Expand only whole frames into scratch. Each expanded vector
 ; feeds the nine implicit taps instead of nine global stores.
 mov eax,1<<27
 xor edx,edx
 div ecx
 xor edx,edx
 div dword [vd_hw]
 test eax,eax
 jz .materialize
 imul eax,[vd_hw]
 mov dword [vd_taps],1
 mov [r12+104],ecx
 mov edx,[vd_h]
 mov [r12+88],edx
 mov edx,[vd_w]
 mov [r12+96],edx
 jmp .have_tile
.native:
 mov edx,[vd_n]
 cmp edx,65535*128
 ja .materialize
 cmp dword [vd_taps],18
 jne .implicit
 ; Pack one [current,previous] pair instead of nine per pixel.
 mov eax,ecx
 imul rax,rdx
 cmp rax,1<<26
 ja .materialize
 lea esi,[rax+2047]
 shr esi,11
 mov rax,[vd_src]
 mov [r13],rax
 mov rax,[vd_col]
 mov [r13+8],rax
 mov [vd_src],rax
 mov [r13+16],edx
 mov dword [r13+24],0
 mov eax,[vd_h]
 mov [r13+32],eax
 mov eax,[vd_w]
 mov [r13+40],eax
 shr ecx,3
 mov [r13+48],ecx
 mov dword [r13+56],2
 mov dword [r13+64],0
 mov edi,18
 call vd_vector
 mov edx,[vd_n]
 mov ecx,[vd_ic]
 add ecx,ecx
.implicit:
 mov [r12+24],edx
 mov [r12+104],ecx
 mov eax,[vd_h]
 mov [r12+88],eax
 mov eax,[vd_w]
 mov [r12+96],eax
 mov rax,[vd_src]
 mov [r12],rax
 mov rax,[vd_out]
 mov [r12+16],rax
 mov rax,[vd_skip]
 mov [r12+80],rax
 mov edi,2
 call vd_matrix
 jmp .done
.materialize:
 mov eax,1<<27       ; 256 MiB in half elements
 xor edx,edx
 div dword [r12+40]
 and eax,-128
.have_tile:
 mov [vd_tile],eax
 mov dword [vd_pos],0
.loop:
 mov eax,[vd_n]
 sub eax,[vd_pos]
 cmp eax,[vd_tile]
 cmova eax,[vd_tile]
 mov [vd_count],eax
 mov [r12+24],eax
 mov [r13+16],eax
 mov rdx,[vd_src]
 mov [r13],rdx
 mov rdx,[vd_col]
 mov [r13+8],rdx
 mov [r12],rdx
 mov edx,[vd_pos]
 mov [r13+24],edx
 mov edx,[vd_h]
 mov [r13+32],edx
 mov edx,[vd_w]
 mov [r13+40],edx
 mov edx,[vd_ic]
 shr edx,3
 mov [r13+48],edx
 mov esi,eax
 imul esi,edx
 add esi,255
 shr esi,8
 mov edx,[vd_taps]
 mov [r13+56],edx
 mov edx,[vd_up]
 mov [r13+64],edx
 mov edi,18
 call vd_vector
 mov eax,[r12+32]
 cmp eax,3
 je .rgb
 imul eax,[vd_pos]
 add rax,rax
 mov rdx,[vd_out]
 add rdx,rax
 mov [r12+16],rdx
 add rax,[vd_skip]
 mov [r12+80],rax
 cmp dword [vd_taps],1
 jne .explicit
 mov edi,2
 call vd_matrix
 jmp .next
.explicit:
 xor edi,edi
 call vd_matrix
 jmp .next
.rgb:
 mov rax,[vd_col]
 mov [r13],rax
 mov rax,[r12+8]
 mov [r13+8],rax
 mov rax,[vd_dst]
 mov [r13+16],rax
 mov esi,[vd_count]
 mov [r13+24],esi
 add esi,7
 shr esi,3
 mov eax,[vd_hw]
 mov [r13+32],eax
 mov eax,[r12+40]
 mov [r13+40],eax
 mov eax,[vd_pos]
 mov [r13+48],eax
 mov rax,[r12+64]
 mov [r13+56],rax
 mov qword [r13+64],0
 mov edi,20
 call vd_vector
.next:
 mov eax,[vd_count]
 add [vd_pos],eax
 mov eax,[vd_n]
 cmp [vd_pos],eax
 jb .loop
.done:
 add rsp,8
 ret

; Input/output channels, taps, optional skip and spatial doubling.
%macro conv 7-9 0,0
 mov rdi,[vd_%1]
 mov rsi,[vd_%2]
 lea edx,[abs %3]
 lea ecx,[abs %4]
 mov r8d,%5
 mov r9d,%6
 mov eax,%7
 mov ebx,%9
%ifidni %8,0
 xor r10d,r10d
%else
 mov r10,[vd_%8]
%endif
 mov [vd_skip],r10
 call vd_conv
%endmacro
%macro post 4
 mov eax,%3
 mov ecx,[vd_n]
 imul ecx,eax
 imul ecx,%4+1
 gpu 19,ecx,2048,1,[vd_%1],[vd_%2],[vd_n],rax,%4,[vd_hw]
%endmacro

global wan64k_decode_taehv
wan64k_decode_taehv:
 save
 call now
 mov [stamp],rax
 mov r12d,vd_mm
 mov r13d,vd_args
 mov r15d,tae_weights
 mov rax,[vd_original]
 mov [vd_b],rax
 mov eax,[height]
 mov [vd_h],eax
 mov edx,[pixels_w]
 mov [vd_w],edx
 imul eax,edx
 mov [vd_hw],eax
 mov eax,[volume]
 mov [vd_n],eax
 gpu 17,eax,16,1,[dz],[vd_a],0,0,rax,rax,0
 conv a,b,0,1,16,256,9
 post b,a,256,0
 mov ebp,2000
 mov r14d,256
.stage:
 mov dword [vd_channels],3
.block:
 conv a,b,rbp,rbp+1,r14d,r14d,18
 post b,b,r14d,0
 conv b,c,rbp+2,rbp+3,r14d,r14d,9
 post c,c,r14d,0
 conv c,a,rbp+4,rbp+5,r14d,r14d,9,a
 post a,a,r14d,0
 add ebp,6
 dec dword [vd_channels]
 jnz .block
 cmp ebp,2018
 jne .temporal
 conv a,b,rbp,-1,r14d,r14d,1
 jmp .spatial
.temporal:
 lea r9d,[r14*2]
 conv a,c,rbp,-1,r14d,r9d,1
 post c,b,r14d,1
 shl dword [vd_n],1
 cmp ebp,2146
 jne .spatial
 ; Drop the first three frames once all temporal operations are done.
 imul eax,[vd_hw],3
 sub [vd_n],eax
 imul eax,r14d
 add rax,rax
 add [vd_b],rax
.spatial:
 shl dword [vd_h],1
 shl dword [vd_w],1
 shl dword [vd_hw],2
 shl dword [vd_n],2
 mov r9d,r14d
 cmp ebp,2146
 je .last
 shr r9d,1
.last:
 mov [vd_channels],r9d
 conv b,a,rbp+1,-1,r14d,r9d,9,0,1
 mov r14d,[vd_channels]
 add ebp,46
 cmp ebp,2128
 jbe .stage
 post a,a,64,0
 conv a,b,2,3,64,3,9
 mov eax,[vd_hw]
 shr eax,2
 gpu 21,eax,256,[output_frames],[vd_dst],[dyuv],rax,[vd_w],[vd_hw]
 cuda cuCtxSynchronize
 call elapsed
 mov [tae_ms],rax
 mov rdi,[video]
 mov rsi,[dyuv]
 mov rdx,[yuv_bytes]
 cuda cuMemcpyDtoH_v2
 restore

; Synthetic 14B block. The ordinary weight table is idle in this mode.
; Slot 0=null, 1..10=workspace, 11..15=inputs and affine vectors,
; 16..29=launch constants, 30..39=FP16, 40..49=packed, 50..59=scales.
%define PD 5120
%define PF 13824
%define PC (512*PD*2)
%define slot(i) [rbx+8*(i)]
section .rodata
probe_sizes:
 dd -PD*2,-PD*2,-PD*2,-PD*2,-PD*2,-PF*2,-40*4,PC*2
 dd -PF,-(PF/32),PC,PF*4,PD*4,6*PD*4
probe_constants:
 dd 1,PD,PF,512,40,128,64,0x358637bd,0x3db504f3,3,9,17
; stage, kernel, grid X/Y, indices into the slot table.
; GEMMs encode the dense arguments followed by the two scale slots.
%macro pgemm 8
 db %1,0,%6,%5,%2,30+%3,%4,%5,%6,%7,16,%8,12
%if %3 = 9
 db 67,1
%elif %8 = 26
 db 15,1
%elif %8 = 27
 db 0,1
%else
 db 0,0
%endif
 db 10,50+%3
%endmacro
probe_ops:
 db 9,3,28,16, 1,2,17,23,0,0,64,14
 pgemm 0,2,0,3,28,17,17,16
 pgemm 1,2,1,4,28,17,17,16
 pgemm 2,2,2,5,28,17,17,16
 db 9,4,28,16, 3,3,17,23,13
 db 9,4,28,16, 4,4,17,23,13
 db 9,5,29,16, 3,3,60,61,29,20,22
 db 9,5,29,16, 4,4,60,61,29,20,22
 db 9,1,62,20, 3,4,5,2,7,28,28,20,21,24
 pgemm 3,2,3,1,28,17,17,26
 db 9,3,28,16, 1,2,17,23,13,12,0,0
 pgemm 4,2,4,3,28,17,17,16
 db 9,4,28,16, 3,3,17,23,13
 pgemm 5,11,5,8,19,17,17,16
 pgemm 5,11,6,63,19,17,17,16
 db 5,4,19,16, 8,8,17,23,13
 db 9,1,62,20, 3,8,63,2,7,28,19,20,21,24
 pgemm 6,2,7,1,28,17,17,27
 db 9,3,28,16, 1,2,17,23,0,0,66,65
 pgemm 7,2,8,6,28,18,17,25
 pgemm 8,6,9,1,28,17,18,26
probe_end:
section .bss
probe_args: resq 13
probe_rows: resq 11*11            ; fp16, mxfp4(5), mxfp8(5)
probe_host: resq 1
probe_ref: resq 1
probe_x: resq 1
section .text
probe_block:
 save
 call prepare_rope
 mov ebx,dit_weights
 mov rax,[rope_cos]
 mov slot(60),rax
 mov rax,[rope_sin]
 mov slot(61),rax
 mov eax,[seq]
 mov slot(28),rax
 lea ecx,[rax+63]
 shr ecx,6
 mov slot(62),rcx
 imul eax,PD/2
 mov slot(29),rax
 mov esi,probe_constants
 lea rdi,slot(16)
 mov ecx,12
.constants:
 lodsd
 stosq
 loop .constants
 mov ebp,1
.buffers:
 mov esi,[probe_sizes-4+rbp*4]
 test esi,esi
 jns .alloc
 neg esi
 mov eax,[seq]
 cmp ebp,9
 jb .scale
 cmp eax,512
 jae .scale
 mov eax,512
.scale:
 imul esi,eax
.alloc:
 lea rdi,[rbx+rbp*8]
 call alloc_gpu
 inc ebp
 cmp ebp,15
 jb .buffers
 mov rax,slot(8)
 add rax,PC
 mov slot(63),rax
 ; Reuse one host scratch mapping for generation and MX readback.
 mov esi,[seq]
 cmp esi,PD
 jae .large
 mov esi,PD
.large:
 imul esi,PF*2
 call allocate
 mov [probe_host],rax
 mov rdi,rax
 xor eax,eax
 mov ecx,PF
 rep stosd
 mov rdi,slot(12)
 mov edx,PF*4
 call .upload
 mov rdi,[probe_host]
 mov eax,0x3f800000
 mov ecx,PD
 rep stosd
 mov rdi,slot(13)
 mov edx,PD*4
 call .upload
 mov rdi,[probe_host]
 mov ecx,6*PD
 xor eax,eax
 rep stosd
 mov rdi,[probe_host]
 add rdi,2*PD*4
 mov eax,0x3e800000
 mov ecx,PD
 rep stosd
 add rdi,2*PD*4
 mov ecx,PD
 rep stosd
 mov rdi,slot(14)
 lea rax,[rdi+PD*4]
 mov slot(64),rax
 lea rax,[rdi+2*PD*4]
 mov slot(15),rax
 add rax,PD*4
 mov slot(65),rax
 add rax,PD*4
 mov slot(66),rax
 add rax,PD*4
 mov slot(67),rax
 mov edx,6*PD*4
 call .upload
 xor ebp,ebp
.weights:
 mov r12d,PD
 mov r13d,PD
 cmp ebp,8
 jb .square
 mov r12d,PF
 je .square
 xchg r12d,r13d
.square:
 mov r14d,r12d
 imul r14d,r13d
 lea rdi,[rbx+8*rbp+30*8]
 lea esi,[r14*2]
 call alloc_gpu
 mov ecx,r14d
 mov esi,0x2400                 ; 1/64, or 1/128 for K=13824
 cmp ebp,9
 jne .fill
 sub esi,0x400
.fill:
 call .random
 mov rdi,[rbx+8*rbp+30*8]
 lea edx,[r14*2]
 call .upload
 lea rdi,[rbx+8*rbp+40*8]
 mov esi,r14d
 shr esi,5
 imul esi,17
 call alloc_gpu
 mov rax,[rbx+8*rbp+40*8]
 mov edx,r14d
 shr edx,1
 add rax,rdx
 mov [rbx+8*rbp+50*8],rax
 mov edx,r13d
 add edx,1023
 shr edx,10
 gpu 22,r12d,1,edx,[rbx+8*rbp+30*8],[rbx+8*rbp+40*8],rax,r13
 lea rdi,[rbx+8*rbp+70*8]
 mov esi,r14d
 shr esi,5
 imul esi,33
 call alloc_gpu
 mov rax,[rbx+8*rbp+70*8]
 add rax,r14
 mov [rbx+8*rbp+80*8],rax
 mov edx,r13d
 add edx,1023
 shr edx,10
 gpu 24,r12d,1,edx,[rbx+8*rbp+30*8],[rbx+8*rbp+70*8],rax,r13
 inc ebp
 cmp ebp,10
 jb .weights
 mov ecx,PC/2
 mov esi,0x3c00
 call .random
 mov rdi,slot(11)
 mov edx,PC
 call .upload
 mov esi,[seq]
 imul esi,PD*2
 call allocate
 mov [probe_x],rax
 mov rdi,rax
 mov ecx,[seq]
 imul ecx,PD
 mov esi,0x3c00
 call .samples
 mov esi,[seq]
 imul rsi,(8*PD+PF)*2
 add rsi,2*PC
 call allocate
 mov [probe_ref],rax
 xor r15d,r15d
.mode:
 ; Warmup, uninterrupted whole-block timing, synchronized stage
 ; timings, then independent readback. Restore X before every run.
 xor r14d,r14d
.pass:
 mov qword [q_src],0
 mov rdi,slot(1)
 mov rsi,[probe_x]
 imul edx,[seq],PD*2
 cuda cuMemcpyHtoD_v2
 call probe_tick
 mov [stamp],rax
 mov r12d,probe_ops
 mov r13,[probe_ref]
.op:
 movzx ebp,byte [r12]
 imul ebp,88
 add ebp,probe_rows
 cmp r14d,2
 jne .decode
 call probe_tick
 mov [stamp],rax
.decode:
 movzx r8d,byte [r12+1]
 mov ecx,r8d
 shl ecx,5
 movzx ecx,byte [kernels+rcx+24]
 test r8d,r8d
 jnz .args
 mov ecx,13
.args:
 lea rsi,[r12+4]
 mov edi,probe_args
.unpack:
 movzx eax,byte [rsi]
 inc rsi
 mov rax,[rbx+rax*8]
 stosq
 loop .unpack
 mov rdi,r12
 mov r12,rsi
 movzx eax,byte [rdi+2]
 mov esi,[rbx+rax*8]
 movzx eax,byte [rdi+3]
 mov edx,[rbx+rax*8]
 movzx ecx,byte [rdi+5]
 mov edi,r8d
 test edi,edi
 jnz .other_clear
 test r15d,r15d
 jz .dense
 push rcx
 mov r8,[probe_args]
 mov r9d,[probe_args+24]
 mov ecx,[probe_args+40]
 cmp r8,[q_src]
 jne .probe_do_quant
 cmp r9d,[q_m]
 jne .probe_do_quant
 cmp ecx,[q_k]
 jne .probe_do_quant
 cmp r8,[probe_args+16]
 je .probe_do_quant
 pop rcx
 cmp r15d,2
 je .probe_mx8_cached
 mov rax,[rbx+rcx*8+10*8]
 mov [probe_args+8],rax
 mov edi,23
 jmp .mx_common
.probe_mx8_cached:
 mov rax,[rbx+rcx*8+40*8]
 mov [probe_args+8],rax
 mov rax,[rbx+rcx*8+50*8]
 mov [probe_args+96],rax
 mov edi,25
 jmp .mx_common
.probe_do_quant:
 cmp r8,[probe_args+16]
 je .probe_no_cache
 mov [q_src],r8
 mov [q_m],r9d
 mov [q_k],ecx
 jmp .probe_run_quant
.probe_no_cache:
 mov qword [q_src],0
.probe_run_quant:
 cmp r15d,2
 je .probe_mx8_q
 mov edx,[probe_args+40]
 add edx,1023
 shr edx,10
 gpu 22,[probe_args+24],1,edx,[probe_args],slot(9),slot(10),[probe_args+40]
 pop rcx
 mov rax,[rbx+rcx*8+10*8]
 mov [probe_args+8],rax
 cmp r14d,2
 jne .mx4_w
 call probe_tick
 sub rax,[stamp]
 add [rbp+16],rax
 add [probe_rows+10*88+16],rax
.mx4_w:
 mov edi,23
 jmp .mx_common
.probe_mx8_q:
 mov edx,[probe_args+40]
 add edx,1023
 shr edx,10
 gpu 24,[probe_args+24],1,edx,[probe_args],slot(9),slot(10),[probe_args+40]
 pop rcx
 mov rax,[rbx+rcx*8+40*8]
 mov [probe_args+8],rax
 mov rax,[rbx+rcx*8+50*8]
 mov [probe_args+96],rax
 cmp r14d,2
 jne .mx8_w
 call probe_tick
 sub rax,[stamp]
 add [rbp+56],rax
 add [probe_rows+10*88+56],rax
.mx8_w:
 mov edi,25
.mx_common:
 mov rax,slot(9)
 mov [probe_args],rax
 mov esi,[probe_args+32]
 mov edx,[probe_args+24]
.dense:
 shr esi,7
 add edx,127
 shr edx,7
 jmp .launch
.other_clear:
 mov qword [q_src],0
.other:
 cmp edi,5
 jne .launch
 shr esi,8
.launch:
 mov eax,probe_args
 call probe_launch
 cmp r14d,2
 jb .next
 ja .check
 call probe_tick
 sub rax,[stamp]
 mov edx,0
 cmp r15d,1
 je .t_mx4
 jb .t_add
 mov edx,48
 jmp .t_add
.t_mx4:
 mov edx,8
.t_add:
 add [rbp+rdx],rax
 jmp .next
.check:
 cmp ebp,probe_rows+9*88
 mov rsi,[probe_args+16]
 jne .projection
 cmp rsi,slot(63)
 jne .next
 mov rsi,slot(2)
.projection:
 imul edx,[seq],PD*2
 cmp ebp,probe_rows+5*88
 jne .ff
 cmp rsi,PD
 jne .next
 mov rsi,slot(8)
 mov edx,2*PC
.ff:
 cmp ebp,probe_rows+7*88
 jne .snapshot
 imul edx,[seq],PF*2
.snapshot:
 call probe_compare
.next:
 cmp r12d,probe_end
 jb .op
 cmp r14d,1
 jne .advance
 call probe_tick
 sub rax,[stamp]
 mov edx,0
 cmp r15d,1
 je .tot_mx4
 jb .tot_store
 mov edx,48
 jmp .tot_store
.tot_mx4:
 mov edx,8
.tot_store:
 mov [probe_rows+10*88+rdx],rax
.advance:
 inc r14d
 cmp r14d,4
 jb .pass
 inc r15d
 cmp r15d,3
 jb .mode
 ; Release owning slots only. Scales and modulation slices are aliases.
 mov ebp,1
.release:
 mov rdi,[rbx+rbp*8]
 cuda cuMemFree_v2
 inc ebp
 cmp ebp,15
 jne .packed
 mov ebp,30
.packed:
 cmp ebp,50
 jne .rope
 mov ebp,60
.rope:
 cmp ebp,62
 jne .mx8_rel
 mov ebp,70
.mx8_rel:
 cmp ebp,80
 jb .release
 call probe_print
 restore
.upload:
 mov rsi,[probe_host]
 sub rsp,8
 cuda cuMemcpyHtoD_v2
 add rsp,8
 ret
.random:
 mov rdi,[probe_host]
.samples:
 mov edx,[rng_state]
.sample:
 imul edx,1664525
 add edx,1013904223
 mov eax,edx
 shr eax,16
 ; Signed near-unit samples with mantissa variation. Neither weights
 ; nor inputs are restricted to values exactly representable in FP4.
 and eax,0x803f
 or eax,esi
 stosw
 dec ecx
 jnz .sample
 mov [rng_state],edx
 ret
probe_tick:
 sub rsp,8
 cuda cuCtxSynchronize
 add rsp,8
 jmp now
probe_launch:
 push rbp
 mov rbp,rsp
 jmp launch_args

; FP16 snapshots follow execution order. Compare all elements in FP64.
probe_compare:
 push rdx
 mov rdi,r13
 test r15d,r15d
 jz .copy
 mov rdi,[probe_host]
.copy:
 cuda cuMemcpyDtoH_v2
 pop rcx
 test r15d,r15d
 jnz .compare
 add r13,rcx
 ret
.compare:
 mov rsi,[probe_host]
 vxorpd ymm0,ymm0,ymm0
 vxorpd ymm1,ymm1,ymm1
 vxorpd ymm2,ymm2,ymm2
 vxorpd ymm3,ymm3,ymm3
.loop:
 vcvtph2ps xmm4,[r13]
 vcvtph2ps xmm5,[rsi]
 vcvtps2pd ymm4,xmm4
 vcvtps2pd ymm5,xmm5
 vfmadd231pd ymm0,ymm4,ymm4
 vfmadd231pd ymm1,ymm5,ymm5
 vfmadd231pd ymm2,ymm4,ymm5
 vsubpd ymm4,ymm4,ymm5
 vpsllq ymm4,ymm4,1
 vpsrlq ymm4,ymm4,1
 vmaxpd ymm3,ymm3,ymm4
 add r13,8
 add rsi,8
 sub ecx,8
 jnz .loop
 %assign i 0
 %rep 4
 vextractf128 xmm6,ymm%+i,1
 %if i < 3
 vaddpd xmm%+i,xmm%+i,xmm6
 vhaddpd xmm%+i,xmm%+i,xmm%+i
 %else
 vmaxpd xmm3,xmm3,xmm6
 vpermilpd xmm6,xmm3,1
 vmaxsd xmm3,xmm3,xmm6
 %endif
 %assign i i+1
 %endrep
 vzeroupper
 mulsd xmm0,xmm1
 sqrtsd xmm0,xmm0
 divsd xmm2,xmm0
 call probe_fixed
 mov edx,32
 cmp r15d,2
 jne .store_cos
 mov edx,72
.store_cos:
 mov [rbp+rdx],rax
 movapd xmm2,xmm3
 call probe_fixed
 mov [rbp+rdx+8],rax
 ret
probe_fixed:
 mulsd xmm2,[thousand]
 mulsd xmm2,[thousand]
 cvtsd2si rax,xmm2
 test rax,rax
 js fatal
 ret

; Decimal MB. FP16 global matrices (patch, text, time, head), FP32
; biases, modulation, affine and RMS vectors. Only block matrices pack.
%define PM (40*(8*PD*PD+2*PD*PF))
%define PG (2*PD*(64+4096+PD+256+PD+6*PD+64)+4*(13*PD+64+40*(21*PD+PF)))
%define PW16 (PG+PM*2)
%define PW4 (PG+PM/32*17)
%define PW8 (PG+PM/32*33)
section .rodata
probe_header: db "probe_14b frames=",0," height=",0," width=",0," seq=",0
 db " dim=5120 ffn=13824 heads=40 head_dim=128 txt_len=512",0
probe_names: db "self_q",0,"self_k",0,"self_v",0,"self_o",0,"cross_q",0,"cross_kv",0,"cross_o",0,"ffn_up",0,"ffn_down",0,"norm_rope_attn",0,"block_total",0
probe_stage: db "stage=",0
probe_fields: db " fp16_ms=",0," mxfp4_ms=",0," quant_ms=",0," speedup=",0," cos_sim=",0," max_abs_err=",0," mxfp8_ms=",0," mxfp8_quant_ms=",0," mxfp8_speedup=",0," mxfp8_cos_sim=",0," mxfp8_max_abs_err=",0
probe_forecast: db "forecast_14b layers=40 steps=4 step_fp16_ms=",0," step_mxfp4_ms=",0," dit4_fp16_ms=",0," dit4_mxfp4_ms=",0," speedup=",0," step_mxfp8_ms=",0," dit4_mxfp8_ms=",0," mxfp8_speedup=",0," cross_kv_per_step=1",0
probe_memory: db "vram_14b weights_fp16_mb=",0," weights_mxfp4_mb=",0," weights_mxfp8_mb=",0," kv_act_scratch_mb=",0," total_fp16_mb=",0," total_mxfp4_mb=",0," total_mxfp8_mb=",0," headroom_32gib_mxfp4_mb=",0," headroom_32gib_mxfp8_mb=",0,0
section .text
probe_print:
 mov edi,line
 mov esi,probe_header
%macro pvalue 2
 mov eax,[%1]
 call %2
%endmacro
 pvalue frames,metric
 pvalue height,metric
 pvalue pixels_w,metric
 pvalue seq,metric
 call .finish
 mov ebp,probe_rows
 mov r12d,probe_names
 ; FFN down includes the gated residual, hence its full output is X.
 movups xmm0,[rbp+8*88+32]
 movups [rbp+10*88+32],xmm0
 movups xmm0,[rbp+8*88+72]
 movups [rbp+10*88+72],xmm0
.row:
 mov edi,line
 mov esi,probe_stage
 call copy_string
 dec rdi
 mov rsi,r12
 call copy_string
 dec rdi
 mov r12,rsi
 mov esi,probe_fields
 cvtsi2sd xmm2,qword [rbp]
 cvtsi2sd xmm0,qword [rbp+8]
 divsd xmm2,xmm0
 call probe_fixed
 mov [rbp+24],rax
 cvtsi2sd xmm2,qword [rbp]
 cvtsi2sd xmm0,qword [rbp+48]
 divsd xmm2,xmm0
 call probe_fixed
 mov [rbp+64],rax
 mov r13d,11
.field:
 mov rax,[rbp]
 call .value
 add rbp,8
 dec r13d
 jnz .field
 call print_line
 cmp ebp,probe_rows+11*88
 jb .row
 mov edi,line
 mov esi,probe_forecast
 imul rax,[rbp-88],40
 call .value
 imul rax,[rbp-80],40
 call .value
 imul rax,[rbp-88],160
 call .value
 imul rax,[rbp-80],160
 call .value
 mov rax,[rbp-64]
 call .value
 imul rax,[rbp-40],40
 call .value
 imul rax,[rbp-40],160
 call .value
 mov rax,[rbp-24]
 call .value
 call .finish
 mov edi,line
 mov esi,probe_memory
 mov rax,PW16
 call .value
 mov rax,PW4
 call .value
 mov rax,PW8
 call .value
 ; Five token buffers, FFN, LSE, RoPE, packed activation + scales,
 ; 40 cached KV pairs, context, prompt, modulation and time scratch.
 mov ebp,[seq]
 imul rbp,5*PD*2+40*4+64*16+2*64*4
 add rbp,81*PC+512*4096*4+13*PD*4+4*8
 ; Match allocate_dit for dx0 (at least 128 floats) and work.
 imul eax,[seq],64
 mov edx,128
 cmp eax,edx
 cmova edx,eax
 lea rbp,[rbp+rdx*4]
 mov edx,512*4096
 cmp eax,edx
 cmova edx,eax
 lea rbp,[rbp+rdx*4]
 mov eax,[seq]
 cmp eax,512
 jae .scratch
 mov eax,512
.scratch:
 imul rax,PF*2+PF/32*33
 add rbp,rax
 mov r14,rbp
 mov rax,r14
 call .value
 mov rax,PW16
 add rax,r14
 call .value
 mov rax,PW4
 add rax,r14
 mov r15,rax
 call .value
 mov rax,PW8
 add rax,r14
 mov rbx,rax
 call .value
 mov rax,1<<35
 sub rax,r15
 call .value
 mov rax,1<<35
 sub rax,rbx
 call .value
.finish:
 call copy_string
 dec rdi
 jmp print_line
.value:
 push rsi
 call duration
 pop rsi
.skip:
 lodsb
 test al,al
 jnz .skip
 ret
