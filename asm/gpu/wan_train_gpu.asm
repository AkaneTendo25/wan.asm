; Contiguous master/gradient arrays follow the same A,B order as the file.
; Descriptor: half A,B, float dA,dB, input/output widths, WBIN id.
section .bss
alignb 8
adapters: resb 48*2560
tr_data: resq 1
tr_bytes: resq 1
tr_stride: resq 1
tr_state: resq 1
tr_seed: resq 1
nv_seed: resd 1
nv_key: resd 1
nv_aq: resq 1
nv_as: resq 1
nv_amax_a: resq 1
nv_wt_q: resq 1
nv_wt_s: resq 1
tr_host: resq 1
tr_master: resq 1
tr_half: resq 1
tr_grad: resq 1
tr_m: resq 1
tr_v: resq 1
tr_ckpt: resq 1
tr_x0: resq 1
tr_eps: resq 1
tr_stats: resq 1
tr_time: resq 1
tr_noise: resq 1
tr_loss: resd 1
tr_norm: resd 1
tr_t: resd 1
tr_count: resd 1
tr_step: resd 1
tr_scale: resd 1
tr_clip: resd 1
tr_bc1: resd 1
tr_bc2: resd 1
tr_rows: resd 1
tr_in: resd 1
tr_out: resd 1
tr_num: resd 1
tr_total: resd 1
tr_ff: resd 1
alignb 8
tr_src: resq 1
tr_dst: resq 1
tr_gate: resq 1
tr_res: resq 1
tr_a: resq 1
tr_b: resq 1
tr_da: resq 1
tr_db: resq 1
tr_dy: resq 1
tr_base: resq 1
tr_delta: resq 1
tr_low: resq 1
tr_tmp: resq 1
tr_gradx: resq 1
tr_sum: resq 1
tr_part: resq 1
tr_dff: resq 1
tr_pre: resq 1
tr_mid: resq 2
tr_normed: resq 3
tr_q: resq 2
tr_k: resq 2
tr_vv: resq 2
tr_qraw: resq 2
tr_kraw: resq 2
tr_o: resq 2
tr_lse: resq 2
tr_dq: resq 1
tr_dk: resq 1
tr_dv: resq 1
tr_dot: resq 1
tr_do: resq 1
tr_start: resq 1
tr_order: resq 1
tr_shuf_state: resq 1
tr_cur_lr: resd 1
tr_ckpt_path: resb 512
section .data
tr_rank: dd 16
tr_alpha: dd 16.0
tr_lr: dd 0.0002
tr_decay: dd 0.01
tr_limit: dd 1.0
tr_shift: dd 3.0
tr_iters: dd 1
tr_save_every: dd 0
tr_warmup: dd 0
tr_p1: dd 1.0
tr_p2: dd 1.0
section .rodata
tr_beta1: dd 0.9
tr_beta2: dd 0.999
tr_epsilon: dd 1.0e-8
tr_million: dd 1000000.0
tr_ids: db 1,3,5,7,13,15,17,19,23,25
tr_loss_label: db "loss_e6=",0
tr_gnorm_label: db "grad_norm_e6=",0
tr_time_label: db "train_step_us=",0
nv_ptx_label: db "ptx_modules_loaded=",0
tr_step_infix: db "_step",0
tr_st_ext: db ".safetensors",0
tr_factor: dq 0.00000000023283064365386962890625
section .text
train_header:
 save
 mov rsi,[arg_data]
 call map_file
 cmp rdx,64
 jb fatal
 mov rcx,'WANDAT01'
 cmp [rax],rcx
 jne fatal
 cmp dword [rax+8],1
 jne fatal
 cmp dword [rax+12],0
 je fatal
 mov ecx,[length]
 cmp [rax+28],ecx
 jne fatal
 mov ecx,[textdim]
 cmp [rax+32],ecx
 jne fatal
 mov [tr_data],rax
 mov [tr_bytes],rdx
%assign off 16
%rep 3
 mov ecx,[rax+off]
 dec ecx
 cmp ecx,8191
 ja fatal
 inc ecx
 mov [frames+off-16],ecx
%assign off off+4
%endrep
 restore

; xorshift64* uniform in (0,1], returned on the x87 stack.
tr_uniform:
 mov rax,[tr_state]
 mov rdx,rax
 shr rdx,12
 xor rax,rdx
 mov rdx,rax
 shl rdx,25
 xor rax,rdx
 mov rdx,rax
 shr rdx,27
 xor rax,rdx
 mov [tr_state],rax
 mov rdx,2685821657736338717
 imul rax,rdx
 shr rax,32
 inc rax
 push rax
 fild qword [rsp]
 add rsp,8
 fmul qword [tr_factor]
 ret

tr_normal:
 call tr_uniform
 fldln2
 fxch
 fyl2x
 fadd st0,st0
 fchs
 fsqrt
 call tr_uniform
 fldpi
 fmulp
 fadd st0,st0
 fsincos
 fmul st0,st2
 fxch
 fmulp st2,st0
 ret

%macro tr_clear 2
 mov rdi,[%1]
 xor esi,esi
 mov edx,%2
 checked wan_gpu_memset32
%endmacro
%macro tr_copy 3
 mov rdi,%1
 mov rsi,%2
 mov edx,%3
 shl rdx,1
 checked wan_gpu_dtod
%endmacro

train_gpu:
 save
 mov rax,[arg_w8a8]
 or rax,[arg_lora]
 or rax,[arg_decode_only]
 or rax,[arg_dmd]
 jnz fatal
 mov rax,[arg_flow]
 or rax,[arg_block]
 jz .regular
 cmp qword [arg_after],0
 jne fatal
 cmp qword [arg_grads],0
 je fatal
 jmp .validate
.regular:
 cmp qword [arg_save],0
 je fatal
.validate:
 mov eax,[seq]
 or eax,[length]
 or eax,[textdim]
 test eax,7
 jnz fatal
 mov eax,[textdim]
 imul eax,[length]
 jo fatal
 add eax,[latent_count]
 jc fatal
 shl rax,1
 mov [tr_stride],rax
 mov rcx,[tr_data]
 mov ecx,[rcx+12]
 imul rax,rcx
 jo fatal
 add rax,64
 cmp rax,[tr_bytes]
 jne fatal
%macro tr_number 2
 mov rsi,[%1]
 test rsi,rsi
 jz %%done
 call number
 test eax,eax
 jz fatal
 mov [%2],eax
%%done:
%endmacro
 tr_number arg_rank,tr_rank
 tr_number arg_iterations,tr_iters
 tr_number arg_save_every,tr_save_every
 tr_number arg_warmup,tr_warmup
 cmp dword [tr_rank],128
 ja fatal
 test dword [tr_rank],7
 jnz fatal
 decimal_arg arg_alpha,tr_alpha
 decimal_arg arg_lr,tr_lr
 decimal_arg arg_decay,tr_decay
 decimal_arg arg_clip,tr_limit
 decimal_arg arg_shift,tr_shift
%macro positive 1
 cmp dword [%1],0
 je fatal
 cmp dword [%1],0x7f800000
 jae fatal
%endmacro
 positive tr_alpha
 positive tr_lr
 positive tr_shift
 cmp dword [tr_decay],0x7f800000
 jae fatal
 cmp dword [tr_limit],0x7f800000
 jae fatal
 movss xmm0,[tr_alpha]
 cvtsi2ss xmm1,dword [tr_rank]
 divss xmm0,xmm1
 movss [tr_scale],xmm0
 mov eax,1337
 mov rsi,[arg_seed]
 test rsi,rsi
 jz .seed
 call number
.seed:
 mov [nv_seed],eax
 inc rax
 mov [tr_state],rax
 mov rcx,0x9e3779b97f4a7c15
 xor rax,rcx
 mov [tr_shuf_state],rax
 cmp qword [arg_shuffle],0
 je .no_shuf
 mov rbx,[tr_data]
 mov esi,[rbx+12]
 call reserve
 mov [tr_order],rax
 mov ecx,[rbx+12]
 xor edx,edx
.init_ord:
 mov [rax+rdx*4],edx
 inc edx
 cmp edx,ecx
 jb .init_ord
.no_shuf:
 mov esi,[latent_count]
 call reserve
 mov [latent],rax
 mov [tr_noise],rax
 call prepare_gpu
 call prepare_dit
 cmp qword [arg_block],0
 je .all
 mov dword [layers],1
.all:
 call tr_allocate
 call tr_initialize
 cmp qword [arg_qlora_nvfp4],0
 je .initialized
 call wan_gpu_ptx_modules_loaded
 address rsi,nv_ptx_label
 call report
.initialized:
 mov rsi,[arg_block]
 test rsi,rsi
 jnz .replay
 mov rsi,[arg_flow]
 test rsi,rsi
 jz .normal
.replay:
 call tr_replay
 jmp .done
.normal:
 checked wan_gpu_sync
.step:
 call now
 mov [tr_start],rax
 call tr_sample
 call tr_forward
 call tr_backward
 call tr_update
 call tr_dump
 checked wan_gpu_sync
 call now
 sub rax,[tr_start]
 address rsi,tr_time_label
 call report
 movss xmm0,[tr_loss]
 mulss xmm0,[tr_million]
 cvtss2si rax,xmm0
 address rsi,tr_loss_label
 call report
 sqrtss xmm0,[tr_norm]
 mulss xmm0,[tr_million]
 cvtss2si rax,xmm0
 address rsi,tr_gnorm_label
 call report
 inc dword [tr_step]
 mov eax,[tr_step]
 cmp eax,[tr_iters]
 jae .done_steps
 mov ecx,[tr_save_every]
 test ecx,ecx
 jz .step
 xor edx,edx
 div ecx
 test edx,edx
 jnz .step
 call tr_save_ckpt
 jmp .step
.done_steps:
 call save_adapter
 cmp qword [arg_after],0
 je .done
 measure begin
 address r15,adapters
 mov ebx,[tr_total]
.merge:
 mov ebp,[r15+40]
 mov eax,[r15+32]
 or eax,[r15+36]
 test eax,63
 jnz .generic
 test dword [tr_rank],15
 jnz .generic
 mov r8d,[r15+36]
 shr r8d,6
 gpu lora_hot_merge_fp16,[r15+32],64,r8d,[r15+8],[r15],slot_at(g_weights,rbp*8),[r15+36],[r15+32],[tr_rank],[tr_scale],0
 jmp .advance
.generic:
 mov rdi,[tr_base]
 mov esi,[tr_scale]
 mov edx,[r15+32]
 checked wan_gpu_memset32
 mov r8d,[r15+36]
 add r8d,127
 shr r8d,7
 gpu gemm_fp16,[r15+32],128,r8d,[r15+8],[r15],slot_at(g_weights,rbp*8),[r15+36],[r15+32],[tr_rank],0,8,0,[tr_base],slot_at(g_weights,rbp*8)
.advance:
 add r15,48
 dec ebx
 jnz .merge
 checked wan_gpu_sync
 measure t_apply
.done:
 restore

tr_allocate:
 save
 mov eax,[layers]
 imul eax,10
 mov [tr_total],eax
 mov eax,[dim]
 imul eax,18
 mov ecx,[hidden]
 lea eax,[rax+rcx*2]
 imul eax,[tr_rank]
 jo fatal
 imul eax,[layers]
 jo fatal
 cmp eax,0x3fffffff
 ja fatal
 mov [tr_count],eax
 mov esi,eax
 call reserve
 mov [tr_host],rax
%macro tr_alloc 2-3 4
 device_buf %1,[%2],%3
%endmacro
 tr_alloc tr_master,tr_count
 tr_alloc tr_half,tr_count,2
 tr_alloc tr_grad,tr_count
 tr_alloc tr_m,tr_count
 tr_alloc tr_v,tr_count
 tr_clear tr_m,[tr_count]
 tr_clear tr_v,[tr_count]
 tr_alloc tr_x0,latent_count,2
 tr_alloc tr_eps,latent_count
 device_buf tr_stats,8
 mov ebx,[layers]
 shl ebx,1
 device_buf tr_ckpt,[elements],ebx
 mov ebx,[seq]
 cmp ebx,[length]
 cmovb ebx,[length]
 cmp qword [arg_qlora_nvfp4],0
 je .dense
 ; Both orientations use rows of ceil(K/64) tiles (32 q + 4 s).
 mov ebp,[hidden]
 cmp ebp,[dim]
 cmovb ebp,[dim]
 add ebp,63
 shr ebp,6
 mov r12d,ebp
 imul r12d,ebx
 jo fatal
 device_buf nv_aq,r12d,32
 device_buf nv_as,r12d,4
 device_buf nv_amax_a,4
 mov r12d,[dim]
 imul r12d,ebp
 jo fatal
 mov eax,[dim]
 add eax,63
 shr eax,6
 imul eax,[hidden]
 jo fatal
 cmp r12d,eax
 cmovb r12d,eax
 device_buf nv_wt_q,r12d,32
 device_buf nv_wt_s,r12d,4
.dense:
 mov ebp,ebx
 imul ebp,[dim]
 jo fatal
 mov eax,[seq]
 imul eax,[hidden]
 jo fatal
 mov [tr_ff],eax
 cmp eax,ebp
 cmovb eax,ebp
 mov [tr_num],eax
 tr_alloc tr_base,tr_num
 tr_alloc tr_delta,tr_num
 cmp dword [hidden],256
 ja .wide
 tr_alloc tr_tmp,tr_num
 jmp .scratch
.wide:
 tr_alloc tr_tmp,tr_num,2
.scratch:
 tr_alloc tr_pre,tr_ff,2
 tr_alloc tr_dff,tr_ff
 imul ebx,[tr_rank]
 device_buf tr_low,ebx,4
 tr_alloc tr_gradx,elements
 tr_alloc tr_sum,elements
 tr_alloc tr_part,elements
 tr_alloc tr_dot,elements
 tr_alloc tr_do,elements,2
 tr_alloc tr_dq,elements
 device_buf tr_dk,ebp,4
 device_buf tr_dv,ebp,4
 tr_alloc tr_normed+16,elements,2
%assign off 0
%rep 2
 tr_alloc tr_mid+off,elements,2
 tr_alloc tr_normed+off,elements,2
 tr_alloc tr_q+off,elements,2
 tr_alloc tr_qraw+off,elements,2
 tr_alloc tr_o+off,elements,2
 tr_alloc tr_lse+off,elements,1
 device_buf tr_k+off,ebp,2
 device_buf tr_kraw+off,ebp,2
 device_buf tr_vv+off,ebp,2
%assign off off+8
%endrep
 restore

tr_initialize:
 save
 address r15,adapters
 mov rdi,[tr_host]
 xor ebx,ebx
 mov r14d,1000
.layer:
 xor r12d,r12d
.matrix:
 with_table tr_ids, movzx eax,byte [tbl+r12]
 add eax,r14d
 mov [r15+40],eax
 mov eax,[dim]
 mov ecx,[hidden]
 mov edx,eax
 cmp r12d,8
 cmove edx,ecx
 cmp r12d,9
 cmove eax,ecx
 mov [r15+32],eax
 mov [r15+36],edx
 cvtsi2ss xmm1,eax
 sqrtss xmm1,xmm1
 movss xmm2,[unit]
 divss xmm2,xmm1
 imul eax,[tr_rank]
 mov ecx,eax
 mov rsi,rdi
 sub rsi,[tr_host]
 mov rax,[tr_grad]
 add rax,rsi
 mov [r15+16],rax
 lea rax,[rax+rcx*4]
 mov [r15+24],rax
 shr rsi,1
 add rsi,[tr_half]
 mov [r15],rsi
 lea rsi,[rsi+rcx*2]
 mov [r15+8],rsi
.uniform:
 call tr_uniform
 fstp dword [rdi]
 movss xmm0,[rdi]
 addss xmm0,xmm0
 subss xmm0,[unit]
 mulss xmm0,xmm2
 movss [rdi],xmm0
 add rdi,4
 dec ecx
 jnz .uniform
 mov eax,[r15+36]
 imul eax,[tr_rank]
 lea rdi,[rdi+rax*4]
 add r15,48
 inc r12d
 cmp r12d,10
 jb .matrix
 add r14d,64
 inc ebx
 cmp ebx,[layers]
 jb .layer
 mov rdi,[tr_master]
 mov rsi,[tr_host]
 mov edx,[tr_count]
 shl rdx,2
 checked wan_gpu_htod
 gpu f32_to_f16,[tr_count],256,1,[tr_master],[tr_half],[tr_count]
 mov rax,[tr_state]
 mov [tr_seed],rax
 restore

tr_sample:
 save
 mov rsi,[tr_data]
 mov eax,[tr_step]
 xor edx,edx
 div dword [rsi+12]
 cmp qword [arg_fixed],0
 je .maybe_shuf
 mov rax,[tr_seed]
 mov [tr_state],rax
 xor edx,edx
 jmp .clip
.maybe_shuf:
 cmp qword [arg_shuffle],0
 je .clip
 test edx,edx
 jnz .pick_shuf
 call tr_shuffle_order
 xor edx,edx
.pick_shuf:
 mov rax,[tr_order]
 mov edx,[rax+rdx*4]
.clip:
 imul rdx,[tr_stride]
 lea r12,[rsi+rdx+64]
 mov rdi,[tr_x0]
 mov rsi,r12
 mov edx,[latent_count]
 shl rdx,1
 add r12,rdx
 checked wan_gpu_htod
 mov rdi,[dtext]
 mov rsi,r12
 mov edx,[text_count]
 shl rdx,1
 checked wan_gpu_htod
 linear_gpu dtext,ffn,2,[length],[textdim],[dim],3
 linear_gpu ffn,dctx,4,[length],[dim],[dim],1
 call tr_normal
 fstp st1
 ; t = shift / (shift + exp(-normal))
 fchs
 fldl2e
 fmulp
 fld st0
 frndint
 fxch
 fsub st0,st1
 f2xm1
 fld1
 faddp
 fscale
 fstp st1
 fld dword [tr_shift]
 fadd st1,st0
 fdivrp
 fst dword [tr_t]
 fmul qword [thousand]
 fstp qword [tr_time]
 mov rdi,[dtimes]
 address rsi,tr_time
 mov edx,8
 checked wan_gpu_htod
 mov rdi,[tr_noise]
 mov ecx,[latent_count]
.noise:
 call tr_normal
 fstp dword [rdi]
 fstp dword [rdi+4]
 add rdi,8
 sub ecx,2
 jnz .noise
 mov rdi,[tr_eps]
 mov rsi,[tr_noise]
 mov edx,[latent_count]
 shl rdx,2
 checked wan_gpu_htod
 tr_clear tr_stats,2
 gpu flow_matching_loss_bwd,[latent_count],256,1,[tr_x0],[tr_eps],0,[dz],0,0,[latent_count],[tr_t]
 restore

; Matrix products all accumulate in FP32. Keep parameter gradients in FP32.
%macro tr_gemm 7-9 32,0
 mov r9d,%4
 add r9d,127
 shr r9d,7
 gpu gemm_fp16,%5,128,r9d,%1,%2,%3,%4,%5,%6,%7,%8,%9,0,0
%endmacro

; r15 points to this layer's ten adapters, r12 selects one projection.
tr_select:
 imul rax,r12,48
 add rax,r15
 mov ebp,[rax+40]
 mov ecx,[rax+32]
 mov [tr_in],ecx
 mov ecx,[rax+36]
 mov [tr_out],ecx
 mov ecx,[seq]
 cmp r12d,5
 je .context
 cmp r12d,6
 jne .rows
.context:
 mov ecx,[length]
.rows:
 mov [tr_rows],ecx
 vmovdqu ymm0,[rax]
 vmovdqu [tr_a],ymm0
 ret

; Quantize FP16 X or FP32 gated dY. The default stream serializes
; the reductions, repack and GEMM before the next projection reuses storage.
%macro nv_grid 1
 mov r9d,[%1]
 add r9d,63
 shr r9d,6
 add r9d,r9d
%endmacro
%macro nv_product 6
 mov r9d,[tr_rows]
 add r9d,15
 shr r9d,4
 gpu gemm_nvfp4_nt,[%1],8,r9d,[nv_aq],%3,[tr_base],[tr_rows],[%1],[%2],1,%4,%5,0,0,[nv_as],%6,[nv_amax_a],slot_at(amax_w,rbp*8)
%endmacro

tr_nv_grad:
 save
 mov rax,[tr_dy]
 cmp qword [tr_gate],0
 je .ready
 ; tr_delta is free until the subsequent LoRA dX product.
 mov r8d,[tr_rows]
 imul r8d,[tr_out]
 gpu train_mix,r8d,256,1,[tr_dy],0,[tr_delta],r8,[unit],1,[tr_gate],[dim],0
 mov rax,[tr_delta]
.ready:
 mov r13,rax
 tr_clear nv_amax_a,1
 ; WBIN id encodes layer and projection. Step is the other Philox word.
 imul eax,ebp,0x9e3779b9
 xor eax,[nv_seed]
 mov [nv_key],eax
%assign nv_flags 3
%rep 2
 nv_grid tr_out
 gpu quant_grad_nvfp4_sr,[tr_rows],1,r9d,r13,[nv_aq],[nv_as],[tr_out],[nv_amax_a],nv_flags,[nv_key],[tr_step]
%assign nv_flags 1
%endrep
 nv_grid tr_out
 gpu repack_nvfp4_t,[tr_in],32,r9d,slot_at(quant_w,rbp*8),slot_at(scale_w,rbp*8),[nv_wt_q],[nv_wt_s],[tr_out],[tr_in]
 nv_product tr_in,tr_out,[nv_wt_q],32,0,[nv_wt_s]
 restore

; y = (x W^T + bias) + scale (x A^T) B^T, then optional residual.
tr_project:
 save
 call tr_select
 cmp qword [arg_qlora_nvfp4],0
 je .dense
 tr_clear nv_amax_a,1
%assign nv_flags 2
%rep 2
 nv_grid tr_in
 gpu quant_act_nvfp4,[tr_rows],1,r9d,[tr_src],[nv_aq],[nv_as],[tr_in],[nv_amax_a],nv_flags
%assign nv_flags 0
%endrep
 nv_product tr_out,tr_in,slot_at(quant_w,rbp*8),33,slot_at(g_weights,rbp*8+8),slot_at(scale_w,rbp*8)
 jmp .lora
.dense:
 tr_gemm [tr_src],slot_at(g_weights,rbp*8),[tr_base],[tr_rows],[tr_out],[tr_in],1,33,slot_at(g_weights,rbp*8+8)
.lora:
 tr_gemm [tr_src],[tr_a],[tr_low],[tr_rows],[tr_rank],[tr_in],1,0
 tr_gemm [tr_low],[tr_b],[tr_delta],[tr_rows],[tr_out],[tr_rank],1
 mov r8d,[tr_rows]
 imul r8d,[tr_out]
 xor r9d,r9d
 cmp qword [tr_res],0
 je .combine
 mov r9d,4
.combine:
 gpu train_mix,r8d,256,1,[tr_base],[tr_delta],[tr_dst],r8,[tr_scale],r9,[tr_gate],[dim],[tr_res]
 restore

%macro tr_linear 3-5 0,0
 mov r12d,%1
 mov rax,[%2]
 mov [tr_src],rax
 mov rax,[%3]
 mov [tr_dst],rax
 mov rax,%4
 mov [tr_gate],rax
 mov rax,%5
 mov [tr_res],rax
 call tr_project
%endmacro

; Backpropagate without materializing the frozen weight gradient.
; dB = (s*dY)^T (XA^T), dA = (s*dY B)^T X.
tr_linear_grad:
 save
 call tr_select
 mov r8d,[tr_rows]
 imul r8d,[tr_out]
 ; For narrow projections, preserve FP32 dY and master weights through
 ; both low-rank products. Wide projections use tensor cores below.
 cmp dword [hidden],256
 ja .wide
 gpu train_mix,r8d,256,1,[tr_dy],0,[tr_tmp],r8,[unit],1,[tr_gate],[dim],0
 mov r13,[tr_master]
 sub r13,[tr_grad]
 mov rbx,[tr_da]
 add rbx,r13
 add r13,[tr_db]
 gpu train_small,[tr_rank],128,[tr_rows],[tr_src],rbx,[tr_low],[tr_rows],[tr_rank],[tr_in],9
 gpu train_small,[tr_rank],128,[tr_out],[tr_tmp],[tr_low],[tr_db],[tr_out],[tr_rank],[tr_rows],4
 gpu train_small,[tr_rank],128,[tr_rows],[tr_tmp],r13,[tr_low],[tr_rows],[tr_rank],[tr_out],0
 gpu train_small,[tr_in],128,[tr_rank],[tr_low],[tr_src],[tr_da],[tr_rank],[tr_in],[tr_rows],6
 cmp qword [tr_dst],0
 je .done
 cmp qword [arg_qlora_nvfp4],0
 je .dense
 call tr_nv_grad
 jmp .lora
.dense:
 gpu train_small,[tr_in],128,[tr_rows],[tr_tmp],slot_at(g_weights,rbp*8),[tr_base],[tr_rows],[tr_in],[tr_out],2
.lora:
 gpu train_small,[tr_in],128,[tr_rows],[tr_low],rbx,[tr_delta],[tr_rows],[tr_in],[tr_rank],0
 jmp .combine
.wide:
 gpu train_mix,r8d,256,1,[tr_dy],0,[tr_tmp],r8,[unit],0,[tr_gate],[dim],0
 cmp qword [tr_dst],0
 je .params
 cmp qword [arg_qlora_nvfp4],0
 je .wide_dense
 call tr_nv_grad
 jmp .params
.wide_dense:
 tr_gemm [tr_tmp],slot_at(g_weights,rbp*8),[tr_base],[tr_rows],[tr_in],[tr_out],0
.params:
 tr_gemm [tr_src],[tr_a],[tr_low],[tr_rows],[tr_rank],[tr_in],1,0
 tr_gemm [tr_tmp],[tr_low],[tr_db],[tr_out],[tr_rank],[tr_rows],2
 tr_gemm [tr_tmp],[tr_b],[tr_low],[tr_rows],[tr_rank],[tr_out],0,0
 tr_gemm [tr_low],[tr_src],[tr_da],[tr_rank],[tr_in],[tr_rows],2
 cmp qword [tr_dst],0
 je .done
 tr_gemm [tr_low],[tr_a],[tr_delta],[tr_rows],[tr_in],[tr_rank],0
.combine:
 mov r8d,[tr_rows]
 imul r8d,[tr_in]
 gpu train_mix,r8d,256,1,[tr_base],[tr_delta],[tr_dst],r8,[tr_scale],1,0,0,0
.done:
 restore

%macro tr_back 4-5 0
 mov r12d,%1
 mov rax,[%2]
 mov [tr_src],rax
 mov rax,[%3]
 mov [tr_dy],rax
 mov rax,%4
 mov [tr_dst],rax
 mov rax,%5
 mov [tr_gate],rax
 call tr_linear_grad
%endmacro

%macro train_attention 1
%assign o 8*%1
%assign id 4*%1
%if %1
 %define source dctx
 %define nkeys length
 %define residual tr_mid
 %define gateptr 0
 %assign gamma 21
 gpu layernorm_adaln_fwd,[seq],1,1,[tr_mid],[tr_normed+o],[dim],[eps],slot_at(g_weights,r14*8+88),slot_at(g_weights,r14*8+96),0,0
%else
 %define source tr_normed
 %define nkeys seq
 %define residual g_dx
 %define gateptr [modptr+16]
 %assign gamma 9
 gpu layernorm_adaln_fwd,[seq],1,1,[g_dx],[tr_normed],[dim],[eps],0,0,[modptr+8],[modptr]
%endif
 tr_linear id,tr_normed+o,tr_qraw+o
 tr_linear id+1,source,tr_kraw+o
 tr_linear id+2,source,tr_vv+o
 gpu wan_rmsnorm_fwd,[seq],1,1,[tr_qraw+o],[tr_q+o],[dim],[eps],slot_at(g_weights,r14*8+gamma*8)
 gpu wan_rmsnorm_fwd,[nkeys],1,1,[tr_kraw+o],[tr_k+o],[dim],[eps],slot_at(g_weights,r14*8+gamma*8+8)
%if !%1
 rotate_gpu tr_q
 rotate_gpu tr_k
%endif
 gpu flash_attn_fwd,[seq],64,[heads],[tr_q+o],[tr_k+o],[tr_vv+o],[tr_o+o],[tr_lse+o],[seq],[nkeys],[heads],[hd],[att_scale]
 tr_linear id+3,tr_o+o,tr_mid+o,gateptr,[residual]
%undef source
%undef nkeys
%undef residual
%undef gateptr
%endmacro

tr_block:
 save
 gpu modulate_add,[sixdim],256,1,[proj],[modulation],[sixdim],slot_at(g_weights,r14*8)
 train_attention 0
 train_attention 1
 gpu layernorm_adaln_fwd,[seq],1,1,[tr_mid+8],[tr_normed+16],[dim],[eps],0,0,[modptr+32],[modptr+24]
 tr_linear 8,tr_normed+16,tr_pre
 gpu f16_to_f32,[tr_ff],256,1,[tr_pre],[tr_base],[tr_ff]
 gpu train_mix,[tr_ff],256,1,[tr_base],0,[ffn],[tr_ff],[unit],2,0,0,0
 tr_linear 9,ffn,g_dx,[modptr+40],[tr_mid+8]
 restore

tr_forward:
 save
 gpu f32_to_f16,[latent_count],256,1,[dz],[work],[latent_count]
 gpu patchify_conv3d,[latent_count],256,1,[work],[dx0],[latent_count],[frames],[height],[pixels_w]
 linear_gpu dx0,g_dx,0,[seq],64,[dim],1
 gpu sinusoidal_1d,[halffreq],256,1,[dtimes],[work],[halffreq],[halffreq]
 gpu f32_to_f16,[freq],256,1,[work],[dx0],[freq]
 linear_gpu dx0,work,6,1,[freq],[dim],5
 linear_gpu work,de,8,1,[dim],[dim],33
 gpu silu_half,[dim],256,1,[de],[work],[dim]
 linear_gpu work,proj,10,1,[dim],[sixdim],33
 xor ebx,ebx
 address r15,adapters
 mov r14d,1000
 mov r13,[tr_ckpt]
.layer:
 tr_copy r13,[g_dx],[elements]
 call tr_block
 mov eax,[elements]
 lea r13,[r13+rax*2]
 add r15,480
 add r14d,64
 inc ebx
 cmp ebx,[layers]
 jb .layer
 gpu modulate_add,[dim],256,1,[de],[modulation],[dim],[g_weights+96]
 mov r8,[g_weights+96]
 imul eax,[dim],4
 add r8,rax
 gpu modulate_add,[dim],256,1,[de],[modptr+8],[dim],r8
 norm_gpu 0
 linear_gpu normed,work,13,[seq],[dim],64,1
 gpu unpatchify_head,[latent_count],256,1,[work],[dx0],[latent_count],[frames],[height],[pixels_w]
 gpu f16_to_f32,[latent_count],256,1,[dx0],[velocity_gpu],[latent_count]
 gpu flow_matching_loss_bwd,[latent_count],256,1,[tr_x0],[tr_eps],[velocity_gpu],[dz],[work],[tr_stats],[latent_count],[tr_t]
 gpu unpatchify_head_bwd,[latent_count],256,1,[work],[dx0],[latent_count],[frames],[height],[pixels_w]
 ; Scale gradients before the tensor-core path, unscale before clipping.
 cmp dword [hidden],256
 ja .wide
 gpu train_mix,[latent_count],256,1,[dx0],0,[work],[latent_count],__float32__(256.0),1,0,0,0
 gpu train_small,[dim],128,[seq],[work],[g_weights+104],[tr_sum],[seq],[dim],64,2
 jmp .head
.wide:
 gpu train_mix,[latent_count],256,1,[dx0],0,[work],[latent_count],__float32__(256.0),0,0,0,0
 tr_gemm [work],[g_weights+104],[tr_sum],[seq],[dim],64,0
.head:
 gpu layernorm_adaln_bwd,[seq],1,1,[g_dx],[tr_sum],[tr_gradx],[dim],[eps],0,[modptr+8],0,0
 restore

%macro tr_flash_grad 3
 gpu %1,%2,%3,[heads],[tr_q+o],[tr_k+o],[tr_vv+o],[tr_o+o],[tr_do],[tr_lse+o],[tr_dot],[tr_dq],[tr_dk],[tr_dv],[seq],[nkeys],[heads],[hd],[att_scale]
%endmacro
%macro tr_attn_back 1
%assign o 8*%1
%assign id 4*%1
%if %1
 %define nkeys length
 %assign gamma 21
 tr_back 7,tr_o+8,tr_gradx,[tr_sum]
%else
 %define nkeys seq
 %assign gamma 9
 tr_back 3,tr_o,tr_gradx,[tr_sum],[modptr+16]
%endif
 gpu f32_to_f16,[elements],256,1,[tr_sum],[tr_do],[elements]
 tr_flash_grad flash_delta,[seq],4
 tr_flash_grad flash_dq,[seq],64
 tr_flash_grad flash_dkv,[nkeys],64
%if !%1
 gpu rope_3d_bwd,[pairs],256,1,[tr_dq],[tr_dq],[rope_cos],[rope_sin],[pairs],[heads],[halfhd]
 gpu rope_3d_bwd,[pairs],256,1,[tr_dk],[tr_dk],[rope_cos],[rope_sin],[pairs],[heads],[halfhd]
%endif
 gpu wan_rmsnorm_bwd,[seq],1,1,[tr_qraw+o],[tr_dq],[tr_dq],[dim],[eps],slot_at(g_weights,r14*8+gamma*8)
 gpu wan_rmsnorm_bwd,[nkeys],1,1,[tr_kraw+o],[tr_dk],[tr_dk],[dim],[eps],slot_at(g_weights,r14*8+gamma*8+8)
 tr_back id,tr_normed+o,tr_dq,[tr_sum]
%if %1
 tr_back 5,dctx,tr_dk,0
 tr_back 6,dctx,tr_dv,0
 gpu layernorm_adaln_bwd,[seq],1,1,[tr_mid],[tr_sum],[tr_gradx],[dim],[eps],slot_at(g_weights,r14*8+88),0,0,[tr_gradx]
%else
 tr_back 1,tr_normed,tr_dk,[tr_part]
 gpu modulate_add,[elements],256,1,[tr_sum],[tr_sum],[elements],[tr_part]
 tr_back 2,tr_normed,tr_dv,[tr_part]
 gpu modulate_add,[elements],256,1,[tr_sum],[tr_sum],[elements],[tr_part]
 gpu layernorm_adaln_bwd,[seq],1,1,r13,[tr_sum],[tr_gradx],[dim],[eps],0,[modptr+8],0,[tr_gradx]
%endif
%undef nkeys
%endmacro

tr_backward:
 save
 mov ebx,[layers]
.layer:
 dec ebx
 imul r15,rbx,480
 address_op add,r15,adapters
 imul r14,rbx,64
 add r14,1000
 mov r13d,[elements]
 imul r13,rbx
 add r13,r13
 add r13,[tr_ckpt]
 tr_copy [g_dx],r13,[elements]
 call tr_block
 tr_back 9,ffn,tr_gradx,[tr_dff],[modptr+40]
 gpu gelu_tanh_bwd,[tr_ff],256,1,[tr_pre],[tr_dff],[tr_dff],[tr_ff]
 tr_back 8,tr_normed+16,tr_dff,[tr_sum]
 gpu layernorm_adaln_bwd,[seq],1,1,[tr_mid+8],[tr_sum],[tr_gradx],[dim],[eps],0,[modptr+32],0,[tr_gradx]
 tr_attn_back 1
 tr_attn_back 0
 test ebx,ebx
 jnz .layer
 movss xmm0,[tr_scale]
 mulss xmm0,[tr_unscale]
 movd r8d,xmm0
 gpu train_mix,[tr_count],256,1,[tr_grad],0,[tr_grad],[tr_count],r8,1,0,0,0
 restore
section .rodata
tr_unscale: dd 0.00390625
section .text
tr_update:
 save
 mov r8,[tr_stats]
 add r8,4
 gpu grad_l2_norm_reduce,[tr_count],256,1,[tr_grad],r8,[tr_count]
 address rdi,tr_loss
 mov rsi,[tr_stats]
 mov edx,8
 checked wan_gpu_dtoh
 cmp dword [tr_norm],0x7f800000
 jae fatal
 cmp dword [tr_loss],0x7f800000
 jae fatal
 movss xmm0,[unit]
 cmp dword [tr_limit],0
 je .clip
 cmp dword [tr_norm],0
 je .clip
 sqrtss xmm1,[tr_norm]
 movss xmm2,[tr_limit]
 divss xmm2,xmm1
 minss xmm0,xmm2
.clip:
 movss [tr_clip],xmm0
%macro correct 1
 movss xmm0,[tr_p%1]
 mulss xmm0,[tr_beta%1]
 movss [tr_p%1],xmm0
 movss xmm1,[unit]
 movaps xmm2,xmm1
 subss xmm1,xmm0
 divss xmm2,xmm1
 movss [tr_bc%1],xmm2
%endmacro
 correct 1
 correct 2
 movss xmm0,[tr_lr]
 mov eax,[tr_warmup]
 test eax,eax
 jz .lr_ready
 mov ecx,[tr_step]
 inc ecx
 cmp ecx,eax
 jae .lr_ready
 cvtsi2ss xmm1,ecx
 cvtsi2ss xmm2,eax
 divss xmm1,xmm2
 mulss xmm0,xmm1
.lr_ready:
 movss [tr_cur_lr],xmm0
 gpu adamw_step_fp32,[tr_count],256,1,[tr_master],[tr_grad],[tr_m],[tr_v],[tr_half],[tr_count],[tr_cur_lr],[tr_decay],[tr_clip],[tr_beta1],[tr_beta2],[tr_bc1],[tr_bc2],[tr_epsilon]
 restore

tr_shuffle_order:
 save
 mov rbx,[tr_data]
 mov ecx,[rbx+12]
 cmp ecx,1
 jbe .done
 mov r12,[tr_order]
 lea r13d,[rcx-1]
.loop:
 mov rax,[tr_shuf_state]
 mov rdx,rax
 shr rdx,12
 xor rax,rdx
 mov rdx,rax
 shl rdx,25
 xor rax,rdx
 mov rdx,rax
 shr rdx,27
 xor rax,rdx
 mov [tr_shuf_state],rax
 mov rdx,2685821657736338717
 imul rax,rdx
 xor edx,edx
 lea r8d,[r13+1]
 div r8
 mov eax,[r12+r13*4]
 mov r9d,[r12+rdx*4]
 mov [r12+r13*4],r9d
 mov [r12+rdx*4],eax
 dec r13d
 jnz .loop
.done:
 restore

tr_save_ckpt:
 save
 mov rsi,[arg_save]
 lea rdi,[tr_ckpt_path]
 xor ecx,ecx
.cp:
 lodsb
 test al,al
 jz .cp_done
 cmp ecx,470
 jae fatal
 stosb
 inc ecx
 jmp .cp
.cp_done:
 cmp ecx,12
 jb .append
 lea rsi,[rdi-12]
 lea rdx,[tr_st_ext]
 xor ebx,ebx
.chk_ext:
 mov al,[rsi+rbx]
 cmp al,[rdx+rbx]
 jne .append
 inc ebx
 cmp ebx,12
 jb .chk_ext
 sub rdi,12
.append:
 lea rsi,[tr_step_infix]
.cp_in:
 lodsb
 test al,al
 jz .num
 stosb
 jmp .cp_in
.num:
 push rdi
 mov eax,[tr_step]
 address rdi,digits+32
 call decimal
 mov rsi,rdi
 address rcx,digits+32
 sub rcx,rsi
 pop rdi
 rep movsb
 lea rsi,[tr_st_ext]
.cp_ext:
 lodsb
 stosb
 test al,al
 jnz .cp_ext
 mov r12,[arg_save]
 lea rax,[tr_ckpt_path]
 mov [arg_save],rax
 call save_adapter
 mov [arg_save],r12
 restore

tr_dump:
 save
 mov rsi,[arg_grads]
 test rsi,rsi
 jz .done
 call create_file
 mov r12,rdi
 mov rdi,[tr_host]
 mov rsi,[tr_grad]
 mov edx,[tr_count]
 shl rdx,2
 checked wan_gpu_dtoh
 mov rdi,r12
 mov rsi,[tr_host]
 mov edx,[tr_count]
 shl rdx,2
 call write_all
 call close_file
.done:
 restore

; Diagnostic inputs in adapter order, followed by either t/eps or
; block input, projected context, modulation and scaled output gradient.
tr_replay:
 save
 call map_file
 mov r12,rax
 mov r13,rdx
%macro upload 3
 mov edx,[%2]
 imul rdx,%3
 sub r13,rdx
 jc fatal
 mov rsi,r12
 add r12,rdx
 mov rdi,[%1]
 checked wan_gpu_htod
%endmacro
 upload tr_master,tr_count,4
 gpu f32_to_f16,[tr_count],256,1,[tr_master],[tr_half],[tr_count]
 cmp qword [arg_block],0
 je .flow
 upload tr_ckpt,elements,2
 mov eax,[stride_kv]
 shr eax,1
 mov [tr_ctx_bytes],eax
 upload dctx,tr_ctx_bytes,1
 upload proj,sixdim,4
 upload tr_gradx,elements,4
 jmp .back
.flow:
 call tr_sample
 sub r13,4
 jc fatal
 movss xmm0,[r12]
 add r12,4
 movss [tr_t],xmm0
 cvtss2sd xmm0,xmm0
 mulsd xmm0,[thousand]
 movsd [tr_time],xmm0
 mov rdi,[dtimes]
 address rsi,tr_time
 mov edx,8
 checked wan_gpu_htod
 upload tr_eps,latent_count,4
 gpu flow_matching_loss_bwd,[latent_count],256,1,[tr_x0],[tr_eps],0,[dz],0,0,[latent_count],[tr_t]
 call tr_forward
.back:
 test r13,r13
 jnz fatal
 call tr_backward
 call tr_dump
 restore
section .bss
tr_ctx_bytes: resd 1
section .text
