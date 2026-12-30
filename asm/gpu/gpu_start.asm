; Share the CPU kernels and UMT5 with platform-specific I/O and scheduling.
%include "gpu/address.inc"
%include "sys/linux_syscalls.inc"
%ifdef WIN64
%include "gpu/win64_sys.asm"
%endif
%include "sys/memory.asm"
%include "kernels/math_avx2.asm"
%ifndef WIN64
%include "sys/threads.asm"
%endif
%include "kernels/gemm_avx2.asm"
%include "kernels/norms_rope.asm"
%include "kernels/gemm_q4.asm"
%include "models/umt5_enc.asm"
%include "sys/y4m.asm"
; The UMT5 worker pool never dispatches CPU decoder or attention jobs.
section .bss
nh_fused: resd 1
nh_task: resq 1
wg_action: resq 1
att_active: resd 1
wg_worker equ fatal
nh_worker equ fatal
nh_gemm_worker equ fatal
att_worker equ fatal

default rel
section .rodata
gpu_options: db "--weights",0,"--taehv",0,"--prompt",0,"--noise",0,"--seed",0,"--dump-latent",0,"--out",0,"--threads",0,"--trace",0,"--one-step",0,"--frames",0,"--height",0,"--width",0,"--steps",0,"--shift",0,"--timesteps",0,"--dmd",0,"--vae",0,"--t5",0,"--prompt-text",0,"--dump-prompt",0,"--gpu-info",0,"--cfg",0,"--neg-prompt",0,"--neg-prompt-file",0,"--magcache",0,"--sage-attn",0,"--w8a8",0,"--lora",0,"--lora-scale",0,"--live-preview",0,"--decode-only",0,"--dump-rgb",0,0
train_options: db "--train",0,"--train-data",0,"--train-steps",0,"--lora-rank",0,"--lora-alpha",0,"--lr",0,"--weight-decay",0,"--grad-clip",0,"--save-lora",0,"--preview-after",0,"--dump-grads",0,"--fixed-sample",0,"--replay-flow",0,"--replay-block",0,"--pack-wds",0,"--input-dir",0,"--vae-enc",0,"--prompt-dim",0,"--prompt-length",0,"--mxfp4",0,"--train-shuffle",0,"--save-every",0,"--warmup",0,"--qlora-nvfp4",0,0
ui_options: db "--ui",0,"--music",0,"--autostart",0,"--ui-record",0,"--ptx",0,"--cuda-graph",0,"--xray",0,"--xray-block",0,"--xray-token",0,"--synth",0,"--prompt-b",0,"--prompt-b-file",0,"--synth-mode",0,"--synth-frames",0,"--synth-script",0,0
ui_record_error: db "--ui --synth --ui-record cannot be combined. Omit --ui for synth recording.",10
ui_record_error_len equ $-ui_record_error
nv_error: db "qlora-nvfp4 requires sm_120+ (Blackwell), detected sm_"
nv_error_len equ $-nv_error
nv_train: db "NVFP4 weights require --train --qlora-nvfp4",10
nv_train_len equ $-nv_train
nv_combo: db "--qlora-nvfp4 is incompatible with --mxfp4, --w8a8, --lora, --dmd, --decode-only, --preview-after, --pack-wds and INT8 weights",10
nv_combo_len equ $-nv_combo
mx_error: db "mxfp4 requires sm_120+ (Blackwell), detected sm_"
mx_error_len equ $-mx_error
mx_combo: db "mxfp4 is incompatible with --train, --w8a8, --lora and INT8 weights",10
mx_combo_len equ $-mx_combo
default_out: db "out.y4m",0
randscale: dd 0.000000059604644775390625
six: dd 6.0
section .bss
args:
arg_weights: resq 1
arg_taehv: resq 1
arg_prompt: resq 1
arg_noise: resq 1
arg_seed: resq 1
arg_dump_latent: resq 1
arg_out: resq 1
arg_threads: resq 1
arg_trace: resq 1
arg_one_step: resq 1
arg_f: resq 1
arg_h: resq 1
arg_w: resq 1
arg_steps: resq 1
arg_shift: resq 1
arg_times: resq 1
arg_dmd: resq 1
arg_vae: resq 1
arg_t5: resq 1
arg_text: resq 1
arg_dump_prompt: resq 1

arg_gpu_info: resq 1
arg_cfg: resq 1
arg_neg_prompt: resq 1
arg_neg_prompt_file: resq 1
arg_magcache: resq 1
arg_sage_attn: resq 1
arg_w8a8: resq 1
arg_lora: resq 1
arg_lora_scale: resq 1
arg_live_preview: resq 1
arg_decode_only: resq 1
arg_dump_rgb: resq 1
arg_train: resq 1
arg_data: resq 1
arg_iterations: resq 1
arg_rank: resq 1
arg_alpha: resq 1
arg_lr: resq 1
arg_decay: resq 1
arg_clip: resq 1
arg_save: resq 1
arg_after: resq 1
arg_grads: resq 1
arg_fixed: resq 1
arg_flow: resq 1
arg_block: resq 1
arg_pack: resq 1
arg_input_dir: resq 1
arg_vae_enc: resq 1
arg_prompt_dim: resq 1
arg_prompt_length: resq 1
arg_mxfp4: resq 1
arg_shuffle: resq 1
arg_save_every: resq 1
arg_warmup: resq 1
arg_qlora_nvfp4: resq 1
arg_ui: resq 1
arg_music: resq 1
arg_autostart: resq 1
arg_ui_record: resq 1
arg_ptx: resq 1
arg_cuda_graph: resq 1
xray_enabled: resq 1
arg_xray_block: resq 1
arg_xray_token: resq 1
arg_synth: resq 1
arg_text_b: resq 1
arg_file_b: resq 1
arg_synth_mode: resq 1
arg_synth_frames: resq 1
arg_synth_script: resq 1
xray_block: resd 1
xray_tok0: resd 1
xray_tok1: resd 1
resd 2
latent: resq 1
prompt: resq 3
sixdim: resd 1
stride_kv: resd 1
cfg: resd 1
threshold: resd 1
t5_map: resq 1
t5_bytes: resq 1
weight_map: resq 1
clock_buf: resq 2
stamp: resq 1
digits: resb 64
rng_state: resd 1
rgb: resq 1
step_times: resd 1024
deltas: resd 1024
section .data
steps: dd 4
thousand: dq 1000.0
ten: dq 10.0
section .data
adapter_scale: dd 1.0
section .rodata
t_encode: db "umt5_us=",0
t_prompt: db "prompt_load_us=",0
t_dit: db "dit_us=",0
t_decode: db "decode_us=",0
t_skips: db "skipped=",0
t_merge: db "lora_us=",0
t_apply: db "lora_device_us=",0
lf: db 10
section .text
%macro checked 1
 call %1
 test eax,eax
 jnz fatal
%endmacro
%macro measure 1
 call now
%ifidn %1,begin
 mov [stamp],rax
%else
 sub rax,[stamp]
 address rsi,%1
 call report
%endif
%endmacro
%ifndef WIN64
now:
 mov edi,1
 address rsi,clock_buf
 sys 228
 mov rax,[clock_buf+8]
 xor edx,edx
 mov ecx,1000
 div rcx
 imul rdx,[clock_buf],1000000
 add rax,rdx
 ret
%endif
report:
 push rax
 call print
 pop rax
 address rdi,digits+62
 mov byte [rdi],10
 call decimal
 mov rsi,rdi
 address edx,digits+63
 sub rdx,rsi
 mov edi,1
 jmp write_all
print:
 xor edx,edx
.len:
 cmp byte [rsi+rdx],0
 je .emit
 inc edx
 jmp .len
.emit:
 mov edi,1
 jmp write_all

nv_requires_train:
 address rsi,nv_train
 mov edx,nv_train_len
 jmp mx_incompatible.emit
nv_incompatible:
 address rsi,nv_combo
 mov edx,nv_combo_len
 jmp mx_incompatible.emit

check_nv_options:
 cmp qword [arg_train],0
 je nv_requires_train
 mov rax,[arg_mxfp4]
 or rax,[arg_w8a8]
 or rax,[arg_lora]
 or rax,[arg_dmd]
 or rax,[arg_decode_only]
 or rax,[arg_after]
 or rax,[arg_pack]
 jnz nv_incompatible
 ret

check_fp4:
 cmp qword [arg_qlora_nvfp4],0
 je .mx
 call check_nv_options
 cmp dword [sm_version],120
 jae wan_gpu_load_nvfp4
 address rsi,nv_error
 mov edx,nv_error_len
 jmp .unsupported
.mx:
 cmp qword [arg_mxfp4],0
 je .done
 mov rax,[arg_train]
 or rax,[arg_w8a8]
 or rax,[arg_lora]
 jnz mx_incompatible
 cmp dword [sm_version],120
 jae wan_gpu_load_mxfp4
 address rsi,mx_error
 mov edx,mx_error_len
.unsupported:
 mov edi,2
 call write_all
 mov eax,[sm_version]
 address rdi,digits+62
 mov byte [rdi],10
 call decimal
 mov rsi,rdi
 address edx,digits+63
 sub rdx,rsi
 jmp mx_incompatible.emit
.done:
 xor eax,eax
 ret
mx_incompatible:
 address rsi,mx_combo
 mov edx,mx_combo_len
.emit:
 mov edi,2
 call write_all
 jmp fatal

map_validate_dit:
 sub rsp,8
 mov rsi,[arg_weights]
 call map_dit
 add rsp,8
 mov [weight_map],rax
 xor edi,edi
 jmp validate

global _start:hidden
_start:
 lea r12,[rsp+16]
 lea r13,[args]
.parse:
 mov rdi,[r12]
 test rdi,rdi
 jz .run
 lea rsi,[gpu_options]
 xor ebx,ebx
.try:
 mov rdi,[r12]
.match:
 lodsb
 cmp al,[rdi]
 jne .skip
 inc rdi
 test al,al
 jnz .match
 add r12,8
 mov eax,1
 cmp ebx,66
 je .set
 cmp ebx,62
 je .set
 cmp ebx,63
 je .set
 cmp ebx,56
 je .set
 cmp ebx,61
 je .set
 cmp ebx,57
 je .set
 cmp ebx,59
 je .set
 cmp ebx,53
 je .set
 cmp ebx,52
 je .set
 cmp ebx,47
 je .set
 cmp ebx,33
 je .set
 cmp ebx,44
 je .set
 cmp ebx,21
 je .set
 cmp ebx,26
 je .set
 cmp ebx,27
 je .set
 cmp ebx,31
 je .set
 cmp ebx,9
 je .set
 cmp ebx,16
 je .set
 mov rax,[r12]
 test rax,rax
 jz fatal
 add r12,8
.set:
 mov [r13+rbx*8],rax
 jmp .parse
.skip:
 test al,al
 jz .advance
 lodsb
 jmp .skip
.advance:
 inc ebx
 cmp ebx,33
 jne .chk_ui_opt
 lea rsi,[train_options]
.chk_ui_opt:
 cmp ebx,57
 jne .more
 lea rsi,[ui_options]
.more:
 cmp ebx,72
 jb .try
 jmp fatal

.run:
 cmp qword [arg_ui],0
 je .options
 cmp qword [arg_synth],0
 je .options
 cmp qword [arg_ui_record],0
 je .options
 address rsi,ui_record_error
 mov edx,ui_record_error_len
 jmp mx_incompatible.emit
.options:
 mov eax,15
 mov rsi,[arg_xray_block]
 test rsi,rsi
 jz .block
 cmp byte [rsi],'-'
 jne .positive
 inc rsi
 call number
 xor eax,eax
 jmp .block
.positive:
 call number
.block:
 mov [xray_block],eax
 mov rsi,[arg_xray_token]
 test rsi,rsi
 jz .options_done
 call number
 cmp eax,511
 ja fatal
 mov [xray_tok0],eax
 mov [xray_tok1],eax
.options_done:
 mov eax,[arg_ptx]
 mov [force_ptx],eax
%ifdef WIN64
 cmp qword [arg_ui],0
 jne win32_ui_main
%endif
gpu_pipeline_run:
%ifdef WIN64
 save
%endif
 ; Reject INT8 WBIN before CUDA initialization or the SM capability check.
 mov qword [weight_map],0
 cmp qword [arg_qlora_nvfp4],0
 je .init
 call check_nv_options
 cmp qword [arg_weights],0
 je .init
 cmp qword [arg_gpu_info],0
 jne .init
 call map_validate_dit
.init:
 checked wan_gpu_init
 checked check_fp4
 cmp qword [arg_gpu_info],0
 je .model
 address rsi,name_buf
 call print
 address rsi,lf
 mov edx,1
 mov edi,1
 call write_all
 address rsi,sass120_active
 cmp qword [sm120_sass_module],0
 jne .print_mode
 address rsi,sass_active
 cmp qword [sm86_sass_module],0
 jne .print_mode
 address rsi,sass120_fallback
 cmp dword [sm_version],120
 je .print_mode
 address rsi,sass_fallback
.print_mode:
 call print
 jmp .end
.model:
 cmp qword [arg_pack],0
 je .not_pack
 call pack_wds
 jmp .end
.not_pack:
 cmp qword [arg_trace],0
 jne fatal
 cmp qword [arg_decode_only],0
 je .dit
 address r15,dummy
 jmp .dims
.dit:
 cmp qword [weight_map],0
 jne .validated
 call map_validate_dit
 checked check_fp4
.validated:
 mov r15,[weight_map]
 lea rsi,[r15+16]
 lea rdi,[dim]
 mov ecx,4
 rep movsd
 add rsi,8
 mov ecx,3
 rep movsd
 mov eax,[dim]
 xor edx,edx
 div dword [heads]
 mov [hd],eax
 imul eax,[dim],6
 mov [sixdim],eax

 cmp qword [arg_train],0
 je .dims
 call train_header
 jmp .shape
.dims:
%macro extent 2
 mov rsi,[%1]
 test rsi,rsi
 jnz %%parse
 cmp dword [r15+12],1
 je fatal
 jmp %%done
%%parse:
 call number
 test eax,eax
 jz fatal
 cmp eax,8192
 ja fatal
 mov [%2],eax
%%done:
%endmacro
 cmp qword [arg_synth],0
 je .ordinary
 call synth_options
 jmp .spatial
.ordinary:
 extent arg_f,frames
.spatial:
 extent arg_h,height
 extent arg_w,pixels_w
.shape:
 mov eax,[height]
 shr eax,1
 jc fatal
 mov [grid_h],eax
 mov eax,[pixels_w]
 shr eax,1
 jc fatal
 mov [grid_w],eax
 mov eax,[frames]
 imul eax,[height]
 imul eax,[pixels_w]
 jo fatal
 cmp eax,0x3ffffff
 ja fatal
 mov [volume],eax
 imul ecx,eax,16
 mov [latent_count],ecx
 shr eax,2
 mov [seq],eax
 imul eax,[dim]
 jo fatal
 mov [elements],eax
 mov eax,[length]
 imul eax,[dim]
 jo fatal
 imul eax,4
 jo fatal
 mov [stride_kv],eax
 cmp qword [arg_train],0
 je .inference
 call train_gpu
 mov rax,[arg_after]
 test rax,rax
 jz .end
 mov [arg_out],rax
 mov qword [arg_train],0
 mov r15,[weight_map]
 jmp .dims
.inference:

 cmp qword [arg_decode_only],0
 jne .buffers
 call schedule
%macro decimal_arg 2
 mov rsi,[%1]
 test rsi,rsi
 jz %%done
 call parse_float
 movss [%2],xmm0
%%done:
%endmacro
 decimal_arg arg_cfg,cfg
 decimal_arg arg_magcache,threshold
 decimal_arg arg_lora_scale,adapter_scale
%ifdef WIN64
 mov edi,1
 mov esi,8
 call ui_set_phase
%endif
 measure begin
 mov edi,1
 mov rsi,[arg_threads]
 test rsi,rsi
 jz .start
 call number
 mov edi,eax
.start:
 call pool_start

 xor ebp,ebp
.encode_branch:
 mov esi,[length]
 imul esi,[textdim]
 jo fatal
 call reserve
 with_table prompt, mov [tbl+rbp*8],rax
 mov rsi,[arg_prompt]
 mov rdx,[arg_text]
 test ebp,ebp
 jz .source
 cmp ebp,2
 jne .negative
 mov rsi,[arg_file_b]
 mov rdx,[arg_text_b]
 jmp .source
.negative:
 mov rsi,[arg_neg_prompt_file]
 mov rdx,[arg_neg_prompt]
.source:
 test rsi,rsi
 jz .text
 test rdx,rdx
 jnz fatal
 call map_file
 with_table prompt, mov rdi,[tbl+rbp*8]
 mov rsi,rax
 mov rcx,rdx
 mov rax,rdx
 xor edx,edx
 imul ebx,[textdim],4
 div rbx
 test edx,edx
 jnz fatal
 mov ebx,[length]
 cmp rax,rbx
 ja fatal

 rep movsb
 jmp .next
.text:
 test rdx,rdx
 jz fatal
 mov rbx,rdx
 mov r13,[t5_map]
 mov r14,[t5_bytes]
 test r13,r13
 jnz .have_encoder
 mov rsi,[arg_t5]
 test rsi,rsi
 jz fatal
 call map_file
 cmp rdx,128
 jb fatal
 mov ecx,[textdim]
 cmp [rax+16],ecx
 jne fatal
 mov [t5_map],rax
 mov [t5_bytes],rdx
 mov r13,rax
 mov r14,rdx
.have_encoder:
 mov rdi,r13
 mov rsi,r14
 mov rdx,rbx
 xor ecx,ecx
.strlen:
 cmp byte [rdx+rcx],0
 je .encode
 inc rcx
 jmp .strlen
.encode:
 with_table prompt, mov r8,[tbl+rbp*8]
 mov r9d,[length]
 call umt5_encode
 test eax,eax
 jz fatal

 mov ebx,eax
 test ebp,ebp
 jnz .next
 mov rsi,[arg_dump_prompt]
 test rsi,rsi
 jz .next
 call create_file
 mov rsi,[prompt]
 imul edx,[textdim],4
 imul edx,ebx
 call write_all
 call close_file
.next:
 inc ebp
 cmp ebp,3
 je .encoded
 cmp ebp,2
 je .secondary
 cmp qword [arg_cfg],0
 jne .encode_branch
.secondary:
 cmp qword [arg_synth],0
 je .encoded
 mov ebp,2
 mov rax,[arg_file_b]
 or rax,[arg_text_b]
 jnz .encode_branch
 mov rax,[prompt]
 mov [prompt+16],rax
.encoded:
 cmp qword [arg_synth],0
 je .pool_done
 call synth_words
.pool_done:
 call pool_stop
 mov rdi,[t5_map]
 test rdi,rdi
 jz .no_encoder
 mov rsi,[t5_bytes]
%ifdef WIN64
 call unmap
%else
 call deallocate
%endif
.no_encoder:
 cmp qword [arg_text],0
 jne .timed
 cmp qword [arg_neg_prompt],0
 jne .timed
 measure t_prompt
 jmp .buffers
.timed:
 measure t_encode
.buffers:
 buffer latent,[latent_count]
.noise:
 mov rsi,[arg_noise]
 test rsi,rsi
 jz .random
 call map_file
 mov ecx,[latent_count]
 shl rcx,2
 cmp rdx,rcx
 jne fatal
 mov rsi,rax
 mov rdi,[latent]
 rep movsb
 mov eax,1337
 mov rsi,[arg_seed]
 test rsi,rsi
 jz .seed_set
 call number
.seed_set:
 mov [rng_state],eax
 jmp .pool
.random:
 mov rsi,[arg_seed]
 call number
 mov [rng_state],eax
 mov rdi,[latent]
 mov ecx,[latent_count]
 call fill_normal

.pool:
%ifdef WIN64
 mov edi,2
 mov esi,18
 call ui_set_phase
%endif
 call prepare_gpu
 cmp qword [arg_decode_only],0
 jne .decode
 call prepare_dit
 cmp qword [arg_synth],0
 je .classic
 call synth_run
 jmp .end
.classic:
%ifdef WIN64
 mov edi,3
 mov esi,24
 call ui_set_phase
%endif
 checked wan_gpu_sync
 measure begin
 call sample_gpu
 checked wan_gpu_sync
 measure t_dit
 mov eax,[skipped]
 address rsi,t_skips
 call report
 mov rdi,[latent]
 mov rsi,[dz]
 mov edx,[latent_count]
 shl rdx,2
 checked wan_gpu_dtoh
 mov rsi,[arg_dump_latent]
 test rsi,rsi
 jz .trace
 call create_file
 mov rsi,[latent]
 mov edx,[latent_count]
 shl rdx,2
 call write_all
 call close_file

.trace:
 cmp qword [arg_one_step],0
 jne .end
.decode:
%ifdef WIN64
 mov edi,4
 mov esi,88
 call ui_set_phase
%endif
 call output_gpu
.end:
 checked wan_gpu_shutdown
%ifdef WIN64
 cmp qword [arg_ui],0
 jne .ui_return
 xor edi,edi
 jmp win_exit
.ui_return:
 restore
%else
 xor edi,edi
 mov eax,231
 syscall
%endif

section .rodata
dummy: times 16 db 0
section .text
parse_float:
 xor r8d,r8d
 cmp byte [rsi],'-'
 jne .positive
 inc rsi
 mov r8d,0x80000000
.positive:
 vxorpd xmm3,xmm3,xmm3
 vmovsd xmm4,[one]
 xor ebx,ebx
 xor ecx,ecx
.parse:
 movzx eax,byte [rsi]
 inc rsi
 cmp eax,'e'
 je .exponent
 cmp eax,'E'
 je .exponent
 cmp eax,'.'
 jne .digit
 test ebx,ebx
 jnz fatal
 inc ebx
 jmp .parse
.digit:
 sub eax,48
 cmp eax,9
 ja fatal
 inc ecx
 cmp ecx,12
 ja fatal
 vcvtsi2sd xmm0,xmm0,eax
 vfmadd132sd xmm3,xmm0,[ten]
 test ebx,ebx
 jz .next
 vmulsd xmm4,xmm4,[ten]
.next:
 cmp byte [rsi],0
 jne .parse
 vdivsd xmm3,xmm3,xmm4
.finish:
 cvtsd2ss xmm0,xmm3
 movd xmm1,r8d
 xorps xmm0,xmm1
 ret
.exponent:
 test ecx,ecx
 jz fatal
 vdivsd xmm3,xmm3,xmm4
 movzx r9d,byte [rsi]
 cmp r9b,'-'
 je .sign
 cmp r9b,'+'
 jne .power
.sign:
 inc rsi
.power:
 call number
 cmp eax,30
 ja fatal
 test eax,eax
 jz .finish
.adjust:
 cmp r9b,'-'
 je .divide
 vmulsd xmm3,xmm3,[ten]
 jmp .next_power
.divide:
 vdivsd xmm3,xmm3,[ten]
.next_power:
 dec eax
 jnz .adjust
 jmp .finish

; Keep the CLI schedule and seeded normal stream bit-identical.
%ifndef WIN64
create_file:
 mov rdi,-100
 mov edx,577
 mov r10d,0o644
 sys 257
 mov rdi,rax
 ret
close_file:
 mov eax,3
 syscall
 test rax,rax
 js fatal
 ret
%endif
number:
 test rsi,rsi
 jz fatal
 xor eax,eax
.digit:
 movzx edx,byte [rsi]
 sub edx,48
 cmp edx,9
 ja fatal
 imul rax,10
 add rax,rdx
 mov ecx,0xffffffff
 cmp rax,rcx
 ja fatal
 inc rsi
 cmp byte [rsi],0
 jne .digit
 ret

fill_normal:
 mov eax,[rng_state]
.sample:
 xor edx,edx
 mov ebx,12
.uniform:
 imul eax,1664525
 add eax,1013904223
 mov esi,eax
 shr esi,8
 add edx,esi
 dec ebx
 jnz .uniform
 vcvtsi2ss xmm0,xmm0,edx
 vmulss xmm0,xmm0,[randscale]
 vsubss xmm0,xmm0,[six]
 vmovss [rdi],xmm0
 add rdi,4
 dec ecx
 jnz .sample
 mov [rng_state],eax
 ret

schedule:
 push rbx
 mov rsi,[arg_times]
 test rsi,rsi
 jz .regular
 cmp qword [arg_shift],0
 jne fatal
 cmp qword [arg_steps],0
 jne fatal
 cmp qword [arg_one_step],0
 jne fatal
 lea rdi,[step_times]
 lea r8,[deltas]
 xor ecx,ecx
 mov ebx,1001
.time:
 xor eax,eax
.digits:
 movzx edx,byte [rsi]
 sub edx,48
 cmp edx,9
 ja fatal
 imul eax,10
 add eax,edx
 cmp eax,ebx
 jae fatal
 inc rsi
 cmp byte [rsi],','
 je .emit
 cmp byte [rsi],0
 jne .digits
.emit:
 test eax,eax
 jz fatal
 vcvtsi2ss xmm0,xmm0,eax
 vmovss [rdi+rcx*4],xmm0
 test ecx,ecx
 jz .first
 sub ebx,eax
 neg ebx
 vcvtsi2sd xmm0,xmm0,ebx
 vdivsd xmm0,xmm0,[thousand]
 vcvtsd2ss xmm0,xmm0,xmm0
 vmovss [r8+rcx*4-4],xmm0
.first:
 mov ebx,eax
 inc ecx
 inc rsi
 cmp byte [rsi-1],0
 jne .time
 neg ebx
 vcvtsi2sd xmm0,xmm0,ebx
 vdivsd xmm0,xmm0,[thousand]
 vcvtsd2ss xmm0,xmm0,xmm0
 vmovss [r8+rcx*4-4],xmm0
 mov [steps],ecx
 pop rbx
 ret
.regular:
 mov rsi,[arg_steps]
 test rsi,rsi
 jz .shift
 call number
 test eax,eax
 jz fatal
 cmp eax,1024
 ja fatal
 mov [steps],eax
.shift:
 vmovsd xmm3,[one]
 mov rsi,[arg_shift]
 test rsi,rsi
 jz .grid
 vxorpd xmm3,xmm3,xmm3
 vmovsd xmm4,[one]
 xor ebx,ebx
 xor ecx,ecx
.parse:
 movzx eax,byte [rsi]
 inc rsi
 cmp eax,'.'
 jne .digit
 test ebx,ebx
 jnz fatal
 inc ebx
 jmp .parse
.digit:
 sub eax,48
 cmp eax,9
 ja fatal
 inc ecx
 cmp ecx,12
 ja fatal
 vcvtsi2sd xmm0,xmm0,eax
 vfmadd132sd xmm3,xmm0,[ten]
 test ebx,ebx
 jz .next
 vmulsd xmm4,xmm4,[ten]
.next:
 cmp byte [rsi],0
 jne .parse
 vdivsd xmm3,xmm3,xmm4
 vxorpd xmm0,xmm0,xmm0
 vucomisd xmm3,xmm0
 jne .grid
 vmovsd xmm3,[one]
.grid:
 xor ecx,ecx
 lea rdi,[step_times]
 lea rsi,[deltas]
 vmovsd xmm1,[one]
.loop:
 vmulsd xmm0,xmm1,[thousand]
 vcvtsd2ss xmm0,xmm0,xmm0
 vmovss [rdi+rcx*4],xmm0
 inc ecx
 mov eax,[steps]
 sub eax,ecx
 ; sigma = shift*(N-i)/(shift*(N-i)+i)
 vcvtsi2sd xmm0,xmm0,eax
 vmulsd xmm0,xmm0,xmm3
 vcvtsi2sd xmm2,xmm2,ecx
 vaddsd xmm2,xmm2,xmm0
 vdivsd xmm0,xmm0,xmm2
 vsubsd xmm1,xmm0,xmm1
 vcvtsd2ss xmm1,xmm1,xmm1
 vmovss [rsi+rcx*4-4],xmm1
 vmovaps xmm1,xmm0
 cmp ecx,[steps]
 jb .loop
 cmp qword [arg_one_step],0
 je .done
 mov dword [steps],1
 mov dword [step_times],__float32__(500.0)
.done:
 pop rbx
 ret

%include "gpu/wan_dit_gpu.asm"
%include "gpu/lora.asm"
%include "gpu/safetensors_in.asm"
%include "gpu/wan_train_gpu.asm"
%include "gpu/safetensors_out.asm"
%include "gpu/output.asm"
%include "gpu/wan_synth.asm"

%include "gpu/y4m_in.asm"
