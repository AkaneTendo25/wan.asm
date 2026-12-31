bits 64
default rel
%include "gpu/jit/jit_bundle.asm"
boundary wan64k_main
%include "sys/linux_syscalls.inc"
section .rodata
options: db "--weights",0,"--taehv",0,"--prompt",0,"--prompt2",0,"--morph",0,"--noise",0,"--seed",0,"--frames",0,"--height",0,"--width",0,"--steps",0,"--shift",0,"--timesteps",0,"--out",0,"--dump-latent",0,"--dump-jit-cubin",0,"--audio-out",0,"--music",0,"--audio-seconds",0,"--dmd",0,"--one-step",0,"--no-gpu",0,"--hud",0,"--demo",0,"--mxfp4",0,"--mxfp8",0,"--probe-14b",0,0
probe_mode: db " mode=probe14b",0
self: db "/proc/self/exe",0
default_out: db "out.y4m",0
prefix: db "YUV4MPEG2 W",0
suffix: db " F16:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL",10,0
marker: db "FRAME",10
elf_msg: db "elf_bytes=",0
sass_msg: db " sass_bytes=",0
cubin_msg: db " cubin_bytes=",0
time_msg: db " jit_ms=",0
load_msg: db " cuModuleLoadData=",0
dit_msg: db " dit_ms=",0
tae_msg: db " tae_ms=",0
fp_msg: db " mode=fp16",0
mx_msg: db " mode=mxfp4",0
mx8_msg: db " mode=mxfp8",0
vram_msg: db " weight_vram_mb=",0
error_msg: db "cuda_error=",0
one: dq 1.0
ten: dq 10.0
thousand: dq 1000.0
randscale: dd 0.000000059604644775390625
six: dd 6.0
tiny: dq 1.0e-12
section .data
steps: dd 4
section .bss
global sass_ptr,sass_bytes,cubin_bytes,elf_bytes,jit_ms
sass_ptr: resq 1
sass_bytes: resq 1
cubin_bytes: resq 1
elf_bytes: resq 1
; Durations in fixed-point milliseconds, six fractional digits.
jit_ms: resq 1
dit_ms: resq 1
tae_ms: resq 1
stamp: resq 1
clock_buf: resq 2
statbuf: resb 144
line: resb 512
args:
arg_weights: resq 1
arg_taehv: resq 1
arg_prompt: resq 1
arg_prompt2: resq 1
arg_morph: resq 1
arg_noise: resq 1
arg_seed: resq 1
arg_frames: resq 1
arg_height: resq 1
arg_width: resq 1
arg_steps: resq 1
arg_shift: resq 1
arg_times: resq 1
arg_out: resq 1
arg_dump_latent: resq 1
arg_dump_jit_cubin: resq 1
arg_out_audio: resq 1
arg_music: resq 1
arg_seconds: resq 1
arg_dmd: resq 1
arg_one_step: resq 1
arg_no_gpu: resq 1
arg_hud: resq 1
arg_demo: resq 1
arg_mxfp4: resq 1
arg_mxfp8: resq 1
arg_probe: resq 1
step_times: resd 1024
deltas: resd 1024
rng_state: resd 1
frames: resd 1
height: resd 1
pixels_w: resd 1
grid_h: resd 1
grid_w: resd 1
volume: resd 1
latent_count: resd 1
seq: resd 1
latent: resq 1
morph: resq 1
prompt_a: resb 512*4096*4
prompt_b: resb 512*4096*4
prompt: resb 512*4096*4

section .text
global _start
_start:
 lea r12,[rsp+16]
.arg:
 mov rbx,[r12]
 test rbx,rbx
 jz .jit
 add r12,8
 mov edi,options
 mov edx,args
.option:
 mov rsi,rbx
 cmp byte [rdi],0
 je fatal
.compare:
 lodsb
 scasb
 jne .skip
 test al,al
 jnz .compare
 cmp edx,arg_dmd
 jae .flag
 mov rbx,[r12]
 test rbx,rbx
 jz fatal
 add r12,8
.flag:
 mov [rdx],rbx
 jmp .arg
.skip:
 cmp byte [rdi-1],0
 je .next
 xor eax,eax
 mov ecx,32
 repne scasb
.next:
 add edx,8
 jmp .option
.jit:
 cmp qword [arg_probe],0
 je .ordinary
 ; Only shape, seed and optional JIT inspection apply to the probe.
 mov edi,args
.validate:
 cmp edi,arg_seed
 jb .empty
 cmp edi,arg_width
 jbe .next_probe
 cmp edi,arg_dump_jit_cubin
 je .next_probe
.empty:
 cmp qword [rdi],0
 jne fatal
.next_probe:
 add edi,8
 cmp edi,arg_probe
 jb .validate
 jmp .infer
.ordinary:
 cmp qword [arg_mxfp4],0
 je .no_mx_conflict
 cmp qword [arg_mxfp8],0
 jne fatal
.no_mx_conflict:
 mov rax,[arg_demo]
 test rax,rax
 jz .check_hud
 mov [arg_hud],rax
 cmp qword [arg_no_gpu],0
 jne fatal
.check_hud:
 mov rax,[arg_hud]
 test rax,rax
 jz .check_audio
 cmp qword [arg_no_gpu],0
 jne .check_audio
 cmp qword [arg_weights],0
 je fatal
 cmp qword [arg_taehv],0
 je fatal
 cmp qword [arg_one_step],0
 jne fatal
.check_audio:
 mov rax,[arg_weights]
 or rax,[arg_dump_jit_cubin]
 jnz .check_gpu
 cmp qword [arg_out_audio],0
 je .check_gpu
 mov qword [arg_no_gpu],1
.check_gpu:
 mov rax,[arg_weights]
 cmp qword [arg_no_gpu],0
 jne .no_model
 test rax,rax
 jnz .audio
 cmp qword [arg_dump_jit_cubin],0
 je fatal
.no_model:
 or rax,[arg_taehv]
 or rax,[arg_dump_latent]
 or rax,[arg_mxfp4]
 or rax,[arg_mxfp8]
 or rax,[arg_dmd]
 or rax,[arg_one_step]
 jnz fatal
.audio:
 mov rax,[arg_hud]
 or rax,[arg_out_audio]
 jz .silent
 call wan64k_synth_render
 cmp qword [arg_out_audio],0
 je .silent
 call wan64k_write_wav
.silent:
 mov edi,self
 mov esi,statbuf
 sys 4
 mov rax,[statbuf+48]
 mov [elf_bytes],rax
 mov esi,2<<20
 call allocate
 mov [sass_ptr],rax
 call now
 mov [stamp],rax
 mov rdi,[sass_ptr]
 call wan64k_jit_build_all
 mov [cubin_bytes],rax
 mov [sass_bytes],rdx
 call elapsed
 mov [jit_ms],rax
 mov rdi,[arg_dump_jit_cubin]
 test rdi,rdi
 jz .gpu
 call create_file
 mov rsi,[sass_ptr]
 add rsi,1<<20
 mov rdx,[cubin_bytes]
 call write_close
.gpu:
 cmp qword [arg_no_gpu],0
 je .init
 cmp qword [arg_hud],0
 je .report
 call hud_stream
 jmp .report
.init:
 call wan64k_init_gpu
 cmp qword [arg_probe],0
 je .models
 call probe_block
 jmp .shutdown
.models:
 cmp qword [arg_weights],0
 je .shutdown
.infer:
%macro extent 3
 mov rsi,[%1]
 mov eax,%3
 test rsi,rsi
 jnz %%parse
 cmp qword [arg_probe],0
 jne %%store
%%parse:
 call number
 dec eax
 cmp eax,8191
 ja fatal
 inc eax
%%store:
 mov [%2],eax
%endmacro
 extent arg_frames,frames,5
 extent arg_height,height,60
 extent arg_width,pixels_w,104
 shr eax,1
 jc fatal
 mov [grid_w],eax
 mov eax,[height]
 shr eax,1
 jc fatal
 mov [grid_h],eax
 mov eax,[height]
 imul eax,[pixels_w]
 imul eax,[frames]
 jo fatal
 cmp eax,262140
 ja fatal
 mov [volume],eax
 shl eax,4
 mov [latent_count],eax
 shr eax,6
 mov [seq],eax
 cmp qword [arg_probe],0
 je .schedule
 mov eax,1337
 mov rsi,[arg_seed]
 test rsi,rsi
 jz .probe_seed
 call number
.probe_seed:
 mov [rng_state],eax
 jmp .silent
.schedule:
 call make_schedule
 mov rdi,[arg_prompt]
 mov ebp,prompt_a
 call load_prompt
 mov rdi,[arg_prompt2]
 test rdi,rdi
 jz .single
 mov ebp,prompt_b
 call load_prompt
 cmp qword [arg_demo],0
 jne .single
 mov rsi,[arg_morph]
 test rsi,rsi
 jz .single
 call parse_real
 comisd xmm3,[one]
 ja fatal
 movsd [morph],xmm3
.single:
 call wan64k_slerp_prompt
 mov eax,1337
 mov rsi,[arg_seed]
 test rsi,rsi
 jz .seed
 call number
.seed:
 mov [rng_state],eax
 mov ebp,[latent_count]
 shl rbp,2
 mov rdi,[arg_noise]
 test rdi,rdi
 jz .random
 call map_file
 cmp rdx,rbp
 jne fatal
 jmp .ready
.random:
 mov rsi,rbp
 call allocate
 mov rdi,rax
 mov ecx,[latent_count]
 call fill_normal
 sub rdi,rbp
 mov rax,rdi
.ready:
 mov [latent],rax
 call wan64k_load_models
 call wan64k_run_dit
 mov rdi,[arg_dump_latent]
 test rdi,rdi
 jz .decode
 call create_file
 mov rsi,[latent]
 mov rdx,rbp
 call write_close
.decode:
 cmp qword [arg_one_step],0
 jne .shutdown
 cmp qword [arg_taehv],0
 je .shutdown
 call wan64k_decode_taehv
 cmp qword [arg_hud],0
 je .raw
 call hud_stream
 jmp .shutdown
.raw:
 call write_y4m
.shutdown:
 mov rdi,[context]
 extern cuCtxDestroy_v2
 call cuCtxDestroy_v2 wrt ..plt
 test eax,eax
 jnz cuda_error
.report:
 mov edi,line
%macro report 2-3 metric
 mov esi,%1
 mov rax,%2
 call %3
%endmacro
 report elf_msg,[elf_bytes]
 report sass_msg,[sass_bytes]
 report cubin_msg,[cubin_bytes]
 report time_msg,[jit_ms],duration
 cmp qword [arg_no_gpu],0
 jne .print
 report load_msg,0
 cmp qword [arg_probe],0
 je .runtime
 mov esi,probe_mode
 call copy_string
 dec rdi
 jmp .print
.runtime:
 mov esi,fp_msg
 cmp qword [arg_mxfp4],0
 je .check_mx8
 mov esi,mx_msg
 jmp .mode
.check_mx8:
 cmp qword [arg_mxfp8],0
 je .mode
 mov esi,mx8_msg
.mode:
 call copy_string
 dec rdi
 ; Decimal MB use the same 10^6 divisor as nanoseconds to ms.
 report vram_msg,[weight_vram_bytes],duration
 report dit_msg,[dit_ms],duration
 report tae_msg,[tae_ms],duration
.print:
 call print_line
 xor edi,edi
 mov eax,231
 syscall
print_line:
 mov al,10
 stosb
 mov esi,line
 mov rdx,rdi
 sub rdx,rsi
 mov edi,1
 jmp write_all
now:
 mov edi,1
 mov esi,clock_buf
 sys 228
 imul rax,[clock_buf],1000000000
 add rax,[clock_buf+8]
 ret
elapsed:
 call now
 sub rax,[stamp]
 ret
duration:
 xor edx,edx
 mov ecx,1000000
 div rcx
 push rdx
 call metric
 mov al,'.'
 stosb
 pop rax
 add eax,1000000
 mov r8,rdi
 call decimal
 lea rsi,[r8+1]
 mov rdi,r8
 mov ecx,6
 rep movsb
 ret
metric:
 push rax
 call copy_string
 dec rdi
 pop rax
decimal:
 mov ecx,10
 xor edx,edx
 div rcx
 push rdx
 test rax,rax
 jz .digit
 call decimal
.digit:
 pop rax
 add al,'0'
 stosb
 ret

create_file:
 mov esi,577
 mov edx,0o644
 sys 2
 mov rdi,rax
 ret
write_close:
 call write_all
 sys 3
 ret
allocate:
 xor edi,edi
 mov edx,3
 mov r10d,0x22
 or r8,-1
 xor r9d,r9d
 sys 9
 ret
map_file:
 xor esi,esi
 sys 2
 mov rdi,rax
 mov esi,statbuf
 sys 5
 mov rsi,[statbuf+48]
 mov r8,rdi
 xor edi,edi
 mov edx,3
 mov r10d,2
 xor r9d,r9d
 sys 9
 push rax
 mov rdi,r8
 sys 3
 pop rax
 mov rdx,rsi
 ret
load_prompt:
 call map_file
 cmp rdx,512*4096*4
 ja fatal
 test edx,4096*4-1
 jnz fatal
 mov rsi,rax
 mov rdi,rbp
 mov ecx,edx
 rep movsb
 mov rdi,rax
 mov rsi,rdx
 sys 11
 ret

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

make_schedule:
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
 cmp ecx,1024
 jae fatal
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
 call parse_real
 jmp .shift_ready
parse_real:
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
 ret
make_schedule.shift_ready:
 vxorpd xmm0,xmm0,xmm0
 vucomisd xmm3,xmm0
 jne make_schedule.grid
 vmovsd xmm3,[one]
make_schedule.grid:
 xor ecx,ecx
 lea rdi,[step_times]
 lea rsi,[deltas]
 vmovsd xmm1,[one]
make_schedule.loop:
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
 jb make_schedule.loop
 cmp qword [arg_one_step],0
 je make_schedule.done
 mov dword [steps],1
 mov dword [step_times],__float32__(500.0)
make_schedule.done:
 pop rbx
 ret


; Per-token SLERP. Preserve endpoints exactly. For degenerate vectors
; or near-collinear directions use linear coefficients.
global wan64k_slerp_prompt
wan64k_slerp_prompt:
 mov esi,prompt_a
 mov edx,prompt_b
 mov edi,prompt
 movsd xmm6,[morph]
 movsd xmm7,[one]
 subsd xmm7,xmm6
 mov ecx,512*4096
 cmp qword [morph],0
 je .copy
 ucomisd xmm6,[one]
 jne .token
 mov esi,edx
.copy:
 rep movsd
 ret
.token:
 xorpd xmm0,xmm0
 xorpd xmm1,xmm1
 xorpd xmm2,xmm2
 xor ecx,ecx
.dot:
 cvtss2sd xmm3,[rsi+rcx*4]
 cvtss2sd xmm4,[rdx+rcx*4]
 vfmadd231sd xmm0,xmm3,xmm3
 vfmadd231sd xmm1,xmm4,xmm4
 vfmadd231sd xmm2,xmm3,xmm4
 inc ecx
 cmp ecx,4096
 jne .dot
 movapd xmm3,xmm7
 movapd xmm4,xmm6
 mulsd xmm0,xmm1
 xorpd xmm5,xmm5
 comisd xmm0,xmm5
 jbe .blend
 sqrtsd xmm0,xmm0
 divsd xmm2,xmm0
 movsd xmm1,[one]
 vfnmadd231sd xmm1,xmm2,xmm2
 comisd xmm1,[tiny]
 jbe .blend
 sqrtsd xmm1,xmm1
 movsd [rsp-8],xmm1
 movsd [rsp-16],xmm2
 movsd [rsp-24],xmm7
 fld qword [rsp-8]
 fld qword [rsp-16]
 fpatan
 fld st0
 fmul qword [rsp-24]
 fsin
 fdiv qword [rsp-8]
 fstp qword [rsp-24]
 fmul qword [morph]
 fsin
 fdiv qword [rsp-8]
 fstp qword [rsp-16]
 movsd xmm3,[rsp-24]
 movsd xmm4,[rsp-16]
.blend:
 cvtss2sd xmm0,[rsi]
 cvtss2sd xmm1,[rdx]
 mulsd xmm0,xmm3
 vfmadd231sd xmm0,xmm1,xmm4
 cvtsd2ss xmm0,xmm0
 movss [rdi],xmm0
 add rsi,4
 add rdx,4
 add rdi,4
 loop .blend
 cmp edi,prompt+512*4096*4
 jb .token
 ret

write_y4m:
 mov edi,line
 mov esi,prefix
 call copy_string
 dec rdi
 mov eax,[vd_w]
 call decimal
 mov ax,' H'
 stosw
 mov eax,[vd_h]
 call decimal
 mov esi,suffix
 call copy_string
 mov ebx,edi
 sub ebx,line+1
 mov rdi,[arg_out]
 test rdi,rdi
 jnz .open
 mov edi,default_out
.open:
 call create_file
 mov esi,line
 mov edx,ebx
 call write_all
 mov r12,[video]
 imul ebx,[vd_hw],3
 shr ebx,1
 mov ebp,[output_frames]
.frame:
 mov esi,marker
 mov edx,6
 call write_all
 mov rsi,r12
 mov rdx,rbx
 call write_all
 add r12,rbx
 dec ebp
 jnz .frame
 sys 3
 ret

%include "gpu/jit/wan64k_dit_taehv.asm"
boundary wan64k_synth
%include "gpu/jit/wan64k_synth.asm"
%include "gpu/jit/wan64k_hud.asm"
boundary wan64k_end
