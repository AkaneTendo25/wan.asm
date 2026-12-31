bits 64
default rel
%include "sys/linux_syscalls.inc"
%ifdef WAN_ALL
%include "gpu/jit/jit_bundle.asm"
%else
%include "gpu/jit/sm120_jit_core.asm"
%include "gpu/jit/gen_gemm_fp16.asm"
%include "gpu/jit/cubin_elf64.asm"

section .data
kernels:
 dq conversion,0
 dd 0,0
 db 3,16,0,0
 dd 0
 dq gemm,0
 dd 0,49152
 db 11,248,1,0
 dd 0
%endif
section .data
params: dq 0,0,0,8,8,8,0,0,0,0,0
argptr: dq params
section .rodata
%ifndef WAN_ALL
conversion: db "f16_to_f32",0
gemm: db "gemm_fp16",0
%endif
dump_opt: db "--dump-jit-cubin",0
cpu_opt: db "--no-gpu",0
self: db "/proc/self/exe",0
elf_msg: db "elf_bytes=",0
sass_msg: db " sass_bytes=",0
cubin_msg: db " cubin_bytes=",0
time_msg: db " jit_ms=",0
load_msg: db " cuModuleLoadData=",0
section .bss
alignb 8
start_time: resq 2
end_time: resq 2
dump_path: resq 1
cpu_only: resd 1
status: resd 1
device: resq 1
context: resq 1
module: resq 1
func: resq 1
memory: resq 1
statbuf: resb 144
line: resb 192

section .text
global _start
_start:
 mov r12,[rsp]
 lea r13,[rsp+16]
.args:
 dec r12
 jz .allocate
 mov rsi,[r13]
 add r13,8
 lea rdi,[cpu_opt]
 mov ecx,9
 repe cmpsb
 jne .dump
 inc dword [cpu_only]
 jmp .args
.dump:
 mov rsi,[r13-8]
 lea rdi,[dump_opt]
 mov ecx,17
 repe cmpsb
 jne fatal
 dec r12
 jz fatal
 mov rax,[r13]
 mov [dump_path],rax
 add r13,8
 jmp .args
.allocate:
 xor edi,edi
 mov esi,2<<20
 mov edx,3
 mov r10d,0x22
 or r8,-1
 xor r9d,r9d
 sys 9
 test rax,rax
 js fatal
 mov r12,rax
 lea r13,[r12+0x100000]
 mov edi,1
 lea rsi,[start_time]
 sys 228
 mov rdi,r12
%ifdef WAN_ALL
 call wan64k_jit_build_all
 mov r14,rdx
%else
 mov [kernels+8],rdi
 lea rsi,[f16_ir]
 call compile120
 mov [kernels+16],eax
 mov r14d,eax
 lea rdi,[r12+rax]
 mov [kernels+40],rdi
 lea rsi,[gen_gemm_fp16]
 call compile120
 mov [kernels+48],eax
 add r14d,eax
 mov rdi,r13
 lea rsi,[kernels]
 mov edx,2
 call build_cubin
%endif
 mov r15,rax
 mov edi,1
 lea rsi,[end_time]
 sys 228
 mov rdi,[dump_path]
 test rdi,rdi
 jz .gpu
 mov esi,577
 mov edx,0o644
 sys 2
 mov rdi,rax
 mov rsi,r13
 mov rdx,r15
 call write_all
 mov eax,3
 syscall
 test eax,eax
 js fatal
.gpu:
 cmp dword [cpu_only],0
 jne .report
%macro cuda 1
 extern %1
 call %1 wrt ..plt
 test eax,eax
 jnz fatal
%endmacro
 xor edi,edi
 cuda cuInit
 lea rdi,[device]
 xor esi,esi
 cuda cuDeviceGet
 lea rdi,[context]
 xor esi,esi
 mov edx,[device]
 cuda cuCtxCreate_v2
 lea rdi,[module]
 mov rsi,r13
 extern cuModuleLoadData
 call cuModuleLoadData wrt ..plt
 mov [status],eax
 test eax,eax
 jnz .destroy
 lea rdi,[memory]
 mov esi,4096
 cuda cuMemAlloc_v2
 mov rdi,[memory]
 mov esi,0x3c003c00
 mov edx,1024
 cuda cuMemsetD32_v2
 mov rax,[memory]
 mov [params],rax
 add rax,1024
 mov [params+8],rax
 mov qword [params+16],64
 lea rdx,[conversion]
 call smoke
 mov rdi,[params+8]
 mov esi,0x3c003c00
 mov edx,256
 cuda cuMemsetD32_v2
 mov rax,[memory]
 add rax,2048
 mov [params+16],rax
 lea rdx,[gemm]
 call smoke
.destroy:
 mov rdi,[context]
 cuda cuCtxDestroy_v2
.report:
 lea rdi,[self]
 lea rsi,[statbuf]
 sys 4
 lea rdi,[line]
 lea rsi,[elf_msg]
 mov rax,[statbuf+48]
 call metric
 lea rsi,[sass_msg]
 mov rax,r14
 call metric
 lea rsi,[cubin_msg]
 mov rax,r15
 call metric
 lea rsi,[time_msg]
 mov rax,[end_time]
 sub rax,[start_time]
 imul rax,1000000000
 add rax,[end_time+8]
 sub rax,[start_time+8]
 xor edx,edx
 mov ecx,1000000
 div rcx
 push rdx
 call metric
 mov al,'.'
 stosb
 pop rax
 add eax,1000000
 mov rbx,rdi
 call decimal
 lea rsi,[rbx+1]
 mov rdi,rbx
 mov ecx,6
 rep movsb
 cmp dword [cpu_only],0
 jne .print
 lea rsi,[load_msg]
 mov eax,[status]
 call metric
.print:
 mov al,10
 stosb
 lea rsi,[line]
 mov rdx,rdi
 sub rdx,rsi
 mov edi,1
 call write_all
 mov edi,[status]
 mov eax,231                  ; exit_group also terminates CUDA helper threads
 syscall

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

smoke:
 sub rsp,8
 lea rdi,[func]
 mov rsi,[module]
 cuda cuModuleGetFunction
 mov rdi,[func]
 mov esi,1
 mov edx,1
 mov ecx,1
 mov r8d,128
 cmp qword [params+16],64
 jne .launch
 mov r8d,256
.launch:
 mov r9d,1
 push 0
 push 0
 push argptr
 push 0
 push 0
 push 1
 cuda cuLaunchKernel
 add rsp,48
 cuda cuCtxSynchronize
 add rsp,8
 ret
