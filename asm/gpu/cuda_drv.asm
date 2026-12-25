default rel
section .text
; Tail calls preserve the driver ABI, including stack arguments and CUresult.
%macro driver 2
extern %2
global wan_gpu_%1:function
wan_gpu_%1:
    jmp %2 wrt ..plt
%endmacro
driver alloc, cuMemAlloc_v2
driver free, cuMemFree_v2
driver htod, cuMemcpyHtoD_v2
driver dtoh, cuMemcpyDtoH_v2
driver dtod, cuMemcpyDtoD_v2
driver memset32, cuMemsetD32_v2
driver sync, cuCtxSynchronize
driver event_create, cuEventCreate
driver event_destroy, cuEventDestroy_v2
driver event_record, cuEventRecord
driver event_sync, cuEventSynchronize
driver event_elapsed_ms, cuEventElapsedTime

extern cuDeviceGetAttribute, cuInit, cuDeviceGet, cuDeviceGetName, cuCtxCreate_v2, cuCtxDestroy_v2
extern cuCtxGetCurrent, cuCtxGetDevice, cuModuleLoadDataEx, cuModuleUnload, cuModuleGetFunction
extern cuLaunchKernel

section .bss
context: resq 1
owned: resd 1
device: resd 1
sm_version: resd 1
name_buf: resb 256
error_log: resb 16384
info_log: resb 262144 ; JIT logs and loaded function attributes
section .rodata
options: dd 5,6,3,4,12  ; error buffer/size, info buffer/size, verbose
section .text
; rdi = module handle address, rsi = PTX, rdx = next free byte in log
load_ptx:
    sub rsp, 40
    lea rax, [error_log]
    mov [rsp], rax
    mov byte [rax], 0
    mov qword [rsp+8], 16384
    mov [rsp+16], rdx
    mov qword [rsp+24], 16384
    mov qword [rsp+32], 1
    mov edx, 5
    lea rcx, [options]
    mov r8, rsp
    call cuModuleLoadDataEx wrt ..plt
    add rsp, 40
    test eax, eax
    jz .done
    push rax
    lea rsi, [error_log]
    xor edx, edx
.scan:
    cmp byte [rsi+rdx], 0
    je .write
    inc edx
    cmp edx, 16384
    jb .scan
.write:
    mov edi, 2
%ifdef WIN64
    call write_all
%else
    mov eax, 1
    syscall
%endif
    pop rax
.done:
    ret
