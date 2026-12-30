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
driver stream_sync, cuStreamSynchronize
driver htod_async, cuMemcpyHtoDAsync_v2
driver dtoh_async, cuMemcpyDtoHAsync_v2
driver dtod_async, cuMemcpyDtoDAsync_v2
driver memset32_async, cuMemsetD32Async
driver stream_begin_capture, cuStreamBeginCapture_v2
driver graph_launch, cuGraphLaunch

section .bss
alignb 8
cu_stream: resq 1
section .text
global wan_gpu_set_stream:function, wan_gpu_get_stream:function
wan_gpu_get_stream:
    mov rax,[cu_stream]
    ret
wan_gpu_set_stream:
    mov [cu_stream],rdi
    xor eax,eax
    ret

; Track owned handles separately from the selected (possibly borrowed)
; stream. Keep shutdown independent of context ownership and the C runtime.
%define HANDLE_CAP 256
%macro managed 5
section .bss
%1_handles: resq HANDLE_CAP
section .text
extern %3, %4
global wan_gpu_%2:function, wan_gpu_%1_destroy:function
wan_gpu_%2:
    push rbx
    mov rbx,%5
%ifidn %1,graph_exec
    ; flags=0 also supplies NULL error node on the Win64 v2 fallback.
    xor edx,edx
    xor ecx,ecx
    xor r8d,r8d
%endif
    call %3 wrt ..plt
    test eax,eax
    jnz %%return
    lea rdi,[%1_handles]
    mov ecx,HANDLE_CAP
    repne scasq
    mov rdx,[rbx]
    jne %%full
    mov [rdi-8],rdx
%%return:
    pop rbx
    ret
%%full:
    mov qword [rbx],0
    mov rdi,rdx
    call %4 wrt ..plt
    mov eax,2                   ; CUDA_ERROR_OUT_OF_MEMORY
    pop rbx
    ret
wan_gpu_%1_destroy:
    push rbx
    mov rbx,rdi
    call %4 wrt ..plt
    test eax,eax
    jnz %%return
%ifidn %1,stream
    cmp rbx,[cu_stream]
    jne %%scan
    mov qword [cu_stream],0
%%scan:
%endif
    lea rdi,[%1_handles]
    mov ecx,HANDLE_CAP
    mov rax,rbx
    repne scasq
    jne %%done
    mov qword [rdi-8],0
%%done:
    xor eax,eax
    pop rbx
    ret
%endmacro
managed stream,stream_create,cuStreamCreate,cuStreamDestroy_v2,rdi
managed graph,stream_end_capture,cuStreamEndCapture,cuGraphDestroy,rsi
managed graph_exec,graph_instantiate,cuGraphInstantiateWithFlags,cuGraphExecDestroy,rdi

; Called from shutdown with aligned stack and first error in ebx.
%macro drain_handles 2
    push r12
    push r13
    lea r12,[%1_handles]
    mov r13d,HANDLE_CAP
%%loop:
    xor edi,edi
    xchg rdi,[r12]
    test rdi,rdi
    jz %%next
    call %2 wrt ..plt
    test ebx,ebx
    cmovz ebx,eax
%%next:
    add r12,8
    dec r13d
    jnz %%loop
    pop r13
    pop r12
%endmacro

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
