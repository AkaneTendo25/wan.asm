; The flat image has neither ELF exports nor PLT references.
%unimacro global 1-*
%unimacro extern 1-*
%macro global 1-*
%endmacro
%macro extern 1-*
%endmacro
%define wrt
%define ..plt

; Save the full Windows nonvolatile set before entering SysV code.
%macro enter_sysv 0
 push rbp
 push rbx
 push rdi
 push rsi
 push r12
 push r13
 push r14
 push r15
 sub rsp,168
 %assign i 6
 %rep 10
 vmovdqa [rsp+(i-6)*16],xmm%[i]
 %assign i i+1
 %endrep
 vzeroupper
%endmacro
%macro leave_sysv 0
 %assign i 6
 %rep 10
 vmovdqa xmm%[i],[rsp+(i-6)*16]
 %assign i i+1
 %endrep
 vzeroupper
 add rsp,168
 pop r15
 pop r14
 pop r13
 pop r12
 pop rsi
 pop rdi
 pop rbx
 pop rbp
 ret
%endmacro

; OS shims supply Windows register arguments and up to three stack slots.
; Some internal helpers enter with only 8-byte alignment.
%macro win 1-4
 push rbp
 mov rbp,rsp
 and rsp,-16
 sub rsp,64
 %if %0 > 1
 mov qword [rsp+32],%2
 %endif
 %if %0 > 2
 mov qword [rsp+40],%3
 %endif
 %if %0 > 3
 mov qword [rsp+48],%4
 %endif
 vzeroupper
 call [k_%1]
 mov rsp,rbp
 pop rbp
%endmacro

; One list drives the loader, writable dispatch slots and SysV entry points.
%macro cuda_api 1-*
section .rodata
cuda_names:
%rep %0
 %defstr %%name %1
 %ifidn %1,cuGraphInstantiateWithFlags
 cuda_instantiate_name:
 %endif
 db %%name,0
 %rotate 1
%endrep
 db 0
section .bss
alignb 8
cuda_table: resq %0
section .text
%assign n 0
%rep %0
%1:
 mov rax,[cuda_table+n*8]
 %ifidn %1,cuLaunchKernel
 jmp cuda_launch
 %else
 jmp cuda_call
 %endif
 %assign n n+1
 %rotate 1
%endrep
%endmacro
cuda_api cuInit,cuDeviceGet,cuDeviceGetName,cuDeviceGetAttribute, \
         cuCtxCreate_v2,cuCtxDestroy_v2,cuCtxGetCurrent,cuCtxGetDevice, \
         cuModuleLoadDataEx,cuModuleUnload,cuModuleGetFunction,cuFuncGetAttribute, \
         cuLaunchKernel,cuMemAlloc_v2,cuMemFree_v2,cuMemcpyHtoD_v2, \
         cuMemcpyDtoH_v2,cuMemcpyDtoD_v2,cuMemsetD32_v2,cuCtxSynchronize, \
         cuEventCreate,cuEventDestroy_v2,cuEventRecord,cuEventSynchronize, \
         cuEventElapsedTime,cuStreamCreate,cuStreamDestroy_v2,cuStreamSynchronize, \
         cuMemcpyHtoDAsync_v2,cuMemcpyDtoHAsync_v2,cuMemcpyDtoDAsync_v2,cuMemsetD32Async, \
         cuStreamBeginCapture_v2,cuStreamEndCapture,cuGraphLaunch,cuGraphExecDestroy, \
         cuGraphDestroy,cuGraphInstantiateWithFlags

cuda_launch:
 push rbp
 mov rbp,rsp
 and rsp,-16
 sub rsp,96
 ; Arguments 7..11 follow the SysV return address.
 %assign i 0
 %rep 5
 mov r10,[rbp+16+i*8]
 mov [rsp+48+i*8],r10
 %assign i i+1
 %endrep
 jmp cuda_regs
cuda_call:
 push rbp
 mov rbp,rsp
 and rsp,-16
 sub rsp,48
cuda_regs:
 mov [rsp+32],r8
 mov [rsp+40],r9
 mov r9,rcx
 mov r8,rdx
 mov rdx,rsi
 mov rcx,rdi
 vzeroupper
 call rax
 mov rsp,rbp
 pop rbp
 ret
