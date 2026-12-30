default rel
section .rodata
legacy_instantiate: db "cuGraphInstantiate_v2",0
driver_name: db "nvcuda.dll",0
driver_error: db "Cannot load nvcuda.dll or resolve required CUDA Driver API",13,10
driver_error_size equ $-driver_error
section .bss
; Allow UTF-8 expansion of a 32767 UTF-16 code unit command line.
cmd_buffer: resb 131072
counter_freq: resq 1
workers: resd 1
stopping: resd 1
alignb 64
ticket: resd 1
alignb 64
; Each worker owns a wake event, completion event and thread handle.
worker_records: resq 63*3
section .text
win64_entry:
 enter_sysv
 lea rcx,[driver_name]
 win LoadLibraryA
 test rax,rax
 jz .missing
 mov rbx,rax
 lea rsi,[cuda_names]
 lea rdi,[cuda_table]
.resolve:
 mov rcx,rbx
 mov rdx,rsi
 win GetProcAddress
 test rax,rax
 jnz .resolved
 lea rdx,[cuda_instantiate_name]
 cmp rsi,rdx
 jne .missing
 mov rcx,rbx
 lea rdx,[legacy_instantiate]
 win GetProcAddress
.resolved:
 test rax,rax
 jz .missing
 stosq
.next:
 lodsb
 test al,al
 jnz .next
 cmp byte [rsi],0
 jne .resolve
 lea rcx,[counter_freq]
 win QueryPerformanceFrequency
 test eax,eax
 jz fatal
 win GetCommandLineA
 mov rsi,rax
 ; Space for argc, argv and sentinel, within the committed stack.
 sub rsp,0x40020
 lea rbx,[rsp+8]
 lea rdi,[cmd_buffer]
.skip:
 lodsb
 test al,al
 jz .ready
 cmp al,32
 je .skip
 cmp al,9
 je .skip
 dec rsi
 mov [rbx],rdi
 add rbx,8
 xor edx,edx
.char:
 xor ecx,ecx
.slashes:
 lodsb
 cmp al,92
 jne .emit
 inc ecx
 jmp .slashes
.emit:
 mov r8b,al
 mov al,92
 cmp r8b,34
 jne .plain
 shr ecx,1
 rep stosb
 jc .literal
 test edx,edx
 jz .toggle
 cmp byte [rsi],34
 jne .toggle
 inc rsi
 jmp .literal
.toggle:
 xor edx,1
 jmp .char
.plain:
 rep stosb
 test r8b,r8b
 jz .end
 test edx,edx
 jnz .literal
 cmp r8b,32
 je .end
 cmp r8b,9
 je .end
.literal:
 mov al,r8b
 stosb
 jmp .char
.end:
 xor eax,eax
 stosb
 test r8b,r8b
 jnz .skip
.ready:
 mov qword [rbx],0
 sub rbx,rsp
 shr rbx,3
 dec rbx
 mov [rsp],rbx
 jmp _start                     ; exits via ExitProcess, never returns
.missing:
 mov edi,2
 lea rsi,[driver_error]
 mov edx,driver_error_size
 call write_all
fatal:
 mov rcx,[wd_fd]
 cmp rcx,-1
 je .exit
 win CloseHandle
 mov rcx,[arg_out]
 win DeleteFileA
.exit:
 mov edi,2
win_exit:
 mov ecx,edi
 win ExitProcess
 ud2

now:
 sub rsp,8
 mov rcx,rsp
 win QueryPerformanceCounter
 test eax,eax
 jz fatal
 pop rax
 mov ecx,1000000
 mul rcx
 div qword [counter_freq]
 ret

allocate:
 xor ecx,ecx
 mov rdx,rsi
 mov r8d,0x3000
 mov r9d,4
 win VirtualAlloc
 test rax,rax
 jz fatal
 ret
deallocate:
 ; release keeps its checkpoint and region table live across this call.
 push r8
 push r9
 mov rcx,rdi
 xor edx,edx
 mov r8d,0x8000
 win VirtualFree
 pop r9
 pop r8
 test eax,eax
 jz fatal
 ret
unmap:
 mov rcx,rdi
 win UnmapViewOfFile
 test eax,eax
 jz fatal
 ret

map_file:
 push rbx
 sub rsp,16
 mov rcx,rsi
 mov edx,0x80000000
 mov r8d,1
 xor r9d,r9d
 win CreateFileA,3,128,0
 cmp rax,-1
 je fatal
 mov rbx,rax
 mov rcx,rax
 mov rdx,rsp
 win GetFileSizeEx
 test eax,eax
 jz fatal
 mov rcx,rbx
 xor edx,edx
 mov r8d,2
 xor r9d,r9d
 win CreateFileMappingA,0,0
 test rax,rax
 jz fatal
 mov [rsp+8],rax
 mov rcx,rbx
 win CloseHandle
 mov rcx,[rsp+8]
 mov edx,4
 xor r8d,r8d
 xor r9d,r9d
 win MapViewOfFile,0
 test rax,rax
 jz fatal
 mov rbx,rax
 mov rcx,[rsp+8]
 win CloseHandle
 mov rax,rbx
 pop rdx
 add rsp,8
 pop rbx
 mov rsi,rdx
 ret

create_file:
 mov eax,2                      ; CREATE_ALWAYS
 jmp open_output
create_new:
 mov eax,1                      ; CREATE_NEW for dataset packaging
open_output:
 mov rcx,rsi
 mov edx,0x40000000
 xor r8d,r8d
 xor r9d,r9d
 win CreateFileA,rax,128,0
 cmp rax,-1
 je fatal
 mov rdi,rax
 ret
close_file:
 mov rcx,rdi
 win CloseHandle
 test eax,eax
 jz fatal
 ret
seek_file:
 mov rcx,rdi
 mov rdx,rsi
 xor r8d,r8d
 xor r9d,r9d
 win SetFilePointerEx
 test eax,eax
 jz fatal
 ret
write_all:
 push rbx
 push r12
 push rax
 mov r12,rdx
 mov rbx,rdi
 cmp rdi,2
 ja .loop
 mov ecx,-10
 sub ecx,edi
 win GetStdHandle
 mov rbx,rax
.loop:
 test r12,r12
 jz .done
 mov rcx,rbx
 mov rdx,rsi
 mov r8d,0x40000000
 cmp r12,r8
 cmovb r8,r12
 mov r9,rsp
 win WriteFile,0
 test eax,eax
 jz fatal
 mov eax,[rsp]
 test eax,eax
 jz fatal
 add rsi,rax
 sub r12,rax
 jmp .loop
.done:
 xor edx,edx
 pop rax
 pop r12
 pop rbx
 ret

; Preserve the distinction between absent sidecars and other I/O errors.
file_exists:
 mov rcx,rdi
 win GetFileAttributesA
 cmp eax,-1
 je .error
 xor eax,eax
 ret
.error:
 win GetLastError
 cmp eax,2
 jne fatal
 mov rax,-2
 ret

pool_start:
 save
 dec edi
 cmp edi,63
 ja fatal
 mov [workers],edi
 mov dword [stopping],0
 mov ebx,edi
 lea r12,[worker_records]
.more:
 test ebx,ebx
 jz .done
 %rep 2
 xor ecx,ecx
 xor edx,edx
 xor r8d,r8d
 xor r9d,r9d
 win CreateEventA
 test rax,rax
 jz fatal
 mov [r12],rax
 add r12,8
 %endrep
 xor ecx,ecx
 xor edx,edx
 lea r8,[worker_callback]
 lea r9,[r12-16]
 win CreateThread,0,0
 test rax,rax
 jz fatal
 mov [r12],rax
 add r12,8
 dec ebx
 jmp .more
.done:
 restore

signal_event:
 win SetEvent
 test eax,eax
 jz fatal
 ret
wait_handle:
 mov edx,-1
 win WaitForSingleObject
 test eax,eax
 jnz fatal
 ret
worker_callback:
 enter_sysv
 mov r12,rcx
.loop:
 mov rcx,[r12]
 call wait_handle
 cmp dword [stopping],0
 jne .end
 call steal
 mov rcx,[r12+8]
 call signal_event
 jmp .loop
.end:
 xor eax,eax
 leave_sysv

pool_stop:
 mov dword [stopping],1
 jmp win_dispatch
run_jobs:
 mov dword [ticket],0
win_dispatch:
 save
 lea r12,[worker_records]
 imul ebx,[workers],24
 add rbx,r12
.broadcast:
 cmp r12,rbx
 je .local
 mov rcx,[r12]
 call signal_event
 add r12,24
 jmp .broadcast
.local:
 cmp dword [stopping],0
 jne .join
 call steal
.join:
 lea r12,[worker_records]
.wait:
 cmp r12,rbx
 je .done
 cmp dword [stopping],0
 jne .shutdown
 mov rcx,[r12+8]
 call wait_handle
 add r12,24
 jmp .wait
.shutdown:
 mov rcx,[r12+16]
 call wait_handle
 %rep 3
 mov rdi,[r12]
 call close_file
 add r12,8
 %endrep
 jmp .wait
.done:
 cmp dword [stopping],0
 je .return
 mov dword [workers],0
 mov dword [stopping],0
.return:
 restore
