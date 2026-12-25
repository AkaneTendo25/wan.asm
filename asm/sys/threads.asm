default rel
section .bss
alignb 64
epoch: resd 1
workers: resd 1
pending: resd 1
stopping: resd 1
stacks: resq 64
tids: resd 64
alignb 64
ticket: resd 1
section .text
%macro futex 2
 lea rdi,[%1]
 mov esi,%2
 xor r10d,r10d
 mov eax,202
 syscall
 cmp rax,-11
 je %%done
 cmp rax,-4
 je %%done
 test rax,rax
 js fatal
%%done:
%endmacro
global pool_start,pool_stop
pool_start:
 save
 dec edi
 cmp edi,63
 ja fatal
 mov [workers],edi
 mov dword [stopping],0
 mov ebp,[epoch]
 xor ebx,ebx
 lea r12,[stacks]
 lea r13,[tids]
.more:
 cmp ebx,[workers]
 jae .done
 mov esi,65536
 call allocate
 mov [r12+rbx*8],rax
 lea rsi,[rax+65536]
 mov edi,0x310f00 ; VM FS FILES SIGHAND THREAD PARENT_SETTID CHILD_CLEARTID
 lea rdx,[r13+rbx*4]
 mov r10,rdx
 xor r8d,r8d
 sys 56
 jz worker
 inc ebx
 jmp .more
.done:
 restore
worker:
 cmp ebp,[epoch]
 jne .run
 mov edx,ebp
 futex epoch,0
 jmp worker
.run:
 mov ebp,[epoch]
 cmp dword [stopping],0
 jne .exit
 call steal
 lock dec dword [pending]
 jnz worker
 mov edx,1
 futex pending,1
 jmp worker
.exit:
 xor edi,edi
 mov eax,60
 syscall
 ud2

broadcast:
 lock inc dword [epoch]
 mov edx,64
 futex epoch,1
 ret

run_jobs:
 sub rsp,8
 mov dword [ticket],0
 mov eax,[workers]
 mov [pending],eax
 test eax,eax
 jz .local
 call broadcast
.local:
 call steal
.wait:
 mov edx,[pending]
 test edx,edx
 jz .done
 futex pending,0
 jmp .wait
.done:
 add rsp,8
 ret

pool_stop:
 save
 mov dword [stopping],1
 call broadcast
 lea r12,[stacks]
 lea r13,[tids]
 xor ebx,ebx
.join:
 cmp ebx,[workers]
 jae .end
 mov edx,[r13+rbx*4]
 test edx,edx
 jz .free
 futex r13+rbx*4,0
 jmp .join
.free:
 mov rdi,[r12+rbx*8]
 mov esi,65536
 call deallocate
 inc ebx
 jmp .join
.end:
 mov dword [workers],0
 restore
