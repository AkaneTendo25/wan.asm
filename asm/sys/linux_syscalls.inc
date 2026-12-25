%ifndef WIN64
%macro sys 1
%%again:
 mov eax,%1
 syscall
 cmp rax,-4
 je %%again
 test rax,rax
 js fatal
%endmacro

%endif
%macro save 0
 push rbp
 push rbx
 push r12
 push r13
 push r14
 push r15
 sub rsp,8
%endmacro
%macro restore 0
 add rsp,8
 pop r15
 pop r14
 pop r13
 pop r12
 pop rbx
 pop rbp
 vzeroupper
 ret
%endmacro
%ifndef WIN64
section .text
fatal:
%ifdef GPU_EXE
 mov rdi,[wd_fd]
 cmp rdi,-1
 je .exit
 ; Avoid the checked syscall wrapper while handling a fatal error.
 mov eax,3
 syscall
 mov rdi,[arg_out]
 mov eax,87                    ; unlink
 syscall
.exit:
%endif
 mov edi,2
 mov eax,231
 syscall
 ud2

write_all:
 test rdx,rdx
 jz .done
 sys 1
 jz fatal
 add rsi,rax
 sub rdx,rax
 jmp write_all
.done:
 ret
%endif
