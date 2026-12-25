section .bss
shift_state: resb 1
section .rodata
keys: db 0,0,'1234567890-=',8,0,'qwertyuiop[]',13,0,"asdfghjkl;'`",0,92,'zxcvbnm,./',0,'*',0,' '
shift_keys: db 0,0,'!@#$%^&*()_+',8,0,'QWERTYUIOP{}',13,0,'ASDFGHJKL:"~',0,'|','ZXCVBNM<>?',0,'*',0,' '
section .text
ps2_init:
    mov ecx,100000
.wait:
    in al,0x64
    test al,2
    jz .enable
    pause
    dec ecx
    jnz .wait
    ret
.enable:
    mov al,0xae
    out 0x64,al
    mov ecx,256
.flush:
    in al,0x64
    test al,1
    jz .done
    in al,0x60
    dec ecx
    jnz .flush
.done:
    ret
ps2_key:
    pause
    in al,0x64
    cmp al,0xff
    je .empty
    test al,1
    jz .empty
    test al,32
    jz .read
    in al,0x60
    jmp .empty
.read:
    in al,0x60
    movzx ecx,al
    and al,127
    mov dl,1
    cmp al,42
    je .shift
    inc dl
    cmp al,54
    jne .key
.shift:
    or [shift_state],dl
    test cl,128
    jz .empty
    not dl
    and [shift_state],dl
.empty:
    stc
    ret
.key:
    xor edx,edx
    mov eax,0x17
    cmp ecx,1
    je .ok
    mov eax,3
    cmp ecx,0x4d
    je .ok
    inc eax
    cmp ecx,0x4b
    je .ok
    cmp ecx,57
    ja .empty
    lea rax,[keys]
    cmp byte [shift_state],0
    je .lookup
    lea rax,[shift_keys]
.lookup:
    movzx edx,byte [rax+rcx]
    xor eax,eax
    test edx,edx
    jz .empty
.ok:
    clc
    ret
