; live_parse_cfg(rdi=ASCII, esi=length, rdx=12 dwords), returns 0 or -1.
; Only recognized keys are parsed. Decimal lr accepts a signed exponent.
default rel
section .rodata
lc_defaults: dd 28,4,0.0003,1337,0,0,0,1,1,1,40,0
lc_keys: db 'steps',0,'preview_every',0,'lr',0,'seed',0,'angle',0
         db 'timesteps',0,'record',0,'save_lora',0,'save_previews',0,'audio',0,'max_record_frames',0,'rotate_at',0,0
lc_ten: dq 10.0
section .text
global live_parse_cfg
live_parse_cfg:
    mov r8,rdi
    mov esi,esi
    lea r9,[rdi+rsi]
    mov rdi,rdx
    lea rsi,[lc_defaults]
    mov ecx,12
    rep movsd
.line:
    cmp r8,r9
    jae .done
    mov al,[r8]
    cmp al,32
    ja .start
    inc r8
    jmp .line
.start:
    lea rsi,[lc_keys]
    xor r10d,r10d
.match:
    mov rdi,r8
.char:
    lodsb
    test al,al
    jz .equals
    cmp rdi,r9
    jae .done
    scasb
    je .char
.next:
    lodsb
    test al,al
    jnz .next
    inc r10d
    cmp byte [rsi],0
    jne .match
.skip:
    cmp r8,r9
    jae .done
    inc r8
    cmp byte [r8-1],10
    jne .skip
    jmp .line
.equals:
    cmp rdi,r9
    jae .done
    cmp byte [rdi],'='
    je .value
    cmp byte [rdi],' '
    je .space
    cmp byte [rdi],9
    jne .skip
.space:
    inc rdi
    jmp .equals
.value:
    inc rdi
    cmp rdi,r9
    jae .bad
    cmp byte [rdi],' '
    je .value
    cmp byte [rdi],9
    je .value
    mov r8,rdi
.end:
    cmp r8,r9
    jae .parse
    cmp byte [r8],32
    jbe .parse
    cmp byte [r8],'#'
    je .parse
    inc r8
    jmp .end
.parse:
    cmp rdi,r8
    je .bad
    cmp r10d,5
    je .mode
    cmp r10d,2
    je .float
    xor eax,eax
.uint:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .bad
    imul rax,10
    add rax,rcx
    mov r11d,eax
    cmp r11,rax
    jne .bad
    inc rdi
    cmp rdi,r8
    jb .uint
    cmp r10d,6
    jb .put
    cmp r10d,10
    jae .put
    cmp eax,1
    ja .bad
.put:
    mov [rdx+r10*4],eax
    jmp .skip
.mode:
    mov rcx,r8
    sub rcx,rdi
    xor eax,eax
    cmp ecx,4
    jne .uniform
    cmp dword [rdi],'dmd4'
    je .put
    jmp .bad
.uniform:
    cmp ecx,7
    jne .bad
    cmp dword [rdi],'unif'
    jne .bad
    cmp dword [rdi+3],'form'
    jne .bad
    inc eax
    jmp .put
.float:
    xorpd xmm0,xmm0
    xor esi,esi
    xor r11d,r11d
.mant:
    movzx eax,byte [rdi]
    inc rdi
    cmp al,'.'
    je .point
    cmp al,'e'
    je .exp
    cmp al,'E'
    je .exp
    sub eax,'0'
    cmp eax,9
    ja .bad
    cvtsi2sd xmm1,eax
    mulsd xmm0,[lc_ten]
    addsd xmm0,xmm1
    sub esi,r11d
    jmp .more
.point:
    inc r11d
    cmp r11d,1
    ja .bad
.more:
    cmp rdi,r8
    jb .mant
    jmp .scale
.exp:
    cmp rdi,r8
    jae .bad
    mov r11d,1
    cmp byte [rdi],'-'
    jne .plus
    neg r11d
    jmp .sign
.plus:
    cmp byte [rdi],'+'
    jne .digits
.sign:
    inc rdi
.digits:
    xor ecx,ecx
.ex:
    cmp rdi,r8
    jae .bad
    movzx eax,byte [rdi]
    sub eax,'0'
    cmp eax,9
    ja .bad
    imul ecx,10
    add ecx,eax
    cmp ecx,99
    ja .bad
    inc rdi
    cmp rdi,r8
    jb .ex
    imul ecx,r11d
    add esi,ecx
.scale:
    test esi,esi
    jz .convert
    js .divide
    mulsd xmm0,[lc_ten]
    dec esi
    jmp .scale
.divide:
    divsd xmm0,[lc_ten]
    inc esi
    jmp .scale
.convert:
    cvtsd2ss xmm0,xmm0
    movd eax,xmm0
    test eax,eax
    jz .bad
    cmp eax,0x7f800000
    jb .put
.bad:
    mov eax,-1
    ret
.done:
    mov eax,[rdx]
    dec eax
    cmp eax,199
    ja .bad
    xor eax,eax
    ret
