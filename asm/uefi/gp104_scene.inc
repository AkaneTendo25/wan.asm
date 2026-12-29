; SysV live_scene(BGRX*, float *rgb_nhwc, uint32_t degrees).
; Orthographic sphere with latitude/longitude checks above a perspective plane.
default rel
section .rodata
ls_scale: dd 0.00392156862745
ls_deg: dd 57.295779513
section .text
global live_scene
live_scene:
    push rbx
    push rbp
    sub rsp,24
    mov eax,edx
    xor edx,edx
    mov ecx,360
    div ecx
    mov [rsp+12],edx
    xor ebp,ebp
.row:
    mov ebx,-160
.pixel:
    mov eax,ebx
    imul eax,eax
    lea r8d,[rbp-83]
    mov ecx,r8d
    imul ecx,ecx
    add eax,ecx
    mov edx,64*64
    sub edx,eax
    jns .ball
    cmp ebp,110
    jae .floor
    imul eax,ebp,0x020100
    add eax,0x222073
    jmp .store
.floor:
    lea r9d,[rbp-98]
    mov eax,ebx
    imul eax,eax
    lea edx,[rbp-158]
    imul edx,edx
    imul edx,20
    add edx,eax
    mov eax,0x211c39
    cmp edx,3400
    jb .store
    mov eax,240
    xor edx,edx
    div r9d
    mov r10d,eax
    lea eax,[rbx+rbx]
    cdq
    idiv r9d
    test edx,edx
    jns .tile
    dec eax
.tile:
    xor eax,r10d
    test al,1
    mov eax,0x38416a
    mov edx,0x82bdcc
    cmovnz eax,edx
    jmp .store
.ball:
    mov [rsp],ebx
    mov [rsp+4],edx
    fild dword [rsp]
    fild dword [rsp+4]
    fsqrt
    fist dword [rsp+8]
    fpatan
    fmul dword [ls_deg]
    fiadd dword [rsp+12]
    fistp dword [rsp]
    mov eax,[rsp]
    add eax,360
    xor edx,edx
    mov ecx,45
    div ecx
    mov r9d,eax
    lea eax,[r8+64]
    shr eax,5
    xor r9d,eax
    mov eax,[rsp+8]
    sub eax,r8d
    sub eax,ebx
    sar eax,1
    add eax,193
    lea ecx,[rbx+26]
    imul ecx,ecx
    lea edx,[r8+31]
    imul edx,edx
    add edx,ecx
    cmp edx,90
    jb .white
    test r9b,1
    jz .white
    shl eax,16
    or eax,0x2141
    jmp .store
.white:
    imul eax,0x010101
.store:
    stosd
    shl eax,8
    mov ecx,3
.channel:
    rol eax,8
    movzx edx,al
    cvtsi2ss xmm0,edx
    mulss xmm0,[ls_scale]
    movss [rsi],xmm0
    add rsi,4
    loop .channel
    inc ebx
    cmp ebx,160
    jl .pixel
    inc ebp
    cmp ebp,192
    jb .row
    add rsp,24
    pop rbp
    pop rbx
    ret


