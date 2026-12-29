; SysV live_scene(BGRX*, float *rgb_nhwc, uint32_t degrees).
; Even 30-deg steps: Boing sphere on sunset + blue checkered floor (bit-exact at 0 deg).
; Odd  30-deg steps: Neon cyan-emerald 3D pyramid on dark midnight laser grid.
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
    mov eax,edx
    xor edx,edx
    mov ecx,30
    div ecx
    and eax,1
    mov [rsp+16],eax
    xor ebp,ebp
.row:
    mov ebx,-160
.pixel:
    cmp dword [rsp+16],0
    jne .scene1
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
    jmp .store
.scene1:
    ; Neon emerald-cyan 3D pyramid (y in 14..156, half_w = (y-14)*3/4)
    cmp ebp,14
    jb .s1_bg
    cmp ebp,156
    ja .s1_bg
    lea r8d,[rbp-14]
    lea r9d,[r8+r8*2]
    shr r9d,2
    mov eax,ebx
    neg eax
    cmovl eax,ebx
    cmp eax,r9d
    jg .s1_bg
    ; Bright outer border or base edge
    mov ecx,r9d
    sub ecx,eax
    cmp ecx,2
    jbe .s1_edge
    cmp ebp,154
    jae .s1_edge
    ; 3D angled ridge at x = -(r8 >> 3)
    mov r10d,r8d
    shr r10d,3
    neg r10d
    mov ecx,ebx
    sub ecx,r10d
    mov edx,ecx
    neg edx
    cmovl edx,ecx
    cmp edx,1
    jbe .s1_ridge
    test ecx,ecx
    jns .s1_right
    ; Left lit face: bright neon lime-emerald + horizontal glow stripes
    test r8d,15
    jz .s1_lstripe
    mov eax,r8d
    shr eax,2
    add eax,36
    shl eax,16
    mov edx,244
    mov ecx,r8d
    shr ecx,2
    sub edx,ecx
    shl edx,8
    or eax,edx
    mov edx,r8d
    shr edx,1
    add edx,120
    or eax,edx
    jmp .store
.s1_lstripe:
    mov eax,0x88ffe4
    jmp .store
.s1_right:
    ; Right shaded face: deep emerald-teal + subtle stripes
    test r8d,15
    jz .s1_rstripe
    mov eax,0x060000
    mov edx,r8d
    shr edx,1
    add edx,78
    shl edx,8
    or eax,edx
    mov edx,r8d
    shr edx,1
    add edx,92
    or eax,edx
    jmp .store
.s1_rstripe:
    mov eax,0x24d4be
    jmp .store
.s1_edge:
    mov eax,0xc8fff2
    jmp .store
.s1_ridge:
    mov eax,0x7cffea
    jmp .store
.s1_bg:
    cmp ebp,118
    jae .s1_floor
    cmp ebp,116
    jae .s1_horiz
    ; Deep midnight starry sky with subtle teal horizon gradient
    cmp ebp,104
    jae .s1_sky
    imul eax,ebx,73
    imul edx,ebp,197
    xor eax,edx
    lea ecx,[rbx+rbp]
    imul ecx,ecx,31
    xor eax,ecx
    test eax,0x1ff
    jnz .s1_sky
    mov eax,0xb0fff0
    jmp .store
.s1_sky:
    mov eax,0x030000
    mov edx,ebp
    shr edx,2
    lea ecx,[edx+8]
    shl ecx,8
    or eax,ecx
    add edx,20
    or eax,edx
    jmp .store
.s1_horiz:
    mov eax,0x18e0b4
    jmp .store
.s1_floor:
    ; Perspective dark obsidian floor with glowing neon emerald laser grid
    lea r9d,[rbp-104]
    mov eax,560
    xor edx,edx
    div r9d
    test eax,3
    jnz .s1_vgrid
    cmp edx,18
    jb .s1_gridline
.s1_vgrid:
    mov eax,ebx
    shl eax,4
    cdq
    idiv r9d
    test eax,15
    jz .s1_gridline
    ; Subtle emerald glow reflection right under pyramid base
    cmp ebp,172
    jae .s1_dark
    cmp ebp,156
    jb .s1_dark
    mov eax,ebx
    neg eax
    cmovl eax,ebx
    lea ecx,[rbp-156]
    shl ecx,2
    mov edx,106
    sub edx,ecx
    cmp eax,edx
    jge .s1_dark
    mov eax,0x093c3a
    jmp .store
.s1_dark:
    mov eax,0x040d18
    jmp .store
.s1_gridline:
    mov eax,0x00e898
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


