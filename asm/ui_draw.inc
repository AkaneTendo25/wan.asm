; Shared 2D framebuffer primitives (5x7 bitmap font, rectangles, progress bar, status banner).
; Used by both OS-free UEFI (BOOTX64.EFI / BOOTX64_UEFI_BS.EFI) and native Windows GPU UI (wan_gpu.exe --ui).
; Requires: fb_base (qword), fb_width (dword), fb_height (dword), fb_stride (dword), fb_format (dword: 1=BGRX, 0=RGBX).

section .rodata
; Index 0..9 = '0'..'9', 10..35 = 'A'..'Z', 36=' ', 37='.', 38=':', 39='/', 40='-', 41='+', 42='[', 43=']'
font5x7:
    db 0x3E,0x51,0x49,0x45,0x3E ; 0
    db 0x00,0x42,0x7F,0x40,0x00 ; 1
    db 0x42,0x61,0x51,0x49,0x46 ; 2
    db 0x21,0x41,0x45,0x4B,0x31 ; 3
    db 0x18,0x14,0x12,0x7F,0x10 ; 4
    db 0x27,0x45,0x45,0x45,0x39 ; 5
    db 0x3C,0x4A,0x49,0x49,0x30 ; 6
    db 0x01,0x71,0x09,0x05,0x03 ; 7
    db 0x36,0x49,0x49,0x49,0x36 ; 8
    db 0x06,0x49,0x49,0x29,0x1E ; 9
    db 0x7E,0x11,0x11,0x11,0x7E ; A
    db 0x7F,0x49,0x49,0x49,0x36 ; B
    db 0x3E,0x41,0x41,0x41,0x22 ; C
    db 0x7F,0x41,0x41,0x22,0x1C ; D
    db 0x7F,0x49,0x49,0x49,0x41 ; E
    db 0x7F,0x09,0x09,0x09,0x01 ; F
    db 0x3E,0x41,0x49,0x49,0x7A ; G
    db 0x7F,0x08,0x08,0x08,0x7F ; H
    db 0x00,0x41,0x7F,0x41,0x00 ; I
    db 0x20,0x40,0x41,0x3F,0x01 ; J
    db 0x7F,0x08,0x14,0x22,0x41 ; K
    db 0x7F,0x40,0x40,0x40,0x40 ; L
    db 0x7F,0x02,0x0C,0x02,0x7F ; M
    db 0x7F,0x04,0x08,0x10,0x7F ; N
    db 0x3E,0x41,0x41,0x41,0x3E ; O
    db 0x7F,0x09,0x09,0x09,0x06 ; P
    db 0x3E,0x41,0x51,0x21,0x5E ; Q
    db 0x7F,0x09,0x19,0x29,0x46 ; R
    db 0x46,0x49,0x49,0x49,0x31 ; S
    db 0x01,0x01,0x7F,0x01,0x01 ; T
    db 0x3F,0x40,0x40,0x40,0x3F ; U
    db 0x1F,0x20,0x40,0x20,0x1F ; V
    db 0x3F,0x40,0x38,0x40,0x3F ; W
    db 0x63,0x14,0x08,0x14,0x63 ; X
    db 0x07,0x08,0x70,0x08,0x07 ; Y
    db 0x61,0x51,0x49,0x45,0x43 ; Z
    db 0x00,0x00,0x00,0x00,0x00 ; space
    db 0x00,0x60,0x60,0x00,0x00 ; .
    db 0x00,0x36,0x36,0x00,0x00 ; :
    db 0x20,0x10,0x08,0x04,0x02 ; /
    db 0x08,0x08,0x08,0x08,0x08 ; -
    db 0x08,0x08,0x3E,0x08,0x08 ; +
    db 0x00,0x7F,0x41,0x41,0x00 ; [
    db 0x00,0x41,0x41,0x7F,0x00 ; ]
%ifndef UEFI
    db 0x14,0x14,0x14,0x14,0x14 ; =
    db 0x63,0x13,0x08,0x64,0x63 ; %
    db 0x08,0x14,0x22,0x41,0x00 ; <
    db 0x41,0x22,0x14,0x08,0x00 ; >
%endif

section .text
; Helper: convert 0x00RRGGBB in eax to pixel format (BGRX=1 keeps as-is, RGBX=0 swaps R<->B)
gop_color:
    cmp dword [fb_format], 0
    jne .done
    mov ecx, eax
    and eax, 0x0000FF00
    mov edx, ecx
    shr edx, 16
    and edx, 0xFF
    or  eax, edx
    and ecx, 0xFF
    shl ecx, 16
    or  eax, ecx
.done:
    ret

; gop_fill_rect(edi=x, esi=y, edx=w, ecx=h, r8d=0x00RRGGBB)
gop_fill_rect:
    save
    cmp qword [fb_base], 0
    je .done
    test edx, edx
    jle .done
    test ecx, ecx
    jle .done
    mov r12d, edi
    mov r13d, esi
    mov r14d, edx
    mov r15d, ecx
    mov eax, [fb_width]
    sub eax, r12d
    jle .done
    cmp r14d, eax
    cmova r14d, eax
    mov eax, [fb_height]
    sub eax, r13d
    jle .done
    cmp r15d, eax
    cmova r15d, eax
    mov eax, r8d
    call gop_color
    mov ebx, eax
    mov ebp, [fb_stride]
    mov r8, [fb_base]
.row:
    mov eax, r13d
    imul rax, rbp
    add rax, r12
    lea rdi, [r8 + rax*4]
    mov eax, ebx
    mov ecx, r14d
    rep stosd
    inc r13d
    dec r15d
    jnz .row
.done:
    restore

; Draw centered horizontal progress bar: edi = percent (0..100), esi = 0x00RRGGBB fill color
gop_draw_progress:
    save
    cmp qword [fb_base], 0
    je .done
    mov r12d, edi
    cmp r12d, 100
    jbe .ok_p
    mov r12d, 100
.ok_p:
    mov r13d, esi
    mov eax, [fb_width]
    imul eax, 6
    xor edx, edx
    mov ecx, 10
    div ecx
    mov r14d, eax                       ; bar_w
    mov eax, [fb_width]
    sub eax, r14d
    shr eax, 1
    mov r15d, eax                       ; bar_x
    mov ebx, [fb_height]
    sub ebx, 52                         ; bar_y
    lea edi, [r15d - 2]
    lea esi, [ebx - 2]
    lea edx, [r14d + 4]
    mov ecx, 20
    mov r8d, 0x00334155
    call gop_fill_rect
    mov edi, r15d
    mov esi, ebx
    mov edx, r14d
    mov ecx, 16
    mov r8d, 0x001E293B
    call gop_fill_rect
    mov eax, r14d
    imul eax, r12d
    xor edx, edx
    mov ecx, 100
    div ecx
    test eax, eax
    jz .done
    mov edi, r15d
    mov esi, ebx
    mov edx, eax
    mov ecx, 16
    mov r8d, r13d
    call gop_fill_rect
.done:
    restore

; Draw ASCII string at (edi=x, esi=y, rdx=str_ptr, ecx=0x00RRGGBB, r8d=scale 1 or 2)
gop_draw_str:
    save
    cmp qword [fb_base], 0
    je .done
    mov r12d, edi                       ; cur_x
    mov r13d, esi                       ; base_y
    mov r14, rdx                        ; str ptr
    mov r15d, ecx                       ; fg color
    mov ebx, r8d                        ; scale
.ch:
    movzx eax, byte [r14]
    test eax, eax
    jz .done
    inc r14
    cmp eax, 'a'
    jb .map
    cmp eax, 'z'
    ja .map
    sub eax, 32
.map:
    cmp eax, '0'
    jb .sym
    cmp eax, '9'
    jbe .dig
    cmp eax, 'A'
    jb .sym
    cmp eax, 'Z'
    jbe .alpha
.sym:
%ifndef UEFI
%macro hud_symbol 2
    cmp eax,%1
    jne %%next
    mov eax,%2
    jmp .glyph
%%next:
%endmacro
    hud_symbol '=',44
    hud_symbol '%',45
    hud_symbol '<',46
    hud_symbol '>',47
%endif
    cmp eax, '.'
    je .dot
    cmp eax, ':'
    je .col
    cmp eax, '/'
    je .sl
    cmp eax, '-'
    je .dash
    cmp eax, '['
    je .bracket_l
    cmp eax, ']'
    je .bracket_r
    cmp eax, '+'
    je .plus
    mov eax, 36                         ; space
    jmp .glyph
.dig:
    sub eax, '0'
    jmp .glyph
.alpha:
    sub eax, 'A' - 10
    jmp .glyph
.dot:
    mov eax, 37
    jmp .glyph
.col:
    mov eax, 38
    jmp .glyph
.sl:
    mov eax, 39
    jmp .glyph
.dash:
    mov eax, 40
    jmp .glyph
.bracket_l:
    mov eax, 42
    jmp .glyph
.bracket_r:
    mov eax, 43
    jmp .glyph
.plus:
    mov eax, 41
.glyph:
    imul eax, 5
    lea rbp, [font5x7]
    add rbp, rax
    xor ecx, ecx                        ; col 0..4
.col_loop:
    movzx eax, byte [rbp + rcx]
    xor edx, edx                        ; row 0..6
.row_loop:
    bt eax, edx
    jnc .next_row
    push rax
    push rcx
    push rdx
    mov edi, ecx
    imul edi, ebx
    add edi, r12d
    mov esi, edx
    imul esi, ebx
    add esi, r13d
    mov edx, ebx
    mov ecx, ebx
    mov r8d, r15d
    call gop_fill_rect
    pop rdx
    pop rcx
    pop rax
.next_row:
    inc edx
    cmp edx, 7
    jb .row_loop
    inc ecx
    cmp ecx, 5
    jb .col_loop
    imul eax, ebx, 6
    add r12d, eax
    jmp .ch
.done:
    restore

; Draw centered status banner above progress bar: rdi = ASCII string, esi = color
gop_status_line:
    save
    cmp qword [fb_base], 0
    je .done
    mov r12, rdi
    mov r13d, esi
    xor edi, edi
    mov esi, [fb_height]
    sub esi, 86
    js .done
    mov r14d, esi
    mov edx, [fb_width]
    mov ecx, 24
    mov r8d, 0x000D1117
    call gop_fill_rect
    xor ecx, ecx
.len:
    cmp byte [r12 + rcx], 0
    je .got_len
    inc ecx
    jmp .len
.got_len:
    mov eax, [fb_width]
    imul ecx, 12
    sub eax, ecx
    jns .x_ok
    xor eax, eax
.x_ok:
    shr eax, 1
    mov edi, eax
    mov esi, r14d
    mov rdx, r12
    mov ecx, r13d
    mov r8d, 2
    call gop_draw_str
.done:
    restore
