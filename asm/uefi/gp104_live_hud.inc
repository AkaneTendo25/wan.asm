; Render in canonical BGRX. Only present at a completed GP104 semaphore.
section .bss
lh_text: resb 192
lh_zoom: resd 1
lh_bottom: resd 1
section .rodata
lh_scale: dd 10000.0
lh_range: dd 95.0
section .text
%macro lh_add 1
    section .rodata
%%msg: db %1,0
    section .text
    lea rsi,[%%msg]
    call append_str
%endmacro
%macro lh_num 1
    mov eax,[%1]
    call append_uint
%endmacro
%macro lh_print 4
    mov byte [rdi],0
    lea edi,[%1]
    lea esi,[%2]
    lea rdx,[lh_text]
    mov ecx,%3
    mov r8d,%4
    call gop_draw_str
    lea rdi,[lh_text]
%endmacro

live_draw:
    save
    ; The first encode precedes probe_gpu and owns the original GOP mapping.
    cmp qword [gp_idle_hook],0
    je .paint
    call gp104_therm_guard
    jc gp104_abort_run
    mov [live_temp],eax
.paint:
    mov rdi,[live_buf]
    mov [menu_fb],rdi
    mov ecx,[fb_width]
    mov [fb_stride],ecx
    mov dword [fb_format],1
    imul ecx,[fb_height]
    mov eax,0x080f1c
    rep stosd
    mov eax,1
    cmp dword [fb_width],1344
    jb .zoom
    cmp dword [fb_height],720
    jb .zoom
    inc eax
.zoom:
    mov [lh_zoom],eax
    imul ebp,eax,320
    mov r13d,[fb_width]
    shr r13d,1
    lea r12d,[r13-16]
    sub r12d,ebp
    add r13d,16
    imul edx,eax,192
    mov ebx,[fb_height]
    sub ebx,edx
    shr ebx,1
    sub ebx,48
    lea eax,[rbx+rdx+36]
    mov [lh_bottom],eax
    lea rdi,[lh_text]
    lh_add 'WAN.ASM OS-FREE LIVE SELF-TRAINER / 0 OS / GTX 1070 SM_61'
    lh_print r12,rbx-96,0xf1f6ff,2
    cmp qword [gp_idle_hook],0
    je .timing
    lh_num live_temp
    lh_add 'C  '
.timing:
    lh_num live_step_ms
    lh_add ' MS/STEP   STEP '
    lh_num gt_step_idx
    lh_add '/'
    lh_num gt_steps
    lh_add '   '
    imul eax,[live_phase],9
    lea rsi,[live_phases]
    add rsi,rax
    call append_str
    test byte [live_keys],8
    jz .keys
    lh_add ' SAVE ON'
.keys:
    lh_print r12,rbx-70,0xffbc66,2
    lh_add 'SPACE:PAUSE   R:ANGLE   M:MUTE   S:SAVE   ESC:EXIT'
    lh_print r12,rbx-45,0xa5bed7,1
    lh_add 'TARGET 320X192 [PROCEDURAL 3D - TAEHV ENC]'
    lh_print r12,rbx-17,0x52ead3,[lh_zoom]
    lh_add 'LIVE LORA PREVIEW [4-STEP DMD - TAEHV DEC] STEP '
    lh_num live_last
    lh_print r13,rbx-17,0xff9988,[lh_zoom]
    mov edi,r12d
    lea r9,[live_left]
    mov r8d,0x34c8b7
    call lh_panel
    mov edi,r13d
    lea r9,[live_right]
    mov r8d,0xe47568
    call lh_panel
    mov ebx,[lh_bottom]
    lea rdi,[lh_text]
    lh_add 'LOSS '
    movss xmm0,[gt_stats_host]
    call lh_fixed
    lh_add '   GNORM '
    movss xmm0,[gt_stats_host+4]
    call lh_fixed
    lh_print r12,rbx-14,0xf1f6ff,[lh_zoom]
    lh_add 'MOD / 44100 HZ   '
    imul eax,[live_phase],9
    lea rsi,[live_phases]
    add rsi,rax
    call append_str
    lh_print r13,rbx-14,0xf1f6ff,[lh_zoom]
    mov edi,r12d
    mov esi,ebx
    mov edx,ebp
    mov ecx,112
    mov r8d,0x101f33
    call gop_fill_rect
    mov edi,r13d
    mov esi,ebx
    mov edx,ebp
    mov ecx,112
    mov r8d,0x101f33
    call gop_fill_rect
    call lh_graph
    call lh_scope
    imul eax,[gt_step_idx],100
    xor edx,edx
    div dword [gt_steps]
    mov edi,eax
    mov esi,0x52ead3
    call gop_draw_progress
    mov rdi,[live_phys]
    mov [menu_fb],rdi
    mov eax,[live_pitch]
    mov [fb_stride],eax
    mov eax,[live_fmt]
    mov [fb_format],eax
    call lh_present
    jc gp_dispatch_error
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

lh_fixed:
    mulss xmm0,[lh_scale]
    cvtss2si eax,xmm0
    xor edx,edx
    mov ecx,10000
    div ecx
    call append_uint
    mov al,'.'
    stosb
    mov eax,edx
    add eax,10000
    push rdi
    call append_uint
    pop rsi
    mov eax,[rsi+1]
    mov [rsi],eax
    dec rdi
    ret

lh_panel:
    push rdi
    push r9
    dec edi
    lea esi,[rbx-1]
    lea edx,[rbp+2]
    imul ecx,[lh_zoom],192
    add ecx,2
    call gop_fill_rect
    pop rsi
    pop rdi
    mov eax,[fb_width]
    imul eax,ebx
    add edi,eax
    mov rax,[live_buf]
    lea rdi,[rax+rdi*4]
    mov r8d,[fb_width]
    sub r8d,ebp
    shl r8d,2
    mov edx,192
.row:
    mov r9d,[lh_zoom]
.repeat:
    mov ecx,320
.pixel:
    lodsd
    stosd
    cmp dword [lh_zoom],1
    je .single
    stosd
.single:
    loop .pixel
    add rdi,r8
    dec r9d
    jz .next
    sub rsi,1280
    jmp .repeat
.next:
    dec edx
    jnz .row
    ret

lh_graph:
    mov ecx,[gt_step_idx]
    test ecx,ecx
    jz .done
    lea rsi,[live_loss]
    xorps xmm1,xmm1
.max:
    maxss xmm1,[rsi+rcx*4]
    loop .max
    movd eax,xmm1
    test eax,eax
    jz .done
    mov r8d,1
.plot:
    mov eax,r8d
    dec eax
    imul eax,ebp
    xor edx,edx
    div dword [gt_steps]
    lea edi,[r12+rax]
    lea rsi,[live_loss]
    movss xmm0,[rsi+r8*4]
    divss xmm0,xmm1
    mulss xmm0,[lh_range]
    cvtss2si ecx,xmm0
    inc ecx
    lea esi,[rbx+105]
    sub esi,ecx
    mov eax,ebp
    xor edx,edx
    div dword [gt_steps]
    mov edx,eax
    push r8
    mov r8d,0x54dbc9
    call gop_fill_rect
    pop r8
    inc r8d
    cmp r8d,[gt_step_idx]
    jbe .plot
.done:
    ret

lh_scope:
    mov ecx,[pcm_bytes]
    shr ecx,2
    jz .done
    mov rax,[hda_stream]
    test rax,rax
    jz .timer
    mov eax,[rax+4]
    shr eax,2
    jmp .pos
.timer:
    call live_elapsed
    imul rax,441
    xor edx,edx
    mov edi,10
    div rdi
.pos:
    xor edx,edx
    div rcx
    lea rsi,[mod_scope]
    mov r8d,[fb_width]
    lea edi,[rbx+15]
    imul edi,r8d
    add edi,r13d
    mov rax,[live_buf]
    lea rdi,[rax+rdi*4]
    xor r9d,r9d
.x:
    lea r10,[rdx+rdx*4]
    xor r11d,r11d
.channel:
    movsx eax,byte [rsi+r10]
    sar eax,4
    add eax,r11d
    imul eax,r8d
    cdqe
    mov dword [rdi+rax*4],0xff9988
    inc r10
    add r11d,20
    cmp r11d,100
    jb .channel
    inc edx
    cmp edx,ecx
    jb .next
    xor edx,edx
.next:
    add rdi,4
    inc r9d
    cmp r9d,ebp
    jb .x
.done:
    ret

; GOP may alias either temporary GPU aperture. Rebind only while idle,
; invalidate all PDBs and restore the compute window before returning.
lh_present:
    xor ebx,ebx
    cmp qword [gp_idle_hook],0
    je .copy
    mov rax,rdi
    sub rax,[bar1]
    cmp rax,0x10000000
    jae .second
    mov ebx,0x1704
    mov edx,[saved_bar1]
    jmp .bind
.second:
    mov rax,rdi
    sub rax,[bar2]
    cmp rax,0x2000000
    jae .copy
    mov ebx,0x1714
    mov edx,[saved_bar2]
.bind:
    mov ebp,[r15+rbx]
    mov byte [live_fw_window],1
    mov [r15+rbx],edx
    call wait_bars
    jc .out
.copy:
    mov rsi,[live_buf]
    mov edx,[live_pitch]
    sub edx,[fb_width]
    shl edx,2
    mov r8d,[fb_height]
.row:
    mov ecx,[fb_width]
    cmp dword [live_fmt],0
    je .rgb
    rep movsd
    jmp .advance
.rgb:
    lodsd
    bswap eax
    shr eax,8
    stosd
    loop .rgb
.advance:
    add rdi,rdx
    dec r8d
    jnz .row
    sfence
    test ebx,ebx
    jz .out
    mov [r15+rbx],ebp
    call wait_bars
    jc .out
    mov byte [live_fw_window],0
.out:
    ret
