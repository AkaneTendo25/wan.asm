; WLIV0001. The last header dword checks bytes 64..EOF with CRC32.
live_capture_init:
    cmp dword [lv_record],0
    je .done
    mov rdi,[live_cap]
    mov rax,'WLIV0001'
    stosq
    mov eax,1
    stosd
    stosd
    mov eax,[fb_width]
    stosd
    mov eax,[fb_height]
    stosd
    mov eax,[live_cw]
    stosd
    mov eax,[live_ch]
    stosd
    mov eax,320
    stosd
    mov eax,192
    stosd
    xor eax,eax
    stosd
    stosd
    mov eax,44100
    stosd
    mov eax,2
    stosd
    mov eax,16
    stosd
    xor eax,eax
    stosd
    lea rsi,[live_left]
    call live_store_rgb
    mov [live_tail],rdi
.done:
    ret

live_store_rgb:
    mov ecx,61440
.loop:
    lodsd
    bswap eax
    shr eax,8
    stosw
    shr eax,16
    stosb
    loop .loop
    ret

live_elapsed:
    call ticks
    sub rax,[live_start_t]
    xor edx,edx
    div qword [tsc_ms]
    ret

live_record_header:
    stosd
    mov eax,[gt_step_idx]
    stosd
    mov eax,r9d
    stosd
    mov rax,[gt_stats_host]
    stosq
    mov eax,[live_temp]
    stosd
    mov eax,[lv_angle]
    stosd
    mov eax,ecx
    stosd
    ret

live_capture:
    cmp dword [lv_record],0
    je .done
    call live_elapsed
    mov r9d,eax
    mov r8,[live_cap]
    mov rdi,[live_tail]
    mov eax,[r8+40]
    cmp eax,[lv_limit]
    jae .pair
    inc eax
    cmp eax,[lv_limit]
    jne .hud
    test byte [live_keys],4
    jnz .hud
    mov eax,[gt_step_idx]
    cmp eax,[gt_steps]
    jne .pair
.hud:
    inc dword [r8+40]
    mov ecx,[live_cw]
    imul ecx,[live_ch]
    shl ecx,2
    mov eax,1
    call live_record_header
    mov rsi,[live_buf]
    mov r10d,[live_div]
    shl r10d,2
    mov r11d,[fb_width]
    imul r11d,r10d
    mov edx,[live_ch]
.row:
    mov rcx,rsi
    mov eax,[live_cw]
.col:
    movsd
    lea rsi,[rsi+r10-4]
    dec eax
    jnz .col
    lea rsi,[rcx+r11]
    dec edx
    jnz .row
.pair:
    inc dword [r8+44]
    mov eax,2
    mov ecx,184320
    call live_record_header
    lea rsi,[live_right]
    call live_store_rgb
    mov eax,3
    mov ecx,61440
    call live_record_header
    mov rsi,[gt_preview_ptr]
    rep movsb
    mov [live_tail],rdi
.done:
    ret

live_save:
    sub rsp,40
    say 'LIVE_RECORD='
    mov eax,[lv_record]
    call decimal
    say ' LIVE_SAVE_LORA='
    mov eax,[lv_lora]
    call decimal
    say ' LIVE_SAVE_PREVIEWS='
    mov eax,[lv_previews]
    call decimal
    call newline
    cmp dword [lv_lora],0
    je .preview
    call gp_save_lora
    test eax,eax
    jnz .out
    line 'LORA_OUT.ST_OK'
.preview:
    cmp dword [lv_previews],0
    je .record
    call gp_save_preview
    test eax,eax
    jnz .out
    line 'PREVIEW.F32_OK'
.record:
    cmp dword [lv_record],0
    je .ok
    mov rsi,[live_cap]
    mov rcx,[live_tail]
    sub rcx,rsi
    mov [live_cap_bytes],rcx
    add rsi,64
    sub ecx,64
    call crc32_bytes
    mov rsi,[live_cap]
    mov [rsi+60],eax
    mov ecx,[live_cap_bytes]
    call crc32_bytes
    mov [live_crc],eax
    lea r8,[live_cap_path]
    mov r9,[live_cap]
    mov r10,[live_cap_bytes]
    call gt_save_checked
    test eax,eax
    jnz .out
    line 'LIVE_CAP.BIN_OK'
    mov rsi,[hda_dma]
    add rsi,4096
    mov ecx,[pcm_bytes]
    call crc32_bytes
    mov [live_crc],eax
    lea r8,[live_pcm_path]
    mov r9,[hda_dma]
    add r9,4096
    mov r10d,[pcm_bytes]
    call gt_save_checked
    test eax,eax
    jnz .out
    line 'LIVE_AUD.PCM_OK'
.ok:
    line 'LIVE_TRAIN_OK'
    xor eax,eax
.out:
    add rsp,40
    ret

live_check_capture:
    say 'LIVE_CAP_BYTES='
    mov rax,[rsp+40]
    call decimal
    say ' LIVE_CAP_CRC32_DISK='
    jmp live_check_crc
live_check_pcm:
    say 'LIVE_AUD_BYTES='
    mov rax,[rsp+40]
    call decimal
    say ' LIVE_AUD_CRC32_DISK='
live_check_crc:
    mov eax,r13d
    call hex8
    call newline
    xor eax,eax
    cmp r13d,[live_crc]
    setne al
    jmp gt_save_checked.out
