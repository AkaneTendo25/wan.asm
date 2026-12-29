%include "uefi/gp104_scene.inc"
%include "uefi/gp104_live_cfg.inc"
; One contiguous LoaderData block. Encoder and decoder never run concurrently.
LM equ 1048576
L_HEAP equ 40*LM
L_HEAP_SIZE equ 384*LM
L_STACK equ L_HEAP+L_HEAP_SIZE+8*LM
L_SCRATCH equ L_STACK
L_OUTPUT equ L_SCRATCH+68*LM
L_HUD equ L_OUTPUT+GT_OUT_BYTES
L_DMA equ 4096+44100*30*4
section .rodata
live_cfg_path: dw __utf16__('\LIVE_TRAIN.CFG'),0
live_enc_path: dw __utf16__('\TAEHV_ENC.WBIN'),0
live_cap_path: dw __utf16__('\LIVE_CAP.BIN'),0
live_pcm_path: dw __utf16__('\LIVE_AUD.PCM'),0
live_missing: db 'LIVE NEEDS GP104 FW / WAN / PROMPT / TAEHV / TAEHV ENC / RAM',0
live_saved: db 'LORA IN RAM - PRESS ESC TO RETURN',0
live_phases: db 'ENCODE  ',0,'PREVIEW ',0,'TRAIN   ',0,'PAUSED  ',0
live_embedded_mod:
    incbin "examples/neon_highway.mod"
live_embedded_end:
live_embedded_size: dd live_embedded_end - live_embedded_mod
section .bss
live_mode: resb 1
live_refresh: resb 1
live_fw_window: resb 1
live_cfg:
lv_steps: resd 1
lv_every: resd 1
lv_lr: resd 1
lv_seed: resd 1
lv_angle: resd 1
lv_uniform: resd 1
lv_record: resd 1
lv_lora: resd 1
lv_previews: resd 1
lv_audio: resd 1
lv_limit: resd 1
lv_rotate_at: resd 1
live_enc: resq 1
live_mod: resq 1
live_mod_size: resq 1
live_buf: resq 1
live_cap: resq 1
live_tail: resq 1
live_cap_bytes: resq 1
live_crc: resd 1
live_snapshot: resq 1
live_phys: resq 1
live_pitch: resd 1
live_fmt: resd 1
live_div: resd 1
live_cw: resd 1
live_ch: resd 1
live_start_t: resq 1
live_next: resq 1
live_step_ms: resd 1
live_temp: resd 1
live_last: resd 1
live_phase: resd 1
live_keys: resd 1
live_loss: resd 201
live_left: resd 61440
live_right: resd 61440
live_rgb: resd 184320
live_z: resd 15360
section .text

; Read up to EAX bytes plus one sentinel. R8 path, RDI destination.
live_read:
    sub rsp,40
    inc eax
    mov [written],rax
    mov r9d,1
    call open_file
    test rax,rax
    jnz .out
    mov rcx,[file]
    lea rdx,[written]
    mov r8,rdi
    call [rcx+32]
    mov rbx,rax
    mov rcx,[file]
    call [rcx+16]
    or rax,rbx
.out:
    add rsp,40
    ret

live_load:
    sub rsp,40
    mov rcx,[file]
    call [rcx+16]
    lea r8,[live_cfg_path]
    lea rdi,[gt_cfg_buf]
    mov eax,4095
    call live_read
    test rax,rax
    jnz .bad
    mov esi,[written]
    cmp esi,4095
    ja .bad
    lea rdi,[gt_cfg_buf]
    lea rdx,[live_cfg]
    call live_parse_cfg
    test eax,eax
    jnz .bad
    xor ecx,ecx
    xor edx,edx
    xor r8d,r8d
    xor r9d,r9d
    call [r12+0x100]
    call gp_load_model_prompt
    test eax,eax
    jnz .bad
    mov eax,[width]
    mov [fb_width],eax
    mov eax,[gp_height]
    mov [fb_height],eax
    mov eax,[stride]
    mov [live_pitch],eax
    mov eax,[pixel_format]
    mov [live_fmt],eax
    call live_size
    jc .bad
    mov r8,[gt_dat_alloc]
    shr r8,12
    xor ecx,ecx
    mov edx,2
    lea r9,[gt_dat_ptr]
    call [r12+0x28]
    test rax,rax
    jnz .bad
    mov rdi,[gt_dat_ptr]
    mov [live_enc],rdi
    lea r8,[live_enc_path]
    mov eax,2949824
    call live_read
    test rax,rax
    jnz .bad
    cmp qword [written],2949824
    jne .bad
    mov rdi,[gt_dat_ptr]
    add rdi,3*LM
    mov [taehv_ptr],rdi
    lea r8,[path_taehv]
    mov eax,19717056
    call live_read
    test rax,rax
    jnz .bad
    mov rax,[written]
    mov [taehv_size],rax
    call live_setup
    jc .bad
    mov eax,[lv_record]
    or eax,[lv_audio]
    jz .ok
    mov rdi,[gt_dat_ptr]
    add rdi,23*LM
    lea r8,[mod_path]
    mov eax,16*LM
    call live_read
    test rax,rax
    jnz .embedded
    mov rax,[written]
    cmp rax,16*LM
    ja .embedded
    mov [live_mod],rdi
    mov [live_mod_size],rax
.embedded:
    cmp dword [lv_audio],0
    je .software
    call hda_find
    cmp qword [hda_bar],0
    je .software
    mov eax,-1
    mov [hda_dma],rax
    mov ecx,1
    mov edx,2
    mov r8d,(L_DMA+4095)/4096
    lea r9,[hda_dma]
    call [r12+0x28]
    test rax,rax
    jz .ok
.software:
    ; Without low DMA pages use the unused tail of the mapped model block.
    mov qword [hda_bar],0
    mov rax,[wbin_ptr]
    add rax,AUTO_BYTES-6*LM
    mov [hda_dma],rax
.ok:
    say 'LIVE_STEPS='
    mov eax,[lv_steps]
    call decimal
    say ' LIVE_PREVIEW_EVERY='
    mov eax,[lv_every]
    call decimal
    call newline
    line 'LIVE_INPUT_OK'
    xor eax,eax
    jmp .out
.bad:
    line 'LIVE_INPUT_ERROR'
    mov eax,1
.out:
    add rsp,40
    ret

live_map:
    cmp byte [live_mode],0
    je .done
    mov rax,[hda_dma]
    test rax,rax
    jz .done
    lea rdx,[rax+L_DMA]
    call map_range
    mov rax,[hda_bar]
    test rax,rax
    jz .done
    lea rdx,[rax+16384]
    mov ecx,0x9b
    call map_range
    mov ecx,0x83
.done:
    ret

live_size:
    cmp qword [gp_gop_base],0
    je .bad
    mov eax,[fb_width]
    mov edx,[fb_height]
    cmp eax,800
    jb .bad
    cmp edx,600
    jb .bad
    imul rax,rdx
    cmp rax,16777216
    ja .bad
    lea rax,[rax*4+L_HUD+4095]
    and rax,-4096
    mov [gt_dat_alloc],rax
    mov qword [live_cap_bytes],0
    cmp dword [lv_record],0
    je .ok
    mov ecx,1
.down:
    mov eax,[fb_width]
    xor edx,edx
    div ecx
    mov [live_cw],eax
    mov eax,[fb_height]
    xor edx,edx
    div ecx
    mov [live_ch],eax
    imul eax,[live_cw]
    cmp dword [live_cw],1280
    ja .smaller
    cmp eax,960000
    jbe .budget
.smaller:
    inc ecx
    jmp .down
.budget:
    mov [live_div],ecx
    lea ebx,[rax*4+32]
    ; Reserve all full-resolution pairs first, then fit HUDs into 160 MiB.
    mov eax,[lv_steps]
    mov ecx,[lv_every]
    test ecx,ecx
    jz .ends
    dec eax
    xor edx,edx
    div ecx
    jmp .count
.ends:
    xor eax,eax
.count:
    add eax,2
    imul esi,eax,245760+64
    add esi,64+184320
    mov eax,160*LM
    sub eax,esi
    xor edx,edx
    div ebx
    cmp eax,[lv_limit]
    cmova eax,[lv_limit]
    mov [lv_limit],eax
    imul eax,ebx
    lea eax,[rax+rsi+4095]
    and eax,-4096
    mov [live_cap_bytes],rax
    add [gt_dat_alloc],rax
.ok:
    clc
    ret
.bad:
    stc
    ret

live_setup:
    mov rsi,[live_enc]
    mov rax,'WANASM01'
    cmp [rsi],rax
    jne .bad
    cmp dword [rsi+8],1
    jne .bad
    cmp dword [rsi+12],8
    jne .bad
    mov rsi,[taehv_ptr]
    test rsi,rsi
    jz .bad
    mov rcx,[taehv_size]
    cmp rcx,19717056
    je .dec
    cmp rcx,10056128
    jne .bad
.dec:
    cmp [rsi],rax
    jne .bad
    cmp dword [rsi+8],1
    jne .bad
    cmp dword [rsi+12],3
    jne .bad
    cmp dword [rsi+60],1
    jne .bad
    ; Pin the tensor directory before entering the decoder's fatal validator.
    mov ecx,4224
    call crc32_bytes
    cmp qword [taehv_size],19717056
    jne .int8
    cmp eax,0x12c358eb
    jne .bad
    jmp .scratch
.int8:
    cmp eax,0x8e89d39b
    jne .bad
.scratch:
    mov edi,192
    mov esi,320
    mov edx,1
    call taehv_enc_scratch
    cmp rax,L_HEAP_SIZE
    ja .bad
    mov rax,[gt_dat_ptr]
    lea rcx,[rax+L_OUTPUT]
    mov [gt_out_ptr],rcx
    lea rcx,[rax+L_SCRATCH]
    mov [d_scratch],rcx
    lea rcx,[rax+L_HUD]
    mov [live_buf],rcx
    add rax,[gt_dat_alloc]
    sub rax,[live_cap_bytes]
    mov [live_cap],rax
    mov rax,[gp_gop_base]
    mov [live_phys],rax
    mov eax,1
    mov edx,24
    mov ecx,40
    call d_set_geometry
    jc .bad
    call gt_cfg_defaults
    mov eax,[lv_steps]
    mov [gt_steps],eax
    mov eax,[lv_seed]
    mov [gt_seed],eax
    mov [gt_preview_seed],eax
    mov eax,[lv_lr]
    mov [gt_lr_f],eax
    mov byte [gp_train_mode],1
    mov byte [live_mode],1
    mov byte [gt_ok],0
    mov byte [live_fw_window],0
    mov dword [live_keys],0
    mov dword [live_last],0
    mov dword [live_step_ms],0
    mov dword [gt_step_idx],0
    mov qword [gt_stats_host],0
    mov qword [live_next],0
    lea rdi,[live_right]
    xor eax,eax
    mov ecx,61440
    rep stosd
    ret
.bad:
    stc
    ret

live_start:
    ; The armed path has no EBS allocator. Seed its sole free extent from
    ; LoaderData. The encoder borrows this space while the decoder is idle.
    mov rax,[gt_dat_ptr]
    lea rcx,[rax+L_HEAP]
    mov [extents],rcx
    add rcx,L_HEAP_SIZE
    mov [extents+8],rcx
    lea rsp,[rax+L_STACK]
    call ps2_init
    call live_prepare
    jc .fail
    call probe_gpu
.fail:
    jmp restore

live_prepare:
    call live_encode
    jc .out
    mov rdi,[hda_dma]
    test rdi,rdi
    jz .ready
    cmp byte [auto_mode],0
    jne .armed_audio
    lea rax,[embedded_mod]
    cmp [mod_base],rax
    jne .ready
    mov rax,[hda_stream]
    test rax,rax
    jz .builtin
    mov byte [rax],0
    call hda_delay
    mov qword [hda_stream],0
    jmp .builtin
.armed_audio:
    add rdi,4096
    mov rsi,[live_mod]
    mov rdx,[live_mod_size]
    test rsi,rsi
    jz .builtin
    call tracker_render
    cmp dword [pcm_bytes],0
    jne .audio
.builtin:
    mov rdi,[hda_dma]
    add rdi,4096
    lea rsi,[live_embedded_mod]
    mov edx,[live_embedded_size]
    cmp edx,6144
    ja .fail
    call tracker_render
.audio:
    cmp dword [pcm_bytes],0
    je .fail
    cmp dword [lv_audio],0
    je .ready
    call hda_play_pcm
.ready:
    call ticks
    mov [live_start_t],rax
    call live_capture_init
    clc
.out:
    ret
.fail:
    stc
    ret

live_stop:
    mov byte [live_fw_window],0
    cmp byte [live_mode],0
    je .done
    mov qword [gp_idle_hook],0
    mov byte [live_refresh],0
    cmp byte [hda_touched],0
    je .done
    mov rax,[hda_stream]
    test rax,rax
    jz .rings
    and byte [rax],~2
    call hda_delay
    mov qword [hda_stream],0
.rings:
    mov rbx,[hda_bar]
    test rbx,rbx
    jz .done
    mov byte [rbx+0x4c],0
    mov byte [rbx+0x5c],0
    mfence
    mov eax,[hda_bdf]
    add eax,4
    call hda_config
    mov ax,[hda_command]
    out dx,ax
.done:
    ret

live_menu:
    save
    cmp byte [fw_ready],1
    jne .missing
    mov byte [gt_ok],0
    call gp_check_model
    jne .missing
    lea rdi,[live_enc_path]
    call cached_file
    cmp rdx,2949824
    jne .missing
    mov [live_enc],rax
    lea rdi,[path_prompt]
    call cached_file
    test rdx,rdx
    jz .missing
    cmp rdx,8*LM
    ja .missing
    test edx,16383
    jnz .missing
    mov r13,rax
    mov r14,rdx
    xor esi,esi
    lea rdx,[live_cfg]
    call live_parse_cfg
    mov rax,[menu_fb]
    mov [gp_gop_base],rax
    add rax,[fb_size]
    mov [fb_end],rax
    mov eax,[fb_stride]
    mov [live_pitch],eax
    mov eax,[fb_format]
    mov [live_fmt],eax
    call live_size
    jc .missing
    mov rsi,[gt_dat_alloc]
    mov r11,-2
    call take_pages
    test rax,rax
    jz .missing
    mov [gt_dat_ptr],rax
    mov [prompt],rax
    mov rdi,rax
    mov rsi,r13
    mov rcx,r14
    rep movsb
    call live_setup
    jc .release
    cmp qword [hda_dma],0
    jne .ready
    call hda_start
.ready:
    call live_prepare
    jc .release
    ; Reuse the reserved codec heap instead of requiring a second free
    ; extent in the post-EBS allocator. Prompt occupies only the first 8 MiB.
    mov rdi,[gt_dat_ptr]
    add rdi,8*LM
    lea rsi,[extents]
    mov ecx,(ext_end-extents)/8
    rep movsq
    lea rdi,[extents]
    xor eax,eax
    mov ecx,(ext_end-extents)/8
    rep stosq
    mov rax,[gt_dat_ptr]
    add rax,L_HEAP
    mov [extents],rax
    add rax,L_HEAP_SIZE
    mov [extents+8],rax
    mov byte [gr_running],0
    mov rax,[arena]
    lea rdi,[rax+PD3]
    mov ecx,(0x70000-PD3)/8
    xor eax,eax
    rep stosq
    call prepare_dma
    call probe_gpu
    mov qword [gp_idle_hook],0
    mov byte [live_refresh],0
    call cleanup_gpu
    mov rsi,[gt_dat_ptr]
    add rsi,8*LM
    lea rdi,[extents]
    mov ecx,(ext_end-extents)/8
    rep movsq
    cmp byte [gt_ok],1
    jne .release
    test byte [live_keys],4
    jnz .release
    lea rdi,[live_saved]
    mov esi,0x68ffda
    call gop_status_line
.wait:
    call ps2_key
    jc .wait
    cmp eax,0x17
    jne .wait
.release:
    mov byte [live_fw_window],0
    mov byte [live_mode],0
    mov byte [gp_train_mode],0
    mov qword [prompt],0
    cmp byte [gt_ok],1
    jne .free_all
    ; Retain one complete safetensors image across the menu return.
    mov rdi,[live_snapshot]
    mov esi,GT_OUT_BYTES
    call deallocate
    mov rax,[gt_out_ptr]
    mov [live_snapshot],rax
    mov rdi,[gt_dat_ptr]
    mov esi,L_OUTPUT
    call deallocate
    mov rdi,[gt_dat_ptr]
    add rdi,L_HUD
    mov rsi,[gt_dat_alloc]
    sub rsi,L_HUD
    jmp .free
.free_all:
    mov rdi,[gt_dat_ptr]
    mov rsi,[gt_dat_alloc]
.free:
    call deallocate
    cmp byte [gt_ok],1
    je .return
.missing:
    lea rdi,[live_missing]
    mov esi,0xff8060
    call gop_status_line
    call ticks
    imul rcx,[tsc_ms],3000
    add rcx,rax
.delay:
    pause
    call ticks
    cmp rax,rcx
    jb .delay
.return:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

live_encode:
    mov dword [live_phase],0
    say 'LIVE_ANGLE='
    mov eax,[lv_angle]
    call decimal
    call newline
    lea rdi,[live_left]
    lea rsi,[live_rgb]
    mov edx,[lv_angle]
    call live_scene
    call live_draw
    call ticks
    push rbp
    push rax
    mov rbp,rsp
    and rsp,-16
    sub rsp,8
    mov rdi,[live_enc]
    lea rsi,[live_rgb]
    lea rdx,[live_z]
    mov rcx,[gt_dat_ptr]
    add rcx,L_HEAP
    mov r8d,192
    mov r9d,320
    push 1
    call taehv_enc
    mov rcx,[rbp]
    lea rsp,[rbp+8]
    pop rbp
    test eax,eax
    jnz .bad
    call ticks
    sub rax,rcx
    xor edx,edx
    div qword [tsc_ms]
    push rax
    say 'LIVE_ENC_MS='
    pop rax
    call decimal
    say ' LIVE_TARGET_CRC32='
    lea rsi,[live_z]
    mov ecx,15360
.check:
    lodsd
    and eax,0x7f800000
    cmp eax,0x7f800000
    je .bad
    loop .check
    lea rsi,[live_z]
    mov ecx,61440
    call crc32_bytes
    call hex8
    call newline
    clc
    ret
.bad:
    line 'LIVE_ENCODER_ERROR'
    stc
    ret

live_sample_t:
    cmp dword [lv_uniform],0
    je .dmd
    call gt_uniform
    fstp dword [gt_cur_t_f]
    ret
.dmd:
    mov eax,[gt_step_idx]
    and eax,3
    imul eax,12
    lea rcx,[d_euler]
    mov eax,[rcx+rax]
    mov [gt_cur_t_f],eax
    ret

live_run:
    mov [dispatch_rsp],rsp
    lea rax,[live_idle]
    mov [gp_idle_hook],rax
    call gt_session_init
    lea rsi,[live_z]
    call gt_set_target_latent_f32
.preview:
    mov dword [live_phase],1
    call live_draw
    call gt_preview_4step
    mov rdi,[taehv_ptr]
    mov rsi,[taehv_size]
    mov rdx,[gt_preview_ptr]
    mov ecx,24
    lea r8,[live_rgb]
    mov r9d,40
    mov r10d,1
    push rbp
    mov rbp,rsp
    and rsp,-16
    call decode_impl
    mov rsp,rbp
    pop rbp
    lea rsi,[live_rgb]
    lea rdi,[live_right]
    mov ecx,61440
.pixel:
    xor eax,eax
%assign ch 0
%rep 3
    movss xmm0,[rsi+ch*61440*4]
    mulss xmm0,[d_f_255]
    cvtss2si edx,xmm0
    shl eax,8
    or eax,edx
%assign ch ch+1
%endrep
    stosd
    add rsi,4
    loop .pixel
    mov eax,[gt_step_idx]
    mov [live_last],eax
    call live_draw
    call live_capture
.control:
    call live_keys_poll
    test byte [live_keys],4
    jnz .exit
    mov eax,[gt_step_idx]
    cmp eax,[gt_steps]
    jae .done
    mov ecx,[lv_rotate_at]
    test ecx,ecx
    jz .check_rot
    cmp eax,ecx
    jne .check_rot
    mov dword [lv_rotate_at],0
    or byte [live_keys],2
.check_rot:
    test byte [live_keys],2
    jz .pause
    and byte [live_keys],~2
    add dword [lv_angle],30
    call live_encode
    jc gp104_abort_run
    lea rsi,[live_z]
    call gt_set_target_latent_f32
.pause:
    test byte [live_keys],1
    jz .train
    mov dword [live_phase],3
    call gp104_therm_guard
    jc gp104_abort_run
    call live_draw
    call ticks
    imul rcx,[tsc_ms],50
    add rcx,rax
.wait:
    pause
    call ticks
    cmp rax,rcx
    jb .wait
    jmp .control
.train:
    mov dword [live_phase],2
    call gt_train_one_step
    mov eax,[gt_step_idx]
    lea rcx,[live_loss]
    mov edx,[gt_stats_host]
    mov [rcx+rax*4],edx
    cmp eax,[gt_steps]
    je .preview
    mov ecx,[lv_every]
    test ecx,ecx
    jz .update
    xor edx,edx
    div ecx
    test edx,edx
    jz .preview
.update:
    call live_draw
    jmp .control
.exit:
    mov dword [lv_lora],1
    mov eax,[gt_step_idx]
    cmp eax,[live_last]
    jne .preview
    line 'LIVE_EARLY_EXIT'
.done:
    call gt_export_lora_mem
    mov qword [gp_idle_hook],0
    mov byte [live_refresh],0
    say 'TRAIN_TOTAL_MS='
    call ticks
    sub rax,[gt_total_t0]
    xor edx,edx
    div qword [tsc_ms]
    call decimal
    call newline
    mov byte [gt_ok],1
    line 'TRAIN_OK'
    ret

live_keys_poll:
    call ps2_key
    jc .out
    cmp eax,0x17
    jne .space
    or byte [live_keys],4
    ret
.space:
    cmp dl,' '
    jne .letter
    xor byte [live_keys],1
    ret
.letter:
    or dl,32
    cmp dl,'m'
    je hda_toggle
    cmp dl,'s'
    jne .angle
    mov dword [lv_lora],1
    or byte [live_keys],8
.angle:
    cmp dl,'r'
    jne .out
    or byte [live_keys],2
.out:
    ret

; Queue expensive presentation only after the current command's semaphore.
live_idle:
    cmp byte [live_refresh],2
    je .draw
    call ticks
    cmp rax,[live_next]
    jb .out
    imul rdx,[tsc_ms],100
    add rax,rdx
    mov [live_next],rax
    call live_keys_poll
    mov byte [live_refresh],1
.out:
    ret
.draw:
    mov byte [live_refresh],0
    jmp live_draw

live_refresh_done:
    mov byte [live_refresh],2
    call gp_call_idle
    cmp byte [live_fw_window],0
    jne gp_dispatch_error
    ret

%include "uefi/gp104_live_hud.inc"
%include "uefi/gp104_live_capture.inc"
