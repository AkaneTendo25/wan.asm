; Armed boots retain EFI file services until after firmware state is
; restored. Without VirtIO, preload USB inputs before ExitBootServices.
WAN_BYTES equ 1487859648
AUTO_BYTES equ 1504*1024*1024
section .rodata
lat_name: dw __utf16__('\GPU_LAT.F32'),0
hud_gp104: db 'GP104 BARE-METAL DIT  GTX 1070 SM_61 SASS  0 OS  0 CUDA...',0
section .text
gp_prepare_boot:
    sub rsp,40
    mov r12,[efi_bs]
    mov rcx,[efi_image]
    lea rdx,[loaded_guid]
    lea r8,[proto]
    call [r12+0x98]
    test rax,rax
    jnz .out
    mov rcx,[proto]
    mov rcx,[rcx+24]
    lea rdx,[fs_guid]
    lea r8,[proto]
    call [r12+0x98]
    test rax,rax
    jnz .out
    mov rcx,[proto]
    lea rdx,[root]
    call [rcx+8]
    test rax,rax
    jnz .out
    lea r8,[arm_name]
    mov r9d,1
    call open_file
    test rax,rax
    jnz .manual
    mov rcx,[file]
    call [rcx+16]
    mov rcx,[efi_image]
    mov rdx,[efi_st]
    add rsp,40
    jmp gp_efi_main
.manual:
    xor ebx,ebx
.bus:
    call scan_bus
    inc ebx
    cmp ebx,256
    jb .bus
    cmp byte [found],0
    je .close
    lea r8,[fw_files+12]
    mov r9d,1
    call open_file
    test rax,rax
    jnz .close
    mov rcx,[file]
    call [rcx+16]
    mov eax,-1
    mov [arena],rax
    mov ecx,1
    mov edx,2
    mov r8d,36*256
    lea r9,[arena]
    call [r12+0x28]
    test rax,rax
    jnz .close
    mov rdi,[arena]
    add rdi,0x1fffff
    and rdi,-0x200000
    mov [arena],rdi
    xor eax,eax
    mov ecx,34*1024*1024/8
    rep stosq
    call prepare_dma
    call read_gp104_fw
.close:
    cmp byte [native_disk],0
    jne .release
    call preload_volume
.release:
    mov rcx,[root]
    call [rcx+16]
.out:
    add rsp,40
    ret

; Physical USB boots have no native VirtIO disk. Keep the requested
; files in LoaderData across ExitBootServices, including prompt reruns.
section .rodata
con_hdr:     dw __utf16__('wan.asm OS-free UEFI Boot (GP104 / AVX2)'),13,10
             dw __utf16__('Preloading USB files into RAM before ExitBootServices...'),13,10,0
con_fw_ok:   dw __utf16__('  GP104 firmware: OK'),13,10,0
con_fw_no:   dw __utf16__('  GP104 firmware: not found (CPU mode)'),13,10,0
con_cr:      dw 13,' ',' ',0
con_sp:      dw ' ',' ',0
con_slash:   dw ' ','/',' ',0
con_mib:     dw __utf16__(' MiB'),0
con_ok:      dw __utf16__('  OK'),13,10,0
con_alloc:   dw __utf16__('  ALLOC FAIL (skipped)'),13,10,0
con_rerr:    dw __utf16__('  READ ERR (skipped)'),13,10,0
con_go:      dw __utf16__('Entering OS-free mode (GOP + ExitBootServices)...'),13,10,0
section .bss
native_disk: resb 1
con_num:     resw 16
section .data
volume_files:
%macro volume_entry 1
    dq %1-volume_files,0,0
%endmacro
    volume_entry path_weights
    volume_entry path_cfg
    volume_entry path_prompt
    volume_entry path_taehv
    volume_entry live_enc_path
    volume_entry path_wan_vae
    volume_entry path_noise
    volume_entry mod_path
    volume_entry path_umt5
volume_end:
section .text
con_clear:
    mov rcx,[efi_st]
    mov rcx,[rcx+0x40]
    test rcx,rcx
    jz .done
    sub rsp,40
    call [rcx+0x30]
    add rsp,40
.done:
    ret
con_puts:
    mov rcx,[efi_st]
    mov rcx,[rcx+0x40]
    test rcx,rcx
    jz .done
    sub rsp,40
    call [rcx+0x08]
    add rsp,40
.done:
    ret
con_u32:
    lea r8,[con_num+30]
    mov word [r8],0
    mov ecx,10
.digit:
    xor edx,edx
    div ecx
    add dl,'0'
    sub r8,2
    movzx edx,dl
    mov [r8],dx
    test eax,eax
    jnz .digit
    mov rdx,r8
    jmp con_puts
con_progress:
    sub rsp,40
    lea rdx,[con_cr]
    call con_puts
    mov rdx,r15
    call con_puts
    lea rdx,[con_sp]
    call con_puts
    mov eax,r14d
    sub eax,ebx
    shr eax,20
    call con_u32
    lea rdx,[con_slash]
    call con_puts
    mov eax,r14d
    shr eax,20
    call con_u32
    lea rdx,[con_mib]
    call con_puts
    add rsp,40
    ret

preload_volume:
    push rbx
    push rbp
    push rdi
    push r13
    push r14
    push r15
    sub rsp,40
    xor ecx,ecx
    xor edx,edx
    xor r8d,r8d
    xor r9d,r9d
    call [r12+0x100]
    call con_clear
    lea rdx,[con_hdr]
    call con_puts
    lea rdx,[con_fw_ok]
    cmp byte [fw_ready],0
    jne .fw_msg
    lea rdx,[con_fw_no]
.fw_msg:
    call con_puts
    lea r13,[volume_files]
.next:
    lea r15,[volume_files]
    add r15,[r13]
    mov r8,r15
    mov r9d,1
    call open_file
    test rax,rax
    jnz .advance
    mov rcx,[file]
    lea rdx,[guid_file_info]
    mov qword [written],512
    lea r8,[written]
    lea r9,[file_info_buf]
    call [rcx+64]
    test rax,rax
    jnz .close
    mov rbx,[file_info_buf+8]
    test rbx,rbx
    jz .close
    mov eax,ebx
    cmp rax,rbx
    jne .close
    mov r14d,ebx
    call con_progress
    xor ecx,ecx
    mov edx,2
    lea r8,[rbx+4095]
    shr r8,12
    lea r9,[r13+8]
    call [r12+0x28]
    test rax,rax
    jz .alloc_ok
    lea rdx,[con_alloc]
    call con_puts
    jmp .close
.alloc_ok:
    mov [r13+16],rbx
    mov rdi,[r13+8]
.read_loop:
    mov ebp,0x800000
    cmp ebx,ebp
    cmovb ebp,ebx
    mov [written],rbp
    mov rcx,[file]
    lea rdx,[written]
    mov r8,rdi
    call [rcx+32]
    test rax,rax
    jnz .read_fail
    mov rax,[written]
    sub rax,rbp
    jnz .read_fail
    add rdi,rbp
    sub ebx,ebp
    call con_progress
    test ebx,ebx
    jnz .read_loop
    mov rcx,[file]
    call [rcx+16]
    lea rdx,[con_ok]
    call con_puts
    jmp .advance
.read_fail:
    mov rcx,[file]
    call [rcx+16]
    mov rcx,[r13+8]
    mov rdx,[r13+16]
    add rdx,4095
    shr rdx,12
    call [r12+0x30]
    mov qword [r13+8],0
    mov qword [r13+16],0
    lea rdx,[con_rerr]
    call con_puts
    jmp .advance
.close:
    mov rcx,[file]
    call [rcx+16]
.advance:
    add r13,24
    lea rax,[volume_end]
    cmp r13,rax
    jb .next
    lea rdx,[con_go]
    call con_puts
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop rdi
    pop rbp
    pop rbx
    ret

cached_file:
    lea rcx,[volume_files]
    sub rdi,rcx
    lea rdx,[volume_end]
.next:
    cmp rdi,[rcx]
    je .found
    add rcx,24
    cmp rcx,rdx
    jb .next
    xor eax,eax
    xor edx,edx
    ret
.found:
    mov rax,[rcx+8]
    mov rdx,[rcx+16]
    ret

gp_cache_bar:
    cmp qword [root_pt],0
    jne .mapped
    cmp r15,rdx
    cmovb r15,rdx
    ret
.mapped:
    mov rdi,rax
    mov rsi,rdx
    sub rsi,rdi
    mov edx,ecx
    and edx,0x1018
    jmp cache_range

gp_check_model:
    cmp qword [wbin_size],WAN_BYTES
    jne .bad
    mov rsi,[wbin_ptr]
    mov ecx,52928
    call crc32_bytes
    cmp eax,0x56af768d
    ret
.bad:
    ret

gp_try_dit:
    cmp byte [fw_ready],1
    jne .cpu
    mov eax,[frames]
    mov edx,[grid_h]
    add edx,edx
    mov ecx,[pixels_w]
    call d_set_geometry
    jc .cpu
    cmp dword [steps],4
    jne .cpu
    cmp dword [cfg_dmd],1
    jne .cpu
    ; Preserve custom shift/times for interactive four-step DMD.
    lea rsi,[step_times]
    lea rdi,[d_custom_times]
    lea rdx,[d_custom_euler]
    mov ecx,4
.times:
    vmovss xmm0,[rsi]
    vmovss [rdi],xmm0
    vcvtss2sd xmm0,xmm0,xmm0
    vdivsd xmm0,xmm0,[thousand]
    vcvtsd2ss xmm1,xmm0,xmm0
    vmovss [rdx],xmm1
    vxorpd xmm0,xmm0,xmm0
    cmp ecx,1
    je .terminal
    vcvtss2sd xmm0,xmm0,[rsi+4]
    vdivsd xmm0,xmm0,[thousand]
.terminal:
    vcvtsd2ss xmm1,xmm0,xmm0
    vmovss [rdx+4],xmm1
    vmovsd xmm1,[one]
    vsubsd xmm1,xmm1,xmm0
    vcvtsd2ss xmm1,xmm1,xmm1
    vmovss [rdx+8],xmm1
    add rdx,12
    add rsi,4
    add rdi,4
    loop .times
    call gp_check_model
    jne .cpu
    mov esi,54*1024*1024
    mov r11,-2
    call take_pages
    test rax,rax
    jz .cpu
    mov [d_scratch],rax
    mov byte [d_ok],0
    mov byte [gr_running],0
    mov rax,[arena]
    lea rdi,[rax+PD3]
    mov ecx,(0x70000-PD3)/8
    xor eax,eax
    rep stosq
    lea rdi,[hud_gp104]
    mov esi,0x0038BDF8
    call gop_status_line
    call prepare_dma
    call probe_gpu
    call cleanup_gpu
    mov rdi,[d_scratch]
    mov esi,54*1024*1024
    call deallocate
    cmp byte [d_ok],1
    jne fatal
    mov eax,1
    ret
.cpu:
    xor eax,eax
    ret

; Interactive GOP OS-free 3D WAN_VAE acceleration on GP104.
; Inputs: rdi=wan_vae_ptr, rsi=wan_vae_size, rdx=latent, ecx=H0, r8=rgb, r9d=W0, r10d=T.
; Returns eax=1 if decoded on GP104, eax=0 to fall back to CPU AVX2.
gp_try_vae:
    cmp byte [fw_ready],1
    jne .cpu
    test rdi,rdi
    jz .cpu
    push rbx
    push rbp
    mov [gv_wbin_ptr],rdi
    mov [gv_wbin_size],rsi
    mov [gv_lat_ptr],rdx
    mov [gv_rgb_ptr],r8
    mov eax,ecx
    mov [gv_h0],rax
    mov eax,r9d
    mov [gv_w0],rax
    mov eax,r10d
    mov [gv_t],rax
    ; Validate WBIN header
    mov rsi,rdi
    mov rcx,[gv_wbin_size]
    call gv_validate_wbin
    test eax,eax
    jnz .fallback
    ; Compute derived sizes with overflow and 32-bit CE byte-count checks
    mov rax,[gv_h0]
    test rax,rax
    jz .fallback
    mov rdx,[gv_w0]
    test rdx,rdx
    jz .fallback
    mul rdx
    test rdx,rdx
    jnz .fallback
    mov [gv_hw0],rax
    mov rcx,[gv_t]
    test rcx,rcx
    jz .fallback
    mov rdx,rax
    imul rdx,rcx
    jo .fallback
    cmp rdx,0x03ffffff
    ja .fallback
    shl rdx,6                   ; 16 * T * hw0 * 4 (<= 0xffffffff)
    mov [gv_lat_size],rdx
    cmp rcx,0x1fffffff
    ja .fallback
    shl rcx,2
    sub rcx,3
    jle .fallback
    mov [gv_out_frames],rcx
    imul rcx,rax
    jo .fallback
    imul rcx,768
    jo .fallback
    mov r11,0xffffffff
    cmp rcx,r11
    ja .fallback
    mov [gv_rgb_size],rcx
    mov esi,GV_SCRATCH_BYTES
    mov r11,-2
    call take_pages
    test rax,rax
    jz .fallback
    mov [gv_scratch],rax
    mov byte [gp_vae_mode],1
    mov byte [gv_ok],0
    mov byte [gr_running],0
    mov rax,[arena]
    lea rdi,[rax+PD3]
    mov ecx,(0x70000-PD3)/8
    xor eax,eax
    rep stosq
    lea rdi,[hud_gp104_vae]
    mov esi,0x00C084FC
    call gop_status_line
    call prepare_dma
    call probe_gpu
    call cleanup_gpu
    mov byte [gp_vae_mode],0
    mov rdi,[gv_scratch]
    mov esi,GV_SCRATCH_BYTES
    call deallocate
    cmp byte [gv_ok],1
    je .done
    cmp byte [screen_off],0
    je .fallback
    jmp fatal
.done:
    pop rbp
    pop rbx
    mov eax,1
    ret
.fallback:
    pop rbp
    pop rbx
.cpu:
    xor eax,eax
    ret

; Fixed four-step DiT autotest preset.
; Priority: \LIVE_TRAIN.CFG -> live trainer; \TRAIN.DAT -> bare-metal LoRA training; \VAE_RUN.ARM -> bare-metal 3D WAN_VAE; else DiT.
gp_load_auto:
    sub rsp,40
    lea r8,[live_cfg_path]
    mov r9d,1
    call open_file
    mov rdx,0x800000000000000e  ; EFI_NOT_FOUND
    cmp rax,rdx
    je .train
    test rax,rax
    jz .live_opened
    line 'LIVE_INPUT_ERROR'
    jmp .open_error
.live_opened:
    add rsp,40
    jmp live_load
.train:
    lea r8,[gt_dat_name]
    mov r9d,1
    call open_file
    mov rdx,0x800000000000000e  ; EFI_NOT_FOUND
    cmp rax,rdx
    je .check_vae
    test rax,rax
    jz .train_opened
    line 'TRAIN_INPUT_ERROR'
    jmp .open_error
.train_opened:
    mov rcx,[file]
    call [rcx+16]
    add rsp,40
    jmp gp_load_train
.check_vae:
    lea r8,[gv_arm_name]
    mov r9d,1
    call open_file
    mov rdx,0x800000000000000e  ; EFI_NOT_FOUND
    cmp rax,rdx
    je .dit_auto
    test rax,rax
    jz .vae_opened
    line 'VAE_INPUT_ERROR'
    jmp .open_error
.vae_opened:
    mov rcx,[file]
    call [rcx+16]
    add rsp,40
    jmp gp_load_vae
.open_error:
    mov eax,1
    add rsp,40
    ret
.dit_auto:
    add rsp,40
gp_load_model_prompt:
    sub rsp,40
    mov qword [wbin_ptr],-1
    xor ecx,ecx
    mov edx,2
    mov r8d,AUTO_BYTES/4096
    lea r9,[wbin_ptr]
    call [r12+0x28]
    test rax,rax
    jnz .bad
    mov rdi,[wbin_ptr]
    mov qword [wbin_size],WAN_BYTES
    lea r8,[path_weights]
    mov ebx,WAN_BYTES
    call gp_read
    test rax,rax
    jnz .bad
    call gp_check_model
    jne .bad
    mov rdi,[wbin_ptr]
    add rdi,1420*1024*1024
    mov [prompt],rdi
    xor eax,eax
    mov ecx,0x800000/8
    rep stosq
    mov [latent],rdi
    add rdi,0x200000
    mov [d_scratch],rdi
    mov rdi,[prompt]
    lea r8,[path_prompt]
    mov r9d,1
    call open_file
    test rax,rax
    jnz .bad
    ; Accept 1..512 complete embedding rows, detect oversized input.
    mov rcx,[file]
    mov qword [written],0x800001
    lea rdx,[written]
    mov r8,rdi
    call [rcx+32]
    mov rbx,rax
    mov rcx,[file]
    call [rcx+16]
    or rax,rbx
    jnz .bad
    mov eax,[written]
    test eax,16383
    jnz .bad
    test eax,eax
    jz .bad
    mov eax,5
    mov edx,60
    mov ecx,104
    call d_set_geometry
    jc .bad
    call ticks
    mov rbx,rax
    mov ecx,50000
    call [r12+0xf8]
    call ticks
    sub rax,rbx
    xor edx,edx
    mov ecx,50
    div rcx
    mov [tsc_ms],rax
    test rax,rax
    jz .bad
    line 'DIT_INPUT_OK'
    xor eax,eax
    jmp .out
.bad:
    line 'DIT_INPUT_ERROR'
    mov eax,1
.out:
    add rsp,40
    ret

gp_read:
    sub rsp,40
    mov r9d,1
    call open_file
    add rsp,40
    test rax,rax
    jz gp_read_open
    ret
gp_read_open:
    sub rsp,40
.next:
    mov ebp,0x800000
    cmp ebx,ebp
    cmovb ebp,ebx
    mov [written],rbp
    mov rcx,[file]
    lea rdx,[written]
    mov r8,rdi
    call [rcx+32]
    test rax,rax
    jnz .close
    mov rax,[written]
    sub rax,rbp
    jnz .close
    add rdi,rbp
    sub ebx,ebp
    jnz .next
.close:
    mov rbx,rax
    mov rcx,[file]
    call [rcx+16]
    or rax,rbx
.out:
    add rsp,40
    ret

gp_save_latent:
    sub rsp,40
    lea r8,[lat_name]
    call delete_file
    mov rdx,0x800000000000000e
    cmp rax,rdx
    je .new
    test rax,rax
    jnz .out
.new:
    lea r8,[lat_name]
    mov r9,0x8000000000000003
    call open_file
    test rax,rax
    jnz .out
    mov rcx,[file]
    mov qword [written],1996800
    lea rdx,[written]
    mov r8,[latent]
    call [rcx+40]
    test rax,rax
    jnz .close
    mov rax,[written]
    sub rax,1996800
    jnz .close
    mov rcx,[file]
    call [rcx+80]
.close:
    mov rbx,rax
    mov rcx,[file]
    call [rcx+16]
    or rax,rbx
.out:
    add rsp,40
    ret
