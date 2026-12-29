; Bare-metal GP104 (sm_61 SASS) 3D Causal Wan2.1_VAE Decoder.
; Exact 1-to-1 port of Sm61WanVaeDecoder (chunk=1) onto 64-bit GMMU + Copy Engine + QMD.
; Preserves r12 (BAR1/VRAM), r14 (arena), r15 (BAR0 MMIO) across all calls.

GV_VRAM_BASE     equ 0x20000000
GV_SCRATCH_BYTES equ 0x02000000          ; 32 MiB (max unpacked FP16 weight ~8 MiB, zero seed 16 MiB)
GV_MAX_TIDS      equ 3584                ; max WAN_VAE tensor ID is 3337
GV_MAX_WBIN      equ 512 * 1024 * 1024
GV_MAX_LAT       equ 32 * 1024 * 1024

section .rodata
gv_arm_name: dw __utf16__('\VAE_RUN.ARM'),0
gv_rgb_name: dw __utf16__('\GPU_RGB.F32'),0
hud_gp104_vae: db 'GP104 BARE-METAL 3D WAN_VAE  GTX 1070 SM_61 SASS  0 OS  0 CUDA...',0

section .bss
alignb 8
gp_vae_mode:   resb 1
gv_ok:         resb 1
alignb 8
gv_wbin_ptr:   resq 1
gv_wbin_size:  resq 1
gv_wbin_alloc: resq 1
gv_lat_ptr:    resq 1
gv_lat_size:   resq 1
gv_lat_alloc:  resq 1
gv_rgb_ptr:    resq 1
gv_rgb_size:   resq 1
gv_rgb_alloc:  resq 1
gv_scratch:    resq 1
gv_rgb_crc:    resd 1
alignb 8
gv_t:          resq 1
gv_h0:         resq 1
gv_w0:         resq 1
gv_hw0:        resq 1
gv_out_frames: resq 1
gv_dim:        resq 1
gv_d2:         resq 1
gv_d4:         resq 1
gv_d8:         resq 1
gv_cnt:        resq 1
gv_vram_cur:   resq 1
gv_vram_peak:  resq 1
gv_dz:         resq 1
gv_ddst:       resq 1
gv_dcache:     resq 1
gv_da_base:    resq 1
gv_db_base:    resq 1
gv_dc_base:    resq 1
gv_dcol:       resq 1
gv_a:          resq 1
gv_b:          resq 1
gv_c:          resq 1
gv_dst:        resq 1
gv_next:       resq 1
gv_h:          resq 1
gv_w:          resq 1
gv_hw:         resq 1
gv_n:          resq 1
gv_tcur:       resq 1
gv_start:      resq 1
gv_left:       resq 1
gv_total_pix:  resq 1
gv_first_pix:  resq 1
gv_t0:         resq 1
gv_chunk_t0:   resq 1
gv_chunk_idx:  resq 1
; Attention temporaries
gv_att:        resq 1
gv_saved_n:    resq 1
gv_pad:        resq 1
gv_q:          resq 1
gv_k:          resq 1
gv_v:          resq 1
; GEMM temporaries
gv_g_a:        resq 1
gv_g_b:        resq 1
gv_g_c:        resq 1
gv_g_m:        resq 1
gv_g_n:        resq 1
gv_g_k:        resq 1
gv_g_lay:      resq 1
gv_g_flg:      resq 1
gv_g_bias:     resq 1
gv_g_skip:     resq 1
; Conv temporaries
gv_c_src:      resq 1
gv_c_dst:      resq 1
gv_c_skip:     resq 1
gv_c_w:        resq 1
gv_c_b:        resq 1
gv_c_cin:      resq 1
gv_c_cout:     resq 1
gv_c_taps:     resq 1
gv_c_up:       resq 1
gv_c_k:        resq 1
gv_c_flags:    resq 1
gv_c_tile:     resq 1
gv_c_pos:      resq 1
gv_c_cnt:      resq 1
gv_c_c8:       resq 1
gv_c_out_cur:  resq 1
gv_c_skip_cur: resq 1
; Norm / transform temporaries
gv_n_src:      resq 1
gv_n_dst:      resq 1
gv_n_gamma:    resq 1
gv_n_c:        resq 1
gv_n_silu:     resq 1
gv_p_src:      resq 1
gv_p_dst:      resq 1
gv_p_c:        resq 1
gv_p_mode:     resq 1
gv_p_hw:       resq 1
gv_arm_buf:    resb 256
alignb 8
gv_ptrs:       resq GV_MAX_TIDS

section .text

; Validate WAN_VAE.WBIN header at rsi (size rcx). Populates gv_dim/d2/d4/d8/cnt.
; Returns eax=0 on valid, eax=1 on invalid.
gv_validate_wbin:
    cmp rcx,128
    jb .bad
    mov rax,'WANASM01'
    cmp [rsi],rax
    jne .bad
    cmp dword [rsi+8],1         ; ver == 1
    jne .bad
    mov eax,[rsi+12]            ; kind in (4, 5)
    and eax,-2
    cmp eax,4
    jne .bad
    cmp dword [rsi+60],1        ; cfg[11] == rev 1
    jne .bad
    cmp dword [rsi+16],16       ; cfg[0] == z_dim 16
    jne .bad
    mov eax,[rsi+20]            ; cfg[1] == dim (96 for Wan2.1_VAE)
    cmp eax,16
    jb .bad
    cmp eax,256
    ja .bad
    test eax,7
    jnz .bad
    mov [gv_dim],rax
    lea rdx,[rax+rax]
    mov [gv_d2],rdx
    lea rdx,[rdx+rdx]
    mov [gv_d4],rdx
    lea rdx,[rdx+rdx]
    mov [gv_d8],rdx
    mov eax,[rsi+64]            ; tensor count
    test eax,eax
    jz .bad
    cmp eax,256
    ja .bad
    mov [gv_cnt],rax
    shl rax,6
    add rax,128
    cmp rax,rcx
    ja .bad
    xor eax,eax
    ret
.bad:
    mov eax,1
    ret

; Parse optional "T H W" decimal integers from gv_arm_buf (len ecx).
gv_parse_arm:
    lea rsi,[gv_arm_buf]
    lea rdx,[rsi+rcx]
    xor r8d,r8d                 ; count parsed
    sub rsp,24
.next_num:
    cmp rsi,rdx
    jae .done
    movzx eax,byte [rsi]
    cmp al,'0'
    jb .skip
    cmp al,'9'
    ja .skip
    xor r9d,r9d
.digit:
    cmp rsi,rdx
    jae .store
    movzx eax,byte [rsi]
    cmp al,'0'
    jb .store
    cmp al,'9'
    ja .store
    imul r9d,10
    sub eax,'0'
    add r9d,eax
    inc rsi
    jmp .digit
.store:
    mov [rsp+r8*8],r9
    inc r8d
    cmp r8d,3
    jb .next_num
    jmp .done
.skip:
    inc rsi
    jmp .next_num
.done:
    cmp r8d,3
    jne .out
    mov rax,[rsp]
    test rax,rax
    jz .out
    mov rcx,[rsp+8]
    test rcx,rcx
    jz .out
    mov r9,[rsp+16]
    test r9,r9
    jz .out
    mov [gv_t],rax
    mov [gv_h0],rcx
    mov [gv_w0],r9
.out:
    add rsp,24
    ret

; Load \WAN_VAE.WBIN and \GPU_LAT.F32 in armed VAE mode (\VAE_RUN.ARM present).
; Caller expects eax=0 on success, eax=1 on failure.
gp_load_vae:
    sub rsp,40
    ; Disable UEFI watchdog timer
    xor ecx,ecx
    xor edx,edx
    xor r8d,r8d
    xor r9d,r9d
    call [r12+0x100]

    mov byte [gp_vae_mode],1
    mov byte [gv_ok],0
    mov qword [gv_t],0
    mov qword [gv_h0],60
    mov qword [gv_w0],104

    ; Read optional dimensions from \VAE_RUN.ARM
    lea r8,[gv_arm_name]
    mov r9d,1
    call open_file
    test rax,rax
    jnz .bad
    mov rcx,[file]
    mov qword [written],255
    lea rdx,[written]
    lea r8,[gv_arm_buf]
    call [rcx+32]
    mov rbx,rax
    mov rcx,[file]
    call [rcx+16]
    test rbx,rbx
    jnz .bad
    mov ecx,[written]
    call gv_parse_arm

    ; Open and load \WAN_VAE.WBIN
    lea r8,[path_wan_vae]
    mov r9d,1
    call open_file
    test rax,rax
    jnz .bad
    mov rcx,[file]
    lea rdx,[guid_file_info]
    mov qword [written],512
    lea r8,[written]
    lea r9,[file_info_buf]
    call [rcx+64]
    test rax,rax
    jnz .close_bad
    mov rbx,[file_info_buf+8]
    cmp rbx,128
    jb .close_bad
    cmp rbx,GV_MAX_WBIN
    ja .close_bad
    mov [gv_wbin_size],rbx
    lea rax,[rbx+0x1fffff]
    and rax,-0x200000
    mov [gv_wbin_alloc],rax
    mov qword [gv_wbin_ptr],-1
    xor ecx,ecx
    mov edx,2
    mov r8,rax
    shr r8,12
    lea r9,[gv_wbin_ptr]
    call [r12+0x28]
    test rax,rax
    jnz .close_bad
    mov rdi,[gv_wbin_ptr]
    mov ebx,[gv_wbin_size]
    call gp_read_open
    test rax,rax
    jnz .bad
    mov rsi,[gv_wbin_ptr]
    mov rcx,[gv_wbin_size]
    call gv_validate_wbin
    test eax,eax
    jnz .bad

    ; Open and load \GPU_LAT.F32
    lea r8,[lat_name]
    mov r9d,1
    call open_file
    test rax,rax
    jnz .bad
    mov rcx,[file]
    lea rdx,[guid_file_info]
    mov qword [written],512
    lea r8,[written]
    lea r9,[file_info_buf]
    call [rcx+64]
    test rax,rax
    jnz .close_bad
    mov rbx,[file_info_buf+8]
    cmp rbx,64
    jb .close_bad
    cmp rbx,GV_MAX_LAT
    ja .close_bad
    mov [gv_lat_size],rbx
    lea rax,[rbx+0x1fffff]
    and rax,-0x200000
    mov [gv_lat_alloc],rax
    mov qword [gv_lat_ptr],-1
    xor ecx,ecx
    mov edx,2
    mov r8,rax
    shr r8,12
    lea r9,[gv_lat_ptr]
    call [r12+0x28]
    test rax,rax
    jnz .close_bad
    mov rdi,[gv_lat_ptr]
    mov ebx,[gv_lat_size]
    call gp_read_open
    test rax,rax
    jnz .bad

    ; Compute/validate T, H0, W0, HW0, out_frames, rgb_size
    mov rax,[gv_h0]
    imul rax,[gv_w0]
    mov [gv_hw0],rax
    mov rcx,rax
    shl rcx,6                   ; 16 * hw0 * 4 bytes per latent frame
    test rcx,rcx
    jz .bad
    mov rax,[gv_t]
    test rax,rax
    jnz .check_t
    mov rax,[gv_lat_size]
    xor edx,edx
    div rcx
    test rdx,rdx
    jnz .bad
    test rax,rax
    jz .bad
    mov [gv_t],rax
    jmp .dims_ok
.check_t:
    imul rax,rcx
    cmp rax,[gv_lat_size]
    jne .bad
.dims_ok:
    mov rax,[gv_t]
    shl rax,2
    sub rax,3
    jle .bad
    mov [gv_out_frames],rax
    ; rgb_size = out_frames * 3 * (8*H0) * (8*W0) * 4 = out_frames * hw0 * 768
    imul rax,[gv_hw0]
    imul rax,768
    mov [gv_rgb_size],rax
    lea rcx,[rax+0x1fffff]
    and rcx,-0x200000
    mov [gv_rgb_alloc],rcx
    mov qword [gv_rgb_ptr],-1
    xor ecx,ecx
    mov edx,2
    mov r8,[gv_rgb_alloc]
    shr r8,12
    lea r9,[gv_rgb_ptr]
    call [r12+0x28]
    test rax,rax
    jnz .bad

    ; Allocate 32 MiB host staging scratch
    mov qword [gv_scratch],-1
    xor ecx,ecx
    mov edx,2
    mov r8d,GV_SCRATCH_BYTES / 4096
    lea r9,[gv_scratch]
    call [r12+0x28]
    test rax,rax
    jnz .bad

    ; Calibrate TSC ms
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

    line 'VAE_INPUT_OK'
    xor eax,eax
    jmp .out
.close_bad:
    mov rcx,[file]
    call [rcx+16]
.bad:
    line 'VAE_INPUT_ERROR'
    mov eax,1
.out:
    add rsp,40
    ret

; Bump-allocate rax bytes in 64-bit VRAM (256-byte aligned). CF=1 on overflow.
gv_alloc:
    add rax,255
    and rax,-256
    mov rdx,[gv_vram_cur]
    lea rcx,[rdx+rax]
    cmp rcx,[gp_va_limit]
    ja .overflow
    mov [gv_vram_cur],rcx
    cmp rcx,[gv_vram_peak]
    jbe .ok
    mov [gv_vram_peak],rcx
.ok:
    mov rax,rdx
    clc
    ret
.overflow:
    stc
    ret

; Zero rcx bytes of 64-bit VRAM at rdi: seed first <=16 MiB via H2D, then D2D at 256 GB/s.
gv_zero_vram:
    push rbx
    push rbp
    push r13
    mov rbx,rdi                 ; base VRAM VA
    mov rbp,rcx                 ; total bytes remaining
    test rbp,rbp
    jz .done
    mov r13,0x1000000           ; 16 MiB seed
    cmp rbp,r13
    cmovb r13,rbp
    ; Clear seed in [gv_scratch]
    mov rdi,[gv_scratch]
    mov rcx,r13
    add rcx,7
    shr rcx,3
    xor eax,eax
    rep stosq
    ; Upload seed via H2D (gp104_ce_h2d handles <=4GiB ecx in 8 MiB chunks)
    mov rdi,rbx
    mov rsi,[gv_scratch]
    mov ecx,r13d
    call gp104_ce_h2d
    sub rbp,r13
    lea rdx,[rbx+r13]           ; dst cursor
.d2d_loop:
    test rbp,rbp
    jz .done
    mov rcx,r13
    cmp rbp,rcx
    cmovb rcx,rbp
    push rdx
    push rcx
    mov rdi,rdx                 ; dst VRAM VA
    mov rsi,rbx                 ; src VRAM VA (16 MiB zero seed)
    call gp104_ce_d2d
    pop rcx
    pop rdx
    add rdx,rcx
    sub rbp,rcx
    jmp .d2d_loop
.done:
    pop r13
    pop rbp
    pop rbx
    ret

; Unpack WAN_VAE.WBIN tensors to 64-bit VRAM and populate gv_ptrs[tid].
; Returns CF=0 on success, CF=1 on error.
gv_upload_weights:
    push rbx
    push rbp
    push r13
    lea rdi,[gv_ptrs]
    xor eax,eax
    mov ecx,GV_MAX_TIDS
    rep stosq

    mov rbx,[gv_wbin_ptr]
    add rbx,128
    mov r13,[gv_cnt]
.next_tensor:
    test r13,r13
    jz .ok
    mov eax,[rbx]               ; tid
    cmp eax,GV_MAX_TIDS
    jae .err
    mov r8,[rbx+8]              ; off
    mov r9,[rbx+16]             ; size
    mov rdx,r8
    add rdx,r9
    jc .err
    cmp rdx,[gv_wbin_size]
    ja .err
    mov ecx,[rbx+4]             ; dtype
    cmp ecx,0
    je .fp32
    cmp ecx,2
    jne .err

    ; dtype=2: packed FP16 panels [ceil(n/16), (k+1)&~1, 16] -> dense [n, k] FP16
    mov r10d,[rbx+44]           ; n (rows O)
    mov r11d,[rbx+48]           ; k (cols K)
    test r10d,r10d
    jz .err
    test r11d,r11d
    jz .err
    mov rax,r10
    imul rax,r11
    shl rax,1                   ; dense_bytes = n * k * 2
    jc .err
    cmp rax,GV_SCRATCH_BYTES
    ja .err
    push rax                    ; [rsp+8] = dense_bytes
    push rbx                    ; [rsp] = entry ptr
    mov rbp,r11
    add rbp,1
    and rbp,-2                  ; k_pad = (k + 1) & ~1
    ; Verify packed source fits inside entry size
    lea rax,[r10+15]
    shr rax,4                   ; n_panels
    imul rax,rbp
    shl rax,5                   ; n_panels * k_pad * 32
    cmp rax,r9
    ja .err_pop2

    mov rsi,[gv_wbin_ptr]
    add rsi,r8                  ; src_panel base
    mov rdi,[gv_scratch]        ; dst row base
    mov r8,r10                  ; rows remaining
    mov r9,r11                  ; k
    shl rbp,5                   ; panel_stride = k_pad * 32
.panel_loop:
    test r8,r8
    jz .unpack_done
    mov rdx,16
    cmp r8,rdx
    cmovb rdx,r8                ; rows in this panel (1..16)
    xor ecx,ecx                 ; r = 0..rows-1
.row_loop:
    push rcx
    lea rax,[rsi+rcx*2]         ; &src_panel[0, r]
    mov rcx,r9                  ; j = 0..k-1
.col_loop:
    movzx r10d,word [rax]
    mov [rdi],r10w
    add rax,32
    add rdi,2
    dec rcx
    jnz .col_loop
    pop rcx
    inc rcx
    cmp rcx,rdx
    jb .row_loop
    add rsi,rbp
    sub r8,rdx
    jmp .panel_loop
.unpack_done:
    pop rbx
    pop r9                      ; dense_bytes (preserved across gv_alloc)
    mov rax,r9
    call gv_alloc
    jc .overflow
    mov edx,[rbx]
    lea rdi,[gv_ptrs]
    mov [rdi+rdx*8],rax
    mov rdi,rax
    mov rsi,[gv_scratch]
    mov ecx,r9d
    call gp104_ce_h2d
    jmp .advance

.fp32:
    mov rax,r9
    call gv_alloc
    jc .overflow
    mov edx,[rbx]
    lea rdi,[gv_ptrs]
    mov [rdi+rdx*8],rax
    mov rdi,rax
    mov rsi,[gv_wbin_ptr]
    add rsi,r8
    mov ecx,r9d
    call gp104_ce_h2d

.advance:
    add rbx,64
    dec r13
    jmp .next_tensor

.ok:
    line 'VAE_WEIGHTS_OK'
    clc
    jmp .out
.err_pop2:
    add rsp,16
.err:
    line 'VAE_WEIGHTS_ERROR'
    stc
    jmp .out
.overflow:
    line 'VAE_ARENA_OVERFLOW'
    stc
.out:
    pop r13
    pop rbp
    pop rbx
    ret

; Launch gemm_fp16_sm61 using gv_g_* parameters.
gv_gemm:
    mov r8d,[gv_g_n]
    add r8d,63
    shr r8d,6                   ; gx = (N + 63) / 64
    mov r9d,[gv_g_m]
    add r9d,63
    shr r9d,6                   ; gy = (M + 63) / 64
    gp_launch64 gemm_fp16,r8d,r9d,256,[gv_g_a],[gv_g_b],[gv_g_c],[gv_g_m],[gv_g_n],[gv_g_k],[gv_g_lay],[gv_g_flg],[gv_g_bias],0,[gv_g_skip]
    ret

; Execute conv using gv_c_* parameters.
gv_conv:
    push rbx
    push rbp
    push r13
    ; Compute flags = (bias != 0 ? 1 : 0) | (skip != 0 ? 16 : 0)
    xor eax,eax
    cmp qword [gv_c_b],0
    je .no_b
    or eax,1
.no_b:
    cmp qword [gv_c_skip],0
    je .no_s
    or eax,16
.no_s:
    mov [gv_c_flags],rax
    ; k = taps * cin
    mov rax,[gv_c_taps]
    imul rax,[gv_c_cin]
    mov [gv_c_k],rax

    ; Fast path: taps == 1 -> direct GEMM
    cmp qword [gv_c_taps],1
    jne .not_1x1
    mov rax,[gv_c_src]
    mov [gv_g_a],rax
    mov rax,[gv_c_w]
    mov [gv_g_b],rax
    mov rax,[gv_c_dst]
    mov [gv_g_c],rax
    mov rax,[gv_n]
    mov [gv_g_m],rax
    mov rax,[gv_c_cout]
    mov [gv_g_n],rax
    mov rax,[gv_c_k]
    mov [gv_g_k],rax
    mov qword [gv_g_lay],1
    mov rax,[gv_c_flags]
    mov [gv_g_flg],rax
    mov rax,[gv_c_b]
    mov [gv_g_bias],rax
    mov rax,[gv_c_skip]
    mov [gv_g_skip],rax
    call gv_gemm
    jmp .done

.not_1x1:
    ; Causal 2-frame prefix restore/save when taps == 27 or taps == 3
    mov rax,[gv_c_taps]
    cmp rax,27
    je .causal
    cmp rax,3
    jne .no_causal
.causal:
    mov rbx,[gv_hw]
    imul rbx,[gv_c_cin]
    shl rbx,2                   ; pbytes = hw * cin * 4
    mov rbp,[gv_c_src]
    sub rbp,rbx                 ; src -= pbytes
    mov [gv_c_src],rbp
    ; Restore 2-frame prefix: dtod(src, next, pbytes)
    mov rdi,rbp
    mov rsi,[gv_next]
    mov rcx,rbx
    call gp104_ce_d2d
    ; Save last 2 frames: dtod(next, src + n * cin * 2, pbytes)
    mov rsi,[gv_n]
    imul rsi,[gv_c_cin]
    shl rsi,1
    add rsi,rbp
    mov rdi,[gv_next]
    mov rcx,rbx
    call gp104_ce_d2d
    add [gv_next],rbx
.no_causal:
    ; Direct implicit 3x3x3 RGB head for Wan C=96 (cout==3 && k==2592)
    cmp qword [gv_c_cout],3
    jne .tiled
    cmp qword [gv_c_k],2592
    jne .tiled
    mov r8d,[gv_n]
    add r8d,7
    shr r8d,3
    gp_launch64 vae_rgb,r8d,1,256,[gv_c_src],[gv_c_w],[gv_dst],[gv_n],[gv_hw],[gv_c_k],0,[gv_c_b],[gv_w]
    jmp .done

.tiled:
    ; tile = ((1 << 27) / k) & ~127
    mov eax,1 << 27
    xor edx,edx
    div dword [gv_c_k]
    and eax,-128
    mov [gv_c_tile],rax
    mov rax,[gv_c_cin]
    shr rax,3
    mov [gv_c_c8],rax
    mov qword [gv_c_pos],0
.tile_loop:
    mov rbx,[gv_c_pos]
    mov rbp,[gv_n]
    cmp rbx,rbp
    jae .done
    sub rbp,rbx
    mov rax,[gv_c_tile]
    cmp rbp,rax
    cmova rbp,rax               ; cnt = min(n - pos, tile)
    mov [gv_c_cnt],rbp
    ; Launch vae_gather
    mov r8,rbp
    imul r8,[gv_c_c8]
    add r8,255
    shr r8,8
    gp_launch64 vae_gather,r8d,1,256,[gv_c_src],[gv_dcol],[gv_c_cnt],[gv_c_pos],[gv_h],[gv_w],[gv_c_c8],[gv_c_taps],[gv_c_up]
    cmp qword [gv_c_cout],3
    jne .tile_gemm
    mov r8d,[gv_c_cnt]
    add r8d,7
    shr r8d,3
    gp_launch64 vae_rgb,r8d,1,256,[gv_dcol],[gv_c_w],[gv_dst],[gv_c_cnt],[gv_hw],[gv_c_k],[gv_c_pos],[gv_c_b],1
    jmp .tile_next
.tile_gemm:
    mov rax,[gv_c_pos]
    imul rax,[gv_c_cout]
    shl rax,1                   ; off = pos * cout * 2
    mov rdx,[gv_c_dst]
    add rdx,rax
    mov [gv_c_out_cur],rdx
    mov rdx,[gv_c_skip]
    test rdx,rdx
    jz .no_skip_off
    add rdx,rax
.no_skip_off:
    mov [gv_c_skip_cur],rdx
    mov rax,[gv_dcol]
    mov [gv_g_a],rax
    mov rax,[gv_c_w]
    mov [gv_g_b],rax
    mov rax,[gv_c_out_cur]
    mov [gv_g_c],rax
    mov rax,[gv_c_cnt]
    mov [gv_g_m],rax
    mov rax,[gv_c_cout]
    mov [gv_g_n],rax
    mov rax,[gv_c_k]
    mov [gv_g_k],rax
    mov qword [gv_g_lay],1
    mov rax,[gv_c_flags]
    mov [gv_g_flg],rax
    mov rax,[gv_c_b]
    mov [gv_g_bias],rax
    mov rax,[gv_c_skip_cur]
    mov [gv_g_skip],rax
    call gv_gemm
.tile_next:
    mov rax,[gv_c_cnt]
    add [gv_c_pos],rax
    jmp .tile_loop

.done:
    pop r13
    pop rbp
    pop rbx
    ret

; Convenience macros for clean 1-to-1 layer calls
%macro gv_do_conv 9
    mov rax,%1
    mov [gv_c_src],rax
    mov rax,%2
    mov [gv_c_dst],rax
    lea rcx,[gv_ptrs]
    mov eax,%3
    mov rax,[rcx+rax*8]
    mov [gv_c_w],rax
    %if %4 >= 0
        mov eax,%4
        mov rax,[rcx+rax*8]
        mov [gv_c_b],rax
    %else
        mov qword [gv_c_b],0
    %endif
    mov rax,%5
    mov [gv_c_cin],rax
    mov rax,%6
    mov [gv_c_cout],rax
    mov qword [gv_c_taps],%7
    mov rax,%8
    mov [gv_c_skip],rax
    mov qword [gv_c_up],%9
    call gv_conv
%endmacro

; Channel RMSNorm + optional SiLU
gv_norm:
    mov r8d,[gv_n]
    add r8d,7
    shr r8d,3
    gp_launch64 vae_norm,r8d,1,256,[gv_n_src],[gv_n_dst],[gv_n_gamma],[gv_n],[gv_n_c],[gv_n_silu]
    ret

%macro gv_do_norm 5
    mov rax,%1
    mov [gv_n_src],rax
    mov rax,%2
    mov [gv_n_dst],rax
    lea rcx,[gv_ptrs]
    mov eax,%3
    mov rax,[rcx+rax*8]
    mov [gv_n_gamma],rax
    mov rax,%4
    mov [gv_n_c],rax
    mov qword [gv_n_silu],%5
    call gv_norm
%endmacro

; vae_post transform (mode=1 temporal split, mode=2 QKV split)
gv_transform:
    mov r8,[gv_p_c]
    shr r8,3
    imul r8,[gv_n]
    mov rax,[gv_p_mode]
    inc rax
    imul r8,rax
    add r8,255
    shr r8,8
    gp_launch64 vae_post,r8d,1,256,[gv_p_src],[gv_p_dst],[gv_n],[gv_p_c],[gv_p_mode],[gv_p_hw]
    ret

; Residual block: edi = bid_idx, rsi = cin, rdx = cout
gv_block:
    push rbx
    push rbp
    push r13
    mov rbx,rsi                 ; cin
    mov rbp,rdx                 ; cout
    imul r13d,edi,16
    add r13d,3000               ; base = 3000 + 16*bid_idx

    ; norm("a", "b", base, cin, 1)
    mov rax,[gv_a]
    mov [gv_n_src],rax
    mov rax,[gv_b]
    mov [gv_n_dst],rax
    lea rcx,[gv_ptrs]
    mov rax,[rcx+r13*8]
    mov [gv_n_gamma],rax
    mov [gv_n_c],rbx
    mov qword [gv_n_silu],1
    call gv_norm

    ; conv("b", "c", base+1, base+4, cin, cout, 27, skip=0, up=0)
    mov rax,[gv_b]
    mov [gv_c_src],rax
    mov rax,[gv_c]
    mov [gv_c_dst],rax
    lea rcx,[gv_ptrs]
    mov rax,[rcx+r13*8+8]
    mov [gv_c_w],rax
    mov rax,[rcx+r13*8+32]
    mov [gv_c_b],rax
    mov [gv_c_cin],rbx
    mov [gv_c_cout],rbp
    mov qword [gv_c_taps],27
    mov qword [gv_c_skip],0
    mov qword [gv_c_up],0
    call gv_conv

    ; norm("c", "b", base+5, cout, 1)
    mov rax,[gv_c]
    mov [gv_n_src],rax
    mov rax,[gv_b]
    mov [gv_n_dst],rax
    lea rcx,[gv_ptrs]
    mov rax,[rcx+r13*8+40]
    mov [gv_n_gamma],rax
    mov [gv_n_c],rbp
    mov qword [gv_n_silu],1
    call gv_norm

    cmp rbx,rbp
    je .same_ch
    ; conv("a", "c", base+10, base+11, cin, cout, 1, skip=0, up=0)
    mov rax,[gv_a]
    mov [gv_c_src],rax
    mov rax,[gv_c]
    mov [gv_c_dst],rax
    lea rcx,[gv_ptrs]
    mov rax,[rcx+r13*8+80]
    mov [gv_c_w],rax
    mov rax,[rcx+r13*8+88]
    mov [gv_c_b],rax
    mov [gv_c_cin],rbx
    mov [gv_c_cout],rbp
    mov qword [gv_c_taps],1
    mov qword [gv_c_skip],0
    mov qword [gv_c_up],0
    call gv_conv
    mov rax,[gv_c]
    mov [gv_c_skip],rax
    jmp .conv2
.same_ch:
    mov rax,[gv_a]
    mov [gv_c_skip],rax
.conv2:
    ; conv("b", "a", base+6, base+9, cout, cout, 27, skip=c_or_a, up=0)
    mov rax,[gv_b]
    mov [gv_c_src],rax
    mov rax,[gv_a]
    mov [gv_c_dst],rax
    lea rcx,[gv_ptrs]
    mov rax,[rcx+r13*8+48]
    mov [gv_c_w],rax
    mov rax,[rcx+r13*8+72]
    mov [gv_c_b],rax
    mov [gv_c_cin],rbp
    mov [gv_c_cout],rbp
    mov qword [gv_c_taps],27
    mov qword [gv_c_up],0
    call gv_conv

    pop r13
    pop rbp
    pop rbx
    ret

%macro gv_do_block 3
    mov edi,%1
    mov rsi,%2
    mov rdx,%3
    call gv_block
%endmacro

; Per-frame spatial mid-attention at resolution hw, channels d4.
gv_attention:
    push rbx
    push rbp
    push r13
    mov rax,[gv_hw]
    add rax,7
    and rax,-8
    mov [gv_pad],rax
    mov rax,[gv_a]
    mov [gv_att],rax
    mov rax,[gv_n]
    mov [gv_saved_n],rax
    mov rax,[gv_hw]
    mov [gv_n],rax
    mov r13,[gv_tcur]
.frame_loop:
    test r13,r13
    jz .done
    ; norm(att, "b", 20, d4, 0)
    gv_do_norm [gv_att],[gv_b],20,[gv_d4],0
    ; conv("b", "c", 21, 22, d4, d4*3, 1, 0, 0)
    mov rax,[gv_d4]
    lea rdx,[rax+rax*2]         ; d4 * 3
    gv_do_conv [gv_b],[gv_c],21,22,[gv_d4],rdx,1,0,0
    ; If pad != hw, zero b[0..pad*d4*3*2]
    mov rax,[gv_pad]
    cmp rax,[gv_hw]
    je .no_zero_b
    imul rax,[gv_d4]
    imul rax,6
    mov rdi,[gv_b]
    mov rcx,rax
    call gv_zero_vram
.no_zero_b:
    ; vae_post mode=2 (QKV split): c -> b
    mov rax,[gv_c]
    mov [gv_p_src],rax
    mov rax,[gv_b]
    mov [gv_p_dst],rax
    mov rax,[gv_d4]
    mov [gv_p_c],rax
    mov qword [gv_p_mode],2
    mov rax,[gv_pad]
    mov [gv_p_hw],rax
    call gv_transform

    ; q = b, k = q + pad*d4*2, v = k + pad*d4*2
    mov rax,[gv_pad]
    imul rax,[gv_d4]
    shl rax,1
    mov rbx,[gv_b]
    mov [gv_q],rbx
    add rbx,rax
    mov [gv_k],rbx
    add rbx,rax
    mov [gv_v],rbx

    ; scores = Q @ K^T -> dcol [hw, pad]
    mov rax,[gv_q]
    mov [gv_g_a],rax
    mov rax,[gv_k]
    mov [gv_g_b],rax
    mov rax,[gv_dcol]
    mov [gv_g_c],rax
    mov rax,[gv_hw]
    mov [gv_g_m],rax
    mov rax,[gv_pad]
    mov [gv_g_n],rax
    mov rax,[gv_d4]
    mov [gv_g_k],rax
    mov qword [gv_g_lay],1
    mov qword [gv_g_flg],0
    mov qword [gv_g_bias],0
    mov qword [gv_g_skip],0
    call gv_gemm

    ; softmax(dcol, hw, pad, d4)
    mov r8d,[gv_hw]
    add r8d,7
    shr r8d,3
    gp_launch64 vae_softmax,r8d,1,256,[gv_dcol],[gv_hw],[gv_pad],[gv_d4]

    ; out = probs @ V -> c [hw, d4] (layout=0 NN)
    mov rax,[gv_dcol]
    mov [gv_g_a],rax
    mov rax,[gv_v]
    mov [gv_g_b],rax
    mov rax,[gv_c]
    mov [gv_g_c],rax
    mov rax,[gv_hw]
    mov [gv_g_m],rax
    mov rax,[gv_d4]
    mov [gv_g_n],rax
    mov rax,[gv_pad]
    mov [gv_g_k],rax
    mov qword [gv_g_lay],0
    mov qword [gv_g_flg],0
    mov qword [gv_g_bias],0
    mov qword [gv_g_skip],0
    call gv_gemm

    ; proj + residual: conv("c", att, 23, 24, d4, d4, 1, skip=att, up=0)
    gv_do_conv [gv_c],[gv_att],23,24,[gv_d4],[gv_d4],1,[gv_att],0

    ; att += hw * d4 * 2
    mov rax,[gv_hw]
    imul rax,[gv_d4]
    shl rax,1
    add [gv_att],rax
    dec r13
    jmp .frame_loop
.done:
    mov rax,[gv_saved_n]
    mov [gv_n],rax
    pop r13
    pop rbp
    pop rbx
    ret

; Upsample: edi = uid (3300, 3316, 3332), rsi = cin, rdx = c_mid, rcx = cout
gv_upsample:
    push rbx
    push rbp
    push r13
    mov r13d,edi                ; uid
    mov rbx,rsi                 ; cin
    mov rbp,rcx                 ; cout
    cmp r13d,3332
    je .spatial
    cmp qword [gv_start],0
    jne .time_conv
    ; First chunk: skip time_conv, advance cache pointer by hw * cin * 4
    mov rax,[gv_hw]
    imul rax,rbx
    shl rax,2
    add [gv_next],rax
    jmp .spatial
.time_conv:
    ; conv("a", "b", uid+2, uid+5, cin, c_mid, 3, 0, 0)
    mov rax,[gv_a]
    mov [gv_c_src],rax
    mov rax,[gv_b]
    mov [gv_c_dst],rax
    lea rcx,[gv_ptrs]
    mov rax,[rcx+r13*8+16]
    mov [gv_c_w],rax
    mov rax,[rcx+r13*8+40]
    mov [gv_c_b],rax
    mov [gv_c_cin],rbx
    mov [gv_c_cout],rdx         ; c_mid
    mov qword [gv_c_taps],3
    mov qword [gv_c_skip],0
    mov qword [gv_c_up],0
    call gv_conv
    ; transform("b", "a", cin, mode=1)
    mov rax,[gv_b]
    mov [gv_p_src],rax
    mov rax,[gv_a]
    mov [gv_p_dst],rax
    mov [gv_p_c],rbx
    mov qword [gv_p_mode],1
    mov rax,[gv_hw]
    mov [gv_p_hw],rax
    call gv_transform
    shl qword [gv_n],1          ; n *= 2
.spatial:
    shl qword [gv_h],1          ; h *= 2
    shl qword [gv_w],1          ; w *= 2
    shl qword [gv_hw],2         ; hw *= 4
    shl qword [gv_n],2          ; n *= 4
    ; conv("a", "b", uid, uid+1, cin, cout, 9, skip=0, up=1)
    mov rax,[gv_a]
    mov [gv_c_src],rax
    mov rax,[gv_b]
    mov [gv_c_dst],rax
    lea rcx,[gv_ptrs]
    mov rax,[rcx+r13*8]
    mov [gv_c_w],rax
    mov rax,[rcx+r13*8+8]
    mov [gv_c_b],rax
    mov [gv_c_cin],rbx
    mov [gv_c_cout],rbp
    mov qword [gv_c_taps],9
    mov qword [gv_c_skip],0
    mov qword [gv_c_up],1
    call gv_conv
    ; Swap gv_a <-> gv_b
    mov rax,[gv_a]
    mov rdx,[gv_b]
    mov [gv_a],rdx
    mov [gv_b],rax
    pop r13
    pop rbp
    pop rbx
    ret

%macro gv_do_upsample 4
    mov edi,%1
    mov rsi,%2
    mov rdx,%3
    mov rcx,%4
    call gv_upsample
%endmacro

; Main bare-metal 3D WAN_VAE execution entry (jumped from dispatch_vec when gp_vae_mode != 0).
gp104_vae_run:
    mov [dispatch_rsp],rsp
    call gp104_therm_guard
    jc gp104_abort_run
    mov qword [gv_vram_cur],GV_VRAM_BASE
    mov qword [gv_vram_peak],GV_VRAM_BASE

    call gv_upload_weights
    jc .fail

    ; Upload input latent [16, T, H0, W0] FP32
    mov rax,[gv_lat_size]
    call gv_alloc
    jc .overflow
    mov [gv_dz],rax
    mov rdi,rax
    mov rsi,[gv_lat_ptr]
    mov ecx,[gv_lat_size]
    call gp104_ce_h2d

    ; Allocate output RGB [4*T-3, 3, 8*H0, 8*W0] FP32
    mov rax,[gv_rgb_size]
    call gv_alloc
    jc .overflow
    mov [gv_ddst],rax
    mov [gv_dst],rax

    ; Workspace slab (chunk_size = 1 -> work_frames = 6)
    ; cache_bytes = hw0 * dim * 4 * 800
    mov rax,[gv_hw0]
    imul rax,[gv_dim]
    imul rax,3200
    mov rbx,rax                 ; rbx = cache_bytes
    ; prefix_bytes = hw0 * dim * 256
    mov rbp,[gv_hw0]
    imul rbp,[gv_dim]
    shl rbp,8                   ; rbp = prefix_bytes
    ; work_bytes = hw0 * dim * 6 * 128 = hw0 * dim * 768
    mov r13,[gv_hw0]
    imul r13,[gv_dim]
    imul r13,768                ; r13 = work_bytes
    ; col_bytes = max(256 MiB, pad0 * pad0 * 2)
    mov rax,[gv_hw0]
    add rax,7
    and rax,-8
    imul rax,rax
    shl rax,1
    mov rcx,0x10000000          ; 256 MiB
    cmp rax,rcx
    cmovb rax,rcx               ; rax = col_bytes
    ; total_slab = cache_bytes + prefix_bytes + 3*work_bytes + col_bytes
    add rax,rbx
    add rax,rbp
    lea rax,[rax+r13*2]
    add rax,r13
    call gv_alloc
    jc .overflow
    mov [gv_dcache],rax
    lea rdx,[rax+rbx]
    add rdx,rbp
    mov [gv_da_base],rdx        ; d_a = slab + cache_bytes + prefix_bytes
    add rdx,r13
    mov [gv_db_base],rdx        ; d_b = d_a + work_bytes
    add rdx,r13
    mov [gv_dc_base],rdx        ; d_c = d_b + work_bytes
    add rdx,r13
    sub rdx,rbp
    mov [gv_dcol],rdx           ; d_col = d_c + work_bytes - prefix_bytes

    ; Zero causal cache in VRAM
    mov rdi,[gv_dcache]
    mov rcx,rbx
    call gv_zero_vram

    ; Compute total_pix = T * hw0
    mov rax,[gv_t]
    imul rax,[gv_hw0]
    mov [gv_total_pix],rax
    mov qword [gv_start],0
    mov rax,[gv_t]
    mov [gv_left],rax
    mov qword [gv_chunk_idx],0

    call ticks
    mov [gv_t0],rax
    line 'VAE_START'

.chunk_loop:
    call gp104_therm_guard
    jc gp104_abort_run
    cmp qword [gv_left],0
    je .chunks_done
    call ticks
    mov [gv_chunk_t0],rax
    inc qword [gv_chunk_idx]

    mov rax,[gv_da_base]
    mov [gv_a],rax
    mov rax,[gv_db_base]
    mov [gv_b],rax
    mov rax,[gv_dc_base]
    mov [gv_c],rax
    mov rax,[gv_dcache]
    mov [gv_next],rax
    mov rax,[gv_h0]
    mov [gv_h],rax
    mov rax,[gv_w0]
    mov [gv_w],rax
    mov rax,[gv_hw0]
    mov [gv_hw],rax

    ; chunk_size = 1 -> t_cur = 1
    mov qword [gv_tcur],1
    dec qword [gv_left]
    mov rax,[gv_start]
    imul rax,[gv_hw0]
    mov [gv_first_pix],rax
    mov rax,[gv_hw0]
    mov [gv_n],rax

    ; vae_latent(dz, a, ptrs[0], ptrs[1], total_pix, n, first_pix)
    mov r8d,[gv_n]
    add r8d,15
    shr r8d,4
    gp_launch64 vae_latent,r8d,1,256,[gv_dz],[gv_a],[gv_ptrs+0],[gv_ptrs+8],[gv_total_pix],[gv_n],[gv_first_pix]

    ; conv1x1(a -> b, 2, 3, 16 -> 16)
    gv_do_conv [gv_a],[gv_b],2,3,16,16,1,0,0
    ; conv3d(b -> a, 4, 7, 16 -> d4)
    gv_do_conv [gv_b],[gv_a],4,7,16,[gv_d4],27,0,0
    ; mid block 0 + attention + blocks 1..4
    gv_do_block 0,[gv_d4],[gv_d4]
    call gv_attention
    gv_do_block 1,[gv_d4],[gv_d4]
    gv_do_block 2,[gv_d4],[gv_d4]
    gv_do_block 3,[gv_d4],[gv_d4]
    gv_do_block 4,[gv_d4],[gv_d4]
    ; upsample 3300 + blocks 5..7
    gv_do_upsample 3300,[gv_d4],[gv_d8],[gv_d2]
    gv_do_block 5,[gv_d2],[gv_d4]
    gv_do_block 6,[gv_d4],[gv_d4]
    gv_do_block 7,[gv_d4],[gv_d4]
    ; upsample 3316 + blocks 8..10
    gv_do_upsample 3316,[gv_d4],[gv_d8],[gv_d2]
    gv_do_block 8,[gv_d2],[gv_d2]
    gv_do_block 9,[gv_d2],[gv_d2]
    gv_do_block 10,[gv_d2],[gv_d2]
    ; upsample 3332 + blocks 11..13
    gv_do_upsample 3332,[gv_d2],[gv_d4],[gv_dim]
    gv_do_block 11,[gv_dim],[gv_dim]
    gv_do_block 12,[gv_dim],[gv_dim]
    gv_do_block 13,[gv_dim],[gv_dim]
    ; head norm + causal 3x3x3 RGB head
    gv_do_norm [gv_a],[gv_b],8,[gv_dim],1
    gv_do_conv [gv_b],[gv_c],9,12,[gv_dim],3,27,0,0

    ; dst += n * 12 (3 planar FP32 channels per pixel), start += t_cur
    mov rax,[gv_n]
    imul rax,12
    add [gv_dst],rax
    mov rax,[gv_tcur]
    add [gv_start],rax

    call gp104_sync
    say 'VAE_CHUNK='
    mov rax,[gv_chunk_idx]
    call decimal
    say ' VAE_CHUNK_MS='
    call ticks
    sub rax,[gv_chunk_t0]
    xor edx,edx
    div qword [tsc_ms]
    call decimal
    call newline
    jmp .chunk_loop

.chunks_done:
    call gp104_sync
    call gr_idle
    jc gp_dispatch_error

    ; Copy RGB FP32 from VRAM to host RAM
    mov rdi,[gv_rgb_ptr]
    mov rsi,[gv_ddst]
    mov ecx,[gv_rgb_size]
    call gp104_ce_d2h

    ; Verify all output FP32 values are finite
    mov rsi,[gv_rgb_ptr]
    mov rcx,[gv_rgb_size]
    shr rcx,2
.chk_f32:
    mov eax,[rsi]
    and eax,0x7f800000
    cmp eax,0x7f800000
    je .nonfinite
    add rsi,4
    dec rcx
    jnz .chk_f32

    ; Compute IEEE CRC32 of host RGB buffer
    mov rsi,[gv_rgb_ptr]
    mov ecx,[gv_rgb_size]
    call crc32_bytes
    mov [gv_rgb_crc],eax
    show 'VAE_RGB_CRC32_MEM=',[gv_rgb_crc]

    say 'VAE_VRAM_PEAK_MIB='
    mov rax,[gv_vram_peak]
    sub rax,GV_VRAM_BASE
    shr rax,20
    call decimal
    call newline

    say 'VAE_TOTAL_MS='
    call ticks
    sub rax,[gv_t0]
    xor edx,edx
    div qword [tsc_ms]
    call decimal
    call newline

    mov byte [gv_ok],1
    line 'VAE_OK'
    ret

.overflow:
    line 'VAE_ARENA_OVERFLOW'
.fail:
    jmp gp104_abort_run
.nonfinite:
    line 'VAE_NONFINITE'
    jmp gp104_abort_run

; Chunked FAT32 export of \GPU_RGB.F32 after firmware restoration, with readback CRC32 check.
; Returns rax=0 on exact match.
gp_save_vae:
    push rbx
    push rbp
    push r13
    sub rsp,32
    lea r8,[gv_rgb_name]
    call delete_file
    mov rdx,0x800000000000000e
    cmp rax,rdx
    je .create
    test rax,rax
    jnz .fail
.create:
    lea r8,[gv_rgb_name]
    mov r9,0x8000000000000003
    call open_file
    test rax,rax
    jnz .fail
    mov rbx,[gv_rgb_ptr]
    mov rbp,[gv_rgb_size]
.write_chunk:
    test rbp,rbp
    jz .flush
    mov r13d,0x100000           ; 1 MiB chunk per EFI Write call
    cmp rbp,r13
    cmovb r13,rbp
    mov [written],r13
    mov rcx,[file]
    lea rdx,[written]
    mov r8,rbx
    call [rcx+40]
    test rax,rax
    jnz .close_fail
    cmp [written],r13
    jne .close_fail
    add rbx,r13
    sub rbp,r13
    jmp .write_chunk
.flush:
    mov rcx,[file]
    call [rcx+80]
    mov rbx,rax
    mov rcx,[file]
    call [rcx+16]
    or rax,rbx
    jnz .fail

    ; Full readback CRC32 verification from FAT32
    lea r8,[gv_rgb_name]
    mov r9d,1
    call open_file
    test rax,rax
    jnz .fail
    mov rbp,[gv_rgb_size]
    mov r13d,-1
.read_chunk:
    test rbp,rbp
    jz .read_done
    mov ebx,0x100000
    cmp rbp,rbx
    cmovb rbx,rbp
    mov [written],rbx
    mov rcx,[file]
    lea rdx,[written]
    mov r8,[gv_scratch]
    call [rcx+32]
    test rax,rax
    jnz .close_fail
    cmp [written],rbx
    jne .close_fail
    mov eax,r13d
    mov rsi,[gv_scratch]
    mov ecx,ebx
    call gt_crc32_update
    mov r13d,eax
    sub rbp,rbx
    jmp .read_chunk
.read_done:
    mov rcx,[file]
    call [rcx+16]
    test rax,rax
    jnz .fail
    not r13d
    say 'VAE_RGB_BYTES='
    mov rax,[gv_rgb_size]
    call decimal
    say ' VAE_RGB_CRC32_DISK='
    mov eax,r13d
    call hex8
    call newline
    cmp r13d,[gv_rgb_crc]
    jne .crc_bad
    xor eax,eax
    jmp .out
.crc_bad:
    line 'GPU_RGB.F32_CRC_MISMATCH'
    mov eax,1
    jmp .out
.close_fail:
    mov rcx,[file]
    call [rcx+16]
.fail:
    line 'GPU_RGB.F32_WRITE_ERROR'
    mov eax,1
.out:
    add rsp,32
    pop r13
    pop rbp
    pop rbx
    ret
