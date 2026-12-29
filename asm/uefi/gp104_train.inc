; Bare-metal GP104 (sm_61) 30-layer W8A32 QLoRA trainer for UEFI BOOTX64.EFI.
; Fits positive F and even H,W (seq <= 7808, rank <= 16, 300 adapters) inside the 64-bit
; PD1[1..13] VA window (0x20000000..0x1C0000000, up to 6.5 GiB VRAM).
; Zero OS, zero CUDA, zero atomics, zero global cross-attn KV cache.

GT_WEIGHTS_BASE equ 0x20000000
GT_ARENA_LIMIT  equ 0x1C0000000
GT_MAX_SEQ      equ 7808
GT_MAX_RANK     equ 16
GT_LAYERS       equ 30
GT_MODS_PER_L   equ 10
GT_ADAPTERS     equ GT_LAYERS * GT_MODS_PER_L
GT_DIM          equ 1536
GT_HIDDEN       equ 8960
GT_HEADS        equ 12
GT_TEXT_LEN     equ 512
GT_TEXT_DIM     equ 4096
GT_OUT_BYTES    equ 48 * 1024 * 1024
GT_MAX_DAT      equ 256 * 1024 * 1024
GT_WBIN_HEADER  equ 68
GT_WBIN_TABLE   equ 52928

; Adapter table entry (48 bytes):
; +0:  w_idx (dd)
; +4:  in_dim (dd)
; +8:  out_dim (dd)
; +12: pad (dd)
; +16: a_va (dq)
; +24: b_va (dq)
; +32: da_va (dq)
; +40: db_va (dq)
GT_ENT_SIZE equ 48

section .rodata
gt_dat_name:    dw __utf16__('\TRAIN.DAT'),0
gt_cfg_name:    dw __utf16__('\TRAIN.CFG'),0
gt_preview_name: dw __utf16__('\PREVIEW.F32'),0
gt_out_name:    dw __utf16__('\LORA_OUT.ST'),0

gt_wbin_expect:
    db 'WANASM01'
    dd 1, 1, 1536, 8960, 12, 30, 16, 16, 256, 4096, 512, 1, 2, 2, 825

gt_mod_wbin_off: db 1, 3, 5, 7, 13, 15, 17, 19, 23, 25
gt_mod_in:       dd 1536,1536,1536,1536,1536,1536,1536,1536,1536,8960
gt_mod_out:      dd 1536,1536,1536,1536,1536,1536,1536,1536,8960,1536

gt_mod_names:
    db 'self_attn.q',0
    db 'self_attn.k',0
    db 'self_attn.v',0
    db 'self_attn.o',0
    db 'cross_attn.q',0
    db 'cross_attn.k',0
    db 'cross_attn.v',0
    db 'cross_attn.o',0
    db 'ffn.0',0
    db 'ffn.2',0

gt_st_root:     db '"diffusion_model.blocks.',0
gt_st_a:        db '.lora_A.weight":{"dtype":"F16","shape":[',0
gt_st_b:        db '.lora_B.weight":{"dtype":"F16","shape":[',0
gt_st_alpha:    db '.alpha":{"dtype":"F32","shape":[],"data_offsets":[',0
gt_st_offsets:  db '],"data_offsets":[',0

gt_cfg_k_steps:   db 'steps',0
gt_cfg_k_rank:    db 'rank',0
gt_cfg_k_alpha:   db 'alpha_e6',0
gt_cfg_k_lr:      db 'lr_e6',0
gt_cfg_k_wd:      db 'wd_e6',0
gt_cfg_k_clip:    db 'clip_e6',0
gt_cfg_k_shift:   db 'shift_e6',0
gt_cfg_k_fixed_t: db 'fixed_t_e6',0
gt_cfg_k_preview_every: db 'preview_every',0
gt_cfg_k_preview_seed: db 'preview_seed',0
gt_cfg_k_seed:    db 'seed',0

gt_one_f:       dd __float32__(1.0)
gt_b1_f:        dd __float32__(0.9)
gt_b2_f:        dd __float32__(0.999)
gt_eps_f:       dd __float32__(1.0e-8)
gt_thousand_f:  dd __float32__(1000.0)
gt_million_d:   dq 1000000.0
gt_micro_d:     dq 0.000001
gt_b1_d:        dq 0.9
gt_b2_d:        dq 0.999
gt_one_d:       dq 1.0
gt_two_d:       dq 2.0
gt_u32_scale_d: dq 0.00000000023283064365386962890625 ; 2^-32

section .bss
alignb 8
gp_train_mode:  resb 1
gt_ok:          resb 1
gt_b0_trace:    resb 1
                resb 5
gt_dat_ptr:     resq 1
gt_dat_size:    resq 1
gt_dat_alloc:   resq 1
gt_out_ptr:     resq 1
gt_out_bytes:   resq 1
gt_out_crc:     resd 1
gt_dat_count:   resd 1
gt_dat_stride:  resd 1
gt_f_lat:       resd 1
gt_h_lat:       resd 1
gt_w_lat:       resd 1
gt_preview_every: resd 1
gt_preview_seed:  resd 1
gt_preview_crc:   resd 1
gt_preview_idx:   resd 1
gt_forward_time:  resd 1
gt_checkpoint:    resd 1
gt_preview_ptr:   resq 1
gt_preview_rng:   resq 1
gt_preview_t0:    resq 1
gt_target_live:   resb 1
alignb 4

; Training hyperparameters (configured via TRAIN.CFG or defaults)
gt_steps:       resd 1
gt_rank:        resd 1
gt_alpha_e6:    resd 1
gt_lr_e6:       resd 1
gt_wd_e6:       resd 1
gt_clip_e6:     resd 1
gt_shift_e6:    resd 1
gt_fixed_t_e6:  resd 1
gt_seed:        resd 1

; Derived float32 hyperparameters & RNG/AdamW state
gt_alpha_f:     resd 1
gt_scale_f:     resd 1
gt_lr_f:        resd 1
gt_wd_f:        resd 1
gt_clip_f:      resd 1
gt_shift_f:     resd 1
gt_fixed_t_f:   resd 1
gt_cur_t_f:     resd 1
gt_cur_t1000_f: resd 1
gt_clip_scale:  resd 1
gt_c1_f:        resd 1
gt_c2_f:        resd 1
gt_b1_pow:      resq 1
gt_b2_pow:      resq 1
gt_rng_state:   resq 1
gt_step_idx:    resd 1
gt_n_params:    resd 1
gt_loss_blocks: resd 1
gt_seq_d:       resd 1
gt_gq:          resd 1
gt_gk_c:        resd 1
gt_step_t0:     resq 1
gt_total_t0:    resq 1
gt_stats_host:  resd 2
gt_cfg_buf:     resb 4096

; Dynamic GPU VA layout inside PD1[1..13] (all 64-bit, 256-byte aligned)
alignb 8
gt_arena_base:  resq 1
gt_arena_end:   resq 1
gt_arena_limit: resq 1
gt_va_master:   resq 1
gt_va_grad:     resq 1
gt_va_m:        resq 1
gt_va_v:        resq 1
gt_va_ckpt:     resq 1
gt_va_gather:   resq 1
gt_va_scatter:  resq 1
gt_va_trig:     resq 1
gt_va_freq:     resq 1
gt_va_ones:     resq 1
gt_va_zeros:    resq 1
gt_va_x0_f16:   resq 1
gt_va_x0:       resq 1
gt_va_eps:      resq 1
gt_va_xt:       resq 1
gt_va_patches:  resq 1
gt_va_vel:      resq 1
gt_va_d_vel:    resq 1
gt_va_txt_f16:  resq 1
gt_va_txt_f32:  resq 1
gt_va_txt_tmp:  resq 1
gt_va_ctx:      resq 1
gt_va_embed:    resq 1
gt_va_t_tmp:    resq 1
gt_va_proj:     resq 1
gt_va_mod:      resq 1
gt_va_head_mod: resq 1
gt_va_x:        resq 1
gt_va_normed0:  resq 1
gt_va_q_raw:    resq 1
gt_va_k_raw:    resq 1
gt_va_q:        resq 1
gt_va_k:        resq 1
gt_va_v_act:    resq 1
gt_va_attn_o:   resq 1
gt_va_mid0:     resq 1
gt_va_normed1:  resq 1
gt_va_cq_raw:   resq 1
gt_va_cq:       resq 1
gt_va_ck_raw:   resq 1
gt_va_ck:       resq 1
gt_va_cv:       resq 1
gt_va_c_o:      resq 1
gt_va_mid1:     resq 1
gt_va_normed2:  resq 1
gt_va_ffn_pre:  resq 1
gt_va_ffn_act:  resq 1
gt_va_d_x:      resq 1
gt_va_d_tmp:    resq 1
gt_va_d_normed: resq 1
gt_va_d_q:      resq 1
gt_va_d_k:      resq 1
gt_va_d_v:      resq 1
gt_va_d_o:      resq 1
gt_va_d_ffn:    resq 1
gt_va_lse0:     resq 1
gt_va_lse1:     resq 1
gt_va_delta:    resq 1
gt_va_low:      resq 1
gt_va_low_g:    resq 1
gt_va_partials: resq 1
gt_va_scalar:   resq 1

; Scratch call arguments for lora_fwd / lora_bwd
gt_arg_src:     resq 1
gt_arg_dst:     resq 1
gt_arg_dy:      resq 1
gt_arg_dx:      resq 1
gt_arg_x_in:    resq 1
gt_arg_x_out:   resq 1
gt_tmp_w:       resq 1
gt_tmp_sw:      resq 1
gt_tmp_b:       resq 1
gt_arg_m:       resd 1
gt_arg_accum:   resd 1
gt_arg_layer:   resd 1
gt_arg_need_dx: resd 1
gt_tmp_gx:      resd 1
gt_tmp_gy:      resd 1

alignb 8
gt_adapters:    resb GT_ADAPTERS * GT_ENT_SIZE

section .text

; ============================================================================
; Portable pure-CPU helpers (tested standalone in Linux ELF & used in UEFI)
; ============================================================================

; Set default training hyperparameters and derive float32 constants.
gt_cfg_defaults:
    mov dword [gt_steps],10
    mov dword [gt_rank],16
    mov dword [gt_alpha_e6],16000000
    mov dword [gt_lr_e6],200
    mov dword [gt_wd_e6],10000
    mov dword [gt_clip_e6],1000000
    mov dword [gt_shift_e6],3000000
    mov dword [gt_fixed_t_e6],0
    mov dword [gt_preview_every],0
    mov dword [gt_preview_seed],123
    mov dword [gt_seed],1337
    jmp gt_cfg_finalize

; Parse ASCII key=uint32 lines in [rsi..rsi+ecx). Ignores comments (#/;) and blank lines.
gt_parse_cfg:
    push rbx
    push rbp
    push r12
    push r13
    mov r12,rsi
    lea r13,[rsi+rcx]
.line:
    cmp r12,r13
    jae .done
.skip_ws:
    cmp r12,r13
    jae .done
    mov al,[r12]
    cmp al,' '
    je .ws_inc
    cmp al,9
    je .ws_inc
    cmp al,13
    je .ws_inc
    cmp al,10
    je .ws_inc
    jmp .check_comment
.ws_inc:
    inc r12
    jmp .skip_ws
.check_comment:
    cmp al,'#'
    je .skip_eol
    cmp al,';'
    je .skip_eol
    ; Key starts at r12; find '=' or EOL
    mov rbx,r12
.find_eq:
    cmp r12,r13
    jae .done
    mov al,[r12]
    cmp al,'='
    je .got_eq
    cmp al,10
    je .skip_eol
    cmp al,13
    je .skip_eol
    inc r12
    jmp .find_eq
.got_eq:
    mov rbp,r12
    sub rbp,rbx                 ; key length in rbp
    inc r12                     ; skip '='
    ; Trim trailing spaces on key
.trim_key:
    test rbp,rbp
    jz .skip_eol
    cmp byte [rbx+rbp-1],' '
    je .trim_dec
    cmp byte [rbx+rbp-1],9
    jne .parse_val
.trim_dec:
    dec rbp
    jmp .trim_key
.parse_val:
    ; Skip spaces after '='
.val_ws:
    cmp r12,r13
    jae .skip_eol
    mov al,[r12]
    cmp al,' '
    je .val_ws_inc
    cmp al,9
    jne .val_digits
.val_ws_inc:
    inc r12
    jmp .val_ws
.val_digits:
    xor eax,eax
    xor edx,edx
.digit:
    cmp r12,r13
    jae .val_done
    movzx ecx,byte [r12]
    sub ecx,'0'
    cmp ecx,9
    ja .val_done
    imul rax,rax,10
    add rax,rcx
    mov r8d,0xffffffff
    cmp rax,r8
    ja .cfg_err
    inc edx
    inc r12
    jmp .digit
.val_done:
    test edx,edx
    jz .skip_eol
    mov edx,eax                 ; parsed uint32 value in edx
    ; Match key [rbx..rbx+rbp)
    lea rdi,[gt_cfg_k_steps]
    call gt_key_eq
    jnc .try_rank
    mov [gt_steps],edx
    jmp .skip_eol
.try_rank:
    lea rdi,[gt_cfg_k_rank]
    call gt_key_eq
    jnc .try_alpha
    mov [gt_rank],edx
    jmp .skip_eol
.try_alpha:
    lea rdi,[gt_cfg_k_alpha]
    call gt_key_eq
    jnc .try_lr
    mov [gt_alpha_e6],edx
    jmp .skip_eol
.try_lr:
    lea rdi,[gt_cfg_k_lr]
    call gt_key_eq
    jnc .try_wd
    mov [gt_lr_e6],edx
    jmp .skip_eol
.try_wd:
    lea rdi,[gt_cfg_k_wd]
    call gt_key_eq
    jnc .try_clip
    mov [gt_wd_e6],edx
    jmp .skip_eol
.try_clip:
    lea rdi,[gt_cfg_k_clip]
    call gt_key_eq
    jnc .try_shift
    mov [gt_clip_e6],edx
    jmp .skip_eol
.try_shift:
    lea rdi,[gt_cfg_k_shift]
    call gt_key_eq
    jnc .try_fixed_t
    mov [gt_shift_e6],edx
    jmp .skip_eol
.try_fixed_t:
    lea rdi,[gt_cfg_k_fixed_t]
    call gt_key_eq
    jnc .try_seed
    mov [gt_fixed_t_e6],edx
    jmp .skip_eol
.try_seed:
    lea rdi,[gt_cfg_k_seed]
    call gt_key_eq
    jnc .try_every
    mov [gt_seed],edx
    jmp .skip_eol
.try_every:
    lea rdi,[gt_cfg_k_preview_every]
    call gt_key_eq
    jnc .try_preview_seed
    mov [gt_preview_every],edx
    jmp .skip_eol
.try_preview_seed:
    lea rdi,[gt_cfg_k_preview_seed]
    call gt_key_eq
    jnc .skip_eol
    mov [gt_preview_seed],edx
.skip_eol:
    cmp r12,r13
    jae .done
    mov al,[r12]
    inc r12
    cmp al,10
    jne .skip_eol
    jmp .line
.done:
    call gt_cfg_finalize
    clc
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.cfg_err:
    stc
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Validate/clamp integer bounds and derive float32 hyperparameters from *_e6.
gt_cfg_finalize:
    cmp dword [gt_steps],1
    jae .steps_ok
    mov dword [gt_steps],1
.steps_ok:
    cmp dword [gt_rank],1
    jb .bad_rank
    cmp dword [gt_rank],GT_MAX_RANK
    jbe .rank_ok
.bad_rank:
    mov dword [gt_rank],16
.rank_ok:
    mov eax,[gt_alpha_e6]
    cvtsi2sd xmm0,rax
    mulsd xmm0,[gt_micro_d]
    cvtsd2ss xmm1,xmm0
    movss [gt_alpha_f],xmm1
    mov eax,[gt_rank]
    cvtsi2sd xmm2,rax
    divsd xmm0,xmm2
    cvtsd2ss xmm1,xmm0
    movss [gt_scale_f],xmm1

    mov eax,[gt_lr_e6]
    cvtsi2sd xmm0,rax
    mulsd xmm0,[gt_micro_d]
    cvtsd2ss xmm1,xmm0
    movss [gt_lr_f],xmm1

    mov eax,[gt_wd_e6]
    cvtsi2sd xmm0,rax
    mulsd xmm0,[gt_micro_d]
    cvtsd2ss xmm1,xmm0
    movss [gt_wd_f],xmm1

    mov eax,[gt_clip_e6]
    cvtsi2sd xmm0,rax
    mulsd xmm0,[gt_micro_d]
    cvtsd2ss xmm1,xmm0
    movss [gt_clip_f],xmm1

    mov eax,[gt_shift_e6]
    cvtsi2sd xmm0,rax
    mulsd xmm0,[gt_micro_d]
    cvtsd2ss xmm1,xmm0
    movss [gt_shift_f],xmm1

    mov eax,[gt_fixed_t_e6]
    cvtsi2sd xmm0,rax
    mulsd xmm0,[gt_micro_d]
    cvtsd2ss xmm1,xmm0
    movss [gt_fixed_t_f],xmm1
    ret

; Compare key [rbx..rbx+rbp) with null-terminated [rdi]. Sets CF=1 on match.
gt_key_eq:
    xor ecx,ecx
.cmp:
    cmp rcx,rbp
    je .end
    mov al,[rdi+rcx]
    test al,al
    jz .no
    cmp al,[rbx+rcx]
    jne .no
    inc rcx
    jmp .cmp
.end:
    cmp byte [rdi+rcx],0
    jne .no
    stc
    ret
.no:
    clc
    ret

; xorshift64* uniform in (0, 1], returned in ST(0).
gt_uniform:
    lea rsi,[gt_rng_state]
gt_uniform_state:
    mov rax,[rsi]
    mov rdx,rax
    shr rdx,12
    xor rax,rdx
    mov rdx,rax
    shl rdx,25
    xor rax,rdx
    mov rdx,rax
    shr rdx,27
    xor rax,rdx
    mov [rsi],rax
    mov rdx,2685821657736338717
    imul rax,rdx
    shr rax,32
    inc rax
    push rax
    fild qword [rsp]
    add rsp,8
    fmul qword [gt_u32_scale_d]
    ret

; Box-Muller standard normal pair returned in ST(0) and ST(1).
gt_normal_pair:
    lea rsi,[gt_rng_state]
gt_normal_state:
    call gt_uniform_state
    fldln2
    fxch
    fyl2x
    fadd st0,st0
    fchs
    fsqrt
    call gt_uniform_state
    fldpi
    fmulp
    fadd st0,st0
    fsincos
    fmul st0,st2
    fxch
    fmulp st2,st0
    ret

; Fill ecx float32 values at rdi with N(0, 1) using gt_normal_pair.
gt_fill_normal:
    lea rsi,[gt_rng_state]
gt_fill_normal_state:
    push rbx
    mov ebx,ecx
.pair:
    test ebx,ebx
    jz .done
    call gt_normal_state
    fstp dword [rdi]
    add rdi,4
    dec ebx
    jz .drop
    fstp dword [rdi]
    add rdi,4
    dec ebx
    jmp .pair
.drop:
    fstp st0
.done:
    pop rbx
    ret

; Initialize Training Arena VA map starting at rax (64-bit weights end VA).
; Requires [seq], [latent_count], [gt_rank] to be set.
; Uses [gt_arena_limit] if non-zero, else GT_ARENA_LIMIT.
; Returns CF=0 on success (gt_arena_end <= limit), CF=1 on overflow.
gt_init_arena:
    push rbx
    push rbp
    push r12
    push r13
    add rax,255
    and rax,-256
    mov [gt_arena_base],rax
    mov ecx,[seq]
    dec ecx
    cmp ecx,GT_MAX_SEQ
    jae .overflow
    mov rbp,rax                 ; 64-bit bump cursor in rbp
    mov r10,[gt_arena_limit]
    test r10,r10
    jnz .have_lim
    mov r10,GT_ARENA_LIMIT
    mov [gt_arena_limit],r10
.have_lim:

    ; Compute total LoRA parameters across 30 layers x 10 modules
    lea r8,[gt_mod_in]
    lea r9,[gt_mod_out]
    xor r12d,r12d               ; total param count
    xor ebx,ebx                 ; layer 0..29
.cnt_l:
    xor ecx,ecx                 ; mod 0..9
.cnt_m:
    mov eax,[r8+rcx*4]
    add eax,[r9+rcx*4]
    imul eax,[gt_rank]
    add r12d,eax
    inc ecx
    cmp ecx,GT_MODS_PER_L
    jb .cnt_m
    inc ebx
    cmp ebx,GT_LAYERS
    jb .cnt_l
    mov [gt_n_params],r12d

    ; Helper macro: bump-allocate %2 bytes (rounded to 256B), store 64-bit VA in [%1]
%macro gt_alloc 2
    mov eax,%2
    add rax,255
    and rax,-256
    lea rdx,[rbp+rax]
    cmp rdx,[gt_arena_limit]
    ja .overflow
    mov [%1],rbp
    mov rbp,rdx
%endmacro

    ; 1. LoRA state: master, grad, m, v (FP32)
    mov r8d,[gt_n_params]
    shl r8d,2
    gt_alloc gt_va_master, r8d
    gt_alloc gt_va_grad,   r8d
    gt_alloc gt_va_m,      r8d
    gt_alloc gt_va_v,      r8d

    ; Populate 300 adapter descriptors (gt_adapters, 48 bytes each)
    lea r13,[gt_adapters]
    xor r8d,r8d                 ; running param offset (elements)
    xor ebx,ebx                 ; layer
.ent_l:
    xor ecx,ecx                 ; mod
.ent_m:
    imul eax,ebx,64
    add eax,1000
    lea r11,[gt_mod_wbin_off]
    movzx edx,byte [r11+rcx]
    add eax,edx
    mov [r13+0],eax             ; w_idx
    lea r11,[gt_mod_in]
    mov r9d,[r11+rcx*4]
    lea r11,[gt_mod_out]
    mov r10d,[r11+rcx*4]
    mov [r13+4],r9d             ; in_dim
    mov [r13+8],r10d            ; out_dim
    mov dword [r13+12],0        ; pad
    mov eax,r8d
    shl rax,2
    mov rdx,[gt_va_master]
    add rdx,rax
    mov [r13+16],rdx            ; a_va (64-bit)
    mov rdx,[gt_va_grad]
    add rdx,rax
    mov [r13+32],rdx            ; da_va (64-bit)
    mov eax,r9d
    imul eax,[gt_rank]
    add r8d,eax
    mov eax,r8d
    shl rax,2
    mov rdx,[gt_va_master]
    add rdx,rax
    mov [r13+24],rdx            ; b_va (64-bit)
    mov rdx,[gt_va_grad]
    add rdx,rax
    mov [r13+40],rdx            ; db_va (64-bit)
    mov eax,r10d
    imul eax,[gt_rank]
    add r8d,eax
    add r13,GT_ENT_SIZE
    inc ecx
    cmp ecx,GT_MODS_PER_L
    jb .ent_m
    inc ebx
    cmp ebx,GT_LAYERS
    jb .ent_l

    ; 2. FP16 block input checkpoints: 30 * seq * 1536 * 2
    mov eax,[seq]
    imul eax,GT_DIM
    mov [gt_seq_d],eax
    imul r8d,eax,GT_LAYERS * 2
    gt_alloc gt_va_ckpt, r8d

    ; 3. Static tables & IO buffers
    mov r8d,[seq]
    shl r8d,8                   ; seq * 256 (gather/scatter)
    gt_alloc gt_va_gather,  r8d
    gt_alloc gt_va_scatter, r8d
    mov r8d,[seq]
    shl r8d,9                   ; seq * 512 (FP32 cos/sin 64 pairs)
    gt_alloc gt_va_trig,    r8d
    gt_alloc gt_va_freq,    512
    gt_alloc gt_va_ones,    6 * GT_DIM * 4
    gt_alloc gt_va_zeros,   GT_DIM * 4

    mov r8d,[latent_count]
    shl r8d,1                   ; FP16 latent bytes
    gt_alloc gt_va_x0_f16,  r8d
    shl r8d,1                   ; FP32 latent bytes
    gt_alloc gt_va_x0,      r8d
    gt_alloc gt_va_eps,     r8d
    gt_alloc gt_va_xt,      r8d
    gt_alloc gt_va_patches, r8d
    gt_alloc gt_va_vel,     r8d
    gt_alloc gt_va_d_vel,   r8d

    gt_alloc gt_va_txt_f16, GT_TEXT_LEN * GT_TEXT_DIM * 2
    gt_alloc gt_va_txt_f32, GT_TEXT_LEN * GT_TEXT_DIM * 4
    gt_alloc gt_va_txt_tmp, GT_TEXT_LEN * GT_DIM * 4
    gt_alloc gt_va_ctx,     GT_TEXT_LEN * GT_DIM * 4

    gt_alloc gt_va_embed,    GT_DIM * 4
    gt_alloc gt_va_t_tmp,    GT_DIM * 4
    gt_alloc gt_va_proj,     6 * GT_DIM * 4
    gt_alloc gt_va_mod,      6 * GT_DIM * 4
    gt_alloc gt_va_head_mod, 2 * GT_DIM * 4

    ; 4. Intra-block FP32 activations & backward buffers
    mov r8d,[gt_seq_d]
    shl r8d,2                   ; seq * 1536 * 4
    gt_alloc gt_va_x,        r8d
    gt_alloc gt_va_normed0,  r8d
    gt_alloc gt_va_q_raw,    r8d
    gt_alloc gt_va_k_raw,    r8d
    gt_alloc gt_va_q,        r8d
    gt_alloc gt_va_k,        r8d
    gt_alloc gt_va_v_act,    r8d
    gt_alloc gt_va_attn_o,   r8d
    gt_alloc gt_va_mid0,     r8d
    gt_alloc gt_va_normed1,  r8d
    gt_alloc gt_va_cq_raw,   r8d
    gt_alloc gt_va_cq,       r8d
    gt_alloc gt_va_c_o,      r8d
    gt_alloc gt_va_mid1,     r8d
    gt_alloc gt_va_normed2,  r8d
    gt_alloc gt_va_d_x,      r8d
    gt_alloc gt_va_d_tmp,    r8d
    gt_alloc gt_va_d_normed, r8d
    gt_alloc gt_va_d_q,      r8d
    gt_alloc gt_va_d_o,      r8d

    mov r8d,[seq]
    cmp r8d,GT_TEXT_LEN
    jae .dkv_sz
    mov r8d,GT_TEXT_LEN
.dkv_sz:
    imul r8d,GT_DIM * 4
    gt_alloc gt_va_d_k,      r8d
    gt_alloc gt_va_d_v,      r8d

    mov r8d,GT_TEXT_LEN * GT_DIM * 4
    gt_alloc gt_va_ck_raw,   r8d
    gt_alloc gt_va_ck,       r8d
    gt_alloc gt_va_cv,       r8d

    mov r8d,[seq]
    imul r8d,GT_HIDDEN * 4
    gt_alloc gt_va_ffn_pre,  r8d
    gt_alloc gt_va_ffn_act,  r8d
    gt_alloc gt_va_d_ffn,    r8d

    mov r8d,[seq]
    imul r8d,GT_HEADS * 4
    gt_alloc gt_va_lse0,     r8d
    gt_alloc gt_va_lse1,     r8d
    gt_alloc gt_va_delta,    r8d

    mov r8d,[seq]
    cmp r8d,GT_TEXT_LEN
    jae .low_sz
    mov r8d,GT_TEXT_LEN
.low_sz:
    imul r8d,[gt_rank]
    shl r8d,2
    gt_alloc gt_va_low,      r8d
    gt_alloc gt_va_low_g,    r8d

    mov eax,[latent_count]
    add eax,255
    shr eax,8
    mov [gt_loss_blocks],eax
    cmp eax,256
    jae .part_sz
    mov eax,256
.part_sz:
    shl eax,2
    gt_alloc gt_va_partials, eax
    gt_alloc gt_va_scalar,   256

    mov [gt_arena_end],rbp

    mov eax,[seq]
    add eax,3
    shr eax,2
    mov [gt_gq],eax
    mov dword [gt_gk_c],GT_TEXT_LEN / 4

    clc
    jmp .out
.overflow:
    stc
.out:
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Build ComfyUI-compatible 900-key .safetensors JSON header directly at [rdi+8].
; Writes 8-byte header_len at [rdi], pads JSON to 16-byte alignment with spaces.
; Returns rax = 8 + header_len (byte offset where FP16 weight blob begins).
gt_build_st_header:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r15,rdi                 ; base of safetensors output buffer
    lea rdi,[r15+8]
    mov al,'{'
    stosb
    xor ebp,ebp                 ; running byte offset inside weight blob
    xor ebx,ebx                 ; layer = 0..29
.layer:
    lea r14,[gt_mod_names]
    xor r12d,r12d               ; mod = 0..9
.mod:
    ; --- lora_A.weight ---
    lea rsi,[gt_st_root]
    call gt_st_str
    mov eax,ebx
    call gt_st_u32
    mov al,'.'
    stosb
    mov rsi,r14
    call gt_st_str
    lea rsi,[gt_st_a]
    call gt_st_str
    mov eax,[gt_rank]
    call gt_st_u32
    mov al,','
    stosb
    lea r11,[gt_mod_in]
    mov eax,[r11+r12*4]
    call gt_st_u32
    lea rsi,[gt_st_offsets]
    call gt_st_str
    mov eax,ebp
    call gt_st_u32
    mov al,','
    stosb
    lea r11,[gt_mod_in]
    mov eax,[r11+r12*4]
    imul eax,[gt_rank]
    lea ebp,[rbp+rax*2]
    mov eax,ebp
    call gt_st_u32
    mov eax,0x2c7d5d            ; "]},"
    stosw
    shr eax,16
    stosb

    ; --- lora_B.weight ---
    lea rsi,[gt_st_root]
    call gt_st_str
    mov eax,ebx
    call gt_st_u32
    mov al,'.'
    stosb
    mov rsi,r14
    call gt_st_str
    lea rsi,[gt_st_b]
    call gt_st_str
    lea r11,[gt_mod_out]
    mov eax,[r11+r12*4]
    call gt_st_u32
    mov al,','
    stosb
    mov eax,[gt_rank]
    call gt_st_u32
    lea rsi,[gt_st_offsets]
    call gt_st_str
    mov eax,ebp
    call gt_st_u32
    mov al,','
    stosb
    lea r11,[gt_mod_out]
    mov eax,[r11+r12*4]
    imul eax,[gt_rank]
    lea ebp,[rbp+rax*2]
    mov eax,ebp
    call gt_st_u32
    mov eax,0x2c7d5d            ; "]},"
    stosw
    shr eax,16
    stosb

    ; --- .alpha (placed after all FP16 weights) ---
    lea rsi,[gt_st_root]
    call gt_st_str
    mov eax,ebx
    call gt_st_u32
    mov al,'.'
    stosb
    mov rsi,r14
    call gt_st_str
    mov r14,rsi                 ; advance r14 past null terminator to next mod name
    lea rsi,[gt_st_alpha]
    call gt_st_str
    imul r8d,ebx,GT_MODS_PER_L
    add r8d,r12d
    mov eax,[gt_n_params]
    add eax,eax
    lea r8d,[rax+r8*4]
    mov eax,r8d
    call gt_st_u32
    mov al,','
    stosb
    lea eax,[r8+4]
    call gt_st_u32
    mov eax,0x2c7d5d            ; "]},"
    stosw
    shr eax,16
    stosb

    inc r12d
    cmp r12d,GT_MODS_PER_L
    jb .mod
    inc ebx
    cmp ebx,GT_LAYERS
    jb .layer

    mov byte [rdi-1],'}'
.pad:
    lea rax,[r15+8]
    mov rcx,rdi
    sub rcx,rax
    test ecx,15
    jz .pad_done
    mov al,' '
    stosb
    jmp .pad
.pad_done:
    mov [r15],rcx               ; 8-byte little-endian header_len
    lea rax,[rcx+8]             ; data start offset relative to r15
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

gt_st_str:
    lodsb
    test al,al
    jz .done
    stosb
    jmp gt_st_str
.done:
    ret

; Append unsigned 32-bit decimal eax to [rdi].
gt_st_u32:
    push rbx
    push rdx
    sub rsp,16
    lea rbx,[rsp+15]
    mov ecx,10
.div:
    xor edx,edx
    div ecx
    add dl,'0'
    mov [rbx],dl
    dec rbx
    test eax,eax
    jnz .div
    inc rbx
    lea rcx,[rsp+16]
    sub rcx,rbx
.copy:
    mov al,[rbx]
    stosb
    inc rbx
    dec rcx
    jnz .copy
    add rsp,16
    pop rdx
    pop rbx
    ret

; Write Kaiming uniform A and zero B for layer ebx into host buffer rdi.
; Returns ecx = bytes written for this layer.
gt_init_layer_master:
    push rbx
    push rbp
    push r12
    push r13
    mov r12,rdi                 ; start ptr
    xor ebx,ebx                 ; mod 0..9
.mod:
    lea r11,[gt_mod_in]
    mov eax,[r11+rbx*4]
    ; lim = 1.0 / sqrt(in_dim)
    cvtsi2sd xmm0,rax
    sqrtsd xmm0,xmm0
    movsd xmm1,[gt_one_d]
    divsd xmm1,xmm0             ; xmm1 = lim (FP64)
    mov ecx,eax
    imul ecx,[gt_rank]          ; A element count
.fill_a:
    call gt_uniform             ; ST(0) in (0, 1]
    sub rsp,8
    fstp qword [rsp]
    movsd xmm0,[rsp]
    add rsp,8
    mulsd xmm0,[gt_two_d]
    subsd xmm0,[gt_one_d]       ; (-1, +1]
    mulsd xmm0,xmm1             ; (-lim, +lim]
    cvtsd2ss xmm2,xmm0
    movss [rdi],xmm2
    add rdi,4
    dec ecx
    jnz .fill_a
    ; Zero B: out_dim * rank floats
    lea r11,[gt_mod_out]
    mov ecx,[r11+rbx*4]
    imul ecx,[gt_rank]
    xor eax,eax
    rep stosd
    inc ebx
    cmp ebx,GT_MODS_PER_L
    jb .mod
    mov rax,rdi
    sub rax,r12
    mov ecx,eax
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Sample shifted logit-normal t = shift / (shift + exp(-z)) into [gt_cur_t_f].
; Uses x87 exp via 2^(x * log2(e)).
gt_sample_t:
    call gt_normal_pair
    fstp st1                    ; keep z in ST(0)
    fchs                        ; -z
    fldl2e
    fmulp                       ; y = -z * log2(e)
    fld st0
    frndint                     ; int(y)
    fsub st1,st0                ; frac(y) in st1, int(y) in st0
    fxch
    f2xm1
    fld1
    faddp
    fscale                      ; exp(-z) = 2^frac * 2^int
    fstp st1                    ; ST(0) = exp(-z)
    fld dword [gt_shift_f]
    fadd st1,st0                ; ST(0)=shift, ST(1)=shift+exp(-z)
    fdivrp                      ; ST(0) = shift / (shift + exp(-z))
    fstp dword [gt_cur_t_f]
    ret

; ============================================================================
; UEFI Boot Services loader, GPU execution engine, and FAT32 exporter
; ============================================================================
%ifndef GP104_LAYOUT_ONLY

; Incremental IEEE CRC32 update: eax = running crc (start 0xFFFFFFFF),
; rsi = buf, ecx = len. Returns updated eax (caller inverts with `not eax`).
gt_crc32_update:
    lea rdi,[crc_table]
    test ecx,ecx
    jz .done
.byte:
    movzx edx,byte [rsi]
    xor dl,al
    shr eax,8
    xor eax,[rdi+rdx*4]
    inc rsi
    dec ecx
    jnz .byte
.done:
    ret

; Load TRAIN.DAT, optional TRAIN.CFG, WAN.WBIN and allocate separate host buffers.
; Called from gp_load_auto when \TRAIN.DAT exists on the USB volume.
; Caller expects eax=0 on success, eax=1 on failure.
gp_load_train:
    sub rsp,40
    ; Disable UEFI 30-minute watchdog timer for multi-step training runs.
    xor ecx,ecx
    xor edx,edx
    xor r8d,r8d
    xor r9d,r9d
    call [r12+0x100]

    mov byte [gp_train_mode],1
    mov byte [gt_ok],0
    call gt_cfg_defaults

    ; Optional \TRAIN.CFG
    lea r8,[gt_cfg_name]
    mov r9d,1
    call open_file
    test rax,rax
    jz .read_cfg
    mov rdx,0x800000000000000e  ; EFI_NOT_FOUND
    cmp rax,rdx
    je .no_cfg
    jmp .bad
.read_cfg:
    mov rcx,[file]
    mov qword [written],4096
    lea rdx,[written]
    lea r8,[gt_cfg_buf]
    call [rcx+32]
    mov rbx,rax
    mov rcx,[file]
    call [rcx+16]
    test rbx,rbx
    jnz .bad
    lea rsi,[gt_cfg_buf]
    mov ecx,[written]
    call gt_parse_cfg
    jc .bad
    line 'TRAIN_CFG_OK'
.no_cfg:
    ; Open \TRAIN.DAT, query exact file size, allocate separate pages
    lea r8,[gt_dat_name]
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
    jnz .close_dat_bad
    mov rbx,[file_info_buf+8]
    cmp rbx,64
    jb .close_dat_bad
    cmp rbx,GT_MAX_DAT
    ja .close_dat_bad
    mov [gt_dat_size],rbx
    lea rax,[rbx+0x1fffff]
    and rax,-0x200000
    mov [gt_dat_alloc],rax
    mov qword [gt_dat_ptr],-1
    xor ecx,ecx
    mov edx,2
    mov r8,rax
    shr r8,12
    lea r9,[gt_dat_ptr]
    call [r12+0x28]
    test rax,rax
    jnz .close_dat_bad
    mov rdi,[gt_dat_ptr]
    mov ebx,[gt_dat_size]
    call gp_read_open           ; reads ebx bytes and closes [file]
    test rax,rax
    jnz .bad

    ; Validate WANDAT01 header
    mov rsi,[gt_dat_ptr]
    mov rax,'WANDAT01'
    cmp [rsi],rax
    jne .bad
    cmp dword [rsi+8],1         ; version == 1
    jne .bad
    mov eax,[rsi+12]
    test eax,eax                ; count >= 1
    jz .bad
    mov [gt_dat_count],eax
    mov eax,[rsi+16]
    mov edx,[rsi+20]
    mov ecx,[rsi+24]
    call d_set_geometry
    jc .bad
    cmp dword [seq],GT_MAX_SEQ
    ja .bad
    cmp dword [rsi+28],GT_TEXT_LEN
    jne .bad
    cmp dword [rsi+32],GT_TEXT_DIM
    jne .bad

    ; Check exact file size: 64 + count * (latent_count*2 + 512*4096*2)
    mov eax,[latent_count]
    shl eax,1
    add eax,GT_TEXT_LEN * GT_TEXT_DIM * 2
    mov [gt_dat_stride],eax
    mov ecx,[gt_dat_count]
    imul rax,rcx
    add rax,64
    cmp rax,[gt_dat_size]
    jne .bad

    ; Separate AllocatePages for safetensors export buffer (48 MiB)
    mov qword [gt_out_ptr],-1
    xor ecx,ecx
    mov edx,2
    mov r8d,GT_OUT_BYTES / 4096
    lea r9,[gt_out_ptr]
    call [r12+0x28]
    test rax,rax
    jnz .bad

    ; Allocate WBIN + d_scratch buffer (1504 MiB, same as AUTO_BYTES)
    mov qword [wbin_ptr],-1
    xor ecx,ecx
    mov edx,2
    mov r8d,AUTO_BYTES / 4096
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

    ; Validate 68-byte WANASM01 header (any valid Wan2.1-1.3B INT8 WBIN)
    mov rsi,[wbin_ptr]
    lea rdi,[gt_wbin_expect]
    mov ecx,GT_WBIN_HEADER
    repe cmpsb
    jne .bad

    mov rdi,[wbin_ptr]
    add rdi,1420 * 1024 * 1024
    mov [d_scratch],rdi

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

    line 'TRAIN_INPUT_OK'
    xor eax,eax
    jmp .out
.close_dat_bad:
    mov rcx,[file]
    call [rcx+16]
.bad:
    line 'TRAIN_INPUT_ERROR'
    mov eax,1
.out:
    add rsp,40
    ret

; Upload WBIN weights starting at GT_WEIGHTS_BASE (0x20000000) in row-major
; N x K format (matching linear_sm61, gemm_w8a32_fwd_sm61, gemm_w8_bwd_sm61).
; Returns CF=0 and end VA in eax on success, CF=1 on corrupt WBIN bounds.
gt_upload_weights:
    push rbx
    push rbp
    push r13
    mov rbx,[wbin_ptr]
    add rbx,128
    mov ebp,GT_WEIGHTS_BASE
    lea r13,[d_weights]
.tensor:
    mov eax,[rbx]               ; tensor id
    cmp eax,3000
    jae .bad
    mov [r13+rax*4],ebp
    call gt_prepare_weight
    jc .bad
    lea rdx,[rbp+rcx]
    cmp rdx,[gt_arena_limit]
    ja .bad
    mov rdi,rbp
    mov rbp,rdx
    call gp104_ce_h2d
    add rbx,64
    mov rax,rbx
    sub rax,[wbin_ptr]
    cmp eax,GT_WBIN_TABLE
    jb .tensor
    mov rax,rbp
    clc
    jmp .out
.bad:
    stc
.out:
    pop r13
    pop rbp
    pop rbx
    ret

; RBX = WBIN descriptor. Return RSI and RCX for the exact VRAM layout.
; Replay must unpack again from WBIN, since d_scratch is transient.
gt_prepare_weight:
    sub rsp,64
    mov rdx,[rbx+8]             ; file offset (64-bit)
    mov rcx,[rbx+16]            ; byte size (64-bit)
    mov rax,rdx
    add rax,rcx
    jc .bad
    cmp rax,WAN_BYTES
    ja .bad
    mov rsi,[wbin_ptr]
    add rsi,rdx
    cmp dword [rbx+24],2        ; rank == 2?
    jne .ready
    mov r8d,[rbx+28]            ; N (rows)
    mov r9d,[rbx+32]            ; K (cols)
    test r8d,r8d
    jz .bad
    test r9d,r9d
    jz .bad
    cmp dword [rbx+4],3         ; kind == 3 (INT8 paneled)?
    je .int8
    cmp dword [rbx+4],2         ; kind == 2 (FP16 paneled [N/16, K, 16])?
    jne .ready                  ; kind == 0 (FP32) is already row-major [N, K]!
    test r8d,15
    jnz .bad
    mov rax,r8
    imul rax,r9
    shl rax,1                   ; N * K * 2 (FP16 input bytes)
    cmp rax,rcx
    ja .bad
    shl rax,1                   ; N * K * 4 (FP32 unpacked bytes)
    cmp rax,84 * 1024 * 1024
    ja .bad
    ; Unpack FP16 [N/16, K, 16] -> row-major FP32 [N, K] into [d_scratch]
    mov rdi,[d_scratch]
    mov edx,r8d                 ; remaining rows N
    mov r11d,r9d
    shl r11d,2                  ; row stride in bytes = K * 4
.fp16_panel:
    ; rsi points to [K, 16] halfs for 16 output rows; rdi points to row 0 of panel
    xor ecx,ecx                 ; kk = 0..K-1
.fp16_k:
    vcvtph2ps ymm0,[rsi]        ; 8 floats: rows 0..7
    vcvtph2ps ymm1,[rsi+16]     ; 8 floats: rows 8..15
    vmovups [rsp],ymm0
    vmovups [rsp+32],ymm1
    lea r10,[rdi+rcx*4]
    xor eax,eax
.fp16_scatter:
    mov r8d,[rsp+rax*4]
    mov [r10],r8d
    add r10,r11
    inc eax
    cmp eax,16
    jb .fp16_scatter
    add rsi,32
    inc ecx
    cmp ecx,r9d
    jb .fp16_k
    mov rax,r11
    shl rax,4                   ; 16 * K * 4 bytes
    add rdi,rax
    sub edx,16
    jnz .fp16_panel
    vzeroupper
    mov ecx,[rbx+28]
    imul ecx,r9d
    shl ecx,2
    mov rsi,[d_scratch]
    jmp .ready
.int8:
    test r8d,15
    jnz .bad
    cmp r9d,4
    jb .bad
    test r9d,3
    jnz .bad
    lea rax,[r9+4]
    imul rax,r8                 ; N * (K + 4) bytes
    cmp rax,rcx
    ja .bad
    cmp rax,84 * 1024 * 1024
    ja .bad
    mov rdi,[d_scratch]
.int8_loop:
    mov r10,rsi
    mov ecx,r9d
    shr ecx,2
.int8_word:
    mov eax,[r10]
    stosd
    add r10,64
    loop .int8_word
    add rsi,4
    dec r8d
    test r8d,15
    jnz .int8_loop
    mov rsi,r10
    sub rsi,60
    test r8d,r8d
    jnz .int8_loop
    mov ecx,[rbx+28]
    rep movsd                   ; append N FP32 scales right after N*K int8
    mov ecx,[rbx+28]
    lea eax,[r9+4]
    imul ecx,eax
    mov rsi,[d_scratch]
.ready:
    test ecx,ecx
    jz .bad
    add rsp,64
    clc
    ret
.bad:
    add rsp,64
    stc
    ret

; Zero ecx bytes of GPU VRAM starting at 64-bit VA rdi using first 8 MiB of [d_scratch].
gt_zero_vram:
    push rbx
    push rbp
    mov rbx,rdi
    mov ebp,ecx
    mov rdi,[d_scratch]
    mov ecx,0x800000 / 8
    cmp ebp,0x800000
    jae .clr
    lea ecx,[rbp+7]
    shr ecx,3
.clr:
    xor eax,eax
    rep stosq
.chunk:
    test ebp,ebp
    jz .done
    mov ecx,0x800000
    cmp ebp,ecx
    cmovb ecx,ebp
    push rcx
    mov rdi,rbx
    mov rsi,[d_scratch]
    call gp104_ce_h2d
    pop rcx
    add rbx,rcx
    sub ebp,ecx
    jmp .chunk
.done:
    pop rbp
    pop rbx
    ret

; Build and upload gather, scatter, FP32 RoPE trig, FP32 freq, ones, zeros.
gt_upload_tables:
    push rbx
    push rbp
    ; 1. ones (6*1536) and zeros (1536)
    mov rdi,[d_scratch]
    mov ecx,6 * GT_DIM
    mov eax,__float32__(1.0)
    rep stosd
    xor eax,eax
    mov ecx,GT_DIM
    rep stosd
    mov rdi,[gt_va_ones]
    mov rsi,[d_scratch]
    mov ecx,6 * GT_DIM * 4
    call gp104_ce_h2d
    mov rdi,[gt_va_zeros]
    mov rsi,[d_scratch]
    add rsi,6 * GT_DIM * 4
    mov ecx,GT_DIM * 4
    call gp104_ce_h2d

    ; 2. FP32 sinusoidal frequencies (128 floats from d_freq128)
    lea rsi,[d_freq128]
    mov rdi,[d_scratch]
    mov ecx,128
.freq:
    cvtsd2ss xmm0,[rsi]
    movss [rdi],xmm0
    add rsi,8
    add rdi,4
    loop .freq
    mov rdi,[gt_va_freq]
    mov rsi,[d_scratch]
    mov ecx,512
    call gp104_ce_h2d

    ; 3. gather (seq*256), scatter (seq*256), FP32 RoPE trig (seq*512)
    ; Layout in d_scratch: [0..seq*512) = trig, [seq*512..seq*768) = gather, [seq*768..seq*1024) = scatter
    mov eax,[seq]
    shl eax,9                   ; seq * 512
    mov r8d,eax
    mov eax,[seq]
    shl eax,8                   ; seq * 256
    mov r9d,eax
    mov rdi,[d_scratch]         ; trig ptr
    lea rbp,[rdi+r8]            ; gather ptr
    xor ebx,ebx                 ; patch index 0..seq-1
.patch:
    mov eax,ebx
    xor edx,edx
    div dword [grid_w]
    mov [d_pos+8],edx
    xor edx,edx
    div dword [grid_h]
    mov [d_pos+4],edx
    mov [d_pos],eax
    mov eax,ebx
    sub eax,[d_pos+8]
    lea eax,[rax*4]
    mov edx,[d_pos+8]
    lea eax,[rax+rdx*2]
    shl eax,2
    xor ecx,ecx
.channel:
    mov edx,[pixels_w]
    shl edx,2
    lea r10,[rbp+r9]            ; scatter entry base for this patch
    mov [r10+rcx*4],eax
    mov [r10+rcx*4+64],eax
    add dword [r10+rcx*4+64],4
    lea rsi,[rbp+rcx*8]
    lea rsi,[rsi+rcx*8]
    mov [rsi],eax
    add eax,4
    mov [rsi+4],eax
    lea eax,[rax+rdx-4]
    mov [rsi+8],eax
    mov [r10+rcx*4+128],eax
    add eax,4
    mov [rsi+12],eax
    mov [r10+rcx*4+192],eax
    sub eax,edx
    sub eax,4
    mov edx,[volume]
    lea eax,[rax+rdx*4]
    inc ecx
    cmp ecx,16
    jb .channel
    add rbp,256
%macro gt_rope_axis 2
    lea rsi,[d_freq%2]
    mov ecx,%2
%%pair:
    fild dword [d_pos+4*%1]
    fmul qword [rsi]
    fsincos
    fstp dword [rdi]
    fstp dword [rdi+4]
    add rdi,8
    add rsi,8
    loop %%pair
%endmacro
    gt_rope_axis 0,22
    gt_rope_axis 1,21
    gt_rope_axis 2,21
    inc ebx
    cmp ebx,[seq]
    jb .patch

    mov rdi,[gt_va_trig]
    mov rsi,[d_scratch]
    mov ecx,[seq]
    shl ecx,9
    call gp104_ce_h2d
    mov rdi,[gt_va_gather]
    mov rsi,[d_scratch]
    mov eax,[seq]
    shl eax,9
    add rsi,rax
    mov ecx,[seq]
    shl ecx,8
    call gp104_ce_h2d
    mov rdi,[gt_va_scatter]
    mov rsi,[d_scratch]
    mov eax,[seq]
    imul eax,768
    add rsi,rax
    mov ecx,[seq]
    shl ecx,8
    call gp104_ce_h2d
    pop rbp
    pop rbx
    ret

; Initialize 300 LoRA master adapters (Kaiming uniform A, zero B) & zero m, v.
gt_init_lora_gpu:
    push rbx
    push rbp
    mov eax,[gt_seed]
    test eax,eax
    jnz .seed_ok
    mov eax,1337
.seed_ok:
    mov [gt_rng_state],rax
    mov rbp,[gt_va_master]
    xor ebx,ebx                 ; layer 0..29
.layer:
    mov rdi,[d_scratch]
    call gt_init_layer_master   ; returns ecx = bytes for this layer
    push rcx
    mov rdi,rbp
    mov rsi,[d_scratch]
    call gp104_ce_h2d
    pop rcx
    add rbp,rcx
    inc ebx
    cmp ebx,GT_LAYERS
    jb .layer
    mov rdi,[gt_va_m]
    mov ecx,[gt_n_params]
    shl ecx,2
    call gt_zero_vram
    mov rdi,[gt_va_v]
    mov ecx,[gt_n_params]
    shl ecx,2
    call gt_zero_vram
    pop rbp
    pop rbx
    ret

; Encode text context for sample index eax (0..gt_dat_count-1) into gt_va_ctx.
gt_encode_context:
%ifdef GP104_LIVE
    cmp byte [live_mode],0
    je .dataset
    mov rsi,[prompt]
    mov rdi,[gt_va_txt_f32]
    mov ecx,GT_TEXT_LEN * GT_TEXT_DIM * 4
    call gp104_ce_h2d
    jmp .encode
.dataset:
%endif
    imul eax,[gt_dat_stride]
    mov rsi,[gt_dat_ptr]
    add rsi,64
    add rsi,rax
    mov eax,[latent_count]
    shl eax,1
    add rsi,rax                 ; points to sample txt_f16
    mov rdi,[gt_va_txt_f16]
    mov ecx,GT_TEXT_LEN * GT_TEXT_DIM * 2
    call gp104_ce_h2d
    gp_launch64 f16_to_f32, (GT_TEXT_LEN*GT_TEXT_DIM+255)/256, 1, 256, [gt_va_txt_f16], [gt_va_txt_f32], GT_TEXT_LEN*GT_TEXT_DIM
.encode:
    lea r13,[d_weights]
    mov r8d,[r13+2*4]
    mov r9d,[r13+3*4]
    gp_launch64 linear, GT_DIM, GT_TEXT_LEN, 32, [gt_va_txt_f32], r8, r9, [gt_va_txt_tmp], GT_TEXT_DIM, GT_DIM
    gp_launch64 silu_mul, GT_DIM/256, GT_TEXT_LEN, 256, [gt_va_txt_tmp], [gt_va_txt_tmp], 1
    mov r8d,[r13+4*4]
    mov r9d,[r13+5*4]
    gp_launch64 linear, GT_DIM, GT_TEXT_LEN, 32, [gt_va_txt_tmp], r8, r9, [gt_va_ctx], GT_DIM, GT_DIM
    ret

; Failure only. Compare all 15 globals or all 27 tensors of a layer, including
; INT8 row scales. Use the unused export buffer for D2H, never d_scratch.
; OFFSET is a byte offset within the unpacked tensor, not the WBIN file.
gt_verify_layer_weights:
    imul eax,[gt_arg_layer],64
    add eax,1000
    mov edx,27
    jmp gt_verify_weights
gt_verify_global_weights:
    xor eax,eax
    mov edx,15
gt_verify_weights:
    push rbx
    push rbp
    push r13
    push rax                    ; first tensor ID
    push rdx                    ; number of tensors
    mov rbx,[wbin_ptr]
    add rbx,128
    mov ecx,edx
    mov r13d,1
    shl r13d,cl
    dec r13d                    ; one bit per outstanding ID
.tensor:
    mov eax,[rbx]
    sub eax,[rsp+8]
    cmp eax,[rsp]
    jae .next
    btr r13d,eax
    jnc .invalid
    call gt_prepare_weight
    jc .invalid
    xor ebp,ebp
.chunk:
    mov eax,GP_CHUNK
    cmp ecx,eax
    cmovb eax,ecx
    sub ecx,eax
    push rcx
    push rsi
    push rax
    mov ecx,eax
    lea rsi,[d_weights]
    mov eax,[rbx]
    mov esi,[rsi+rax*4]
    add rsi,rbp
    mov rdi,[gt_out_ptr]
    call gp104_ce_d2h
    pop rcx
    pop rsi
    mov rdi,[gt_out_ptr]
    repe cmpsb
    pop rcx
    jne .mismatch
    add ebp,GP_CHUNK
    test ecx,ecx
    jnz .chunk
.next:
    add rbx,64
    mov rax,rbx
    sub rax,[wbin_ptr]
    cmp eax,GT_WBIN_TABLE
    jb .tensor
    test r13d,r13d
    jnz .invalid
    cmp dword [rsp+8],0
    jne .layer_match
    line 'GLOBAL_WEIGHT_MATCH'
    jmp .done
.layer_match:
    line 'WEIGHT_MATCH'
    jmp .done
.mismatch:
    movzx eax,byte [rsi-1]
    push rax
    movzx eax,byte [rdi-1]
    push rax
    sub rdi,[gt_out_ptr]
    lea rbp,[rbp+rdi-1]
    cmp dword [rbx],15
    jae .layer_mismatch
    say 'GLOBAL_WEIGHT_MISMATCH'
    jmp .details
.layer_mismatch:
    say 'WEIGHT_MISMATCH WEIGHT_CORRUPT_LAYER='
    mov eax,[gt_arg_layer]
    call decimal
.details:
    say ' TENSOR='
    mov eax,[rbx]
    call decimal
    say ' OFFSET='
    mov eax,ebp
    call decimal
    say ' VRAM_HEX='
    pop rax
    call hex2
    say ' RAM_HEX='
    pop rax
    call hex2
    call newline
    jmp .done
.invalid:
    cmp dword [rsp+8],0
    jne .layer_invalid
    line 'GLOBAL_WEIGHT_CHECK_INVALID'
    jmp .done
.layer_invalid:
    line 'WEIGHT_CHECK_INVALID'
.done:
    add rsp,16
    pop r13
    pop rbp
    pop rbx
    ret

; Failure replay only. Read one CE chunk at a time (the FFN can exceed
; d_scratch). RSI = VA, ECX = FP32 count. On CF, EDX = index, EAX = bits.
gt_b0_scan:
    push rbx
    push rbp
    push r13
    mov rbx,rsi
    mov ebp,ecx
    xor r13d,r13d
.chunk:
    mov ecx,GP_CHUNK/4
    cmp ebp,ecx
    cmovb ecx,ebp
    sub ebp,ecx
    push rcx
    lea rsi,[rbx+r13*4]
    mov rdi,[d_scratch]
    shl ecx,2
    call gp104_ce_d2h
    pop rcx
    mov rsi,[d_scratch]
.scan:
    lodsd
    mov edx,eax
    and edx,0x7f800000
    cmp edx,0x7f800000
    je .bad
    inc r13d
    dec ecx
    jnz .scan
    test ebp,ebp
    jnz .chunk
    jmp .done                   ; TEST cleared CF
.bad:
    mov edx,r13d
    stc
.done:
    pop r13
    pop rbp
    pop rbx
    ret

; Check live outputs before reuse. No extra submissions or readbacks
; during a normal forward/backward pass. Module order is self Q/K/V/O,
; cross Q/K/V/O, FFN in/out. Abort unwinds via dispatch_rsp.
%macro gt_b0_check 4-5
    cmp byte [gt_b0_trace],0
    je %%done
    mov rsi,%2
    mov eax,%3
    mov ecx,%4
    imul ecx,eax
    call gt_b0_scan
    jnc %%done
    push rax
    push rdx
    say 'B0_STAGE='
    line %1
%if %0 = 5
    say 'B0_MODULE='
    mov rax,rbx
    sub rax,rbp
    xor edx,edx
    mov ecx,GT_ENT_SIZE
    div ecx
    call decimal
    call newline
%endif
    jmp gt_b0_bad_value
%%done:
%endmacro

gt_b0_bad_value:
    say 'B0_INDEX='
    pop rax
    call decimal
    call newline
    say 'B0_HEX='
    pop rax
    call hex8
    call newline
    jmp gp104_train_run.report_invalid

; LoRA forward: dst = W8A32(src) + scale * (src @ A^T) @ B^T
; Inputs: rbx = adapter entry ptr (gt_adapters + idx*48),
;         [gt_arg_src], [gt_arg_dst], [gt_arg_m]
gt_lora_fwd:
    mov r8d,[rbx+0]             ; w_idx
    mov r9d,[rbx+4]             ; in_dim
    mov r10d,[rbx+8]            ; out_dim
    lea r13,[d_weights]
    mov eax,[r13+r8*4]
    mov [gt_tmp_w],rax
    mov ecx,r9d
    imul rcx,r10
    add rax,rcx
    mov [gt_tmp_sw],rax
    mov eax,[r13+r8*4+4]
    mov [gt_tmp_b],rax

    mov eax,r10d
    shr eax,6                   ; out_dim / 64
    mov [gt_tmp_gx],eax
    mov eax,[gt_arg_m]
    add eax,63
    shr eax,6                   ; (m + 63) / 64
    mov [gt_tmp_gy],eax
    gp_launch64 gemm_w8a32_fwd, [gt_tmp_gx], [gt_tmp_gy], 256, [gt_arg_src], [gt_tmp_w], [gt_tmp_sw], [gt_tmp_b], [gt_arg_dst], [gt_arg_m], [rbx+8], [rbx+4]
    gt_b0_check 'gemm_w8a32_fwd', [gt_arg_dst], [gt_arg_m], [rbx+8], module

    mov eax,[gt_rank]
    add eax,15
    shr eax,4
    mov [gt_tmp_gx],eax
    mov eax,[gt_arg_m]
    add eax,15
    shr eax,4
    mov [gt_tmp_gy],eax
    gp_launch64 gemm_fp32_nt, [gt_tmp_gx], [gt_tmp_gy], 256, [gt_arg_src], [rbx+16], [gt_va_low], [gt_arg_m], [gt_rank], [rbx+4], __float32__(1.0), 0
    gt_b0_check 'gemm_fp32_nt_A', [gt_va_low], [gt_arg_m], [gt_rank], module

    mov eax,[rbx+8]
    add eax,15
    shr eax,4
    mov [gt_tmp_gx],eax
    gp_launch64 gemm_fp32_nt, [gt_tmp_gx], [gt_tmp_gy], 256, [gt_va_low], [rbx+24], [gt_arg_dst], [gt_arg_m], [rbx+8], [gt_rank], [gt_scale_f], __float32__(1.0)
    gt_b0_check 'gemm_fp32_nt_B', [gt_arg_dst], [gt_arg_m], [rbx+8], module
    ret

; LoRA backward: computes dB, dA, and optionally dX (when [gt_arg_dx] != 0).
; Inputs: rbx = adapter entry ptr, [gt_arg_src], [gt_arg_dy], [gt_arg_dx], [gt_arg_m], [gt_arg_accum]
gt_lora_bwd:
    ; 1. low = src @ A^T  [m, r]
    mov eax,[gt_rank]
    add eax,15
    shr eax,4
    mov [gt_tmp_gx],eax
    mov eax,[gt_arg_m]
    add eax,15
    shr eax,4
    mov [gt_tmp_gy],eax
    gp_launch64 gemm_fp32_nt, [gt_tmp_gx], [gt_tmp_gy], 256, [gt_arg_src], [rbx+16], [gt_va_low], [gt_arg_m], [gt_rank], [rbx+4], __float32__(1.0), 0

    ; 2. dB = scale * dY^T @ low  [out_dim, r]
    mov eax,[rbx+8]
    add eax,15
    shr eax,4
    mov [gt_tmp_gy],eax
    gp_launch64 gemm_fp32_tn, [gt_tmp_gx], [gt_tmp_gy], 256, [gt_arg_dy], [gt_va_low], [rbx+40], [rbx+8], [gt_rank], [gt_arg_m], [gt_scale_f], 0

    ; 3. low_g = scale * dY @ B  [m, r]
    mov eax,[gt_arg_m]
    add eax,15
    shr eax,4
    mov [gt_tmp_gy],eax
    gp_launch64 gemm_fp32_nn, [gt_tmp_gx], [gt_tmp_gy], 256, [gt_arg_dy], [rbx+24], [gt_va_low_g], [gt_arg_m], [gt_rank], [rbx+8], [gt_scale_f], 0

    ; 4. dA = low_g^T @ src  [r, in_dim]
    mov eax,[rbx+4]
    add eax,15
    shr eax,4
    mov [gt_tmp_gx],eax
    mov eax,[gt_rank]
    add eax,15
    shr eax,4
    mov [gt_tmp_gy],eax
    gp_launch64 gemm_fp32_tn, [gt_tmp_gx], [gt_tmp_gy], 256, [gt_va_low_g], [gt_arg_src], [rbx+32], [gt_rank], [rbx+4], [gt_arg_m], __float32__(1.0), 0

    ; 5. Optional dX = dY @ W8 + low_g @ A (with accum flag)
    cmp qword [gt_arg_dx],0
    je .done
    mov r8d,[rbx+0]             ; w_idx
    mov r9d,[rbx+4]             ; in_dim
    mov r10d,[rbx+8]            ; out_dim
    lea r13,[d_weights]
    mov eax,[r13+r8*4]
    mov [gt_tmp_w],rax
    mov ecx,r9d
    imul rcx,r10
    add rax,rcx
    mov [gt_tmp_sw],rax

    mov eax,r9d
    shr eax,6                   ; in_dim / 64
    mov [gt_tmp_gx],eax
    mov eax,[gt_arg_m]
    add eax,63
    shr eax,6
    mov [gt_tmp_gy],eax
    gp_launch64 gemm_w8_bwd, [gt_tmp_gx], [gt_tmp_gy], 256, [gt_arg_dy], [gt_tmp_w], [gt_tmp_sw], [gt_arg_dx], [gt_arg_m], [rbx+8], [rbx+4], [gt_arg_accum]

    mov eax,[rbx+4]
    add eax,15
    shr eax,4
    mov [gt_tmp_gx],eax
    mov eax,[gt_arg_m]
    add eax,15
    shr eax,4
    mov [gt_tmp_gy],eax
    gp_launch64 gemm_fp32_nn, [gt_tmp_gx], [gt_tmp_gy], 256, [gt_va_low_g], [rbx+16], [gt_arg_dx], [gt_arg_m], [rbx+4], [gt_rank], __float32__(1.0), __float32__(1.0)
.done:
    ret

%macro gt_call_lora_fwd 4
    mov rax,%1
    mov [gt_arg_src],rax
    mov rax,%2
    mov [gt_arg_dst],rax
    mov eax,%4
    mov [gt_arg_m],eax
    lea rbx,[rbp + (%3) * GT_ENT_SIZE]
    call gt_lora_fwd
%endmacro

%macro gt_call_lora_bwd 6
    mov rax,%1
    mov [gt_arg_src],rax
    mov rax,%2
    mov [gt_arg_dy],rax
    mov rax,%3
    mov [gt_arg_dx],rax
    mov eax,%5
    mov [gt_arg_m],eax
    mov dword [gt_arg_accum],%6
    lea rbx,[rbp + (%4) * GT_ENT_SIZE]
    call gt_lora_bwd
%endmacro

; Forward pass for layer [gt_arg_layer]: [gt_arg_x_in] -> [gt_arg_x_out].
gt_block_forward:
    push rbx
    push rbp
    push r13
    mov eax,[gt_arg_layer]
    imul eax,GT_MODS_PER_L * GT_ENT_SIZE
    lea rbp,[gt_adapters]
    add rbp,rax                 ; rbp = layer's 10 adapter entries
    mov eax,[gt_arg_layer]
    shl eax,6                   ; layer * 64
    add eax,1000
    lea r13,[d_weights]
    lea r13,[r13+rax*4]         ; r13 = &d_weights[1000 + layer*64]

    ; mod = proj + W[base]
    mov r10d,[r13+0]
    gp_launch64 gate_add, 6*GT_DIM/256, 1, 256, [gt_va_proj], r10, [gt_va_ones], [gt_va_mod]
    gt_b0_check 'mod', [gt_va_mod], 6, GT_DIM

    ; Self-attention
    mov r8,[gt_va_mod]
    add r8,GT_DIM * 4
    gp_launch64 rmsnorm_mod, [seq], 1, 256, [gt_arg_x_in], [gt_va_normed0], r8, [gt_va_mod], 0, 1
    gt_b0_check 'normed0', [gt_va_normed0], [seq], GT_DIM
    gt_call_lora_fwd [gt_va_normed0], [gt_va_q_raw], 0, [seq]
    gt_call_lora_fwd [gt_va_normed0], [gt_va_k_raw], 1, [seq]
    gt_call_lora_fwd [gt_va_normed0], [gt_va_v_act], 2, [seq]
    ; r13 was clobbered by gt_lora_fwd; restore r13
    mov eax,[gt_arg_layer]
    shl eax,6
    add eax,1000
    lea r13,[d_weights]
    lea r13,[r13+rax*4]
    mov r10d,[r13+9*4]
    gp_launch64 rmsnorm_mod, [seq], 1, 256, [gt_va_q_raw], [gt_va_q], r10, [gt_va_zeros], 1, 0
    gt_b0_check 'q_norm', [gt_va_q], [seq], GT_DIM
    mov r10d,[r13+10*4]
    gp_launch64 rmsnorm_mod, [seq], 1, 256, [gt_va_k_raw], [gt_va_k], r10, [gt_va_zeros], 1, 0
    gt_b0_check 'k_norm', [gt_va_k], [seq], GT_DIM
    gp_launch64 rope_3d, GT_HEADS, [seq], 64, [gt_va_q], [gt_va_q], [gt_va_trig]
    gt_b0_check 'q_rope', [gt_va_q], [seq], GT_DIM
    gp_launch64 rope_3d, GT_HEADS, [seq], 64, [gt_va_k], [gt_va_k], [gt_va_trig]
    gt_b0_check 'k_rope', [gt_va_k], [seq], GT_DIM
    gp_launch_3d64 flash_attn_fwd_lse, [gt_gq], GT_HEADS, 1, 32, 4, 1, [gt_va_q], [gt_va_k], [gt_va_v_act], [gt_va_attn_o], [gt_va_lse0], [seq], [seq], GT_HEADS
    gt_b0_check 'self_attn', [gt_va_attn_o], [seq], GT_DIM
    gt_b0_check 'self_lse', [gt_va_lse0], [seq], GT_HEADS
    gt_call_lora_fwd [gt_va_attn_o], [gt_va_d_tmp], 3, [seq]
    mov r8,[gt_va_mod]
    add r8,2 * GT_DIM * 4
    gp_launch64 gate_add, GT_DIM/256, [seq], 256, [gt_va_d_tmp], [gt_arg_x_in], r8, [gt_va_mid0]
    gt_b0_check 'mid0', [gt_va_mid0], [seq], GT_DIM

    ; Cross-attention (live K/V recompute, zero KV cache)
    mov eax,[gt_arg_layer]
    shl eax,6
    add eax,1000
    lea r13,[d_weights]
    lea r13,[r13+rax*4]
    mov r10d,[r13+11*4]
    mov r11d,[r13+12*4]
    gp_launch64 rmsnorm_mod, [seq], 1, 256, [gt_va_mid0], [gt_va_normed1], r10, r11, 0, 0
    gt_b0_check 'normed1', [gt_va_normed1], [seq], GT_DIM
    gt_call_lora_fwd [gt_va_normed1], [gt_va_cq_raw], 4, [seq]
    gt_call_lora_fwd [gt_va_ctx],     [gt_va_ck_raw], 5, GT_TEXT_LEN
    gt_call_lora_fwd [gt_va_ctx],     [gt_va_cv],     6, GT_TEXT_LEN
    mov eax,[gt_arg_layer]
    shl eax,6
    add eax,1000
    lea r13,[d_weights]
    lea r13,[r13+rax*4]
    mov r10d,[r13+21*4]
    gp_launch64 rmsnorm_mod, [seq], 1, 256, [gt_va_cq_raw], [gt_va_cq], r10, [gt_va_zeros], 1, 0
    gt_b0_check 'cross_q_norm', [gt_va_cq], [seq], GT_DIM
    mov r10d,[r13+22*4]
    gp_launch64 rmsnorm_mod, GT_TEXT_LEN, 1, 256, [gt_va_ck_raw], [gt_va_ck], r10, [gt_va_zeros], 1, 0
    gt_b0_check 'cross_k_norm', [gt_va_ck], GT_TEXT_LEN, GT_DIM
    gp_launch_3d64 flash_attn_fwd_lse, [gt_gq], GT_HEADS, 1, 32, 4, 1, [gt_va_cq], [gt_va_ck], [gt_va_cv], [gt_va_c_o], [gt_va_lse1], [seq], GT_TEXT_LEN, GT_HEADS
    gt_b0_check 'cross_attn', [gt_va_c_o], [seq], GT_DIM
    gt_b0_check 'cross_lse', [gt_va_lse1], [seq], GT_HEADS
    gt_call_lora_fwd [gt_va_c_o], [gt_va_d_tmp], 7, [seq]
    gp_launch64 gate_add, GT_DIM/256, [seq], 256, [gt_va_d_tmp], [gt_va_mid0], [gt_va_ones], [gt_va_mid1]
    gt_b0_check 'mid1', [gt_va_mid1], [seq], GT_DIM

    ; FFN
    mov r8,[gt_va_mod]
    add r8,4 * GT_DIM * 4
    mov r9,[gt_va_mod]
    add r9,3 * GT_DIM * 4
    gp_launch64 rmsnorm_mod, [seq], 1, 256, [gt_va_mid1], [gt_va_normed2], r8, r9, 0, 1
    gt_b0_check 'normed2', [gt_va_normed2], [seq], GT_DIM
    gt_call_lora_fwd [gt_va_normed2], [gt_va_ffn_pre], 8, [seq]
    gp_launch64 silu_mul, GT_HIDDEN/256, [seq], 256, [gt_va_ffn_pre], [gt_va_ffn_act], 1
    gt_b0_check 'gelu', [gt_va_ffn_act], [seq], GT_HIDDEN
    gt_call_lora_fwd [gt_va_ffn_act], [gt_va_d_tmp], 9, [seq]
    mov r8,[gt_va_mod]
    add r8,5 * GT_DIM * 4
    gp_launch64 gate_add, GT_DIM/256, [seq], 256, [gt_va_d_tmp], [gt_va_mid1], r8, [gt_arg_x_out]
    gt_b0_check 'x_out', [gt_arg_x_out], [seq], GT_DIM

    pop r13
    pop rbp
    pop rbx
    ret

; Backward pass for layer [gt_arg_layer] with [gt_arg_x_in] and [gt_arg_need_dx].
gt_block_backward:
    push rbx
    push rbp
    push r13
    ; Rematerialize block activations (dummy output to d_normed)
    mov rax,[gt_va_d_normed]
    mov [gt_arg_x_out],rax
    call gt_block_forward

    mov eax,[gt_arg_layer]
    imul eax,GT_MODS_PER_L * GT_ENT_SIZE
    lea rbp,[gt_adapters]
    add rbp,rax

    ; FFN backward
    mov r8,[gt_va_mod]
    add r8,5 * GT_DIM * 4
    gp_launch64 gate_bwd, GT_DIM/256, [seq], 256, [gt_va_d_x], r8, [gt_va_d_tmp]
    gt_call_lora_bwd [gt_va_ffn_act], [gt_va_d_tmp], [gt_va_d_ffn], 9, [seq], 0
    gp_launch64 gelu_tanh_bwd, GT_HIDDEN/256, [seq], 256, [gt_va_ffn_pre], [gt_va_d_ffn], [gt_va_d_ffn]
    gt_call_lora_bwd [gt_va_normed2], [gt_va_d_ffn], [gt_va_d_normed], 8, [seq], 0
    mov r8,[gt_va_mod]
    add r8,4 * GT_DIM * 4
    gp_launch64 layernorm_adaln_bwd, [seq], 1, 256, [gt_va_mid1], [gt_va_d_normed], r8, [gt_va_d_x], [gt_va_d_x], 1, 1

    ; Cross-attention backward
    gt_call_lora_bwd [gt_va_c_o], [gt_va_d_x], [gt_va_d_o], 7, [seq], 0
    gp_launch_3d64 flash_delta, [gt_gq], GT_HEADS, 1, 32, 4, 1, [gt_va_c_o], [gt_va_d_o], [gt_va_delta], [seq], GT_HEADS
    gp_launch_3d64 flash_dq,    [gt_gq], GT_HEADS, 1, 32, 4, 1, [gt_va_cq], [gt_va_ck], [gt_va_cv], [gt_va_d_o], [gt_va_lse1], [gt_va_delta], [gt_va_d_q], [seq], GT_TEXT_LEN, GT_HEADS
    gp_launch_3d64 flash_dkv,   [gt_gk_c], GT_HEADS, 1, 32, 4, 1, [gt_va_cq], [gt_va_ck], [gt_va_cv], [gt_va_d_o], [gt_va_lse1], [gt_va_delta], [gt_va_d_k], [gt_va_d_v], [seq], GT_TEXT_LEN, GT_HEADS
    mov eax,[gt_arg_layer]
    shl eax,6
    add eax,1000
    lea r13,[d_weights]
    lea r13,[r13+rax*4]
    mov r10d,[r13+21*4]
    gp_launch64 rmsnorm_bwd, [seq], 1, 256, [gt_va_cq_raw], [gt_va_d_q], r10, [gt_va_d_q]
    mov r10d,[r13+22*4]
    gp_launch64 rmsnorm_bwd, GT_TEXT_LEN, 1, 256, [gt_va_ck_raw], [gt_va_d_k], r10, [gt_va_d_k]
    gt_call_lora_bwd [gt_va_normed1], [gt_va_d_q], [gt_va_d_normed], 4, [seq], 0
    gt_call_lora_bwd [gt_va_ctx],     [gt_va_d_k], 0,                5, GT_TEXT_LEN, 0
    gt_call_lora_bwd [gt_va_ctx],     [gt_va_d_v], 0,                6, GT_TEXT_LEN, 0
    mov eax,[gt_arg_layer]
    shl eax,6
    add eax,1000
    lea r13,[d_weights]
    lea r13,[r13+rax*4]
    mov r10d,[r13+11*4]
    gp_launch64 layernorm_adaln_bwd, [seq], 1, 256, [gt_va_mid0], [gt_va_d_normed], r10, [gt_va_d_x], [gt_va_d_x], 0, 1

    ; Self-attention backward
    mov r8,[gt_va_mod]
    add r8,2 * GT_DIM * 4
    gp_launch64 gate_bwd, GT_DIM/256, [seq], 256, [gt_va_d_x], r8, [gt_va_d_tmp]
    gt_call_lora_bwd [gt_va_attn_o], [gt_va_d_tmp], [gt_va_d_o], 3, [seq], 0
    gp_launch_3d64 flash_delta, [gt_gq], GT_HEADS, 1, 32, 4, 1, [gt_va_attn_o], [gt_va_d_o], [gt_va_delta], [seq], GT_HEADS
    gp_launch_3d64 flash_dq,    [gt_gq], GT_HEADS, 1, 32, 4, 1, [gt_va_q], [gt_va_k], [gt_va_v_act], [gt_va_d_o], [gt_va_lse0], [gt_va_delta], [gt_va_d_q], [seq], [seq], GT_HEADS
    gp_launch_3d64 flash_dkv,   [gt_gq], GT_HEADS, 1, 32, 4, 1, [gt_va_q], [gt_va_k], [gt_va_v_act], [gt_va_d_o], [gt_va_lse0], [gt_va_delta], [gt_va_d_k], [gt_va_d_v], [seq], [seq], GT_HEADS
    gp_launch64 rope_3d_bwd, GT_HEADS, [seq], 64, [gt_va_d_q], [gt_va_d_q], [gt_va_trig]
    gp_launch64 rope_3d_bwd, GT_HEADS, [seq], 64, [gt_va_d_k], [gt_va_d_k], [gt_va_trig]
    mov eax,[gt_arg_layer]
    shl eax,6
    add eax,1000
    lea r13,[d_weights]
    lea r13,[r13+rax*4]
    mov r10d,[r13+9*4]
    gp_launch64 rmsnorm_bwd, [seq], 1, 256, [gt_va_q_raw], [gt_va_d_q], r10, [gt_va_d_q]
    mov r10d,[r13+10*4]
    gp_launch64 rmsnorm_bwd, [seq], 1, 256, [gt_va_k_raw], [gt_va_d_k], r10, [gt_va_d_k]
    gt_call_lora_bwd [gt_va_normed0], [gt_va_d_q], [gt_va_d_normed], 0, [seq], 0
    gt_call_lora_bwd [gt_va_normed0], [gt_va_d_k], [gt_va_d_normed], 1, [seq], 1
    gt_call_lora_bwd [gt_va_normed0], [gt_va_d_v], [gt_va_d_normed], 2, [seq], 1
    cmp dword [gt_arg_need_dx],0
    je .done
    mov r8,[gt_va_mod]
    add r8,GT_DIM * 4
    gp_launch64 layernorm_adaln_bwd, [seq], 1, 256, [gt_arg_x_in], [gt_va_d_normed], r8, [gt_va_d_x], [gt_va_d_x], 1, 1
.done:
    pop r13
    pop rbp
    pop rbx
    ret

; GPU session calls run under the dispatch owner's stack/error boundary.
; Inputs are the validated loader globals and the active GP104 channel.
gt_session_init:
    mov byte [gt_target_live],0
    mov byte [gt_b0_trace],0
    call gp104_therm_guard
    jc gp104_abort_run
    lea rsi,[vec_qmd]
    lea rdi,[qmd]
    mov ecx,768 / 4
    rep movsd
    mov dword [gt_step_idx],0
    movsd xmm0,[gt_one_d]
    movsd [gt_b1_pow],xmm0
    movsd [gt_b2_pow],xmm0

    mov rax,GT_ARENA_LIMIT
    cmp rax,[gp_va_limit]
    jbe .lim_set
    mov rax,[gp_va_limit]
.lim_set:
    mov [gt_arena_limit],rax

    call ticks
    mov [gt_step_t0],rax
    call gt_upload_weights
    jnc .weights_ok
    line 'TRAIN_WEIGHTS_ERROR'
    jmp gp104_abort_run
.weights_ok:
    push rax
    say 'TRAIN_WEIGHTS_MS='
    call ticks
    sub rax,[gt_step_t0]
    xor edx,edx
    div qword [tsc_ms]
    call decimal
    call newline
    pop rax
    call gt_init_arena
    jnc .arena_ok
    line 'TRAIN_ARENA_OVERFLOW'
    jmp gp104_abort_run
.arena_ok:
    say 'TRAIN_ARENA_BASE='
    mov rax,[gt_arena_base]
    call hex16
    call newline
    say 'TRAIN_ARENA_END='
    mov rax,[gt_arena_end]
    call hex16
    call newline
    line 'TRAIN_WEIGHTS_OK'

    call gt_upload_tables
    call gt_init_lora_gpu
    line 'TRAIN_INIT_OK'

    ; If fixed_t_e6 != 0, generate a single deterministic eps probe once (matches run_sm61_train_remote.py)
    cmp dword [gt_fixed_t_e6],0
    je .ctx_init
    mov eax,[gt_seed]
    add rax,999
    mov [gt_rng_state],rax
    mov rdi,[d_scratch]
    mov ecx,[latent_count]
    call gt_fill_normal
    mov rdi,[gt_va_eps]
    mov rsi,[d_scratch]
    mov ecx,[latent_count]
    shl ecx,2
    call gp104_ce_h2d
.ctx_init:
    ; Reset step RNG to seed + 999 for random-t runs
    mov eax,[gt_seed]
    add rax,999
    mov [gt_rng_state],rax

    ; A newly opened session can preview or accept a live target immediately.
    xor eax,eax
    call gt_encode_context
    call gp104_sync
    call ticks
    mov [gt_total_t0],rax
    line 'TRAIN_START'

    ret

; RSI -> latent_count FP32 cells. Keep this target and current context
; across steps until the caller clears gt_target_live or starts a session.
gt_set_target_latent_f32:
    mov rdi,[gt_va_x0]
    mov ecx,[latent_count]
    shl ecx,2
    call gp104_ce_h2d
    mov byte [gt_target_live],1
    ret

; EAX = time embedding input bits, EDX = save training checkpoints.
gt_velocity:
    mov [gt_forward_time],eax
    mov [gt_checkpoint],edx
    ; Patchify + patch_embed + time_embed
    call gp104_train_run.patch_embed
    gp_launch64 time_embed, 1, 1, 128, [gt_va_freq], [gt_va_t_tmp], [gt_forward_time]
    mov r8d,[r13+6*4]
    mov r9d,[r13+7*4]
    gp_launch64 linear, GT_DIM, 1, 32, [gt_va_t_tmp], r8, r9, [gt_va_q], 256, GT_DIM
    gp_launch64 silu_mul, GT_DIM/256, 1, 256, [gt_va_q], [gt_va_q], 0
    mov r8d,[r13+8*4]
    mov r9d,[r13+9*4]
    gp_launch64 linear, GT_DIM, 1, 32, [gt_va_q], r8, r9, [gt_va_embed], GT_DIM, GT_DIM
    gp_launch64 silu_mul, GT_DIM/256, 1, 256, [gt_va_embed], [gt_va_q], 0
    mov r8d,[r13+10*4]
    mov r9d,[r13+11*4]
    gp_launch64 linear, 6*GT_DIM, 1, 32, [gt_va_q], r8, r9, [gt_va_proj], GT_DIM, 6*GT_DIM

    ; Forward 30 layers, saving FP16 block input checkpoints
    xor ebx,ebx
.fwd_l:
    cmp dword [gt_checkpoint],0
    je .block
    mov eax,[gt_seq_d]
    imul rax,rbx
    shl rax,1
    add rax,[gt_va_ckpt]
    mov r8,rax
    mov eax,[gt_seq_d]
    add eax,255
    shr eax,8
    mov [gt_tmp_gx],eax
    gp_launch64 f32_to_f16, [gt_tmp_gx], 1, 256, [gt_va_x], r8, [gt_seq_d]
.block:
    mov [gt_arg_layer],ebx
    mov rax,[gt_va_x]
    mov [gt_arg_x_in],rax
    mov [gt_arg_x_out],rax
    call gt_block_forward
    inc ebx
    cmp ebx,GT_LAYERS
    jb .fwd_l

    ; Head forward
    lea r13,[d_weights]
    mov r10d,[r13+12*4]
    gp_launch64 gate_add, GT_DIM/256, 1, 256, [gt_va_embed], r10, [gt_va_ones], [gt_va_head_mod]
    lea r8,[r10+GT_DIM*4]
    mov r9,[gt_va_head_mod]
    add r9,GT_DIM * 4
    gp_launch64 gate_add, GT_DIM/256, 1, 256, [gt_va_embed], r8, [gt_va_ones], r9
    gp_launch64 rmsnorm_mod, [seq], 1, 256, [gt_va_x], [gt_va_normed0], r9, [gt_va_head_mod], 0, 1
    mov r10d,[r13+13*4]
    mov r11d,[r13+14*4]
    gp_launch64 linear, 64, [seq], 32, [gt_va_normed0], r10, r11, [gt_va_patches], GT_DIM, 64
    gp_launch64 patchify, [seq], 1, 64, [gt_va_patches], [gt_va_vel], [gt_va_scatter], 1

    call gp104_sync
    ret

; Four resident W8A32 + LoRA evaluations. d_vel is dead outside backward.
; The last result stays above the 54 MiB unpack workspace in AUTO_BYTES.
gt_preview_4step:
    call ticks
    mov [gt_preview_t0],rax
    mov eax,[gt_preview_seed]
    test eax,eax
    jnz .seeded
    mov eax,1337
.seeded:
    mov [gt_preview_rng],rax
    mov dword [gt_preview_idx],0
    mov rax,[d_scratch]
    add rax,64*1024*1024
    mov [gt_preview_ptr],rax
    mov rdi,[gt_va_xt]
    call .noise
.step:
    call gp104_therm_guard
    jc gp104_abort_run
    lea rsi,[d_times]
    mov eax,[gt_preview_idx]
    mov eax,[rsi+rax*4]
    xor edx,edx
    call gt_velocity
    cmp dword [gt_preview_idx],3
    je .update
    mov rdi,[gt_va_d_vel]
    call .noise
.update:
    imul eax,[gt_preview_idx],12
    lea rbx,[d_euler]
    add rbx,rax
    gp_launch64 euler_step, [seq], 1, 64, [gt_va_xt], [gt_va_vel], [gt_va_d_vel], [gt_va_xt], [rbx], [rbx+4], [rbx+8]
    inc dword [gt_preview_idx]
    cmp dword [gt_preview_idx],4
    jb .step
    call gp104_sync
    call gp104_therm_guard
    jc gp104_abort_run
    mov rdi,[gt_preview_ptr]
    mov rsi,[gt_va_xt]
    mov ecx,[latent_count]
    shl ecx,2
    call gp104_ce_d2h
    mov rsi,[gt_preview_ptr]
    mov ecx,[latent_count]
.check:
    lodsd
    and eax,0x7f800000
    cmp eax,0x7f800000
    je .invalid
    loop .check
    mov rsi,[gt_preview_ptr]
    mov ecx,[latent_count]
    shl ecx,2
    call crc32_bytes
    mov [gt_preview_crc],eax
    say 'PREVIEW_STEP='
    mov eax,[gt_step_idx]
    call decimal
    say ' PREVIEW_MS='
    call ticks
    sub rax,[gt_preview_t0]
    xor edx,edx
    div qword [tsc_ms]
    call decimal
    say ' PREVIEW_CRC32='
    mov eax,[gt_preview_crc]
    call hex8
    call newline
    mov rax,[gt_preview_ptr]
    ret
.invalid:
    line 'PREVIEW_NONFINITE'
    jmp gp104_abort_run
.noise:
    push rdi
    mov rdi,[d_scratch]
    mov ecx,[latent_count]
    lea rsi,[gt_preview_rng]
    call gt_fill_normal_state
    pop rdi
    mov rsi,[d_scratch]
    mov ecx,[latent_count]
    shl ecx,2
    jmp gp104_ce_h2d

gt_train_one_step:
    call gp104_therm_guard
    jc gp104_abort_run
    call ticks
    mov [gt_step_t0],rax
    cmp byte [gt_target_live],0
    jne .pick_t
    mov eax,[gt_step_idx]
    xor edx,edx
    div dword [gt_dat_count]    ; edx = sample index
    push rdx
    cmp dword [gt_dat_count],1
    je .ctx_ready
    cmp dword [gt_step_idx],0
    je .ctx_ready
    mov eax,edx
    call gt_encode_context
.ctx_ready:
    pop rdx
    ; Upload x0_f16 for sample edx -> convert to FP32 x0
    mov eax,edx
    imul eax,[gt_dat_stride]
    mov rsi,[gt_dat_ptr]
    add rsi,64
    add rsi,rax
    mov rdi,[gt_va_x0_f16]
    mov ecx,[latent_count]
    shl ecx,1
    call gp104_ce_h2d
    mov eax,[latent_count]
    add eax,255
    shr eax,8
    mov [gt_tmp_gx],eax
    gp_launch64 f16_to_f32, [gt_tmp_gx], 1, 256, [gt_va_x0_f16], [gt_va_x0], [latent_count]

.pick_t:
    ; Pick t and eps
    cmp dword [gt_fixed_t_e6],0
    je .rand_step
    mov eax,[gt_fixed_t_f]
    mov [gt_cur_t_f],eax
    jmp .got_t
.rand_step:
%ifdef GP104_LIVE
    cmp byte [live_mode],0
    je .dataset_t
    call live_sample_t
    jmp .noise_t
.dataset_t:
%endif
    call gt_sample_t
.noise_t:
    mov rdi,[d_scratch]
    mov ecx,[latent_count]
    call gt_fill_normal
    mov rdi,[gt_va_eps]
    mov rsi,[d_scratch]
    mov ecx,[latent_count]
    shl ecx,2
    call gp104_ce_h2d
.got_t:
    movss xmm0,[gt_cur_t_f]
    mulss xmm0,[gt_thousand_f]
    movss [gt_cur_t1000_f],xmm0

    ; flow_xt: xt = (1 - t) * x0 + t * eps
    mov eax,[latent_count]
    add eax,255
    shr eax,8
    mov [gt_tmp_gx],eax
    gp_launch64 flow_xt, [gt_tmp_gx], 1, 256, [gt_va_x0], [gt_va_eps], [gt_va_xt], [latent_count], [gt_cur_t_f]

    mov eax,[gt_cur_t1000_f]
    mov edx,1
    call gt_velocity
    ; Flow matching loss + d_vel + head backward
    mov eax,[latent_count]
    add eax,255
    shr eax,8
    mov [gt_tmp_gx],eax
    gp_launch64 flow_loss_bwd, [gt_tmp_gx], 1, 256, [gt_va_x0], [gt_va_eps], [gt_va_vel], [gt_va_d_vel], [gt_va_partials], [latent_count]
    gp_launch64 grad_norm_final, 1, 1, 256, [gt_va_partials], [gt_va_scalar], [gt_loss_blocks], 0
    gp_launch64 patchify, [seq], 1, 64, [gt_va_d_vel], [gt_va_patches], [gt_va_scatter], 0
    mov eax,[seq]
    add eax,15
    shr eax,4
    mov [gt_tmp_gy],eax
    lea r13,[d_weights]
    mov r10d,[r13+13*4]
    gp_launch64 gemm_fp32_nn, GT_DIM/16, [gt_tmp_gy], 256, [gt_va_patches], r10, [gt_va_d_normed], [seq], GT_DIM, 64, __float32__(1.0), 0
    mov r8,[gt_va_head_mod]
    add r8,GT_DIM * 4
    gp_launch64 layernorm_adaln_bwd, [seq], 1, 256, [gt_va_x], [gt_va_d_normed], r8, [gt_va_d_x], 0, 1, 0

    ; Backward 30 layers (rematerializing from FP16 checkpoints)
    mov ebx,GT_LAYERS - 1
.bwd_l:
    mov eax,[gt_seq_d]
    imul rax,rbx
    shl rax,1
    add rax,[gt_va_ckpt]
    mov r8,rax
    mov eax,[gt_seq_d]
    add eax,255
    shr eax,8
    mov [gt_tmp_gx],eax
    gp_launch64 f16_to_f32, [gt_tmp_gx], 1, 256, r8, [gt_va_x], [gt_seq_d]
    mov [gt_arg_layer],ebx
    mov rax,[gt_va_x]
    mov [gt_arg_x_in],rax
    test ebx,ebx
    setnz al
    movzx eax,al
    mov [gt_arg_need_dx],eax
    call gt_block_backward
    dec ebx
    jns .bwd_l

    call gp104_sync
    ; Global L2 grad norm (two-stage zero-atomic reduction)
    gp_launch64 grad_norm_part, 256, 1, 256, [gt_va_grad], [gt_va_partials], [gt_n_params]
    mov r8,[gt_va_scalar]
    add r8,4
    gp_launch64 grad_norm_final, 1, 1, 256, [gt_va_partials], r8, 256, 1

    ; Read [loss, gnorm] from GPU
    lea rdi,[gt_stats_host]
    mov rsi,[gt_va_scalar]
    mov ecx,8
    call gp104_ce_d2h

    ; Check both finite (exponent != 0xFF)
    mov eax,[gt_stats_host]
    and eax,0x7f800000
    cmp eax,0x7f800000
    je gp104_train_run.nonfinite
    mov eax,[gt_stats_host+4]
    and eax,0x7f800000
    cmp eax,0x7f800000
    je gp104_train_run.nonfinite

    ; Compute clip_scale, bias corrections c1, c2
    movss xmm0,[gt_one_f]
    movss xmm1,[gt_clip_f]
    xorps xmm2,xmm2
    ucomiss xmm1,xmm2
    jbe .clip_ok
    movss xmm2,[gt_stats_host+4]
    ucomiss xmm2,xmm1
    jbe .clip_ok
    divss xmm1,xmm2
    movaps xmm0,xmm1
.clip_ok:
    movss [gt_clip_scale],xmm0

    movsd xmm0,[gt_b1_pow]
    mulsd xmm0,[gt_b1_d]
    movsd [gt_b1_pow],xmm0
    movsd xmm1,[gt_one_d]
    subsd xmm1,xmm0
    movsd xmm2,[gt_one_d]
    divsd xmm2,xmm1
    cvtsd2ss xmm2,xmm2
    movss [gt_c1_f],xmm2

    movsd xmm0,[gt_b2_pow]
    mulsd xmm0,[gt_b2_d]
    movsd [gt_b2_pow],xmm0
    movsd xmm1,[gt_one_d]
    subsd xmm1,xmm0
    movsd xmm2,[gt_one_d]
    divsd xmm2,xmm1
    cvtsd2ss xmm2,xmm2
    movss [gt_c2_f],xmm2

    ; Launch AdamW (14 arguments!)
    mov eax,[gt_n_params]
    add eax,255
    shr eax,8
    cmp eax,1024
    jbe .adam_grid
    mov eax,1024
.adam_grid:
    mov [gt_tmp_gx],eax
    gp_launch64 adamw, [gt_tmp_gx], 1, 256, [gt_va_master], [gt_va_grad], [gt_va_m], [gt_va_v], 0, [gt_n_params], [gt_lr_f], [gt_wd_f], [gt_clip_scale], [gt_b1_f], [gt_b2_f], [gt_c1_f], [gt_c2_f], [gt_eps_f]

    call gp104_sync
    ; Log step metrics: TRAIN_STEP=k LOSS_E6=... GNORM_E6=... TRAIN_STEP_MS=...
    inc dword [gt_step_idx]
    say 'TRAIN_STEP='
    mov eax,[gt_step_idx]
    call decimal
    say ' LOSS_E6='
    cvtss2sd xmm0,[gt_stats_host]
    mulsd xmm0,[gt_million_d]
    cvtsd2si rax,xmm0
    call decimal
    say ' GNORM_E6='
    cvtss2sd xmm0,[gt_stats_host+4]
    mulsd xmm0,[gt_million_d]
    cvtsd2si rax,xmm0
    call decimal
    say ' TRAIN_STEP_MS='
    call ticks
    sub rax,[gt_step_t0]
    xor edx,edx
    div qword [tsc_ms]
%ifdef GP104_LIVE
    mov [live_step_ms],eax
%endif
    call decimal
    say ' TEMP_C='
    call gp104_read_temp_c
    jc .bad_sensor
    push rax
    call decimal
    call newline
    pop rax
    call gp104_check_temp
    jc gp104_abort_run
    call .dump_stats

    ret
.bad_sensor:
    line 'INVALID'
    call gp104_sensor_invalid
    jmp gp104_abort_run
.dump_stats:
    show 'LOSS_HEX=',[gt_stats_host]
    show 'GNORM_HEX=',[gt_stats_host+4]
    ret

gt_export_lora_mem:
    ; Convert master FP32 weights -> FP16 into gt_va_grad (no longer needed)
    mov eax,[gt_n_params]
    add eax,255
    shr eax,8
    mov [gt_tmp_gx],eax
    gp_launch64 f32_to_f16, [gt_tmp_gx], 1, 256, [gt_va_master], [gt_va_grad], [gt_n_params]
    call gp104_sync
    call gr_idle
    jc gp_dispatch_error

    ; Assemble complete ComfyUI .safetensors in [gt_out_ptr]
    mov rdi,[gt_out_ptr]
    call gt_build_st_header     ; rax = 8 + header_len
    mov rbx,rax
    mov rdi,[gt_out_ptr]
    add rdi,rbx
    mov rsi,[gt_va_grad]
    mov ecx,[gt_n_params]
    shl ecx,1                   ; FP16 weight bytes
    push rcx
    call gp104_ce_d2h
    pop rcx
    ; Verify all exported FP16 weights and alpha_f are finite (no Inf/NaN)
    mov rsi,[gt_out_ptr]
    add rsi,rbx
    mov edx,[gt_n_params]
.chk_f16:
    movzx eax,word [rsi]
    and eax,0x7c00
    cmp eax,0x7c00
    je gp104_train_run.bad_export
    add rsi,2
    dec edx
    jnz .chk_f16
    mov eax,[gt_alpha_f]
    and eax,0x7f800000
    cmp eax,0x7f800000
    je gp104_train_run.bad_export
    add rbx,rcx
    mov rdi,[gt_out_ptr]
    add rdi,rbx
    mov eax,[gt_alpha_f]
    mov ecx,GT_ADAPTERS
    rep stosd
    add rbx,GT_ADAPTERS * 4
    mov [gt_out_bytes],rbx

    ; Compute IEEE CRC32 of the in-memory safetensors image
    mov rsi,[gt_out_ptr]
    mov ecx,ebx
    call crc32_bytes
    mov [gt_out_crc],eax
    show 'LORA_CRC32_MEM=',[gt_out_crc]
    ret

; Main bare-metal GPU training entry point (called from dispatch_vec).
gp104_train_run:
    mov [dispatch_rsp],rsp
    call gt_session_init
.loop:
    mov ecx,[gt_preview_every]
    test ecx,ecx
    jz .next
    mov eax,[gt_step_idx]
    xor edx,edx
    div ecx
    test edx,edx
    jnz .next
    call gt_preview_4step
.next:
    mov eax,[gt_step_idx]
    cmp eax,[gt_steps]
    jae .done
    call gt_train_one_step
    jmp .loop
.done:
    call gt_export_lora_mem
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

.dump_stats:
    jmp gt_train_one_step.dump_stats
.patch_embed:
    gp_launch64 patchify, [seq], 1, 64, [gt_va_xt], [gt_va_patches], [gt_va_gather], 0
    lea r13,[d_weights]
    mov r8d,[r13+0*4]
    mov r9d,[r13+1*4]
    gp_launch64 linear, GT_DIM, [seq], 32, [gt_va_patches], r8, r9, [gt_va_x], 64, GT_DIM
    ret
.check_half:
    mov ecx,[gt_seq_d]
    shl ecx,1
    mov rdi,[d_scratch]
    call gp104_ce_d2h
    mov rsi,[d_scratch]
    mov ecx,[gt_seq_d]
.check_input:
    movzx eax,word [rsi]
    add rsi,2
    mov edx,eax
    and edx,0x7c00
    cmp edx,0x7c00
    je .bad_half
    dec ecx
    jnz .check_input
    clc
    ret
.bad_half:
    mov edx,[gt_seq_d]
    sub edx,ecx
    stc
    ret
.nonfinite:
    call .dump_stats
    call gp104_therm_guard
    jc .report_invalid
    call gt_verify_global_weights
    ; The backward pass leaves the FP16 block inputs intact. Only on
    ; failure, find the first nonfinite checkpoint without perturbing
    ; submission timing during the step. One layer fits in d_scratch.
    xor ebx,ebx
.check_layer:
    mov esi,[gt_seq_d]
    shl rsi,1
    imul rsi,rbx
    add rsi,[gt_va_ckpt]
    call .check_half
    jc .bad_input
    inc ebx
    cmp ebx,GT_LAYERS
    jb .check_layer
    line 'TRAIN_CKPT_FINITE'
    jmp .report_invalid
.bad_input:
    push rax
    push rdx
    say 'TRAIN_BAD_CKPT='
    mov eax,ebx
    call decimal
    call newline
    say 'TRAIN_BAD_INDEX='
    pop rax
    call decimal
    call newline
    say 'TRAIN_BAD_HALF='
    pop rax
    call hex4
    call newline
    test ebx,ebx                ; checkpoint zero precedes all blocks
    jz .report_invalid
    dec ebx
    mov [gt_arg_layer],ebx
    say 'BAD_LAYER='
    mov eax,ebx
    call decimal
    call newline
    call gp104_therm_guard
    jc .report_invalid
    call gt_verify_layer_weights

    ; Match backward rematerialization. The saved input is rounded to
    ; FP16, so a finite replay cannot exonerate the original FP32 launch.
    mov byte [gt_b0_trace],1
    mov eax,[gt_seq_d]
    imul rax,rbx
    shl rax,1
    add rax,[gt_va_ckpt]
    mov r8,rax
    mov eax,[gt_seq_d]
    add eax,255
    shr eax,8
    mov [gt_tmp_gx],eax
    gp_launch64 f16_to_f32, [gt_tmp_gx], 1, 256, r8, [gt_va_x], [gt_seq_d]
    gt_b0_check 'f16_to_f32', [gt_va_x], [seq], GT_DIM
    gt_b0_check 'proj', [gt_va_proj], 6, GT_DIM
    gt_b0_check 'ctx', [gt_va_ctx], GT_TEXT_LEN, GT_DIM
    mov rax,[gt_va_x]
    mov [gt_arg_x_in],rax
    mov [gt_arg_x_out],rax
    call gt_block_forward

    ; Finite FP32 may overflow on conversion. Use dead gradient storage.
    mov eax,[gt_seq_d]
    add eax,255
    shr eax,8
    mov [gt_tmp_gx],eax
    gp_launch64 f32_to_f16, [gt_tmp_gx], 1, 256, [gt_va_x], [gt_va_d_normed], [gt_seq_d]
    mov rsi,[gt_va_d_normed]
    call .check_half
    jnc .replay_finite
    push rax
    push rdx
    line 'B0_STAGE=f32_to_f16'
    jmp gt_b0_bad_value
.replay_finite:
    line 'B0_STAGE=REPLAY_FINITE'
    jmp .report_invalid
.bad_export:
    line 'TRAIN_BAD_EXPORT'
    call .dump_stats
.report_invalid:
    line 'TRAIN_NONFINITE'
    jmp gp104_abort_run

; Chunked FAT32 export of \LORA_OUT.ST after firmware restoration, followed by
; full readback CRC32 verification into GP104.LOG. Returns rax=0 on exact match.
gp_save_lora:
    lea r8,[gt_out_name]
    mov r9,[gt_out_ptr]
    mov r10,[gt_out_bytes]
    jmp gt_save_checked

; Last completed preview only, headerless little-endian FP32 [16,F,H,W].
gp_save_preview:
    lea r8,[gt_preview_name]
    mov r9,[gt_preview_ptr]
    mov r10d,[latent_count]
    shl r10d,2

gt_save_checked:
    push rbx
    push rbp
    push r13
    sub rsp,48
    mov [rsp+32],r8
    mov [rsp+40],r10
    mov rbx,r9
    mov rbp,r10
    call delete_file
    mov rdx,0x800000000000000e
    cmp rax,rdx
    je .create
    test rax,rax
    jnz .fail
.create:
    mov r8,[rsp+32]
    mov r9,0x8000000000000003
    call open_file
    test rax,rax
    jnz .fail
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
    call [rcx+40]               ; EFI_FILE_PROTOCOL.Write
    test rax,rax
    jnz .close_fail
    cmp [written],r13
    jne .close_fail
    add rbx,r13
    sub rbp,r13
    jmp .write_chunk
.flush:
    mov rcx,[file]
    call [rcx+80]               ; Flush
    mov rbx,rax
    mov rcx,[file]
    call [rcx+16]               ; Close
    or rax,rbx
    jnz .fail

    ; Readback CRC32 verification from FAT32
    mov r8,[rsp+32]
    mov r9d,1                   ; Read-only
    call open_file
    test rax,rax
    jnz .fail
    mov rbp,[rsp+40]
    mov r13d,-1                 ; running CRC32
.read_chunk:
    test rbp,rbp
    jz .read_done
    mov ebx,0x100000
    cmp rbp,rbx
    cmovb rbx,rbp
    mov [written],rbx
    mov rcx,[file]
    lea rdx,[written]
    mov r8,[d_scratch]
    call [rcx+32]               ; EFI_FILE_PROTOCOL.Read
    test rax,rax
    jnz .close_fail
    cmp [written],rbx
    jne .close_fail
    mov eax,r13d
    mov rsi,[d_scratch]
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
%ifdef GP104_LIVE
    lea rax,[live_cap_path]
    cmp [rsp+32],rax
    je live_check_capture
    lea rax,[live_pcm_path]
    cmp [rsp+32],rax
    je live_check_pcm
%endif
    lea rax,[gt_preview_name]
    cmp [rsp+32],rax
    jne .lora
    cmp r13d,[gt_preview_crc]
    jne .fail
    say 'PREVIEW_BYTES='
    mov rax,[rsp+40]
    call decimal
    say ' PREVIEW_CRC32_DISK='
    mov eax,r13d
    call hex8
    call newline
    xor eax,eax
    jmp .out
.lora:
    say 'LORA_OUT_BYTES='
    mov rax,[gt_out_bytes]
    call decimal
    say ' LORA_CRC32_DISK='
    mov eax,r13d
    call hex8
    call newline
    cmp r13d,[gt_out_crc]
    jne .crc_bad
    xor eax,eax
    jmp .out
.crc_bad:
    line 'LORA_OUT.ST_CRC_MISMATCH'
    mov eax,1
    jmp .out
.close_fail:
    mov rcx,[file]
    call [rcx+16]
.fail:
%ifdef GP104_LIVE
    lea rax,[live_cap_path]
    cmp [rsp+32],rax
    jne .check_pcm
    line 'LIVE_CAP.BIN_WRITE_ERROR'
    jmp .write_error
.check_pcm:
    lea rax,[live_pcm_path]
    cmp [rsp+32],rax
    jne .check_preview
    line 'LIVE_AUD.PCM_WRITE_ERROR'
    jmp .write_error
.check_preview:
%endif
    lea rax,[gt_preview_name]
    cmp [rsp+32],rax
    jne .lora_fail
    line 'PREVIEW.F32_ERROR'
    jmp .write_error
.lora_fail:
    line 'LORA_OUT.ST_WRITE_ERROR'
.write_error:
    mov eax,1
.out:
    add rsp,48
    pop r13
    pop rbp
    pop rbx
    ret

%endif ; !GP104_LAYOUT_ONLY
