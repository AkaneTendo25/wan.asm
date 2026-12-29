; Shared GOP UI and inference pipeline. UEFI_BS selects the portable firmware backend.
; Zero OS, zero libc, zero C:
; - AVX2 / FMA / F16C / AVX-VNNI activation (CR0/CR4.OSXSAVE/XCR0) on BSP & all APs
; - Portable backend: UEFI AllocatePages / FreePages memory manager (zero-filled like MAP_ANONYMOUS)
; - UEFI SimpleFileSystem FAT32 chunked loader + live progress bar + optional OUT.RGB writer
; - EFI_MP_SERVICES_PROTOCOL multi-core AP worker pool (64 KB private stack per AP)
; - EFI_GRAPHICS_OUTPUT_PROTOCOL linear framebuffer (live progress HUD + 16fps playback)
; - COM1 (0x3F8) serial telemetry + keyboard controls (Space pause, R new seed, Esc/Q shutdown)

default rel

%macro save 0
 push rbp
 push rbx
 push r12
 push r13
 push r14
 push r15
 sub rsp,8
%endmacro

%macro restore 0
 add rsp,8
 pop r15
 pop r14
 pop r13
 pop r12
 pop rbx
 pop rbp
 vzeroupper
 ret
%endmacro

; ============================================================================
; Constants & UEFI GUIDs (.rodata)
; ============================================================================
section .rodata
align 16
guid_loaded_image:
    dd 0x5B1B31A1
    dw 0x9562, 0x11D2
    db 0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B

guid_simple_fs:
    dd 0x964E5B22
    dw 0x6459, 0x11D2
    db 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B

guid_file_info:
    dd 0x09576E92
    dw 0x6D3F, 0x11D2
    db 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B

guid_gop:
    dd 0x9042A9DE
    dw 0x23DC, 0x4A38
    db 0x96, 0xFB, 0x7A, 0xDE, 0xD0, 0x80, 0x51, 0x6A

guid_mp_services:
    dd 0x3FDDA605
    dw 0xA76E, 0x4F46
    db 0xAD, 0x29, 0x12, 0xF4, 0x53, 0x1B, 0x3D, 0x08

; UCS-2 file paths on FAT32 ESP
align 2
path_cfg:     dw '\','W','A','N','.','C','F','G',0
path_weights: dw '\','W','A','N','.','W','B','I','N',0
path_taehv:   dw '\','T','A','E','H','V','.','W','B','I','N',0
path_wan_vae: dw '\','W','A','N','_','V','A','E','.','W','B','I','N',0
path_umt5: dw '\','U','M','T','5','.','W','B','I','N',0
frame_choices: db 3,5,9,13,21
str_frame_choice: db "Latent frames=",0
str_t5_error: db "Cannot encode prompt with UMT5.WBIN",13,10,0
path_prompt:  dw '\','P','R','O','M','P','T','.','F','3','2',0
path_noise:   dw '\','N','O','I','S','E','.','F','3','2',0
path_outrgb:  dw '\','O','U','T','.','R','G','B',0

; Default schedules (4-step Perflow shift=5 and 2-step Turbo)
default_shift:  db "5",0
turbo_times:    db "1000,522",0

; Sampler float constants (exact parity with start.asm)
align 8
randscale: dd 0.000000059604644775390625
six:       dd 6.0
f255:      dd 255.0
fhalf:     dd 0.5
thousand:  dq 1000.0
ten:       dq 10.0

; Serial telemetry strings
str_banner:  db 13,10,"[wan.efi] x86-64 Video Diffusion (UEFI PE32+)",13,10,0
str_avx_ok:  db "[wan.efi] AVX2+FMA+F16C enabled via XCR0=7 | VNNI=",0
str_no_avx:  db "[wan.efi] ERROR: CPU lacks AVX2/FMA/F16C/XSAVE!",13,10,0
str_gop:     db "[wan.efi] GOP ",0
str_gop_x:   db "x",0
str_gop_fmt: db " fmt=",0
str_gop_fb:  db " fb=0x",0
str_mp:      db "[wan.efi] UEFI MP CPUs=",0
str_mp_use:  db " workers=",0
str_cfg_ok:  db "[wan.efi] Loaded \WAN.CFG",13,10,0
str_load_w:  db "[wan.efi] Loading \WAN.WBIN ... ",0
str_load_p:  db "[wan.efi] Loading \PROMPT.F32 ... ",0
str_load_n:  db "[wan.efi] Loading \NOISE.F32 (fixed test noise)",13,10,0
str_load_t:  db "[wan.efi] Loading \TAEHV.WBIN ... ",0
str_load_v:  db "[wan.efi] Loading \WAN_VAE.WBIN ... ",0
str_bytes:   db " bytes",13,10,0
str_run_dit: db "[wan.efi] Running Wan DiT ...",13,10,0
str_step:    db "[wan.efi] Step ",0
str_slash:   db "/",0
str_block:   db " block ",0
str_decode:  db "[wan.efi] Decoding TAEHV ...",13,10,0
str_decode_v: db "[wan.efi] Decoding Wan2.1_VAE (3D Causal) ...",13,10,0
str_done:    db "[wan.efi] DONE frames=",0
str_lat_fnv: db " lat_fnv64=0x",0
str_rgb_fnv: db " rgb_fnv64=0x",0
str_wrote:   db "[wan.efi] Wrote \OUT.RGB",13,10,0
str_play:    db "[wan.efi] Playing 16fps on GOP (Space=pause, R=reseed, Esc/Q=shutdown)",13,10,0
str_reseed:  db "[wan.efi] Regenerating with seed=",0
str_shut:    db "[wan.efi] Shutting down via UEFI ResetSystem...",13,10,0
str_fatal:   db 13,10,"[wan.efi] FATAL error at code=",0
str_crlf:    db 13,10,0

; Built-in 5x7 bitmap pixel font (column-major, bit 0=top..bit 6=bottom)
; Shared 5x7 font & 2D drawing routines live in asm/ui_draw.inc
hud_title:   db "WAN.ASM  UEFI X86-64  AVX2+VNNI",0
hud_load:    db "LOADING WAN.WBIN FROM FAT32...",0
hud_dit:     db "DIFFUSION  WAN 2.1 1.3B INT8 VNNI  STEP ",0
hud_blk_mid: db "  BLOCK ",0
hud_prev:    db "LIVE PREVIEW  STEP ",0
hud_decode:  db "DECODING TAEHV VIDEO LATENTS...",0
hud_decode_v: db "DECODING WAN2.1 3D CAUSAL VAE...",0
hud_play:    db "SPACE:PLAY ARROWS:SCRUB R:SEED 123:RES S [] P M:MUTE ESC:EXIT",0
%ifndef UEFI_BS
hud_menu:    db "L:LIVE ENTER:RUN 123:RES []:FRAMES S:STEPS R:SEED P:PROMPT M:MUTE Q:EXIT",0
%else
hud_menu:    db "ENTER:RUN 123:RES []:FRAMES S:STEPS R:SEED P:PROMPT M:MUTE Q:EXIT",0
%endif
hud_m_res:   db "RES ",0
hud_m_x:     db "X",0
hud_m_fr:    db "  FRAMES ",0
hud_m_st:    db "  STEPS ",0
hud_m_sd:    db "  SEED ",0
hud_prompt:  db "PROMPT: ",0
hud_prompt_hint: db "TYPE PROMPT + ENTER  ESC:CANCEL  UMT5.WBIN",0

; ============================================================================
; Initialized Data (.data)
; ============================================================================
section .data
steps:        dd 4
cfg_frames:   dd 5
cfg_height:   dd 60
cfg_width:    dd 104
cfg_steps:    dd 4
cfg_dmd:      dd 1
cfg_seed:     dd 42
cfg_threads:  dd 0
cfg_one_step: dd 0
cfg_autotest: dd 0
cfg_autostart: dd 0
cfg_intro: dd 1
cfg_music: dd 1
cfg_dump_rgb: dd 0

; ============================================================================
; Uninitialized Data (.bss)
; ============================================================================
section .bss
alignb 64
; Thread pool state (matches threads.asm / gemm_avx2.asm interface)
epoch:        resd 1
workers:      resd 1
pending:      resd 1
stopping:     resd 1
ap_claimed:   resd 1
ap_ready:     resd 1
ap_stacks:    resq 1
ap_event:     resq 1
mp_proto:     resq 1
total_cpus:   resq 1
enabled_cpus: resq 1
alignb 64
ticket:       resd 1

; UEFI handles & tables
alignb 8
efi_image:    resq 1
efi_st:       resq 1
efi_bs:       resq 1
efi_rs:       resq 1
efi_conout:   resq 1
efi_conin:    resq 1
efi_root:     resq 1
efi_gop:      resq 1
bsp_orig_rsp: resq 1
bsp_stack:    resq 1

; GOP framebuffer metadata
fb_base:      resq 1
fb_size:      resq 1
fb_width:     resd 1
fb_height:    resd 1
fb_stride:    resd 1
fb_format:    resd 1                    ; 0 = RGBX, 1 = BGRX
fb_frames:    resq 1                    ; pre-converted 32-bit video frames
fb_frames_sz: resq 1
vid_w:        resd 1
vid_h:        resd 1
vid_t:        resd 1
vid_ox:       resd 1
vid_oy:       resd 1
vid_scale:    resd 1
reseeded: resd 1
turbo_mode:   resd 1
prompt_len:   resd 1

; Progress bar tracking
prog_tick:    resd 1
prog_total:   resd 1
prog_step:    resd 1
prog_blk:     resd 1
has_vnni:     resd 1

; Loaded asset pointers & sizes
wbin_ptr:     resq 1
wbin_size:    resq 1
taehv_ptr:    resq 1
taehv_size:   resq 1
wan_vae_ptr:  resq 1
wan_vae_size: resq 1
rgb:          resq 1

; Sampler state (shared names with start.asm / wan_dit.asm)
arg_one_step: resq 1
arg_dmd:      resq 1
arg_steps:    resq 1
arg_shift:    resq 1
arg_times:    resq 1
rng_state:    resd 1
step_times:   resd 1024
deltas:       resd 1024

; String buffers for WAN.CFG parsed values
cfg_times_buf: resb 256
cfg_shift_buf: resb 64
file_info_buf: resb 512
num_buf:       resb 32
hud_line_buf:  resb 288
prompt_text:   resb 256
encoded_prompt: resq 1
encoded_size: resq 1

; ============================================================================
; Code (.text)
; ============================================================================
section .text

; ----------------------------------------------------------------------------
; COM1 Serial Port (0x3F8, 115200 8N1)
; ----------------------------------------------------------------------------
com1_init:
    mov dx, 0x3F8 + 1
    xor al, al
    out dx, al                          ; disable interrupts
    mov dx, 0x3F8 + 3
    mov al, 0x80
    out dx, al                          ; DLAB = 1
    mov dx, 0x3F8 + 0
    mov al, 0x01
    out dx, al                          ; divisor low = 1 (115200 baud)
    mov dx, 0x3F8 + 1
    xor al, al
    out dx, al                          ; divisor high = 0
    mov dx, 0x3F8 + 3
    mov al, 0x03
    out dx, al                          ; 8N1
    mov dx, 0x3F8 + 2
    mov al, 0xC7
    out dx, al                          ; enable FIFO
    mov dx, 0x3F8 + 4
    mov al, 0x0B
    out dx, al                          ; RTS/DSR/OUT2
    ret

; al = char; preserves all regs except rax/rdx
serial_putc:
    push rax
    push rdx
    mov ah, al
    mov dx, 0x3F8 + 5
    mov ecx, 65536
.wait:
    in al, dx
    test al, 0x20
    jnz .send
    dec ecx
    jnz .wait
.send:
    mov dx, 0x3F8
    mov al, ah
    out dx, al
    pop rdx
    pop rax
    ret

; rsi = null-terminated ASCII string
serial_str:
    push rax
    push rcx
    push rdx
    push rsi
.loop:
    lodsb
    test al, al
    jz .done
    call serial_putc
    jmp .loop
.done:
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

; rax = unsigned 64-bit decimal
serial_dec:
    push rax
    push rbx
    push rcx
    push rdx
    push rdi
    push rsi
    lea rdi, [num_buf + 30]
    mov byte [rdi], 0
    mov rbx, 10
    test rax, rax
    jnz .div
    dec rdi
    mov byte [rdi], '0'
    jmp .print
.div:
    xor edx, edx
    div rbx
    add dl, '0'
    dec rdi
    mov [rdi], dl
    test rax, rax
    jnz .div
.print:
    mov rsi, rdi
    call serial_str
    pop rsi
    pop rdi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

; rax = 64-bit hex (16 nibbles)
serial_hex:
    push rax
    push rbx
    push rcx
    push rdx
    mov rbx, rax
    mov ecx, 16
.loop:
    rol rbx, 4
    mov al, bl
    and al, 0x0F
    cmp al, 10
    jb .dig
    add al, 'a' - 10
    jmp .out
.dig:
    add al, '0'
.out:
    push rcx
    call serial_putc
    pop rcx
    dec ecx
    jnz .loop
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

; ----------------------------------------------------------------------------
; Enable SSE + AVX + AVX2 (CR0/CR4.OSXSAVE/XCR0=7) - MUST run on BSP & every AP
; Returns eax=1 if AVX2+FMA+F16C available, 0 otherwise.
; ----------------------------------------------------------------------------
enable_avx:
    push rbx
    push rcx
    push rdx
    mov eax, 1
    cpuid
    ; ECX: bit 12=FMA, bit 26=XSAVE, bit 28=AVX, bit 29=F16C
    and ecx, (1<<12) | (1<<26) | (1<<28) | (1<<29)
    cmp ecx, (1<<12) | (1<<26) | (1<<28) | (1<<29)
    jne .fail
    mov eax, 7
    xor ecx, ecx
    cpuid
    bt ebx, 5                           ; AVX2
    jnc .fail
    ; Enable CR0.MP=1, clear CR0.EM=0
    mov rax, cr0
    and rax, ~((1 << 2) | (1 << 3))
    or  rax,  (1 << 1)
    mov cr0, rax
    ; Enable CR4.OSFXSR(9) | CR4.OSXMMEXCPT(10) | CR4.OSXSAVE(18)
    mov rax, cr4
    or  rax, (1 << 9) | (1 << 10) | (1 << 18)
    mov cr4, rax
    ; Enable XCR0 bits 0 (x87), 1 (SSE), 2 (AVX)
    xor ecx, ecx
%ifdef UEFI_BS
    xgetbv
    or  eax, 7
%else
    xor edx,edx
    mov eax,7
%endif
    xsetbv
    mov eax, 1
    jmp .ret
.fail:
    xor eax, eax
.ret:
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Fatal error handler (UEFI)
; ----------------------------------------------------------------------------
fatal:
    pop rax                             ; caller RIP (roughly)
    push rax
    lea rsi, [str_fatal]
    call serial_str
    pop rax
    call serial_hex
    lea rsi, [str_crlf]
    call serial_str
%ifndef UEFI_BS
    cmp byte [changed],0
    je .clean
    call cleanup_gpu
.clean:
%endif
    ; Red banner on GOP if available
    cmp qword [fb_base], 0
    je .after_gop
    mov edi, 0
    mov esi, 0
    mov edx, [fb_width]
    mov ecx, 24
    mov r8d, 0x00DC2626
    call gop_fill_rect
.after_gop:
    cmp dword [cfg_autotest], 0
    jne uefi_shutdown
.halt:
    hlt
    jmp .halt

%ifdef UEFI_BS
uefi_shutdown:
    lea rsi, [str_shut]
    call serial_str
    vzeroupper
    and rsp, -16
    sub rsp, 32
    mov rax, [efi_rs]
    mov ecx, 2                          ; EfiResetShutdown
    xor edx, edx
    xor r8d, r8d
    xor r9d, r9d
    call [rax + 0x68]                   ; RuntimeServices->ResetSystem
.spin:
    hlt
    jmp .spin

; ----------------------------------------------------------------------------
; UEFI Memory Allocator (SysV ABI -> UEFI BootServices AllocatePages/FreePages)
; allocate(rsi = bytes) -> rax = 4096B-aligned zero-filled pointer
; allocate_raw(rsi = bytes) -> rax = 4096B-aligned raw pointer (no zero-fill)
; deallocate(rdi = ptr, rsi = bytes)
; ----------------------------------------------------------------------------
allocate_raw:
    save
    vzeroupper
    mov rax, rsi
    add rax, 4095
    shr rax, 12
    test rax, rax
    jnz .ok_pg
    mov eax, 1
.ok_pg:
    mov r12, rax                        ; pages
    sub rsp, 48                         ; 32B shadow + 16B local (16B aligned)
    mov qword [rsp + 32], 0
    mov r13, [efi_bs]
    xor ecx, ecx                        ; AllocateAnyPages = 0
    mov edx, 2                          ; EfiLoaderData = 2
    mov r8, r12                         ; Pages
    lea r9, [rsp + 32]                  ; &PhysicalAddress
    call [r13 + 0x28]                   ; BootServices->AllocatePages
    test rax, rax
    jnz fatal
    mov rax, [rsp + 32]
    add rsp, 48
    restore

%else
%include "uefi/uefi_ebs_sys.asm"
%include "uefi/uefi_ebs_smp.asm"
%include "uefi/uefi_ebs_disk.asm"
%include "uefi/uefi_ebs_ps2.asm"
%endif
allocate:
    save
    push r8
    push r9
    push r10
    push rdx
    push rdi
    push rsi
    mov r12, rsi
    call allocate_raw
    mov r13, rax
    ; Zero-fill exact page-rounded bytes (matches Linux mmap MAP_ANONYMOUS)
    mov rcx, r12
    add rcx, 4095
    and rcx, -4096
    test rcx, rcx
    jnz .zero
    mov ecx, 4096
.zero:
    shr rcx, 3
    mov rdi, r13
    xor eax, eax
    rep stosq
    mov rax, r13
    pop rsi
    pop rdi
    pop rdx
    pop r10
    pop r9
    pop r8
    restore

%ifdef UEFI_BS
deallocate:
    save
    push r8
    push r9
    push r10
    push rdx
    push rdi
    push rsi
    vzeroupper
    test rdi, rdi
    jz .done
    test rsi, rsi
    jz .done
    mov rdx, rsi
    add rdx, 4095
    shr rdx, 12
    test rdx, rdx
    jnz .free
    mov edx, 1
.free:
    sub rsp, 32
    mov rcx, rdi                        ; PhysicalAddress
    mov r12, [efi_bs]
    call [r12 + 0x30]                   ; BootServices->FreePages
    add rsp, 32
.done:
    pop rsi
    pop rdi
    pop rdx
    pop r10
    pop r9
    pop r8
    restore

; ----------------------------------------------------------------------------
; UEFI GOP Linear Framebuffer (mode selection, rectangles, progress bar, 16fps)
; ----------------------------------------------------------------------------
; Helper: convert 0x00RRGGBB in eax to GOP pixel format (BGRX=1 keeps as-is, RGBX=0 swaps R<->B)
%endif
%include "ui_draw.inc"

; Append unsigned integer eax as ASCII decimal into [rdi], advancing rdi
append_uint:
    push rax
    push rbx
    push rcx
    push rdx
    lea rsi, [num_buf + 30]
    mov byte [rsi], 0
    mov ebx, 10
    test eax, eax
    jnz .div
    dec rsi
    mov byte [rsi], '0'
    jmp .cp
.div:
    xor edx, edx
    div ebx
    add dl, '0'
    dec rsi
    mov [rsi], dl
    test eax, eax
    jnz .div
.cp:
    lodsb
    test al, al
    jz .done
    stosb
    jmp .cp
.done:
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

; Append null-terminated ASCII [rsi] into [rdi], advancing rdi
append_str:
.loop:
    lodsb
    test al, al
    jz .done
    stosb
    jmp .loop
.done:
    ret

; Called after every Wan DiT transformer block (UEFI live progress + COM1 telemetry)
uefi_progress_tick:
    save
    inc dword [prog_tick]
    inc dword [prog_blk]
    mov eax, [prog_blk]
    cmp eax, [layers]
    jb .no_wrap
    mov dword [prog_blk], 0
    inc dword [prog_step]
.no_wrap:
    ; Update GOP bar every block (120 smooth ticks for 4 steps x 30 layers)
    mov eax, [prog_tick]
    imul eax, 100
    xor edx, edx
    mov ecx, [prog_total]
    test ecx, ecx
    jz .log_chk
    div ecx
    mov edi, eax
    mov esi, 0x0022C55E                 ; emerald green during diffusion
    call gop_draw_progress
    ; Build live HUD status: "DIFFUSION  WAN 2.1 1.3B INT8 VNNI  STEP s/S  BLOCK b/L"
    lea rdi, [hud_line_buf]
    lea rsi, [hud_dit]
    call append_str
    mov eax, [prog_step]
    cmp dword [prog_blk], 0
    je .hud_step_ok
    inc eax
.hud_step_ok:
    call append_uint
    mov byte [rdi], '/'
    inc rdi
    mov eax, [steps]
    call append_uint
    lea rsi, [hud_blk_mid]
    call append_str
    mov eax, [prog_blk]
    test eax, eax
    jnz .hud_blk_ok
    mov eax, [layers]
.hud_blk_ok:
    call append_uint
    mov byte [rdi], '/'
    inc rdi
    mov eax, [layers]
    call append_uint
    mov byte [rdi], 0
    lea rdi, [hud_line_buf]
    mov esi, 0x0086EFAC
    call gop_status_line
.log_chk:
    ; Print COM1 heartbeat at step boundaries or every 10 blocks
    mov eax, [prog_blk]
    test eax, eax
    jz .print_step
    xor edx, edx
    mov ecx, 10
    div ecx
    test edx, edx
    jnz .done
.print_step:
    lea rsi, [str_step]
    call serial_str
    mov eax, [prog_step]
    cmp dword [prog_blk], 0
    je .step_done_num
    inc eax
.step_done_num:
    call serial_dec
    lea rsi, [str_slash]
    call serial_str
    mov eax, [steps]
    call serial_dec
    lea rsi, [str_block]
    call serial_str
    mov eax, [prog_blk]
    test eax, eax
    jnz .blk_show
    mov eax, [layers]
.blk_show:
    call serial_dec
    lea rsi, [str_slash]
    call serial_str
    mov eax, [layers]
    call serial_dec
    lea rsi, [str_crlf]
    call serial_str
.done:
    restore

uefi_gop_init:
    save
    sub rsp, 64                         ; 32B shadow + locals
    mov r12, [efi_bs]
    lea rcx, [guid_gop]
    xor edx, edx
    lea r8, [efi_gop]
    call [r12 + 0x140]                  ; LocateProtocol(GOP)
    test rax, rax
    jnz .no_gop
    mov r13, [efi_gop]
    mov r14, [r13 + 0x18]               ; Gop->Mode
    mov r15d, [r14 + 0x00]              ; MaxMode
    ; Search for cleanest mode >= 1024x768 (or >= 832x480) with BGRX/RGBX format
    mov ebx, -1                         ; best_mode
    mov ebp, 0x7FFFFFFF                 ; best_area
    xor esi, esi                        ; mode idx
.scan:
    cmp esi, r15d
    jae .pick_done
    mov [rsp + 48], rsi
    mov rcx, r13                        ; This
    mov edx, esi                        ; ModeNumber
    lea r8, [rsp + 32]                  ; &SizeOfInfo
    lea r9, [rsp + 40]                  ; &InfoPtr
    call [r13 + 0x00]                   ; Gop->QueryMode
    mov rsi, [rsp + 48]
    test rax, rax
    jnz .next_mode
    mov rdi, [rsp + 40]                 ; Info*
    mov eax, [rdi + 0x0C]               ; PixelFormat
    cmp eax, 1                          ; only RGBX (0) or BGRX (1)
    ja .free_mode
    mov ecx, [rdi + 0x04]               ; HRes
    mov edx, [rdi + 0x08]               ; VRes
    cmp ecx, 800
    jne .preferred
    cmp edx, 600
    jne .free_mode
    mov ecx, 0x7ffffffe                ; fallback on small framebuffers
    jmp .rank
.preferred:
    cmp ecx, 1024
    jb .free_mode
    cmp edx, 768
    jb .free_mode
    imul ecx, edx
.rank:
    cmp ecx, ebp
    jae .free_mode
    mov ebp, ecx
    mov ebx, esi
.free_mode:
    mov rcx,[rsp+40]
    call [r12+0x48]                     ; FreePool(QueryMode buffer)
.next_mode:
    inc esi
    jmp .scan
.pick_done:
    cmp ebx, -1
    je .read_mode
    mov rcx, r13
    mov edx, ebx
    call [r13 + 0x08]                   ; Gop->SetMode(best_mode)
.read_mode:
    mov r14, [r13 + 0x18]               ; Gop->Mode
    mov rdi, [r14 + 0x08]               ; Info
    mov eax, [rdi + 0x04]
    mov [fb_width], eax
    mov eax, [rdi + 0x08]
    mov [fb_height], eax
    mov eax, [rdi + 0x0C]
%ifndef UEFI_BS
    cmp eax,1
    ja .no_gop
%endif
    mov [fb_format], eax
    mov eax, [rdi + 0x20]
    mov [fb_stride], eax
    mov rax, [r14 + 0x18]
    mov [fb_base], rax
    mov rax, [r14 + 0x20]
    mov [fb_size], rax
    add rsp, 64
%ifndef UEFI_BS
    ; No AVX before ExitBootServices.
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
.no_gop:
    call com1_init
    say str_gop
    jmp halt_cpu
draw_header:
    save
%endif
    call paint_header

    lea rsi, [str_gop]
    call serial_str
    mov eax, [fb_width]
    call serial_dec
    lea rsi, [str_gop_x]
    call serial_str
    mov eax, [fb_height]
    call serial_dec
    lea rsi, [str_gop_fmt]
    call serial_str
    mov eax, [fb_format]
    call serial_dec
    lea rsi, [str_gop_fb]
    call serial_str
    mov rax, [fb_base]
    call serial_hex
    lea rsi, [str_crlf]
    call serial_str
    restore
%ifdef UEFI_BS
.no_gop:
    add rsp, 64
    restore

; Convert single planar float32 frame at rsi (vid_w * vid_h per plane) -> packed 32-bit BGRX/RGBX at rdi
; Preserves all callee-saved regs.
%endif
paint_header:
    save
    ; Clear screen to deep slate #0D1117
    xor edi, edi
    xor esi, esi
    mov edx, [fb_width]
    mov ecx, [fb_height]
    mov r8d, 0x000D1117
    call gop_fill_rect
    ; Top accent bar + UEFI title header
    xor edi, edi
    xor esi, esi
    mov edx, [fb_width]
    mov ecx, 4
    mov r8d, 0x0038BDF8
    call gop_fill_rect
    mov edi, 24
    mov esi, 28
    lea rdx, [hud_title]
    mov ecx, 0x00E2E8F0
    mov r8d, 2
    call gop_draw_str
    restore

convert_frame_to_fb:
    save
    mov r13, rsi
    mov r14, rdi
    mov eax, [vid_w]
    mov ecx, [vid_h]
    imul rax, rcx
    mov r12, rax                        ; pixels_per_frame = W * H
    vmovss xmm5, [f255]
    vmovss xmm6, [fhalf]
    mov ebx, [fb_format]                ; 1 = BGRX, 0 = RGBX
    lea r8, [r13 + r12*4]
    lea r9, [r13 + r12*8]
    xor ecx, ecx
.pix:
    vmovss xmm0, [r13 + rcx*4]
    vfmadd213ss xmm0, xmm5, xmm6
    vcvttss2si eax, xmm0
    cmp eax, 0
    jge .r_lo
    xor eax, eax
.r_lo:
    cmp eax, 255
    jle .r_hi
    mov eax, 255
.r_hi:
    vmovss xmm1, [r8 + rcx*4]
    vfmadd213ss xmm1, xmm5, xmm6
    vcvttss2si edx, xmm1
    cmp edx, 0
    jge .g_lo
    xor edx, edx
.g_lo:
    cmp edx, 255
    jle .g_hi
    mov edx, 255
.g_hi:
    vmovss xmm2, [r9 + rcx*4]
    vfmadd213ss xmm2, xmm5, xmm6
    vcvttss2si esi, xmm2
    cmp esi, 0
    jge .b_lo
    xor esi, esi
.b_lo:
    cmp esi, 255
    jle .b_hi
    mov esi, 255
.b_hi:
    shl edx, 8
    test ebx, ebx
    jz .rgbx
    shl eax, 16
    or  eax, edx
    or  eax, esi
    jmp .store
.rgbx:
    shl esi, 16
    or  eax, edx
    or  eax, esi
.store:
    mov [r14 + rcx*4], eax
    inc rcx
    cmp rcx, r12
    jb .pix
    restore

; Compute centered viewport (with automatic crisp 2x integer upscale when it fits GOP)
compute_vid_layout:
    save
    imul eax, [pixels_w], 8
    mov [vid_w], eax
    imul eax, [height], 8
    mov [vid_h], eax
    imul eax, [frames], 4
    sub eax, 3
    mov [vid_t], eax
    ; Pick scale = 2 if (vid_w*2 <= fb_width) and (vid_h*2 <= fb_height - 140), else 1
    mov dword [vid_scale], 1
    mov eax, [vid_w]
    shl eax, 1
    cmp eax, [fb_width]
    ja .scale_done
    mov eax, [vid_h]
    shl eax, 1
    mov ecx, [fb_height]
    sub ecx, 140
    js .scale_done
    cmp eax, ecx
    ja .scale_done
    mov dword [vid_scale], 2
.scale_done:
    mov eax, [vid_w]
    imul eax, [vid_scale]
    mov ecx, [fb_width]
    sub ecx, eax
    jns .ox_ok
    xor ecx, ecx
.ox_ok:
    shr ecx, 1
    mov [vid_ox], ecx
    mov eax, [vid_h]
    imul eax, [vid_scale]
    mov ecx, [fb_height]
    sub ecx, 50                         ; slight upward shift for bottom HUD
    sub ecx, eax
    jns .oy_ok
    xor ecx, ecx
.oy_ok:
    shr ecx, 1
    add ecx, 12
    mov [vid_oy], ecx
    ; Draw crisp 2px frame border around scaled viewport
    cmp qword [fb_base], 0
    je .done
    mov edi, [vid_ox]
    mov esi, [vid_oy]
    sub edi, 2
    sub esi, 2
    js .done
    cmp edi, 0
    jl .done
    mov edx, [vid_w]
    imul edx, [vid_scale]
    add edx, 4
    mov ecx, [vid_h]
    imul ecx, [vid_scale]
    add ecx, 4
    mov r8d, 0x0038BDF8
    call gop_fill_rect
.done:
    restore

; Blit packed 32-bit frame at rsi (vid_w x vid_h) to GOP at (vid_ox, vid_oy) with vid_scale (1 or 2)
gop_blit_buf:
    save
    cmp qword [fb_base], 0
    je .done
    mov r12, rsi                        ; src frame base
    mov r8d, [vid_w]
    mov r9d, [vid_h]
    mov eax, [vid_oy]
    mov ecx, [fb_stride]
    imul rax, rcx
    mov edx, [vid_ox]
    add rax, rdx
    shl rax, 2
    add rax, [fb_base]
    mov rdi, rax                        ; dst top-left in GOP
    mov edx, [vid_w]
    shl rdx, 2                          ; src pitch bytes
    mov r10d, [fb_stride]
    shl r10, 2                          ; dst pitch bytes
    cmp dword [vid_scale], 2
    je .scale2
    ; 1x blit (clip to fb bounds)
    mov eax, [fb_width]
    sub eax, [vid_ox]
    jle .done
    cmp r8d, eax
    cmova r8d, eax
    mov eax, [fb_height]
    sub eax, [vid_oy]
    jle .done
    cmp r9d, eax
    cmova r9d, eax
    mov r11d, r8d
.row1:
    push rsi
    push rdi
    mov ecx, r11d
    rep movsd
    pop rdi
    pop rsi
    add rsi, rdx
    add rdi, r10
    dec r9d
    jnz .row1
    jmp .done
.scale2:
    ; Crisp 2x integer upscale (each pixel written 2x2)
    mov r11d, r8d                       ; src width
.row2:
    lea r13, [rdi + r10]                ; dst row + 1
    xor ecx, ecx
.col2:
    mov eax, [rsi + rcx*4]
    mov [rdi + rcx*8], eax
    mov [rdi + rcx*8 + 4], eax
    mov [r13 + rcx*8], eax
    mov [r13 + rcx*8 + 4], eax
    inc ecx
    cmp ecx, r11d
    jb .col2
    add rsi, rdx
    lea rdi, [rdi + r10*2]
    dec r9d
    jnz .row2
.done:
    restore

section .rodata
ram_warning: db '[wan.efi] Low RAM: preset unchanged',13,10,0
preview_warning: db '[wan.efi] Low RAM: preview skipped',13,10,0
%ifdef UEFI_BS
section .bss
alignb 8
budget_map: resb 65536
%endif
section .text
; edi=1 for preview (DiT already resident), 0 for a proposed preset.
; Weights and the current framebuffer are already excluded from free RAM.
ram_budget_ok:
    save
    mov ebp, edi
    mov r12d, [cfg_height]
    mov eax, [cfg_width]
    imul r12, rax
    mov eax, [cfg_frames]
    mov r13, r12
    imul r13, rax                     ; latent volume
    imul r14, r13, 3200               ; RGB, latent and alignment
    add r14, 256 << 20                ; Winograd workspace, weights and slack
    test ebp, ebp
    jnz .tiny
    mov rsi, [wan_vae_ptr]
    test rsi, rsi
    jnz .vae
.tiny:
    mov rsi, [taehv_ptr]
    lea rdi, [multipliers]
    mov ebx, 768
    xor ecx, ecx
.channels:
    mov eax, [rsi+20+rcx*4]
    mov edx, [rdi+rcx*4]
    imul rax, rdx
    cmp rbx, rax
    cmovb rbx, rax
    inc ecx
    cmp ecx, 4
    jb .channels
    imul rbx, r13
    shl rbx, 2
    imul rax, rbx, 3
    add r14, rax
    mov r15d, 3                       ; required contiguous allocations
    jmp .dit
.vae:
    mov ebx, [rsi+20]
    imul rbx, r12
    imul rax, rbx, 2048               ; four work buffers
    add r14, rax
    imul rbx, 6688                    ; temporal cache slab (+ padding)
    add r14, rbx
    mov r15d, 1
.dit:
    test ebp, ebp
    jnz .memory
    ; DiT and final decode run sequentially. Budget for the larger peak.
    mov eax, [dim]
    imul rcx, rax, 28                 ; five activations + packed K/V
    mov edx, [hidden]
    cmp edx, eax
    cmovb edx, eax
    imul rdx, 5                       ; FFN and INT8 packing
    add rcx, rdx
    shr r13, 2
    imul rcx, r13
    mov eax, [stride_kv]
    mov edx, [layers]
    imul rax, rdx
    lea rcx, [rcx+rax*2]
    add rcx, 256 << 20
    cmp r14, rcx
    cmovb r14, rcx
.memory:
    xor r12d, r12d
    xor r13d, r13d
%ifdef UEFI_BS
    sub rsp, 80
    lea rcx, [rsp+40]
    mov qword [rcx], 65536
    lea rdx, [budget_map]
    lea r8, [rsp+48]
    lea r9, [rsp+56]
    lea rax, [rsp+64]
    mov [rsp+32], rax
    mov rax, [efi_bs]
    call [rax+0x38]                   ; GetMemoryMap
    mov rcx, [rsp+40]
    mov r8, [rsp+56]
    add rsp, 80
    test rax, rax
    jnz .no
    cmp r8, 40
    jb .no
    lea rsi, [budget_map]
.next:
    cmp rcx, r8
    jb .check
    sub rcx, r8
    mov rdi, rsi
    add rsi, r8
    cmp dword [rdi], 7                ; EfiConventionalMemory
    jne .next
    mov rax, [rdi+24]
    shl rax, 12
%else
    lea rsi, [extents]
    lea rcx, [ext_end]
.next:
    cmp rsi, rcx
    jae .check
    mov rax, [rsi+8]
    sub rax, [rsi]
    add rsi, 16
%endif
    add r12, rax
    xor edx, edx
    div rbx
    add r13, rax
    jmp .next
.check:
    cmp r12, r14
    jb .no
    cmp r13, r15
    setae al
    movzx eax, al
    restore
.no:
    xor eax, eax
    restore

; Live progressive preview called after each DMD2 step (edi = step_idx 0..steps-1)
; Decodes [latent] (x0_hat) with preloaded TAEHV and blits middle frame directly to GOP!
uefi_step_preview:
    save
    cmp dword [cfg_autotest], 0
    jne .done
    cmp qword [taehv_ptr], 0
    je .done
    ; Skip inter-step preview for heavy 3D Wan2.1_VAE (kind 4/5); only preview TAEHV (kind 2/3)
    mov rax, [taehv_ptr]
    mov eax, [rax + 12]
    and eax, -2
    cmp eax, 2
    jne .done
    cmp qword [fb_base], 0
    je .done
    ; Skip final step (full decode runs immediately after wan returns)
    lea eax, [edi + 1]
    cmp eax, [steps]
    jae .done
    mov r12d, edi                       ; step_idx (0-based)
    mov edi, 1
    call ram_budget_ok
    test eax, eax
    jnz .preview
    lea rsi, [preview_warning]
    call serial_str
    jmp .done
.preview:
    lea rsi, [hud_prev]
    call serial_str
    mov eax, r12d
    inc eax
    call serial_dec
    lea rsi, [str_crlf]
    call serial_str
    ; Allocate temp planar float32 RGB buffer: volume * 768 * 4 bytes
    mov eax, [volume]
    imul rax, 768 * 4
    mov r13, rax                        ; rgb_bytes
    mov rsi, rax
    call allocate_raw
    mov r14, rax                        ; temp rgb
    ; Decode current x0_hat latent using already-running AP worker pool!
    mov rdi, [taehv_ptr]
    mov rsi, [taehv_size]
    mov rdx, [latent]
    mov ecx, [height]
    mov r8, r14
    mov r9d, [pixels_w]
    mov r10d, [frames]
    call decode_impl
    ; Compute viewport layout & convert middle frame (t = vid_t / 2) to temp packed 32-bit buffer
    call compute_vid_layout
    mov eax, [vid_w]
    mov ecx, [vid_h]
    imul rax, rcx
    mov rbx, rax                        ; pixels_per_frame
    shl rax, 2
    mov r15, rax                        ; packed_bytes
    mov rsi, rax
    call allocate_raw
    mov rbp, rax                        ; temp packed frame
    ; Middle frame offset = (vid_t / 2) * pixels_per_frame * 12 bytes
    mov eax, [vid_t]
    shr eax, 1
    imul rax, rbx
    imul rax, 12
    lea rsi, [r14 + rax]
    mov rdi, rbp
    call convert_frame_to_fb
    mov rsi, rbp
    call gop_blit_buf
    ; Free temp buffers
    mov rdi, rbp
    mov rsi, r15
    call deallocate
    mov rdi, r14
    mov rsi, r13
    call deallocate
    ; Update HUD banner with live preview label
    lea rdi, [hud_line_buf]
    lea rsi, [hud_prev]
    call append_str
    lea eax, [r12d + 1]
    call append_uint
    mov byte [rdi], '/'
    inc rdi
    mov eax, [steps]
    call append_uint
    mov byte [rdi], 0
    lea rdi, [hud_line_buf]
    mov esi, 0x0038BDF8
    call gop_status_line
.done:
    restore

; Convert planar float32 rgb [T, 3, H, W] -> packed 32-bit BGRX/RGBX in [fb_frames]
prepare_fb_frames:
    save
    call compute_vid_layout
    mov eax, [vid_w]
    mov ecx, [vid_h]
    imul rax, rcx
    mov r12, rax                        ; pixels_per_frame = W * H
    mov ecx, [vid_t]
    imul rax, rcx
    shl rax, 2
    mov [fb_frames_sz], rax
    mov rsi, rax
    call allocate_raw
    mov [fb_frames], rax
    mov r13, [rgb]                      ; src planar float32
    mov r14, rax                        ; dst uint32 BGRX/RGBX
    mov r15d, [vid_t]
.frame:
    mov rsi, r13
    mov rdi, r14
    call convert_frame_to_fb
    lea r13, [r13 + r12*4]
    lea r13, [r13 + r12*8]              ; advance by 3*r12 floats (12*r12 bytes)
    lea r14, [r14 + r12*4]
    dec r15d
    jnz .frame
    restore

; Blit pre-converted frame edi (0..vid_t-1) to GOP framebuffer
gop_blit_frame:
    save
    cmp qword [fb_base], 0
    je .done
    mov eax, [vid_w]
    mov ecx, [vid_h]
    imul rax, rcx
    imul rax, rdi
    shl rax, 2
    add rax, [fb_frames]
    mov rsi, rax
    call gop_blit_buf
.done:
    restore

; Interactive UEFI Prompt Input Bar (called when user presses P or Enter)
; Returns eax = 1 if user pressed Enter (regenerate), 0 if Esc (cancelled).
uefi_prompt_input:
    save
    cmp qword [fb_base], 0
    je .cancel
    ; Draw prompt hint & input box at bottom
    xor edi, edi
    mov esi, [fb_height]
    sub esi, 96
    js .cancel
    mov edx, [fb_width]
    mov ecx, 96
    mov r8d, 0x000F172A
    call gop_fill_rect
    lea rdi, [hud_prompt_hint]
    mov esi, 0x0094A3B8
    call gop_status_line
.redraw:
    ; Input box at y = fb_height - 54
    mov eax, [fb_height]
    sub eax, 54
    mov r14d, eax
    mov edi, 40
    mov esi, r14d
    mov edx, [fb_width]
    sub edx, 80
    mov ecx, 32
    mov r8d, 0x001E293B
    call gop_fill_rect
    ; Build "PROMPT> " + prompt_text + "_"
    lea rdi, [hud_line_buf]
    lea rsi, [hud_prompt]
    call append_str
    lea rsi, [prompt_text]
    call append_str
    mov byte [rdi], '-'
    mov byte [rdi + 1], 0
    mov edi, 52
    lea esi, [r14d + 8]
    lea rdx, [hud_line_buf]
    mov ecx, 0x0038BDF8
    mov r8d, 2
    call gop_draw_str
.wait_key:
%ifdef UEFI_BS
    sub rsp, 48
    mov rax, [efi_conin]
    test rax, rax
    jz .cancel_pop
    mov rcx, rax
    lea rdx, [rsp + 32]
    call [rax + 0x08]                   ; ReadKeyStroke
    test rax, rax
    jnz .poll_sleep
    movzx eax, word [rsp + 32]          ; ScanCode
    movzx edx, word [rsp + 34]          ; UnicodeChar
    add rsp, 48
%else
    call ps2_key
    jc .wait_key
%endif
    cmp eax, 0x17                       ; SCAN_ESC
    je .cancel
    cmp edx, 13                         ; Enter
    je .accept
    cmp edx, 10
    je .accept
    cmp edx, 8                          ; Backspace
    jne .chk_char
    mov ecx, [prompt_len]
    test ecx, ecx
    jz .wait_key
    lea rax, [prompt_text]
.erase:
    dec ecx
    jz .shortened
    mov dl, [rax + rcx]
    and dl, 0xC0
    cmp dl, 0x80
    je .erase
.shortened:
    mov [prompt_len], ecx
    mov byte [rax + rcx], 0
    jmp .redraw
.chk_char:
    cmp edx, 32
    jb .wait_key
    mov ecx, [prompt_len]
    cmp ecx, 255
    jae .wait_key
    lea rax, [prompt_text]
    cmp edx, 128
    jb .last_byte
    ; EFI_INPUT_KEY carries one UCS-2 code unit.
    cmp ecx, 253
    ja .wait_key
    mov edi, edx
    shr edi, 6
    cmp edx, 0x800
    jb .two_byte
    cmp ecx, 252
    ja .wait_key
    mov esi, edx
    and esi, 0xF800
    cmp esi, 0xD800
    je .wait_key
    mov esi, edx
    shr esi, 12
    or esi, 0xE0
    mov [rax + rcx], sil
    inc ecx
    and edi, 63
    or edi, 0x80
    jmp .continuation
.two_byte:
    or edi, 0xC0
.continuation:
    mov [rax + rcx], dil
    inc ecx
    and edx, 63
    or edx, 0x80
.last_byte:
    mov [rax + rcx], dl
    inc ecx
    mov [prompt_len], ecx
    lea rax, [prompt_text]
    mov byte [rax + rcx], 0
    jmp .redraw
%ifdef UEFI_BS
.poll_sleep:
    add rsp, 48
    sub rsp, 32
    mov rax, [efi_bs]
    mov ecx, 20000                      ; 20 ms
    call [rax + 0xF8]                   ; Stall
    add rsp, 32
    jmp .wait_key
.cancel_pop:
    add rsp, 48
%endif
.cancel:
    ; Restore footer
    xor edi, edi
    mov esi, [fb_height]
    sub esi, 96
    js .ret0
    mov edx, [fb_width]
    mov ecx, 96
    mov r8d, 0x000D1117
    call gop_fill_rect
    lea rdi, [hud_play]
    mov esi, 0x0094A3B8
    call gop_status_line
.ret0:
    xor eax, eax
    restore
.accept:
    ; Show typed prompt in top-right HUD strip
    mov edi, 24
    mov esi, 42
    mov edx, [fb_width]
    sub edx, 48
    mov ecx, 18
    mov r8d, 0x000D1117
    call gop_fill_rect
    cmp dword [prompt_len], 0
    je .ret1
    lea rdi, [hud_line_buf]
    lea rsi, [hud_prompt]
    call append_str
    lea rsi, [prompt_text]
    call append_str
    mov byte [rdi], 0
    mov edi, 24
    mov esi, 42
    lea rdx, [hud_line_buf]
    mov ecx, 0x0038BDF8
    mov r8d, 2
    call gop_draw_str
.ret1:
    mov eax, 1
    restore

; Pre-generation parameter setup screen (skipped on autotest/autostart/reseed)
uefi_start_menu:
    save
    cmp qword [fb_base], 0
    je .done
    call demo_init
.redraw:
    call demo_draw
    cmp qword [demo_buf], 0
    jne .params
    xor edi, edi
    mov esi, 64
    mov edx, [fb_width]
    mov ecx, [fb_height]
    sub ecx, 64
    mov r8d, 0x000D1117
    call gop_fill_rect
.params:
    lea rdi, [hud_line_buf]
    lea rsi, [hud_m_res]
    call append_str
    mov eax, [cfg_width]
    shl eax, 3
    call append_uint
    lea rsi, [hud_m_x]
    call append_str
    mov eax, [cfg_height]
    shl eax, 3
    call append_uint
    lea rsi, [hud_m_fr]
    call append_str
    mov eax, [cfg_frames]
    shl eax, 2
    sub eax, 3
    call append_uint
    lea rsi, [hud_m_st]
    call append_str
    mov eax, [cfg_steps]
    cmp dword [turbo_mode], 0
    je .st_ok
    mov eax, 2
.st_ok:
    call append_uint
    lea rsi, [hud_m_sd]
    call append_str
    mov eax, [cfg_seed]
    call append_uint
    mov byte [rdi], 0
    mov edi, 40
    mov esi, [fb_height]
    shr esi, 1
    sub esi, 12
    lea rdx, [hud_line_buf]
    mov ecx, 0x00E2E8F0
    mov r8d, 2
    call gop_draw_str
    lea rdi, [hud_menu]
    mov esi, 0x0038BDF8
    call gop_status_line
    call demo_present
    jmp .poll
.wait_key:
    cmp qword [demo_buf], 0
    je .poll
    call ticks
    cmp rax, [demo_next]
    jae .redraw
.poll:
%ifdef UEFI_BS
    sub rsp, 48
    mov rax, [efi_conin]
    test rax, rax
    jz .done_pop
    mov rcx, rax
    lea rdx, [rsp + 32]
    call [rax + 0x08]
    test rax, rax
    jnz .poll_sleep
    movzx eax, word [rsp + 32]
    movzx edx, word [rsp + 34]
    add rsp, 48
%else
    call ps2_key
    jc .wait_key
%endif
    cmp eax, 0x17                       ; SCAN_ESC
    je uefi_shutdown
    cmp edx, 27
    je uefi_shutdown
    cmp edx, 'q'
    je uefi_shutdown
    cmp edx, 'Q'
    je uefi_shutdown
%ifndef UEFI_BS
    cmp edx,'l'
    je .live
    cmp edx,'L'
    jne .regular
.live:
    call live_menu
    jmp .redraw
.regular:
%endif
    cmp edx, 13                         ; Enter starts generation
    je .done
    cmp edx, 10
    je .done
    cmp edx, ' '
    je .done
    cmp edx, 'm'
    je .mute
    cmp edx, 'M'
    jne .preset
.mute:
    call hda_toggle
    jmp .wait_key
.preset:
    cmp edx, '1'
    je .res_240
    cmp edx, '2'
    je .res_320
    cmp edx, '3'
    je .res_480
    cmp edx, 'r'
    je .inc_seed
    cmp edx, 'R'
    je .inc_seed
    cmp edx, 's'
    je .tog_steps
    cmp edx, 'S'
    je .tog_steps
    cmp edx, '['
    je .chg_frames
    cmp edx, ']'
    je .chg_frames
    cmp edx, 'p'
    je .edit_prompt
    cmp edx, 'P'
    je .edit_prompt
    jmp .wait_key
.res_240:
    mov dword [cfg_height], 30
    mov dword [cfg_width], 52
    jmp .redraw
.res_320:
    mov dword [cfg_height], 40
    mov dword [cfg_width], 64
    jmp .redraw
.res_480:
    mov dword [cfg_height], 60
    mov dword [cfg_width], 104
    jmp .redraw
.inc_seed:
    inc dword [cfg_seed]
    jmp .redraw
.tog_steps:
    mov qword [arg_one_step], 0
    xor dword [turbo_mode], 1
    cmp dword [turbo_mode], 0
    je .steps4
    lea rax, [turbo_times]
    mov [arg_times], rax
    jmp .redraw
.steps4:
    mov qword [arg_times], 0
    mov dword [cfg_steps], 4
    cmp qword [arg_shift], 0
    jne .redraw
    lea rax, [default_shift]
    mov [arg_shift], rax
    jmp .redraw
.chg_frames:
    lea rsi, [frame_choices]
    xor ecx, ecx
.find_f:
    movzx eax, byte [rsi+rcx]
    cmp eax, [cfg_frames]
    je .step_f
    inc ecx
    cmp ecx, 5
    jb .find_f
    xor ecx, ecx
.step_f:
    inc ecx
    cmp edx, ']'
    je .wrap_f
    sub ecx, 2
    jns .wrap_f
    mov ecx, 4
.wrap_f:
    cmp ecx, 5
    jb .set_f
    xor ecx, ecx
.set_f:
    movzx eax, byte [rsi+rcx]
    mov [cfg_frames], eax
    jmp .redraw
.edit_prompt:
    call uefi_prompt_input
    test eax, eax
    jz .redraw
    call begin_run
    call encode_input
    test eax, eax
    jnz .redraw
    mov qword [t5_start], 0
    mov qword [t5_end], 0
    lea rdi, [str_t5_error]
    mov esi, 0x00FF8080
    call gop_status_line
    jmp .wait_key
%ifdef UEFI_BS
.poll_sleep:
    add rsp, 48
    sub rsp, 32
    mov rax, [efi_bs]
    mov ecx, 1000
    call [rax + 0xF8]
    add rsp, 32
    jmp .wait_key
.done_pop:
    add rsp, 48
%endif
.done:
    call demo_free
    call paint_header
    restore

; ----------------------------------------------------------------------------
; UEFI SimpleFileSystem FAT32 Loader & Writer
; ----------------------------------------------------------------------------
%ifdef UEFI_BS
uefi_fs_init:
    save
    vzeroupper
    sub rsp, 64
    mov r12, [efi_bs]
    ; 1. LoadedImageProtocol on ImageHandle
    mov rcx, [efi_image]
    lea rdx, [guid_loaded_image]
    lea r8, [rsp + 32]                  ; &LoadedImage
    call [r12 + 0x98]                   ; HandleProtocol
    test rax, rax
    jnz fatal
    mov r13, [rsp + 32]                 ; LoadedImage*
    ; 2. SimpleFileSystemProtocol on LoadedImage->DeviceHandle (+0x18)
    mov rcx, [r13 + 0x18]
    lea rdx, [guid_simple_fs]
    lea r8, [rsp + 40]                  ; &SimpleFS
    call [r12 + 0x98]                   ; HandleProtocol
    test rax, rax
    jnz fatal
    mov r14, [rsp + 40]                 ; SimpleFS*
    ; 3. OpenVolume
    mov rcx, r14
    lea rdx, [efi_root]
    call [r14 + 0x08]                   ; SimpleFS->OpenVolume
    test rax, rax
    jnz fatal
    add rsp, 64
    restore

; uefi_load_file(rdi = CHAR16* path, esi = show_progress 0/1) -> rax = ptr (0 if missing), rdx = size
uefi_load_file:
    save
    vzeroupper
    mov r12, rdi                        ; path
    mov r13d, esi                       ; show_progress
    sub rsp, 80                         ; 32B shadow + 16B stack arg + locals (16B aligned)
    ; Root->Open(Root, &File, Path, EFI_FILE_MODE_READ=1, 0)
    mov rcx, [efi_root]
    lea rdx, [rsp + 48]                 ; &File
    mov r8, r12
    mov r9d, 1                          ; EFI_FILE_MODE_READ
    mov qword [rsp + 32], 0             ; Attributes
    call [rcx + 0x08]                   ; Root->Open
    test rax, rax
    jnz .not_found
    mov r14, [rsp + 48]                 ; File*
    ; File->GetInfo(File, &EFI_FILE_INFO_ID, &InfoSize, file_info_buf)
    mov qword [rsp + 56], 512
    mov rcx, r14
    lea rdx, [guid_file_info]
    lea r8, [rsp + 56]
    lea r9, [file_info_buf]
    call [r14 + 0x40]                   ; File->GetInfo
    test rax, rax
    jnz fatal
    mov r15, [file_info_buf + 8]        ; EFI_FILE_INFO.FileSize
    test r15, r15
    jz .close_empty
    ; Allocate pages for entire file (raw, overwritten immediately)
    mov rsi, r15
    call allocate_raw
    mov rbx, rax                        ; buf base
    xor ebp, ebp                        ; bytes read so far
.read_chunk:
    cmp rbp, r15
    jae .read_done
    mov rax, r15
    sub rax, rbp
    mov rcx, 0x1000000                  ; 16 MB chunk
    cmp rax, rcx
    cmova rax, rcx
    mov [rsp + 56], rax                 ; chunk_len
    mov rcx, r14
    lea rdx, [rsp + 56]
    lea r8, [rbx + rbp]
    call [r14 + 0x20]                   ; File->Read
    test rax, rax
    jnz fatal
    mov rax, [rsp + 56]
    test rax, rax
    jz .read_done
    add rbp, rax
    test r13d, r13d
    jz .read_chunk
    ; Update cyan loading bar on GOP
    mov rax, rbp
    imul rax, 100
    xor edx, edx
    div r15
    mov edi, eax
    mov esi, 0x0038BDF8                 ; cyan during disk load
    call gop_draw_progress
    jmp .read_chunk
.read_done:
    mov rcx, r14
    call [r14 + 0x10]                   ; File->Close
    add rsp, 80
    mov rax, rbx
    mov rdx, rbp
    restore
.close_empty:
    mov rcx, r14
    call [r14 + 0x10]
.not_found:
    add rsp, 80
    xor eax, eax
    xor edx, edx
    restore

; uefi_write_file(rdi = CHAR16* path, rsi = ptr, rdx = size)
uefi_write_file:
    save
    vzeroupper
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    sub rsp, 80
    mov rcx, [efi_root]
    lea rdx, [rsp + 48]                 ; &File
    mov r8, r12
    mov r9, 0x8000000000000003          ; CREATE | WRITE | READ
    mov qword [rsp + 32], 0
    call [rcx + 0x08]                   ; Root->Open
    test rax, rax
    jnz fatal
    mov r15, [rsp + 48]                 ; File*
    xor ebx, ebx                        ; offset written
.write_chunk:
    cmp rbx, r14
    jae .done
    mov rax, r14
    sub rax, rbx
    mov rcx, 0x1000000                  ; 16 MB chunk
    cmp rax, rcx
    cmova rax, rcx
    mov [rsp + 56], rax
    mov rcx, r15
    lea rdx, [rsp + 56]
    lea r8, [r13 + rbx]
    call [r15 + 0x28]                   ; File->Write
    test rax, rax
    jnz fatal
    add rbx, [rsp + 56]
    jmp .write_chunk
.done:
    mov rcx, r15
    call [r15 + 0x10]                   ; File->Close
    add rsp, 80
    restore

; ----------------------------------------------------------------------------
; UEFI Multi-Core Worker Pool (EFI_MP_SERVICES_PROTOCOL)
; ----------------------------------------------------------------------------
; AP entry point called by OVMF StartupAllAPs (Microsoft x64 ABI!)
uefi_ap_entry:
    push rbp
    push rbx
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 160                        ; save MS x64 xmm6..xmm15 (using SSE2 movdqu)
    movdqu [rsp +   0], xmm6
    movdqu [rsp +  16], xmm7
    movdqu [rsp +  32], xmm8
    movdqu [rsp +  48], xmm9
    movdqu [rsp +  64], xmm10
    movdqu [rsp +  80], xmm11
    movdqu [rsp +  96], xmm12
    movdqu [rsp + 112], xmm13
    movdqu [rsp + 128], xmm14
    movdqu [rsp + 144], xmm15

    mov eax, 1
    lock xadd [ap_claimed], eax
    cmp eax, [workers]
    jae .exit_now

    ; Switch to private 64 KB stack (avoids small OVMF default AP stack)
    mov rbp, rsp
    inc eax
    shl rax, 16                         ; (id + 1) * 65536
    add rax, [ap_stacks]
    and rax, -16
    mov rsp, rax

    call enable_avx
    mov r12d, [epoch]
    lock inc dword [ap_ready]

.spin:
    cmp r12d, [epoch]
    jne .wake
    pause
    jmp .spin
.wake:
    mov r12d, [epoch]
    cmp dword [stopping], 0
    jne .done
    call steal
    lock dec dword [pending]
    jmp .spin
.done:
    vzeroupper
    mov rsp, rbp
.exit_now:
    movdqu xmm6,  [rsp +   0]
    movdqu xmm7,  [rsp +  16]
    movdqu xmm8,  [rsp +  32]
    movdqu xmm9,  [rsp +  48]
    movdqu xmm10, [rsp +  64]
    movdqu xmm11, [rsp +  80]
    movdqu xmm12, [rsp +  96]
    movdqu xmm13, [rsp + 112]
    movdqu xmm14, [rsp + 128]
    movdqu xmm15, [rsp + 144]
    add rsp, 160
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbx
    pop rbp
    ret

; Shared work-stealing dispatch (called by gemm_avx2.asm & attention.asm)
%endif
run_jobs:
    sub rsp, 8
    mov dword [ticket], 0
    mov eax, [workers]
    mov [pending], eax
    test eax, eax
    jz .local
    lock inc dword [epoch]
.local:
    call steal
.wait:
    cmp dword [pending], 0
    je .done
    pause
    jmp .wait
.done:
    add rsp, 8
    ret

; Start persistent AP worker pool. edi = max_threads (0 = all enabled CPUs)
%ifdef UEFI_BS
uefi_pool_start:
    save
    vzeroupper
    mov r12d, edi                       ; max_threads
    mov dword [workers], 0
    mov dword [stopping], 0
    mov dword [ap_claimed], 0
    mov dword [ap_ready], 0
    mov qword [ap_event], 0
    mov qword [ap_stacks], 0
    sub rsp, 64
    mov r13, [efi_bs]
    lea rcx, [guid_mp_services]
    xor edx, edx
    lea r8, [mp_proto]
    call [r13 + 0x140]                  ; LocateProtocol(MP_SERVICES)
    test rax, rax
    jnz .single_cpu
    mov r14, [mp_proto]
    mov rcx, r14
    lea rdx, [total_cpus]
    lea r8, [enabled_cpus]
    call [r14 + 0x00]                   ; GetNumberOfProcessors
    test rax, rax
    jnz .single_cpu
    mov rax, [enabled_cpus]
    cmp rax, 1
    jbe .single_cpu
    ; Cap by max_threads if non-zero
    test r12d, r12d
    jz .no_cap
    cmp rax, r12
    cmova rax, r12
.no_cap:
    dec rax                             ; AP workers = threads - 1
    cmp rax, 63
    jbe .cap_ok
    mov eax, 63
.cap_ok:
    test eax, eax
    jz .single_cpu
    mov [workers], eax
    ; Allocate 64 KB stack per AP
    mov rsi, rax
    shl rsi, 16
    call allocate_raw
    mov [ap_stacks], rax
    ; Create empty EFI_EVENT for non-blocking StartupAllAPs
    xor ecx, ecx                        ; Type = 0
    mov edx, 8                          ; TPL_CALLBACK = 8
    xor r8d, r8d                        ; NotifyFunction = NULL
    xor r9d, r9d                        ; NotifyContext = NULL
    lea rax, [ap_event]
    mov [rsp + 32], rax
    call [r13 + 0x50]                   ; BootServices->CreateEvent
    test rax, rax
    jnz .fail_mp
    ; StartupAllAPs(Mp, uefi_ap_entry, FALSE, ap_event, 0, NULL, NULL)
    mov rcx, r14
    lea rdx, [uefi_ap_entry]
    xor r8d, r8d                        ; SingleThread = FALSE (parallel)
    mov r9, [ap_event]                  ; WaitEvent != NULL -> non-blocking!
    mov qword [rsp + 32], 0             ; TimeoutInMicroSeconds = 0 (infinite)
    mov qword [rsp + 40], 0             ; ProcedureArgument = NULL
    mov qword [rsp + 48], 0             ; FailedCpuList = NULL
    call [r14 + 0x10]                   ; Mp->StartupAllAPs
    test rax, rax
    jnz .fail_mp
    ; Wait until all APs have enabled AVX and entered spin-wait
    mov ecx, 0x40000000
    imul r8, [tsc_ms], 10000
    call ticks
    mov r9, rax
.wait_ready:
    mov eax, [ap_ready]
    cmp eax, [workers]
    jae .mp_ok
    pause
    test r8, r8
    jz .fallback
    call ticks
    sub rax, r9
    cmp rax, r8
    jb .wait_ready
    jmp fatal
.fallback:
    dec ecx
    jnz .wait_ready
    jmp fatal
.mp_ok:
    add rsp, 64
    lea rsi, [str_mp]
    call serial_str
    mov rax, [enabled_cpus]
    call serial_dec
    lea rsi, [str_mp_use]
    call serial_str
    mov eax, [workers]
    call serial_dec
    lea rsi, [str_crlf]
    call serial_str
    restore
.fail_mp:
    mov dword [workers], 0
.single_cpu:
    add rsp, 64
    lea rsi, [str_mp]
    call serial_str
    mov eax, 1
    call serial_dec
    lea rsi, [str_mp_use]
    call serial_str
    xor eax, eax
    call serial_dec
    lea rsi, [str_crlf]
    call serial_str
    restore

uefi_pool_stop:
    save
    vzeroupper
    cmp dword [workers], 0
    je .done
    mov dword [stopping], 1
    lock inc dword [epoch]
    sub rsp, 48
    mov r12, [efi_bs]
    mov ecx, 1
    lea rdx, [ap_event]
    lea r8, [rsp + 32]                  ; &Index
    call [r12 + 0x60]                   ; BootServices->WaitForEvent
    mov rcx, [ap_event]
    call [r12 + 0x70]                   ; BootServices->CloseEvent
    add rsp, 48
    mov rdi, [ap_stacks]
    mov esi, [workers]
    shl rsi, 16
    call deallocate
    mov qword [ap_stacks], 0
    mov qword [ap_event], 0
    mov dword [workers], 0
    mov dword [stopping], 0
.done:
    restore

; ----------------------------------------------------------------------------
; Minimal WAN.CFG parser (key=value ASCII lines)
; ----------------------------------------------------------------------------
; Compare [rdi] against null-terminated key [rsi]; if match and next char is '=',
; returns rax = pointer to value (after '='), else 0.
%else
section .text
%endif
cfg_match:
    push rdi
    push rsi
.loop:
    mov al, [rsi]
    test al, al
    jz .end_key
    cmp rdi, r13
    jae .no
    cmp al, [rdi]
    jne .no
    inc rdi
    inc rsi
    jmp .loop
.end_key:
    cmp rdi, r13
    jae .no
    cmp byte [rdi], '='
    jne .no
    lea rax, [rdi + 1]
    pop rsi
    pop rdi
    ret
.no:
    xor eax, eax
    pop rsi
    pop rdi
    ret

; Parse unsigned int at rsi until non-digit -> eax
parse_uint_line:
    xor eax, eax
.loop:
    cmp rsi, r13
    jae .done
    movzx edx, byte [rsi]
    sub edx, '0'
    cmp edx, 9
    ja .done
    imul eax, 10
    add eax, edx
    inc rsi
    jmp .loop
.done:
    ret

; Copy value at rsi until CR/LF/space/0 into rdi (max ecx-1 bytes)
copy_val_line:
.loop:
    cmp rsi, r13
    jae .end
    cmp ecx, 1
    jbe .end
    mov al, [rsi]
    test al, al
    jz .end
    cmp al, 10
    je .end
    cmp al, 13
    je .end
    cmp al, ' '
    je .end
    cmp al, '#'
    je .end
    mov [rdi], al
    inc rsi
    inc rdi
    dec ecx
    jmp .loop
.end:
    mov byte [rdi], 0
    ret

section .rodata
k_frames:   db "frames",0
k_height:   db "height",0
k_width:    db "width",0
k_steps:    db "steps",0
k_dmd:      db "dmd",0
k_times:    db "times",0
k_shift:    db "shift",0
k_seed:     db "seed",0
k_threads:  db "threads",0
k_onestep:  db "one_step",0
k_autotest: db "autotest",0
k_intro: db "intro",0
k_music: db "music",0
k_autostart: db "autostart",0
k_dumprgb:  db "dump_rgb",0

section .text
; rdi = cfg buffer, rsi = length
parse_cfg:
    save
    mov r12, rdi
    lea r13, [rdi + rsi]
.line:
    cmp r12, r13
    jae .done
    mov al, [r12]
    cmp al, ' '
    je .skip_ch
    cmp al, 9
    je .skip_ch
    cmp al, 13
    je .skip_ch
    cmp al, 10
    je .skip_ch
    cmp al, '#'
    je .skip_line
    ; Try each key
    mov rdi, r12
    lea rsi, [k_frames]
    call cfg_match
    test rax, rax
    jz .t_height
    mov rsi, rax
    call parse_uint_line
    mov [cfg_frames], eax
    mov r12, rsi
    jmp .skip_tok
.t_height:
    mov rdi, r12
    lea rsi, [k_height]
    call cfg_match
    test rax, rax
    jz .t_width
    mov rsi, rax
    call parse_uint_line
    mov [cfg_height], eax
    mov r12, rsi
    jmp .skip_tok
.t_width:
    mov rdi, r12
    lea rsi, [k_width]
    call cfg_match
    test rax, rax
    jz .t_steps
    mov rsi, rax
    call parse_uint_line
    mov [cfg_width], eax
    mov r12, rsi
    jmp .skip_tok
.t_steps:
    mov rdi, r12
    lea rsi, [k_steps]
    call cfg_match
    test rax, rax
    jz .t_dmd
    mov rsi, rax
    call parse_uint_line
    mov [cfg_steps], eax
    mov r12, rsi
    jmp .skip_tok
.t_dmd:
    mov rdi, r12
    lea rsi, [k_dmd]
    call cfg_match
    test rax, rax
    jz .t_seed
    mov rsi, rax
    call parse_uint_line
    mov [cfg_dmd], eax
    mov r12, rsi
    jmp .skip_tok
.t_seed:
    mov rdi, r12
    lea rsi, [k_seed]
    call cfg_match
    test rax, rax
    jz .t_threads
    mov rsi, rax
    call parse_uint_line
    mov [cfg_seed], eax
    mov r12, rsi
    jmp .skip_tok
.t_threads:
    mov rdi, r12
    lea rsi, [k_threads]
    call cfg_match
    test rax, rax
    jz .t_onestep
    mov rsi, rax
    call parse_uint_line
    mov [cfg_threads], eax
    mov r12, rsi
    jmp .skip_tok
.t_onestep:
    mov rdi, r12
    lea rsi, [k_onestep]
    call cfg_match
    test rax, rax
    jz .t_auto
    mov rsi, rax
    call parse_uint_line
    mov [cfg_one_step], eax
    mov r12, rsi
    jmp .skip_tok
.t_auto:
    mov rdi, r12
    lea rsi, [k_autotest]
    call cfg_match
    test rax, rax
    jz .t_autostart
    mov rsi, rax
    call parse_uint_line
    mov [cfg_autotest], eax
    mov r12, rsi
    jmp .skip_tok
.t_autostart:
    mov rdi, r12
    lea rsi, [k_autostart]
    call cfg_match
    test rax, rax
    jz .t_intro
    mov rsi, rax
    call parse_uint_line
    mov [cfg_autostart], eax
    mov r12, rsi
    jmp .skip_tok
.t_intro:
    mov rdi, r12
    lea rsi, [k_intro]
    call cfg_match
    test rax, rax
    jz .t_music
    mov rsi, rax
    call parse_uint_line
    mov [cfg_intro], eax
    mov r12, rsi
    jmp .skip_tok
.t_music:
    mov rdi, r12
    lea rsi, [k_music]
    call cfg_match
    test rax, rax
    jz .t_dump
    mov rsi, rax
    call parse_uint_line
    mov [cfg_music], eax
    mov r12, rsi
    jmp .skip_tok
.t_dump:
    mov rdi, r12
    lea rsi, [k_dumprgb]
    call cfg_match
    test rax, rax
    jz .t_times
    mov rsi, rax
    call parse_uint_line
    mov [cfg_dump_rgb], eax
    mov r12, rsi
    jmp .skip_tok
.t_times:
    mov rdi, r12
    lea rsi, [k_times]
    call cfg_match
    test rax, rax
    jz .t_shift
    mov rsi, rax
    lea rdi, [cfg_times_buf]
    mov ecx, 255
    call copy_val_line
    lea rax, [cfg_times_buf]
    mov [arg_times], rax
    mov r12, rsi
    jmp .skip_tok
.t_shift:
    mov rdi, r12
    lea rsi, [k_shift]
    call cfg_match
    test rax, rax
    jz .skip_tok
    mov rsi, rax
    lea rdi, [cfg_shift_buf]
    mov ecx, 63
    call copy_val_line
    lea rax, [cfg_shift_buf]
    mov [arg_shift], rax
    mov r12, rsi
.skip_tok:
    cmp r12, r13
    jae .done
    mov al, [r12]
    cmp al, ' '
    je .line
    cmp al, 9
    je .line
    cmp al, 13
    je .line
    cmp al, 10
    je .line
    cmp al, '#'
    je .skip_line
    inc r12
    jmp .skip_tok
.skip_line:
    cmp r12, r13
    jae .done
    mov al, [r12]
    inc r12
    cmp al, 10
    jne .skip_line
    jmp .line
.skip_ch:
    inc r12
    jmp .line
.done:
    restore

; ----------------------------------------------------------------------------
; Sampler & PRNG helpers (exact bit-for-bit parity with asm/sys/start.asm)
; ----------------------------------------------------------------------------
number:
    test rsi, rsi
    jz fatal
    xor eax, eax
.digit:
    movzx edx, byte [rsi]
    sub edx, 48
    cmp edx, 9
    ja fatal
    imul rax, 10
    add rax, rdx
    mov ecx, 0xffffffff
    cmp rax, rcx
    ja fatal
    inc rsi
    cmp byte [rsi], 0
    jne .digit
    ret

fill_normal:
    mov eax, [rng_state]
.sample:
    xor edx, edx
    mov ebx, 12
.uniform:
    imul eax, 1664525
    add eax, 1013904223
    mov esi, eax
    shr esi, 8
    add edx, esi
    dec ebx
    jnz .uniform
    vcvtsi2ss xmm0, xmm0, edx
    vmulss xmm0, xmm0, [randscale]
    vsubss xmm0, xmm0, [six]
    vmovss [rdi], xmm0
    add rdi, 4
    dec ecx
    jnz .sample
    mov [rng_state], eax
    ret

schedule:
    push rbx
    mov rsi, [arg_times]
    test rsi, rsi
    jz .regular
    lea rdi, [step_times]
    lea r8, [deltas]
    xor ecx, ecx
    mov ebx, 1001
.time:
    xor eax, eax
.digits:
    movzx edx, byte [rsi]
    sub edx, 48
    cmp edx, 9
    ja fatal
    imul eax, 10
    add eax, edx
    cmp eax, ebx
    jae fatal
    inc rsi
    cmp byte [rsi], ','
    je .emit
    cmp byte [rsi], 0
    jne .digits
.emit:
    test eax, eax
    jz fatal
    vcvtsi2ss xmm0, xmm0, eax
    vmovss [rdi + rcx*4], xmm0
    test ecx, ecx
    jz .first
    sub ebx, eax
    neg ebx
    vcvtsi2sd xmm0, xmm0, ebx
    vdivsd xmm0, xmm0, [thousand]
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss [r8 + rcx*4 - 4], xmm0
.first:
    mov ebx, eax
    inc ecx
    inc rsi
    cmp byte [rsi - 1], 0
    jne .time
    neg ebx
    vcvtsi2sd xmm0, xmm0, ebx
    vdivsd xmm0, xmm0, [thousand]
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss [r8 + rcx*4 - 4], xmm0
    mov [steps], ecx
    pop rbx
    ret
.regular:
    mov eax, [cfg_steps]
    test eax, eax
    jz fatal
    cmp eax, 1024
    ja fatal
    mov [steps], eax
    vmovsd xmm3, [one]
    mov rsi, [arg_shift]
    test rsi, rsi
    jz .grid
    vxorpd xmm3, xmm3, xmm3
    vmovsd xmm4, [one]
    xor ebx, ebx
    xor ecx, ecx
.parse:
    movzx eax, byte [rsi]
    inc rsi
    cmp eax, '.'
    jne .digit
    test ebx, ebx
    jnz fatal
    inc ebx
    jmp .parse
.digit:
    sub eax, 48
    cmp eax, 9
    ja fatal
    inc ecx
    cmp ecx, 12
    ja fatal
    vcvtsi2sd xmm0, xmm0, eax
    vfmadd132sd xmm3, xmm0, [ten]
    test ebx, ebx
    jz .next
    vmulsd xmm4, xmm4, [ten]
.next:
    cmp byte [rsi], 0
    jne .parse
    vdivsd xmm3, xmm3, xmm4
    vxorpd xmm0, xmm0, xmm0
    vucomisd xmm3, xmm0
    jne .grid
    vmovsd xmm3, [one]
.grid:
    xor ecx, ecx
    lea rdi, [step_times]
    lea rsi, [deltas]
    vmovsd xmm1, [one]
.loop:
    vmulsd xmm0, xmm1, [thousand]
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss [rdi + rcx*4], xmm0
    inc ecx
    mov eax, [steps]
    sub eax, ecx
    vcvtsi2sd xmm0, xmm0, eax
    vmulsd xmm0, xmm0, xmm3
    vcvtsi2sd xmm2, xmm2, ecx
    vaddsd xmm2, xmm2, xmm0
    vdivsd xmm0, xmm0, xmm2
    vsubsd xmm1, xmm0, xmm1
    vcvtsd2ss xmm1, xmm1, xmm1
    vmovss [rsi + rcx*4 - 4], xmm1
    vmovaps xmm1, xmm0
    cmp ecx, [steps]
    jb .loop
    cmp qword [arg_one_step], 0
    je .done
    mov dword [steps], 1
    mov dword [step_times], __float32__(500.0)
.done:
    pop rbx
    ret

; FNV-1a 64-bit hash over rdi (ptr), rsi (bytes) -> rax
fnv1a_64:
    mov rax, 0xcbf29ce484222325
    mov r8,  0x00000100000001b3
.loop:
    test rsi, rsi
    jz .done
    movzx ecx, byte [rdi]
    xor rax, rcx
    imul rax, r8
    inc rdi
    dec rsi
    jmp .loop
.done:
    ret

; ============================================================================
; UEFI Application Entry Point (Microsoft x64 ABI: rcx=ImageHandle, rdx=SystemTable)
; ============================================================================
%include "uefi/timing.asm"
efi_main:
%ifdef UEFI_BS
    ; Save MS x64 callee-saved registers & align stack
    push rbp
    push rbx
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 168                        ; 160B xmm6..xmm15 + 8B align (rsp % 16 == 0)
    movdqu [rsp +   0], xmm6
    movdqu [rsp +  16], xmm7
    movdqu [rsp +  32], xmm8
    movdqu [rsp +  48], xmm9
    movdqu [rsp +  64], xmm10
    movdqu [rsp +  80], xmm11
    movdqu [rsp +  96], xmm12
    movdqu [rsp + 112], xmm13
    movdqu [rsp + 128], xmm14
    movdqu [rsp + 144], xmm15

    ; Store UEFI handles & service tables
    mov [efi_image], rcx
    mov [efi_st], rdx
    mov rax, [rdx + 0x30]
    mov [efi_conin], rax
    mov rax, [rdx + 0x40]
    mov [efi_conout], rax
    mov rax, [rdx + 0x58]
    mov [efi_rs], rax
    mov rax, [rdx + 0x60]
    mov [efi_bs], rax

    ; Disable UEFI 5-minute watchdog timer immediately!
    sub rsp, 32
    mov rax, [efi_bs]
    xor ecx, ecx
    xor edx, edx
    xor r8d, r8d
    xor r9d, r9d
    call [rax + 0x100]                  ; SetWatchdogTimer(0, 0, 0, NULL)
    add rsp, 32

    ; Initialize COM1 serial port
    call com1_init
    lea rsi, [str_banner]
    call serial_str

%else
    and rsp,-16
    mov [efi_image],rcx
    mov [efi_st],rdx
    mov rax,[rdx+0x60]
    mov [efi_bs],rax
    call gp_prepare_boot
    call uefi_gop_init
    call exit_firmware
%endif
    ; Enable vector state before the shared inference path.
    call enable_avx
    test eax, eax
    jnz .avx_ok
    lea rsi, [str_no_avx]
    call serial_str
    jmp fatal
.avx_ok:
    ; Switch BSP to a dedicated 8 MiB stack (OVMF default stack is 128 KB,
    ; while conv2d_im2col allocates up to 4 MiB im2col scratch tiles on stack!)
    mov rsi, 0x800000                   ; 8 MiB
    call allocate_raw
    mov [bsp_stack], rax
    mov [bsp_orig_rsp], rsp
    lea rsp, [rax + 0x800000 - 16]      ; 16-byte aligned top of 8 MiB stack
    ; Probe AVX-VNNI (CPUID leaf 7, subleaf 1, EAX bit 4)
    xor eax, eax
    cpuid
    cmp eax, 7
    jb .no_vnni
    mov eax, 7
    mov ecx, 1
    cpuid
    bt eax, 4
    setc al
    movzx eax, al
    mov [has_vnni], eax
.no_vnni:
    lea rsi, [str_avx_ok]
    call serial_str
    mov eax, [has_vnni]
    call serial_dec
    lea rsi, [str_crlf]
    call serial_str

    ; Initialize GOP linear framebuffer & FAT32 root volume
%ifdef UEFI_BS
    call uefi_gop_init

%else
    call draw_header
    call ps2_init

%endif
    call clock_init
    call begin_run
    call uefi_fs_init
    ; Load optional \WAN.CFG (if absent, defaults apply: 832x480 F=3 4-step DMD2)
    lea rdi, [path_cfg]
    xor esi, esi
    call timed_load
    test rax, rax
    jz .cfg_defaults
    mov r12, rax
    mov r13, rdx
    lea rsi, [str_cfg_ok]
    call serial_str
    mov rdi, r12
    mov rsi, r13
    call parse_cfg
    mov rdi, r12
    mov rsi, r13
    call deallocate
    jmp .cfg_apply
.cfg_defaults:
    mov qword [arg_times], 0
    lea rax, [default_shift]
    mov [arg_shift], rax
.cfg_apply:
    ; Apply DMD / one_step flags from config
    mov eax, [cfg_dmd]
    mov [arg_dmd], rax
    mov eax, [cfg_one_step]
    mov [arg_one_step], rax
    test eax, eax
    jz .keep_times
    mov qword [arg_times], 0
.keep_times:
    ; If dmd=1 and no explicit times/shift/one_step, default to shift=5 (1000, 937.5, 833.3, 625)
    cmp qword [arg_times], 0
    jne .run_pipeline
    cmp qword [arg_shift], 0
    jne .run_pipeline
    cmp dword [cfg_dmd], 0
    je .run_pipeline
    cmp dword [cfg_one_step], 0
    jne .run_pipeline
    lea rax, [default_shift]
    mov [arg_shift], rax

.run_pipeline:
    ; Load \WAN.WBIN once (stays cached in RAM for instant R/1/2/3/S/P reruns!)
    cmp qword [wbin_ptr], 0
    jne .wbin_cached
    lea rdi, [hud_load]
    mov esi, 0x0038BDF8
    call gop_status_line
    lea rsi, [str_load_w]
    call serial_str
    lea rdi, [path_weights]
    mov esi, 1
    call timed_load
    test rax, rax
%ifndef UEFI_BS
    jz .missing_inputs
%else
    jz fatal
%endif
    mov [wbin_ptr], rax
    mov [wbin_size], rdx
    mov rax, rdx
    call serial_dec
    lea rsi, [str_bytes]
    call serial_str
.wbin_cached:
    mov r15, [wbin_ptr]
    mov r12, [wbin_size]

    ; Validate WAN.WBIN header & unpack model config
    mov rax, r15
    mov rdx, r12
    xor edi, edi
    call validate
    lea rsi, [r15 + 16]
    lea rdi, [dim]
    mov ecx, 4
    rep movsd
    add rsi, 8
    mov ecx, 3
    rep movsd
    mov eax, [dim]
    xor edx, edx
    div dword [heads]
    mov [hd], eax
    imul eax, [dim], 6
    mov [sixdim], eax

    ; Both weight allocations are resident before querying free memory.
    cmp dword [reseeded], 0
    jne .skip_start_menu
%macro load_decoder 4
    lea rdi, [%1]
    xor esi, esi
    call timed_load
    test rax, rax
    jz %%absent
    mov [%2 %+ _ptr], rax
    mov [%2 %+ _size], rdx
    mov edi, %3
    call validate
    lea rsi, [%4]
    call serial_str
    mov rax, [%2 %+ _size]
    call serial_dec
    lea rsi, [str_bytes]
    call serial_str
%%absent:
%endmacro
    load_decoder path_wan_vae, wan_vae, 4, str_load_v
    load_decoder path_taehv, taehv, 2, str_load_t
    mov rax, [wan_vae_ptr]
    or rax, [taehv_ptr]
%ifndef UEFI_BS
    jnz .inputs_ready
.missing_inputs:
    cmp dword [cfg_autotest],0
    jne fatal
    cmp qword [fb_base],0
    je fatal
    call uefi_start_menu
    jmp .missing_inputs
.inputs_ready:
%else
    jz fatal
%endif
    cmp dword [cfg_autotest], 0
    jne .skip_start_menu
    cmp dword [cfg_music], 0
    je .silent
    call hda_start
.silent:
    cmp dword [cfg_autostart], 0
    jne .skip_start_menu
    call uefi_start_menu
.skip_start_menu:

    ; Dimensions from WAN.CFG
%macro check_dimension 1
    mov eax, [%1]
    dec eax
    cmp eax, 8191
    ja fatal
%endmacro
    check_dimension cfg_frames
    check_dimension cfg_height
    check_dimension cfg_width
%unmacro check_dimension 1
    mov eax, [cfg_frames]
    mov [frames], eax
    mov eax, [cfg_height]
    mov [height], eax
    shr eax, 1
    jc fatal
    mov [grid_h], eax
    mov eax, [cfg_width]
    mov [pixels_w], eax
    shr eax, 1
    jc fatal
    mov [grid_w], eax

    mov eax, [frames]
    imul eax, [height]
    imul eax, [pixels_w]
    jo fatal
    cmp eax, 0x3ffffff
    ja fatal
    mov [volume], eax
    imul ecx, eax, 16
    mov [latent_count], ecx
    shr eax, 2
    mov [seq], eax
    imul eax, [dim]
    jo fatal
    mov [elements], eax
    mov eax, [length]
    imul eax, [dim]
    jo fatal
    imul eax, 4
    jo fatal
    mov [stride_kv], eax

    call schedule

    ; Allocate all Wan DiT activation & KV cache buffers (exact parity with start.asm)
    mov qword [trace], 0
    buffer latent,[latent_count]
    buffer pred,[latent_count]
    buffer prompt,[length],[textdim]
    buffer tokens,[elements]
    buffer query,[elements]
    buffer key,[elements]
    buffer value,[elements]
    mov esi, [elements]
    cmp esi, [freq]
    cmovb esi, [freq]
    call reserve
    mov [normalized], rax
    mov esi, [hidden]
    imul esi, [seq]
    jo fatal
    cmp esi, [elements]
    cmovb esi, [elements]
    mov eax, [stride_kv]
    shr eax, 2
    cmp esi, eax
    cmovb esi, eax
    call reserve
    mov [tmp], rax
    buffer context,[length],[dim]
    mov esi, [stride_kv]
    shr esi, 1
    mov eax, [layers]
    imul rsi, rax
    call reserve
    mov [cache], rax
    buffer embedding,[dim]
    buffer mods,[sixdim]
    buffer projection,[sixdim]

    mov rsi, [encoded_prompt]
    test rsi, rsi
    jz .file_prompt
    mov rcx, [encoded_size]
    mov rdi, [prompt]
    rep movsb
    jmp .noise_input
.file_prompt:
    ; Load \PROMPT.F32 into zero-filled [prompt]
    lea rsi, [str_load_p]
    call serial_str
    lea rdi, [path_prompt]
    xor esi, esi
    call timed_load
    test rax, rax
    jz fatal
    mov r12, rax
    mov r13, rdx
    mov rax, rdx
    call serial_dec
    lea rsi, [str_bytes]
    call serial_str
    ; Validate size multiple of textdim*4 and <= length*textdim*4
    mov rax, r13
    xor edx, edx
    imul ebx, [textdim], 4
    div rbx
    test edx, edx
    jnz fatal
    mov ebx, [length]
    cmp rax, rbx
    ja fatal
    mov rdi, [prompt]
    mov rsi, r12
    mov rcx, r13
    rep movsb
    mov rdi, r12
    mov rsi, r13
    call deallocate

.noise_input:
    ; Load optional \NOISE.F32 (bit-exact tests) or initialize PRNG normal noise
    mov eax, [cfg_seed]
    mov [rng_state], eax
    cmp dword [reseeded], 0
    jne .gen_noise
    lea rdi, [path_noise]
    xor esi, esi
    call timed_load
    test rax, rax
    jz .gen_noise
    mov r12, rax
    mov r13, rdx
    lea rsi, [str_load_n]
    call serial_str
    mov ecx, [latent_count]
    shl rcx, 2
    cmp r13, rcx
    je .noise_match
    mov rdi, r12
    mov rsi, r13
    call deallocate
    jmp .gen_noise
.noise_match:
    mov rdi, [latent]
    mov rsi, r12
    rep movsb
    mov rdi, r12
    mov rsi, r13
    call deallocate
    jmp .start_mp
.gen_noise:
    mov rdi, [latent]
    mov ecx, [latent_count]
    call fill_normal

.start_mp:
    mov edi, [cfg_threads]
    call uefi_pool_start

    ; Initialize progress bar total = steps * layers
    mov dword [prog_tick], 0
    mov dword [prog_step], 0
    mov dword [prog_blk], 0
    mov eax, [steps]
    imul eax, [layers]
    mov [prog_total], eax
    xor edi, edi
    mov esi, 0x0022C55E
    call gop_draw_progress

    lea rsi, [str_run_dit]
    call serial_str
    mov r15, [wbin_ptr]                 ; wan expects r15 = WAN.WBIN base!
    stamp dit_start
%ifdef UEFI_BS
    call wan
%else
    call gp_or_cpu
%endif
    stamp dit_end

    ; Retain the latent and cached model weights for playback and reruns.
    mov edi, 1
    call release
    call free_scratch

    ; Compute latent FNV-1a checksum before decode
    mov rdi, [latent]
    mov esi, [latent_count]
    shl rsi, 2
    call fnv1a_64
    mov r14, rax                        ; save lat_fnv64

    mov edi, 100
    mov esi, 0x00A855F7                 ; purple during VAE decode
    call gop_draw_progress
    cmp qword [wan_vae_ptr], 0
    jne .hud_wan_vae
    lea rdi, [hud_decode]
    mov esi, 0x00D8B4FE
    call gop_status_line
    lea rsi, [str_decode]
    call serial_str
    jmp .do_decode
.hud_wan_vae:
    lea rdi, [hud_decode_v]
    mov esi, 0x00D8B4FE
    call gop_status_line
    lea rsi, [str_decode_v]
    call serial_str
.do_decode:

    buffer rgb,[volume],768
    mov rdi, [taehv_ptr]
    mov rsi, [taehv_size]
    cmp qword [wan_vae_ptr], 0
    cmovne rdi, [wan_vae_ptr]
    cmovne rsi, [wan_vae_size]
    mov rdx, [latent]
    mov ecx, [height]
    mov r8, [rgb]
    mov r9d, [pixels_w]
    mov r10d, [frames]
    stamp vae_start
%ifdef UEFI_BS
    call decode_impl
%else
    call gp_or_cpu_vae
%endif
    stamp vae_end

    ; Firmware APs return to MP Services. Native workers wait for the next epoch.
    call uefi_pool_stop

    ; Compute RGB FNV-1a checksum
    imul eax, [pixels_w], 8
    imul ecx, [height], 8
    imul rax, rcx
    imul rax, 3
    imul edx, [frames], 4
    sub edx, 3
    imul rax, rdx
    shl rax, 2
    mov r12, rax                        ; total rgb bytes
    mov rdi, [rgb]
    mov rsi, r12
    call fnv1a_64
    mov r13, rax                        ; rgb_fnv64

    ; Print completion telemetry line to COM1
    lea rsi, [str_done]
    call serial_str
    imul eax, [frames], 4
    sub eax, 3
    call serial_dec
    lea rsi, [str_lat_fnv]
    call serial_str
    mov rax, r14
    call serial_hex
    lea rsi, [str_rgb_fnv]
    call serial_str
    mov rax, r13
    call serial_hex
    lea rsi, [str_crlf]
    call serial_str

%ifdef UEFI_BS
    ; Optional OUT.RGB dump to FAT32 for bit-exact parity testing
    cmp dword [cfg_dump_rgb], 0
    je .prepare_play
    lea rdi, [path_outrgb]
    mov rsi, [rgb]
    mov rdx, r12
    call uefi_write_file
    lea rsi, [str_wrote]
    call serial_str

%endif
.prepare_play:
    ; Convert float32 RGB -> 32-bit packed GOP frames, then free float buffers
    call prepare_fb_frames
    xor edi, edi
    call release
    call free_scratch

    ; Clear progress bar track & show playback controls footer
    xor edi, edi
    mov esi, [fb_height]
    sub esi, 96
    js .no_clr
    mov edx, [fb_width]
    mov ecx, 96
    mov r8d, 0x000D1117
    call gop_fill_rect
    lea rdi, [hud_play]
    mov esi, 0x0094A3B8
    call gop_status_line
.no_clr:

    stamp draw_start
    xor edi,edi
    call gop_blit_frame
    sfence
    stamp draw_end
    call timings
    ; Autotest mode: display frame 0, pause briefly, and power off cleanly
    cmp dword [cfg_autotest], 0
    je .live_loop
    xor edi, edi
    call gop_blit_frame
%ifdef UEFI_BS
    sub rsp, 32
    mov rax, [efi_bs]
    mov ecx, 100000                     ; 100 ms
    call [rax + 0xF8]                   ; Stall
    add rsp, 32
%else
    mov eax,100000
    call delay_us
%endif
    jmp uefi_shutdown

.live_loop:
    lea rsi, [str_play]
    call serial_str
    xor r12d, r12d                      ; current frame idx
    xor r13d, r13d                      ; paused flag (0 = playing)
.play_tick:
%ifndef UEFI_BS
    call ticks
    mov [frame_start],rax
%endif
    mov edi, r12d
    call gop_blit_frame
    ; Poll keyboard via ConIn->ReadKeyStroke
%ifdef UEFI_BS
    sub rsp, 48
    mov rax, [efi_conin]
    test rax, rax
    jz .no_key
    mov rcx, rax
    lea rdx, [rsp + 32]                 ; EFI_INPUT_KEY (ScanCode:u16, UnicodeChar:u16)
    call [rax + 0x08]                   ; ReadKeyStroke
    test rax, rax
    jnz .no_key
    movzx eax, word [rsp + 32]          ; ScanCode
    movzx edx, word [rsp + 34]          ; UnicodeChar
    add rsp, 48
%else
    call ps2_key
    jc .sleep_frame
%endif
    cmp eax, 0x17                       ; SCAN_ESC
    je uefi_shutdown
    cmp eax, 0x03                       ; SCAN_RIGHT -> next frame (paused)
    jne .chk_left
    mov r13d, 1
    inc r12d
    cmp r12d, [vid_t]
    jb .sleep_frame
    xor r12d, r12d
    jmp .sleep_frame
.chk_left:
    cmp eax, 0x04                       ; SCAN_LEFT -> prev frame (paused)
    jne .chk_char_key
    mov r13d, 1
    dec r12d
    jns .sleep_frame
    mov r12d, [vid_t]
    dec r12d
    jmp .sleep_frame
.chk_char_key:
    cmp edx, 'm'
    je .mute
    cmp edx, 'M'
    jne .quit_key
.mute:
    call hda_toggle
    jmp .sleep_frame
.quit_key:
    cmp edx, 'q'
    je uefi_shutdown
    cmp edx, 'Q'
    je uefi_shutdown
    cmp edx, ' '
    jne .chk_r
    xor r13d, 1
    lea rsi,[pause_msg]
    call serial_str
    jmp .sleep_frame
.chk_r:
    cmp edx, '['
    je .choose_frames
    cmp edx, ']'
    jne .other_keys
.choose_frames:
    lea rsi, [frame_choices]
    xor ecx, ecx
.find_frames:
    movzx eax, byte [rsi+rcx]
    cmp eax, [cfg_frames]
    je .change_frames
    inc ecx
    cmp ecx, 5
    jb .find_frames
    xor ecx, ecx
.change_frames:
    inc ecx
    cmp edx, ']'
    je .wrap
    sub ecx, 2
    jns .wrap
    mov ecx, 4
.wrap:
    cmp ecx, 5
    jb .set_frames
    xor ecx, ecx
.set_frames:
    movzx eax, byte [rsi+rcx]
    mov [cfg_frames], eax
    xor edi, edi
    call ram_budget_ok
    test eax, eax
    jz .reject
    lea rsi, [str_frame_choice]
    call serial_str
    mov eax, [cfg_frames]
    call serial_dec
    lea rsi, [str_crlf]
    call serial_str
    jmp .do_reseed
.other_keys:
    cmp edx, 'r'
    je .do_reseed
    cmp edx, 'R'
    je .do_reseed
    cmp edx, '1'
    je .res_240
    cmp edx, '2'
    je .res_320
    cmp edx, '3'
    je .res_480
    cmp edx, 's'
    je .toggle_steps
    cmp edx, 'S'
    je .toggle_steps
    cmp edx, 'p'
    je .do_prompt
    cmp edx, 'P'
    je .do_prompt
    cmp edx, 13                         ; Enter opens prompt bar
    jne .sleep_frame
.do_prompt:
    call uefi_prompt_input
    test eax, eax
    jz .sleep_frame
    call begin_run
    call encode_input
    test eax, eax
    jnz .do_reseed
    mov qword [t5_start], 0
    mov qword [t5_end], 0
    lea rsi, [str_t5_error]
    call serial_str
    lea rdi, [str_t5_error]
    mov esi, 0x00FF8080
    call gop_status_line
    jmp .sleep_frame
.res_240:
    mov dword [cfg_height], 30
    mov dword [cfg_width], 52
    jmp .preset
.res_320:
    mov dword [cfg_height], 40
    mov dword [cfg_width], 64
    jmp .preset
.res_480:
    mov dword [cfg_height], 60
    mov dword [cfg_width], 104
.preset:
    xor edi, edi
    call ram_budget_ok
    test eax, eax
    jnz .do_reseed
.reject:
    mov eax, [frames]
    mov [cfg_frames], eax
    mov eax, [height]
    mov [cfg_height], eax
    mov eax, [pixels_w]
    mov [cfg_width], eax
    lea rsi, [ram_warning]
    call serial_str
    jmp .sleep_frame
.toggle_steps:
    mov qword [arg_one_step], 0
    xor dword [turbo_mode], 1
    cmp dword [turbo_mode], 0
    je .steps_4
    lea rax, [turbo_times]
    mov [arg_times], rax
    jmp .do_reseed
.steps_4:
    mov qword [arg_times], 0
    mov dword [cfg_steps], 4
    cmp qword [arg_shift], 0
    jne .do_reseed
    lea rax, [default_shift]
    mov [arg_shift], rax
.do_reseed:
    mov dword [reseeded], 1
    cmp qword [t5_end],0
    jne .keep_time
    call begin_run
.keep_time:
    mov rdi, [fb_frames]
    mov rsi, [fb_frames_sz]
    call deallocate
    mov qword [fb_frames], 0
    inc dword [cfg_seed]
    ; Clear viewport area cleanly before rerun
    xor edi, edi
    mov esi, 64
    mov edx, [fb_width]
    mov ecx, [fb_height]
    sub ecx, 64
    mov r8d, 0x000D1117
    call gop_fill_rect
    lea rsi, [str_reseed]
    call serial_str
    mov eax, [cfg_seed]
    call serial_dec
    lea rsi, [str_crlf]
    call serial_str
    jmp .run_pipeline
.no_key:
    add rsp, 48
.sleep_frame:
%ifdef UEFI_BS
    ; 16 fps = 62,500 microseconds per frame
    sub rsp, 32
    mov rax, [efi_bs]
    mov ecx, 62500
    call [rax + 0xF8]                   ; BootServices->Stall(62500)
    add rsp, 32
%else
    call wait_frame
%endif
    test r13d, r13d
    jnz .play_tick
    inc r12d
    cmp r12d, [vid_t]
    jb .play_tick
    xor r12d, r12d
    jmp .play_tick

section .text
free_scratch:
    sub rsp, 8
    ; Free persistent gemm_i8 & FlashAttention KV scratch buffers if allocated
    cmp qword [i8_buf], 0
    je .i8_freed
    mov rdi, [i8_buf]
    mov rsi, [i8_cap]
    call deallocate
    mov qword [i8_buf], 0
    mov qword [i8_cap], 0
.i8_freed:
    cmp qword [att_kv_buf], 0
    je .kv_freed
    mov rdi, [att_kv_buf]
    mov rsi, [att_kv_cap]
    call deallocate
    mov qword [att_kv_buf], 0
    mov qword [att_kv_cap], 0
.kv_freed:

    add rsp, 8
    ret

; Commit a new context only after successful encoding. Keep it across reseeds.
encode_input:
    save
    lea rdi, [path_umt5]
    mov esi, 1
    call timed_load
    test rax, rax
    jz .done
    mov r12, rax
    mov r13, rdx
    xor ebx, ebx
    cmp rdx, 128
    jb .free
    mov eax, [textdim]
    cmp [r12+16], eax
    jne .free
    imul eax, [length]
    shl rax, 2
    mov r14, rax
    mov rsi, rax
    call allocate
    mov r15, rax
    mov edi, [cfg_threads]
    call uefi_pool_start
    mov rdi, r12
    mov rsi, r13
    lea rdx, [prompt_text]
    mov ecx, [prompt_len]
    mov r8, r15
    mov r9d, [length]
    stamp t5_start
    call umt5_encode
    stamp t5_end
    mov ebx, eax
    call uefi_pool_stop
    mov rdi, r15
    mov rsi, r14
    test ebx, ebx
    jz .discard
    xchg rdi, [encoded_prompt]
    xchg rsi, [encoded_size]
    test rdi, rdi
    jz .free
.discard:
    call deallocate
.free:
    mov rdi, r12
    mov rsi, r13
    call deallocate
    mov eax, ebx
.done:
    restore
