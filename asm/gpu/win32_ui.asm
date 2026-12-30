; Unified Win32 x86-64 Assembly UI for wan_gpu.exe (--ui).
; Shares asm/ui_draw.inc, asm/uefi/uefi_demo.asm (3D tunnel + torus + copperbars + scroller)
; and asm/uefi/uefi_tracker.asm (5-channel ProTracker .MOD synth) with OS-free BOOTX64.EFI.
; Zero static imports beyond kernel32.dll: user32.dll, gdi32.dll, winmm.dll loaded dynamically.

default rel

UI_W            equ 1280
UI_H            equ 720
UI_FB_PIXELS    equ UI_W * UI_H
UI_FB_BYTES     equ UI_FB_PIXELS * 4
UI_PCM_MAX      equ 44100 * 30 * 4

UI_STATE_MENU   equ 0
UI_STATE_GEN    equ 1
UI_STATE_PLAY   equ 2

WS_OVERLAPPED_UI equ 0x00CA0000         ; WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX
CW_USEDEFAULT   equ 0x80000000
SW_SHOWNOACTIVATE equ 4
SW_SHOW         equ 5
PM_REMOVE       equ 1
SRCCOPY         equ 0x00CC0020
WM_DESTROY      equ 0x0002
WM_CLOSE        equ 0x0010
WM_ERASEBKGND   equ 0x0014
WM_KEYDOWN      equ 0x0100

VK_RETURN       equ 0x0D
VK_ESCAPE       equ 0x1B
VK_SPACE        equ 0x20
VK_LEFT         equ 0x25
VK_RIGHT        equ 0x27
VK_1            equ 0x31
VK_2            equ 0x32
VK_3            equ 0x33
VK_M            equ 0x4D
VK_Q            equ 0x51
VK_R            equ 0x52
VK_S            equ 0x53
VK_LBRACKET     equ 0xDB
VK_RBRACKET     equ 0xDD

%macro uicall 1
 push rbp
 mov rbp, rsp
 and rsp, -16
 sub rsp, 32
 vzeroupper
 call [%1]
 mov rsp, rbp
 pop rbp
%endmacro

section .rodata
ui_dll_user32:  db "user32.dll",0
ui_dll_gdi32:   db "gdi32.dll",0
ui_dll_winmm:   db "winmm.dll",0

ui_user32_names:
 db "RegisterClassExA",0
 db "CreateWindowExA",0
 db "AdjustWindowRectEx",0
 db "ShowWindow",0
 db "UpdateWindow",0
 db "PeekMessageA",0
 db "TranslateMessage",0
 db "DispatchMessageA",0
 db "DefWindowProcA",0
 db "GetDC",0
 db "ReleaseDC",0
 db "DestroyWindow",0
 db 0

ui_gdi32_names:
 db "StretchDIBits",0
 db 0

ui_winmm_names:
 db "waveOutOpen",0
 db "waveOutPrepareHeader",0
 db "waveOutUnprepareHeader",0
 db "waveOutWrite",0
 db "waveOutReset",0
 db "waveOutClose",0
 db "waveOutSetVolume",0
 db "waveOutGetPosition",0
 db "waveOutPause",0
 db "waveOutRestart",0
 db 0

ui_wnd_class:   db "WanAsmUnifiedUI",0
ui_wnd_title:   db "WAN.ASM - Pure x86-64 + PTX Video Diffusion (Native Win64 GPU)",0
ui_default_mod: db "examples/hypernova.mod",0
ui_turbo_times: db "1000,522",0
ui_bgra_ext:    db ".bgra",0
ui_pcm_ext:     db ".pcm",0
str_crlf:       db 13,10,0

ui_str_wan:     db "WAN.ASM  ",0
ui_str_fallback_gpu: db "CUDA GPU",0
ui_str_native:  db "  PURE X86-64 + PTX",0
ui_str_rt_tag:  db "  LIVE GPU RUN",0
ui_str_time:    db "TIME ",0
ui_str_sec:     db "S",0
ui_str_gen_in:  db "  GENERATED IN ",0
ui_str_res:     db "RES ",0
ui_str_x:       db "X",0
ui_str_fr:      db "  FRAMES ",0
ui_str_st:      db "  STEPS ",0
ui_str_sd:      db "  SEED ",0
ui_str_prompt:  db "PROMPT: ",0
ui_str_menu_keys: db "ENTER:RUN  123:RES  []:FRAMES  S:STEPS  R:SEED  M:MUTE  Q:EXIT",0
ui_str_no_w:    db "DEMO MODE  PASS --WEIGHTS TO GENERATE ON GPU  M:MUTE  Q:EXIT",0
ui_str_play_keys: db "SPACE:PAUSE  ARROWS:SCRUB  R:RESEED  M:MUTE  ESC:EXIT",0
ui_str_ph0:     db "INITIALIZING CUDA CONTEXT AND WEIGHTS...",0
ui_str_ph1:     db "ENCODING TEXT PROMPT WITH UMT5 Q4...",0
ui_str_ph2:     db "UPLOADING WAN 2.1 1.3B FP16 WEIGHTS TO VRAM...",0
ui_str_ph3:     db "DIFFUSION  WAN 2.1 1.3B FP16  STEP ",0
ui_str_ph4:     db "DECODING 3D WAN2.1 CAUSAL VAE ON GPU...",0
ui_str_ph5:     db "FINALIZING VIDEO FRAMES...",0
ui_str_prev_hdr: db "LIVE TAEHV PREVIEW  STEP ",0
ui_str_slash:   db "/",0
ui_str_frame:   db "FRAME ",0
ui_str_fps16:   db "  16 FPS",0
ui_str_paused:  db "  PAUSED",0
ui_str_muted:   db "  [MUTED]",0
ui_str_rec:     db "  [REC]",0

ui_frame_choices: db 3, 5, 9, 13, 21
align 4
ui_f255:        dd 255.0
ui_fhalf:       dd 0.5
ui_fzero:       dd 0.0
ui_fone:        dd 1.0

section .data
cfg_intro:      dd 1
tsc_ms:         dq 1000
ui_cfg_w:       dd 104                  ; latent W (832 px)
ui_cfg_h:       dd 60                   ; latent H (480 px)
ui_cfg_f:       dd 21                   ; latent T (81 frames)
ui_cfg_steps:   dd 4
ui_cfg_seed:    dd 1337
ui_rec_fd:      dq -1

section .bss
alignb 8
; Shared framebuffer variables required by ui_draw.inc and uefi_demo.asm
fb_base:        resq 1
fb_width:       resd 1
fb_height:      resd 1
fb_stride:      resd 1
fb_format:      resd 1                  ; 1 = BGRX (matches Win32 32-bit BI_RGB DIB)

; Dynamic Win32 API tables
ui_user32_ptrs:
p_RegisterClassExA:   resq 1
p_CreateWindowExA:    resq 1
p_AdjustWindowRectEx: resq 1
p_ShowWindow:         resq 1
p_UpdateWindow:       resq 1
p_PeekMessageA:       resq 1
p_TranslateMessage:   resq 1
p_DispatchMessageA:   resq 1
p_DefWindowProcA:     resq 1
p_GetDC:              resq 1
p_ReleaseDC:          resq 1
p_DestroyWindow:      resq 1

ui_gdi32_ptrs:
p_StretchDIBits:      resq 1

ui_winmm_ptrs:
p_waveOutOpen:           resq 1
p_waveOutPrepareHeader:  resq 1
p_waveOutUnprepareHeader: resq 1
p_waveOutWrite:          resq 1
p_waveOutReset:          resq 1
p_waveOutClose:          resq 1
p_waveOutSetVolume:      resq 1
p_waveOutGetPosition: resq 1
p_waveOutPause: resq 1
p_waveOutRestart: resq 1
ui_mm_time: resd 3
ui_synth_pause: resd 1
ui_last_frame: resq 1

; Window & GDI state
ui_hwnd:        resq 1
ui_hdc:         resq 1
ui_wndclass:    resb 80
ui_msg:         resb 64
ui_rect:        resd 4
ui_bmi:         resb 44                 ; BITMAPINFOHEADER (40B) + 4B pad

; Audio state
ui_hwave:       resq 1
ui_pcm_buf:     resq 1
ui_wfx:         resb 20                 ; WAVEFORMATEX (18B)
alignb 8
ui_whdr:        resb 48                 ; WAVEHDR (48B on x64)
ui_muted:       resd 1
ui_audio_ok:    resd 1

; Input ring buffer (written by WndProc, drained by main loop)
ui_keys:        resd 16
ui_key_head:    resd 1
ui_key_tail:    resd 1
ui_quit:        resd 1

; UI state machine & cross-thread progress
ui_state:       resd 1                  ; 0=MENU, 1=GEN, 2=PLAY
ui_phase:       resd 1                  ; 0..5
ui_pct:         resd 1                  ; 0..100
ui_step_cur:    resd 1
ui_step_tot:    resd 1
ui_demo_warn:   resd 1
ui_start_us:    resq 1
ui_gen_start_us: resq 1
ui_gen_total_ms: resq 1
ui_worker_h:    resq 1
ui_orig_times:  resq 1
ui_dev_tmp:     resd 1

; Live step preview buffer (BGRX)
ui_prev_buf:    resq 1
ui_prev_cap:    resq 1
ui_prev_w:      resd 1
ui_prev_h:      resd 1
ui_prev_step:   resd 1
ui_prev_gen:    resd 1

; Final playback frames buffer (T_vid * W_vid * H_vid * 4 BGRX)
ui_frames_buf:  resq 1
ui_frames_cap:  resq 1
ui_vid_w:       resd 1
ui_vid_h:       resd 1
ui_vid_t:       resd 1
ui_frames_ready: resd 1
ui_play_idx:    resd 1
ui_play_paused: resd 1
ui_play_loops:  resd 1
ui_play_next_us: resq 1

; Pixel-exact recorder (--ui-record <prefix>)
ui_rec_active:  resd 1
ui_rec_frames:  resq 1
ui_rec_next_us: resq 1
ui_rec_path:    resb 512

; Formatting scratch buffers
ui_gpu_upper:   resb 64
ui_prompt_upper: resb 96
ui_line_buf:    resb 256
ui_line_buf2:   resb 256
ui_s_f:         resb 16
ui_s_h:         resb 16
ui_s_w:         resb 16
ui_s_steps:     resb 16
ui_s_seed:      resb 16

section .text
; ---------------------------------------------------------------------------
; Minimal shims expected by asm/uefi/uefi_demo.asm
; ---------------------------------------------------------------------------
ticks:
 jmp now

allocate_raw:
 jmp allocate

serial_str:
 ret

serial_dec:
 ret

; ---------------------------------------------------------------------------
; String / number formatting helpers (SysV ABI)
; ---------------------------------------------------------------------------
; Append NUL-terminated string rsi -> rdi, return updated rdi
ui_append_str:
 lodsb
 test al, al
 jz .done
 stosb
 jmp ui_append_str
.done:
 ret

; Append uppercase/sanitized string rsi -> rdi, max ecx chars
ui_append_upper_n:
 test ecx, ecx
 jz .done
.loop:
 lodsb
 test al, al
 jz .done
 cmp al, 'a'
 jb .keep
 cmp al, 'z'
 ja .keep
 sub al, 32
.keep:
 stosb
 dec ecx
 jnz .loop
.done:
 ret

; Append unsigned 32-bit eax as decimal -> rdi, return updated rdi
ui_append_uint:
 push rbx
 push rdx
 mov ecx, 10
 xor ebx, ebx
.div:
 xor edx, edx
 div ecx
 add dl, '0'
 push rdx
 inc ebx
 test eax, eax
 jnz .div
.pop:
 pop rdx
 mov [rdi], dl
 inc rdi
 dec ebx
 jnz .pop
 pop rdx
 pop rbx
 ret

; Append milliseconds rax as "XX.XS" -> rdi
ui_append_tenths_s:
 push rbx
 push rdx
 xor edx, edx
 mov ecx, 100
 div rcx                                ; rax = tenths of a second
 xor edx, edx
 mov ecx, 10
 div rcx                                ; rax = whole seconds, edx = tenths (0..9)
 push rdx
 call ui_append_uint
 mov byte [rdi], '.'
 inc rdi
 pop rdx
 add dl, '0'
 mov [rdi], dl
 inc rdi
 mov byte [rdi], 'S'
 inc rdi
 pop rdx
 pop rbx
 ret

; Format unsigned eax into NUL-terminated buffer rdi
ui_fmt_uint_z:
 call ui_append_uint
 mov byte [rdi], 0
 ret

; ---------------------------------------------------------------------------
; Dynamic DLL loader: rsi=dll_name, rdi=names_list, rbx=ptr_table -> eax (0=ok)
; ---------------------------------------------------------------------------
ui_resolve_dll:
 save
 mov r12, rdi
 mov r13, rbx
 mov rcx, rsi
 win LoadLibraryA
 test rax, rax
 jz .fail
 mov r14, rax
.loop:
 cmp byte [r12], 0
 je .ok
 mov rcx, r14
 mov rdx, r12
 win GetProcAddress
 test rax, rax
 jz .fail
 mov [r13], rax
 add r13, 8
.skip:
 inc r12
 cmp byte [r12 - 1], 0
 jne .skip
 jmp .loop
.ok:
 xor eax, eax
 restore
.fail:
 mov eax, 1
 restore

; ---------------------------------------------------------------------------
; Win32 Window Procedure (Windows x64 ABI: rcx=hwnd, edx=msg, r8=wParam, r9=lParam)
; Only touches volatile Win64 regs (rax, r10, r11).
; ---------------------------------------------------------------------------
win32_ui_wndproc:
 cmp edx, WM_CLOSE
 je .quit
 cmp edx, WM_DESTROY
 je .quit
 cmp edx, WM_ERASEBKGND
 je .erase
 cmp edx, WM_KEYDOWN
 je .keydown
 jmp [p_DefWindowProcA]
.quit:
 mov dword [ui_quit], 1
 xor eax, eax
 ret
.erase:
 mov eax, 1
 ret
.keydown:
 mov eax, [ui_key_tail]
 mov r10d, eax
 inc r10d
 and r10d, 15
 cmp r10d, [ui_key_head]
 je .key_done
 lea r11, [ui_keys]
 mov [r11 + rax*4], r8d
 mov [ui_key_tail], r10d
.key_done:
 xor eax, eax
 ret

; Pop key from ring buffer -> eax (0 if empty)
ui_pop_key:
 mov eax, [ui_key_head]
 cmp eax, [ui_key_tail]
 je .empty
 lea rcx, [ui_keys]
 mov edx, [rcx + rax*4]
 inc eax
 and eax, 15
 mov [ui_key_head], eax
 mov eax, edx
 ret
.empty:
 xor eax, eax
 ret

; ---------------------------------------------------------------------------
; Probe GPU device name once (without creating a CUDA context)
; ---------------------------------------------------------------------------
ui_probe_gpu_name:
 save
 xor edi, edi
 call cuInit
 test eax, eax
 jnz .fallback
 lea rdi, [ui_dev_tmp]
 xor esi, esi
 call cuDeviceGet
 test eax, eax
 jnz .fallback
 lea rdi, [name_buf]
 mov esi, 255
 mov edx, [ui_dev_tmp]
 call cuDeviceGetName
 test eax, eax
 jnz .fallback
 lea rsi, [name_buf]
 lea rdi, [ui_gpu_upper]
 mov ecx, 36
 call ui_append_upper_n
 mov byte [rdi], 0
 restore
.fallback:
 lea rsi, [ui_str_fallback_gpu]
 lea rdi, [ui_gpu_upper]
 call ui_append_str
 mov byte [rdi], 0
 restore

; ---------------------------------------------------------------------------
; Tracker audio init / mute / close (5-channel .MOD -> winmm waveOut loop)
; ---------------------------------------------------------------------------
ui_audio_init:
 save
 cmp qword [arg_synth],0
 je .file
 lea rax,[telem_pcm]
 mov [ui_pcm_buf],rax
 jmp .play
.file:
 mov rsi, [arg_music]
 test rsi, rsi
 jnz .check_file
 lea rsi, [ui_default_mod]
.check_file:
 mov rdi, rsi
 call file_exists
 test rax, rax
 jnz .done
 mov rsi, rdi
 call map_file                          ; rax=ptr, rdx=size
 mov r12, rax
 mov r13, rdx
 mov rsi, UI_PCM_MAX
 call allocate
 mov [ui_pcm_buf], rax
 mov rdi, rax
 mov rsi, r12
 mov rdx, r13
 call tracker_render
 mov rdi, r12
 call unmap
.play:
 cmp dword [pcm_bytes], 0
 je .done
 cmp qword [p_waveOutOpen], 0
 je .done

 ; Fill WAVEFORMATEX (44100 Hz, 16-bit stereo PCM)
 lea rdi, [ui_wfx]
 mov word [rdi + 0], 1                  ; WAVE_FORMAT_PCM
 mov word [rdi + 2], 2                  ; nChannels
 mov dword [rdi + 4], 44100             ; nSamplesPerSec
 mov dword [rdi + 8], 176400            ; nAvgBytesPerSec
 mov word [rdi + 12], 4                 ; nBlockAlign
 mov word [rdi + 14], 16                ; wBitsPerSample
 mov word [rdi + 16], 0                 ; cbSize

 ; waveOutOpen(&ui_hwave, WAVE_MAPPER, &ui_wfx, 0, 0, 0)
 push rbp
 mov rbp, rsp
 and rsp, -16
 sub rsp, 64
 lea rcx, [ui_hwave]
 mov edx, 0xFFFFFFFF
 lea r8, [ui_wfx]
 xor r9d, r9d
 mov qword [rsp + 32], 0
 mov qword [rsp + 40], 0
 vzeroupper
 call [p_waveOutOpen]
 mov rsp, rbp
 pop rbp
 test eax, eax
 jnz .no_dev

 ; Fill WAVEHDR (48 bytes on x64)
 lea rdi, [ui_whdr]
 mov rax, [ui_pcm_buf]
 mov [rdi + 0], rax                     ; lpData
 mov eax, [pcm_bytes]
 mov [rdi + 8], eax                     ; dwBufferLength
 mov dword [rdi + 12], 0                ; dwBytesRecorded
 mov qword [rdi + 16], 0                ; dwUser
 mov dword [rdi + 24], 12               ; WHDR_BEGINLOOP | WHDR_ENDLOOP
 mov dword [rdi + 28], 0xFFFFFFFF       ; dwLoops (infinite)
 mov qword [rdi + 32], 0
 mov qword [rdi + 40], 0

 mov rcx, [ui_hwave]
 lea rdx, [ui_whdr]
 mov r8d, 48
 uicall p_waveOutPrepareHeader
 test eax, eax
 jnz .close_err

 or dword [ui_whdr + 24], 12            ; ensure loop flags preserved
 mov dword [ui_whdr + 28], 0xFFFFFFFF
 mov rcx, [ui_hwave]
 lea rdx, [ui_whdr]
 mov r8d, 48
 uicall p_waveOutWrite
 test eax, eax
 jnz .close_err
 mov dword [ui_audio_ok], 1
 jmp .done

.close_err:
 mov rcx, [ui_hwave]
 uicall p_waveOutClose
.no_dev:
 mov qword [ui_hwave], 0
.done:
 restore

ui_audio_toggle_mute:
 save
 xor dword [ui_muted], 1
 cmp qword [ui_hwave], 0
 je .done
 mov edx, 0xFFFFFFFF
 cmp dword [ui_muted], 0
 je .apply
 xor edx, edx
.apply:
 mov rcx, [ui_hwave]
 uicall p_waveOutSetVolume
.done:
 restore

ui_audio_close:
 save
 mov rcx, [ui_hwave]
 test rcx, rcx
 jz .done
 uicall p_waveOutReset
 mov rcx, [ui_hwave]
 lea rdx, [ui_whdr]
 mov r8d, 48
 uicall p_waveOutUnprepareHeader
 mov rcx, [ui_hwave]
 uicall p_waveOutClose
 mov qword [ui_hwave], 0
.done:
 restore

; ---------------------------------------------------------------------------
; Recorder (--ui-record <prefix>): streams 30 fps BGRA frames + synced PCM
; ---------------------------------------------------------------------------
ui_rec_open:
 save
 mov rsi, [arg_ui_record]
 test rsi, rsi
 jz .done
 lea rdi, [ui_rec_path]
 call ui_append_str
 lea rsi, [ui_bgra_ext]
 call ui_append_str
 mov byte [rdi], 0
 lea rsi, [ui_rec_path]
 call create_file                       ; returns HANDLE in rdi
 mov [ui_rec_fd], rdi
 mov dword [ui_rec_active], 1
 mov qword [ui_rec_frames], 0
 call now
 mov [ui_rec_next_us], rax
.done:
 restore

ui_rec_tick:
 save
 cmp dword [ui_rec_active], 0
 je .done
 call now
 mov r12, rax
 mov r13d, 4                            ; max 4 catchup frames per tick (prevents slow-disk spiral)
.catchup:
 cmp r12, [ui_rec_next_us]
 jb .done
 add qword [ui_rec_next_us], 33333
 mov rdi, [ui_rec_fd]
 mov rsi, [fb_base]
 mov rdx, UI_FB_BYTES
 call write_all
 inc qword [ui_rec_frames]
 dec r13d
 jnz .catchup
 ; Still behind after 4 frames (slow I/O): resync clock instead of starving UI loop
 cmp r12, [ui_rec_next_us]
 jb .done
 lea rax, [r12 + 33333]
 mov [ui_rec_next_us], rax
.done:
 restore

ui_rec_close:
 save
 cmp dword [ui_rec_active], 0
 je .done
 mov dword [ui_rec_active], 0
 mov rdi, [ui_rec_fd]
 cmp rdi, -1
 je .pcm
 call close_file
 mov qword [ui_rec_fd], -1
.pcm:
 mov rax, [ui_rec_frames]
 test rax, rax
 jz .done
 mov ebx, [pcm_bytes]
 test ebx, ebx
 jz .done
 mov r13, [ui_pcm_buf]
 test r13, r13
 jz .done
 ; Exact synced PCM length: rec_frames * (44100/30) * 4 = rec_frames * 5880
 imul r12, rax, 5880
 mov rsi, [arg_ui_record]
 lea rdi, [ui_rec_path]
 call ui_append_str
 lea rsi, [ui_pcm_ext]
 call ui_append_str
 mov byte [rdi], 0
 lea rsi, [ui_rec_path]
 call create_file
 mov r14, rdi
.write_loop:
 test r12, r12
 jz .close_pcm
 mov rdx, rbx
 cmp r12, rdx
 cmovb rdx, r12
 mov r15, rdx
 mov rdi, r14
 mov rsi, r13
 call write_all
 sub r12, r15
 jmp .write_loop
.close_pcm:
 mov rdi, r14
 call close_file
.done:
 restore

; ---------------------------------------------------------------------------
; FP32 planar RGB [3, H, W] (0..1) -> packed 32-bit BGRX [H, W]
; rsi = src fp32, rdi = dst u32, ecx = W*H pixels
; ---------------------------------------------------------------------------
ui_convert_fp32_frame:
 save
 mov r12, rcx                           ; pixels_per_frame
 mov r13, rsi                           ; R plane
 lea r8, [r13 + r12*4]                  ; G plane
 lea r9, [r13 + r12*8]                  ; B plane
 mov r14, rdi
 vmovss xmm5, [ui_f255]
 vmovss xmm6, [ui_fhalf]
 vmovss xmm3, [ui_fzero]
 vmovss xmm4, [ui_fone]
 xor ecx, ecx
.pix:
 ; R
 vmovss xmm0, [r13 + rcx*4]
 vmaxss xmm0, xmm0, xmm3
 vminss xmm0, xmm0, xmm4
 vfmadd213ss xmm0, xmm5, xmm6
 vcvttss2si eax, xmm0
 shl eax, 16
 ; G
 vmovss xmm1, [r8 + rcx*4]
 vmaxss xmm1, xmm1, xmm3
 vminss xmm1, xmm1, xmm4
 vfmadd213ss xmm1, xmm5, xmm6
 vcvttss2si edx, xmm1
 shl edx, 8
 or eax, edx
 ; B
 vmovss xmm2, [r9 + rcx*4]
 vmaxss xmm2, xmm2, xmm3
 vminss xmm2, xmm2, xmm4
 vfmadd213ss xmm2, xmm5, xmm6
 vcvttss2si edx, xmm2
 or eax, edx
 mov [r14 + rcx*4], eax
 inc rcx
 cmp rcx, r12
 jb .pix
 restore

; ---------------------------------------------------------------------------
; Blit BGRX image into [fb_base] with nearest-neighbor scaling
; rdi = src_bgrx, esi = src_w, edx = src_h, ecx = dst_x, r8d = dst_y, r9d = dst_w, eax = dst_h
; ---------------------------------------------------------------------------
ui_blit_scaled:
 save
 mov r12, rdi                           ; src_bgrx
 mov r13d, esi                          ; src_w
 mov r14d, edx                          ; src_h
 mov r15d, ecx                          ; dst_x
 mov ebx, r8d                           ; dst_y
 mov ebp, r9d                           ; dst_w
 push rax                               ; [rsp] = dst_h
 xor r10d, r10d                         ; dy = 0..dst_h-1
.row:
 cmp r10d, [rsp]
 jae .done
 ; sy = dy * src_h / dst_h
 mov eax, r10d
 imul eax, r14d
 xor edx, edx
 div dword [rsp]
 imul rax, r13                          ; sy * src_w
 lea rsi, [r12 + rax*4]                 ; src row ptr
 ; dst row ptr = fb_base + ((dst_y + dy) * fb_stride + dst_x) * 4
 mov eax, ebx
 add eax, r10d
 mov ecx, [fb_stride]
 imul rax, rcx
 add rax, r15
 mov rdi, [fb_base]
 lea rdi, [rdi + rax*4]
 ; Fast path when src_w == dst_w (1:1 pixel copy!)
 cmp r13d, ebp
 jne .scale_x
 mov ecx, ebp
 rep movsd
 jmp .next_row
.scale_x:
 xor r11d, r11d                         ; dx = 0..dst_w-1
.col:
 cmp r11d, ebp
 jae .next_row
 mov eax, r11d
 imul eax, r13d
 xor edx, edx
 div ebp
 mov eax, [rsi + rax*4]
 mov [rdi + r11*4], eax
 inc r11d
 jmp .col
.next_row:
 inc r10d
 jmp .row
.done:
 pop rax
 restore

; ---------------------------------------------------------------------------
; Worker hooks called from gpu_start.asm / wan_dit_gpu.asm / output.asm
; ---------------------------------------------------------------------------
; edi = phase (0..5), esi = pct (0..100)
ui_set_phase:
 cmp qword [arg_ui], 0
 je .ret
 mov [ui_phase], edi
 mov [ui_pct], esi
.ret:
 ret

ui_on_dit_step_begin:
 cmp qword [arg_ui], 0
 je .ret
 lea eax, [r12d + 1]
 mov [ui_step_cur], eax
 mov ecx, [steps]
 mov [ui_step_tot], ecx
 mov dword [ui_phase], 3
 test ecx, ecx
 jz .ret
 imul eax, r12d, 60
 xor edx, edx
 div ecx
 add eax, 24
 mov [ui_pct], eax
.ret:
 ret

ui_on_dit_step_end:
 save
 cmp qword [arg_synth],0
 jne .done
 cmp qword [arg_ui], 0
 je .done
 ; Update percentage after step completion
 lea eax, [r12d + 1]
 mov ecx, [steps]
 test ecx, ecx
 jz .chk_prev
 imul eax, eax, 60
 xor edx, edx
 div ecx
 add eax, 24
 mov [ui_pct], eax
.chk_prev:
 ; Live TAEHV preview inside UI window when decoder_header is loaded
 cmp qword [decoder_header], 0
 je .done
 imul r14d, [pixels_w], 8               ; W_vid
 imul r15d, [height], 8                 ; H_vid
 imul ebx, r14d, 1
 imul ebx, r15d                         ; pixels_per_frame = W_vid * H_vid
 imul ebp, ebx, 3                       ; floats_per_frame = 3 * W * H

 ; If --live-preview was not set, gather 1 middle latent frame [16,1,H,W] -> [work]
 ; and decode with TAEHV at T=1 (uses only ~51 MB VRAM and ~5 ms even for 81-frame video!)
 cmp qword [arg_live_preview], 0
 jne .have_rgb
 mov eax, [height]
 imul eax, [pixels_w]                   ; hw = H * W
 shl rax, 2                             ; plane_bytes = H * W * 4
 mov r13, rax
 mov eax, [frames]
 imul rax, r13                          ; chan_stride = T * H * W * 4
 push rax                               ; [rsp+8] = chan_stride
 mov eax, [frames]
 shr eax, 1                             ; middle latent frame index
 imul rax, r13                          ; frame_off = (T/2) * H * W * 4
 push rax                               ; [rsp] = frame_off
 ; Copy 16 channels of the middle latent frame into [work]
 mov r14, [dx0]
 add r14, [rsp]                         ; src = dx0 + frame_off
 mov r15, [work]                        ; dst = work
 xor ecx, ecx
.copy_c:
 push rcx
 mov rdi, r15
 mov rsi, r14
 mov rdx, r13
 checked wan_gpu_dtod
 pop rcx
 add r14, [rsp + 8]                     ; src += chan_stride
 add r15, r13                           ; dst += plane_bytes
 inc ecx
 cmp ecx, 16
 jb .copy_c
 add rsp, 16
 ; Restore W_vid, H_vid into r14d, r15d and decode single frame (T=1)
 imul r14d, [pixels_w], 8
 imul r15d, [height], 8
 mov rdx, [work]
 mov ecx, 1
 call decode_gpu_frames
 checked wan_gpu_sync
 mov rsi, [drgb]
 mov rdi, [rgb]
 lea rdx, [rbp*4]
 checked wan_gpu_dtoh
.have_rgb:
 ; Ensure preview BGRX buffer allocated
 mov eax, ebx
 shl rax, 2
 cmp rax, [ui_prev_cap]
 jbe .buf_ok
 mov rdi, [ui_prev_buf]
 test rdi, rdi
 jz .alloc_prev
 call deallocate
.alloc_prev:
 mov esi, ebx
 shl rsi, 2
 mov [ui_prev_cap], rsi
 call allocate
 mov [ui_prev_buf], rax
.buf_ok:
 mov rsi, [rgb]
 mov rdi, [ui_prev_buf]
 mov ecx, ebx
 call ui_convert_fp32_frame
 mov [ui_prev_w], r14d
 mov [ui_prev_h], r15d
 lea eax, [r12d + 1]
 mov [ui_prev_step], eax
 sfence
 inc dword [ui_prev_gen]
.done:
 restore

ui_capture_final_frames:
 save
 ; Download full decoded FP32 [drgb] -> [rgb]
 mov rdi, [rgb]
 mov rsi, [drgb]
 mov rdx, [rgb_bytes]
 checked wan_gpu_dtoh

 imul r14d, [pixels_w], 8               ; W_vid
 imul r15d, [height], 8                 ; H_vid
 imul r12d, [frames], 4
 sub r12d, 3                            ; T_vid
 mov ebx, r14d
 imul ebx, r15d                         ; pixels_per_frame
 mov eax, ebx
 imul rax, r12
 shl rax, 2                             ; total BGRX bytes
 cmp rax, [ui_frames_cap]
 jbe .alloc_ok
 mov rdi, [ui_frames_buf]
 test rdi, rdi
 jz .do_alloc
 call deallocate
.do_alloc:
 mov rsi, rax
 mov [ui_frames_cap], rsi
 call allocate
 mov [ui_frames_buf], rax
.alloc_ok:
 ; Convert all T_vid frames into ui_frames_buf (preserve all pointers in callee-saved regs!)
 mov [ui_vid_w], r14d
 mov [ui_vid_h], r15d
 mov [ui_vid_t], r12d
 mov r14, [rgb]                         ; src frame ptr
 mov r15, [ui_frames_buf]               ; dst frame ptr
 imul r13, rbx, 12                      ; src stride per frame = 3 * pixels * 4
 xor ebp, ebp
.floop:
 cmp ebp, r12d
 jae .fdone
 mov rsi, r14
 mov rdi, r15
 mov ecx, ebx
 call ui_convert_fp32_frame
 add r14, r13
 lea rax, [rbx*4]
 add r15, rax
 inc ebp
 jmp .floop
.fdone:
 call now
 sub rax, [ui_gen_start_us]
 xor edx, edx
 mov ecx, 1000
 div rcx
 mov [ui_gen_total_ms], rax
 mov dword [ui_pct], 100
 mov dword [ui_phase], 5
 sfence
 mov dword [ui_frames_ready], 1
 restore

; ---------------------------------------------------------------------------
; GPU Worker Thread (Windows x64 thread callback)
; ---------------------------------------------------------------------------
ui_sync_cli_args:
 save
 mov eax, [ui_cfg_f]
 lea rdi, [ui_s_f]
 call ui_fmt_uint_z
 lea rax, [ui_s_f]
 mov [arg_f], rax

 mov eax, [ui_cfg_h]
 lea rdi, [ui_s_h]
 call ui_fmt_uint_z
 lea rax, [ui_s_h]
 mov [arg_h], rax

 mov eax, [ui_cfg_w]
 lea rdi, [ui_s_w]
 call ui_fmt_uint_z
 lea rax, [ui_s_w]
 mov [arg_w], rax

 mov eax, [ui_cfg_steps]
 lea rdi, [ui_s_steps]
 call ui_fmt_uint_z
 lea rax, [ui_s_steps]
 mov [arg_steps], rax

 mov eax, [ui_cfg_seed]
 lea rdi, [ui_s_seed]
 call ui_fmt_uint_z
 lea rax, [ui_s_seed]
 mov [arg_seed], rax

 cmp dword [ui_cfg_steps], 2
 jne .norm_times
 lea rax, [ui_turbo_times]
 mov [arg_times], rax
 jmp .done
.norm_times:
 mov rax, [ui_orig_times]
 mov [arg_times], rax
.done:
 restore

ui_reset_pipeline_state:
 save
 call release
 mov rdi, [latent]
 test rdi, rdi
 jz .no_lat
 call deallocate
 mov qword [latent], 0
.no_lat:
 mov rdi, [rgb]
 test rdi, rdi
 jz .no_rgb
 call deallocate
 mov qword [rgb], 0
.no_rgb:
 mov qword [prompt], 0
 mov qword [prompt + 8], 0
 mov qword [t5_map], 0
 mov qword [t5_bytes], 0
 mov qword [weight_map], 0
 mov dword [dit_loaded], 0
 mov qword [dit_arenas], 0
 mov qword [dit_arenas + 8], 0
 mov qword [dit_arenas + 16], 0
 mov qword [staging_device], 0
 mov qword [scratch_device], 0
 mov qword [decoder_arenas], 0
 mov qword [decoder_arenas + 8], 0
 mov qword [decoder_arenas + 16], 0
 mov qword [decoder_header], 0
 mov qword [drgb], 0
 mov qword [dyuv], 0
 mov dword [skipped], 0
 mov dword [skip_now], 0
 mov dword [cache_error], 0
 mov dword [ui_prev_gen], 0
 mov dword [ui_prev_step], 0
 mov dword [ui_frames_ready], 0
 mov dword [ui_step_cur], 0
 mov dword [ui_pct], 2
 mov dword [ui_phase], 0
 restore

ui_gpu_worker:
 enter_sysv
 call gpu_pipeline_run
 cmp dword [ui_frames_ready], 0
 je .back_menu
 mov dword [ui_play_idx], 0
 mov dword [ui_play_paused], 0
 mov dword [ui_play_loops], 0
 call now
 add rax, 62500
 mov [ui_play_next_us], rax
 sfence
 mov dword [ui_state], UI_STATE_PLAY
 jmp .exit
.back_menu:
 mov dword [ui_state], UI_STATE_MENU
.exit:
 xor eax, eax
 leave_sysv

ui_launch_generation:
 save
 cmp qword [arg_weights], 0
 jne .have_w
 mov dword [ui_demo_warn], 1
 restore
.have_w:
 ; Wait for any previous worker handle
 mov rcx, [ui_worker_h]
 test rcx, rcx
 jz .prep
 call wait_handle
 mov rdi, [ui_worker_h]
 call close_file
 mov qword [ui_worker_h], 0
 call ui_reset_pipeline_state
.prep:
 mov dword [ui_demo_warn], 0
 call ui_sync_cli_args
 call now
 mov [ui_gen_start_us], rax
 mov dword [ui_phase], 0
 mov dword [ui_pct], 2
 mov dword [ui_step_cur], 0
 mov eax, [ui_cfg_steps]
 mov [ui_step_tot], eax
 mov dword [ui_prev_gen], 0
 mov dword [ui_frames_ready], 0
 sfence
 mov dword [ui_state], UI_STATE_GEN

 xor ecx, ecx
 xor edx, edx
 lea r8, [ui_gpu_worker]
 xor r9d, r9d
 win CreateThread, 0, 0
 test rax, rax
 jz fatal
 mov [ui_worker_h], rax
 restore

; ---------------------------------------------------------------------------
; HUD & Screen Renderers (called with fb_base pointing to active backbuffer)
; ---------------------------------------------------------------------------
ui_build_params_str:
 save
 lea rdi, [ui_line_buf]
 lea rsi, [ui_str_res]
 call ui_append_str
 mov eax, [ui_cfg_w]
 shl eax, 3
 call ui_append_uint
 lea rsi, [ui_str_x]
 call ui_append_str
 mov eax, [ui_cfg_h]
 shl eax, 3
 call ui_append_uint
 lea rsi, [ui_str_fr]
 call ui_append_str
 mov eax, [ui_cfg_f]
 shl eax, 2
 sub eax, 3
 call ui_append_uint
 lea rsi, [ui_str_st]
 call ui_append_str
 mov eax, [ui_cfg_steps]
 call ui_append_uint
 lea rsi, [ui_str_sd]
 call ui_append_str
 mov eax, [ui_cfg_seed]
 call ui_append_uint
 cmp dword [ui_muted], 0
 je .no_m
 lea rsi, [ui_str_muted]
 call ui_append_str
.no_m:
 mov byte [rdi], 0
 restore

ui_render_menu:
 save
 call demo_draw

 ; Top GPU badge bar (subtle dark slate strip at top-left so GPU name reads cleanly)
 mov edi, 16
 mov esi, 8
 mov edx, 740
 mov ecx, 28
 mov r8d, 0x000D1117
 call gop_fill_rect
 lea rdi, [ui_line_buf]
 lea rsi, [ui_str_wan]
 call ui_append_str
 lea rsi, [ui_gpu_upper]
 call ui_append_str
 lea rsi, [ui_str_native]
 call ui_append_str
 mov byte [rdi], 0
 mov edi, 24
 mov esi, 15
 lea rdx, [ui_line_buf]
 mov ecx, 0x0038BDF8
 mov r8d, 2
 call gop_draw_str

 ; Parameter card on left-middle (matching UEFI layout, with dark backing for contrast)
 call ui_build_params_str
 mov edi, 28
 mov esi, 338
 mov edx, 676
 mov ecx, 64
 mov r8d, 0x000D1117
 call gop_fill_rect
 mov edi, 28
 mov esi, 338
 mov edx, 4
 mov ecx, 64
 mov r8d, 0x0038BDF8
 call gop_fill_rect

 mov edi, 42
 mov esi, 348
 lea rdx, [ui_line_buf]
 mov ecx, 0x00E2E8F0
 mov r8d, 2
 call gop_draw_str

 ; Optional prompt preview line
 cmp byte [ui_prompt_upper], 0
 je .status
 lea rdi, [ui_line_buf2]
 lea rsi, [ui_str_prompt]
 call ui_append_str
 lea rsi, [ui_prompt_upper]
 call ui_append_str
 mov byte [rdi], 0
 mov edi, 42
 mov esi, 376
 lea rdx, [ui_line_buf2]
 mov ecx, 0x0094A3B8
 mov r8d, 2
 call gop_draw_str

.status:
 lea rdi, [ui_str_menu_keys]
 mov esi, 0x0038BDF8
 cmp dword [ui_demo_warn], 0
 je .draw_st
 lea rdi, [ui_str_no_w]
 mov esi, 0x00F59E0B
.draw_st:
 call gop_status_line
 call demo_present
 call now
 add rax, 16667
 mov [demo_next], rax
 restore

ui_render_generating:
 save
 ; Clean deep-slate HUD matching BOOTX64.EFI (zero CPU overhead during UMT5/DiT, exact 832x480 preview frame!)
 mov rax, [demo_buf]
 xchg [fb_base], rax
 mov [demo_front], rax
 mov eax, UI_W
 xchg [fb_stride], eax
 mov [demo_pitch], eax

 xor edi, edi
 xor esi, esi
 mov edx, UI_W
 mov ecx, UI_H
 mov r8d, 0x000D1117
 call gop_fill_rect

 ; Top accent bar (#38BDF8)
 xor edi, edi
 xor esi, esi
 mov edx, UI_W
 mov ecx, 4
 mov r8d, 0x0038BDF8
 call gop_fill_rect

 ; Left header text: WAN.ASM  <GPU NAME>  LIVE GPU RUN
 lea rdi, [ui_line_buf]
 lea rsi, [ui_str_wan]
 call ui_append_str
 lea rsi, [ui_gpu_upper]
 call ui_append_str
 lea rsi, [ui_str_rt_tag]
 call ui_append_str
 mov byte [rdi], 0
 mov edi, 24
 mov esi, 20
 lea rdx, [ui_line_buf]
 mov ecx, 0x00E2E8F0
 mov r8d, 2
 call gop_draw_str

 ; Right live realtime stopwatch: TIME XX.XS
 call now
 sub rax, [ui_gen_start_us]
 xor edx, edx
 mov ecx, 1000
 div rcx                                ; elapsed ms
 lea rdi, [ui_line_buf2]
 lea rsi, [ui_str_time]
 call ui_append_str
 call ui_append_tenths_s
 mov byte [rdi], 0
 mov edi, 1060
 mov esi, 20
 lea rdx, [ui_line_buf2]
 mov ecx, 0x0038BDF8
 mov r8d, 2
 call gop_draw_str

 ; Center viewport matching exact 832x480 playback geometry (x=224, y=104, 832x480)
 mov edi, 222
 mov esi, 102
 mov edx, 836
 mov ecx, 484
 mov r8d, 0x00334155
 call gop_fill_rect
 mov edi, 224
 mov esi, 104
 mov edx, 832
 mov ecx, 480
 mov r8d, 0x00111827
 call gop_fill_rect

 cmp dword [ui_prev_gen], 0
 je .no_prev

 ; Draw live TAEHV step preview inside exact 832x480 viewport + subtle step badge above frame
 lea rdi, [ui_line_buf]
 lea rsi, [ui_str_prev_hdr]
 call ui_append_str
 mov eax, [ui_prev_step]
 call ui_append_uint
 lea rsi, [ui_str_slash]
 call ui_append_str
 mov eax, [ui_step_tot]
 call ui_append_uint
 mov byte [rdi], 0
 mov edi, 224
 mov esi, 76
 lea rdx, [ui_line_buf]
 mov ecx, 0x0038BDF8
 mov r8d, 2
 call gop_draw_str

 mov rdi, [ui_prev_buf]
 mov esi, [ui_prev_w]
 mov edx, [ui_prev_h]
 mov ecx, 224
 mov r8d, 104
 mov r9d, 832
 mov eax, 480
 call ui_blit_scaled
 jmp .bottom_hud

.no_prev:
 ; Show clean centered config & prompt card inside viewport until step 1 preview arrives
 call ui_build_params_str
 mov edi, 280
 mov esi, 290
 lea rdx, [ui_line_buf]
 mov ecx, 0x00E2E8F0
 mov r8d, 2
 call gop_draw_str

 cmp byte [ui_prompt_upper], 0
 je .no_p2
 lea rdi, [ui_line_buf2]
 lea rsi, [ui_str_prompt]
 call ui_append_str
 lea rsi, [ui_prompt_upper]
 call ui_append_str
 mov byte [rdi], 0
 mov edi, 280
 mov esi, 336
 lea rdx, [ui_line_buf2]
 mov ecx, 0x0094A3B8
 mov r8d, 2
 call gop_draw_str
.no_p2:

.bottom_hud:
 ; Bottom status banner for active phase
 lea rdi, [ui_line_buf]
 mov eax, [ui_phase]
 cmp eax, 1
 je .s_p1
 cmp eax, 2
 je .s_p2
 cmp eax, 3
 je .s_p3
 cmp eax, 4
 je .s_p4
 cmp eax, 5
 je .s_p5
 lea rsi, [ui_str_ph0]
 call ui_append_str
 jmp .s_done
.s_p1:
 lea rsi, [ui_str_ph1]
 call ui_append_str
 jmp .s_done
.s_p2:
 lea rsi, [ui_str_ph2]
 call ui_append_str
 jmp .s_done
.s_p3:
 lea rsi, [ui_str_ph3]
 call ui_append_str
 mov eax, [ui_step_cur]
 call ui_append_uint
 lea rsi, [ui_str_slash]
 call ui_append_str
 mov eax, [ui_step_tot]
 call ui_append_uint
 jmp .s_done
.s_p4:
 lea rsi, [ui_str_ph4]
 call ui_append_str
 jmp .s_done
.s_p5:
 lea rsi, [ui_str_ph5]
 call ui_append_str
.s_done:
 mov byte [rdi], 0

 lea rdi, [ui_line_buf]
 mov esi, 0x0038BDF8
 call gop_status_line

 mov edi, [ui_pct]
 mov esi, 0x0038BDF8
 call gop_draw_progress

 call demo_present
 call now
 add rax, 16667
 mov [demo_next], rax
 restore

ui_render_playing:
 save
 ; Advance 16 fps playback clock (62500 us per frame, catch up if needed)
 cmp dword [ui_play_paused], 0
 jne .draw
 call now
 mov rcx, rax
.adv_play:
 cmp rcx, [ui_play_next_us]
 jb .draw
 add qword [ui_play_next_us], 62500
 mov eax, [ui_play_idx]
 inc eax
 cmp eax, [ui_vid_t]
 jb .set_idx
 xor eax, eax
 inc dword [ui_play_loops]
.set_idx:
 mov [ui_play_idx], eax
 jmp .adv_play

.draw:
 ; Draw into demo_buf (backbuffer) and flip via demo_present for tear-free output
 mov rax, [demo_buf]
 xchg [fb_base], rax
 mov [demo_front], rax
 mov eax, UI_W
 xchg [fb_stride], eax
 mov [demo_pitch], eax

 ; Deep slate background (#0D1117)
 xor edi, edi
 xor esi, esi
 mov edx, UI_W
 mov ecx, UI_H
 mov r8d, 0x000D1117
 call gop_fill_rect

 ; Green top accent bar (#22C55E = generation complete)
 xor edi, edi
 xor esi, esi
 mov edx, UI_W
 mov ecx, 4
 mov r8d, 0x0022C55E
 call gop_fill_rect

 ; Header: WAN.ASM  NVIDIA GEFORCE RTX 3090  GENERATED IN XX.XS
 lea rdi, [ui_line_buf]
 lea rsi, [ui_str_wan]
 call ui_append_str
 lea rsi, [ui_gpu_upper]
 call ui_append_str
 lea rsi, [ui_str_gen_in]
 call ui_append_str
 mov rax, [ui_gen_total_ms]
 call ui_append_tenths_s
 mov byte [rdi], 0
 mov edi, 24
 mov esi, 20
 lea rdx, [ui_line_buf]
 mov ecx, 0x00E2E8F0
 mov r8d, 2
 call gop_draw_str

 ; Right frame counter: FRAME XX/YY  16 FPS
 lea rdi, [ui_line_buf2]
 lea rsi, [ui_str_frame]
 call ui_append_str
 mov eax, [ui_play_idx]
 inc eax
 call ui_append_uint
 lea rsi, [ui_str_slash]
 call ui_append_str
 mov eax, [ui_vid_t]
 call ui_append_uint
 cmp dword [ui_play_paused], 0
 jne .p_str
 lea rsi, [ui_str_fps16]
 call ui_append_str
 jmp .p_done
.p_str:
 lea rsi, [ui_str_paused]
 call ui_append_str
.p_done:
 mov byte [rdi], 0
 mov edi, 960
 mov esi, 20
 lea rdx, [ui_line_buf2]
 mov ecx, 0x0022C55E
 mov r8d, 2
 call gop_draw_str

 ; Compute centered display size (1:1 for 832x480; integer scale for smaller presets)
 mov r14d, [ui_vid_w]
 mov r15d, [ui_vid_h]
 mov ebx, r14d
 mov ebp, r15d
.try_up:
 lea eax, [ebx + r14d]
 cmp eax, 1180
 ja .fit_ok
 lea ecx, [ebp + r15d]
 cmp ecx, 520
 ja .fit_ok
 mov ebx, eax
 mov ebp, ecx
 jmp .try_up
.fit_ok:
 mov r12d, UI_W
 sub r12d, ebx
 shr r12d, 1                            ; dst_x
 mov r13d, 560
 sub r13d, ebp
 shr r13d, 1
 add r13d, 64                           ; dst_y

 ; Subtle frame border (#334155)
 lea edi, [r12d - 2]
 lea esi, [r13d - 2]
 lea edx, [ebx + 4]
 lea ecx, [ebp + 4]
 mov r8d, 0x00334155
 call gop_fill_rect

 ; Frame pointer = ui_frames_buf + ui_play_idx * vid_w * vid_h * 4
 mov eax, r14d
 imul eax, r15d
 mov ecx, [ui_play_idx]
 imul rax, rcx
 shl rax, 2
 add rax, [ui_frames_buf]

 mov rdi, rax
 mov esi, r14d
 mov edx, r15d
 mov ecx, r12d
 mov r8d, r13d
 mov r9d, ebx
 mov eax, ebp
 call ui_blit_scaled

 ; Bottom playback controls
 lea rdi, [ui_str_play_keys]
 mov esi, 0x0038BDF8
 call gop_status_line

 call demo_present
 call now
 add rax, 16667
 mov [demo_next], rax
 restore

; ---------------------------------------------------------------------------
; Handle keyboard input per state
; ---------------------------------------------------------------------------
ui_handle_key:
 ; eax = VK code
 cmp eax, VK_ESCAPE
 je .quit
 ; During unattended --autostart --ui-record capture, ignore stray keystrokes
 cmp qword [arg_autostart], 0
 je .allow_keys
 cmp qword [arg_ui_record], 0
 jne .rec_ignore
.allow_keys:
 cmp eax, VK_Q
 je .quit
 cmp eax, VK_M
 je .mute

 mov edx, [ui_state]
 cmp edx, UI_STATE_MENU
 je .menu
 cmp edx, UI_STATE_PLAY
 je .play
.rec_ignore:
 ret

.quit:
 mov dword [ui_quit], 1
 ret
.mute:
 jmp ui_audio_toggle_mute

.menu:
 cmp eax, VK_RETURN
 je ui_launch_generation
 cmp eax, VK_1
 je .res1
 cmp eax, VK_2
 je .res2
 cmp eax, VK_3
 je .res3
 cmp eax, VK_LBRACKET
 je .fr_dec
 cmp eax, VK_RBRACKET
 je .fr_inc
 cmp eax, VK_S
 je .steps_tog
 cmp eax, VK_R
 je .reseed_menu
 ret
.res1:
 mov dword [ui_cfg_w], 32               ; 256x144
 mov dword [ui_cfg_h], 18
 ret
.res2:
 mov dword [ui_cfg_w], 60               ; 480x272
 mov dword [ui_cfg_h], 34
 ret
.res3:
 mov dword [ui_cfg_w], 104              ; 832x480
 mov dword [ui_cfg_h], 60
 ret
.fr_dec:
 lea rsi, [ui_frame_choices]
 mov edx, [ui_cfg_f]
 xor ecx, ecx
.fd_find:
 movzx eax, byte [rsi + rcx]
 cmp eax, edx
 jae .fd_found
 inc ecx
 cmp ecx, 4
 jb .fd_find
.fd_found:
 test ecx, ecx
 jz .fd_ret
 dec ecx
 movzx eax, byte [rsi + rcx]
 mov [ui_cfg_f], eax
.fd_ret:
 ret
.fr_inc:
 lea rsi, [ui_frame_choices]
 mov edx, [ui_cfg_f]
 xor ecx, ecx
.fi_find:
 movzx eax, byte [rsi + rcx]
 cmp eax, edx
 ja .fi_set
 inc ecx
 cmp ecx, 5
 jb .fi_find
 ret
.fi_set:
 mov [ui_cfg_f], eax
 ret
.steps_tog:
 mov eax, 2
 cmp dword [ui_cfg_steps], 2
 jne .st_set
 mov eax, 4
.st_set:
 mov [ui_cfg_steps], eax
 ret
.reseed_menu:
 add dword [ui_cfg_seed], 137
 ret

.play:
 cmp eax, VK_SPACE
 je .tog_pause
 cmp eax, VK_LEFT
 je .prev_fr
 cmp eax, VK_RIGHT
 je .next_fr
 cmp eax, VK_R
 je .reseed_play
 ret
.tog_pause:
 xor dword [ui_play_paused], 1
 call now
 add rax, 62500
 mov [ui_play_next_us], rax
 ret
.prev_fr:
 mov dword [ui_play_paused], 1
 mov eax, [ui_play_idx]
 dec eax
 jns .set_pf
 mov eax, [ui_vid_t]
 dec eax
.set_pf:
 mov [ui_play_idx], eax
 ret
.next_fr:
 mov dword [ui_play_paused], 1
 mov eax, [ui_play_idx]
 inc eax
 cmp eax, [ui_vid_t]
 jb .set_nf
 xor eax, eax
.set_nf:
 mov [ui_play_idx], eax
 ret
.reseed_play:
 add dword [ui_cfg_seed], 137
 jmp ui_launch_generation

; ---------------------------------------------------------------------------
; Blit [fb_base] (1280x720 top-down BGRX) to Win32 window via StretchDIBits
; ---------------------------------------------------------------------------
ui_blit_window:
 push rbp
 mov rbp, rsp
 and rsp, -16
 sub rsp, 128
 mov rcx, [ui_hdc]
 xor edx, edx                           ; xDest = 0
 xor r8d, r8d                           ; yDest = 0
 mov r9d, UI_W                          ; DestWidth = 1280
 mov dword [rsp + 32], UI_H             ; DestHeight = 720
 mov dword [rsp + 40], 0                ; xSrc = 0
 mov dword [rsp + 48], 0                ; ySrc = 0
 mov dword [rsp + 56], UI_W             ; SrcWidth = 1280
 mov dword [rsp + 64], UI_H             ; SrcHeight = 720
 mov rax, [fb_base]
 mov [rsp + 72], rax                    ; lpBits
 lea rax, [ui_bmi]
 mov [rsp + 80], rax                    ; lpbmi
 mov dword [rsp + 88], 0                ; DIB_RGB_COLORS
 mov dword [rsp + 96], SRCCOPY          ; rop
 vzeroupper
 call [p_StretchDIBits]
 mov rsp, rbp
 pop rbp
 ret

; ---------------------------------------------------------------------------
; Initialize menu config from CLI flags
; ---------------------------------------------------------------------------
ui_init_params:
 save
 mov rax, [arg_times]
 mov [ui_orig_times], rax

 mov rsi, [arg_w]
 test rsi, rsi
 jz .no_w
 call number
 mov [ui_cfg_w], eax
.no_w:
 mov rsi, [arg_h]
 test rsi, rsi
 jz .no_h
 call number
 mov [ui_cfg_h], eax
.no_h:
 mov rsi, [arg_f]
 test rsi, rsi
 jz .no_f
 call number
 mov [ui_cfg_f], eax
.no_f:
 mov rsi, [arg_steps]
 test rsi, rsi
 jz .no_st
 call number
 mov [ui_cfg_steps], eax
.no_st:
 mov rsi, [arg_seed]
 test rsi, rsi
 jz .no_sd
 call number
 mov [ui_cfg_seed], eax
.no_sd:
 mov rsi, [arg_text]
 test rsi, rsi
 jz .done
 lea rdi, [ui_prompt_upper]
 mov ecx, 42
 call ui_append_upper_n
 mov byte [rdi], 0
.done:
 restore

; ---------------------------------------------------------------------------
; Main Win32 UI Entry Point (jumped to from _start when --ui is set)
; ---------------------------------------------------------------------------
win32_ui_main:
 ; 1. Dynamically load user32.dll, gdi32.dll, winmm.dll (zero static imports!)
 lea rsi, [ui_dll_user32]
 lea rdi, [ui_user32_names]
 lea rbx, [ui_user32_ptrs]
 call ui_resolve_dll
 test eax, eax
 jnz fatal

 lea rsi, [ui_dll_gdi32]
 lea rdi, [ui_gdi32_names]
 lea rbx, [ui_gdi32_ptrs]
 call ui_resolve_dll
 test eax, eax
 jnz fatal

 lea rsi, [ui_dll_winmm]
 lea rdi, [ui_winmm_names]
 lea rbx, [ui_winmm_ptrs]
 call ui_resolve_dll                    ; optional: continue silently if unavailable

 ; 2. Probe GPU name, initialize parameters, allocate 1280x720 BGRX framebuffer
 call ui_probe_gpu_name
 call ui_init_params

 mov dword [fb_width], UI_W
 mov dword [fb_height], UI_H
 mov dword [fb_stride], UI_W
 mov dword [fb_format], 1               ; BGRX
 mov esi, UI_FB_BYTES
 call allocate
 mov [fb_base], rax

 ; Initialize BITMAPINFOHEADER (top-down 32-bit BGRX)
 lea rdi, [ui_bmi]
 mov dword [rdi + 0], 40                ; biSize
 mov dword [rdi + 4], UI_W              ; biWidth
 mov dword [rdi + 8], -UI_H             ; biHeight (negative = top-down!)
 mov word [rdi + 12], 1                 ; biPlanes
 mov word [rdi + 14], 32                ; biBitCount
 mov dword [rdi + 16], 0                ; BI_RGB

 ; 3. Register Win32 window class (WNDCLASSEXA = 80 bytes on x64)
 lea rdi, [ui_wndclass]
 mov dword [rdi + 0], 80                ; cbSize
 mov dword [rdi + 4], 0x23              ; CS_OWNDC | CS_HREDRAW | CS_VREDRAW
 lea rax, [win32_ui_wndproc]
 mov [rdi + 8], rax                     ; lpfnWndProc
 lea rax, [ui_wnd_class]
 mov [rdi + 64], rax                    ; lpszClassName
 mov rcx, rdi
 uicall p_RegisterClassExA
 test eax, eax
 jz fatal

 ; Compute outer window size for exact 1280x720 client area
 lea rdi, [ui_rect]
 mov dword [rdi + 0], 0
 mov dword [rdi + 4], 0
 mov dword [rdi + 8], UI_W
 mov dword [rdi + 12], UI_H
 mov rcx, rdi
 mov edx, WS_OVERLAPPED_UI
 xor r8d, r8d
 xor r9d, r9d
 uicall p_AdjustWindowRectEx
 mov r12d, [ui_rect + 8]
 sub r12d, [ui_rect + 0]                ; outer width
 mov r13d, [ui_rect + 12]
 sub r13d, [ui_rect + 4]                ; outer height

 ; CreateWindowExA(0, class, title, style, CW_USEDEFAULT, CW_USEDEFAULT, w, h, 0, 0, 0, 0)
 push rbp
 mov rbp, rsp
 and rsp, -16
 sub rsp, 112
 xor ecx, ecx
 lea rdx, [ui_wnd_class]
 lea r8, [ui_wnd_title]
 mov r9d, WS_OVERLAPPED_UI
 mov dword [rsp + 32], CW_USEDEFAULT
 mov dword [rsp + 40], CW_USEDEFAULT
 mov dword [rsp + 48], r12d
 mov dword [rsp + 56], r13d
 mov qword [rsp + 64], 0
 mov qword [rsp + 72], 0
 mov qword [rsp + 80], 0
 mov qword [rsp + 88], 0
 vzeroupper
 call [p_CreateWindowExA]
 mov rsp, rbp
 pop rbp
 test rax, rax
 jz fatal
 mov [ui_hwnd], rax

 mov rcx, rax
 mov edx, SW_SHOW
 cmp qword [arg_autostart], 0
 je .do_show
 cmp qword [arg_ui_record], 0
 je .do_show
 mov edx, SW_SHOWNOACTIVATE
.do_show:
 uicall p_ShowWindow
 mov rcx, [ui_hwnd]
 uicall p_UpdateWindow
 mov rcx, [ui_hwnd]
 uicall p_GetDC
 test rax, rax
 jz fatal
 mov [ui_hdc], rax

 ; 4. Init shared 3D demoscene, 5-channel ProTracker audio, optional pixel recorder
 cmp qword [arg_synth],0
 je .menu
 call gpu_pipeline_run
 call ui_audio_close
 jmp .release
.menu:
 call demo_init
 call ui_audio_init
 call ui_rec_open
 call now
 mov [ui_start_us], rax

 ; 5. Main 60 FPS message + render loop
.main_loop:
 cmp dword [ui_quit], 0
 jne .shutdown

 ; Drain Win32 message queue (PeekMessageA non-blocking)
 call ui_pump_messages
.keys:
 call ui_pop_key
 test eax, eax
 jz .autostart_chk
 call ui_handle_key
 jmp .keys

.autostart_chk:
 cmp dword [ui_quit], 0
 jne .shutdown
 cmp qword [arg_autostart], 0
 je .render
 ; In MENU: auto-launch generation after 3.0s showcase of 3D demoscene + menu
 cmp dword [ui_state], UI_STATE_MENU
 jne .auto_stop_chk
 cmp qword [arg_weights], 0
 je .render
 call now
 sub rax, [ui_start_us]
 cmp rax, 3000000
 jb .render
 call ui_launch_generation
 jmp .render
.auto_stop_chk:
 ; In PLAYING with --ui-record: exit cleanly after 2 full video loops
 cmp qword [arg_ui_record], 0
 je .render
 cmp dword [ui_state], UI_STATE_PLAY
 jne .render
 cmp dword [ui_play_loops], 2
 jb .render
 mov dword [ui_quit], 1
 jmp .shutdown

.render:
 mov eax, [ui_state]
 cmp eax, UI_STATE_MENU
 je .r_menu
 cmp eax, UI_STATE_GEN
 je .r_gen
 call ui_render_playing
 jmp .r_present
.r_menu:
 call ui_render_menu
 jmp .r_present
.r_gen:
 call ui_render_generating
.r_present:
 call ui_blit_window
 call ui_rec_tick

 ; Pace to ~60 Hz without spinning 100% CPU
 call now
 mov rcx, [demo_next]
 cmp rax, rcx
 jae .main_loop
 sub rcx, rax
 cmp rcx, 20000
 ja .sleep_short
 mov rax, rcx
 xor edx, edx
 mov ecx, 1000
 div rcx
 test eax, eax
 jz .main_loop
 mov ecx, eax
 win Sleep
 jmp .main_loop
.sleep_short:
 mov ecx, 4
 win Sleep
 jmp .main_loop

.shutdown:
 ; If worker thread is still running on abrupt exit, wait briefly or let ExitProcess clean up
 call ui_rec_close
 call ui_audio_close
 call demo_free
.release:
 mov rcx, [ui_hwnd]
 mov rdx, [ui_hdc]
 uicall p_ReleaseDC
 mov rcx, [ui_hwnd]
 uicall p_DestroyWindow
 xor edi, edi
 jmp win_exit

ui_pump_messages:
 save
.pump:
 push rbp
 mov rbp, rsp
 and rsp, -16
 sub rsp, 64
 lea rcx, [ui_msg]
 xor edx, edx
 xor r8d, r8d
 xor r9d, r9d
 mov dword [rsp + 32], PM_REMOVE
 vzeroupper
 call [p_PeekMessageA]
 mov rsp, rbp
 pop rbp
 test eax, eax
 jz .keys
 lea rcx, [ui_msg]
 uicall p_TranslateMessage
 lea rcx, [ui_msg]
 uicall p_DispatchMessageA
 jmp .pump

.keys:
 restore

ui_synth_start:
 save
 call ui_audio_init
 call now
 mov [ui_start_us],rax
 restore

; Poll events on the window thread between decoded frames. Audio device
; positions are cumulative across loops and may be reported in other units.
ui_synth_clock:
 save
.wait:
 call ui_pump_messages
.keys:
 cmp dword [ui_quit],0
 jne .done
 call ui_pop_key
 test eax,eax
 jz .pace
 call ui_synth_key
 jmp .keys
.pace:
 cmp dword [ui_synth_pause],0
 jne .sleep
 call now
 mov rbx,rax
 sub rax,[ui_last_frame]
 cmp rax,33333
 jae .ready
.sleep:
 mov ecx,2
 win Sleep
 jmp .wait
.ready:
 cmp qword [ui_last_frame],0
 je .first
 mov rcx,rax
 mov eax,1000000
 xor edx,edx
 div rcx
 mov [hud_fps],eax
.first:
 mov [ui_last_frame],rbx
 cmp dword [ui_audio_ok],0
 je .fallback
 cmp qword [p_waveOutGetPosition],0
 je .fallback
 mov dword [ui_mm_time],4
 mov rcx,[ui_hwave]
 lea rdx,[ui_mm_time]
 mov r8d,12
 uicall p_waveOutGetPosition
 test eax,eax
 jnz .fallback
 mov eax,[ui_mm_time+4]
 cmp dword [ui_mm_time],4
 je .bytes
 cmp dword [ui_mm_time],2
 jne .ms
 shl rax,2
 jmp .bytes
.ms:
 cmp dword [ui_mm_time],1
 jne .fallback
 imul rax,176400
 xor edx,edx
 mov ecx,1000
 div rcx
 jmp .bytes
.fallback:
 mov rax,rbx
 sub rax,[ui_start_us]
 imul rax,176400
 xor edx,edx
 mov ecx,1000000
 div rcx
.bytes:
 xor edx,edx
 mov ecx,[pcm_bytes]
 div rcx
 mov eax,edx
 xor edx,edx
 mov ecx,4*735
 div ecx
.done:
 restore

ui_synth_key:
 cmp eax,27
 je .quit
 cmp eax,'Q'
 je .quit
 cmp eax,'M'
 je ui_audio_toggle_mute
 cmp eax,32
 je .pause
 cmp eax,'V'
 je .mode
 cmp eax,9
 je .tab
 cmp eax,'R'
 je .seed
 cmp eax,38
 je .up
 cmp eax,40
 je .down
 cmp eax,'0'
 je .auto
 cmp eax,'A'
 je .less
 cmp eax,'D'
 je .more
 cmp eax,'L'
 je .raise
 cmp eax,'K'
 je .lower
 sub eax,'1'
 cmp eax,8
 ja .done
 call synth_token
 jmp .refresh
.quit:
 mov dword [ui_quit],1
 ret
.pause:
 xor dword [ui_synth_pause],1
 mov rcx,[ui_hwave]
 test rcx,rcx
 jz .done
 cmp dword [ui_synth_pause],0
 je .resume
 uicall p_waveOutPause
 ret
.resume:
 uicall p_waveOutRestart
 ret
.mode:
 xor dword [hud_live],1
 jmp .refresh
.tab:
 xor dword [xray_enabled],1
 jmp .refresh
.seed:
 rdtsc
 mov [rng_state],eax
 mov rdi,[latent]
 imul ecx,[syn_area],80
 call fill_normal
 mov rdi,[dz]
 mov rsi,[latent]
 imul edx,[syn_area],320
 checked wan_gpu_htod
 mov dword [syn_carry],0
 jmp .refresh
.up:
 mov eax,[xray_block]
 inc eax
 cmp eax,[layers]
 jae .done
 mov [xray_block],eax
 jmp .refresh
.down:
 cmp dword [xray_block],0
 je .done
 dec dword [xray_block]
 jmp .refresh
.auto:
 mov dword [syn_manual],0
 mov dword [syn_lora_manual],0
 jmp .refresh
.less:
 movss xmm0,[hud_alpha]
 subss xmm0,[syn_manual_step]
 jmp .manual
.more:
 movss xmm0,[hud_alpha]
 addss xmm0,[syn_manual_step]
.manual:
 xorps xmm1,xmm1
 maxss xmm0,xmm1
 minss xmm0,[unit]
 movss [hud_alpha],xmm0
 mov dword [syn_manual],1
 jmp .refresh
.raise:
 movss xmm0,[hud_lora]
 addss xmm0,[syn_lora_step]
 jmp .lora
.lower:
 movss xmm0,[hud_lora]
 subss xmm0,[syn_lora_step]
.lora:
 xorps xmm1,xmm1
 maxss xmm0,xmm1
 movss [hud_lora],xmm0
 mov dword [syn_lora_manual],1
.refresh:
 mov dword [syn_valid],0
.done:
 ret
