; Host buffers use the probe's coherent small pages. VA 0x40000 is in the
; first VRAM large page, above RAMFC (0x10000) and ACR_INST (0x30000) and below VA_USER (0x200000).
%ifndef GP104_VA64
%ifdef GP104_UNIFIED
%define GP104_VA64
%elifdef GP104_VA64_PROBE
%define GP104_VA64
%endif
%endif
VA_CODE equ 0x40000
VA_QMD equ VA_SRC+0x10000
VA_CB equ VA_QMD+0x100
VA_A equ VA_SRC+0x14000
VA_B equ VA_A+0x4000
VA_C equ VA_B+0x4000
QMD_SEM equ VA_SEM+64
section .data
align 256, db 0
%ifndef GP104_UNIFIED
%define GP104_VEC_ONLY
%endif
%include "gpu/sm61_kernels.asm"
vec_end:
%ifdef GP104_FW
%if (vec_end - vec_add_sm61) > (VA_USER - VA_CODE)
    %error SASS kernel blob exceeds VA_CODE..VA_USER aperture
%endif
%endif
align 256, db 0
; NVIDIA open-gpu-doc classes/compute/clc1c0qmd.h QMDV02_01
vec_qmd:
    times 4 dd 0
    dd (1<<10)|(1<<6),0xe0000000,0,0 ; release0, caching, invalidate
    dd 0,0,0,0x14000                 ; program offset, sysmem barriers
    dd 16,1,1,0
    dd 0,0,0x01000021,0x00010001     ; version 2.1, block 256x1x1
    dd 1,0,0,QMD_SEM
    dd 0x80000000,0xc1c0beef,0,0    ; one-word release
    dd 0,0,16<<24,0x30<<24
    dd VA_CB,(512>>4)<<19
    times 64-($-vec_qmd)/4 dd 0
vec_cbuf:
    dd 0,0,256,1,1,16,1,1
    times 0x140-($-vec_cbuf) db 0
    dq VA_A,VA_B,VA_C,4096
    times 512-($-vec_cbuf) db 0
; DMA_INCR on subchannel 1. CE uses a separate binding on subchannel 4.
%define INC1(m,n) (0x20002000 | ((n)<<16) | ((m)>>2))
compute_pb:
    dd INC1(0,1),0xc1c0
    dd INC1(0x2a0,2),0,0x40000000
    dd INC1(0x7b0,2),0,0x80000000
    dd INC1(0x2e4,3),0,0,15
    dd INC1(0x790,2),0,VA_VRAM
    dd INC1(0x1608,2),0,VA_CODE
    dd INC1(0x2b4,1),VA_QMD>>8
    dd INC1(0x2bc,1),3
compute_end:
section .text
; Host-side preparation and exact binary32 oracle. All inputs are multiples
; of 1/4 and the integer numerators are small enough to convert exactly.
A_HOST equ SRC+VA_A-VA_SRC
B_HOST equ SRC+VA_B-VA_SRC
C_HOST equ SRC+VA_C-VA_SRC
prepare_vec:
    lea rsi,[vec_qmd]
    lea rdi,[r14+SRC+VA_QMD-VA_SRC]
    mov ecx,768/4
    rep movsd
    mov dword [r14+SEM+64],0
    mov eax,0x3e800000
    movd xmm1,eax
    xor ecx,ecx
.fill:
    lea eax,[rcx+6]
    cvtsi2ss xmm0,eax
    mulss xmm0,xmm1
    movss [r14+A_HOST+rcx*4],xmm0
    mov eax,13
    sub eax,ecx
    sub eax,ecx
    cvtsi2ss xmm0,eax
    mulss xmm0,xmm1
    movss [r14+B_HOST+rcx*4],xmm0
    mov dword [r14+C_HOST+rcx*4],0xdeadbeef
    inc ecx
    cmp ecx,4096
    jb .fill
    mfence
    ret

check_vec:
    mfence
    xor edx,edx
    xor ecx,ecx
.next:
    movss xmm0,[r14+A_HOST+rcx*4]
    addss xmm0,[r14+B_HOST+rcx*4]
    movd eax,xmm0
    cmp eax,[r14+C_HOST+rcx*4]
    je .match
    inc edx
.match:
    inc ecx
    cmp ecx,4096
    jb .next
    mov eax,edx
    ret

%ifdef GP104_FW
dispatch_vec:
    lea rsi,[vec_add_sm61]
    lea rdi,[r12+VA_CODE]
    mov ecx,(vec_end-vec_add_sm61)/4
    rep movsd
    call gr_flush
    jc gr_error
    call prepare_vec
    xor eax,eax
    lea rdi,[r14+USERD]
    mov ecx,4096/4
    rep stosd
    lea rsi,[compute_pb]
    lea rdi,[r14+PB]
    mov ecx,(compute_end-compute_pb)/4
    mov eax,ecx
    shl eax,10
    mov [r14+FIFO+4],eax
    rep movsd
    mfence
    mov byte [gr_running],1
    call start_fifo
    jc .failed
    mov dword [r12+VA_USER+0x8c],1
    mfence
    mov eax,[r15]
    mov ecx,100000000
.wait:
    pause
    cmp dword [r14+SEM+64],0xc1c0beef
    je .released
    loop .wait
.failed:
    show 'FECS_CURRENT=',[r15+0x409b00]
    show 'FECS_NEXT=',[r15+0x409b04]
    show 'QMD_SEM=',[r14+SEM+64]
    show 'GR_TRAPPED_ADDR=',[r15+0x400704]
    show 'GR_TRAPPED_DATA=',[r15+0x400708]
    show 'GR_DATA_ERROR=',[r15+0x400110]
    call diagnostics
    jmp gr_error
.released:
    call gr_idle
    jc .failed
    mov ebx,[pbdma]
    mov eax,[r15+0x259c]
    or eax,[r15+0x400100]
    or eax,[r15+0x400108]
    or eax,[r15+rbx+0x40108]
    or eax,[r15+rbx+0x40148]
    mov edx,[r15+0x2100]
    and edx,0x3fffffff          ; runlist completion and nonstall events
    or eax,edx
    jnz .failed
    line 'PGRAPH_0xC1C0_BOUND'
    call check_vec
    mov ebx,eax
    say 'VEC_ADD_CHECKED=4096 MISMATCH='
    mov eax,ebx
    call decimal
    call newline
    test ebx,ebx
    jnz .failed
    line 'SM61_COMPUTE_VEC_ADD_OK'
%ifdef GP104_VA64
    mov [dispatch_rsp],rsp
    lea rsi,[vec_qmd]
    lea rdi,[qmd]
    mov ecx,768/4
    rep movsd
    mov dword [gp_put],1
    call gp104_va64_selftest
    jc .failed
%endif
%ifdef GP104_UNIFIED
    call gp104_read_pwm
    show 'THERM_PWM0=',[gp_pwm_therm]
    show 'PMGR_PWM0=',[gp_pwm_pmgr]
    cmp byte [gp_vae_mode],0
    jne gp104_vae_run
    cmp byte [gp_train_mode],0
    je gp104_dit_run
%ifdef GP104_LIVE
    cmp byte [live_mode],0
    jne live_run
%endif
    jmp gp104_train_run
%endif
    ret
%endif

%ifdef GP104_VA64
GP_CHUNK equ 0x800000
; One outstanding GPFIFO entry. PB and QMD may only be reused after the
; engine's sysmem release. The compute probe left GP_PUT at 1 on this same GR/CE runlist.
section .bss
; Separate working descriptor so reseeding always starts with vec_add.
qmd: resb 256
cbuf: resb 512
%if cbuf-qmd != 256 || $-qmd != 768
    %error GP104 QMD and CB0 must be contiguous
%endif
section .text
; eax=program byte offset, edx=registers, ecx=static shared bytes.
; cbuf contains block.xyz, grid.xyz and up to 24 64-bit arguments (0x140..0x1FF).
; QMDV02_01 MW(561:544) is in bytes (256-byte granularity), MW(991:984) is per thread.
; Pascal has no L1_CONFIGURATION field. Keep global caching (bit 134)
; and cache invalidations from the compute probe template. Reserve barrier slot 0.
gp104_pack_qmd:
    mov [qmd+8*4],eax
    add ecx,255
    and ecx,-256
    mov [qmd+17*4],ecx
    mov [qmd+30*4+3],dl
    test ecx,ecx
    setnz al
    shl al,3
    mov [qmd+29*4+3],al
    mov eax,[cbuf+8]
    mov [qmd+74],ax
    mov eax,[cbuf+12]
    mov [qmd+76],ax
    mov eax,[cbuf+16]
    mov [qmd+78],ax
    mov rax,[cbuf+20]
    mov [qmd+48],rax
    mov eax,[cbuf+28]
    mov [qmd+56],eax
    lea rsi,[qmd]
    lea rdi,[r14+SRC+VA_QMD-VA_SRC]
    mov ecx,768/4
    rep movsd
    ret

; Full 3D grid/block launch ABI supporting up to 24 64-bit arguments in cbuf[0x140..0x1FF].
; Explicit dimension writes guarantee no stale block.yz / grid.z carry-over across launches.
%macro gp_launch_3d 7-31
    %if (%0 - 7) > 24
        %error gp_launch_3d exceeds 24 QMD ABI arguments
    %endif
    mov eax,%2
    mov [cbuf+20],eax
    mov eax,%3
    mov [cbuf+24],eax
    mov eax,%4
    mov [cbuf+28],eax
    mov eax,%5
    mov [cbuf+8],eax
    mov eax,%6
    mov [cbuf+12],eax
    mov eax,%7
    mov [cbuf+16],eax
    %rotate 7
    %assign argno 0
    %rep %0-7
        mov eax,%1
        mov [cbuf+0x140+8*argno],rax
        %rotate 1
        %assign argno argno+1
    %endrep
    mov eax,%1 %+ _sm61-vec_add_sm61
    mov edx,%1 %+ _sm61_regs
    mov ecx,%1 %+ _sm61_shared
    call gp104_launch_qmd
%endmacro

; 2D grid / 1D block convenience wrapper (resets grid.z=block.y=block.z=1, up to 24 args).
%macro gp_launch 4-28
    %if (%0 - 4) > 24
        %error gp_launch exceeds 24 QMD ABI arguments
    %endif
    mov eax,%2
    mov [cbuf+20],eax
    mov eax,%3
    mov [cbuf+24],eax
    mov dword [cbuf+28],1
    mov eax,%4
    mov [cbuf+8],eax
    mov dword [cbuf+12],1
    mov dword [cbuf+16],1
    %rotate 4
    %assign argno 0
    %rep %0-4
        mov eax,%1
        mov [cbuf+0x140+8*argno],rax
        %rotate 1
        %assign argno argno+1
    %endrep
    mov eax,%1 %+ _sm61-vec_add_sm61
    mov edx,%1 %+ _sm61_regs
    mov ecx,%1 %+ _sm61_shared
    call gp104_launch_qmd
%endmacro

; 64-bit full 3D grid/block launch ABI supporting up to 24 64-bit arguments in cbuf[0x140..0x1FF].
; Every argument must be a 64-bit operand (qword [mem], r64 != rax, or immediate).
%macro gp_launch_3d64 7-31
    %if (%0 - 7) > 24
        %error gp_launch_3d64 exceeds 24 QMD ABI arguments
    %endif
    mov eax,%2
    mov [cbuf+20],eax
    mov eax,%3
    mov [cbuf+24],eax
    mov eax,%4
    mov [cbuf+28],eax
    mov eax,%5
    mov [cbuf+8],eax
    mov eax,%6
    mov [cbuf+12],eax
    mov eax,%7
    mov [cbuf+16],eax
    %rotate 7
    %assign argno 0
    %rep %0-7
        mov rax,%1
        mov [cbuf+0x140+8*argno],rax
        %rotate 1
        %assign argno argno+1
    %endrep
    mov eax,%1 %+ _sm61-vec_add_sm61
    mov edx,%1 %+ _sm61_regs
    mov ecx,%1 %+ _sm61_shared
    call gp104_launch_qmd
%endmacro

; 64-bit 2D grid / 1D block convenience wrapper (resets grid.z=block.y=block.z=1, up to 24 64-bit args).
%macro gp_launch64 4-28
    %if (%0 - 4) > 24
        %error gp_launch64 exceeds 24 QMD ABI arguments
    %endif
    mov eax,%2
    mov [cbuf+20],eax
    mov eax,%3
    mov [cbuf+24],eax
    mov dword [cbuf+28],1
    mov eax,%4
    mov [cbuf+8],eax
    mov dword [cbuf+12],1
    mov dword [cbuf+16],1
    %rotate 4
    %assign argno 0
    %rep %0-4
        mov rax,%1
        mov [cbuf+0x140+8*argno],rax
        %rotate 1
        %assign argno argno+1
    %endrep
    mov eax,%1 %+ _sm61-vec_add_sm61
    mov edx,%1 %+ _sm61_regs
    mov ecx,%1 %+ _sm61_shared
    call gp104_launch_qmd
%endmacro

%ifndef GP104_LAYOUT_ONLY
section .bss
gp_put: resd 1
gp_idle_hook: resq 1
dispatch_rsp: resq 1
dispatch_id: resd 1
dispatch_t0: resq 1
va64_a: resq 1
va64_b: resq 1
va64_c: resq 1
section .data
bulk_pb:
    dd INC4(0,1),0xc1b5
    dd INC4(0x400,4),0,0,0,0
    dd INC4(0x240,3),0,QMD_SEM,0xc1c0beef
    dd INC4(0x418,2),0,1
    dd INC4(0x300,1),0x18e
bulk_end:
section .text
; rdi=VRAM VA (64-bit), rsi=host, ecx=bytes. Keep SRC's low half for HS,
; FECS patch list and descriptors even during the biggest transfer.
gp104_ce_h2d:
    xor r8d,r8d
    jmp gp104_copy
; rdi=host, rsi=VRAM VA (64-bit), ecx=bytes
gp104_ce_d2h:
    xchg rdi,rsi
    mov r8d,1
gp104_copy:
    mov r9,rdi
    mov r10,rsi
    mov r11d,ecx
.chunk:
    test r11d,r11d
    jz .done
    mov edx,GP_CHUNK
    cmp r11d,edx
    cmovb edx,r11d
    mov [bulk_pb+12*4],edx
    mov [dispatch_id],r9d
    mov rax,r9
    shr rax,32
    test r8d,r8d
    jnz .read
    mov rsi,r10
    lea rdi,[r14+SRC+0x800000]
    mov ecx,edx
    rep movsb
    mov dword [bulk_pb+3*4],0
    mov dword [bulk_pb+4*4],VA_SRC+0x800000
    mov [bulk_pb+5*4],eax
    mov [bulk_pb+6*4],r9d
    jmp .send
.read:
    mov [bulk_pb+3*4],eax
    mov [bulk_pb+4*4],r9d
    mov dword [bulk_pb+5*4],0
    mov dword [bulk_pb+6*4],VA_DST
.send:
    lea rsi,[bulk_pb]
    mov ecx,(bulk_end-bulk_pb)/4
    call gp_submit
    test r8d,r8d
    jz .next
    lea rsi,[r14+DST]
    mov rdi,r10
    mov ecx,edx
    rep movsb
.next:
    add r9,rdx
    add r10,rdx
    sub r11d,edx
    jmp .chunk
.done:
    ret

; rdi=dst VRAM VA (64-bit), rsi=src VRAM VA (64-bit), rcx=bytes (64-bit, non-overlapping).
gp104_ce_d2d:
    mov r9,rdi
    mov r10,rsi
    mov r11,rcx
.chunk:
    test r11,r11
    jz .done
    mov edx,0x1000000           ; 16 MiB per CE launch
    cmp r11,rdx
    cmovb rdx,r11
    mov [bulk_pb+12*4],edx
    mov [dispatch_id],r9d
    mov rax,r10
    shr rax,32
    mov [bulk_pb+3*4],eax
    mov [bulk_pb+4*4],r10d
    mov rax,r9
    shr rax,32
    mov [bulk_pb+5*4],eax
    mov [bulk_pb+6*4],r9d
    lea rsi,[bulk_pb]
    mov ecx,(bulk_end-bulk_pb)/4
    call gp_submit
    add r9,rdx
    add r10,rdx
    sub r11,rdx
    jmp .chunk
.done:
    ret

; Self-test 64-bit GMMU (PD1[1..13]), CE 64-bit OFFSET_IN/OUT_UPPER, and gp_launch64
; above the 4 GiB boundary at 0x1_0000_0000 (4.0 GiB) and 0x1_B000_0000 (6.75 GiB).
gp104_va64_selftest:
    mov rax,0x10000c000
    cmp [gp_va_limit],rax
    jb .skip
    push rbx
    mov rbx,0x100000000
    call .probe_at
    jc .fail
    mov rax,0x1b000c000
    cmp [gp_va_limit],rax
    jb .ok
    mov rbx,0x1b0000000
    call .probe_at
    jc .fail
    ; Non-aliasing check: write distinct sentinels to 0x1_B000_8000 (PD1[13]) and
    ; 0xB000_8000 (PD1[5], matching low 32 bits to catch bit-32 truncation), then verify
    ; all three addresses (PD1[13], PD1[5], PD1[8]) retain independent data.
    lea rdi,[r14+C_HOST]
    mov eax,0x5a5a5a5a
    mov ecx,4096
    rep stosd
    mov rdi,0x1b0008000
    lea rsi,[r14+C_HOST]
    mov ecx,16384
    call gp104_ce_h2d
    lea rdi,[r14+C_HOST]
    mov eax,0xa5a5a5a5
    mov ecx,4096
    rep stosd
    mov rdi,0xb0008000
    lea rsi,[r14+C_HOST]
    mov ecx,16384
    call gp104_ce_h2d
    mov rbx,0x1b0008000
    lea rdi,[r14+C_HOST]
    mov rsi,rbx
    mov ecx,16384
    call gp104_ce_d2h
    lea rdi,[r14+C_HOST]
    mov eax,0x5a5a5a5a
    mov ecx,4096
    repe scasd
    jne .alias_sentinel_fail
    mov rbx,0xb0008000
    lea rdi,[r14+C_HOST]
    mov rsi,rbx
    mov ecx,16384
    call gp104_ce_d2h
    lea rdi,[r14+C_HOST]
    mov eax,0xa5a5a5a5
    mov ecx,4096
    repe scasd
    jne .alias_sentinel_fail
    mov rbx,0x100008000
    lea rdi,[r14+C_HOST]
    mov rsi,rbx
    mov ecx,16384
    call gp104_ce_d2h
    call check_vec
    test eax,eax
    jnz .alias_vec_fail
.ok:
    line 'VA64_PROBE_OK'
    pop rbx
.skip:
    clc
    ret
.alias_sentinel_fail:
    mov eax,1
.alias_vec_fail:
    call .probe_bad
.fail:
    pop rbx
    stc
    ret
.probe_at:
    mov [va64_a],rbx
    lea rax,[rbx+0x4000]
    mov [va64_b],rax
    lea rax,[rbx+0x8000]
    mov [va64_c],rax
    lea rdi,[r14+C_HOST]
    mov eax,0xdeadbeef
    mov ecx,4096
    rep stosd
    mov rdi,[va64_a]
    lea rsi,[r14+A_HOST]
    mov ecx,16384
    call gp104_ce_h2d
    mov rdi,[va64_b]
    lea rsi,[r14+B_HOST]
    mov ecx,16384
    call gp104_ce_h2d
    mov rdi,[va64_c]
    lea rsi,[r14+C_HOST]
    mov ecx,16384
    call gp104_ce_h2d
    gp_launch64 vec_add,16,1,256,[va64_a],[va64_b],[va64_c],4096
    lea rdi,[r14+C_HOST]
    mov eax,0xbadc0de5
    mov ecx,4096
    rep stosd
    lea rdi,[r14+C_HOST]
    mov rsi,[va64_c]
    mov ecx,16384
    call gp104_ce_d2h
    call check_vec
    test eax,eax
    jnz .probe_bad
    clc
    ret
.probe_bad:
    say 'VA64_MISMATCH='
    call decimal
    say ' BASE='
    mov rax,rbx
    call hex16
    call newline
    stc
    ret

gp104_launch_qmd:
    mov [dispatch_id],eax
    call gp104_pack_qmd
    lea rsi,[compute_end-16]
    mov ecx,4
gp_submit:
    mov dword [r14+SEM+64],0
    mov eax,[gp_put]
    mov dword [r14+FIFO+rax*8],VA_PB
    mov edi,ecx
    shl edi,10
    mov [r14+FIFO+rax*8+4],edi
    lea rdi,[r14+PB]
    rep movsd
    inc eax
    and eax,511
    mov [gp_put],eax
    mfence
    mov [r12+VA_USER+0x8c],eax
    mfence
    mov eax,[r15]
    push rdx
    rdtsc
    shl rdx,32
    or rax,rdx
    mov [dispatch_t0],rax
    mov rcx,16000000000
.wait:
    pause
    cmp dword [r14+SEM+64],0xc1c0beef
    je .done
    test ecx,4095
    jnz .again
    cmp qword [gp_idle_hook],0
    je .faults
    call gp_call_idle
.faults:
    test ecx,0xffff
    jnz .again
    call gp_check_faults
%ifdef GP104_FW
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,[dispatch_t0]
    imul rdx,[tsc_ms],120000
    test rdx,rdx
    jz .again
    cmp rax,rdx
    jae gp_dispatch_error
%endif
.again:
    dec rcx
    jnz .wait
    jmp gp_dispatch_error
.done:
    pop rdx
    mfence
%ifdef GP104_LIVE
    ; Short submissions may never reach the long-wait polling interval.
    test byte [gp_put],63
    jnz .refresh
    cmp qword [gp_idle_hook],0
    je .refresh
    call gp_call_idle
.refresh:
    cmp byte [live_refresh],0
    jne live_refresh_done
%endif
    ret

; Each submission has already completed. Check faults at phase boundaries.
gp104_sync:
    mfence
gp_check_faults:
    push rbx
    mov ebx,[pbdma]
    mov eax,[r15+0x2100]
    and eax,0x3fffffff
    or eax,[r15+0x259c]
    or eax,[r15+0x400100]
    or eax,[r15+0x400108]
    or eax,[r15+rbx+0x40108]
    or eax,[r15+rbx+0x40148]
    pop rbx
    jnz gp_dispatch_error
    ret

; Non-reentrant x64 callback. Preserve volatile registers and shadow space.
gp_call_idle:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,32+512
    fxsave64 [rsp+32]
    call [gp_idle_hook]
    fxrstor64 [rsp+32]
    mov rsp,rbp
    pop rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

gp_dispatch_error:
    mov rsp,[dispatch_rsp]
    call gr_idle
    show 'DIT_DISPATCH=',[dispatch_id]
    show 'GP_PUT=',[gp_put]
    show 'GP_GET=',[r14+USERD+0x88]
    jmp dispatch_vec.failed
%ifdef GP104_UNIFIED
gp104_abort_run:
    mov rsp,[dispatch_rsp]
    call gp104_sync
    call gr_idle
    jc gp_dispatch_error
    ret
%include "uefi/gp104_dit.inc"
%include "uefi/gp104_train.inc"
%include "uefi/gp104_vae.inc"
%endif
%endif
%endif
