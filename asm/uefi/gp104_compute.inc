; Host buffers use the probe's coherent small pages. VA 0x20000 is in the
; first VRAM large page, outside RAMFC and the WPR pair.
VA_CODE equ 0x20000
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
%ifdef GP104_UNIFIED
    cmp byte [gp_train_mode],0
    jne gp104_train_run
    jmp gp104_dit_run
%endif
    ret
%endif

%ifdef GP104_UNIFIED
; One outstanding GPFIFO entry. PB and QMD may only be reused after the
; engine's sysmem release. The compute probe left GP_PUT at 1 on this same GR/CE runlist.
section .bss
; Separate working descriptor so reseeding always starts with vec_add.
qmd: resb 256
cbuf: resb 512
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

%ifndef GP104_LAYOUT_ONLY
section .bss
gp_put: resd 1
dispatch_rsp: resq 1
dispatch_id: resd 1
dispatch_t0: resq 1
section .data
bulk_pb:
    dd INC4(0,1),0xc1b5
    dd INC4(0x400,4),0,0,0,0
    dd INC4(0x240,3),0,QMD_SEM,0xc1c0beef
    dd INC4(0x418,2),0,1
    dd INC4(0x300,1),0x18e
bulk_end:
section .text
; edi=VRAM VA, rsi=host, ecx=bytes. Keep SRC's low half for HS,
; FECS patch list and descriptors even during the biggest transfer.
gp104_ce_h2d:
    xor r8d,r8d
    jmp gp104_copy
; rdi=host, esi=VRAM VA, ecx=bytes
gp104_ce_d2h:
    xchg rdi,rsi
    mov r8d,1
gp104_copy:
    mov r9d,edi
    mov r10,rsi
    mov r11d,ecx
.chunk:
    test r11d,r11d
    jz .done
    mov edx,0x800000
    cmp r11d,edx
    cmovb edx,r11d
    mov [bulk_pb+12*4],edx
    mov [dispatch_id],r9d
    test r8d,r8d
    jnz .read
    mov rsi,r10
    lea rdi,[r14+SRC+0x800000]
    mov ecx,edx
    rep movsb
    mov dword [bulk_pb+4*4],VA_SRC+0x800000
    mov [bulk_pb+6*4],r9d
    jmp .send
.read:
    mov [bulk_pb+4*4],r9d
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
    add r9d,edx
    add r10,rdx
    sub r11d,edx
    jmp .chunk
.done:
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
    pop rdx
    mov rcx,4000000000
.wait:
    pause
    cmp dword [r14+SEM+64],0xc1c0beef
    je .done
    test ecx,0xffff
    jnz .again
    mov eax,[r15+0x259c]
    or eax,[r15+0x400108]
    jnz gp_dispatch_error
    mov rax,[tsc_ms]
    test rax,rax
    jz .again
    push rdx
    imul rax,60000
    mov rdi,rax
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,[dispatch_t0]
    pop rdx
    cmp rax,rdi
    jae gp_dispatch_error
.again:
    dec rcx
    jnz .wait
    jmp gp_dispatch_error
.done:
    mfence
    ret
gp_dispatch_error:
    mov rsp,[dispatch_rsp]
    show 'DIT_DISPATCH=',[dispatch_id]
    show 'GP_PUT=',[gp_put]
    show 'GP_GET=',[r14+USERD+0x88]
    jmp dispatch_vec.failed
%include "uefi/gp104_dit.inc"
%include "uefi/gp104_train.inc"
%endif
%endif
