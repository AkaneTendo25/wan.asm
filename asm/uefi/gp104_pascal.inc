; GP104 (nv134): Nouveau engine/device/base.c selects gp102 CE/FB,
; gp100 FIFO/MMU and gm107 BAR. PD1[1..13] map up to 6.5 GiB VRAM for tensor storage.
%ifdef GP104_UNIFIED
%define GP104_VA64
%elifdef GP104_VA64_PROBE
%define GP104_VA64
%endif
PD3 equ 0x40000
PD2 equ 0x41000
PD1 equ 0x42000
PD0 equ 0x43000
SPT equ 0x44000
INST1 equ 0x45000
INST2 equ 0x46000
CHANNEL equ 0x47000
RUN equ 0x48000
USERD equ 0x49000
FIFO equ 0x4a000
PB equ 0x4b000
SEM equ 0x4c000
DMA_SPT equ 0x50000
SRC equ 0x200000
DST equ 0x1200000
SIZE_DMA equ 0x1000000
VRAM equ 0x04000000
RAMFC equ VRAM+0x10000
VA_USER equ 0x200000
VA_FIFO equ VA_USER+4096
VA_PB equ VA_FIFO+4096
VA_SEM equ VA_PB+4096
VA_SRC equ 0x1000000
VA_DST equ 0x2000000
VA_VRAM equ 0x3000000
PAYLOAD equ 0x1337c0de

section .bss
bdf: resd 1
bar0: resq 1
bar1: resq 1
bar2: resq 1
pci_old: resw 1
crc_src: resd 1
crc_table: resd 256
gp_vram_mib: resd 1
gp_va_limit: resq 1
section .rodata
; clc06f.h DMA_INCR, clc1b5.h PASCAL_DMA_COPY_B
%define INC4(m,n) (0x20000000 | ((n)<<16) | (4<<13) | ((m)>>2))
commands:
    dd INC4(0,1),0xc1b5
    dd INC4(0x400,4),0,VA_SRC,0,VA_VRAM
    dd INC4(0x418,2),SIZE_DMA,1
    dd INC4(0x300,1),0x186
    dd INC4(0x400,4),0,VA_VRAM,0,VA_DST
    dd INC4(0x240,3),0,VA_SEM,PAYLOAD
    dd INC4(0x418,2),SIZE_DMA,1
    dd INC4(0x300,1),0x18e
WORDS equ ($-commands)/4
section .text
crc32_dma:
    mov ecx,SIZE_DMA
crc32_bytes:
    lea rdi,[crc_table]
    mov eax,-1
.byte:
    movzx edx,byte [rsi]
    xor dl,al
    shr eax,8
    xor eax,[rdi+rdx*4]
    inc rsi
    dec ecx
    jnz .byte
    not eax
    ret

prepare_dma:
    mov rbx,[arena]
    lea rdi,[crc_table]
    xor edx,edx
.entry:
    mov eax,edx
    mov ecx,8
.bit:
    shr eax,1
    jnc .skip
    xor eax,0xedb88320
.skip:
    loop .bit
    stosd
    inc edx
    cmp edx,256
    jb .entry
    lea rdi,[rbx+SRC]
    mov eax,0x12345678
    mov ecx,SIZE_DMA/4
.pattern:
    imul eax,eax,1664525
    add eax,1013904223
    stosd
    dec ecx
    jnz .pattern
    mov ecx,SIZE_DMA/4
    mov eax,0xa5a5a5a5
    rep stosd
    lea rsi,[rbx+SRC]
    call crc32_dma
    mov [crc_src],eax
    say 'CRC32_SRC='
    mov eax,[crc_src]
    call hex8
    call newline

    ; vmmgp100.c: host PDE target 2, VOL. PD0 has 256 dual entries.
%macro host_entry 3
    lea rax,[rbx+%2]
    shr rax,4
    or al,%3
    mov [rbx+%1],rax
%endmacro
    host_entry PD3,PD2,12
    host_entry PD2,PD1,12
    host_entry PD1,PD0,12
    mov qword [rbx+PD0],(VRAM>>4)|9
    host_entry PD0+16+8,SPT,12
%assign i 0
%rep 4
    host_entry SPT+i*8,USERD+i*4096,13
%assign i i+1
%endrep
    ; gp100_vmm: HOST is advertised only for 4 KiB pages. SRC and
    ; DST are contiguous in both spaces, with one SPT per 2 MiB.
    lea rax,[rbx+DMA_SPT]
    shr rax,4
    or al,12
    lea rdi,[rbx+PD0+(VA_SRC>>17)+8]
    mov ecx,2*SIZE_DMA>>21
.tables:
    mov [rdi],rax
    add rdi,16
    add rax,4096>>4
    loop .tables
    lea rax,[rbx+SRC]
    shr rax,4
    or al,13
    lea rdi,[rbx+DMA_SPT]
    mov ecx,2*SIZE_DMA>>12
.pages:
    stosq
    add rax,4096>>4
    loop .pages
    ; VRAM supports aligned 2 MiB leaves.
    xor ecx,ecx
.huge:
    mov eax,ecx
    shl eax,13
    add eax,((VRAM+SIZE_DMA)>>4)+9
    mov [rbx+PD0+(VA_VRAM>>17)+rcx],rax
    add ecx,16
    cmp ecx,8*16
    jb .huge
%ifdef GP104_VA64
    ; Keep PD1[0] for compute setup, including BAR apertures, code and GR context.
    ; VA 512 MiB..7.0 GiB -> physical 1.0..7.5 GiB, above SHADOW/WPR (trimmed dynamically if VRAM < 8 GiB).
%assign bank 1
%rep 13
    host_entry PD1+bank*8,0x60000+(bank-1)*4096,12
%assign bank bank+1
%endrep
    lea rdi,[rbx+0x60000]
    mov rax,(0x40000000>>4)|9
    mov ecx,13*256
.tensor:
    mov [rdi],rax
    add rax,0x200000>>4
    add rdi,16
    loop .tensor
%endif
    lea rax,[rbx+PD3+0xc06]       ; VER2 | 64K | VOL | HOST
%macro instance 2
    mov [rbx+%1+0x200],rax
    mov rcx,(%2)-1
    mov [rbx+%1+0x208],rcx
%endmacro
    instance INST1,0x10000000
    instance INST2,0x2000000
%ifdef GP104_VA64
    instance CHANNEL,0x1c0000000
    mov rax,0x1c0000000
    mov [gp_va_limit],rax
%else
    instance CHANNEL,0x20000000
    mov qword [gp_va_limit],0x20000000
%endif
    ; gk104_chan_ramfc_write: coherent physical USERD, 512 GP entries.
    lea rdi,[rbx+CHANNEL]
    lea rax,[rbx+USERD+2]
    mov [rdi+8],rax
    mov dword [rdi+0x10],0xface
    mov dword [rdi+0x30],0xfffff902
    mov dword [rdi+0x48],VA_FIFO
    mov dword [rdi+0x4c],9<<16
    mov dword [rdi+0x84],0x20400000
    mov dword [rdi+0x94],0x30000fff
    mov dword [rdi+0x9c],0x100
    mov dword [rdi+0xac],0x1f
    mov dword [rdi+0xb8],0xf8000000
    mov dword [rdi+0xf8],0x10003080
    mov dword [rdi+0xfc],0x10000010
    ; gk110 group 0, gp100 channel 0, runq 0. VRAM instance mirror.
    mov dword [rbx+RUN],(1<<26)|(128<<18)|(3<<14)|0x2000
    mov dword [rbx+RUN+12],RAMFC>>12
    mov dword [rbx+FIFO],VA_PB
    mov dword [rbx+FIFO+4],WORDS<<10
    lea rsi,[commands]
    lea rdi,[rbx+PB]
    mov ecx,WORDS
    rep movsd
    ret

section .bss
saved_window: resd 1
saved_bar1: resd 1
saved_bar2: resd 1
screen_mark: resq 1
saved_pmc: resd 1
saved_dma: resd 1
saved_user: resd 1
saved_timeout: resd 1
saved_cfg: resd 1
pbdma: resd 1
run_id: resd 1
engine: resd 1
reset_bit: resd 1
changed: resb 1
section .rodata
pattern: dd 0xdeadbeef,0xcafebabe,0x12345678,0xa5a55a5a
section .text
%macro show 2
    say %1
    mov eax,%2
    call hex8
    call newline
%endmacro
%include "uefi/gp104_clk.inc"
%macro aperture 4
    cmp ebx,0x24
    ja %%bad
    mov eax,ebx
    call config
    add ebx,4
    mov r13d,eax
    and eax,7
    jz %%low
    cmp eax,4
    jne %%bad
    cmp ebx,0x24
    ja %%bad
    mov eax,ebx
    call config
    add ebx,4
    shl rax,32
    or r13,rax
%%low:
    and r13,-16
    jz %%bad
    test r13d,%2-1
    jnz %%bad
    mov [%1],r13
    say %4
    mov rax,r13
    call hex16
    call newline
    mov rax,r13
    lea rdx,[rax+%2]
    cmp rdx,rax
    jbe %%bad
    mov ecx,%3
%ifidni %1,bar2
    ; GOP may already map part of BAR2 WC. Keep one PAT type throughout.
    cmp rax,[fb_end]
    jae %%map
    cmp rdx,[gp_gop_base]
    jbe %%map
    mov ecx,0x1083
%%map:
%endif
    call map_range
    jmp %%done
%%bad:
    say %4
    line 'invalid type, base or range'
    stc
    ret
%%done:
%endmacro

map_apertures:
    mov ebx,0x10
    aperture bar0,0x1000000,0x9b,'BAR0='
    aperture bar1,0x10000000,0x1083,'BAR1='
    aperture bar2,0x2000000,0x9b,'BAR2='
    clc
    ret

probe_gpu:
    mov r12d,[bdf]
    mov eax,4
    call config
    mov [pci_old],ax
    say 'PCI_COMMAND='
    mov ax,[pci_old]
    call hex4
    call newline
    call map_apertures
    jc .invalid
    mov rax,cr3
    mov cr3,rax
    mov eax,4
    call config
    or ax,6
    mov byte [changed],1
    out dx,ax
    mov eax,4
    call config
    and eax,6
    cmp eax,6
    jne .command
    mov r15,[bar0]
    mov r14,[arena]
    show 'PMC_BOOT_0=',[r15]
    mov eax,[r15]
    shr eax,20
    and eax,0x1ff
    cmp eax,0x134
    jne .chip
    show 'PMC_ENABLE=',[r15+0x200]
    show 'FBPS=',[r15+0x22438]
    show 'FBPAS_PER_FBP=',[r15+0x22458]
    show 'FUSE_21C14=',[r15+0x21c14]
    show 'FUSE_21C18=',[r15+0x21c18]
    show 'FBP_DISABLE=',[r15+0x21d38]
    show 'BCAST_10F20C=',[r15+0x10f20c]
    show 'LOCAL_MEMORY_RANGE=',[r15+0x100ce0]
    call fbpa_sum
    mov ecx,[r15+0x100ce0]
    call local_mib
    mov ebx,eax
    say 'VRAM_MIB='
    mov eax,ebx
    call decimal
    call newline
    cmp ebx,4096
    jb .memory
    cmp ebx,16384
    ja .memory
    cmp ebx,8192
    jne .test
    line 'VRAM_8192_OK'
.test:
%ifdef GP104_FW
%ifndef GP104_UNIFIED
    call gp104_clock_probe
%endif
%endif
    call gp104_therm_guard
    jc .too_hot
    mov [gp_vram_mib],ebx
%ifdef GP104_VA64
    ; Trim PD1[1..13] and CHANNEL va_limit dynamically for cards with < 8 GiB VRAM.
    mov eax,ebx
    sub eax,1536
    shr eax,9
    cmp eax,13
    jbe .va_cap
    mov eax,13
.va_cap:
    mov ecx,eax
    inc ecx
    mov rdx,rcx
    shl rdx,29
    mov [gp_va_limit],rdx
    dec rdx
    mov [r14+CHANNEL+0x208],rdx
.va_trim:
    cmp ecx,14
    jae .va_logged
    mov qword [r14+PD1+rcx*8],0
    inc ecx
    jmp .va_trim
.va_logged:
    say 'VA_LIMIT='
    mov rax,[gp_va_limit]
    call hex16
    call newline
%endif
    mov eax,[r15+0x1700]
    mov [saved_window],eax
    mov eax,[r15+0x1704]
    mov [saved_bar1],eax
    mov eax,[r15+0x1714]
    mov [saved_bar2],eax
    show 'BAR1_BLOCK=',[saved_bar1]
    show 'BAR2_BLOCK=',[saved_bar2]
    ; gp102_fb_vpr_scrub_required selects VPR_INFO index 2.
    mov dword [r15+0x100cd0],2
    show 'VPR_INFO_2=',[r15+0x100cd0]
    show 'VRAM_SCRATCH=',VRAM
    show 'PRAMIN_OLD=',[saved_window]
    mov byte [changed],2
    mov dword [r15+0x1700],VRAM>>16
    cmp dword [r15+0x1700],VRAM>>16
    jne .bad
    mov dword [r15+0x700000],0x55aa1337
    show 'PRAMIN_DATA=',[r15+0x700000]
    cmp dword [r15+0x700000],0x55aa1337
    jne .bad
    line 'PRAMIN_RW_OK'
    ; Runlist instance address has no aperture field. Mirror into VRAM.
    lea rsi,[r14+CHANNEL]
    lea rdi,[r15+0x710000]
    mov ecx,1024
    rep movsd
    mfence
    mov eax,[r14+CHANNEL+0x200]
    cmp eax,[r15+0x710200]
    jne .bad
    ; Never render GOP pixels through a temporary BAR mapping.
    sfence
    mov rax,[log_len]
    mov [screen_mark],rax
    mov byte [screen_off],1
    mov byte [changed],3
    lea rax,[r14+INST1]
    shr rax,12
    or eax,0xa0000000
    mov [r15+0x1704],eax
    call wait_bars
    jc .bad
    mov r12,[bar1]
    lea rsi,[pattern]
    mov rdi,r12
    mov ecx,4
    rep movsd
    sfence
    mov eax,[r15]
    lea rsi,[pattern]
    mov rdi,r12
    mov ecx,4
    repe cmpsd
    jne .bad
    lea rsi,[pattern]
    lea rdi,[r15+0x700000]
    mov ecx,4
    repe cmpsd
    jne .bad
    line 'BAR1_RW_OK'
    lea rax,[r14+INST2]
    shr rax,12
    or eax,0xa0000000
    mov [r15+0x1714],eax
    call wait_bars
    jc .bad
    mov r13,[bar2]
    add r13,VA_USER
    mov dword [r14+USERD+0x1fc],0x137acafe
    mfence
    mov ebx,[r13+0x1fc]
    cmp ebx,0x137acafe
    jne .bar2_bad
    mov dword [r13+0x1fc],0
    sfence
    mov eax,[r15]
    ; g84_bar_flush (also used by gm107). A BAR0 read alone can
    ; complete before the GPU's downstream write reaches CPU RAM.
    mov dword [r15+0x70000],1
    mov ecx,100000
.flush:
    pause
    test dword [r15+0x70000],2
    loopnz .flush
    jnz .bar2_bad
    mov edi,[r13+0x1fc]
    test edi,edi
    jnz .bar2_bad
    mov ecx,100000
.visible:
    pause
    cmp dword [r14+USERD+0x1fc],0
    loopnz .visible
    jne .bar2_bad
    line 'BAR2_MMU_OK'
    jmp submit_ce
.bar2_bad:
    mov edi,[r14+USERD+0x1fc]
    show 'BAR2_RD1=',ebx
    show 'USERD_RD=',edi
    show 'BAR2_RD2=',[r13+0x1fc]
    show 'BAR2_VA0=',[r13-VA_USER]
    show 'BAR2_SRC=',[r13-VA_USER+VA_SRC]
    show 'HOST_SRC=',[r14+SRC]
    show 'BAR1_USER=',[r12+VA_USER+0x1fc]
    jmp .bad
.too_hot:
    ret
.command:
    line 'PCI_COMMAND memory/bus master disabled'
    jmp .invalid
.chip:
    line 'PMC_BOOT_0 chip mismatch'
    jmp .invalid
.memory:
    line 'VRAM_MIB out of range'
.invalid:
    mov r12d,[bdf]                ; fbpa_sum uses r12 as its partition index
    mov ebx,0x10
.dump:
    say 'PCI_BAR@'
    mov eax,ebx
    call hex2
    say '='
    mov eax,ebx
    call config
    call hex8
    call newline
    add ebx,4
    cmp ebx,0x24
    jbe .dump
    ret
.bad:
    line 'PRAMIN/BAR verification failed'
    show 'PRAMIN_WINDOW=',[r15+0x1700]
    show 'BAR1_CURRENT=',[r15+0x1704]
    show 'BAR2_CURRENT=',[r15+0x1714]
    show 'BAR_STATUS=',[r15+0x1710]
    show 'MMU_CTRL=',[r15+0x100c80]
    jmp diagnostics

; gp102_fb_vidmem_size, used by nv134. Bit 30 reserves 1/16.
local_mib:
    mov edx,ecx
    mov eax,ecx
    shr eax,16
    cmp ax,0xbadf
    je .invalid
    cmp ecx,-1
    je .invalid
    mov eax,ecx
    shr eax,4
    and eax,63
    and ecx,15
    shl eax,cl
    test edx,1<<30
    jz .done
    imul eax,15
    shr eax,4
.done:
    ret
.invalid:
    xor eax,eax
    ret

decimal:
    xor edx,edx
    mov ecx,10
    div ecx
    push rdx
    test eax,eax
    jz .digit
    call decimal
.digit:
    pop rax
    add al,'0'
    jmp putc

; Independent GP100-style diagnostic (gm107 + gm200 + ramgp100).
fbpa_sum:
    xor ebx,ebx
    xor r12d,r12d
    xor r13d,r13d
    cmp dword [r15+0x22438],32
    ja .skip
    cmp dword [r15+0x22458],32
    ja .skip
.next:
    cmp r12d,32
    jae .done
    mov eax,r12d
    xor edx,edx
    mov ecx,[r15+0x22458]
    test ecx,ecx
    jz .skip
    div ecx
    cmp eax,[r15+0x22438]
    jae .done
    mov edx,[r15+0x21d38]
    bt edx,eax
    jc .advance
    mov edx,[r15+0x21c14]
    bt edx,r12d
    jc .advance
    mov eax,r12d
    shl eax,14
    mov r13d,[r15+rax+0x90020c]
    say 'FBPA '
    mov eax,r12d
    call hex2
    show '=',r13d
    cmp r13d,16384
    ja .skip
    add ebx,r13d
.advance:
    inc r12d
    jmp .next
.done:
    say 'FBPA_SUM_MIB='
    mov eax,ebx
    call decimal
    call newline
.skip:
    ret

; gm107_bar, gf100_vmm_invalidate and gp100_vmm_invalidate_pdb.
wait_bars:
    mov ecx,100000
.busy:
    test dword [r15+0x1710],15
    jz .ready
    pause
    loop .busy
    stc
    ret
.ready:
    mov ecx,100000
.slot:
    test dword [r15+0x100c80],0xff0000
    jnz .send
    pause
    loop .slot
    stc
    ret
.send:
    lea rax,[r14+PD3]
    shr rax,8
    or al,2
    mov [r15+0x100cb8],eax
    mov dword [r15+0x100cec],0
    mov eax,0x80000001
%ifdef GP104_LIVE
    cmp byte [live_fw_window],0
    jne .all
%endif
    cmp byte [changed],3
    jae .issue
.all:
    or al,2                       ; ALL_PDB on firmware restore
.issue:
    mov [r15+0x100cbc],eax
    mov ecx,100000
.queued:
    test dword [r15+0x100c80],0x8000
    jnz .ok
    pause
    loop .queued
    stc
.ok:
    ret

; subdev/top/gk104.c. Accumulate ENUM and ENGINE_TYPE until CHAIN=0.
find_ce:
    xor r10d,r10d
    jmp find_engine
; PTOP also lists a graphics copy engine. PBDMA raises ENG_RESET if
; that CE is held in reset, even for a compute-only pushbuffer.
gr_ce_mask:
    mov r10d,2
    jmp find_engine
find_gr:
    mov r10d,1
find_engine:
    lea rsi,[r15+0x22700]
    mov ecx,64
.new:
    xor ebx,ebx
    xor edi,edi
.next:
    lodsd
    mov edx,eax
    and edx,3
    cmp edx,2
    cmove ebx,eax
    cmp edx,3
    cmove edi,eax
    test eax,eax
    js .more
    and edi,0x7fffffff
    cmp r10d,1
    jne .copy
    cmp edi,3
    jne .other
    mov edx,ebx
    and edx,0x34
    cmp edx,0x34
    je .match
    jmp .other
.copy:
    cmp edi,(0x13<<2)|3
    je .ce
    cmp edi,7
    jb .other
    cmp edi,15
    ja .other
.ce:
    mov edx,ebx
    and edx,0x34
    cmp edx,0x34
    jne .other
    cmp r10d,2
    jne .async
    mov eax,ebx
    shr eax,21
    and eax,15
    cmp eax,[run_id]
    jne .other
    shr ebx,9
    xor eax,eax
    bts eax,ebx
    clc
    ret
.async:
    ; Keep asynchronous CE on its own runlist.
    test ebx,0x01e00000
    jnz .match
.other:
    dec ecx
    jnz .new
    stc
    ret
.more:
    loop .next
    stc
    ret
.match:
    mov eax,ebx
    shr eax,26
    and eax,15
    mov [engine],eax
    mov eax,ebx
    shr eax,21
    and eax,15
    mov [run_id],eax
    shr ebx,9
    and ebx,31
    mov [reset_bit],ebx
    ret

submit_ce:
    call find_ce
    jc .missing
    show 'CE_ENGINE=',[engine]
    show 'RUNLIST_ID=',[run_id]
    show 'RESET_BIT=',[reset_bit]
    mov eax,[r15+0x200]
    mov [saved_pmc],eax
    mov ecx,[reset_bit]
    mov edx,0x100
    bts edx,ecx
    or eax,edx
    mov byte [changed],4
    mov [r15+0x200],eax
    mov eax,[r15+0x200]
    and eax,edx
    cmp eax,edx
    jne .error
    cmp dword [r15+0x800000],0
    jne .occupied
    call start_fifo
    jc .error
    mov dword [r12+VA_USER+0x8c],1
    sfence
    mov eax,[r15]
    rdtsc
    shl rdx,32
    or rax,rdx
    mov rbx,7000000000             ; about 2 seconds at 3.5 GHz
    add rbx,rax
    mov ecx,100000000
.wait:
    pause
    cmp dword [r14+SEM],PAYLOAD
    je .crc
    rdtsc
    shl rdx,32
    or rax,rdx
    cmp rax,rbx
    jae .error
    dec ecx
    jnz .wait
.error:
    line 'CE setup or DMA timeout'
    jmp diagnostics
.occupied:
    line 'Channel 0 occupied, skipped'
    ret
.missing:
    line 'No CE with complete PTOP enumeration'
    ret
.crc:
    mfence
    lea rsi,[r14+DST]
    call crc32_dma
    mov ebx,eax
    say 'CRC32_SRC='
    mov eax,[crc_src]
    call hex8
    show ' CRC32_DST=',ebx
    cmp ebx,[crc_src]
    jne diagnostics
    line 'DMA_CE_CRC_OK'
%ifdef GP104_FW
    ; Retire the initial CE channel before switching to ACR's separate instance.
    or dword [r15+0x800004],0x800
    xor eax,eax
    call commit_runlist
    jc .error
    call preempt_group
    jc .error
    mov dword [r15+0x800000],0
    dec byte [changed]
    call restore_pbdma
    ; GOP leaves TSG 2 on runlist 0. After EBS and CE retirement reset
    ; PFIFO before FECS takes ownership, keeping display and BARs live.
    show 'GOP_GR_STATUS=',[r15+0x2640]
    show 'GOP_BIND_ERROR=',[r15+0x252c]
    and dword [r15+0x200],~0x100
    test dword [r15+0x200],0x100
    jnz .error
    or dword [r15+0x200],0x100
    test dword [r15+0x200],0x100
    jz .error
    mov eax,[saved_dma]
    mov [r15+0x204],eax
    mov dword [r15+0x2100],-1
    show 'RESET_GR_STATUS=',[r15+0x2640]
    call inspect_falcons
%endif
    ret

start_fifo:
    movzx ecx,byte [r15+0x2004]
    cmp ecx,32
    ja .failed
    xor ebx,ebx
    mov edx,[run_id]
.find:
    cmp ebx,ecx
    jae .failed
    mov eax,[r15+rbx*4+0x2390]
    bt eax,edx
    jc .pbdma
    inc ebx
    jmp .find
.pbdma:
    show 'PBDMA_ID=',ebx
    mov eax,[r15+0x204]
    mov [saved_dma],eax
    mov edx,[r15+0x2254]
    mov [saved_user],edx
%ifdef GP104_FW
    cmp byte [gr_running],0
    je .enable
    ; The GR PBDMA can retain a pending interrupt across PFIFO reset.
    btr eax,ebx
    mov [r15+0x204],eax
    mov eax,[r15+0x204]
.enable:
%endif
    bts eax,ebx
    mov byte [changed],5
    mov [r15+0x204],eax
    shl ebx,13
    mov [pbdma],ebx
%ifdef GP104_FW
    cmp byte [gr_running],0
    je .config
    show 'PBDMA_BEFORE=',[r15+rbx+0x40108]
    mov dword [r15+rbx+0x40108],-1
    mov dword [r15+rbx+0x40148],-1
    show 'PBDMA_READY=',[r15+rbx+0x40108]
.config:
%endif
    mov eax,[r15+rbx+0x4013c]
    mov [saved_cfg],eax
    mov eax,[r15+rbx+0x4012c]
    mov [saved_timeout],eax
    mov byte [changed],6
    and dword [r15+rbx+0x4013c],~0x10000100
    mov dword [r15+rbx+0x4012c],0xf4240
    ; gk104_fifo_init uses BAR1 for the USERD notification aperture.
    mov dword [r15+0x2254],0x10000000|(VA_USER>>12)
    mfence
    mov byte [changed],7
    mov dword [r15+0x800000],0x80000000|(RAMFC>>12)
    or dword [r15+0x800004],0x400
    mov eax,2
    jmp commit_runlist
.failed:
    stc
    ret

commit_runlist:
    mov edx,[run_id]
    mov ecx,edx
    shl ecx,20
    or eax,ecx
    lea rcx,[r14+RUN]
    shr rcx,12
    or ecx,0x20000000
    mov [r15+0x2270],ecx
    mov [r15+0x2274],eax
    mov ecx,100000
.wait:
    test dword [r15+rdx*8+0x2284],0x100000
    jz .done
    pause
    loop .wait
    stc
.done:
    ret

diagnostics:
    show 'PMC_READBACK=',[r15+0x200]
    show 'PBDMA_COUNT_REG=',[r15+0x2004]
    show 'PBDMA_ENABLE=',[r15+0x204]
    show 'PBDMA_OFFSET=',[pbdma]
    mov ebx,[pbdma]
    show 'PBDMA_GP_BASE=',[r15+rbx+0x40048]
    show 'PBDMA_GP_FETCH=',[r15+rbx+0x40050]
    show 'PBDMA_GP_PUT=',[r15+rbx+0x40000]
    show 'PBDMA_GP_GET=',[r15+rbx+0x40014]
    show 'PB_FETCH=',[r15+rbx+0x40054]
    show 'PB_GET=',[r15+rbx+0x40018]
    show 'GP_SHADOW0=',[r15+rbx+0x40110]
    show 'GP_SHADOW1=',[r15+rbx+0x40114]
    show 'PBDMA_HEADER=',[r15+rbx+0x40084]
    show 'PBDMA_TARGET=',[r15+rbx+0x400ac]
    show 'PBDMA_STATUS=',[r15+rbx+0x40100]
    show 'PBDMA_INTR_0=',[r15+rbx+0x40108]
    show 'PBDMA_INTR_1=',[r15+rbx+0x40148]
    show 'PBDMA_METHOD=',[r15+rbx+0x400c0]
    show 'PBDMA_DATA=',[r15+rbx+0x400c4]
    show 'PFIFO_INTR_0=',[r15+0x2100]
    show 'PFIFO_BIND_ERROR=',[r15+0x252c]
    show 'SCHED_ERROR=',[r15+0x254c]
    mov ebx,[engine]
    show 'ENGINE_STATUS=',[r15+rbx*8+0x2640]
    mov ebx,[run_id]
    show 'PFIFO_ENG_RUNLIST=',[r15+rbx*8+0x2284]
    show 'PCCSR_CHANNEL=',[r15+0x800004]
    show 'USERD.GP_GET=',[r14+USERD+0x88]
    show 'USERD.GP_PUT=',[r14+USERD+0x8c]
    show 'sem_val=',[r14+SEM]
    ; gp100_fifo_intr_mmu_fault_unit: Pascal faults live in PFIFO.
    mov ebx,[r15+0x259c]
    show 'MMU_FAULT_STATUS=',ebx
    bsf ebx,ebx
    jz .done
    shl ebx,4
    show 'MMU_FAULT_ADDR_LO=',[r15+rbx+0x2804]
    show 'MMU_FAULT_ADDR_HI=',[r15+rbx+0x2808]
    show 'MMU_FAULT_TYPE=',[r15+rbx+0x280c]
.done:
    ret

preempt_group:
    mov dword [r15+0x2634],0x1000000
    mov ecx,1000000
.preempt:
    test dword [r15+0x2634],0x100000
    loopnz .preempt
    jz .done
    stc
.done:
    ret

restore_pbdma:
    cmp byte [changed],6
    jb .dma
    dec byte [changed]
    mov ebx,[pbdma]
    mov eax,[saved_cfg]
    mov [r15+rbx+0x4013c],eax
    mov eax,[saved_timeout]
    mov [r15+rbx+0x4012c],eax
.dma:
    cmp byte [changed],5
    jb .done
    dec byte [changed]
    mov eax,[saved_user]
    mov [r15+0x2254],eax
    mov eax,[saved_dma]
    mov [r15+0x204],eax
.done:
    ret

; Decrement before touching hardware so a fault cannot repeat a step.
cleanup_gpu:
    mov r15,[bar0]
    mov r14,[arena]
    cmp byte [changed],7
    jb .queue
    dec byte [changed]
    or dword [r15+0x800004],0x800
    xor eax,eax
    call commit_runlist
    jc .timeout
%ifdef GP104_FW
    cmp byte [gr_running],0
    je .unbind
    call preempt_group
    jc .timeout
    mov dword [r15+0x800000],0
    cmp dword [r15+0x800000],0
    jne .timeout
    line 'GR_CHANNEL_STOPPED'
    jmp .queue
%endif
    jmp .unbind
.timeout:
    line 'Runlist drain timeout'
    show 'PREEMPT=',[r15+0x2634]
    show 'DRAIN_RUNLIST=',[r15+0x2284]
    ; Quiesce a stalled FIFO before unloading firmware.
    and dword [r15+0x200],~0x100
    mov eax,[r15+0x200]
    or dword [r15+0x200],0x100
    mov eax,[r15+0x200]
.unbind:
    mov dword [r15+0x800000],0
.queue:
%ifdef GP104_FW
    call unload_acr
%endif
    call restore_pbdma
.pmc:
    cmp byte [changed],4
    jb .bars
    dec byte [changed]
    mov eax,[saved_pmc]
    mov [r15+0x200],eax
.bars:
    cmp byte [changed],3
    jb .window
    dec byte [changed]
    sfence
    mov eax,[saved_bar2]
    mov [r15+0x1714],eax
    mov eax,[saved_bar1]
    mov [r15+0x1704],eax
    call wait_bars
    jc .failed
    mov byte [screen_off],0
    mov rsi,[log_buf]
    add rsi,[screen_mark]
    mov rbx,[log_buf]
    add rbx,[log_len]
.replay:
    cmp rsi,rbx
    jae .restored
    movzx r8d,byte [rsi]
    inc rsi
    call putc.screen
    jmp .replay
.restored:
    line 'Firmware BARs restored'
    jmp .window
.failed:
%ifdef GP104_UNIFIED
    mov byte [d_ok],0
    mov byte [gt_ok],0
    mov byte [gv_ok],0
%endif
    line 'BAR restore timeout'
.window:
    cmp byte [changed],2
    jb .pci
    dec byte [changed]
    mov eax,[saved_window]
    mov [r15+0x1700],eax
.pci:
    cmp byte [changed],1
    jb .done
    dec byte [changed]
    mov r12d,[bdf]
    mov eax,4
    call config
    mov ax,[pci_old]
    out dx,ax
.done:
    ret
