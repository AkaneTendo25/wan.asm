; Linux nvkm/subdev/acr/{gp102,gm200,lsfw}.c. Layout is specific to
; the size/CRC-pinned linux-firmware set. No firmware in the EFI.
; The GP104 load image rejects WPR overlapping the 384 MiB range
; starting at (LTC CBC base * active FBPs) << 11 (status 0x25).
SHADOW equ 0x20000000
WPR equ SHADOW+0x40000
ACR_INST equ VRAM+0x30000
ACR_PD equ WORK+0x40000
WORK equ 0x100000
section .data
wpr_headers:
    ; falcon, LSB, owner, lazy (SEC2 RTOS), version, COPY
    dd 2,0x300,7,1,2,1
    dd 3,0x7600,7,1,2,1
    dd 7,0xbe00,7,0,1,1
    dd -1
fecs_tail:
    dd 0x1000,0x5a00,0xb00,256,0x5c00,0x7500,256,256,0x5900,0x5a00,0xb00,0
gpccs_tail:
    dd 0x8000,0x3500,0x800,256,0x3400,0xbd00,256,256,0x3400,0x3500,0x800,8
sec2_tail:
    dd 0xc000,0x5500,0x15700,512,0xfd00,0x26c00,256,0x700,0x21b0,0x5500,0x5474,0

; Packed flcn_bl_dmem_desc_v1. SEC2 v2 appends argc/argv.
%macro bl_desc 9
    times 8 dd 0
    dd %1
    dq %2
    dd %3,%4,%5,%6,%7
    dq %8
    dd %9
%endmacro
fecs_desc: bl_desc 0,WPR+0x1100,0,0x5900,0,0,0,WPR+0x6a00,0xb00
gpccs_desc: bl_desc 0,WPR+0x8100,0,0x3400,0,0,0,WPR+0xb500,0x800
sec2_desc: bl_desc 6,WPR+0xc200,0x500,0x21b0,0,0,0x500,WPR+0x11500,0x5474
    dd 1,0x1000000
; Map HS payloads at the start of the existing coherent source VA
; after the CE round trip. They have independent signed images.
hs_desc: bl_desc 1,VA_SRC,0,256,256,0x2800,0,VA_SRC+0x2900,0x1000
unload_desc: bl_desc 1,VA_SRC+0x5000,0,256,256,0x900,0,VA_SRC+0x5a00,256
region:
    dd 2,WPR>>8,(WPR+0x40000)>>8,1,15,12,2,SHADOW>>8

section .text
build_wpr:
    ; The arena is zeroed before firmware reads.
%macro copy_wpr 3
    lea rsi,[%1]
    lea rdi,[r14+WORK+%2]
    mov ecx,%3
    rep movsb
%endmacro
    copy_wpr wpr_headers,0,76
    copy_wpr r14+gr_fecs_sig,0x300,192
    copy_wpr fecs_tail,0x3c0,48
    copy_wpr r14+gr_fecs_bl+64,0x1000,256
    copy_wpr r14+gr_fecs_inst,0x1100,22760
    copy_wpr r14+gr_fecs_data,0x6a00,2576
    copy_wpr fecs_desc,0x7500,76
    copy_wpr r14+gr_gpccs_sig,0x7600,192
    copy_wpr gpccs_tail,0x76c0,48
    copy_wpr r14+gr_gpccs_bl+64,0x8000,256
    copy_wpr r14+gr_gpccs_inst,0x8100,13307
    copy_wpr r14+gr_gpccs_data,0xb500,1832
    copy_wpr gpccs_desc,0xbd00,76
    copy_wpr r14+sec2_sig_1,0xbe00,192
    copy_wpr sec2_tail,0xbec0,48
    copy_wpr r14+sec2_image_1,0xc000,109568
    copy_wpr sec2_desc,0x26c00,84
    ; nvfw_hs_header production signature at +130, patch_loc at +140.
    copy_wpr r14+acr_ucode_load+0x200,SRC-WORK,0x4100
    copy_wpr r14+acr_ucode_load+0x130,SRC-WORK+0x3820,16
    mov dword [r14+SRC+0x2900+0x210],1
    copy_wpr region,SRC-WORK+0x2900+0x21c,32
    copy_wpr r14+acr_ucode_unload+0x200,SRC-WORK+0x5000,0xb00
    copy_wpr r14+acr_ucode_unload+0x130,SRC-WORK+0x5a00,16
    copy_wpr r14+nvdec_scrubber+0x130,nvdec_scrubber-WORK+0xe00,16
    ; nvkm_acr_oneinit uses a dedicated 4 KiB instance and VMM.
    ; Map just the six pages covering HS load and unload, no VRAM alias.
    lea rax,[r14+ACR_PD+4096]
    shr rax,4
    or al,12
    mov [r14+ACR_PD],rax
    add rax,256
    mov [r14+ACR_PD+4096],rax
    add rax,256
    mov [r14+ACR_PD+8192],rax
    add rax,256
    mov [r14+ACR_PD+12288+(VA_SRC>>17)+8],rax
    lea rdi,[r14+ACR_PD+16384]
    lea rax,[r14+SRC]
    shr rax,4
    or al,13
    mov ecx,6
.pages:
    stosq
    add rax,256
    loop .pages
    mfence
    ret

; PTOP gk104: EDX is the ENGINE_TYPE word without CHAIN.
enable_engine:
    lea rsi,[r15+0x22700]
    mov ecx,64
.new:
    xor ebx,ebx
    xor edi,edi
    xor r8d,r8d
.next:
    lodsd
    mov r9d,eax
    and r9d,3
    cmp r9d,1
    cmove edi,eax
    cmp r9d,2
    cmove ebx,eax
    cmp r9d,3
    cmove r8d,eax
    test eax,eax
    js .more
    and r8d,0x7fffffff
    cmp r8d,edx
    je .match
    dec ecx
    jnz .new
    jmp .fail
.more:
    loop .next
.fail:
    stc
    ret
.match:
    test bl,4
    jz .fail
    and edi,0xfff000
    jz .fail
    lea r13,[r15+rdi]
    show 'PTOP_BASE=',edi
    show 'PTOP_ENUM=',ebx
    shr ebx,9
    and ebx,31
    bts dword [r15+0x200],ebx
    mov eax,[r15+0x200]
    bt eax,ebx
    cmc
    ret

; gp102_flcn_reset_eng, gm200_flcn_reset_wait_mem_scrubbing.
reset_falcon:
    or dword [r13+0x3c0],1
    mov eax,[r13+0x3c0]
    mov ecx,4096
.delay:
    pause
    loop .delay
    and dword [r13+0x3c0],~1
wait_scrub:
    mov eax,[r13+0x40]
    mov ecx,100000
.wait:
    pause
    test dword [r13+0x10c],6
    loopnz .wait
    jnz falcon_fail
    mov eax,[r15]
    mov [r13+0x84],eax
    clc
    ret
falcon_fail:
    show 'FALCON_CPUCTL=',[r13+0x100]
    show 'DMACTL=',[r13+0x10c]
    show 'IRQSTAT=',[r13+8]
    show 'BIND_STAT=',[r13+0xdc]
    show 'MAILBOX0=',[r13+0x40]
    show 'MAILBOX1=',[r13+0x44]
    show 'FAULT_MASK=',[r15+0x259c]
    ; gm200_flcn_tracepc. Trace depth is an eight-bit field.
    mov ebx,[r13+0x148]
    show 'TIDX=',ebx
    shr ebx,16
    and ebx,255
    jz .done
    xor ebp,ebp
.pc:
    mov [r13+0x148],ebp
    show 'TRACEPC=',[r13+0x14c]
    inc ebp
    cmp ebp,ebx
    jb .pc
.done:
    stc
    ret

; EAX = IMEMC, EDX = initial tag, EBX = pages.
imem:
    mov [r13+0x180],eax
.page:
    mov [r13+0x188],edx
    mov ecx,64
.word:
    lodsd
    mov [r13+0x184],eax
    loop .word
    inc edx
    dec ebx
    jnz .page
    ret
dmem:
    mov dword [r13+0x1c0],1<<24
.word:
    lodsd
    mov [r13+0x1c4],eax
    loop .word
    ret
; EAX = boot vector, EDI = expected mailbox.
boot_falcon:
    mov dword [r13+0x40],0xcafebeef
    mov [r13+0x104],eax
    mov dword [r13+0x100],2
    mov ecx,2000000
.wait:
    pause
    test dword [r13+0x100],16
    loopz .wait
    jz falcon_fail
    show 'HALT_MBOX0=',[r13+0x40]
    cmp [r13+0x40],edi
    jne falcon_fail
    mov dword [r13+4],16
    clc
    ret

start_acr:
    mov dword [r15+0x100cd0],2
    test dword [r15+0x100cd0],16
    jz .ready
    mov edx,0x43
    call enable_engine
    jc .stop
    call wait_scrub
    jc .stop
    test dword [r13+0xd00],0x100000
    jnz .stop
    or dword [r13+0x624],128
    mov dword [r13+0x10c],0
    lea rsi,[r14+nvdec_scrubber+0x200]
    mov eax,1<<24
    xor edx,edx
    mov ebx,1
    call imem
    mov eax,0x11000100
    mov ebx,11
    call imem
    mov ecx,64
    call dmem
    xor eax,eax
    xor edi,edi
    call boot_falcon
    jc .stop
    mov dword [r15+0x100cd0],2
    show 'VPR_AFTER=',[r15+0x100cd0]
    mov dword [r15+0x100cd0],2
    test dword [r15+0x100cd0],16
    jnz .stop
.ready:
    mov eax,[r15+0x17e278]
    and eax,0x3ffffff
    mov ebx,[r15+0x12006c]
    and ebx,31
    imul rax,rbx
    shl rax,11
    mov rbp,rax
    show 'CBC_BASE_REG=',[r15+0x17e278]
    show 'ACTIVE_FBPS=',ebx
    cmp rbp,WPR+0x40000
    jae .range_ok
    add rbp,0x18000000
    cmp rbp,SHADOW
    ja .stop
.range_ok:
    ; Only proceed with an empty WPR1 and WPR2 above the scratch.
    mov dword [r15+0x100cd4],2
    mov eax,[r15+0x100cd4]
    and eax,0xffffff00
    mov dword [r15+0x100cd4],3
    mov edx,[r15+0x100cd4]
    and edx,0xffffff00
    add edx,0x200
    cmp eax,edx
    jb .stop
    mov dword [r15+0x100cd4],4
    cmp dword [r15+0x100cd4],(WPR+0x40000)>>8
    jb .stop
    cmp dword [r15+0x1700],VRAM>>16
    jne .stop
    lea rdi,[r15+0x730000]
    xor eax,eax
    mov ecx,1024
    rep stosd
    lea rax,[r14+ACR_PD+0xc06]
    mov [r15+0x730200],rax
    mov dword [r15+0x730208],0x1ffffff
    mfence
    cmp [r15+0x730200],rax
    jne .stop
    mov dword [r15+0x1700],SHADOW>>16
    cmp dword [r15+0x1700],SHADOW>>16
    jne .stop
    lea rsi,[r14+WORK]
    lea rdi,[r15+0x700000]
    mov ecx,0x10000
    rep movsd
    mfence
    mov dword [r15+0x70000],1
    mov ecx,100000
.flush:
    test dword [r15+0x70000],2
    loopnz .flush
    jnz .stop
    lea rsi,[r14+WORK]
    lea rdi,[r15+0x700000]
    mov ecx,0x10000
    repe cmpsd
    jne .stop
    mov dword [r15+0x1700],VRAM>>16
    cmp dword [r15+0x1700],VRAM>>16
    jne .stop
    line 'WPR_SHADOW_OK'
    mov edx,3
    call enable_engine
    jc .stop
    show 'GPC_CONFIG=',[r15+0x409604]
    show 'GPC0_TPCS=',[r15+0x502608]
    show 'GPC1_TPCS=',[r15+0x50a608]
    show 'GPC2_TPCS=',[r15+0x512608]
    show 'GR_STATUS=',[r15+0x400700]
    show 'FECS_ON=',[r15+0x409100]
    show 'GPCCS_ON=',[r15+0x41a100]
    mov edx,0x37
    call enable_engine
    jc .stop
    cmp edi,0x87000
    jne .stop
    ; gm200_flcn_disable/enable on GP102 SEC2 (reset_pmc).
    and dword [r13+0x48],~3
    mov dword [r13+0x14],-1
    btr dword [r15+0x200],ebx
    mov eax,[r15+0x200]
    call reset_falcon
    jc .stop
    call reset_falcon
    jc .stop
    bts dword [r15+0x200],ebx
    mov eax,[r15+0x200]
    call wait_scrub
    jc .stop
    test dword [r13+0x408],0x100000
    jnz .stop
    or dword [r13+0x48],1
    and dword [r13+0x604],~7
    mov dword [r13+0x54],0x40000000|(ACR_INST>>12)
    or dword [r13+0x90],0x10000
    or dword [r13+0xa4],8
    call bind_falcon
    jc .stop
    lea rsi,[r14+acr_bl+0x200]
    mov edx,0xfd
    lea rbp,[hs_desc]
    xor edi,edi
    call boot_hs
    pushfq
    mov dword [r15+0x100cd4],2
    show 'WPR_START=',[r15+0x100cd4]
    mov dword [r15+0x100cd4],3
    show 'WPR_LIMIT=',[r15+0x100cd4]
    show 'SEC2_SCTL=',[r13+0x240]
    show 'SEC2_INST=',[r13+0x54]
    show 'SEC2_DMAIDX=',[r13+0x604]
    mov dword [r15+0x100cd4],4
    show 'WPR2_START=',[r15+0x100cd4]
    mov dword [r15+0x100cd4],5
    show 'WPR2_LIMIT=',[r15+0x100cd4]
    show 'PMU_AFTER=',[r15+0x10a100]
    show 'PMC_AFTER=',[r15+0x200]
    show 'GR_INTR=',[r15+0x400100]
    show 'GR_EXCEPTION=',[r15+0x400108]
    show 'FECS_AFTER=',[r15+0x409100]
    show 'GPCCS_AFTER=',[r15+0x41a100]
    popfq
    jc .stop
    mov dword [r15+0x100cd4],2
    cmp dword [r15+0x100cd4],(WPR>>8)|2
    jne .stop
    mov dword [r15+0x100cd4],3
    cmp dword [r15+0x100cd4],((WPR+0x20000)>>8)|3
    jne .stop
    line 'ACR_PASS'
%ifndef GP104_LAYOUT_ONLY
    mov eax,[r15+0x260]
    mov [saved_mc260],eax
    mov byte [acr_live],1
    jmp start_gr
.stop:
    line 'ACR_INCOMPLETE'
    ret

unload_acr:
    cmp byte [acr_live],0
    je .done
    mov byte [acr_live],0
    mov eax,[saved_mc260]
    mov [r15+0x260],eax
    call stop_sec2
.done_or_unload:
%endif
    ; gp102_acr_unload_fwif selects PMU, mailbox 0x1d.
    lea r13,[r15+0x10a000]
    call reset_falcon
    jc .stop
    or dword [r13+0x48],1
    mov dword [r13+0xe00],4
    mov dword [r13+0xe04],0
    mov dword [r13+0xe08],4
    mov dword [r13+0xe0c],5
    mov dword [r13+0xe10],6
    or dword [r13+0x90],0x10000
    mov dword [r13+0x480],0x40000000|(ACR_INST>>12)
    xor ebx,ebx
    call bind_falcon
    jc .stop
    lea rsi,[r14+acr_unload_bl+0x200]
    mov edx,0x100
    lea rbp,[unload_desc]
    mov edi,0x1d
    call boot_hs
    jc .stop
    line 'ACR_UNLOAD_OK'
    mov dword [r15+0x100cd4],2
    show 'WPR_RELEASE_START=',[r15+0x100cd4]
    mov dword [r15+0x100cd4],3
    show 'WPR_RELEASE_LIMIT=',[r15+0x100cd4]
.done:
    ret
.stop:
    line 'ACR_INCOMPLETE'
    ret

bind_falcon:
    mov ecx,100000
.wait:
    cmp ebx,14                    ; SEC2 requires bind interrupt
    jne .status
    test dword [r13+8],8
    jz .retry
.status:
    mov eax,[r13+0xdc]
    and eax,0x7000
    cmp eax,0x5000
    je .bound
.retry:
    loop .wait
    jmp falcon_fail
.bound:
    mov dword [r13+4],8
    or dword [r13+0x58],2
    mov ecx,100000
.idle:
    test dword [r13+0xdc],0x7000
    loopnz .idle
    jnz falcon_fail
    ret
boot_hs:
    mov eax,[r13+0x108]
    and eax,0x1ff
    sub eax,2
    jc falcon_fail
    shl eax,8
    or eax,1<<24
    mov ebx,2
    call imem
    mov rsi,rbp
    mov ecx,19
    call dmem
    lea eax,[rdx-2]
    shl eax,8
    jmp boot_falcon
