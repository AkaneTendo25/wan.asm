; GP104 GPCCS/FECS are managed by the SEC2 LS firmware. One outstanding
; request at a time, sequence 0, no wrap needed for 2 bootstraps + unload.
section .bss
saved_mc260: resd 1
acr_live: resb 1
sec_cmd: resq 1
sec_end: resd 1
sec_msg: resd 8
gr_size: resd 1
section .text

ls_start:
    test dword [rdi+0x100],64
    jz .normal
    mov dword [rdi+0x130],2
    ret
.normal:
    mov dword [rdi+0x100],2
    ret

; GP102 EMEM starts at 16 MiB in the Falcon address space.
gr_bad:
    stc
    ret
sec_port:
    lea rdx,[r13+0x1c0]
    cmp eax,0x1000000
    jb .dmem
    sub eax,0x1000000
    lea rdx,[r13+0xac0]
.dmem:
    test eax,0xffff0003
    jnz gr_bad
    or eax,ecx
    mov [rdx],eax
    ret
sec_recv:
    mov ecx,1000000
.wait:
    pause
    mov ebx,[r13+0xa34]
    mov eax,[r13+0xa30]
    sub eax,ebx
    cmp eax,edi
    je .ready
    loop .wait
    jmp gr_bad
.ready:
    mov eax,ebx
    mov ecx,1<<25
    call sec_port
    jc gr_bad
    lea rsi,[sec_msg]
    mov ecx,edi
    shr ecx,2
.read:
    mov eax,[rdx+4]
    mov [rsi],eax
    add rsi,4
    loop .read
    add ebx,edi
    mov [r13+0xa34],ebx
    mov dword [r13+4],64
    cmp [sec_msg+1],dil
    jne gr_bad
    ret

; EDI=2 FECS, 3 GPCCS, 0 unload.
sec_send:
    mov rsi,[sec_cmd]
    mov ebx,[rsi]
    cmp ebx,[rsi+4]
    jne gr_bad
    mov eax,ebx
    mov ecx,1<<24
    call sec_port
    jc gr_bad
    add ebx,4
    test edi,edi
    jz .unload
    add ebx,12
    cmp ebx,[sec_end]
    jae gr_bad
    mov dword [rdx+4],0x00031008
    mov dword [rdx+4],0
    mov dword [rdx+4],0
    mov [rdx+4],edi
    jmp .post
.unload:
    cmp ebx,[sec_end]
    jae gr_bad
    mov dword [rdx+4],0x00030406
.post:
    mov [rsi],ebx
    clc
    ret

sec_boot:
    call sec_send
    jc gr_bad
    push rdi
    mov edi,16
    call sec_recv
    pop rdi
    jc gr_bad
    show 'LS_ID=',[sec_msg+12]
    show 'LS_STATUS=',[sec_msg+8]
    cmp byte [sec_msg],8
    jne gr_bad
    cmp byte [sec_msg+4],0
    jne gr_bad
    cmp dword [sec_msg+8],0
    jne gr_bad
    cmp [sec_msg+12],edi
    jne gr_bad
    ret

stop_sec2:
    lea r13,[r15+0x87000]
    cmp qword [sec_cmd],0
    je .done
    xor edi,edi
    call sec_send
    jc .err
    mov ecx,1000000
.wait:
    test dword [r13+0x100],16
    loopz .wait
    jnz .done
.err:
    line 'SEC2 unload timeout'
.done:
    ret

; Write verified sw_nonctx pairs or sw_ctx triples (skip index).
gr_regs:
    lodsd
    cmp eax,0x400000
    jb gr_bad
    cmp eax,0x420000
    jae gr_bad
    test al,3
    jnz gr_bad
    add rsi,rdx
    mov ebx,[rsi]
    mov [r15+rax],ebx
    add rsi,4
    loop gr_regs
    ret

gr_idle:
    mov ecx,1000000
.wait:
    mov eax,[r15+0x400700]
    test dword [r15+0x40060c],1
    loopnz .wait
    jnz gr_bad
    ret

%macro wr 2
    mov dword [r15+%1],%2
%endmacro
%macro copy_reg 2
    mov eax,[r15+%2]
    mov [r15+%1],eax
%endmacro
start_gr:
    mov qword [sec_cmd],0
    mov dword [sec_end],0
    mov dword [r13+0x14],-1
    mov rdi,r13
    call ls_start
    mov edi,32
    call sec_recv
    jc gr_error
    show 'SEC2_INIT=',[sec_msg]
    show 'SEC2_Q0=',[sec_msg+8]
    show 'SEC2_Q0_INFO=',[sec_msg+12]
    show 'SEC2_Q1=',[sec_msg+16]
    show 'SEC2_Q1_INFO=',[sec_msg+20]
    cmp byte [sec_msg],1
    jne gr_error
    cmp word [sec_msg+4],0x200
    jne gr_error
    lea rsi,[sec_msg+8]
    cmp byte [rsi+7],0
    je .cmd
    add rsi,8
.cmd:
    cmp byte [rsi+7],0
    jne gr_error
    movzx eax,byte [rsi+6]
    cmp eax,5
    ja gr_error
    lea rdi,[r13+rax*8+0xa00]
    mov eax,[rsi]
    cmp eax,[rdi]
    jne gr_error
    movzx ecx,word [rsi+4]
    cmp ecx,40
    jb gr_error
    add eax,ecx
    mov [sec_end],eax
    mov [sec_cmd],rdi
    ; gf100_gr_init, fixed 3 x 5 topology of this GTX 1070.
    cmp byte [r15+0x409604],3
    jne gr_error
    and dword [r15+0x400500],~0x10001
    mov eax,[r15+0x100c80]
    and eax,0xf0001fff
    mov [r15+0x418880],eax
    wr 0x418890,0
    wr 0x418894,0
    copy_reg 0x4188b4,0x100cc8
    copy_reg 0x4188b8,0x100ccc
    copy_reg 0x4188b0,0x100cc4
    lea rsi,[r14+gr_sw_nonctx]
    mov ecx,2496/8
    xor edx,edx
    call gr_regs
    jc gr_error
    call gr_idle
    jc gr_error
    wr 0x503018,1
    wr 0x418980,0x22111000
    wr 0x418984,0x04443332
    wr 0x418988,0
    wr 0x41898c,0
    lea rdi,[r15+0x500000]
    xor edx,edx
    mov ecx,3
.gpc:
    cmp byte [rdi+0x2608],5
    jne gr_error
    mov dword [rdi+0x914],0x605
    mov dword [rdi+0x910],0x4000f
    mov dword [rdi+0x918],(0x800000+14)/15
    mov eax,[rdi+0xc50]
    and eax,15
    or edx,eax
    ror edx,4
    add rdi,0x8000
    loop .gpc
    rol edx,12
    mov [r15+0x4181d0],edx
    show 'PES_MASK=',[r15+0x4181d0]
    wr 0x41bfd4,(0x800000+14)/15
    copy_reg 0x4188ac,0x100800
    copy_reg 0x41833c,0x100804
    mov eax,[r15+0x12006c]
    and eax,15
    and dword [r15+0x408850],~15
    or [r15+0x408850],eax
    and dword [r15+0x408958],~15
    or [r15+0x408958],eax
    wr 0x400500,0x10001
    wr 0x400100,-1
    wr 0x40013c,-1
    wr 0x400124,2
    wr 0x409c24,0xe0002
    wr 0x405848,0xc0000000
    or dword [r15+0x40584c],1
    wr 0x404000,0xc0000000
    wr 0x404600,0xc0000000
    wr 0x408030,0xc0000000
    wr 0x406018,0xc0000000
    wr 0x404490,0xc0000000
    wr 0x407020,0x40000000
    wr 0x405840,0xc0000000
    wr 0x405844,0xffffff
    wr 0x400108,-1
    wr 0x400138,-1
    wr 0x400118,-1
    wr 0x400130,-1
    wr 0x40011c,-1
    wr 0x400134,-1
    wr 0x260,0
    mov edi,2
    call sec_boot
    jc gr_error
    mov edi,3
    call sec_boot
    jc gr_error
    wr 0x260,1
    wr 0x409800,0
    wr 0x41a10c,0
    wr 0x40910c,0
    lea rdi,[r15+0x41a000]
    call ls_start
    lea rdi,[r15+0x409000]
    call ls_start
    mov ecx,2000000
.wait:
    test dword [r15+0x409800],1
    loopz .wait
    jz gr_error
    wr 0x409800,0
    wr 0x409500,0x7fffffff
    wr 0x409504,0x21
    wr 0x409800,0
    wr 0x409500,0
    wr 0x409504,0x10
    mov ecx,1000000
.size:
    mov ebx,[r15+0x409800]
    test ebx,ebx
    loopz .size
    jz gr_error
    mov [gr_size],ebx
    show 'GRCTX_SIZE=',ebx
    cmp ebx,0x1000
    jb gr_error
    cmp ebx,0x200000
    ja gr_error
    call find_gr
    jc gr_error
    show 'GR_ENGINE=',[engine]
    show 'GR_RUNLIST=',[run_id]
    call gr_ce_mask
    jc gr_error
    mov ebx,eax
    show 'GR_CE_MASK=',ebx
    or [r15+0x200],ebx
    test [r15+0x200],ebx
    jz gr_error
    mov r12,[bar1]
    cmp dword [r15+0x800000],0
    jne gr_error
    ; Rebuild the VRAM mirror from the untouched base probe template.
    lea rsi,[r14+CHANNEL]
    lea rdi,[r12+RAMFC-VRAM]
    mov ecx,1024
    rep movsd
    mov dword [r12+RAMFC-VRAM+0x210],GR_CTX|4
    lea rdi,[r12+GR_BASE]
    mov ecx,(GR_ATTR+ATTR_SIZE-GR_BASE)/4
    xor eax,eax
    rep stosd
    call gr_flush
    jc gr_error
    mov ebx,3
    mov edx,0x10
    call fecs_request
    jc gr_error
    line 'FECS_BIND_OK'
    mov dword [r12+GR_BASE+0x1c],1
    call gr_flush
    jc gr_error
    wr 0x260,0
    lea rsi,[r14+gr_sw_ctx]
    mov ecx,6216/12
    mov edx,4
    call gr_regs
    jc .restore
    call gr_idle
    jc .restore
    mov r13d,[r15+0x404154]
    wr 0x404154,0
    call gr_layout
    jc .timeout
    call gr_idle
    jc .timeout
    wr 0x400208,0x80000000
    lea rsi,[r14+gr_sw_bundle_init]
    mov ebx,7680/8
.bundle:
    lodsd
    mov edx,eax
    lodsd
    wr 0x400204,eax
    wr 0x400200,edx
    cmp dx,0xe100
    jne .busy
    call gr_idle
    jc .timeout
.busy:
    mov ecx,1000000
.poll:
    test dword [r15+0x400700],4
    loopnz .poll
    jnz .timeout
    dec ebx
    jnz .bundle
    wr 0x400208,0
    wr 0x404154,r13d
    lea rsi,[r14+gr_sw_method_init]
    mov ecx,12288/8
.method:
    lodsd
    or eax,0x80000000
    mov edx,eax
    lodsd
    wr 0x40448c,eax
    wr 0x404488,edx
    loop .method
    wr 0x260,1
    and dword [r15+0x419a3c],~0x14
    call gr_idle
    jc gr_error
    mov ebx,9
    mov edx,1
    call fecs_request
    jc gr_error
    and dword [r15+0x409b00],0x7fffffff
    line 'FECS_GOLDEN_OK'
    ; One channel owns the saved image, so patch it in place.
    lea rdi,[r12+GR_CTX]
    mov dword [rdi+0x10],PATCH_COUNT
    mov qword [rdi+0x14],VA_PATCH
    mov dword [rdi+0x1c],1
    xor eax,eax
    mov [rdi+0x20],eax
    mov [rdi+0x28],rax
    mov [rdi+0xf4],rax
    jmp dispatch_vec
.timeout:
    wr 0x400208,0
    wr 0x404154,r13d
.restore:
    wr 0x260,1
    jmp gr_error

gr_flush:
    mfence
    wr 0x70000,1
    mov ecx,100000
.wait:
    test dword [r15+0x70000],2
    loopnz .wait
    jnz gr_bad
    ret

fecs_request:
    wr 0x409800,0
    wr 0x409500,0x80000000|(RAMFC>>12)
    wr 0x409504,ebx
    lea esi,[rdx+rdx*2]
    mov ecx,2000000
.wait:
    mov eax,[r15+0x409800]
    and eax,esi
    loopz .wait
    cmp eax,edx
    jne gr_bad
    ret

; Within the probe's 16 MiB VRAM mapping. Leave 2 MiB for local memory.
GR_BASE equ VA_VRAM+0x200000
GR_CTX equ GR_BASE+0x80000
GR_POOL equ VA_VRAM+0x500000
GR_BUNDLE equ GR_POOL+0x20000
GR_ATTR equ VA_VRAM+0x600000
ATTR_SIZE equ (15*0xc00+18*0xba8)*32
VA_PATCH equ VA_SRC+0x20000
section .bss
gr_running: resb 1
section .rodata
gr_patch:
    dd 0x40800c,GR_POOL>>8,0x408010,0x8007d800
    dd 0x419004,GR_POOL>>8,0x419008,0
    dd 0x408004,GR_BUNDLE>>8,0x408008,0x80000030
    dd 0x418e24,GR_BUNDLE>>8,0x418e28,0x80000030
    dd 0x4064c8,0x01800900
    dd 0x418810,0x80000000|(GR_ATTR>>12)
    dd 0x419848,0x10000000|(GR_ATTR>>12)
    dd 0x419c2c,0x10000000|(GR_ATTR>>12)
    dd 0x419b00,GR_ATTR>>12,0x419b04,0x80000000|(ATTR_SIZE>>7)
    dd 0x405830,0x320,0x40585c,0x800,0x4064c4,0x0200ffff
    dd 0x4181e4,0x100,0x41befc,0x100
STATIC_PAIRS equ ($-gr_patch)/8
PATCH_COUNT equ STATIC_PAIRS+9*7
section .text

; gp102_grctx_generate_attrib. Each GPC has three PPCs sharing five TPCs.
%macro patch 2
    lea eax,[%1]
    stosd
    mov eax,%2
    stosd
%endmacro
gr_layout:
    lea rdi,[r14+SRC+VA_PATCH-VA_SRC]
    lea rsi,[gr_patch]
    mov ecx,STATIC_PAIRS*2
    rep movsd
    xor r8d,r8d
    mov r9d,15*0xc00
    xor ebx,ebx
    xor edx,edx
.gpc:
    lea esi,[rbx+0x503000]
    lea ecx,[rbx+0x500c30]
    xor r10d,r10d
.ppc:
    mov eax,[r15+rcx]
    and eax,31
    popcnt r11d,eax
    cmp r11d,1
    jb gr_bad
    cmp r11d,2
    ja gr_bad
    jb .emit
    lea r10d,[r10+rax]
    lea r11d,[rax-1]
    and eax,r11d
    sub r10d,eax
    mov r11d,2
.emit:
    patch rsi+0xc0,2*0xba8
    patch rcx+0x14,0x640
    patch rsi+0xf4,r9d
    patch rsi+0xf0,0x640
    patch rsi+0xf8,r8d
    patch rdx*4+0x418ea0,0x640
    shl r11d,11
    patch rsi+0xe4,r11d
    imul eax,r11d,3
    shr eax,1
    add r8d,eax
    add r9d,2*0xba8
    add esi,0x200
    add ecx,4
    inc edx
    lea eax,[rbx+0x503600]
    cmp esi,eax
    jb .ppc
    mov eax,ebx
    shr eax,15
    mov [r14+SRC+0x21000+rax],r10b
    add ebx,0x8000
    cmp ebx,0x18000
    jb .gpc
    cmp r8d,15*0xc00
    jne gr_bad
    or dword [r15+0x418c6c],1
    or dword [r15+0x41980c],16
    or dword [r15+0x41be08],4
    or dword [r15+0x4064c0],0x80000000
    or dword [r15+0x405800],0x08000000
    or dword [r15+0x419c00],8
    xor ebx,ebx
    xor edx,edx
.tpc:
    xor ecx,ecx
.sm:
    mov eax,ecx
    shl eax,15
    lea rdi,[r15+rax+0x500000]
    mov [rdi+rbx*4+0xc10],edx
    mov eax,ebx
    shl eax,11
    mov [rdi+rax+0x4698],edx
    mov [rdi+rax+0x4088],edx
    inc edx
    inc ecx
    cmp ecx,3
    jb .sm
    inc ebx
    cmp ebx,5
    jb .tpc
    wr 0x406028,0x555
    wr 0x405870,0x555
    wr 0x418bb8,0xf06
    wr 0x41bfd0,0x023e0f06
    wr 0x41bfe4,4|(8<<5)|(16<<10)|(2<<15)|(4<<20)|(8<<25)
    wr 0x4078bc,0xf06
    xor ecx,ecx
    mov eax,0x820|(0x820<<15)
.tile:
    mov [r15+rcx*4+0x418b08],eax
    mov [r15+rcx*4+0x41bf00],eax
    mov [r15+rcx*4+0x40780c],eax
    inc ecx
    cmp ecx,2
    jb .tile
    and eax,0x7fff
    cmp ecx,3
    jb .tile
    xor eax,eax
    cmp ecx,6
    jb .tile
    lea rdi,[r15+0x4064d0]
    mov ecx,8
    rep stosd
    mov eax,[r14+SRC+0x21000]
    and eax,0xffffff
    wr 0x4064d0,eax
    wr 0x406500,0
    wr 0x405b00,0xf03
    wr 0x4041c4,0x7fff
    wr 0x405b60,0x01201000
    wr 0x405b64,0x12022111
    wr 0x405b68,0x23130322
    wr 0x405b6c,0x00241404
    lea rdi,[r15+0x405ba0]
    xor eax,eax
    mov ecx,16
    rep stosd
    wr 0x405ba0,0x09060300
    wr 0x405ba4,0x0a070401
    wr 0x405ba8,0x0b080502
    wr 0x405bb8,12
    wr 0x405bbc,13
    wr 0x405bc0,14
    ret

gr_error:
    line 'GR_INCOMPLETE'
    show 'SEC2_CTL=',[r15+0x87100]
    show 'SEC2_IRQ=',[r15+0x87008]
    show 'SEC2_MBOX=',[r15+0x87040]
    show 'MSG_HEAD=',[r15+0x87a30]
    show 'MSG_TAIL=',[r15+0x87a34]
    show 'MSG_HDR=',[sec_msg]
    show 'MSG_DATA=',[sec_msg+4]
    show 'FECS_CTL=',[r15+0x409100]
    show 'GPCCS_CTL=',[r15+0x41a100]
    show 'FECS_MBOX=',[r15+0x409800]
    show 'FECS_ERR=',[r15+0x409804]
    show 'GR_STATUS=',[r15+0x400700]
    show 'GR_INTR=',[r15+0x400100]
    show 'GR_EXCEPTION=',[r15+0x400108]
    show 'MMU_FAULT_STATUS=',[r15+0x259c]
    ret
