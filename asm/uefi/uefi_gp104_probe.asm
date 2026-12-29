%ifndef GP104_UNIFIED
%define GP104_COMPACT
%include "uefi/uefi_pe.inc"

%endif
section .rodata
gop_guid: dd 0x9042a9de
          dw 0x23dc,0x4a38
          db 0x96,0xfb,0x7a,0xde,0xd0,0x80,0x51,0x6a
digits: db '0123456789ABCDEF'

section .data
gdt: dq 0,0x00af9b000000ffff,0x00cf93000000ffff
gdtr: dw 23
      dq 0
idtr: dw 32*16-1
      dq 0

section .bss
idt: resb 32*16
gop: resq 1
reset_system: resq 1
firmware_cr3: resq 1
firmware_pat: resq 1
fb_base: resq 1
gp_gop_base: resq 1
fb_end: resq 1
width: resd 1
height: resd 1
stride: resd 1
pixel_format: resd 1
x: resd 1
y: resd 1
found: resb 1
visited: resb 32
section .text
%macro say 1
    section .rodata
%%msg: db %1,0
    section .text
    lea rsi,[%%msg]
    call puts
%endmacro


%macro line 1
    say %1
    call newline
%endmacro
section .rodata
loaded_guid: dd 0x5b1b31a1
    dw 0x9562,0x11d2
    db 0x8e,0x3f,0,0xa0,0xc9,0x69,0x72,0x3b
fs_guid: dd 0x964e5b22
    dw 0x6459,0x11d2
    db 0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b
arm_name: dw __utf16__('\GP104.ARM'),0
boot_name: dw __utf16__('\EFI\BOOT\BOOTX64.EFI'),0
log_name: dw __utf16__('\GP104.LOG'),0
section .bss
system: resq 1
runtime: resq 1
bs: resq 1
%ifndef GP104_UNIFIED
%ifdef GP104_VA64_PROBE
tsc_ms: resq 1
%endif
%endif
image: resq 1
conin: resq 1
proto: resq 1
root: resq 1
file: resq 1
written: resq 1
log_buf: resq 1
log_len: resq 1
arena: resq 1
tables_end: resq 1
fw_rsp: resq 1
fw_flags: resq 1
fw_cr4: resq 1
%ifdef GP104_UNIFIED
fw_xcr0: resq 1
restore_xcr0: resb 1
%endif
fw_gdt: resb 10
fw_idt: resb 10
fw_cs: resw 1
fw_ss: resw 1
fw_ds: resw 1
fw_es: resw 1
key: resd 1
auto_mode: resb 1
screen_off: resb 1
section .text
; Caller has 32 bytes of home space and a fifth parameter slot.
%macro allocate 2
    mov eax,-1
    mov [%1],rax
    mov ecx,1
    mov edx,2
    mov r8d,%2
    lea r9,[%1]
    call [r12+0x28]
    test rax,rax
    jnz alloc_error
%endmacro

efi_main:
    sub rsp,40
    cld
    mov [image],rcx
    mov [system],rdx
    mov rax,[rdx+48]
    mov [conin],rax
    mov r12,[rdx+96]
    mov [bs],r12
    mov rax,[rdx+88]
    mov [runtime],rax
    call serial_init
%ifndef GP104_UNIFIED
%ifdef GP104_VA64_PROBE
    ; The standalone probe has no model loader to calibrate the dispatch timeout.
    rdtsc
    shl rdx,32
    or rax,rdx
    mov rbx,rax
    mov ecx,50000
    call [r12+0xf8]
    test rax,rax
    jnz boot_error
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,rbx
    xor edx,edx
    mov ecx,50
    div rcx
    mov [tsc_ms],rax
%endif
%endif
    allocate log_buf,16
    lea rcx,[gop_guid]
    xor edx,edx
    lea r8,[gop]
    call [r12+0x140]
    test rax,rax
    jnz .banner
    mov rax,[gop]
    mov rax,[rax+24]
    mov rsi,[rax+8]
    mov ecx,[rsi+12]
    mov [pixel_format],ecx
    cmp ecx,1                     ; RGBX or BGRX
    ja .banner
    mov ecx,[rsi+4]
    mov [width],ecx
    cmp ecx,16
    jb .banner
    mov edx,[rsi+32]
    cmp edx,ecx
    jb .banner
    mov [stride],edx
    mov ecx,[rsi+8]
    mov [height],ecx
    cmp ecx,16
    jb .banner
    imul rdx,rcx
    cmp rdx,0x10000000
    ja .banner
    shl rdx,2
    cmp rdx,[rax+32]
    ja .banner
    mov rdi,[rax+24]
    test rdi,rdi
    jz .banner
    add rdx,rdi
    jc .banner
    mov [fb_base],rdi
    mov [gp_gop_base],rdi
    mov [fb_end],rdx
    call clear
.banner:

    line '[gp104] UEFI GP104 PCIe/BAR0 probe'
%ifdef GP104_UNIFIED
    mov ecx,1800             ; include USB load and all four DiT steps
%else
    mov ecx,120
%endif
    mov edx,0x10000
    xor r8d,r8d
    xor r9d,r9d
    call [r12+0x100]
    test rax,rax
    jnz boot_error
    mov rcx,[image]
    lea rdx,[loaded_guid]
    lea r8,[proto]
    call [r12+0x98]
    test rax,rax
    jnz boot_error
    mov rcx,[proto]
    mov rcx,[rcx+24]
    lea rdx,[fs_guid]
    lea r8,[proto]
    call [r12+0x98]
    test rax,rax
    jnz boot_error
    mov rcx,[proto]
    lea rdx,[root]
    call [rcx+8]
    test rax,rax
    jnz boot_error
    lea r8,[arm_name]
    call delete_file
    mov rdx,0x800000000000000e
    cmp rax,rdx
    je .manual
    test rax,rax
    jnz boot_error
    lea r8,[boot_name]
    call delete_file
    test rax,rax
    jnz boot_error
    mov byte [auto_mode],1
    line '[gp104] Auto-mode armed: self-disarmed \EFI\BOOT\BOOTX64.EFI'
.manual:
    lea r8,[log_name]
    call delete_file
    mov rdx,0x800000000000000e
    cmp rax,rdx
    je .checkpoint
    test rax,rax
    jnz boot_error
.checkpoint:
    line 'stage=PRE_GPU'
    call save_log
    test rax,rax
    jnz boot_error
    ; 2 MiB metadata + two aligned 16 MiB extents + alignment slack.
%ifdef GP104_ALLOC_TEST
    allocate arena,512*256
%else
    allocate arena,36*256
%endif
    mov rdi,[arena]
    add rdi,0x1fffff
    and rdi,-0x200000
    mov [arena],rdi
    lea rax,[rdi+0x40000]
    mov [tables_end],rax
    xor eax,eax
    mov ecx,34*1024*1024/8
    rep stosq
    call prepare_dma
    call read_gp104_fw
%ifdef GP104_UNIFIED
    cmp byte [fw_ready],1
    jne finish
    call gp_load_auto
    test eax,eax
    jnz finish
%endif
    mov [fw_rsp],rsp
    pushfq
    pop qword [fw_flags]
    cli
    sgdt [fw_gdt]
    sidt [fw_idt]
    mov [fw_cs],cs
    mov [fw_ds],ds
    mov [fw_es],es
    mov [fw_ss],ss
    mov rax,cr4
    mov [fw_cr4],rax
    mov rax,cr3
    mov [firmware_cr3],rax
    mov ecx,0x277
    rdmsr
    mov [firmware_pat],eax
    mov [firmware_pat+4],edx
    lea rax,[gdt]
    mov [gdtr+2],rax
    lea rdi,[idt]
    mov [idtr+2],rdi
    lea rax,[vectors]
    mov ecx,32
.gate:
    mov [rdi],ax
    mov dword [rdi+2],0x8e000008
    mov rdx,rax
    shr rdx,16
    mov [rdi+6],rdx
    add rax,16
    add rdi,16
    loop .gate
    lgdt [gdtr]
    push 8
    lea rax,[.cs]
    push rax
    retfq
.cs:
    lidt [idtr]
    mov ax,16
    mov ds,ax
    mov es,ax
    mov ss,ax

    mov rbp,[arena]
    add rbp,4096
    lea rax,[dos_hdr]
    lea rdx,[bss_end]
    mov ecx,0x83
    call map_range
    lea rax,[rsp-65536]
    lea rdx,[rsp+65536]
    call map_range
    mov rax,[arena]
    lea rdx,[rax+34*1024*1024]
    call map_range
%ifdef GP104_UNIFIED
    cmp byte [gp_vae_mode],0
    jne .map_vae
    mov rax,[wbin_ptr]
    lea rdx,[rax+AUTO_BYTES]
    call map_range
    cmp byte [gp_train_mode],0
    je .no_train_map
    mov rax,[gt_dat_ptr]
    mov rdx,rax
    add rdx,[gt_dat_alloc]
    call map_range
    mov rax,[gt_out_ptr]
    lea rdx,[rax+GT_OUT_BYTES]
    call map_range
    call live_map
    jmp .no_train_map
.map_vae:
    mov rax,[gv_wbin_ptr]
    mov rdx,rax
    add rdx,[gv_wbin_alloc]
    call map_range
    mov rax,[gv_lat_ptr]
    mov rdx,rax
    add rdx,[gv_lat_alloc]
    call map_range
    mov rax,[gv_rgb_ptr]
    mov rdx,rax
    add rdx,[gv_rgb_alloc]
    call map_range
    mov rax,[gv_scratch]
    lea rdx,[rax+GV_SCRATCH_BYTES]
    call map_range
.no_train_map:
%endif
    mov rax,[log_buf]
    lea rdx,[rax+65536]
    call map_range
    mov rax,[fb_base]
    test rax,rax
    jz .pat
    mov rdx,[fb_end]
    mov ecx,0x1083
    call map_range
    say 'GOP_BASE='
    mov rax,[fb_base]
    call hex16
    call newline
.pat:
    mov r9,[arena]
    mov esi,0x00070406
    mov edi,0x00070401
    call switch_map
    line '[gp104] 2MiB paging + PAT OK'
%ifdef GP104_FAULT_TEST
    ud2
%endif
    xor ebx,ebx
.bus:
    call scan_bus
    inc ebx
    cmp ebx,256
    jb .bus
    cmp byte [found],0
    jne .gpu
    line '[gp104] NVIDIA GP104 (10DE:1B81) not found'
    jmp restore
.gpu:
%ifdef GP104_UNIFIED
    bt dword [fw_cr4],18
    jnc .enable
    xor ecx,ecx
    xgetbv
    mov [fw_xcr0],eax
    mov [fw_xcr0+4],edx
.enable:
    call enable_avx
    test eax,eax
    jz restore
    bt dword [fw_cr4],18
    setc [restore_xcr0]
    cmp byte [gp_vae_mode],0
    jne .skip_init_lat
    cmp byte [gp_train_mode],0
    jne .skip_init_lat
    mov dword [rng_state],123
    mov rdi,[latent]
    mov ecx,[latent_count]
    call fill_normal
.skip_init_lat:
    cmp byte [live_mode],0
    jne live_start
%endif
    call probe_gpu
restore:
    mov rsp,[fw_rsp]
%ifdef GP104_UNIFIED
    call live_stop
%endif
    call cleanup_gpu
    mov r9,[firmware_cr3]
    mov esi,[firmware_pat]
    mov edi,[firmware_pat+4]
    call switch_map
%ifdef GP104_UNIFIED
    cmp byte [restore_xcr0],0
    je .cr4
    mov byte [restore_xcr0],0
    vzeroupper
    xor ecx,ecx
    mov eax,[fw_xcr0]
    mov edx,[fw_xcr0+4]
    xsetbv
.cr4:
%endif
    mov rax,[fw_cr4]
    mov cr4,rax
    lgdt [fw_gdt]
    movzx eax,word [fw_cs]
    push rax
    lea rax,[.firmware]
    push rax
    retfq
.firmware:
    mov ds,[fw_ds]
    mov es,[fw_es]
    mov ss,[fw_ss]
    lidt [fw_idt]
    push qword [fw_flags]
    popfq
    line '[gp104] firmware restored'
%ifdef GP104_UNIFIED
    cmp byte [gp_vae_mode],0
    jne .save_vae
    cmp byte [gp_train_mode],0
    jne .save_train
    cmp byte [d_ok],1
    jne finish
    call gp_save_latent
    test rax,rax
    jnz finish
    line 'GPU_LAT.F32_OK'
    jmp finish
.save_vae:
    cmp byte [gv_ok],1
    jne finish
    call gp_save_vae
    test rax,rax
    jnz finish
    line 'GPU_RGB.F32_OK'
    jmp finish
.save_train:
    cmp byte [gt_ok],1
    jne finish
    cmp byte [live_mode],0
    je .normal
    call live_save
    jmp finish
.normal:
    call gp_save_lora
    test rax,rax
    jnz finish
    line 'LORA_OUT.ST_OK'
    cmp dword [gt_preview_every],0
    je finish
    call gp_save_preview
    test rax,rax
    jnz finish
    line 'PREVIEW.F32_OK'
%endif
finish:
    cmp byte [auto_mode],0
    jne .cold
    cmp byte [found],0
    je .off
    line '[gp104] Esc/Q to power off'
    jmp .log
.cold:
    line '[gp104] Cold reset'
    jmp .log
.off:
    line '[gp104] Poweroff'
.log:
    call save_log
    test rax,rax
    jnz boot_error
    cmp byte [auto_mode],0
    jne reset
    cmp byte [found],0
    je reset
    xor ecx,ecx
    xor edx,edx
    xor r8d,r8d
    xor r9d,r9d
    mov rax,[bs]
    call [rax+0x100]
.key:
    mov rcx,[conin]
    test rcx,rcx
    jz .ps2
    lea rdx,[key]
    call [rcx+8]
    test rax,rax
    jnz .ps2
    cmp word [key],23
    je reset
    mov ax,[key+2]
    or ax,32
    cmp ax,'q'
    je reset
.ps2:
    pause
    in al,0x64
    cmp al,0xff
    je .key
    test al,1
    jz .key
    in al,0x60
    cmp al,1
    je reset
    cmp al,0x10
    jne .key
reset:
    mov ecx,2
    cmp byte [auto_mode],0
    je .go
    xor ecx,ecx
.go:
    xor edx,edx
    xor r8d,r8d
    xor r9d,r9d
    mov rax,[runtime]
    call [rax+104]
    mov ax,0x2000
    mov dx,0x604
    out dx,ax
    mov dx,0xb004
    out dx,ax
.halt:
    hlt
    jmp .halt
alloc_error:
    mov rbx,rax
    cmp qword [root],0
    jne .log
    mov qword [log_buf],0
.log:
    say 'AllocatePages failed '
    mov rax,rbx
    call hex16
    call newline
    cmp qword [root],0
    jne finish
    jmp reset
boot_error:
    mov rbx,rax
    say 'UEFI error '
    mov rax,rbx
    call hex16
    call newline
    jmp reset

delete_file:
    sub rsp,40
    mov r9d,3
    call open_file
    test rax,rax
    jnz .out
    mov rcx,[file]
    call [rcx+24]
.out:
    add rsp,40
    ret
open_file:
    sub rsp,40
    mov rcx,[root]
    lea rdx,[file]
    mov qword [rsp+32],0
    call [rcx+8]
    add rsp,40
    ret
save_log:
    sub rsp,40
    lea r8,[log_name]
    mov r9,0x8000000000000003
    call open_file
    test rax,rax
    jnz .out
    mov rcx,[file]
    mov rax,[log_len]
    mov [written],rax
    lea rdx,[written]
    mov r8,[log_buf]
    call [rcx+40]
    test rax,rax
    jnz .close
    mov rax,[written]
    sub rax,[log_len]
    jnz .close
    mov rcx,[file]
    call [rcx+80]
.close:
    mov [rsp+32],rax
    mov rcx,[file]
    call [rcx+16]
    or rax,[rsp+32]
.out:
    add rsp,40
    ret

switch_map:
    mov r8,cr0
    mov rax,r8
    or eax,1<<30
    and eax,~(1<<29)
    mov cr0,rax
    wbinvd
    mov rax,cr4
    and rax,~(1<<7)               ; flush global firmware translations
    mov cr4,rax
    mov cr3,r9
    mov ecx,0x277
    mov eax,esi
    mov edx,edi
    wrmsr
    wbinvd
    mov rax,cr3
    mov cr3,rax
    mov cr0,r8
    ret

; Identity map. Use small leaves at unaligned edges. Existing huge
; pages may cover a smaller request with the same cache attributes.
map_range:
%ifdef GP104_UNIFIED
    cmp byte [auto_mode],0
    je gp_cache_bar
%endif
    and rax,-4096
    add rdx,4095
    and rdx,-4096
.page:
    mov r8,rax
    shr r8,47
    jnz map_error
    mov rdi,[arena]
%assign level 39
%rep 3
    mov r8,rax
    shr r8,level
    and r8d,511
    lea rdi,[rdi+r8*8]
%if level > 21
    call descend
%endif
%assign level level-9
%endrep
    test byte [rdi],128
    jnz .large
    cmp qword [rdi],0
    jne .small
    test eax,0x1fffff
    jnz .small
    lea r8,[rax+0x200000]
    cmp r8,rdx
    ja .small
.large:
    and rax,-0x200000
    mov r8,rax
    or r8,rcx
    mov r9d,0x200000
    jmp .leaf
.small:
    call descend
    mov r8,rax
    shr r8,12
    and r8d,511
    lea rdi,[rdi+r8*8]
    mov r8d,ecx
    and r8d,0x1f
    test ecx,4096
    jz .type
    or r8d,128
.type:
    or r8,rax
    mov r9d,4096
.leaf:
    mov r10,[rdi]
    and r10,~0x60
    jz .install
    cmp r10,r8
    je .next
    push r8
    push qword [rdi]
    push rax
    say 'MAP_VA='
    pop rax
    call hex16
    say ' OLD='
    pop rax
    call hex16
    say ' NEW='
    pop rax
    call hex16
    call newline
    jmp map_error
.install:
    mov [rdi],r8
.next:
    add rax,r9
    cmp rax,rdx
    jb .page
    ret
descend:
    cmp qword [rdi],0
    jne .present
    cmp rbp,[tables_end]
    jae map_error
    lea r8,[rbp+3]
    mov [rdi],r8
    add rbp,4096
.present:
    mov rdi,[rdi]
    and rdi,-4096
    ret
map_error:
    line '[gp104] mapping conflict or pool exhausted'
    jmp restore

%define GP104_FW 1
%include "uefi/gp104_pascal.inc"
%include "uefi/gp104_fw.inc"
%include "uefi/gp104_acr.inc"
; PCI configuration mechanism 1.
; r12d holds enable | bus:device.function, eax is the aligned offset.
config:
    or eax,r12d
    mov dx,0xcf8
    out dx,eax
    mov dx,0xcfc
    in eax,dx
    ret

; Scan each bridge window once. The outer sweep also covers other roots.
scan_bus:
    lea rdi,[visited]
    bts [rdi],ebx
    jc .done
    push r12
    push r15                     ; caller's subordinate bus limit
    mov r12d,ebx
    shl r12d,16
    bts r12d,31
.fn:
    xor eax,eax
    call config
    cmp ax,-1
    je .next
%ifdef GP104_UNIFIED
    cmp eax,0x10011af4
    je .virtio
    cmp eax,0x10421af4
    jne .class
.virtio:
    mov byte [native_disk],1
.class:
%endif
    mov r13d,eax
    mov eax,8
    call config
    shr eax,8
    mov r14d,eax
    shr eax,8
    cmp ax,0x0604
    jne .display
    mov eax,0x18
    call config
    push rbx
    movzx ebx,ah
    shr eax,16
    movzx r15d,al
.child:
    cmp ebx,r15d
    ja .back
    call scan_bus
    inc ebx
    jmp .child
.back:
    pop rbx
    jmp .next
.display:
    cmp ah,3
    jne .next
    call display
.next:
    add r12d,256
    test r12d,0xff00
    jnz .fn
    pop r15
    pop r12
.done:
    ret

display:
    say '[gp104] BDF '
    mov eax,r12d
    shr eax,16
    call hex2
    say ':'
    mov eax,r12d
    shr eax,11
    and eax,31
    call hex2
    say '.'
    mov eax,r12d
    shr eax,8
    and eax,7
    mov ecx,1
    call hex
    say ' '
    mov eax,r13d
    call hex4
    say ':'
    mov eax,r13d
    shr eax,16
    call hex4
    say ' CLASS='
    mov eax,r14d
    mov ecx,6
    call hex
    cmp r13w,0x10de
    jne .other
    cmp r13d,0x1b8110de
    je .supported
    cmp r13d,0x1b8010de
    je .supported
    cmp r13d,0x1b8210de
    je .supported
.other:
    jmp newline
.supported:
    cmp byte [found],0
    jne .other
    mov [bdf],r12d
    mov byte [found],1
    jmp newline

vectors:
%assign vec 0
%rep 32
gp_vector_%+vec:
%if ((1<<vec) & 0x60227d00) = 0
    push 0
%endif
    push vec
    jmp panic
    times 16-($-gp_vector_%+vec) db 0
%assign vec vec+1
%endrep
panic:
    cld
    mov r12,cr2
    call newline
    say 'VECTOR '
    mov rax,[rsp]
    call hex2
    say ' RIP '
    mov rax,[rsp+16]
    call hex16
    say ' CR2 '
    mov rax,r12
    call hex16
    call newline
    jmp restore

serial_init:
    mov dx,0x3f9
    xor eax,eax
    out dx,al
    mov dx,0x3fb
    mov al,0x80
    out dx,al
    mov dx,0x3f8
    mov al,1
    out dx,al
    inc dx
    xor eax,eax
    out dx,al
    mov dx,0x3fb
    mov al,3
    out dx,al
    mov dx,0x3fc
    out dx,al
    ret

hex16:
    mov ecx,16
    jmp hex
hex8:
    mov ecx,8
    jmp hex
hex4:
    mov ecx,4
    jmp hex
hex2:
    mov ecx,2
hex:
    mov r10,rax
    mov r11d,ecx
.loop:
    dec r11d
    lea ecx,[r11*4]
    mov rax,r10
    shr rax,cl
    and eax,15
    lea rsi,[digits]
    mov al,[rsi+rax]
    call putc
    test r11d,r11d
    jnz .loop
    ret
puts:
    lodsb
    test al,al
    jz .done
    call putc
    jmp puts
.done:
    ret
newline:
    mov al,13
    call putc
    mov al,10
; Preserve rsi, r10, r11 and nonvolatile registers. Bound UART polling
; so the on-screen console works even without a serial controller.
putc:
%ifdef GP104_UNIFIED
    cmp qword [log_buf],0
    jne .emit
    cmp byte [fw_ready],0
    jne .emit
    ret
.emit:
%endif
    movzx r8d,al
    mov rcx,[log_len]
    cmp ecx,65536
    jae .uart
    mov rdx,[log_buf]
    test rdx,rdx
    jz .uart
    mov [rdx+rcx],al
    inc qword [log_len]
.uart:
    mov dx,0x3fd
    mov ecx,4096
.poll:
    in al,dx
    test al,32
    jnz .send
    loop .poll
    jmp .screen
.send:
    mov dx,0x3f8
    mov al,r8b
    out dx,al
.screen:
    cmp byte [screen_off],0
    jne .done
    cmp qword [fb_base],0
    je .done
    cmp r8b,13
    je .done
    cmp r8b,10
    je advance
    mov eax,[x]
    add eax,16
    cmp eax,[width]
    jbe .draw
    call advance
.draw:
    mov eax,[y]
    imul eax,[stride]
    add eax,[x]
    mov rdi,[fb_base]
    lea rdi,[rdi+rax*4]
    lea r9,[font-32*8]
    lea r9,[r9+r8*8]
    mov r8d,16
.row:
    mov dl,[r9]
    mov ecx,8
.pixel:
    shl dl,1
    sbb eax,eax
    and eax,0xffffff
    stosd
    stosd
    loop .pixel
    mov eax,[stride]
    lea rdi,[rdi+rax*4-64]
    dec r8d
    jz .next
    test r8d,1
    jnz .row
    inc r9
    jmp .row
.next:
    add dword [x],16
.done:
    ret
advance:
    mov dword [x],0
    add dword [y],18
    mov eax,[y]
    add eax,16
    cmp eax,[height]
    ja clear
    ret
clear:
    mov dword [y],0
    mov rdi,[fb_base]
    mov rcx,[fb_end]
    sub rcx,rdi
    shr rcx,2
    xor eax,eax
    rep stosd
    ret

section .rodata
; Printable ASCII, eight rows per glyph, high bit on the left.
font:
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00 ; space
    db 0x10,0x10,0x10,0x10,0x10,0x00,0x10,0x00 ; !
    db 0x28,0x28,0x28,0x00,0x00,0x00,0x00,0x00 ; "
    db 0x28,0x28,0x7c,0x28,0x7c,0x28,0x28,0x00 ; #
    db 0x10,0x3c,0x50,0x38,0x14,0x78,0x10,0x00 ; $
    db 0x60,0x64,0x08,0x10,0x20,0x4c,0x0c,0x00 ; %
    db 0x30,0x48,0x50,0x20,0x54,0x48,0x34,0x00 ; &
    db 0x30,0x10,0x20,0x00,0x00,0x00,0x00,0x00 ; '
    db 0x08,0x10,0x20,0x20,0x20,0x10,0x08,0x00 ; (
    db 0x20,0x10,0x08,0x08,0x08,0x10,0x20,0x00 ; )
    db 0x00,0x10,0x54,0x38,0x54,0x10,0x00,0x00 ; *
    db 0x00,0x10,0x10,0x7c,0x10,0x10,0x00,0x00 ; +
    db 0x00,0x00,0x00,0x00,0x30,0x10,0x20,0x00 ; ,
    db 0x00,0x00,0x00,0x7c,0x00,0x00,0x00,0x00 ; -
    db 0x00,0x00,0x00,0x00,0x00,0x30,0x30,0x00 ; .
    db 0x00,0x04,0x08,0x10,0x20,0x40,0x00,0x00 ; /
    db 0x38,0x44,0x4c,0x54,0x64,0x44,0x38,0x00 ; 0
    db 0x10,0x30,0x10,0x10,0x10,0x10,0x38,0x00 ; 1
    db 0x38,0x44,0x04,0x08,0x10,0x20,0x7c,0x00 ; 2
    db 0x7c,0x08,0x10,0x08,0x04,0x44,0x38,0x00 ; 3
    db 0x08,0x18,0x28,0x48,0x7c,0x08,0x08,0x00 ; 4
    db 0x7c,0x40,0x78,0x04,0x04,0x44,0x38,0x00 ; 5
    db 0x18,0x20,0x40,0x78,0x44,0x44,0x38,0x00 ; 6
    db 0x7c,0x04,0x08,0x10,0x20,0x20,0x20,0x00 ; 7
    db 0x38,0x44,0x44,0x38,0x44,0x44,0x38,0x00 ; 8
    db 0x38,0x44,0x44,0x3c,0x04,0x08,0x30,0x00 ; 9
    db 0x00,0x30,0x30,0x00,0x30,0x30,0x00,0x00 ; :
    db 0x00,0x30,0x30,0x00,0x30,0x10,0x20,0x00 ; ;
    db 0x08,0x10,0x20,0x40,0x20,0x10,0x08,0x00 ; <
    db 0x00,0x00,0x7c,0x00,0x7c,0x00,0x00,0x00 ; =
    db 0x20,0x10,0x08,0x04,0x08,0x10,0x20,0x00 ; >
    db 0x38,0x44,0x04,0x08,0x10,0x00,0x10,0x00 ; ?
    db 0x38,0x44,0x04,0x34,0x54,0x54,0x38,0x00 ; @
    db 0x38,0x44,0x44,0x44,0x7c,0x44,0x44,0x00 ; A
    db 0x78,0x44,0x44,0x78,0x44,0x44,0x78,0x00 ; B
    db 0x38,0x44,0x40,0x40,0x40,0x44,0x38,0x00 ; C
    db 0x70,0x48,0x44,0x44,0x44,0x48,0x70,0x00 ; D
    db 0x7c,0x40,0x40,0x78,0x40,0x40,0x7c,0x00 ; E
    db 0x7c,0x40,0x40,0x78,0x40,0x40,0x40,0x00 ; F
    db 0x38,0x44,0x40,0x5c,0x44,0x44,0x3c,0x00 ; G
    db 0x44,0x44,0x44,0x7c,0x44,0x44,0x44,0x00 ; H
    db 0x38,0x10,0x10,0x10,0x10,0x10,0x38,0x00 ; I
    db 0x1c,0x08,0x08,0x08,0x08,0x48,0x30,0x00 ; J
    db 0x44,0x48,0x50,0x60,0x50,0x48,0x44,0x00 ; K
    db 0x40,0x40,0x40,0x40,0x40,0x40,0x7c,0x00 ; L
    db 0x44,0x6c,0x54,0x54,0x44,0x44,0x44,0x00 ; M
    db 0x44,0x44,0x64,0x54,0x4c,0x44,0x44,0x00 ; N
    db 0x38,0x44,0x44,0x44,0x44,0x44,0x38,0x00 ; O
    db 0x78,0x44,0x44,0x78,0x40,0x40,0x40,0x00 ; P
    db 0x38,0x44,0x44,0x44,0x54,0x48,0x34,0x00 ; Q
    db 0x78,0x44,0x44,0x78,0x50,0x48,0x44,0x00 ; R
    db 0x3c,0x40,0x40,0x38,0x04,0x04,0x78,0x00 ; S
    db 0x7c,0x10,0x10,0x10,0x10,0x10,0x10,0x00 ; T
    db 0x44,0x44,0x44,0x44,0x44,0x44,0x38,0x00 ; U
    db 0x44,0x44,0x44,0x44,0x44,0x28,0x10,0x00 ; V
    db 0x44,0x44,0x44,0x54,0x54,0x54,0x28,0x00 ; W
    db 0x44,0x44,0x28,0x10,0x28,0x44,0x44,0x00 ; X
    db 0x44,0x44,0x44,0x28,0x10,0x10,0x10,0x00 ; Y
    db 0x7c,0x04,0x08,0x10,0x20,0x40,0x7c,0x00 ; Z
    db 0x38,0x20,0x20,0x20,0x20,0x20,0x38,0x00 ; [
    db 0x00,0x40,0x20,0x10,0x08,0x04,0x00,0x00 ; backslash
    db 0x38,0x08,0x08,0x08,0x08,0x08,0x38,0x00 ; ]
    db 0x10,0x28,0x44,0x00,0x00,0x00,0x00,0x00 ; ^
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x7c ; _
    db 0x20,0x10,0x08,0x00,0x00,0x00,0x00,0x00 ; `
    db 0x00,0x00,0x38,0x04,0x3c,0x44,0x3c,0x00 ; a
    db 0x40,0x40,0x58,0x64,0x44,0x44,0x78,0x00 ; b
    db 0x00,0x00,0x38,0x40,0x40,0x44,0x38,0x00 ; c
    db 0x04,0x04,0x34,0x4c,0x44,0x44,0x3c,0x00 ; d
    db 0x00,0x00,0x38,0x44,0x7c,0x40,0x38,0x00 ; e
    db 0x18,0x24,0x20,0x70,0x20,0x20,0x20,0x00 ; f
    db 0x00,0x00,0x3c,0x44,0x44,0x3c,0x04,0x18 ; g
    db 0x40,0x40,0x58,0x64,0x44,0x44,0x44,0x00 ; h
    db 0x10,0x00,0x30,0x10,0x10,0x10,0x38,0x00 ; i
    db 0x08,0x00,0x18,0x08,0x08,0x08,0x48,0x30 ; j
    db 0x40,0x40,0x48,0x50,0x60,0x50,0x48,0x00 ; k
    db 0x30,0x10,0x10,0x10,0x10,0x10,0x38,0x00 ; l
    db 0x00,0x00,0x68,0x54,0x54,0x44,0x44,0x00 ; m
    db 0x00,0x00,0x58,0x64,0x44,0x44,0x44,0x00 ; n
    db 0x00,0x00,0x38,0x44,0x44,0x44,0x38,0x00 ; o
    db 0x00,0x00,0x78,0x44,0x44,0x78,0x40,0x40 ; p
    db 0x00,0x00,0x34,0x4c,0x44,0x3c,0x04,0x04 ; q
    db 0x00,0x00,0x58,0x64,0x40,0x40,0x40,0x00 ; r
    db 0x00,0x00,0x38,0x40,0x38,0x04,0x78,0x00 ; s
    db 0x20,0x20,0x70,0x20,0x20,0x24,0x18,0x00 ; t
    db 0x00,0x00,0x44,0x44,0x44,0x4c,0x34,0x00 ; u
    db 0x00,0x00,0x44,0x44,0x44,0x28,0x10,0x00 ; v
    db 0x00,0x00,0x44,0x44,0x54,0x54,0x28,0x00 ; w
    db 0x00,0x00,0x44,0x28,0x10,0x28,0x44,0x00 ; x
    db 0x00,0x00,0x44,0x44,0x44,0x3c,0x04,0x38 ; y
    db 0x00,0x00,0x7c,0x08,0x10,0x20,0x7c,0x00 ; z
    db 0x08,0x10,0x10,0x20,0x10,0x10,0x08,0x00 ; {
    db 0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x00 ; |
    db 0x20,0x10,0x10,0x08,0x10,0x10,0x20,0x00 ; }
    db 0x00,0x00,0x20,0x54,0x08,0x00,0x00,0x00 ; ~

%include "uefi/gp104_compute.inc"
%include "uefi/gp104_gr.inc"
%ifdef GP104_UNIFIED
%include "uefi/gp104_boot.inc"
%endif

%ifndef GP104_UNIFIED
; PE section sizes
section .text
text_end:
text_virt_size equ text_end - section..text.vstart
    align FILE_ALIGN, db 0
text_raw_end:
text_raw_size equ text_raw_end - section..text.vstart

section .rodata
rodata_end:
rodata_virt_size equ rodata_end - section..rodata.vstart
    align FILE_ALIGN, db 0
rodata_raw_end:
rodata_raw_size equ rodata_raw_end - section..rodata.vstart

section .data
data_end:
data_virt_size equ data_end - section..data.vstart
    align FILE_ALIGN, db 0
data_raw_end:
data_raw_size equ data_raw_end - section..data.vstart

reloc_virt_size equ reloc_end - reloc_start
reloc_raw_size  equ reloc_raw_end - reloc_start

section .bss
bss_end:
bss_virt_size equ bss_end - section..bss.vstart

%endif
