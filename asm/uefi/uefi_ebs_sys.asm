; Only LoaderData (image and map) and firmware-owned ranges survive takeover.
section .rodata
acpi2: dd 0x8868e871,0x11d3e4f1,0x800022bc,0x81883cc7
acpi1: dd 0xeb9d2d30,0x11d32d88,0x9000169a,0x4dc13f27
exit_msg: db '[wan.os] ExitBootServices OK',13,10,0
page_msg: db '[wan.os] 2MiB paging + PAT WC OK',13,10,0
off_msg: db '[wan.os] Poweroff',13,10,0
fault_msg: db 'VECTOR ',0,' RIP ',0,' ERROR ',0,' CR2 ',0
section .data
gdt: dq 0,0x00af9b000000ffff,0x00cf93000000ffff
gdtr: dw 23
      dq 0
idtr: dw 511
      dq 0
section .bss
idt: resb 512
rsdp: resq 1
map_ptr: resq 1
map_size: resq 1
map_key: resq 1
desc_size: resq 1
desc_ver: resd 1
root_pt: resq 1
extents: resq 2*4096
ext_end:
section .text
%macro say 1
    lea rsi,[%1]
    call serial_str
%endmacro
exit_firmware:
    sub rsp,56
    mov rax,[efi_st]
    mov rcx,[rax+0x68]
    mov rbx,[rax+0x70]
.find:
    test rcx,rcx
    jz .map
    lea rsi,[acpi2]
    mov rdi,rbx
    cmpsq
    jne .old
    cmpsq
    je .found
.old:
    lea rsi,[acpi1]
    mov rdi,rbx
    cmpsq
    jne .next
    cmpsq
    jne .next
    mov rax,[rbx+16]
    mov [rsdp],rax
.next:
    add rbx,24
    dec rcx
    jmp .find
.found:
    mov rax,[rbx+16]
    mov [rsdp],rax
.map:
    mov r12,[efi_bs]
    xor ebx,ebx
.retry:
    mov [map_size],rbx
    lea rcx,[map_size]
    mov rdx,[map_ptr]
    lea r8,[map_key]
    lea r9,[desc_size]
    lea rax,[desc_ver]
    mov [rsp+32],rax
    call [r12+0x38]
    test rax,rax
    jz .exit
    cmp eax,5
    jne .fail
    mov rbx,[map_size]
    add rbx,8192
    mov ecx,2
    mov rdx,rbx
    lea r8,[map_ptr]
    call [r12+0x40]
    test rax,rax
    jz .retry
.fail:
    cli
    hlt
    jmp .fail
.exit:
    mov rcx,[efi_image]
    mov rdx,[map_key]
    call [r12+0xe8]
    test rax,rax
    jz .ours
    cmp eax,2
    je .retry
    jmp .fail
.ours:
    cli
    cld
    add rsp,56
    call com1_init
    say exit_msg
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
    call segments
    call madt
    ; Expand identity map through highest memory descriptor, at least 4 GiB.
    mov r15,1<<32
    mov rbx,[map_ptr]
    mov rbp,rbx
    add rbp,[map_size]
.desc:
    mov rdi,[rbx+8]
    mov rsi,[rbx+24]
    shl rsi,12
    add rsi,rdi
    cmp rsi,r15
    cmova r15,rsi
    cmp dword [rbx],7
    jne .skip
    mov eax,0x100000
    cmp rdi,rax
    cmovb rdi,rax
    sub rsi,rdi
    jbe .skip
    call deallocate
.skip:
    add rbx,[desc_size]
    cmp rbx,rbp
    jb .desc
    mov rax,[lapic]
    add rax,4096
    cmp rax,r15
    cmova r15,rax
    mov rax,[fb_base]
    add rax,[fb_size]
    cmp rax,r15
    cmova r15,rax
    call pci_scan
    call hda_find
    ; Include high PCI apertures even if absent from the firmware map.
    cmp byte [fw_ready],0
    je .no_gpu
    mov r12d,[bdf]
    call map_apertures
    jnc .no_gpu
    mov byte [fw_ready],0
.no_gpu:
    mov rax,[hda_bar]
    add rax,0x4000
    cmp r15,rax
    cmovb r15,rax
    mov esi,4096
    call alloc_low
    mov [root_pt],rax
    mov r12,rax
    xor ebx,ebx
.pml:
    mov esi,4096
    call alloc_low
    mov r13,rax
    or eax,3
    mov [r12],rax
    add r12,8
.pdpt:
    mov esi,4096
    call alloc_low
    mov rdi,rax
    or eax,3
    mov [r13],rax
    add r13,8
    mov ecx,512
.pd:
    lea rax,[rbx+0x9b]       ; holes and devices UC (PAT3)
    stosq
    add rbx,0x200000
    loop .pd
    cmp rbx,r15
    jae .attributes
    test r13d,4095
    jnz .pdpt
    jmp .pml
.attributes:
    xor r14d,r14d
.pass:
    mov rbx,[map_ptr]
.range:
    mov eax,[rbx]
    ; Device apertures and reserved holes start UC. Only RAM gets WB.
    test eax,eax
    jz .advance
    cmp eax,11
    ja .advance
    cmp eax,11
    sete al
    movzx eax,al
    cmp eax,r14d
    jne .advance
    mov rdi,[rbx+8]
    mov rsi,[rbx+24]
    shl rsi,12
    imul edx,r14d,24
    call cache_range
.advance:
    add rbx,[desc_size]
    cmp rbx,rbp
    jb .range
    inc r14d
    cmp r14d,2
    jb .pass
    mov rdi,[lapic]
    mov esi,4096
    mov edx,24
    call cache_range
    call pci_uncache
    mov rdi,[fb_base]
    mov rsi,[fb_size]
    mov edx,4096             ; large PDE PAT4 WC
    call cache_range
    ; Cover both PDEs if the HDA register window straddles a 2 MiB boundary.
    mov rdi,[hda_bar]
    test rdi,rdi
    jz .no_hda
    mov esi,0x4000
    mov edx,24
    call cache_range
.no_hda:
    mov rax,cr4
    and rax,~128
    mov cr4,rax
    mov rax,[root_pt]
    mov cr3,rax
    call set_pat
    say page_msg
    ret

cache_range:
    add rsi,rdi
    and rdi,-0x200000
.next:
    mov rax,[root_pt]
%assign shift_amt 39
%rep 3
    mov rcx,rdi
    shr rcx,shift_amt
    and ecx,511
%if shift_amt > 21
    mov eax,[rax+rcx*8]
    and eax,-4096
%else
    lea r8,[rdi+rdx+0x83]
    mov [rax+rcx*8],r8
%endif
%assign shift_amt shift_amt-9
%endrep
    add rdi,0x200000
    cmp rdi,rsi
    jb .next
    ret
set_pat:
    mov r8,cr0
    mov rax,r8
    or eax,1<<30
    and eax,~(1<<29)
    mov cr0,rax
    wbinvd
    mov ecx,0x277
    mov eax,0x00070406
    mov edx,0x00070401
    wrmsr
    wbinvd
    mov cr0,r8
    mov rax,cr3
    mov cr3,rax
    ret
segments:
    lgdt [gdtr]
    push 8
    lea rax,[.cs]
    push rax
    retfq
.cs:
    mov ax,16
    mov ds,ax
    mov es,ax
    mov ss,ax
    mov fs,ax
    mov gs,ax
    lidt [idtr]
    ret

; BSP-only extent table. Allocation consumes the low end, release merges both neighbours.
alloc_low:
    call try_alloc_low
    test rax,rax
    jz fatal
    ret
try_alloc_low:
    mov r11,1<<32
    jmp take_pages
allocate_raw:
    mov r11,-1
take_pages:
    lea rcx,[rsi+4095]
    and rcx,-4096
    jz fatal
    lea rdi,[extents]
    lea rdx,[ext_end]
.search:
    mov rax,[rdi]
    add rax,rcx
    cmp rax,r11
    ja .next
    cmp rax,[rdi+8]
    jb .take
    je .exact
.next:
    add rdi,16
    cmp rdi,rdx
    jb .search
    cmp r11,-1
    je fatal
    xor eax,eax
    ret
.exact:
    mov qword [rdi+8],0
    xor eax,eax
.take:
    xchg [rdi],rax
    cmp r11,-1
    je .done
    mov rdi,rax
    push rax
    xor eax,eax
    shr rcx,3
    rep stosq
    pop rax
.done:
    ret
deallocate:
    cmp byte [native_disk],0
    jne .ordinary
    lea rax,[volume_files]
    lea rcx,[volume_end]
.cached:
    cmp [rax+8],rdi
    je .ret
    add rax,24
    cmp rax,rcx
    jb .cached
.ordinary:
    test rsi,rsi
    jz .ret
    test rdi,rdi
    jz .ret
    push rdi
    push rsi
    push rdx
    lea rsi,[rdi+rsi+4095]
    and rsi,-4096
    lea rcx,[extents]
    lea rdx,[ext_end]
    xor eax,eax
.next:
    cmp qword [rcx],0
    je .slot
    cmp [rcx+8],rdi
    jne .right
    mov rdi,[rcx]
    jmp .merge
.right:
    cmp [rcx],rsi
    jne .advance
    mov rsi,[rcx+8]
.merge:
    mov qword [rcx],0
    mov qword [rcx+8],0
.slot:
    mov rax,rcx
.advance:
    add rcx,16
    cmp rcx,rdx
    jb .next
    test rax,rax
    jz fatal
    mov [rax],rdi
    mov [rax+8],rsi
    pop rdx
    pop rsi
    pop rdi
.ret:
    ret

vectors:
%assign vec 0
%rep 32
vector_%+vec:
%if ((1<<vec) & 0x60227d00) = 0
    push 0
%endif
    push vec
    jmp panic
    times 16-($-vector_%+vec) db 0
%assign vec vec+1
%endrep
panic:
    cli
    cld
    pop r8
    pop r9
    pop r10
    mov r11,cr2
    lea rdi,[hud_line_buf]
    lea rsi,[fault_msg]
%macro fault_field 1
    call append_str
    mov rbx,%1
    mov ecx,16
%%digit:
    rol rbx,4
    mov al,bl
    and al,15
    cmp al,10
    jb %%num
    add al,7
%%num:
    add al,'0'
    stosb
    loop %%digit
%endmacro
    fault_field r8
    fault_field r10
    fault_field r9
    fault_field r11
    mov byte [rdi],0
    say hud_line_buf
    cmp byte [changed],0
    je .clean
    call cleanup_gpu
.clean:
    call enable_avx
    lea rdx,[hud_line_buf]
    mov edi,8
    mov esi,80
    mov ecx,0xff4444
    mov r8d,1
    call gop_draw_str
    jmp halt_cpu
uefi_shutdown:
    say off_msg
    mov ax,0x2000
    mov dx,0x604
    out dx,ax
    mov dx,0xb004
    out dx,ax
halt_cpu:
    cli
    hlt
    jmp halt_cpu
