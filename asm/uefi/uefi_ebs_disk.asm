; PCI configuration mechanism 1. Scan through the subordinate bus of each bridge.
section .bss
blk_dev: resd 1
io_port: resd 1
virt_common: resq 1
notify: resq 1
vq: resq 1
avail: resq 1
used_ring: resq 1
request: resq 1
qmask: resd 1
bars: resq 256
section .text
section .rodata
disk_error: db '[wan.os] VirtIO failure or timeout',13,10,0
section .text
disk_fail:
    lea rsi,[disk_error]
    call serial_str
    jmp fatal
%macro disk_deadline 0
    call ticks
    imul rcx,[tsc_ms],5000
    add rcx,rax
%endmacro
pci_read:
    mov dx,0xcf8
    out dx,eax
    add dx,4
    in eax,dx
    ret
pci_scan:
    mov ebx,0x80000000
    mov r10d,0x80010000
    lea r9,[bars]
.device:
    mov eax,ebx
    call pci_read
    cmp ax,-1
    je .next
    cmp eax,0x10011af4
    je .blk
    cmp eax,0x10421af4
    jne .class
.blk:
    cmp dword [blk_dev],0
    jne .class
    mov [blk_dev],ebx
.class:
    lea eax,[rbx+8]
    call pci_read
    shr eax,16
    cmp ax,0x604
    jne .endpoint
    lea eax,[rbx+24]
    call pci_read
    and eax,0xff0000
    add eax,0x80010000
    cmp eax,r10d
    cmova r10d,eax
    jmp .next
.endpoint:
    mov ecx,16
.bar:
    lea eax,[rbx+rcx]
    call pci_read
    test al,1
    jnz .advance
    mov r8d,eax
    and r8d,-16
    and al,6
    cmp al,4
    jne .record
    add ecx,4
    lea eax,[rbx+rcx]
    call pci_read
    shl rax,32
    or r8,rax
.record:
    test r8,r8
    jz .advance
    lea rax,[bars+255*8]
    cmp r9,rax
    jae fatal
    mov [r9],r8
    add r9,8
    inc r8
    cmp r15,r8
    cmovb r15,r8
.advance:
    add ecx,4
    cmp ecx,40
    jb .bar
.next:
    add ebx,256
    cmp ebx,r10d
    jb .device
    ret
pci_uncache:
    lea r9,[bars]
.next:
    mov rdi,[r9]
    test rdi,rdi
    jz .done
    mov esi,1
    mov edx,24
    call cache_range
    add r9,8
    jmp .next
.done:
    ret

virtio_init:
    mov ebx,[blk_dev]
    test ebx,ebx
    jz fatal
    lea eax,[rbx+4]
    call pci_read
    or ax,7
    out dx,ax
    lea eax,[rbx+16]
    call pci_read
    test al,1
    jz .modern
    and eax,0xfffc
    mov [io_port],eax
    lea edx,[rax+18]
    xor eax,eax
    out dx,al
    inc eax
    out dx,al
    mov al,3
    out dx,al
    sub dx,14
    xor eax,eax
    out dx,eax
    add dx,10
    out dx,ax
    sub dx,2
    in ax,dx
    movzx ebp,ax
    jmp .setup
.modern:
    lea eax,[rbx+0x34]
    call pci_read
    movzx esi,al
    mov edi,48
.cap:
    test esi,esi
    jz .features
    dec edi
    jz fatal
    lea eax,[rbx+rsi]
    call pci_read
    movzx ecx,ah
    xchg ecx,esi
    cmp al,9
    jne .cap
    shr eax,24
    cmp eax,2
    ja .cap
    mov r10d,eax
    lea eax,[rbx+rcx+4]
    call pci_read
    movzx eax,al
    cmp eax,5
    ja fatal
    lea r8d,[rbx+rax*4+16]
    mov eax,r8d
    call pci_read
    mov r9d,eax
    and r9d,-16
    test al,4
    jz .offset
    lea eax,[r8+4]
    call pci_read
    shl rax,32
    or r9,rax
.offset:
    lea eax,[rbx+rcx+8]
    call pci_read
    add r9,rax
    cmp r10d,1
    jne .notify
    mov [virt_common],r9
    jmp .cap
.notify:
    mov [notify],r9
    lea eax,[rbx+rcx+16]
    call pci_read
    mov r14d,eax
    jmp .cap
.features:
    mov r12,[virt_common]
    test r12,r12
    jz fatal
    cmp qword [notify],0
    je fatal
    mov byte [r12+20],0
    disk_deadline
.reset:
    mov al,[r12+20]
    test al,al
    jz .ready
    test al,0xc0
    jnz disk_fail
    pause
    call ticks
    cmp rax,rcx
    jb .reset
    jmp disk_fail
.ready:
    mov byte [r12+20],1
    mov byte [r12+20],3
    mov dword [r12],1
    test dword [r12+4],1
    jz fatal
    mov dword [r12+8],0
    mov dword [r12+12],0
    mov dword [r12+8],1
    mov dword [r12+12],1
    mov byte [r12+20],11
    test byte [r12+20],8
    jz fatal
    mov word [r12+22],0
    movzx ebp,word [r12+24]
    movzx eax,word [r12+30]
    imul rax,r14
    add [notify],rax
.setup:
    cmp ebp,3
    jb fatal
    cmp ebp,32768
    ja fatal
    lea eax,[rbp-1]
    test eax,ebp
    jnz fatal
    mov [qmask],eax
    imul esi,ebp,26
    add esi,12288
    call alloc_low
    mov [vq],rax
    mov ecx,ebp
    shl ecx,4
    add rcx,rax
    mov [avail],rcx
    mov word [rcx],1
    lea rdi,[rcx+rbp*2+4101]
    and rdi,-4096
    mov [used_ring],rdi
    lea rsi,[rdi+rbp*8+16]
    mov [request],rsi
    mov [rax],rsi
    mov dword [rax+8],16
    mov dword [rax+12],0x10001
    mov dword [rax+28],0x20003
    add rsi,16
    mov [rax+32],rsi
    mov dword [rax+40],1
    mov dword [rax+44],2
    mov edx,[io_port]
    test edx,edx
    jz .mmio
    add dx,8
    shr eax,12
    out dx,eax
    add dx,10
    mov al,7
    out dx,al
    ret
.mmio:
    mov [r12+32],rax
    mov [r12+40],rcx
    mov [r12+48],rdi
    mov word [r12+28],1
    mov byte [r12+20],15
    ret

; eax=LBA, ecx=sectors (1..256), rdi=physical destination. Single outstanding chain.
read_disk:
    mov r8,[request]
    mov [r8+8],eax
    mov byte [r8+16],255
    mov r9,[vq]
    mov [r9+16],rdi
    shl ecx,9
    mov [r9+24],ecx
    mov r10,[avail]
    movzx eax,word [r10+2]
    mov edx,eax
    and edx,[qmask]
    mov word [r10+rdx*2+4],0
    inc ax
    sfence
    mov [r10+2],ax
    mfence
    mov edx,[io_port]
    test edx,edx
    jz .mmio
    add dx,16
    xor eax,eax
    out dx,ax
    jmp .poll
.mmio:
    mov rax,[notify]
    mov word [rax],0
.poll:
    mov r9,[used_ring]
    mov r11w,[r10+2]
    disk_deadline
.wait:
    pause
    cmp r11w,[r9+2]
    je .complete
    call ticks
    cmp rax,rcx
    jae disk_fail
    mov edx,[io_port]
    test edx,edx
    jz .check_mmio
    add dx,18
    in al,dx
    jmp .status
.check_mmio:
    mov r10,[virt_common]
    mov al,[r10+20]
.status:
    test al,0xc0                  ; DEVICE_NEEDS_RESET or FAILED
    jnz disk_fail
    jmp .wait
.complete:
    lfence
    cmp byte [r8+16],0
    jne disk_fail
    ret
%include "uefi/uefi_ebs_fat32.asm"
