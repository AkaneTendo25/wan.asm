; Read-only FAT32 root. Cache the FAT and issue contiguous runs up to 128 KiB.
section .bss
fat: resq 1
fat_entries: resd 1
data_lba: resd 1
spc: resd 1
root_cl: resd 1
dir_buf: resq 1
lfn: resb 261
short_name: resb 13
section .rodata
lfn_pos: db 1,3,5,7,9,14,16,18,20,22,24,28,30
disk_msg: db '[wan.os] PCI VirtIO-blk + FAT32 load OK bytes=',0
rate_msg: db ' MiB/s=',0
section .text
uefi_fs_init:
    cmp byte [native_disk],0
    jne .native
    ret
.native:
    save
    call virtio_init
    mov esi,65536
    call allocate_raw
    mov [dir_buf],rax
    mov rdi,rax
    xor ebx,ebx
    xor eax,eax
    mov ecx,1
    call read_disk
    cmp word [rdi+510],0xaa55
    jne fatal
    lea rsi,[rdi+446]
    mov ebp,4
.partition:
    mov al,[rsi+4]
    cmp al,0xef
    je .mbr
    cmp al,11
    je .mbr
    cmp al,12
    je .mbr
    add rsi,16
    dec ebp
    jnz .partition
    jmp .vbr
.mbr:
    mov ebx,[rsi+8]
    mov eax,ebx
    mov ecx,1
    call read_disk
.vbr:
    cmp word [rdi+11],512
    jne fatal
    movzx eax,byte [rdi+13]
    lea ecx,[rax-1]
    test eax,eax
    jz fatal
    test eax,ecx
    jnz fatal
    mov [spc],eax
    mov eax,[rdi+44]
    mov [root_cl],eax
    movzx eax,word [rdi+14]
    add ebx,eax
    mov ebp,[rdi+36]
    cmp ebp,0x200000
    ja fatal
    movzx eax,byte [rdi+16]
    imul eax,ebp
    add eax,ebx
    mov [data_lba],eax
    mov esi,ebp
    shl esi,7
    mov [fat_entries],esi
    shl esi,2
    call allocate_raw
    mov [fat],rax
    mov rdi,rax
.fat:
    mov r14d,256
    cmp ebp,r14d
    cmovb r14d,ebp
    mov ecx,r14d
    mov eax,ebx
    call read_disk
    add ebx,r14d
    imul eax,r14d,512
    add rdi,rax
    sub ebp,r14d
    jnz .fat
    restore

; ebx current cluster -> eax sector, edx next cluster
cluster:
    cmp ebx,2
    jb fatal
    cmp ebx,[fat_entries]
    jae fatal
    mov rax,[fat]
    mov edx,[rax+rbx*4]
    and edx,0xfffffff
    lea eax,[rbx-2]
    imul eax,[spc]
    add eax,[data_lba]
    ret
name_eq:
    mov rdi,r12
.loop:
    lodsb
    cmp byte [rdi+1],0
    jne .no
    mov dl,[rdi]
    test al,al
    jz .end
    cmp al,'A'
    jb .second
    cmp al,'Z'
    ja .second
    or al,32
.second:
    cmp dl,'A'
    jb .compare
    cmp dl,'Z'
    ja .compare
    or dl,32
.compare:
    cmp al,dl
    jne .no
    add rdi,2
    jmp .loop
.end:
    cmp al,dl
.no:
    ret

uefi_load_file:
    cmp byte [native_disk],0
    je cached_file
    save
    lea r12,[rdi+2]
    mov ebx,[root_cl]
    mov byte [lfn],0
    mov r15d,[fat_entries]
.directory:
    dec r15d
    jz fatal
    call cluster
    mov r14d,edx
    mov rdi,[dir_buf]
    mov ecx,[spc]
    call read_disk
    mov rbp,rdi
    imul r13d,[spc],512
    add r13,rbp
.entry:
    movzx eax,byte [rbp]
    test eax,eax
    jz .missing
    cmp al,0xe5
    je .clear
    cmp byte [rbp+11],15
    jne .short
    test al,64
    jz .part
    mov byte [lfn+260],0
    lea rdi,[lfn]
    mov ecx,260
    push rax
    xor eax,eax
    rep stosb
    pop rax
.part:
    and eax,31
    dec eax
    cmp eax,19
    ja .clear
    imul eax,13
    lea rdi,[lfn]
    add rdi,rax
    lea rsi,[lfn_pos]
    mov ecx,13
.copy:
    movzx eax,byte [rsi]
    inc rsi
    mov al,[rbp+rax]
    stosb
    loop .copy
    jmp .next
.short:
    test byte [rbp+11],24
    jnz .clear
    lea rsi,[lfn]
    call name_eq
    je .found
    lea rdi,[short_name]
    xor ecx,ecx
.char:
    mov al,[rbp+rcx]
    cmp al,' '
    je .skip
    cmp ecx,8
    jne .emit
    mov byte [rdi],'.'
    inc rdi
.emit:
    stosb
.skip:
    inc ecx
    cmp ecx,11
    jb .char
    mov byte [rdi],0
    lea rsi,[short_name]
    call name_eq
    je .found
.clear:
    mov byte [lfn],0
.next:
    add rbp,32
    cmp rbp,r13
    jb .entry
    mov ebx,r14d
    cmp ebx,0xffffff8
    jb .directory
.missing:
    xor eax,eax
    xor edx,edx
    restore
.found:
    mov r13d,[rbp+28]
    test r13d,r13d
    jz .missing
    movzx ebx,word [rbp+20]
    shl ebx,16
    mov bx,[rbp+26]
    call ticks
    mov r12,rax
    mov rsi,r13
    call allocate_raw
    mov r14,rax
    mov rdi,rax
    lea r15,[r13+511]
    shr r15,9
.run:
    call cluster
    mov ebp,eax
    mov esi,[spc]
.extend:
    cmp esi,256
    jae .issue
    cmp esi,r15d
    jae .issue
    inc ebx
    cmp ebx,edx
    jne .issue
    call cluster
    add esi,[spc]
    jmp .extend
.issue:
    mov ebx,edx
    cmp esi,r15d
    cmova esi,r15d
    mov ecx,esi
    mov eax,ebp
    call read_disk
    imul eax,esi,512
    add rdi,rax
    sub r15d,esi
    jnz .run
    call ticks
    sub rax,r12
    mov rcx,rax
    say disk_msg
    mov rax,r13
    call serial_dec
    say rate_msg
    mov rax,r13
    imul rax,1000
    shr rax,20
    mul qword [tsc_ms]
    ; Keep the divisor nonzero and the quotient representable.
    cmp rcx,rdx
    ja .divide
    lea rcx,[rdx+1]
.divide:
    div rcx
    call serial_dec
    say str_crlf
    mov rax,r14
    mov rdx,r13
    restore
