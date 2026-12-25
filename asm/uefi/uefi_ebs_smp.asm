section .rodata
cpu_msg: db '[wan.os] ACPI MADT cpus=',0
online_msg: db '[wan.os] LAPIC SIPI online=',0
section .bss
lapic: resq 1
cpu_ids: resb 256
section .text
madt:
    mov rsi,[rsdp]
    test rsi,rsi
    jz fatal
    mov ecx,4
    mov eax,[rsi+16]
    cmp byte [rsi+15],2
    jb .root
    cmp qword [rsi+24],0
    je .root
    mov rax,[rsi+24]
    mov ecx,8
.root:
    mov edx,[rax+4]
    add rdx,rax
    lea rsi,[rax+36]
.table:
    cmp rsi,rdx
    jae fatal
    mov eax,[rsi]
    cmp ecx,4
    je .test
    mov rax,[rsi]
.test:
    add rsi,rcx
    cmp dword [rax],'APIC'
    jne .table
    mov edx,[rax+4]
    add rdx,rax
    mov ecx,[rax+36]
    mov [lapic],rcx
    lea rsi,[rax+44]
    lea rdi,[cpu_ids]
    xor eax,eax
.entry:
    cmp rsi,rdx
    jae .done
    movzx ecx,byte [rsi+1]
    cmp ecx,2
    jb fatal
    cmp byte [rsi],5
    jne .cpu
    mov r8,[rsi+4]
    mov [lapic],r8
.cpu:
    cmp byte [rsi],0
    jne .next
    test byte [rsi+4],3
    jz .next
    cmp eax,256
    jae fatal
    mov bl,[rsi+3]
    mov [rdi+rax],bl
    inc eax
.next:
    add rsi,rcx
    jmp .entry
.done:
    mov [total_cpus],rax
    say cpu_msg
    call serial_dec
    say str_crlf
    ret

delay_us:
    imul rax,[tsc_ms]
    xor edx,edx
    mov ecx,1000
    div rcx
    mov rcx,rax
    call ticks
    add rcx,rax
    jmp wait_deadline
wait_frame:
    imul rcx,[tsc_ms],125
    shr rcx,1
    add rcx,[frame_start]
wait_deadline:
    pause
    call ticks
    cmp rax,rcx
    jb wait_deadline
    ret

; Bring up each AP once. Never publish an epoch until every worker is ready.
uefi_pool_stop:
    ret
uefi_pool_start:
    cmp qword [ap_stacks],0
    jne .return
    save
    mov r12,[lapic]
    mov r13d,[r12+0x20]
    shr r13d,24
    mov eax,[total_cpus]
    test edi,edi
    jz .all
    cmp eax,edi
    cmova eax,edi
.all:
    dec eax
    mov [workers],eax
    jz .report
    shl eax,16
    mov esi,eax
    call allocate_raw
    mov [ap_stacks],rax
    lea rsi,[trampoline]
    mov edi,0x8000
    mov ecx,tramp_end-trampoline
    rep movsb
    mov eax,[root_pt]
    mov [abs 0x8fe0],eax
    lea rax,[ap_main]
    mov [abs 0x8fe8],rax
    mfence
    lea r14,[cpu_ids]
    xor ebp,ebp
.next:
    movzx ebx,byte [r14]
    inc r14
    cmp ebx,r13d
    je .next
    shl ebx,24
    mov eax,0xc500
    call ipi
    mov eax,10000
    call delay_us
    mov eax,0x4608
    call ipi
    mov eax,200
    call delay_us
    inc ebp
    cmp [ap_ready],ebp
    jae .ready
    mov eax,0x4608
    call ipi
    mov r15d,1000
.wait:
    mov eax,1000
    call delay_us
    cmp [ap_ready],ebp
    jae .ready
    dec r15d
    jnz .wait
    jmp fatal
.ready:
    cmp ebp,[workers]
    jb .next
.report:
    say online_msg
    mov eax,[ap_ready]
    inc eax
    call serial_dec
    say str_slash
    mov eax,[total_cpus]
    call serial_dec
    say str_crlf
    restore
.return:
    ret
ipi:
    mov [r12+0x310],ebx
    mov [r12+0x300],eax
.wait:
    pause
    test dword [r12+0x300],4096
    jnz .wait
    ret

%define LOW(x) (0x8000+x-trampoline)
bits 16
trampoline:
    cli
    xor ax,ax
    mov ds,ax
    lgdt [LOW(tmp_ptr)]
    mov eax,cr0
    or al,1
    mov cr0,eax
    jmp dword 8:LOW(protected)
bits 32
protected:
    mov ax,16
    mov ds,ax
    mov es,ax
    mov ss,ax
    mov eax,32
    mov cr4,eax
    mov eax,[0x8fe0]
    mov cr3,eax
    mov ecx,0xc0000080
    rdmsr
    or eax,256
    wrmsr
    mov eax,cr0
    and eax,0x9fffffff
    or eax,0x80000001
    mov cr0,eax
    jmp 24:LOW(long_mode)
bits 64
long_mode:
    jmp [abs 0x8fe8]
tmp_ptr: dw 31
    dd LOW(tmp_gdt)
tmp_gdt: dq 0,0x00cf9b000000ffff,0x00cf93000000ffff,0x00af9b000000ffff
tramp_end:
ap_main:
    cld
    mov eax,1
    lock xadd [ap_claimed],eax
    cmp eax,[workers]
    jae halt_cpu
    inc eax
    shl eax,16
    add rax,[ap_stacks]
    mov rsp,rax
    call segments
    call set_pat
    call enable_avx
    test eax,eax
    jz halt_cpu
    mov r12d,[epoch]
    lock inc dword [ap_ready]
.spin:
    pause
    cmp r12d,[epoch]
    je .spin
    mov r12d,[epoch]
    call steal
    lock dec dword [pending]
    jmp .spin
