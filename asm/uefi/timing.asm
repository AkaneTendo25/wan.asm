; TSC ticks per millisecond. Use firmware Stall only in the portable build.
section .bss
tsc_ms: resq 1
run_start: resq 1
io_ticks: resq 1
dit_start: resq 1
dit_end: resq 1
vae_start: resq 1
vae_end: resq 1
t5_start: resq 1
t5_end: resq 1
draw_start: resq 1
draw_end: resq 1
frame_start: resq 1
section .rodata
clock_msg: db '[wan.os] RDTSC kHz=',0
pause_msg: db 'Pause toggled',13,10,0
load_msg: db 'LOAD MS ',0
t5_msg: db ' T5 ',0
dit_msg: db ' DIT ',0
vae_msg: db ' VAE ',0
draw_msg: db ' DRAW US ',0
total_msg: db ' TOTAL MS ',0
section .text
%macro stamp 1
    push rax
    push rdx
    call ticks
    mov [%1],rax
    pop rdx
    pop rax
%endmacro
ticks:
    lfence
    rdtsc
    shl rdx,32
    or rax,rdx
    ret
; Include lookup, allocation, progress and the actual reads in the file timer.
timed_load:
    call ticks
    push rax
    call uefi_load_file
    xchg [rsp],rax
    sub [io_ticks],rax
    push rdx
    call ticks
    add [io_ticks],rax
    pop rdx
    pop rax
    ret
begin_run:
    mov qword [io_ticks],0
    stamp run_start
    mov qword [t5_start],0
    mov qword [t5_end],0
    ret
clock_init:
    save
    ; Minimize preemption bias in a virtual machine.
    mov r12,-1
    mov r13d,5
.sample:
%ifdef UEFI_BS
    call ticks
    mov rbx,rax
    sub rsp,32
    mov ecx,20000
    mov rax,[efi_bs]
    call [rax+0xf8]
    add rsp,32
%else
    in al,0x61
    and al,0xfc
    out 0x61,al
    mov al,0xb0
    out 0x43,al
    mov ax,23864
    out 0x42,al
    mov al,ah
    out 0x42,al
    call ticks
    mov rbx,rax
    in al,0x61
    or al,1
    out 0x61,al
.wait:
    in al,0x61
    test al,32
    jz .wait
%endif
    call ticks
    sub rax,rbx
    xor edx,edx
    mov ecx,20
    div rcx
    cmp rax,r12
    cmovb r12,rax
    dec r13d
    jnz .sample
    mov rax,r12
    cmp rax,1
    jae .ok
    mov eax,1
.ok:
    mov [tsc_ms],rax
    lea rsi,[clock_msg]
    call serial_str
    call serial_dec
    lea rsi,[str_crlf]
    call serial_str
    restore

%macro metric 3
    lea rsi,[%1]
    call append_str
%ifidni %1,load_msg
    mov rax,[io_ticks]
%else
    mov rax,[%3]
    sub rax,[%2]
%endif
%ifidni %1,draw_msg
    imul rax,1000
%endif
    xor edx,edx
    div qword [tsc_ms]
    call append_uint
%endmacro
timings:
    save
    lea rdi,[hud_line_buf]
    metric load_msg,run_start,dit_start
    metric t5_msg,t5_start,t5_end
    metric dit_msg,dit_start,dit_end
    metric vae_msg,vae_start,vae_end
    metric draw_msg,draw_start,draw_end
    metric total_msg,run_start,draw_end
    mov byte [rdi],0
    mov qword [t5_end],0
    lea rsi,[hud_line_buf]
    call serial_str
    lea rsi,[str_crlf]
    call serial_str
    cmp qword [fb_base],0
    je .done
    xor edi,edi
    mov esi,6
    mov edx,[fb_width]
    mov ecx,12
    mov r8d,0x0d1117
    call gop_fill_rect
    mov edi,24
    mov esi,7
    lea rdx,[hud_line_buf]
    mov ecx,0x38bdf8
    mov r8d,1
    call gop_draw_str
.done:
    restore
