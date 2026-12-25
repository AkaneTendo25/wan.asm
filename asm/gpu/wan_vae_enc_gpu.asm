; Single-context encoder shares the decoder's GEMM, attention and slab ABI.
section .bss
ve_total: resd 1
ve_pixels: resd 1
section .text

%macro ve_down 2
    shr dword [vd_h],1
    shr dword [vd_w],1
    shr dword [vd_hw],2
    shr dword [vd_n],2
    vd_project a,b,%1,%1+1,%2,%2,9,0,2
%if %1 != 3300
    cmp dword [vd_start],0
    jne %%active
    ; Frame zero bypasses time_conv. Seed only the last prefix row.
    mov edx,[vd_hw]
    imul edx,%2
    add rdx,rdx
    mov rdi,[vd_next]
    add rdi,rdx
    lea rax,[rdi+rdx]
    mov [vd_next],rax
    mov rsi,[vd_b]
    vd_check wan_gpu_dtod
%endif
    mov rax,[vd_a]
    xchg rax,[vd_b]
    mov [vd_a],rax
%if %1 != 3300
    jmp %%done
%%active:
    vd_project b,a,%1+2,%1+5,%2,%2,3,0,3
%%done:
%endif
%endmacro

; int wan_gpu_encode(header, dense_device_ptrs, rgb, T,H,W, z)
; FP32 RGB [T,3,H,W] in [0,1] -> FP32 [16,1+(T-1)/4,H/8,W/8].
global wan_gpu_encode:function
wan_gpu_encode:
    mov rax,[rsp+8]
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov rbp,rsp
    mov [vd_dst],rax
    mov [vd_z],rdx
    mov r14,rdi
    mov r15,rsi
    lea r12,[vd_mm]
    lea r13,[vd_args]
%ifndef GPU_EXE
    mov qword [vd_slab],0
%endif
    cmp dword [r14+12],7
    jne .bad
    cmp dword [r14+60],1
    jne .bad
    cmp dword [r14+16],16
    jne .bad
    mov edx,[r14+20]
    test edx,7
    jnz .bad
    cmp edx,16
    jb .bad
    cmp edx,256
    ja .bad
    mov [vd_d],edx
    lea eax,[rdx*2]
    mov [vd_d2],eax
    lea eax,[rdx*4]
    mov [vd_d4],eax
    test r8d,r8d
    jle .bad
    test r9d,r9d
    jle .bad
    mov eax,r8d
    or eax,r9d
    test eax,15
    jnz .bad
    mov [vd_h],r8d
    mov [vd_w],r9d
    imul r8d,r9d
    jo .bad
    mov [vd_hw],r8d
    mov [vd_left],ecx
    dec ecx
    js .bad
    test ecx,3
    jnz .bad
    shr ecx,2
    inc ecx
    imul ecx,r8d
    jo .bad
    shr ecx,6
    mov [ve_total],ecx
    mov dword [vd_start],0
    mov dword [vd_wan],1
    ; In full-resolution dim-channel frames: three (2+4) work buffers,
    ; 16 cache frames (2*(8/d + 4 + 7/4 + 16/16 + 40/64) <= 16).
    imul rdx,r8
    cmp rdx,0x0fffffff
    ja .bad
    imul rbx,rdx,32
    imul rsi,rdx,68
    shr r8d,6
    add r8d,7
    and r8d,-8
    imul r8,r8
    add r8,r8
    mov eax,1<<28
    cmp r8,rax
    cmovb r8,rax
    add rsi,r8
%ifdef GPU_EXE
    cmp [vd_capacity],rsi
    jae .ready
    mov [vd_capacity],rsi
    mov rdi,[vd_slab]
    test rdi,rdi
    jz .alloc
    vd_check wan_gpu_free
    mov rsi,[vd_capacity]
.alloc:
%endif
    lea rdi,[vd_slab]
    vd_check wan_gpu_alloc
.ready:
    mov rdi,[vd_slab]
    mov [vd_cache],rdi
    lea rax,[rdi+rbx]
    mov rdx,rbx
    shr rdx,3
    add rax,rdx
    mov [vd_a],rax
    lea rcx,[rdx+rdx*2]
    add rax,rcx
    mov [vd_b],rax
    add rax,rcx
    mov [vd_c],rax
    lea rax,[rax+rdx*2]
    mov [vd_col],rax
    mov rdx,rbx
    shr rdx,2
    xor esi,esi
    vd_check wan_gpu_memset32
.chunk:
    mov rax,[vd_cache]
    mov [vd_next],rax
    mov eax,1
    cmp dword [vd_start],0
    je .input
    mov eax,4
.input:
    sub [vd_left],eax
    imul eax,[vd_hw]
    mov [ve_pixels],eax
    mov [vd_n],eax
    mov [r13+16],eax
    lea esi,[rax+31]
    shr esi,5
    mov eax,[vd_hw]
    mov [r13+24],eax
    mov rax,[vd_z]
    mov [r13],rax
    mov rax,[vd_b]
    mov [r13+8],rax
    mov qword [r13+32],0
    vd_launch encode
    vd_project b,a,4,7,8,[vd_d],27
    vd_block 0,[vd_d],[vd_d]
    vd_block 1,[vd_d],[vd_d]
    ve_down 3300,[vd_d]
    vd_block 2,[vd_d],[vd_d2]
    vd_block 3,[vd_d2],[vd_d2]
    ve_down 3316,[vd_d2]
    vd_block 4,[vd_d2],[vd_d4]
    vd_block 5,[vd_d4],[vd_d4]
    ve_down 3332,[vd_d4]
    vd_block 6,[vd_d4],[vd_d4]
    vd_block 7,[vd_d4],[vd_d4]
    vd_block 8,[vd_d4],[vd_d4]
    mov dword [vd_t],1
    call vd_attention
    vd_block 9,[vd_d4],[vd_d4]
    vd_normalize a,b,8,[vd_d4],1
    vd_project b,c,9,12,[vd_d4],32,27
    vd_project c,a,2,3,32,32,1
    mov rax,[vd_a]
    mov [r13],rax
    mov rax,[vd_dst]
    mov [r13+8],rax
    mov esi,[vd_hw]
    mov [r13+16],esi
    mov eax,[ve_total]
    mov [r13+24],eax
    mov rax,[r15]
    mov [r13+32],rax
    mov rax,[r15+8]
    mov [r13+40],rax
    mov eax,[vd_start]
    mov [r13+48],eax
    add [vd_start],esi
    add esi,15
    shr esi,4
    vd_launch encode
    xor eax,eax
    cmp dword [vd_left],0
    je vd_exit
    mov eax,[ve_pixels]
    imul rax,12
    add [vd_z],rax
    shl dword [vd_h],3
    shl dword [vd_w],3
    shl dword [vd_hw],6
    jmp .chunk
.bad:
    mov eax,-1
    jmp vd_exit
