; Decoder workspace belongs to the single current GPU context. Matrices
; are dense FP16 [O,(T),H,W,I], vectors FP32. Activations stay THWC.
default rel
section .bss
alignb 16
vd_args: resq 12
vd_mm: resq 14
vd_slab: resq 1
%ifdef GPU_EXE
vd_capacity: resq 1
%endif
vd_col: resq 1
vd_cache: resq 1
vd_next: resq 1
vd_a: resq 1
vd_b: resq 1
vd_c: resq 1
vd_dst: resq 1
vd_z: resq 1
vd_src: resq 1
vd_out: resq 1
vd_skip: resq 1
vd_att: resq 1
vd_frame: resq 1
vd_work: resq 1
vd_tile: resd 1
vd_pos: resd 1
vd_count: resd 1
vd_hw: resd 1
vd_n: resd 1
vd_h: resd 1
vd_w: resd 1
vd_t: resd 1
vd_left: resd 1
vd_start: resd 1
vd_wan: resd 1
vd_d: resd 1
vd_d2: resd 1
vd_d4: resd 1
vd_d8: resd 1
vd_pad: resd 1
vd_frames: resd 1
vd_ic: resd 1
vd_taps: resd 1
vd_up: resd 1

section .text
%macro vd_check 1
    call %1
    test eax,eax
    jnz vd_exit
%endmacro
%macro vd_launch 1
    mov rdi,r13
    mov edx,1
    mov ecx,1
    vd_check wan_gpu_vae_%1
%endmacro

; r12 points to GEMM arguments, r13 to decoder kernel arguments.
%macro vd_matrix_grid 1
    mov rdi,r12
    mov esi,[r12+32]
    mov edx,[r12+24]
    add esi,127
    add edx,127
    shr esi,7
    shr edx,7
    mov ecx,1
    jmp %1
%endmacro
vd_gemm:
    vd_matrix_grid wan_gpu_gemm_fp16
%ifdef GPU_IMPLICIT
vd_implicit:
    vd_matrix_grid wan_gpu_implicit
%endif

; Fill an im2col tile then project into the corresponding output rows.
; rdi source, rsi destination, edx weight ID, ecx bias ID or -1,
; r8d input channels, r9d output channels, eax taps, ebx nearest.
vd_conv:
    sub rsp,8
    mov [vd_src],rdi
    mov [vd_out],rsi
    mov [vd_ic],r8d
    mov [vd_taps],eax
    mov [vd_up],ebx
    mov rdx,[r15+rdx*8]
    mov [r12+8],rdx
    mov [r12+32],r9d
    imul eax,r8d
    mov [r12+40],eax
    mov dword [r12+48],1
    xor eax,eax
    test ecx,ecx
    js .no_bias
    mov rdx,[r15+rcx*8]
    mov [r12+64],rdx
    inc eax
.no_bias:
    cmp qword [vd_skip],0
    je .plain
    or eax,16
.plain:
    mov [r12+56],eax
    cmp dword [vd_taps],1
    jne .gather
    mov [r12],rdi
    mov [r12+16],rsi
    mov eax,[vd_n]
    mov [r12+24],eax
    mov rax,[vd_skip]
    mov [r12+80],rax
    vd_check vd_gemm
    jmp .done
.gather:
    cmp dword [vd_taps],27
    je .causal
    cmp dword [vd_taps],3
    jne .tiles
.causal:
    ; Restore two preceding frames in the reserved prefix and preserve
    ; the last two before any subsequent op can overwrite this buffer.
    mov edx,[vd_hw]
    imul edx,[vd_ic]
    shl rdx,2
    sub rdi,rdx
    mov [vd_src],rdi
    mov rsi,[vd_next]
    mov rbx,rdx
    vd_check wan_gpu_dtod
    mov rdi,[vd_next]
    mov rsi,[vd_src]
    mov eax,[vd_n]
    imul eax,[vd_ic]
    lea rsi,[rsi+rax*2]
    mov rdx,rbx
    add [vd_next],rbx
    vd_check wan_gpu_dtod
    cmp dword [vd_up],3           ; temporal stride after caching all input rows
    jne .tiles
    shr dword [vd_n],1
.tiles:
    ; The 96-channel RGB projection reads the causal source directly.
    cmp dword [r12+32],3
    jne .regular_grid
    cmp dword [r12+40],2592
    jne .regular_grid
    cmp dword [vd_wan],1
    jne .regular_grid
    mov rax,[vd_src]
    mov edx,[vd_n]
    mov [vd_count],edx
    mov dword [vd_pos],0
    mov ecx,[vd_w]
    jmp .rgb_args
.regular_grid:
%ifdef GPU_IMPLICIT
    ; A full grid can read regular 3x3 neighborhoods directly. Channel
    ; tails and temporal pointwise kernels use materialized tiles below.
    cmp dword [vd_up],2
    jae .materialize
    mov eax,[vd_taps]
    cmp eax,9
    je .regular
    cmp eax,18
    je .regular
    cmp eax,27
    jne .materialize
.regular:
    mov ecx,[vd_ic]
    mov eax,[r12+32]
    or eax,ecx
    test eax,31
    jnz .materialize
    cmp dword [vd_up],0
    je .native
    ; Expand only whole frames into scratch. Each expanded vector
    ; feeds the nine implicit taps instead of nine global stores.
    mov eax,1<<27
    xor edx,edx
    div ecx
    xor edx,edx
    div dword [vd_hw]
    test eax,eax
    jz .materialize
    imul eax,[vd_hw]
    mov dword [vd_taps],1
    mov [r12+104],ecx
    mov edx,[vd_h]
    mov [r12+88],edx
    mov edx,[vd_w]
    mov [r12+96],edx
    jmp .have_tile
.native:
    mov edx,[vd_n]
    cmp edx,65535*128
    ja .materialize
    cmp dword [vd_taps],18
    jne .implicit
    ; Pack one [current,previous] pair instead of nine per pixel.
    mov eax,ecx
    imul rax,rdx
    cmp rax,1<<26
    ja .materialize
    lea esi,[rax+2047]
    shr esi,11
    mov rax,[vd_src]
    mov [r13],rax
    mov rax,[vd_col]
    mov [r13+8],rax
    mov [vd_src],rax
    mov [r13+16],edx
    mov dword [r13+24],0
    mov eax,[vd_h]
    mov [r13+32],eax
    mov eax,[vd_w]
    mov [r13+40],eax
    shr ecx,3
    mov [r13+48],ecx
    mov dword [r13+56],2
    mov dword [r13+64],0
    vd_launch gather
    mov edx,[vd_n]
    mov ecx,[vd_ic]
    add ecx,ecx
.implicit:
    mov [r12+24],edx
    mov [r12+104],ecx
    mov eax,[vd_h]
    mov [r12+88],eax
    mov eax,[vd_w]
    mov [r12+96],eax
    mov rax,[vd_src]
    mov [r12],rax
    mov rax,[vd_out]
    mov [r12+16],rax
    mov rax,[vd_skip]
    mov [r12+80],rax
    vd_check vd_implicit
    jmp .done
.materialize:
%endif
    mov eax,1<<27                   ; 256 MiB in half elements
    xor edx,edx
    div dword [r12+40]
    and eax,-128
.have_tile:
    mov [vd_tile],eax
    mov dword [vd_pos],0
.loop:
    mov eax,[vd_n]
    sub eax,[vd_pos]
    cmp eax,[vd_tile]
    cmova eax,[vd_tile]
    mov [vd_count],eax
    mov [r12+24],eax
    mov [r13+16],eax
    mov rdx,[vd_src]
    mov [r13],rdx
    mov rdx,[vd_col]
    mov [r13+8],rdx
    mov [r12],rdx
    mov edx,[vd_pos]
    mov [r13+24],edx
    mov edx,[vd_h]
    mov [r13+32],edx
    mov edx,[vd_w]
    mov [r13+40],edx
    mov edx,[vd_ic]
    shr edx,3
    mov [r13+48],edx
    mov esi,eax
    imul esi,edx
    add esi,255
    shr esi,8
    mov edx,[vd_taps]
    mov [r13+56],edx
    mov edx,[vd_up]
    mov [r13+64],edx
    vd_launch gather
    mov eax,[r12+32]
    cmp eax,3
    je .rgb
    imul eax,[vd_pos]
    add rax,rax
    mov rdx,[vd_out]
    add rdx,rax
    mov [r12+16],rdx
    add rax,[vd_skip]
    mov [r12+80],rax
%ifdef GPU_IMPLICIT
    cmp dword [vd_taps],1
    jne .explicit
    vd_check vd_implicit
    jmp .next
.explicit:
%endif
    vd_check vd_gemm
    jmp .next
.rgb:
    mov ecx,[vd_wan]
    mov rax,[vd_col]
.rgb_args:
    mov [r13],rax
    mov rax,[r12+8]
    mov [r13+8],rax
    mov rax,[vd_dst]
    mov [r13+16],rax
    mov esi,[vd_count]
    mov [r13+24],esi
    add esi,7
    shr esi,3
    mov eax,[vd_hw]
    mov [r13+32],eax
    mov eax,[r12+40]
    mov [r13+40],eax
    mov eax,[vd_pos]
    mov [r13+48],eax
    mov rax,[r12+64]
    mov [r13+56],rax
    mov [r13+64],ecx
    vd_launch rgb
.next:
    mov eax,[vd_count]
    add [vd_pos],eax
    mov eax,[vd_n]
    cmp [vd_pos],eax
    jb .loop
.done:
    add rsp,8
    ret

; src, dst, weight, bias, Cin, Cout, taps, optional skip and nearest
%macro vd_project 7-9 0,0
    mov rdi,[vd_%1]
    mov rsi,[vd_%2]
    mov edx,%3
    mov ecx,%4
    mov r8d,%5
    mov r9d,%6
    mov eax,%7
    mov ebx,%9
%ifidni %8,0
    mov qword [vd_skip],0
%else
    mov r10,[vd_%8]
    mov [vd_skip],r10
%endif
    call vd_conv
%endmacro

%macro vd_normalize 5
    mov rax,[vd_%1]
    mov [r13],rax
    mov rax,[vd_%2]
    mov [r13+8],rax
    mov rax,[r15+(%3)*8]
    mov [r13+16],rax
    mov esi,[vd_n]
    mov [r13+24],esi
    add esi,7
    shr esi,3
    mov eax,%4
    mov [r13+32],eax
    mov dword [r13+40],%5
    vd_launch norm
%endmacro

%macro vd_transform 4
    mov rax,[vd_%1]
    mov [r13],rax
    mov rax,[vd_%2]
    mov [r13+8],rax
    mov esi,[vd_n]
    mov [r13+16],esi
    mov eax,%3
    mov [r13+24],eax
    imul esi,eax
    imul esi,%4+1
    add esi,2047
    shr esi,11
    mov dword [r13+32],%4
    mov eax,[vd_hw]
    mov [r13+40],eax
    vd_launch post
%endmacro

%macro vd_block 3
%assign vd_id 3000+16*%1
    vd_normalize a,b,vd_id,%2,1
    vd_project b,c,vd_id+1,vd_id+4,%2,%3,27
    vd_normalize c,b,vd_id+5,%3,1
%ifnidni %2,%3
    vd_project a,c,vd_id+10,vd_id+11,%2,%3,1
    vd_project b,a,vd_id+6,vd_id+9,%3,%3,27,c
%else
    vd_project b,a,vd_id+6,vd_id+9,%3,%3,27,a
%endif
%endmacro

%macro vd_double 0
    shl dword [vd_h],1
    shl dword [vd_w],1
    shl dword [vd_hw],2
    shl dword [vd_n],2
%endmacro
%macro vd_upsample 4
%if %1 != 3332
    cmp dword [vd_start],0
    jne %%active
    ; The first frame bypasses time_conv. Its two cache rows stay zero.
    mov eax,[vd_hw]
    imul eax,%2
    shl rax,2
    add [vd_next],rax
    jmp %%spatial
%%active:
    vd_project a,b,%1+2,%1+5,%2,%3,3
    vd_transform b,a,%2,1
    shl dword [vd_n],1
%%spatial:
%endif
    vd_double
    vd_project a,b,%1,%1+1,%2,%4,9,0,1
    mov rax,[vd_a]
    xchg rax,[vd_b]
    mov [vd_a],rax
%endmacro

; Attention is per frame. Pad the spatial sequence to eight for the
; probability/value NN GEMM. Mask padded logits and zero padded values.
vd_attention:
    sub rsp,8
    mov eax,[vd_t]
    mov [vd_frames],eax
    mov eax,[vd_hw]
    mov [vd_n],eax
    add eax,7
    and eax,-8
    mov [vd_pad],eax
    mov eax,[vd_hw]
    imul eax,[vd_d4]
    add rax,rax
    mov [vd_frame],rax
    mov rax,[vd_a]
    mov [vd_att],rax
.frame:
    vd_normalize att,b,20,[vd_d4],0
    mov eax,[vd_d4]
    imul eax,3
    mov [vd_ic],eax
    vd_project b,c,21,22,[vd_d4],[vd_ic],1
    mov eax,[vd_pad]
    cmp eax,[vd_hw]
    je .split
    imul eax,[vd_d4]
    imul edx,eax,3
    shr edx,1
    mov rdi,[vd_b]
    xor esi,esi
    vd_check wan_gpu_memset32
.split:
    mov rax,[vd_c]
    mov [r13],rax
    mov rax,[vd_b]
    mov [r13+8],rax
    mov eax,[vd_n]
    mov [r13+16],eax
    mov eax,[vd_d4]
    mov [r13+24],eax
    mov dword [r13+32],2
    mov eax,[vd_pad]
    mov [r13+40],eax
    imul rsi,[vd_frame],3
    add rsi,4095
    shr rsi,12
    vd_launch post
    mov rax,[vd_b]
    mov [r12],rax
    mov edx,[vd_pad]
    mov [r12+32],edx
    mov ecx,[vd_d4]
    mov [r12+40],ecx
    imul edx,ecx
    lea rax,[rax+rdx*2]
    mov [r12+8],rax
    mov rax,[vd_col]
    mov [r12+16],rax
    mov dword [r12+56],0
    vd_check vd_gemm
    mov rax,[vd_col]
    mov [r13],rax
    mov esi,[vd_n]
    mov [r13+8],esi
    add esi,7
    shr esi,3
    mov eax,[vd_pad]
    mov [r13+16],eax
    mov eax,[vd_d4]
    mov [r13+24],eax
    vd_launch softmax
    mov rax,[vd_col]
    mov [r12],rax
    mov eax,[vd_pad]
    mov [r12+40],eax
    mov ecx,[vd_d4]
    mov [r12+32],ecx
    imul eax,ecx
    mov rdx,[vd_b]
    lea rdx,[rdx+rax*4]
    mov [r12+8],rdx
    mov rax,[vd_c]
    mov [r12+16],rax
    mov dword [r12+48],0
    vd_check vd_gemm
    vd_project c,att,23,24,[vd_d4],[vd_d4],1,att
    mov rax,[vd_frame]
    add [vd_att],rax
    dec dword [vd_frames]
    jnz .frame
    mov eax,[vd_hw]
    imul eax,[vd_t]
    mov [vd_n],eax
    add rsp,8
    ret

%macro vd_tae_stage 3
%assign vd_id %1
%rep 3
    vd_project a,b,vd_id,vd_id+1,%2,%2,18
    vd_transform b,b,%2,0
    vd_project b,c,vd_id+2,vd_id+3,%2,%2,9
    vd_transform c,c,%2,0
    vd_project c,a,vd_id+4,vd_id+5,%2,%2,9,a
    vd_transform a,a,%2,0
%assign vd_id vd_id+6
%endrep
%if %1 = 2000
    vd_project a,b,vd_id,-1,%2,%2,1
    vd_double
    vd_project b,a,vd_id+1,-1,%2,%3,9,0,1
%else
    mov eax,%2
    add eax,eax
    mov [vd_ic],eax
    vd_project a,c,vd_id,-1,%2,[vd_ic],1
    vd_transform c,b,%2,1
    shl dword [vd_n],1
%if %1 = 2128
    ; No temporal operators remain. Discard TAEHV's three leading
    ; frames here, before the full-resolution spatial convolutions.
    mov eax,[vd_hw]
    imul eax,3
    sub [vd_n],eax
    imul eax,%2
    add rax,rax
    add [vd_b],rax
%endif
    vd_double
    vd_project b,a,vd_id+1,-1,%2,%3,9,0,1
%endif
%endmacro

; int wan_gpu_decode(header, tensor_ptrs, device_z, T,H,W, device_rgb)
; RGB is FP32 [4*T-3,3,8*H,8*W], clamped to [0,1].
global wan_gpu_decode:function
wan_gpu_decode:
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
    mov [vd_left],ecx
    mov [vd_h],r8d
    mov [vd_w],r9d
    mov dword [vd_start],0
%ifndef GPU_EXE
    mov qword [vd_slab],0
%endif
    test ecx,ecx
    jle .bad
    test r8d,r8d
    jle .bad
    test r9d,r9d
    jle .bad
    cmp dword [r14+60],1
    jne .bad
    cmp dword [r14+16],16
    jne .bad
    mov eax,[r14+12]
    sub eax,2
    cmp eax,3
    ja .bad
    shr eax,1
    mov [vd_wan],eax
    mov eax,r8d
    imul eax,r9d
    jo .bad
    mov [vd_hw],eax
    imul eax,ecx
    jo .bad
    cmp eax,0x1ffffff
    ja .bad
    mov [vd_count],eax
    mov edx,[r14+20]
    mov [vd_d],edx
    lea eax,[rdx*2]
    mov [vd_d2],eax
    lea eax,[rdx*4]
    mov [vd_d4],eax
    lea eax,[rdx*8]
    mov [vd_d8],eax
    cmp dword [vd_wan],0
    je .tae_size
    test edx,7
    jnz .bad
    cmp edx,16
    jb .bad
    cmp edx,256
    ja .bad
    mov eax,[vd_hw]
    imul rax,rdx
    ; One prefix per buffer, one pair per causal layer. The sum of
    ; layer input sizes in latent pixels is 16 + 788*dim channels.
    imul rbx,rax,4*800
    mov ecx,[vd_left]
    dec ecx
    cmp ecx,4
    jbe .bounded
    mov ecx,4
.bounded:
    shl ecx,2
    test ecx,ecx
    jnz .capacity
    inc ecx
.capacity:
    add ecx,2
    imul rax,rcx
    shl rax,7
    mov [vd_work],rax
    jmp .allocate
.tae_size:
    mov ecx,4
.channels:
    mov eax,[r14+16+rcx*4]
    test eax,7
    jnz .bad
    cmp eax,8
    jb .bad
    cmp eax,512
    ja .bad
    dec ecx
    jnz .channels
    ; Max live elements across TGrow and spatial projections, including
    ; the untrimmed 4*T frames at 4H x 4W and 4*T-3 at 8H x 8W.
    mov eax,[r14+28]
    shl eax,6
    mov edx,[r14+24]
    shl edx,3
    cmp eax,edx
    cmovb eax,edx
    cmp eax,[r14+20]
    cmovb eax,[r14+20]
    mov ecx,[vd_count]
    imul rax,rcx
    ; Only A holds the image-resolution TAEHV activations.
    lea rdx,[rax*2]
    mov [vd_work],rdx
    mov edx,[vd_hw]
    imul edx,3
    shl ecx,2
    sub ecx,edx
    mov edx,[r14+32]
    shl edx,6
    imul rcx,rdx
    cmp rax,rcx
    cmovb rax,rcx
    shl rax,1
    xor ebx,ebx
.allocate:
    cmp rax,0x7fffffff
    ja .bad
    mov [vd_frame],rax
    mov rcx,[vd_work]
    lea rsi,[rax+rcx*2]
    add rsi,rbx
    mov eax,[vd_hw]
    add eax,7
    and eax,-8
    imul rax,rax
    add rax,rax
    mov edx,1<<28
    cmp rax,rdx
    cmovb rax,rdx
    cmp dword [vd_wan],0
    cmove rax,rdx
    add rsi,rax
%ifdef GPU_EXE
    ; Keep the CLI workspace across previews. A null device input
    ; reserves capacity at model load, without evaluating any layer.
    cmp [vd_capacity],rsi
    jae .reserved
    mov [vd_capacity],rsi
    mov rdi,[vd_slab]
    test rdi,rdi
    jz .new
    vd_check wan_gpu_free
    mov rsi,[vd_capacity]
.new:
%endif
    lea rdi,[vd_slab]
    vd_check wan_gpu_alloc
%ifdef GPU_EXE
.reserved:
    cmp qword [vd_z],0
    je .success
%endif
    mov rdi,[vd_slab]
    mov [vd_cache],rdi
    lea rax,[rdi+rbx]
    xor edx,edx
    test rbx,rbx
    jz .buffers
    mov edx,[vd_hw]
    imul edx,[vd_d]
    shl rdx,8
.buffers:
    mov rcx,[vd_frame]
    add rax,rdx
    mov [vd_a],rax
    add rax,rcx
    mov rcx,[vd_work]
    mov [vd_b],rax
    add rax,rcx
    mov [vd_c],rax
    add rax,rcx
    sub rax,rdx
    mov [vd_col],rax
    test rbx,rbx
    jz .chunk
    mov rdx,rbx
    shr rdx,2
    xor esi,esi
    vd_check wan_gpu_memset32
.chunk:
    mov rax,[vd_cache]
    mov [vd_next],rax
    mov eax,[vd_left]
    mov rdx,[vd_z]
    mov [r13],rdx
    mov rdx,[vd_a]
    mov [r13+8],rdx
    mov qword [r13+16],0
    mov qword [r13+24],0
    cmp dword [vd_wan],0
    je .latent
    mov rdx,[r15]
    mov [r13+16],rdx
    mov rdx,[r15+8]
    mov [r13+24],rdx
    mov edx,4
    cmp eax,edx
    cmova eax,edx
    mov edx,1
    cmp dword [vd_start],0
    cmove eax,edx
.latent:
    mov [vd_t],eax
    sub [vd_left],eax
    mov ecx,[vd_hw]
    mov edx,[vd_start]
    imul edx,ecx
    mov [r13+48],edx
    mov edx,[vd_left]
    add edx,[vd_start]
    add edx,eax
    imul edx,ecx
    mov [r13+32],edx
    imul eax,ecx
    mov [vd_n],eax
    mov [r13+40],eax
    lea esi,[rax+15]
    shr esi,4
    vd_launch latent
    cmp dword [vd_wan],0
    je .tae
    vd_project a,b,2,3,16,16,1
    vd_project b,a,4,7,16,[vd_d4],27
    vd_block 0,[vd_d4],[vd_d4]
    call vd_attention
%assign vd_i 1
%rep 4
    vd_block vd_i,[vd_d4],[vd_d4]
%assign vd_i vd_i+1
%endrep
    vd_upsample 3300,[vd_d4],[vd_d8],[vd_d2]
    vd_block 5,[vd_d2],[vd_d4]
    vd_block 6,[vd_d4],[vd_d4]
    vd_block 7,[vd_d4],[vd_d4]
    vd_upsample 3316,[vd_d4],[vd_d8],[vd_d2]
    vd_block 8,[vd_d2],[vd_d2]
    vd_block 9,[vd_d2],[vd_d2]
    vd_block 10,[vd_d2],[vd_d2]
    vd_upsample 3332,[vd_d2],[vd_d4],[vd_d]
    vd_block 11,[vd_d],[vd_d]
    vd_block 12,[vd_d],[vd_d]
    vd_block 13,[vd_d],[vd_d]
    vd_normalize a,b,8,[vd_d],1
    vd_project b,c,9,12,[vd_d],3,27
    cmp dword [vd_left],0
    je .success
    mov eax,[vd_n]
    imul rax,12
    add [vd_dst],rax
    mov eax,[vd_t]
    add [vd_start],eax
    shr dword [vd_h],3
    shr dword [vd_w],3
    shr dword [vd_hw],6
    jmp .chunk
.tae:
    vd_project a,b,0,1,16,[r14+20],9
    vd_transform b,a,[r14+20],0
    vd_tae_stage 2000,[r14+20],[r14+24]
    vd_tae_stage 2064,[r14+24],[r14+28]
    vd_tae_stage 2128,[r14+28],[r14+32]
    vd_transform a,a,[r14+32],0
    vd_project a,b,2,3,[r14+32],3,9
.success:
    xor eax,eax
    jmp vd_exit
.bad:
    mov eax,-1
vd_exit:
    mov rsp,rbp
%ifndef GPU_EXE
    mov ebx,eax
    mov rdi,[vd_slab]
    test rdi,rdi
    jz .out
    call wan_gpu_free
    test ebx,ebx
    cmovz ebx,eax
.out:
    mov eax,ebx
%endif
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
