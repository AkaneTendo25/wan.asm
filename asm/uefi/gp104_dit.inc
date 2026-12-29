; Wan2.1 1.3B. All tensor addresses fit in a zero-extended dword.
; Reserve rounded rows for the final 64x64 GEMM tile.
D_ROW equ 1536*4
D_MAX equ 7808
D_LAT equ 0x20000000
D_VEL equ D_LAT+D_MAX*256
D_PATCH equ D_VEL+D_MAX*256
D_NOISE equ D_PATCH+D_MAX*256
D_GATHER equ D_NOISE+D_MAX*256
D_SCATTER equ D_GATHER+D_MAX*256
D_TRIG equ D_SCATTER+D_MAX*256
D_POLY equ D_TRIG+D_MAX*1024
D_TIME equ D_POLY+256
D_ONES equ D_TIME+4096
D_ZERO equ D_ONES+6*D_ROW
D_EMB equ D_ZERO+D_ROW
D_PROJ equ D_EMB+D_ROW
D_MOD equ D_PROJ+6*D_ROW
D_TEXT equ D_MOD+6*D_ROW
D_CTX equ D_TEXT+512*4096*4
D_KV equ D_CTX+512*D_ROW
D_X equ D_KV+2*30*512*D_ROW
D_N equ D_X+D_MAX*D_ROW
D_Q equ D_N+D_MAX*D_ROW
D_K equ D_Q+D_MAX*D_ROW
D_V equ D_K+D_MAX*D_ROW
D_TMP equ D_V+D_MAX*D_ROW
D_FFN equ D_TMP+D_MAX*D_ROW
D_AQ equ D_FFN+D_MAX*8960*4
D_SA equ D_AQ+D_MAX*8960
D_WEIGHTS equ 0x60000000
%if D_SA+D_MAX*4 > D_WEIGHTS
 %error DiT buffers overlap
%endif
section .bss
d_weights: resd 3000
d_scratch: resq 1
d_pos: resd 3
d_step: resd 1
d_start: resq 1
d_ok: resb 1
d_rows: resd 1
d_first: resd 1
d_time_ptr: resd 1
section .data
d_times: dd __float32__(1000.0),__float32__(937.5),__float32__(833.33331298828125),__float32__(625.0)
d_euler:
    dd __float32__(1.0),__float32__(0.9375),__float32__(0.0625)
    dd __float32__(0.9375),__float32__(0.8333333134651184),__float32__(0.1666666865348816)
    dd __float32__(0.8333333134651184),__float32__(0.625),__float32__(0.375)
    dd __float32__(0.625),0,__float32__(1.0)
d_custom_times: times 4 dd 0
d_custom_euler: times 12 dd 0
section .rodata
d_poly:
    dq 1.00000000000000000e+0,1.00000000000000000e+0,5.00000000000000000e-1,1.66666666666666657e-1,4.16666666666666644e-2,8.33333333333333322e-3,1.38888888888888894e-3,1.98412698412698413e-4,2.48015873015873016e-5,2.75573192239858925e-6,2.75573192239858883e-7,2.50521083854417202e-8,2.08767569878681002e-9,1.60590438368216133e-10
; Binary64 angular frequencies, 10000^(-i/width).
d_freq22:
    dq 1.00000000000000000e+0,6.57933224657567983e-1,4.32876128108305835e-1,2.84803586843580203e-1
    dq 1.87381742286038405e-1,1.23284673944206627e-1,8.11130830789687229e-2,5.33669923120630996e-2
    dq 3.51119173421513067e-2,2.31012970008315915e-2,1.51991108295293394e-2,1.00000000000000002e-2
    dq 6.57933224657568198e-3,4.32876128108305742e-3,2.84803586843580207e-3,1.87381742286038501e-3
    dq 1.23284673944206585e-3,8.11130830789687229e-4,5.33669923120630679e-4,3.51119173421513095e-4
    dq 2.31012970008316051e-4,1.51991108295293308e-4
d_freq21:
    dq 1.00000000000000000e+0,6.44946677103762411e-1,4.15956216307184712e-1,2.68269579527972590e-1
    dq 1.73019573884589439e-1,1.11588399250774864e-1,7.19685673001152076e-2,4.64158883361277946e-2
    dq 2.99357729472049042e-2,1.93069772888325060e-2,1.24519708473503320e-2,8.03085722139151165e-3
    dq 5.17947467923121282e-3,3.34048498351324427e-3,2.15443469003188427e-3,1.38949549437313740e-3
    dq 8.96150501946605012e-4,5.77969288415331340e-4,3.72759372031494166e-4,2.40409918350997185e-4
    dq 1.55051577983262532e-4
d_freq128:
    dq 1.00000000000000000e+0,9.30572040929699029e-1,8.65964323360065347e-1,8.05842187761481865e-1
    dq 7.49894209332455874e-1,6.97830584859866376e-1,6.49381631576211316e-1,6.04296390238132863e-1
    dq 5.62341325190349073e-1,5.23299114681494704e-1,4.86967525165863113e-1,4.53158363760081784e-1
    dq 4.21696503428582226e-1,3.92418975848453588e-1,3.65174127254837722e-1,3.39820832894255964e-1
    dq 3.16227766016837941e-1,2.94272717620928159e-1,2.73841963426436130e-1,2.54829674797934669e-1
    dq 2.37137370566165517e-1,2.20673406908458991e-1,2.05352502645714613e-1,1.91095297497044042e-1
    dq 1.77827941003892293e-1,1.65481709994318132e-1,1.53992652605949187e-1,1.43301257023696282e-1
    dq 1.33352143216332403e-1,1.24093776075171955e-1,1.15478198468945817e-1,1.07460782832131743e-1
    dq 1.00000000000000006e-1,9.30572040929699001e-2,8.65964323360065291e-2,8.05842187761481865e-2
    dq 7.49894209332455791e-2,6.97830584859866349e-2,6.49381631576211316e-2,6.04296390238132849e-2
    dq 5.62341325190349114e-2,5.23299114681494704e-2,4.86967525165863113e-2,4.53158363760081812e-2
    dq 4.21696503428582239e-2,3.92418975848453574e-2,3.65174127254837694e-2,3.39820832894255909e-2
    dq 3.16227766016837913e-2,2.94272717620928173e-2,2.73841963426436144e-2,2.54829674797934641e-2
    dq 2.37137370566165538e-2,2.20673406908458991e-2,2.05352502645714599e-2,1.91095297497044063e-2
    dq 1.77827941003892293e-2,1.65481709994318126e-2,1.53992652605949194e-2,1.43301257023696268e-2
    dq 1.33352143216332406e-2,1.24093776075171955e-2,1.15478198468945813e-2,1.07460782832131743e-2
    dq 1.00000000000000002e-2,9.30572040929699036e-3,8.65964323360065430e-3,8.05842187761481900e-3
    dq 7.49894209332455791e-3,6.97830584859866331e-3,6.49381631576211298e-3,6.04296390238132780e-3
    dq 5.62341325190349097e-3,5.23299114681494669e-3,4.86967525165863096e-3,4.53158363760081812e-3
    dq 4.21696503428582292e-3,3.92418975848453627e-3,3.65174127254837711e-3,3.39820832894255917e-3
    dq 3.16227766016837939e-3,2.94272717620928199e-3,2.73841963426436127e-3,2.54829674797934667e-3
    dq 2.37137370566165538e-3,2.20673406908458974e-3,2.05352502645714599e-3,1.91095297497044059e-3
    dq 1.77827941003892275e-3,1.65481709994318139e-3,1.53992652605949203e-3,1.43301257023696268e-3
    dq 1.33352143216332406e-3,1.24093776075171955e-3,1.15478198468945813e-3,1.07460782832131756e-3
    dq 1.00000000000000002e-3,9.30572040929698928e-4,8.65964323360065387e-4,8.05842187761481791e-4
    dq 7.49894209332455856e-4,6.97830584859866353e-4,6.49381631576211342e-4,6.04296390238132867e-4
    dq 5.62341325190349097e-4,5.23299114681494734e-4,4.86967525165863096e-4,4.53158363760081790e-4
    dq 4.21696503428582237e-4,3.92418975848453594e-4,3.65174127254837700e-4,3.39820832894255961e-4
    dq 3.16227766016837939e-4,2.94272717620928167e-4,2.73841963426436105e-4,2.54829674797934635e-4
    dq 2.37137370566165538e-4,2.20673406908458974e-4,2.05352502645714610e-4,1.91095297497044048e-4
    dq 1.77827941003892270e-4,1.65481709994318149e-4,1.53992652605949192e-4,1.43301257023696274e-4
    dq 1.33352143216332395e-4,1.24093776075171960e-4,1.15478198468945822e-4,1.07460782832131751e-4
section .text
; EAX=F, EDX=H, ECX=W in latent cells. Publish only validated geometry.
d_set_geometry:
    test eax,eax
    jz .bad
    test edx,edx
    jz .bad
    test ecx,ecx
    jz .bad
    mov r8d,edx
    or r8d,ecx
    test r8b,1
    jnz .bad
    mov r8d,edx
    mov r9d,ecx
    imul r8,r9
    cmp r8,D_MAX*4
    ja .bad
    mov r9d,eax
    imul r8,r9
    cmp r8,D_MAX*4
    ja .bad
    mov [gt_f_lat],eax
    mov [gt_h_lat],edx
    mov [gt_w_lat],ecx
    mov [pixels_w],ecx
    shr edx,1
    shr ecx,1
    mov [grid_h],edx
    mov [grid_w],ecx
    mov [volume],r8d
    imul eax,r8d,16
    mov [latent_count],eax
    shr r8d,2
    mov [seq],r8d
    add r8d,63
    shr r8d,6
    mov [d_rows],r8d
    clc
    ret
.bad:
    stc
    ret

; The pinned tensor directory defines the sizes, IDs and panel layouts.
; Expand FP16 directly into KxN, transpose FP32, de-interleave INT8
; into NxK with the original scale vector immediately following it.
d_upload_weights:
    mov rbx,[wbin_ptr]
    add rbx,128
    mov ebp,D_WEIGHTS
    lea r13,[d_weights]
.tensor:
    mov eax,[rbx]
    mov [r13+rax*4],ebp
    mov rsi,[wbin_ptr]
    add rsi,[rbx+8]
    mov ecx,[rbx+16]
    cmp dword [rbx+24],2
    jne .upload
    mov rdi,[d_scratch]
    mov r8d,[rbx+28]
    mov r9d,[rbx+32]
    cmp dword [rbx+4],3
    je .int8
    shl r8d,2
    cmp dword [rbx+4],2
    je .half
    mov edx,r8d
.row:
    mov r10,rdi
    mov ecx,r9d
.fp32:
    lodsd
    mov [r10],eax
    add r10,r8
    loop .fp32
    add rdi,4
    sub edx,4
    jnz .row
    mov ecx,[rbx+16]
    jmp .packed
.half:
    mov edx,r8d
.panel:
    mov r10,rdi
    mov ecx,r9d
.fp16:
    vcvtph2ps ymm0,[rsi]
    vcvtph2ps ymm1,[rsi+16]
    vmovups [r10],ymm0
    vmovups [r10+32],ymm1
    add rsi,32
    add r10,r8
    loop .fp16
    add rdi,64
    sub edx,64
    jnz .panel
    mov ecx,r8d
    imul ecx,r9d
    jmp .packed
.int8:
    mov r10,rsi
    mov ecx,r9d
    shr ecx,2
.word:
    mov eax,[r10]
    stosd
    add r10,64
    loop .word
    add rsi,4
    dec r8d
    test r8d,15
    jnz .int8
    mov rsi,r10
    sub rsi,60
    test r8d,r8d
    jnz .int8
    mov ecx,[rbx+28]
    rep movsd
    mov ecx,[rbx+28]
    lea eax,[r9+4]
    imul ecx,eax
.packed:
    mov rsi,[d_scratch]
.upload:
    mov edi,ebp
    add ebp,ecx
    call gp104_ce_h2d
    add rbx,64
    mov rax,rbx
    sub rax,[wbin_ptr]
    cmp eax,52928
    jb .tensor
    call gp104_sync
    ret

d_tables:
    mov edi,D_TEXT
    mov rsi,[prompt]
    mov ecx,512*4096*4
    call gp104_ce_h2d
    mov edi,D_POLY
    lea rsi,[d_poly]
    mov ecx,14*8
    call gp104_ce_h2d
    mov rdi,[d_scratch]
    mov ecx,9216
    mov eax,__float32__(1.0)
    rep stosd
    xor eax,eax
    mov ecx,D_MAX
    rep stosd
    mov edi,D_ONES
    mov rsi,[d_scratch]
    mov ecx,7*D_ROW
    call gp104_ce_h2d
    mov edi,D_SA
    mov rsi,[d_scratch]
    add rsi,6*D_ROW
    mov ecx,D_MAX*4
    call gp104_ce_h2d
    lea rbx,[d_times]
    cmp byte [auto_mode],0
    jne .times_ready
    lea rbx,[d_custom_times]
.times_ready:
    mov rdi,[d_scratch]
    mov edx,4
.time:
    lea rsi,[d_freq128]
    mov ecx,128
.omega:
    fld dword [rbx]
    fmul qword [rsi]
    fsincos
    fstp dword [rdi]
    fstp dword [rdi+512]
    add rdi,4
    add rsi,8
    loop .omega
    add rdi,512
    add rbx,4
    dec edx
    jnz .time
    mov edi,D_TIME
    mov rsi,[d_scratch]
    mov ecx,4096
    call gp104_ce_h2d
    xor ebx,ebx
    mov rdi,[d_scratch]
    lea rbp,[rdi+D_MAX*1024]
.patch:
    mov eax,ebx
    xor edx,edx
    div dword [grid_w]
    mov [d_pos+8],edx
    xor edx,edx
    div dword [grid_h]
    mov [d_pos+4],edx
    mov [d_pos],eax
    mov eax,ebx
    sub eax,[d_pos+8]
    lea eax,[rax*4]
    mov edx,[d_pos+8]
    lea eax,[rax+rdx*2]
    shl eax,2
    xor ecx,ecx
.channel:
    mov edx,[pixels_w]
    shl edx,2
    mov [rbp+rcx*4+D_MAX*256],eax
    mov [rbp+rcx*4+D_MAX*256+64],eax
    add dword [rbp+rcx*4+D_MAX*256+64],4
    lea rsi,[rbp+rcx*8]
    lea rsi,[rsi+rcx*8]
    mov [rsi],eax
    add eax,4
    mov [rsi+4],eax
    lea eax,[rax+rdx-4]
    mov [rsi+8],eax
    mov [rbp+rcx*4+D_MAX*256+128],eax
    add eax,4
    mov [rsi+12],eax
    mov [rbp+rcx*4+D_MAX*256+192],eax
    sub eax,edx
    sub eax,4
    mov edx,[volume]
    lea eax,[rax+rdx*4]
    inc ecx
    cmp ecx,16
    jb .channel
    add rbp,256
%macro axis 2
    lea rsi,[d_freq%2]
    mov ecx,%2
%%pair:
    fild dword [d_pos+4*%1]
    fmul qword [rsi]
    fstp qword [rdi]
    fld qword [rdi]
    fsincos
    fstp qword [rdi]
    fstp qword [rdi+8]
    add rdi,16
    add rsi,8
    loop %%pair
%endmacro
    axis 0,22
    axis 1,21
    axis 2,21
    inc ebx
    cmp ebx,[seq]
    jb .patch
    mov edi,D_TRIG
    mov rsi,[d_scratch]
    imul ecx,ebx,1024
    call gp104_ce_h2d
    mov edi,D_GATHER
    mov rsi,[d_scratch]
    add rsi,D_MAX*1024
    imul ecx,ebx,256
    call gp104_ce_h2d
    mov edi,D_SCATTER
    mov rsi,[d_scratch]
    add rsi,D_MAX*(1024+256)
    imul ecx,ebx,256
    jmp gp104_ce_h2d

; Kernel metadata comes from the same declarations as the CUDA cubin.
%macro dit_launch 4-28
    %if (%0 - 4) > 24
        %error dit_launch exceeds 24 QMD ABI arguments
    %endif
    mov eax,%2
    mov [cbuf+20],eax
    mov eax,%3
    mov [cbuf+24],eax
    mov dword [cbuf+28],1
    mov eax,%4
    mov [cbuf+8],eax
    mov dword [cbuf+12],1
    mov dword [cbuf+16],1
    %rotate 4
    %assign argno 0
    %rep %0-4
        mov eax,%1
        mov [cbuf+0x140+8*argno],rax
        %rotate 1
        %assign argno argno+1
    %endrep
    mov eax,%1 %+ _sm61-vec_add_sm61
    mov edx,%1 %+ _sm61_regs
    mov ecx,%1 %+ _sm61_shared
    call gp104_launch_qmd
%endmacro
%macro fp_linear 6
    dit_launch ordered_linear,%5/64,%4,64,%1,[r13+%3*4],[r13+%3*4+4],%2,%6,%5
%endmacro
%macro int_linear 3-7 1,1536,1536,0
%if %4
    dit_launch quant_act_s8,[seq],1,256,%1,D_AQ,D_SA,%6
%endif
    mov r8d,[r13+%3*4]
    add r8d,%5*%6
%if %7
    dit_launch gemm_w8a8,%5/64,8,256,D_AQ,[r13+%3*4],D_SA,r8d,[r13+%3*4+4],%2,%6,%5
%else
    dit_launch gemm_w8a8,%5/64,[d_rows],256,D_AQ,[r13+%3*4],D_SA,r8d,[r13+%3*4+4],%2,%6,%5
%endif
%endmacro
%macro rms_kernel 3
    dit_launch ordered_norm,%3,1,32,%1,%1,[r13+4*%2],D_ZERO,1,0
%endmacro
%macro mod_norm 1
    dit_launch ordered_norm,[seq],1,32,D_X,D_N,D_MOD+(%1+1)*D_ROW,D_MOD+%1*D_ROW,0,1
%endmacro
%macro gate_kernel 1
    dit_launch gate_add,6,[seq],256,D_TMP,D_X,%1,D_X
%endmacro
%macro attn_kernel 3
    mov dword [d_first],0
%%tile:
    mov r9d,[seq]
    sub r9d,[d_first]
    mov eax,1024
    cmp r9d,eax
    cmova r9d,eax
    dit_launch ordered_attn,r9d,12,64,D_Q,%1,%2,D_N,[seq],%3,12,[d_first]
    add dword [d_first],1024
    mov eax,[d_first]
    cmp eax,[seq]
    jb %%tile
%endmacro

d_elapsed:
    call ticks
    sub rax,[d_start]
    xor edx,edx
    div qword [tsc_ms]
    call decimal
    jmp newline

gp104_dit_run:
    mov [dispatch_rsp],rsp
    call gp104_therm_guard
    jc gp104_abort_run
    lea rsi,[vec_qmd]
    lea rdi,[qmd]
    mov ecx,768/4
    rep movsd
    mov dword [d_step],0
    call d_upload_weights
    line 'DIT_WEIGHTS_OK'
    call d_tables
    mov edi,D_LAT
    mov rsi,[latent]
    mov ecx,[latent_count]
    shl ecx,2
    call gp104_ce_h2d
    line 'DIT_ORDERED'
    stamp d_start
    lea r13,[d_weights]
    fp_linear D_TEXT,D_TMP,2,512,1536,4096
    dit_launch ordered_act,6,512,256,D_TMP,D_TMP,1,D_POLY
    fp_linear D_TMP,D_CTX,4,512,1536,1536
    dit_launch quant_act_s8,512,1,256,D_CTX,D_AQ,D_SA,1536
    lea r13,[d_weights+4000]
    mov ebp,D_KV
.cache:
    int_linear D_CTX,ebp,15,0,1536,1536,1
    rms_kernel ebp,22,512
    add ebp,512*D_ROW
    int_linear D_CTX,ebp,17,0,1536,1536,1
    add ebp,512*D_ROW
    add r13,64*4
    cmp ebp,D_X
    jb .cache
    call gp104_sync
    say 'DIT_CONTEXT_MS='
    call d_elapsed
    mov dword [d_time_ptr],D_TIME
.step:
    call gp104_therm_guard
    jc gp104_abort_run
    lea r13,[d_weights]
    dit_launch patchify,[seq],1,64,D_LAT,D_PATCH,D_GATHER,0
    fp_linear D_PATCH,D_X,0,[seq],1536,64
    fp_linear [d_time_ptr],D_Q,6,1,1536,256
    dit_launch ordered_act,6,1,256,D_Q,D_Q,0,D_POLY
    fp_linear D_Q,D_EMB,8,1,1536,1536
    dit_launch ordered_act,6,1,256,D_EMB,D_Q,0,D_POLY
    fp_linear D_Q,D_PROJ,10,1,9216,1536
    lea r13,[d_weights+4000]
    mov ebp,D_KV
    xor ebx,ebx
.layer:
    dit_launch gate_add,36,1,256,D_PROJ,[r13],D_ONES,D_MOD
    mod_norm 0
    int_linear D_N,D_Q,1
    int_linear D_N,D_K,3,0
    int_linear D_N,D_V,5,0
    rms_kernel D_Q,9,[seq]
    rms_kernel D_K,10,[seq]
    dit_launch ordered_rope,12,[seq],64,D_Q,D_Q,D_TRIG
    dit_launch ordered_rope,12,[seq],64,D_K,D_K,D_TRIG
    attn_kernel D_K,D_V,[seq]
    int_linear D_N,D_TMP,7
    gate_kernel D_MOD+2*D_ROW
    dit_launch ordered_norm,[seq],1,32,D_X,D_N,[r13+44],[r13+48],0,0
    int_linear D_N,D_Q,13
    rms_kernel D_Q,21,[seq]
    lea r8d,[rbp+512*D_ROW]
    attn_kernel ebp,r8d,512
    int_linear D_N,D_TMP,19
    gate_kernel D_ONES
    mod_norm 3
    int_linear D_N,D_FFN,23,1,8960,1536
    dit_launch ordered_act,35,[seq],256,D_FFN,D_FFN,1,D_POLY
    int_linear D_FFN,D_TMP,25,1,1536,8960
    gate_kernel D_MOD+5*D_ROW
    add r13,64*4
    add ebp,1024*D_ROW
    inc ebx
    cmp ebx,1
    jne .next
    call gp104_sync
    say 'DIT_LAYER1_MS='
    call d_elapsed
%ifdef GP104_CALIBRATE
    line 'DIT_CALIBRATION_ONLY'
    ret
%endif
.next:
    cmp ebx,30
    jb .layer
    lea r13,[d_weights]
    dit_launch gate_add,6,1,256,D_EMB,[r13+48],D_ONES,D_MOD
    mov r8d,[r13+48]
    add r8d,D_ROW
    dit_launch gate_add,6,1,256,D_EMB,r8d,D_ONES,D_MOD+D_ROW
    mod_norm 0
    fp_linear D_N,D_PATCH,13,[seq],64,1536
    dit_launch patchify,[seq],1,64,D_PATCH,D_VEL,D_SCATTER,1
    cmp dword [d_step],3
    je .last
    mov rdi,[d_scratch]
    mov ecx,[latent_count]
    call fill_normal
    mov edi,D_NOISE
    mov rsi,[d_scratch]
    mov ecx,[latent_count]
    shl ecx,2
    call gp104_ce_h2d
.last:
    imul eax,[d_step],12
    lea rbx,[d_euler]
    cmp byte [auto_mode],0
    jne .euler_ready
    lea rbx,[d_custom_euler]
.euler_ready:
    add rbx,rax
    ; Keep x0 for the live preview, and re-noise only the device state.
    cmp byte [auto_mode],0
    jne .update
    dit_launch euler_step,[seq],1,64,D_LAT,D_VEL,D_NOISE,D_PATCH,[rbx],0,__float32__(1.0)
.update:
    dit_launch euler_step,[seq],1,64,D_LAT,D_VEL,D_NOISE,D_LAT,[rbx],[rbx+4],[rbx+8]
    mov rdi,[latent]
    mov esi,D_LAT
    cmp byte [auto_mode],0
    jne .copy
    mov esi,D_PATCH
.copy:
    mov ecx,[latent_count]
    shl ecx,2
    call gp104_ce_d2h
    call gp104_therm_guard
    jc gp104_abort_run
    say 'DIT_STEP_MS='
    call d_elapsed
    cmp byte [auto_mode],0
    jne .advance
    ; GP_PUT uses BAR1. Give BAR2 back to GOP for CPU blits.
    mov eax,[saved_bar2]
    mov [r15+0x1714],eax
    call wait_bars
    jc gp_dispatch_error
    mov edi,[d_step]
    call uefi_step_preview
.advance:
    add dword [d_time_ptr],1024
    inc dword [d_step]
    cmp dword [d_step],4
    jb .step
    call gp104_sync
    call gr_idle
    jc gp_dispatch_error
    say 'DIT_TOTAL_MS='
    call d_elapsed
    mov byte [d_ok],1
    line 'DIT_OK'
    ret
