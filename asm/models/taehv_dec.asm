%define WG_FLOATS (32*1024*1024)
%define NH_FLOATS (12*1024*1024)
default rel
section .bss
dec_a: resq 1
dec_b: resq 1
dec_c: resq 1
dec_w: resd 1
nf: resd 4
double_nf: resd 4
section .text
%macro convolution 7
 mov edi,%3
 mov esi,%5
 mov edx,%4
 imul edx,%6*%6
 mov ecx,2
 call nh_tensor
 mov rbx,rax
 xor ecx,ecx
%if %7
 mov edi,%3+1
 mov esi,%5
 xor edx,edx
 call tensor
 mov rcx,rax
%endif
 mov rdi,[%1]
 mov rsi,[%2]
 mov rdx,rbx
 mov eax,[dec_w]
 mov [wv_w],eax
 mov [wv_h],r13d
 mov dword [wv_k],%6
 mov r8d,%4
 mov r9d,%5
 call tae_frames
%endmacro

tae_frames:
 save
 sub rsp,48
 mov [rsp],rdx
 mov [rsp+8],rcx
 mov [rsp+16],r8d
 mov [rsp+20],r9d
 mov rbx,rdi
 mov rbp,rsi
 mov eax,[dec_w]
 imul rax,r13
 imul r8,rax
 imul r9,rax
 cmp dword [nh_down2],0
 je .same_size
 shl r8,2
.same_size:
 mov r12,r8
 mov r13,r9
.loop:
 mov rdi,rbx
 mov rsi,rbp
 mov rdx,[rsp]
 mov rcx,[rsp+8]
 mov r8d,[rsp+16]
 mov r9d,[rsp+20]
 call wv_conv2d_frame
 lea rbx,[rbx+r12*4]
 lea rbp,[rbp+r13*4]
 dec r14d
 jnz .loop
 add rsp,48
 restore

%macro rectify 3
 mov rdi,[%1]
 mov rsi,[%2]
 mov r8d,[dec_w]
 imul r8d,r13d
 imul r8d,r14d
 mov ecx,%3
%ifnidn %1,%2
 lea rax,[nh_resrelu]
%else
 lea rax,[nh_relu]
%endif
 call nh_run
%endmacro

%macro stage 5
 ; base id, channels, next channels, stride, double channels
%assign slot %1
%rep 3
 ; Materialize [current,previous] from untouched block input.
 mov rdi,[dec_a]
 mov rsi,[dec_b]
 mov r8d,r13d
 imul r8d,[dec_w]
 mov [nh_hw],r8d
 imul r8d,r14d
 mov ecx,%2
 lea rax,[nh_pair]
 call nh_run
 convolution dec_b,dec_c,slot,%5,%2,3,1
 rectify dec_c,dec_c,%2
 convolution dec_c,dec_b,slot+2,%2,%2,3,1
 rectify dec_b,dec_b,%2
 convolution dec_b,dec_c,slot+4,%2,%2,3,1
 rectify dec_c,dec_a,%2
%assign slot slot+6
%endrep
 ; Pointwise TGrow commutes with nearest replication. Project and
 ; split at the original resolution to avoid four identical GEMMs.
%if %4 = 1
 convolution dec_a,dec_c,slot,%2,%2,1,0
%else
 convolution dec_a,dec_c,slot,%2,%5,1,0
 mov rdi,[dec_c]
 mov rsi,[dec_a]
 mov r8d,[dec_w]
 imul r8d,r13d
 mov [nh_hw],r8d
 imul r8d,r14d
 mov edx,2
 mov ecx,%2
 lea rax,[nh_split]
 call nh_run
 add r14d,r14d
%endif
%if %4 = 1
 mov rdi,[dec_c]
%else
 mov rdi,[dec_a]
%endif
 mov rsi,[dec_b]
 mov edx,[dec_w]
 mov ecx,%2
 mov r8d,r13d
 imul r8d,r14d
 call nh_nearest
 add r13d,r13d
 shl dword [dec_w],1
 convolution dec_b,dec_a,slot+1,%2,%3,3,0
%endmacro


global decode,decode_rect
decode:
 mov r9d,ecx
 mov r10d,3
 jmp decode_impl
; mapping, bytes, CTHW, H, output, W, F
decode_rect:
 mov r10d,[rsp+8]
decode_impl:
 cmp rsi,128
 jb fatal
 mov eax,[rdi+12]
 and eax,-2
 cmp eax,4
 je wan_vae_decode_impl
 save
 mov r15,rdi
 mov rbx,rdx
 mov r13d,ecx
 mov rbp,r8
 mov [dec_w],r9d
 mov r14d,r10d
 mov rax,rdi
 mov rdx,rsi
 mov edi,2
 call validate
 mov eax,[used]
 mov [rsp],eax
 mov r12d,[dec_w]
 test r12d,1
 jnz fatal
 test r13d,1
 jnz fatal
 imul r12,r13
 test r12,r12
 jz fatal
 cmp r12,0x1ffffff
 ja fatal
 mov rax,r12
 imul rax,r14
 test rax,rax
 jz fatal
 cmp rax,0x3ffffff
 ja fatal
 ; Maximum per buffer in units of latent pixels including time.
 lea rdi,[nf]
 lea rsi,[double_nf]
 mov edx,16
 xor ecx,ecx
 lea r8,[r15+20]
 lea r9,[multipliers]
.max:
 mov eax,[r8+rcx*4]
 mov [rdi+rcx*4],eax
 lea r10d,[rax*2]
 mov [rsi+rcx*4],r10d
 imul eax,[r9+rcx*4]
 cmp edx,eax
 cmovb edx,eax
 inc ecx
 cmp ecx,4
 jb .max
 cmp edx,768
 mov eax,768
 cmovb edx,eax
 imul rdx,r12
 imul rdx,r14
 jo fatal
 mov [dec_size],rdx
 mov rsi,[dec_size]
 call reserve
 mov [dec_a],rax
 mov rsi,[dec_size]
 call reserve
 mov [dec_b],rax
 mov rsi,[dec_size]
 call reserve
 mov [dec_c],rax
 mov esi,[nf]
%assign i 1
%rep 3
 cmp esi,[nf+i*4]
 cmovb esi,[nf+i*4]
%assign i i+1
%endrep
 imul esi,esi
 shl esi,1
 call wg_reserve
 mov esi,WG_FLOATS
 call reserve
 mov [wv_scratch],rax
 mov rdi,[dec_a]
 mov r8,r12
 imul r8,r14
 mov rdx,r8
.pixel:
 mov rsi,rbx
 mov ecx,16
.channel:
 mov eax,[rsi]
 mov [rdi],eax
 add rdi,4
 lea rsi,[rsi+r8*4]
 dec ecx
 jnz .channel
 add rbx,4
 dec rdx
 jnz .pixel
 mov rdi,[dec_a]
 imul esi,r12d,16
 imul esi,r14d
 mov edx,4
 call activation
 convolution dec_a,dec_b,0,16,[nf],3,1
 mov rsi,[dec_b]
 mov rdi,[dec_a]
 mov ecx,[nf]
 imul rcx,r12
 imul rcx,r14
 rep movsd
 rectify dec_a,dec_a,[nf]
 stage 2000,[nf],[nf+4],1,[double_nf]
 stage 2064,[nf+4],[nf+8],2,[double_nf+4]
 stage 2128,[nf+8],[nf+12],2,[double_nf+8]
 rectify dec_a,dec_a,[nf+12]
 convolution dec_a,dec_b,2,[nf+12],3,3,1
 mov rbx,[dec_b]
 imul r12,64
 imul rax,r12,36
 add rbx,rax
 sub r14,3
.frame:
 mov rdi,rbx
 mov rsi,rbp
 xor edx,edx
 mov ecx,3
 mov r8d,r12d
 lea rax,[nh_rgb]
 call nh_run
 imul rax,r12,12
 add rbx,rax
 add rbp,rax
 dec r14d
 jnz .frame
 mov edi,[rsp]
 call release
 restore

section .rodata
multipliers: dd 4,32,256,256
section .bss
dec_size: resq 1
