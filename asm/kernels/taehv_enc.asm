; Wan 2.1 TAEHV. Internal SysV ABI on both ELF and EFI, single producer
; like the decoder. Uses the caller's existing worker pool (serial by default).
; No allocation or file I/O. All activation and filter storage is caller-owned.
default rel
section .rodata
; Flattened K in WBIN order, zero denotes an FP32 bias.
enc_depths: dw 27,0
%macro enc_stage_depths 1
 dw %1,576
 times 3 dw 1152,0,576,0,576,0
%endmacro
 enc_stage_depths 128
 enc_stage_depths 128
 enc_stage_depths 64
 dw 576,0
section .bss
enc_t: resd 1
enc_hw: resd 1
section .text
global taehv_enc_scratch,taehv_enc

; size_t taehv_enc_scratch(unsigned H, unsigned W, unsigned T)
; H,W must be multiples of 8. Returns zero for invalid geometry.
; Internally also returns H*W in r8 and S (1 if T=1 else 2*ceil(T/4)) in r9.
; A: T frames, B: 2*S interleaved frames, C: S pooled frames (64 floats/pixel).
; Subsequent stages reuse these buffers at 1/4 or less of the original area.
taehv_enc_scratch:
 xor eax,eax
 test edi,edi
 jle .bad
 test esi,esi
 jle .bad
 test edx,edx
 jle .bad
 mov ecx,edi
 or ecx,esi
 test cl,7
 jnz .bad
 mov r8d,edi
 mov ecx,esi
 imul r8,rcx
 mov r9d,edx
 add r9,3
 shr r9,2
 add r9,r9
 cmp edx,1
 jne .size
 mov r9d,1
.size:
 mov ecx,edx
 lea rdx,[r9+r9*2]
 add rdx,rcx
 imul rdx,r8
 jo .bad
 cmp rdx,0x7fffffff
 ja .bad
 shl rdx,8
 lea rax,[rdx+WG_FLOATS*4+36*128*64*4]
.bad:
 ret

; Consume the next packed weight and optional bias. r13d=H, r14d=frames.
%macro enc_conv 6
 mov rdi,[%1]
 mov rsi,[%2]
 mov rdx,[r15+8]
 add rdx,rbp
 add r15,64
 xor ecx,ecx
%if %6
 mov rcx,[r15+8]
 add rcx,rbp
 add r15,64
%endif
 mov eax,[dec_w]
 mov [wv_w],eax
 mov [wv_h],r13d
 mov dword [wv_k],%5
 mov r8d,%3
 mov r9d,%4
 call tae_frames
%endmacro

; int taehv_enc(wbin, rgb, latent, scratch, H, W, T)
; Caller supplies a complete 2949824-byte kind-8 WBIN, contiguous FP32
; RGB [T,H,W,3] in [0,1], latent [16,ceil(T/4),H/8,W/8] (WANDAT order
; before conversion to half), and taehv_enc_scratch(H,W,T) bytes.
; Returns 0 on success, -1 for invalid dimensions or incompatible table.
taehv_enc:
 save
 mov rbp,rdi
 mov rbx,rsi
 mov r12,rdx
 mov r13d,r8d
 mov [dec_w],r9d
 mov r14d,[rsp+64]
 mov [rsp],rcx
 mov edi,r8d
 mov esi,r9d
 mov edx,r14d
 call taehv_enc_scratch
 test rax,rax
 jz .bad
 mov rax,'WANASM01'
 cmp [rbp],rax
 jne .bad
 cmp dword [rbp+8],1
 jne .bad
 cmp dword [rbp+12],8
 jne .bad
 cmp dword [rbp+60],1
 jne .bad
 cmp dword [rbp+64],64
 jne .bad
 lea r15,[rbp+128]
 lea rdi,[enc_depths]
 mov rsi,r15
 xor ecx,ecx
 mov edx,128+64*64
.table:
 cmp [rsi],ecx
 jne .bad
 cmp [rsi+8],rdx
 jne .bad
 mov eax,64
 cmp ecx,62
 jb .channels
 mov eax,16
.channels:
 cmp [rsi+28],eax
 jne .bad
 movzx r10d,word [rdi+rcx*2]
 test r10d,r10d
 jz .bias
 cmp dword [rsi+4],2
 jne .bad
 cmp dword [rsi+24],2
 jne .bad
 cmp [rsi+32],r10d
 jne .bad
 inc r10d
 and r10d,-2
 imul eax,r10d
 add eax,eax
 jmp .bytes
.bias:
 cmp dword [rsi+4],0
 jne .bad
 cmp dword [rsi+24],1
 jne .bad
 shl eax,2
.bytes:
 cmp [rsi+16],rax
 jne .bad
 add rdx,rax
 add rsi,64
 inc ecx
 cmp ecx,64
 jb .table

 mov rax,[rsp]
 mov [wv_scratch],rax
 add rax,WG_FLOATS*4
 mov [wg_weights],rax
 add rax,36*128*64*4
 mov [dec_a],rax
 imul r8,r8,256
 mov rdx,r8
 imul rdx,r14
 add rax,rdx
 mov [dec_b],rax
 imul r8,r9
 lea rax,[rax+r8*2]
 mov [dec_c],rax
 mov qword [wg_cached],0
 mov dword [nh_type],2
 mov [rsp],rbx                  ; first convolution reads the caller's RGB
 enc_conv rsp,dec_a,3,64,3,1
 rectify dec_a,dec_a,64

 mov ebx,3
.stage:
 cmp ebx,1
 je .single
 ; Pool adjacent frames in chronological order, repeating the last input
 ; through the next multiple of four. Only compute identical pairs once.
 mov [enc_t],r14d
 inc r14d
 shr r14d,1
 cmp ebx,3
 jne .pairs
 cmp dword [enc_t],1
 je .pairs
 inc r14d
 and r14d,-2
.pairs:
 mov r8d,[dec_w]
 imul r8d,r13d
 mov [enc_hw],r8d
 imul r8d,r14d
 mov rdi,[dec_a]
 mov rsi,[dec_b]
 mov ecx,64
 lea rax,[enc_interleave]
 call nh_run
 enc_conv dec_b,dec_c,128,64,1,0
 jmp .spatial
.single:
 enc_conv dec_a,dec_c,64,64,1,0
.spatial:
 shr r13d,1
 shr dword [dec_w],1
 mov dword [nh_down2],1
 enc_conv dec_c,dec_a,64,64,3,0
 mov dword [nh_down2],0
 cmp ebx,3
 jne .blocks
 cmp r14d,1
 jne .blocks
 ; At T=1 the two identical spatial results must still enter MemBlock
 ; separately: the first has zero history, the second has real history.
 mov rdi,[dec_a]
 mov ecx,[dec_w]
 imul ecx,r13d
 mov r8d,ecx
 shl rcx,8
 lea rsi,[rdi+rcx]
 mov ecx,64
 lea rax,[nh_copy_vectors]
 call nh_run
 inc r14d
.blocks:
 mov dword [rsp],3
.block:
 mov rdi,[dec_a]
 mov rsi,[dec_b]
 mov r8d,[dec_w]
 imul r8d,r13d
 mov [nh_hw],r8d
 imul r8d,r14d
 mov ecx,64
 lea rax,[nh_pair]
 call nh_run
 enc_conv dec_b,dec_c,128,64,3,1
 rectify dec_c,dec_c,64
 enc_conv dec_c,dec_b,64,64,3,1
 rectify dec_b,dec_b,64
 enc_conv dec_b,dec_c,64,64,3,1
 rectify dec_c,dec_a,64
 dec dword [rsp]
 jnz .block
 dec ebx
 jnz .stage
 enc_conv dec_a,dec_b,64,16,3,1
 mov rsi,[dec_b]
 imul r13d,[dec_w]
 imul r13d,r14d
 mov ecx,16
.channel:
 mov rdi,rsi
 mov edx,r13d
.pixel:
 mov eax,[rdi]
 mov [r12],eax
 add r12,4
 add rdi,64
 dec edx
 jnz .pixel
 add rsi,4
 dec ecx
 jnz .channel
 mov qword [wg_cached],0
 xor eax,eax
 restore
.bad:
 mov eax,-1
 restore

; nh_worker ticket over pooled pixels. Clamp both source frame indices.
enc_interleave:
 mov rdi,[nh_out]
 mov rax,r12
 shl rax,9
 add rdi,rax
 mov r8d,[enc_t]
 dec r8d
.pixel:
 mov eax,r12d
 xor edx,edx
 div dword [enc_hw]
 add eax,eax
 mov ecx,2
.frame:
 mov esi,eax
 cmp esi,r8d
 cmova esi,r8d
 imul esi,[enc_hw]
 add esi,edx
 shl rsi,8
 add rsi,[nh_in]
%assign i 0
%rep 8
 vmovups ymm0,[rsi+i*32]
 vmovups [rdi+i*32],ymm0
%assign i i+1
%endrep
 add rdi,256
 inc eax
 dec ecx
 jnz .frame
 inc r12d
 cmp r12d,r13d
 jb .pixel
 jmp nh_worker.next
