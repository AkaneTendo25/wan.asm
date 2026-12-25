default rel
section .text
; Identity normalizer, dummy prefix and byte fallback from Wan spiece.model.
; DP entries at UTF-8 boundaries: score, predecessor, piece+1, reserved.
global umt5_tokenize
umt5_tokenize:
 save
 sub rsp,64
 mov [rsp],r8
 mov [rsp+8],r9d
 dec r9d
 cmp r9d,511
 ja .bad
 cmp rcx,0x3ffffff
 ja .bad
 cmp rsi,192
 jb .bad
 mov rax,'WANASM01'
 cmp [rdi],rax
 jne .bad
 cmp dword [rdi+8],1
 jne .bad
 cmp dword [rdi+12],6
 jne .bad
 mov rax,[rdi+136]
 sub rsi,rax
 jc .bad
 cmp rsi,[rdi+144]
 jb .bad
 mov rsi,[rdi+144]
 cmp rsi,1048
 jb .bad
 lea r12,[rdi+rax]
 mov eax,[r12]
 lea r13,[r12+rax*4+1052]
 mov eax,[r12+8]
 cmp eax,[rdi+28]
 ja .bad
 shl rax,4
 lea r14,[r13+rax]
 add rsi,r12
 cmp r14,rsi
 ja .bad
 mov [rsp+56],rsi
 mov rbx,rdx
 mov rbp,rcx
 lea rsi,[rcx+rcx*2+8]
 imul rsi,24
 mov [rsp+16],rsi
 call allocate
 mov r15,rax
 mov rdi,rax
 test rbp,rbp
 jz .ready
 mov al,32
.char:
 cmp al,32
 jne .literal
 mov word [rdi],0x96e2
 mov byte [rdi+2],0x81
 add rdi,3
 jmp .advance
.literal:
 stosb
.advance:
 dec rbp
 js .ready
 mov al,[rbx]
 inc rbx
 jmp .char
.ready:
 mov rax,rdi
 sub rax,r15
 mov [rsp+24],rax
 lea rbp,[rdi+7]
 and rbp,-8
 xor ebx,ebx
.next:
 cmp rbx,[rsp+24]
 jae .back
 mov rax,rbx
 shl rax,4
 vmovss xmm0,[rbp+rax]
 mov r10,rbx
 inc r10
.cont:
 cmp r10,[rsp+24]
 jae .boundary
 mov al,[r15+r10]
 and al,0xc0
 cmp al,0x80
 jne .boundary
 inc r10
 jmp .cont
.boundary:
 mov r11d,2166136261
 mov r8,rbx
 mov dword [rsp+32],0
.extend:
 movzx eax,byte [r15+r8]
 xor r11d,eax
 imul r11d,16777619
 inc r8
 mov r9,r8
 sub r9,rbx
 mov edx,r11d
 mov eax,[r12]
 mov [rsp+36],eax
.probe:
 and edx,[r12]
 mov eax,[r12+rdx*4+1048]
 test eax,eax
 jz .more
 cmp eax,[r12+8]
 ja .invalid
 mov [rsp+40],eax
 dec eax
 shl rax,4
 add rax,r13
 cmp [rax+4],r9d
 jne .collision
 mov edi,[rax]
 add rdi,r14
 lea rcx,[rdi+r9]
 cmp rcx,[rsp+56]
 ja .invalid
 lea rsi,[r15+rbx]
 mov rcx,r9
 repe cmpsb
 je .found
.collision:
 inc edx
 dec dword [rsp+36]
 jns .probe
 jmp .invalid
.found:
 cmp r8,r10
 jne .score
 mov dword [rsp+32],1
.score:
 vaddss xmm1,xmm0,[rax+8]
 mov edx,[rsp+40]
 mov rax,r8
 jmp .update
.more:
 cmp r8,[rsp+24]
 jae .fallback
 cmp r9d,[r12+4]
 jb .extend
.fallback:
 cmp dword [rsp+32],0
 jne .step
 vaddss xmm1,xmm0,[r12+20]
 xor edx,edx
 mov rax,r10
.update:
 shl rax,4
 add rax,rbp
 cmp dword [rax+12],0
 je .take
 vucomiss xmm1,[rax]
 jbe .skip
.take:
 vmovss [rax],xmm1
 mov [rax+4],ebx
 mov [rax+8],edx
 mov dword [rax+12],1
.skip:
 test edx,edx
 jnz .more
.step:
 mov rbx,r10
 jmp .next
.back:
 mov rax,rbx
 shl rax,4
 lea rsi,[rbp+rax+16]
 lea rsi,[rsi+rbx*4]
 mov rdi,rsi
.reverse:
 test ebx,ebx
 jz .emit
 mov eax,ebx
 shl rax,4
 mov ecx,[rbp+rax+4]
 mov edx,[rbp+rax+8]
 sub rsi,4
 dec edx
 js .byte
 mov [rsi],edx
 mov ebx,ecx
 jmp .reverse
.byte:
 dec ebx
 movzx eax,byte [r15+rbx]
 mov eax,[r12+rax*4+24]
 mov [rsi],eax
 cmp ebx,ecx
 je .reverse
 sub rsi,4
 jmp .byte
.emit:
 sub rdi,rsi
 shr edi,2
 mov ecx,[rsp+8]
 dec ecx
 cmp ecx,edi
 cmova ecx,edi
 lea ebx,[rcx+1]
 mov rdi,[rsp]
 rep movsd
 mov eax,[r12+16]
 stosd
 jmp .free
.invalid:
 xor ebx,ebx
.free:
 mov rdi,r15
 mov rsi,[rsp+16]
 call deallocate
 mov eax,ebx
 jmp .end
.bad:
 xor eax,eax
.end:
 add rsp,64
 restore

section .bss
t_ids: resd 512
t_out: resq 1
t_norm: resq 1
t_q: resq 1
t_k: resq 1
t_v: resq 1
t_ctx: resq 1
t_gate: resq 1
t_up: resq 1
t_pos: resq 1
t_len: resd 1
t_ff: resd 1
t_heads: resd 1
section .rodata
; floor(8 + 2 log2(distance/8)), clipped at 15.
t_bucket: db 0,1,2,3,4,5,6,7
 times 4 db 8
 times 4 db 9
 times 7 db 10
 times 9 db 11
 times 14 db 12
 times 18 db 13
 times 27 db 14
 db 15
section .text
; One query head, self-attention with no scaling. rdi=q, rsi=context.
t_attention:
 sub rsp,2056
 mov rax,rdi
 sub rax,[t_q]
 shr eax,8
 xor edx,edx
 div dword [t_heads]
 mov r8d,eax
 mov r9d,edx
 shl edx,8
 mov r10,[t_k]
 add r10,rdx
 mov r11,[t_v]
 add r11,rdx
 imul edx,[dim],4
 xor ecx,ecx
 mov eax,0xff800000
 vmovd xmm6,eax
.score:
 vxorps ymm0,ymm0,ymm0
%assign j 0
%rep 8
 vmovups ymm1,[rdi+j*32]
 vfmadd231ps ymm0,ymm1,[r10+j*32]
%assign j j+1
%endrep
 vextractf128 xmm1,ymm0,1
 vaddps xmm0,xmm0,xmm1
 vhaddps xmm0,xmm0,xmm0
 vhaddps xmm0,xmm0,xmm0
 lea rax,[rel t_bucket]
 mov [rsp+2048],rdx
 mov edx,ecx
 sub edx,r8d
 jns .positive
 neg edx
.positive:
 cmp edx,91
 jbe .clipped
 mov edx,91
.clipped:
 movzx eax,byte [rax+rdx]
 mov rdx,[rsp+2048]
 cmp ecx,r8d
 jbe .left
 add eax,16
.left:
 imul eax,[t_heads]
 add eax,r9d
 mov [rsp+2048],rdi
 mov rdi,[t_pos]
 vaddss xmm0,xmm0,[rdi+rax*4]
 mov rdi,[rsp+2048]
 vmaxss xmm6,xmm6,xmm0
 vmovss [rsp+rcx*4],xmm0
 add r10,rdx
 inc ecx
 cmp ecx,[t_len]
 jb .score
 vbroadcastss xmm6,xmm6
 xor ecx,ecx
.exp:
 vmovups xmm0,[rsp+rcx*4]
 vsubps xmm0,xmm0,xmm6
 vcvtps2pd ymm0,xmm0
 call exp4
 vcvtpd2ps xmm0,ymm0
 vmovups [rsp+rcx*4],xmm0
 add ecx,4
 cmp ecx,[t_len]
 jb .exp
 vxorps xmm1,xmm1,xmm1
%assign j 4
%rep 8
 vxorps ymm%+j,ymm%+j,ymm%+j
%assign j j+1
%endrep
 xor ecx,ecx
.sum:
 vbroadcastss ymm0,[rsp+rcx*4]
 vaddss xmm1,xmm1,xmm0
%assign j 4
%rep 8
 vfmadd231ps ymm%+j,ymm0,[r11+(j-4)*32]
%assign j j+1
%endrep
 add r11,rdx
 inc ecx
 cmp ecx,[t_len]
 jb .sum
 vbroadcastss ymm1,xmm1
%assign j 4
%rep 8
 vdivps ymm0,ymm%+j,ymm1
 vmovups [rsi+(j-4)*32],ymm0
%assign j j+1
%endrep
 add rsp,2056
 ret

; Directory cursor r13, base r12. Validate exact tensor sizes before use.
%macro t_get 2-3 0
 mov eax,%1
 mov ecx,%2
 imul rax,rcx
 mov ecx,%3
%if %3
 mov ecx,[r12+32]
 cmp ecx,2
 je %%fp
 mov edx,18
 cmp ecx,4
 je %%packed
 ; Mixed header 6 allows Q5 (6) and Q6 (7) per tensor.
 mov ecx,[r13+4]
 lea edx,[rcx-6]
 cmp edx,1
 ja .fail
 lea edx,[rdx*4+22]
%%packed:
 mov [q_block_bytes],edx
 shr rax,5
 imul rax,rdx
 jmp %%check
%%fp:
 add rax,rax
%else
 shl rax,2
%endif
%%check:
 cmp [r13+4],ecx
 jne .fail
 cmp [r13+16],rax
 jne .fail
 mov rsi,[r13+8]
 add rax,rsi
 jc .fail
 cmp rax,r15
 ja .fail
 add rsi,r12
 add r13,64
%endmacro
%macro t_rms 1
 t_get [dim],1
 mov rdx,rsi
 mov rdi,[t_out]
 mov rsi,[%1]
 xor ecx,ecx
 mov r8d,[t_len]
 mov r9d,1
 call norm
%endmacro
%macro t_linear 4
 t_get [%3],[%4],1
 mov rdi,[%1]
 mov rdx,[%2]
 mov ecx,[t_len]
 mov r8d,[%3]
 mov r9d,[%4]
 cmp dword [r12+32],2
 je %%fp
 call gemm_q4
 jmp %%done
%%fp:
 call gemm_avx2
%%done:
%endmacro
%macro t_combine 4
 mov rdi,[%1]
 mov rsi,[%2]
 mov ecx,[%3]
 imul ecx,[t_len]
 xor eax,eax
%%loop:
 vmovups ymm0,[rdi+rax*4]
 %4 ymm0,ymm0,[rsi+rax*4]
 vmovups [rdi+rax*4],ymm0
 add eax,8
 cmp eax,ecx
 jb %%loop
%endmacro

global umt5_encode
umt5_encode:
 save
 mov r12,rdi
 mov r15,rsi
 mov [t_out],r8
 lea r8,[t_ids]
 call umt5_tokenize
 test eax,eax
 jz .bad
 mov [t_len],eax
 mov ebx,[r12+16]
 cmp ebx,64
 je .tiny
 cmp ebx,4096
 jne .bad
 cmp dword [r12+20],10240
 jne .bad
 cmp dword [r12+24],24
 jne .bad
 jmp .shape
.tiny:
 cmp dword [r12+20],128
 jne .bad
 cmp dword [r12+24],2
 jne .bad
.shape:
 mov eax,[r12+32]
 cmp eax,2
 je .dtype
 cmp eax,4
 je .dtype
 cmp eax,6
 jne .bad
.dtype:
 mov r14d,[r12+24]
 imul eax,r14d,10
 add eax,3
 cmp eax,[r12+64]
 jne .bad
 shl eax,6
 add eax,128
 cmp rax,r15
 ja .bad
 mov eax,[dim]
 mov [rsp],eax
 mov eax,[used]
 mov [rsp+4],eax
 mov [dim],ebx
 shr ebx,6
 mov [t_heads],ebx
 mov eax,[r12+20]
 mov [t_ff],eax
 lea r13,[r12+192]
 t_get [r12+28],[dim],1
 mov rdi,[t_out]
 lea r8,[t_ids]
 mov r9d,[t_len]
 q_constants
.embed:
 mov eax,[r8]
 cmp eax,[r12+28]
 jae .fail
 mov ecx,[dim]
 imul rax,rcx
 cmp dword [r12+32],2
 jne .packed
 lea rdx,[rsi+rax*2]
.half:
 vcvtph2ps ymm0,[rdx]
 vmovups [rdi],ymm0
 add rdx,16
 add rdi,32
 sub ecx,8
 jnz .half
 jmp .next
.packed:
 shr rax,5
 imul rax,r11
 lea rdx,[rsi+rax]
.block:
 unpack_q rdx
%rep 4
 vpmovsxbd ymm0,xmm4
 vcvtdq2ps ymm0,ymm0
 vmulps ymm0,ymm0,ymm5
 vmovups [rdi],ymm0
 add rdi,32
 vpermq ymm4,ymm4,0x39
%endrep
 add rdx,r11
 sub ecx,32
 jnz .block
.next:
 add r8,4
 dec r9d
 jnz .embed
 buffer t_norm,[dim],[t_len]
 buffer t_q,[dim],[t_len]
 buffer t_k,[dim],[t_len]
 buffer t_v,[dim],[t_len]
 buffer t_ctx,[dim],[t_len]
 buffer t_gate,[t_ff],[t_len]
 buffer t_up,[t_ff],[t_len]
 mov esi,[t_len]
 add esi,3
 imul esi,[t_ff]
 call reserve
 mov [q4_buf],rax
.layer:
 t_rms t_norm
 t_get [t_heads],32
 mov [t_pos],rsi
 t_linear t_norm,t_q,dim,dim
 t_linear t_norm,t_k,dim,dim
 t_linear t_norm,t_v,dim,dim
 lea rax,[t_attention]
 mov rdi,[t_q]
 mov rsi,[t_ctx]
 mov r8d,[t_len]
 imul r8d,[t_heads]
 mov r9d,64
 call dispatch_rows
 t_linear t_ctx,t_norm,dim,dim
 t_combine t_out,t_norm,dim,vaddps
 t_rms t_norm
 t_linear t_norm,t_gate,t_ff,dim
 t_linear t_norm,t_up,t_ff,dim
 mov rdi,[t_gate]
 mov esi,[t_len]
 imul esi,[t_ff]
 mov edx,3
 call activation
 t_combine t_gate,t_up,t_ff,vmulps
 t_linear t_gate,t_norm,dim,t_ff
 t_combine t_out,t_norm,dim,vaddps
 dec r14d
 jnz .layer
 t_rms t_out
 jmp .cleanup
.fail:
 mov dword [t_len],0
.cleanup:
 mov eax,[rsp]
 mov [dim],eax
 mov edi,[rsp+4]
 call release
 mov eax,[t_len]
 restore
.bad:
 xor eax,eax
 restore
