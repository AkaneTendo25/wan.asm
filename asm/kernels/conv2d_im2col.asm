default rel
section .text
; conv(input,output,packed,bias,side,params)
; params = cin,cout,frames,kernel. Planar TCHW. Only the producer lowers
; rows, workers consume its immutable stack tile until the GEMM barrier.
global conv
conv:
 mov r10d,r8d
conv_rect:
 save
 mov rbp,rsp
 sub rsp,96
 mov [rbp-76],r10d
 mov [rbp-8],rdi
 mov [rbp-16],rsi
 mov [rbp-24],rdx
 mov [rbp-32],rcx
 mov [rbp-40],r8
 mov eax,[r9]
 mov [rbp-48],rax
 mov edx,[r9+4]
 mov [rbp-56],rdx
 mov ecx,[r9+8]
 mov [rbp-64],ecx
 mov ecx,[r9+12]
 mov [rbp-68],ecx
 imul eax,ecx
 imul eax,ecx
 mov [rbp-72],eax
 ; Pick a multiple of the GEMM row tile. Bound producer scratch to
 ; 2 MiB or one 48-pixel tile (under 4 MiB at the channel limit).
 test r8d,r8d
 jz fatal
 test r10d,r10d
 jz fatal
 cmp dword [rbp-64],0
 je fatal
 cmp ecx,1
 je .valid
 cmp ecx,3
 jne fatal
.valid:
 cmp dword [rbp-48],0
 je fatal
 cmp dword [rbp-48],2048
 ja fatal
 test edx,edx
 jz fatal
 cmp edx,2048
 ja fatal
 lea ecx,[rax+rdx]
 mov eax,2097152/(48*4)
 xor edx,edx
 div ecx
 mov edx,1
 test eax,eax
 cmovz eax,edx
 mov edx,32
 cmp eax,edx
 cmova eax,edx
 imul eax,48
 mov [rbp-80],eax
 imul rax,rcx
 shl rax,2
 sub rsp,rax
 mov r15d,r8d
 imul r15d,r10d
 jo fatal
.frame:
 xor r12d,r12d
.tile:
 mov rdi,rsp
 mov r13d,[rbp-80]
 add r13d,r12d
 cmp r13d,r15d
 cmova r13d,r15d
 mov ebx,r12d
.pixel:
 mov eax,ebx
 xor edx,edx
 div dword [rbp-40]
 mov rsi,[rbp-8]
 mov r14d,[rbp-48]
.channel:
 cmp dword [rbp-68],1
 jne .nine
 mov ecx,[rsi+rbx*4]
 mov [rdi],ecx
 add rdi,4
 jmp .advance
.nine:
 lea r8d,[rax-1]
.y:
 lea r9d,[rdx-1]
.x:
 xor ecx,ecx
 cmp r8d,[rbp-76]
 jae .pad
 cmp r9d,[rbp-40]
 jae .pad
 mov ecx,r8d
 imul ecx,[rbp-40]
 add ecx,r9d
 mov ecx,[rsi+rcx*4]
.pad:
 mov [rdi],ecx
 add rdi,4
 inc r9d
 mov ecx,r9d
 sub ecx,edx
 cmp ecx,2
 jl .x
 inc r8d
 mov ecx,r8d
 sub ecx,eax
 cmp ecx,2
 jl .y
.advance:
 lea rsi,[rsi+r15*4]
 dec r14d
 jnz .channel
 inc ebx
 cmp ebx,r13d
 jb .pixel
 mov r14,rdi
 mov rdx,rdi
 mov rdi,rsp
 mov rsi,[rbp-24]
 mov ecx,r13d
 sub ecx,r12d
 mov r8d,[rbp-56]
 mov r9d,[rbp-72]
 call gemm_avx2
 mov rsi,[rbp-32]
.out:
 mov rdi,[rbp-16]
 lea rdi,[rdi+r12*4]
 xor eax,eax
.c:
 vmovss xmm0,[r14]
 test rsi,rsi
 jz .store
 vaddss xmm0,xmm0,[rsi+rax*4]
.store:
 vmovss [rdi],xmm0
 add r14,4
 lea rdi,[rdi+r15*4]
 inc eax
 cmp eax,[rbp-56]
 jb .c
 inc r12d
 cmp r12d,r13d
 jb .out
 cmp r12d,r15d
 jb .tile
 mov eax,[rbp-48]
 imul rax,r15
 shl rax,2
 add [rbp-8],rax
 mov [rbp-16],rdi
 mov eax,r15d
 dec eax
 shl rax,2
 sub [rbp-16],rax
 dec dword [rbp-64]
 jnz .frame
 mov rsp,rbp
 restore

; nearest(input,output,side,planes)
nearest:
 imul r8,rcx
.row:
 xor eax,eax
.col:
 mov ecx,[rdi+rax*4]
 mov [rsi+rax*8],ecx
 mov [rsi+rax*8+4],ecx
 lea r9,[rsi+rdx*8]
 mov [r9+rax*8],ecx
 mov [r9+rax*8+4],ecx
 inc eax
 cmp eax,edx
 jb .col
 lea rdi,[rdi+rdx*4]
 lea rsi,[r9+rdx*8]
 dec r8
 jnz .row
 ret
