default rel
section .rodata
eps: dd 0.000001
unit: dd 1.0

section .bss
alignb 8
row_task: resq 1
row_args: resq 4
row_count: resd 1
row_width: resd 1
rope_buf: resq 1
rope_bytes: resq 1
rope_shape: resd 4
rope_space: resd 1
rope_time: resd 1
section .text

; Common row dispatcher. Each ticket owns eight complete rows.
dispatch_rows:
 mov [row_task],rax
 mov [row_args],rdi
 mov [row_args+8],rsi
 mov [row_args+16],rdx
 mov [row_args+24],rcx
 mov [row_count],r8d
 mov [row_width],r9d
 sub rsp,8
 call run_jobs
 mov qword [row_task],0
 add rsp,8
 ret

row_worker:
 save
.next:
 mov ebx,8
 lock xadd [ticket],ebx
 cmp ebx,[row_count]
 jae .done
 lea ebp,[rbx+8]
.row:
 mov eax,[row_width]
 imul rax,rbx
 mov rdi,[row_args]
 mov rsi,[row_args+8]
 lea rdi,[rdi+rax*4]
 lea rsi,[rsi+rax*4]
 mov rdx,[row_args+16]
 mov rcx,[row_args+24]
 call [row_task]
 inc ebx
 cmp ebx,[row_count]
 jae .done
 cmp ebx,ebp
 jb .row
 jmp .next
.done:
 restore

; rdi=output, rdx=bias, r8d=rows, r9d=width
add_bias:
 lea rax,[rel bias_row]
 jmp dispatch_rows
bias_row:
 xor eax,eax
.loop:
 vmovups ymm0,[rdx+rax*4]
 vaddps ymm0,ymm0,[rdi+rax*4]
 vmovups [rdi+rax*4],ymm0
 add eax,8
 cmp eax,[row_width]
 jb .loop
 ret

global norm
norm:
 lea rax,[rel norm_row]
 mov [norm_rms],r9d
 mov r9d,[dim]
 jmp dispatch_rows
section .bss
norm_rms: resd 1
section .text
norm_row:
 ; Preserve serial reduction order before dynamic INT8 rounding.
 mov r9d,[norm_rms]
 mov r10d,[dim]
 vcvtsi2ss xmm5,xmm5,r10d
.row:
 vxorps xmm0,xmm0,xmm0
 test r9d,r9d
 jnz .squares
 xor eax,eax
.mean:
 vaddss xmm0,xmm0,[rdi+rax*4]
 inc eax
 cmp eax,r10d
 jb .mean
 vdivss xmm0,xmm0,xmm5
.squares:
 vxorps xmm1,xmm1,xmm1
 xor eax,eax
.var:
 vmovss xmm2,[rdi+rax*4]
 vsubss xmm2,xmm2,xmm0
 vfmadd231ss xmm1,xmm2,xmm2
 inc eax
 cmp eax,r10d
 jb .var
 vdivss xmm1,xmm1,xmm5
 vaddss xmm1,xmm1,[eps]
 vsqrtss xmm1,xmm1,xmm1
 vbroadcastss ymm0,xmm0
 vbroadcastss ymm1,xmm1
 xor eax,eax
.apply:
 vmovups ymm2,[rdi+rax*4]
 vsubps ymm2,ymm2,ymm0
 vdivps ymm2,ymm2,ymm1
 test rdx,rdx
 jz .store
 vmulps ymm2,ymm2,[rdx+rax*4]
 test rcx,rcx
 jz .store
 vaddps ymm2,ymm2,[rcx+rax*4]
.store:
 vmovups [rsi+rax*4],ymm2
 add eax,8
 cmp eax,r10d
 jb .apply
 ret

; patch(src,dst,inverse)
global patch
patch:
 xor ecx,ecx
.loop:
 mov r11d,edx
 mov eax,ecx
 shr eax,6
 xor edx,edx
 div dword [grid_w]
 mov r8d,edx
 xor edx,edx
 div dword [grid_h]
 imul eax,[height]
 lea eax,[rax+rdx*2]
 imul eax,[pixels_w]
 lea eax,[rax+r8*2]
 mov edx,r11d
 mov r8d,ecx
 and r8d,63
 test edx,edx
 jnz .inverse
 mov r9d,r8d
 shr r9d,2
 and r8d,3
 jmp .index
.inverse:
 mov r9d,r8d
 and r9d,15
 shr r8d,4
.index:
 imul r9d,[volume]
 add eax,r9d
 bt r8d,1
 jnc .x
 add eax,[pixels_w]
.x:
 and r8d,1
 add eax,r8d
 test edx,edx
 jnz .scatter
 mov r8d,[rdi+rax*4]
 mov [rsi+rcx*4],r8d
 jmp .next
.scatter:
 mov r8d,[rdi+rcx*4]
 mov [rsi+rax*4],r8d
.next:
 inc ecx
 cmp ecx,[latent_count]
 jb .loop
 ret

; rope(x,head_dim)
global rope
rope:
 save
 mov r12,rdi
 mov r13d,esi
 mov eax,[frames]
 mov ecx,[grid_h]
 mov edx,[grid_w]
 cmp esi,[rope_shape]
 jne .build
 cmp eax,[rope_shape+4]
 jne .build
 cmp ecx,[rope_shape+8]
 jne .build
 cmp edx,[rope_shape+12]
 je .ready
.build:
 mov [rope_shape],esi
 mov [rope_shape+4],eax
 mov [rope_shape+8],ecx
 mov [rope_shape+12],edx
 mov r8d,10
 cmp esi,64
 je .tiny
 mov r8d,21
.tiny:
 mov [rope_space],r8d
 shr esi,1
 sub esi,r8d
 sub esi,r8d
 mov [rope_time],esi
 imul eax,esi
 add ecx,edx
 imul ecx,r8d
 add eax,ecx
 shl rax,4
 mov r14,rax
 cmp rax,[rope_bytes]
 jbe .fill
 mov rsi,[rope_bytes]
 test rsi,rsi
 jz .alloc
 mov rdi,[rope_buf]
 call deallocate
.alloc:
 mov rsi,r14
 call allocate
 mov [rope_buf],rax
 mov [rope_bytes],r14
.fill:
 mov rdi,[rope_buf]
 mov ecx,[frames]
 mov r8d,[rope_time]
 call rope_axis
 mov ecx,[grid_h]
 mov r8d,[rope_space]
 call rope_axis
 mov ecx,[grid_w]
 call rope_axis
.ready:
 mov rdi,r12
 mov r9d,r13d
 imul r9d,[heads]
 mov r8d,[seq]
 lea rax,[rel rope_row]
 call dispatch_rows
 restore

rope_axis:
 xor edx,edx
.coord:
 xor r10d,r10d
.pair:
 angle edx,r10d,r8d
 fstp qword [rdi]
 fstp qword [rdi+8]
 add rdi,16
 inc r10d
 cmp r10d,r8d
 jb .pair
 inc edx
 cmp edx,ecx
 jb .coord
 ret

rope_row:
 mov eax,ebx
 xor edx,edx
 div dword [grid_w]
 mov r11d,edx
 xor edx,edx
 div dword [grid_h]
 mov r8d,[rope_space]
 mov r9d,[rope_time]
 imul eax,r9d
 mov esi,[frames]
 imul esi,r9d
 add r11d,[grid_h]
 imul r11d,r8d
 imul edx,r8d
 add edx,esi
 add r11d,esi
 shl eax,4
 shl edx,4
 shl r11d,4
 mov rsi,[rope_buf]
 add rax,rsi
 add rdx,rsi
 add r11,rsi
 mov ecx,[heads]
.head:
%macro rotate_axis 2
 mov rsi,%1
 mov r10d,%2
%%pair:
 vmovsd xmm0,[rsi]
 vmovsd xmm1,[rsi+8]
 vcvtss2sd xmm2,xmm2,[rdi]
 vcvtss2sd xmm3,xmm3,[rdi+4]
 vmulsd xmm4,xmm0,xmm2
 vfnmadd231sd xmm4,xmm1,xmm3
 vmulsd xmm3,xmm0,xmm3
 vfmadd231sd xmm3,xmm1,xmm2
 vcvtsd2ss xmm4,xmm4,xmm4
 vcvtsd2ss xmm3,xmm3,xmm3
 vmovss [rdi],xmm4
 vmovss [rdi+4],xmm3
 add rdi,8
 add rsi,16
 dec r10d
 jnz %%pair
%endmacro
 rotate_axis rax,r9d
 rotate_axis rdx,r8d
 rotate_axis r11,r8d
 dec ecx
 jnz .head
 ret

global combine
combine:
 mov r8d,[seq]
 mov r9d,[dim]
 lea rax,[rel combine_row]
 jmp dispatch_rows
combine_row:
 mov r9d,[dim]
 lea r10,[rdx+r9*4]
 xor eax,eax
.loop:

 vmovups ymm0,[rsi+rax*4]
 test ecx,ecx
 jnz .res
 vbroadcastss ymm1,[unit]
 vaddps ymm1,ymm1,[r10+rax*4]
 vfmadd213ps ymm0,ymm1,[rdx+rax*4]
 jmp .store
.res:
 test rdx,rdx
 jz .plain
 vmulps ymm0,ymm0,[rdx+rax*4]
.plain:
 vaddps ymm0,ymm0,[rdi+rax*4]
.store:
 vmovups [rdi+rax*4],ymm0
 add eax,8
 cmp eax,r9d
 jb .loop
 ret
