default rel
section .text
%ifndef UEFI
%ifndef WIN64
; Anonymous mappings are page aligned. rsi = bytes.
allocate:
 xor edi,edi
 mov edx,3
 mov r10d,34
 mov r8,-1
 xor r9d,r9d
 sys 9
 ret
deallocate:
 sys 11
 ret
%endif
%endif
; arena base in rdi, end in rsi, requested bytes rdx
arena_take:
 lea rax,[rdi+63]
 and rax,-64
 cmp rax,rdi
 jb fatal
 mov rdi,rax
 add rdi,rdx
 jc fatal
 cmp rdi,rsi
 ja fatal
 ret

section .data
; Shared library defaults preserve the original kernel ABI.
dim: dd 128
hidden: dd 256
heads: dd 2
layers: dd 2
freq: dd 64
textdim: dd 64
length: dd 16
hd: dd 64
frames: dd 3
height: dd 8
pixels_w: dd 8
grid_h: dd 4
grid_w: dd 4
seq: dd 48
volume: dd 192
elements: dd 6144
section .bss
regions: resq 64
used: resd 1
last_dtype: resd 1
section .text
; Stack of page-aligned mappings. Input is a count of floats.
reserve:
 push rbx
 mov ebx,[used]
 cmp ebx,32
 jae fatal
 imul rsi,4
 jo fatal
 call allocate
 lea rcx,[regions]
 shl ebx,4
 mov [rcx+rbx],rax
 mov [rcx+rbx+8],rsi
 inc dword [used]
 pop rbx
 ret

; Release down to the checkpoint in edi.
release:
 sub rsp,8
 mov r8d,edi
 lea r9,[regions]
.loop:
 cmp [used],r8d
 je .done
 dec dword [used]
 mov ecx,[used]
 shl ecx,4
 mov rdi,[r9+rcx]
 mov rsi,[r9+rcx+8]
 call deallocate
 jmp .loop
.done:
 add rsp,8
 ret

%macro buffer 2-3 1
 mov esi,%2
 mov eax,%3
 imul rsi,rax
 jo fatal
 call reserve
 mov [%1],rax
%endmacro

; rax mapping, rdx size, edi expected family
validate:
 cmp rdx,128
 jb fatal
 mov rcx,'WANASM01'
 cmp [rax],rcx
 jne fatal
 cmp dword [rax+8],1
 jne fatal
 mov ecx,[rax+12]
 cmp edi,7
 jne .family
 cmp ecx,edi
 jne fatal
 jmp .wan_vae
.family:
 and ecx,-2
 cmp ecx,edi
 jne fatal
 test edi,edi
 jz .wan_head
 cmp edi,4
 je .wan_vae
 jmp .decoder
.wan_head:
 mov ecx,9
.wan:
 mov esi,[rax+12+rcx*4]
 dec esi
 cmp esi,65535
 ja fatal
 loop .wan
 test dword [rax+16],7
 jnz fatal
 test dword [rax+20],7
 jnz fatal
 test dword [rax+40],1
 jnz fatal
 cmp dword [rax+28],256
 ja fatal
 cmp dword [rax+32],16
 jne fatal
 cmp dword [rax+36],16
 jne fatal
 cmp dword [rax+52],1
 jne fatal
 cmp dword [rax+56],2
 jne fatal
 cmp dword [rax+60],2
 jne fatal
 mov esi,[rax+24]
 imul esi,64
 cmp esi,[rax+16]
 je .head64
 add esi,esi
 cmp esi,[rax+16]
 jne fatal
.head64:
 imul esi,[rax+28],27
 add esi,15
 jmp .count
.decoder:
 cmp dword [rax+60],1
 jne fatal
 cmp dword [rax+16],16
 jne fatal
 mov ecx,4
.channels:
 mov esi,[rax+16+rcx*4]
 dec esi
 lea edi,[rsi+1]
 test edi,7
 jnz fatal
 cmp esi,1023
 ja fatal
 loop .channels
 cmp dword [rax+36],0
 jne fatal
 cmp dword [rax+40],1
 jne fatal
 cmp dword [rax+44],1
 jne fatal
 cmp dword [rax+48],3
 jne fatal
 mov esi,64
 jmp .count
.wan_vae:
 cmp dword [rax+60],1
 jne fatal
 cmp dword [rax+16],16
 jne fatal
 mov esi,[rax+20]
 cmp esi,8
 jb fatal
 cmp esi,256
 ja fatal
 test esi,7
 jnz fatal
 cmp dword [rax+24],1
 jne fatal
 cmp dword [rax+28],2
 jne fatal
 cmp dword [rax+32],4
 jne fatal
 cmp dword [rax+36],4
 jne fatal
 cmp dword [rax+40],2
 jne fatal
 cmp dword [rax+44],3
 jne fatal
 mov esi,110
 cmp edi,7
 jne .count
 mov esi,88
.count:
 cmp [rax+64],esi
 jne fatal
 mov ecx,esi
 shl rcx,6
 add rcx,128
 cmp rdx,rcx
 jb fatal
 lea r8,[rax+128]
.next:
%ifdef GPU_EXE
 cmp dword [r8+4],5
%else
 cmp dword [r8+4],3
%endif
 ja fatal
 mov r10d,[r8+24]
 dec r10d
 cmp r10d,3
 ja fatal
 mov r11d,1
.shape:
 mov edi,[r8+28+r10*4]
 test edi,edi
 jz fatal
 imul r11,rdi
 jo fatal
 dec r10d
 jns .shape
 cmp dword [r8+4],2
 je .packed
 cmp dword [r8+4],3
 je .packed_i8
%ifdef GPU_EXE
 cmp dword [r8+4],4
 jae .fp4
%endif
 imul r11,4
 jo fatal
 jmp .extent
%ifdef GPU_EXE
.fp4:
 cmp dword [rax+12],1
 ja fatal
 cmp dword [r8],1000
 jb fatal
 cmp dword [r8+24],2
 jne fatal
 mov r10,[r8+28]
 cmp r10,[r8+44]
 jne fatal
 mov edi,[r8+32]
 add rdi,63
 shr rdi,6
 mov r11d,[r8+28]
 imul r11,rdi
 jo fatal
 cmp dword [r8+4],5
 je .nvfp4
 imul r11,34
 jo fatal
 mov qword [arg_mxfp4],1
 jmp .extent
.nvfp4:
 cmp qword [arg_qlora_nvfp4],0
 je nv_requires_train
 imul r11,36
 jo fatal
 add r11,4
 jo fatal
 jmp .extent
%endif
.packed_i8:
%ifdef GPU_EXE
 cmp qword [arg_qlora_nvfp4],0
 jne nv_incompatible
%endif
 cmp dword [r8+24],2
 jne fatal
 mov r10,[r8+28]
 cmp r10,[r8+44]
 jne fatal
 mov r11d,[r8+28]
 add r11,15
 and r11,-16
 mov edi,[r8+32]
 add rdi,3
 and rdi,-4
 add rdi,8
 imul r11,rdi
 jo fatal
 jmp .extent
.packed:
 cmp dword [r8+24],2
 jne fatal
 mov r10,[r8+28]
 cmp r10,[r8+44]
 jne fatal
 mov r11d,[r8+28]
 add r11,15
 and r11,-16
 mov edi,[r8+32]
 inc rdi
 and rdi,-2
 imul r11,rdi
 jo fatal
 imul r11,2
 jo fatal
.extent:
 cmp [r8+16],r11
 jne fatal
 mov r9,[r8+8]
 test r9b,63
 jnz fatal
 cmp r9,rcx
 jb fatal
 add r9,[r8+16]
 jc fatal
 cmp r9,rdx
 ja fatal
 mov edi,[r8]
 lea r11,[rax+128]
.overlap:
 cmp r11,r8
 je .ok
 cmp [r11],edi
 je fatal
 cmp [r11+8],r9
 jae .advance
 mov r10,[r11+8]
 add r10,[r11+16]
 cmp [r8+8],r10
 jb fatal
.advance:
 add r11,64
 jmp .overlap
.ok:
 add r8,64
 dec esi
 jnz .next
 ret

%ifndef UEFI
%ifndef WIN64
; Map read-only path in rsi, return base and length in rax,rdx.
map_file:
 mov rdi,-100
 xor edx,edx
 sys 257
 mov rdi,rax
 sub rsp,152
 mov rsi,rsp
 sys 5
 mov rsi,[rsp+48]
 add rsp,152
 mov r8,rdi
 xor edi,edi
 mov edx,1
 mov r10d,2
 xor r9d,r9d
 sys 9
 mov rdi,r8
 mov r8,rax
 mov eax,3
 syscall
 test rax,rax
 js fatal
 mov rax,r8
 mov rdx,rsi
 ret
%endif
%endif

; r15 mapping, edi ID, esi N, edx K (0 for vectors), ecx type
tensor:
 mov r8d,[r15+64]
 lea rax,[r15+128]
.loop:
 cmp [rax],edi
 je .found
 add rax,64
 dec r8d
 jnz .loop
 jmp fatal
.found:
 mov r9d,[rax+4]
 mov [last_dtype],r9d
 cmp r9d,ecx
 je .type_ok
 cmp ecx,2
 jne fatal
 cmp r9d,3
 jne fatal
.type_ok:
 test edx,edx
 jz .vector
 cmp dword [rax+24],2
 jne fatal
 cmp [rax+28],esi
 jne fatal
 cmp [rax+32],edx
 jne fatal
 jmp .ptr
.vector:
 cmp dword [rax+24],1
 je .size
 cmp dword [rax+24],3
 jne fatal
 cmp dword [rax+28],1
 jne fatal
 mov r8d,6
 cmp edi,12
 je .head
 cmp edi,1000
 jb fatal
 lea r9d,[rdi-1000]
 test r9d,63
 jnz fatal
 jmp .mod
.head:
 mov r8d,2
.mod:
 cmp [rax+32],r8d
 jne fatal
 mov r8d,[dim]
 cmp [rax+36],r8d
 jne fatal
.size:
 shl rsi,2
 cmp [rax+16],rsi
 jne fatal
.ptr:
 mov rax,[rax+8]
 add rax,r15
 ret

section .data
latent_count: dd 3072
