; build_cubin(dst, descriptors, count) -> file size. Trusted descriptors:
; dq name, code / dd size, shared / db argc, regs, barriers, 0 / dd 0.
; Up to 32 entries with names <= 96 bytes, 64 KiB total info records.
; Scratch is shared between calls. Destination must hold all aligned sections.
section .bss
alignb 8
headers: resb (5+4*32)*64
strings: resb 16384
symbols: resb (1+4*32)*24
global_info: resb 36*32
metadata: resb 65536
section .rodata
shstr: db '.shstrtab',0
strs: db '.strtab',0
syms: db '.symtab',0
info_name: db '.nv.info',0
local_name: db '.nv.info.',0
constant_name: db '.nv.constant0.',0
text_name: db '.text.',0
shared_name: db '.nv.shared.',0

section .text
build_cubin:
 push rbx
 push rbp
 push r12
 push r13
 push r14
 push r15
 push rdi
 mov rbp,rsi
 mov ebx,edx
 shl edx,5
 lea rax,[rsi+rdx]
 push rax
 lea rdi,[headers]
 xor eax,eax
 mov ecx,(metadata-headers)/8
 rep stosq
 lea r15,[headers+64]
 lea r14,[strings+1]
 lea r13,[symbols+24]
 mov r12d,1
.count:
 add r12d,2
 cmp dword [rsi+20],1
 sbb r12d,-1
 add rsi,32
 cmp rsi,[rsp]
 jb .count
 ; sh_addr holds a temporary source pointer until serialization.
%macro sec 5
 lea rsi,[%1]
 mov dword [r15+4],%2
 mov dword [r15+8],%3
 mov dword [r15+48],%4
 mov dword [r15+40],%5
 call add_section
%endmacro
 sec shstr,3,0,1,0
 mov qword [r15-64+16],strings
 sec strs,3,0,1,0
 mov qword [r15-64+16],strings
 sec syms,2,0,8,2
 mov qword [r15-64+16],symbols
 mov [r15-64+44],r12d
 mov byte [r15-64+56],24
 lea eax,[r12+rbx]
 imul eax,eax,24
 mov [r15-64+32],eax
 sec info_name,0x70000000,0,4,3
 mov qword [r15-64+16],global_info
 imul eax,ebx,36
 mov [r15-64+32],eax
 lea rbx,[metadata]
.kernel:
 mov eax,r15d
 sub eax,headers
 shr eax,6
 add eax,2
 push rax
 mov [r15+44],eax
 mov [r15+64+44],eax
 mov [r15+192+44],eax
 sec local_name,0x70000000,64,4,3
 mov [r15-64+16],rbx
 mov rdi,rbx
 mov rax,0x0000007e00043704
 stosq
 mov eax,0x00080a04
 stosd
 mov eax,r13d
 sub eax,symbols
 xor edx,edx
 mov ecx,24
 div ecx
 cmp dword [rbp+20],1
 sbb eax,-2
 stosd
 movzx ecx,byte [rbp+24]
 shl ecx,3
 mov ax,0x380
 stosw
 mov eax,ecx
 stosw
 mov ax,0x1903
 stosw
 mov eax,ecx
 stosw
 mov eax,0xc1704
 stosd
 xor eax,eax
 stosq
 mov eax,ecx
 shl eax,18
 or eax,0x1f000
 stosd
 mov eax,0xff1b03
 stosd
 mov rsi,[rbp+8]
 mov ecx,0x2904
 call scan_offsets
 jne .warp
 sub rdi,4
 jmp .exits
.warp:
 mov ecx,0x2804
 call scan_offsets
.exits:
 mov ecx,0x1c04
 call scan_offsets
 mov eax,edi
 sub eax,ebx
 mov [r15-64+32],eax
 mov rbx,rdi
 sec constant_name,1,0x42,4,0
 movzx eax,byte [rbp+24]
 lea eax,[abs rax*8+0x380]
 mov [r15-64+32],eax
 sec text_name,1,6,128,3
 movzx eax,byte [rbp+26]
 shl eax,20
 or [r15-64+8],eax
 mov eax,r12d
 mov [r15-64+44],eax
 mov al,[rbp+25]
 mov [r15-64+47],al
 mov rax,[rbp+8]
 mov [r15-64+16],rax
 mov eax,[rbp+16]
 mov [r15-64+32],eax
 pop rdx
 call local_symbol
 cmp dword [rbp+20],0
 je .constant
 push rdx
 sec shared_name,8,0x43,16,0
 mov eax,[rbp+20]
 mov [r15-64+32],eax
 pop rdx
 inc edx
 call local_symbol
 dec edx
.constant:
 dec edx
 call local_symbol
 inc edx
 imul eax,r12d,24
 lea rdi,[abs symbols+rax]
 mov eax,r14d
 sub eax,strings
 stosd
 mov ax,0x1012
 stosw
 mov eax,edx
 stosw
 mov eax,[rbp+16]
 mov [rdi+8],eax
 mov rdi,r14
 mov rsi,[rbp]
 call copy_string
 mov r14,rdi
 mov eax,r12d
 sub eax,[headers+3*64+44]
 imul eax,eax,36
 lea rdi,[abs global_info+rax]
 movzx edx,byte [rbp+25]
 mov eax,0x82f04
 call info_record
 xor edx,edx
 mov eax,0x81104
 call info_record
 mov eax,0x81204
 call info_record
 inc r12d
 add rbp,32
 cmp rbp,[rsp]
 jb .kernel
 pop rax
 pop rbp
 sub r14d,strings
 mov [headers+64+32],r14d
 mov [headers+128+32],r14d
 mov rdi,rbp
 xor eax,eax
 mov ecx,8
 rep stosq
 mov dword [rbp],0x464c457e
 inc byte [rbp]
 mov dword [rbp+4],0x33010102
 mov byte [rbp+8],7
 mov dword [rbp+16],0xbe0002
 mov byte [rbp+20],126
 mov dword [rbp+48],0x780578
 mov dword [rbp+52],0x380040
 mov byte [rbp+58],64
 mov byte [rbp+62],1
 lea rbx,[headers+64]
.serialize:
 mov ecx,[rbx+48]
 call pad_section
 mov rax,rdi
 sub rax,rbp
 mov [rbx+24],rax
 mov rsi,[rbx+16]
 mov qword [rbx+16],0
 cmp byte [rbx+4],8
 je .next
 mov ecx,[rbx+32]
 test rsi,rsi
 jz .zeros
 rep movsb
 jmp .next
.zeros:
 xor eax,eax
 rep stosb
.next:
 add rbx,64
 cmp rbx,r15
 jb .serialize
 mov ecx,8
 call pad_section
 mov rax,rdi
 sub rax,rbp
 mov [rbp+40],rax
 lea rsi,[headers]
 mov rcx,r15
 sub rcx,rsi
 mov eax,ecx
 shr eax,6
 mov [rbp+60],ax
 rep movsb
 mov rax,rdi
 sub rax,rbp
 pop r15
 pop r14
 pop r13
 pop r12
 pop rbp
 pop rbx
 ret

pad_section:
 dec ecx
 mov eax,ebp
 sub eax,edi
 and ecx,eax
 xor eax,eax
 rep stosb
 ret
add_section:
 mov rdi,r14
 sub r14d,strings
 mov [r15],r14d
 call copy_string
 cmp r15,headers+5*64
 jb .done
 dec rdi
 mov rsi,[rbp]
 call copy_string
.done:
 mov r14,rdi
 add r15,64
 ret
copy_string:
 lodsb
 stosb
 test al,al
 jnz copy_string
 ret
local_symbol:
 mov eax,edx
 shl eax,6
 mov eax,[abs headers+rax]
 mov [r13],eax
 mov byte [r13+4],3
 mov [r13+6],dx
 add r13,24
 ret
info_record:
 stosd
 mov eax,r12d
 stosd
 mov eax,edx
 stosd
 ret

scan_offsets:
 mov r8,rdi
 mov eax,ecx
 stosd
 xor edx,edx
.scan:
 movzx eax,word [rsi+rdx]
 and eax,4095
 cmp ch,0x1c
 jne .shuffle
 cmp eax,0x94d
 jne .next
 jmp .offset
.shuffle:
 cmp eax,0xf89
 je .hit
 cmp eax,0x389
 jne .next
.hit:
 or eax,-1
 cmp ch,0x29
 je .store
.offset:
 mov eax,edx
.store:
 stosd
.next:
 add edx,16
 cmp edx,[rbp+16]
 jb .scan
 mov eax,edi
 sub eax,r8d
 sub eax,4
 mov [r8+2],ax
 ret
