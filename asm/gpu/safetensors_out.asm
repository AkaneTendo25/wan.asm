; Emit a compact JSON directory followed by contiguous half A/B matrices.
; Scalar alphas live at the end so every matrix remains sector-aligned.
section .rodata
st_root: db '"diffusion_model.blocks.',0
st_a: db '.lora_A.weight":{"dtype":"F16","shape":[',0
st_b: db '.lora_B.weight":{"dtype":"F16","shape":[',0
st_alpha: db '.alpha":{"dtype":"F32","shape":[',0
st_offsets: db '],"data_offsets":[',0
section .bss
alignb 8
st_size: resq 1
st_json: resb 2560*512
st_values: resd 2560
section .text
save_adapter:
 save
 address rdi,st_json
 mov al,'{'
 stosb
 address r15,adapters
 xor ebx,ebx
 xor ebp,ebp
.layer:
 address r14,lora_modules
 xor r12d,r12d
.matrix:
 xor r13d,r13d
.part:
 address rsi,st_root
 call .string
 mov eax,ebx
 call .number
 mov al,'.'
 stosb
 mov rsi,r14
 call .string
 test r13d,r13d
 jnz .up
 address rsi,st_a
 call .string
 mov eax,[tr_rank]
 call .number
 mov al,','
 stosb
 mov eax,[r15+32]
 jmp .width
.up:
 cmp r13d,2
 je .alpha
 address rsi,st_b
 call .string
 mov eax,[r15+36]
 call .number
 mov al,','
 stosb
 mov eax,[tr_rank]
.width:
 call .number
 address rsi,st_offsets
 call .string
 mov eax,ebp
 call .number
 mov al,','
 stosb
 mov eax,[r15+32+r13*4]
 imul eax,[tr_rank]
 lea ebp,[rbp+rax*2]
 mov eax,ebp
 jmp .end
.alpha:
 lea r14,[rsi+1]
 address rsi,st_alpha
 call .string
 address rsi,st_offsets
 call .string
 imul r8d,ebx,10
 add r8d,r12d
 mov eax,[tr_alpha]
 with_table st_values, mov [tbl+r8*4],eax
 mov eax,[tr_count]
 add eax,eax
 lea r8d,[rax+r8*4]
 mov eax,r8d
 call .number
 mov al,','
 stosb
 lea eax,[r8+4]
.end:
 call .number
 mov eax,0x2c7d5d
 stosw
 shr eax,16
 stosb
 inc r13d
 cmp r13d,3
 jb .part
 add r15,48
 inc r12d
 cmp r12d,10
 jb .matrix
 inc ebx
 cmp ebx,[layers]
 jb .layer
 mov byte [rdi-1],'}'
.pad:
 mov al,' '
 stosb
 mov rax,rdi
 address_op sub,rax,st_json
 test eax,15
 jnz .pad
 mov [st_size],rax
 mov rdi,[tr_host]
 mov rsi,[tr_half]
 mov edx,ebp
 checked wan_gpu_dtoh
 mov rsi,[arg_save]
 call create_file
 address rsi,st_size
 mov rdx,[st_size]
 add rdx,8
 call write_all
 mov rsi,[tr_host]
 mov edx,ebp
 call write_all
 address rsi,st_values
 imul edx,[tr_total],4
 call write_all
 call close_file
 restore
.string:
 lodsb
 test al,al
 jz .done
 stosb
 jmp .string
.done:
 ret
.number:
 push rdi
 address rdi,digits+32
 call decimal
 mov rsi,rdi
 address ecx,digits+32
 sub rcx,rsi
 pop rdi
 rep movsb
 ret
