; Native WANDAT01 writer. One mapped clip at a time, fixed-size records.
section .data
wd_header: db "WANDAT01"
 dd 1
wd_count: dd 0
wd_shape: times 3 dd 0
wd_len: dd 512
wd_dim: dd 4096
 times 28 db 0
wd_fd: dq -1                  ; active only while the header is incomplete
section .rodata
wd_exp: times 8 dw 0x7c00
wd_scale: dd 0.00392156862745
wd_r: dd 1.402
wd_gu: dd -0.344136
wd_gv: dd -0.714136
wd_b: dd 1.772
section .bss
%ifdef WIN64
wd_find: resb 320
%endif
wd_names: resq 1048576
wd_path: resb 4096
wd_base: resq 1
wd_ext: resq 1
wd_file: resq 1
wd_bytes: resq 1
wd_z: resq 1
wd_host: resq 1
wd_cap: resd 1
wd_prompt: resd 1
wd_t: resd 1
wd_h: resd 1
wd_w: resd 1
wd_hw: resd 1
wd_ppm: resd 1
section .text

; Retain the getdents pages so names remain valid across batches.
wd_scan:
 save
 mov rsi,[arg_input_dir]
 test rsi,rsi
 jz fatal
 address edi,wd_path
.copy:
 lodsb
 test al,al
 jz .dir
 stosb
 address_op cmp,rdi,wd_path+3838
 ja fatal
 jmp .copy
.dir:
 address_op cmp,rdi,wd_path
 je fatal
 mov al,'/'
 stosb
 mov [wd_base],rdi
%ifdef WIN64
 mov word [rdi],'*'
 lea rcx,[wd_path]
 lea rdx,[wd_find]
 win FindFirstFileA
 cmp rax,-1
 je fatal
 mov r12,rax
 xor r14d,r14d
.entry:
 test dword [wd_find],16
 jnz .next
 ; Keep the names stable when FindNextFileA overwrites WIN32_FIND_DATAA.
 test r14d,r14d
 jnz .space
 mov esi,65536
 call allocate
 mov r13,rax
 mov r14d,252
.space:
 lea rsi,[wd_find+44]
 mov r15,r13
 mov rdi,r13
 mov ecx,260
 rep movsb
 add r13,260
 dec r14d
%else
 mov rdi,-100
 address esi,wd_path
 mov edx,65536
 sys 257
 mov r12,rax
.page:
 mov esi,32768
 call allocate
 mov r13,rax
 mov rsi,rax
 mov rdi,r12
 mov edx,32768
 sys 217
 jz .done
 lea r14,[r13+rax]
.entry:
 movzx eax,word [r13+16]
 lea r15,[r13+19]
 movzx edx,byte [r13+18]
 add r13,rax
 test edx,edx
 jz .file
 cmp edx,8
 jne .next
.file:
%endif
 mov rdi,r15
 xor eax,eax
 mov ecx,256
 repne scasb
 sub rdi,r15
 cmp edi,6
 jb .next
 mov eax,[r15+rdi-5]
 cmp eax,'.y4m'
 je .insert
 cmp eax,'.ppm'
 jne .next
.insert:
 mov ebx,[wd_count]
 cmp ebx,1048576
 jae fatal
 inc dword [wd_count]
.sort:
 test ebx,ebx
 jz .place
 with_table wd_names, mov rdx,[tbl+rbx*8-8]
 mov rsi,rdx
 mov rdi,r15
.compare:
 lodsb
 scasb
 ja .shift
 jb .place
 test al,al
 jnz .compare
 jmp fatal
.shift:
 with_table wd_names, mov [tbl+rbx*8],rdx
 dec ebx
 jmp .sort
.place:
 with_table wd_names, mov [tbl+rbx*8],r15
.next:
%ifdef WIN64
 mov rcx,r12
 lea rdx,[wd_find]
 win FindNextFileA
 test eax,eax
 jnz .entry
 win GetLastError
 cmp eax,18
 jne fatal
 mov rcx,r12
 win FindClose
%else
 cmp r13,r14
 jb .entry
 jmp .page
.done:
 mov rdi,r12
 call close_file
%endif
 cmp dword [wd_count],0
 je fatal
 restore

; Bounded header scanner. Return token at rdi, length ecx, delimiter al.
wd_token:
 cmp rsi,r15
 jae fatal
 lodsb
 cmp al,10
 je .end
 cmp al,32
 je wd_token
 cmp al,9
 je wd_token
 lea rdi,[rsi-1]
.more:
 cmp rsi,r15
 jae fatal
 lodsb
 cmp al,32
 ja .more
 mov rcx,rsi
 sub rcx,rdi
 dec ecx
 ret
.end:
 xor ecx,ecx
 ret

wd_uint:
 test ecx,ecx
 jz fatal
 xor edx,edx
.digit:
 movzx r8d,byte [rdi]
 inc rdi
 sub r8d,48
 cmp r8d,9
 ja fatal
 imul edx,10
 add edx,r8d
 cmp edx,65535
 ja fatal
 loop .digit
 test edx,edx
 jz fatal
 ret

wd_ppm_number:
 call wd_token
 test ecx,ecx
 jz wd_ppm_number
 cmp byte [rdi],'#'
 jne wd_uint
.comment:
 cmp al,10
 je wd_ppm_number
 call wd_token
 jmp .comment

wd_media:
 save
 address esi,wd_path
 call map_file
 mov [wd_file],rax
 mov [wd_bytes],rdx
 mov rsi,rax
 lea r15,[rax+rdx]
 mov dword [wd_h],0
 mov dword [wd_w],0
 call wd_token
 cmp dword [wd_ppm],0
 je .y4m
 cmp ecx,2
 jne fatal
 cmp word [rdi],'P6'
 jne fatal
 call wd_ppm_number
 mov [wd_w],edx
 call wd_ppm_number
 mov [wd_h],edx
 call wd_ppm_number
 cmp edx,255
 jne fatal
 jmp .shape
.y4m:
 cmp ecx,9
 jne fatal
 mov rdx,'YUV4MPEG'
 cmp [rdi],rdx
 jne fatal
 cmp byte [rdi+8],'2'
 jne fatal
.fields:
 cmp al,10
 je .shape
 call wd_token
 test ecx,ecx
 jz .fields
 mov bl,[rdi]
 inc rdi
 dec ecx
 cmp bl,'W'
 je .width
 cmp bl,'H'
 je .height
 cmp bl,'X'
 jne .chroma
 cmp ecx,18
 jne .fields
 mov rdx,'COLORRAN'
 cmp [rdi],rdx
 jne .fields
 mov rdx,'GE=LIMIT'
 cmp [rdi+8],rdx
 jne .fields
 cmp word [rdi+16],'ED'
 je fatal
 jmp .fields
.chroma:
 cmp bl,'C'
 jne .fields
 cmp ecx,3
 jb fatal
 cmp word [rdi],'42'
 jne fatal
 cmp byte [rdi+2],'0'
 jne fatal
 cmp ecx,3
 je .fields
 cmp ecx,7
 jne .mpeg
 cmp dword [rdi+3],'jpeg'
 jne fatal
 jmp .fields
.mpeg:
 cmp ecx,8
 jne fatal
 cmp dword [rdi+3],'mpeg'
 jne fatal
 cmp byte [rdi+7],'2'
 jne fatal
 jmp .fields
.width:
 call wd_uint
 mov [wd_w],edx
 jmp .fields
.height:
 call wd_uint
 mov [wd_h],edx
 jmp .fields
.shape:
 mov eax,[wd_h]
 mov ebx,[wd_w]
 test eax,eax
 jz fatal
 test ebx,ebx
 jz fatal
 mov ecx,eax
 or ecx,ebx
 test ecx,15
 jnz fatal
 imul eax,ebx
 jo fatal
 cmp eax,0xffffff
 ja fatal
 mov [wd_hw],eax
 mov r12,rsi
 lea ebx,[rax+rax*2]
 mov rdx,r15
 sub rdx,rsi
 mov ecx,1
 cmp dword [wd_ppm],0
 je .video
 cmp rdx,rbx
 jne fatal
 jmp .count
.video:
 shr ebx,1
 add ebx,6
 mov rax,rdx
 xor edx,edx
 div rbx
 test edx,edx
 jnz fatal
 mov rcx,rax
.count:
 mov eax,[wd_cap]
 test eax,eax
 jz .auto
 cmp rcx,rax
 jb fatal
 mov ecx,eax
.auto:
 cmp rcx,32765
 ja fatal
 mov [wd_t],ecx
 dec ecx
 js fatal
 test ecx,3
 jnz fatal
 shr ecx,2
 inc ecx
 mov eax,[wd_h]
 mov edx,[wd_w]
 shr eax,3
 shr edx,3
 cmp dword [wd_shape],0
 jne .match
 mov [wd_shape],ecx
 mov [wd_shape+4],eax
 mov [wd_shape+8],edx
 imul eax,edx
 imul eax,ecx
 jo fatal
 cmp eax,0x3ffffff
 ja fatal
 shl eax,4
 mov [latent_count],eax
 mov esi,eax
 call allocate_float_pair
 mov [wd_host],rax
 mov [wd_z],rdx
 mov esi,[wd_hw]
 imul esi,[wd_t]
 jo fatal
 imul esi,3
 jo fatal
 mov [rgb_bytes],rsi
 shl qword [rgb_bytes],2
 call allocate_float_pair
 mov [rgb],rax
 mov [drgb],rdx
 jmp .convert
.match:
 cmp [wd_shape],ecx
 jne fatal
 cmp [wd_shape+4],eax
 jne fatal
 cmp [wd_shape+8],edx
 jne fatal
.convert:
 mov rdi,[rgb]
 mov ebx,[wd_hw]
 mov ebp,[wd_t]
 vxorps xmm7,xmm7,xmm7
.frame:
 xor ecx,ecx
 cmp dword [wd_ppm],0
 jne .rgb
 cmp dword [r12],'FRAM'
 jne fatal
 cmp word [r12+4],0x0a45
 jne fatal
 add r12,6
 lea r13,[r12+rbx]
 mov eax,ebx
 shr eax,2
 lea r14,[r13+rax]
.yuv:
 mov eax,ecx
 xor edx,edx
 div dword [wd_w]
 shr eax,1
 imul eax,[wd_w]
 add eax,edx
 shr eax,1
 movzx edx,byte [r13+rax]
 sub edx,128
 vcvtsi2ss xmm3,xmm7,edx
 movzx edx,byte [r14+rax]
 sub edx,128
 vcvtsi2ss xmm4,xmm7,edx
 movzx eax,byte [r12+rcx]
 vcvtsi2ss xmm0,xmm7,eax
 vmovaps xmm1,xmm0
 vmovaps xmm2,xmm0
 vfmadd231ss xmm0,xmm4,[wd_r]
 vfmadd231ss xmm1,xmm3,[wd_gu]
 vfmadd231ss xmm1,xmm4,[wd_gv]
 vfmadd231ss xmm2,xmm3,[wd_b]
 jmp .store
.rgb:
%assign ch 0
%rep 3
 movzx eax,byte [r12+ch]
 vcvtsi2ss xmm%[ch],xmm7,eax
%assign ch ch+1
%endrep
 add r12,3
.store:
%assign ch 0
%rep 3
 vmaxss xmm%[ch],xmm%[ch],xmm7
 vminss xmm%[ch],xmm%[ch],[byte_scale]
 vmulss xmm%[ch],xmm%[ch],[wd_scale]
%assign ch ch+1
%endrep
 vmovss [rdi],xmm0
 vmovss [rdi+rbx*4],xmm1
 vmovss [rdi+rbx*8],xmm2
 add rdi,4
 inc ecx
 cmp ecx,ebx
 je .advance
 cmp dword [wd_ppm],0
 je .yuv
 jmp .rgb
.advance:
 lea rdi,[rdi+rbx*8]
 mov eax,ebx
 shr eax,2
 lea r12,[r14+rax]
 dec ebp
 jnz .frame
 mov rdi,[wd_file]
 mov rsi,[wd_bytes]
%ifdef WIN64
 call unmap
%else
 call deallocate
%endif
 restore

allocate_float_pair:
 shl rsi,2
 call allocate
 push rax
 sub rsp,16
 mov rdi,rsp
 checked wan_gpu_alloc
 mov rdx,[rsp]
 add rsp,16
 pop rax
 ret

wd_caption:
 save
 mov rdi,[prompt]
 mov ecx,[wd_prompt]
 xor eax,eax
 rep stosd
 mov rbx,[wd_ext]
 mov dword [rbx],'.bin'
 address edi,wd_path
 xor esi,esi
%ifdef WIN64
 call file_exists
%else
 mov eax,21
 syscall
%endif
 test rax,rax
 jz .cached
 cmp rax,-2
 jne fatal
 cmp qword [t5_map],0
 je fatal
 mov dword [rbx],'.txt'
 address esi,wd_path
 call map_file
 mov r12,rax
 mov r13,rdx
 mov rcx,rdx
.trim:
 test rcx,rcx
 jz .encode
 cmp byte [rax+rcx-1],32
 ja .encode
 dec rcx
 jmp .trim
.encode:
 mov rdi,[t5_map]
 mov rsi,[t5_bytes]
 mov rdx,rax
 mov r8,[prompt]
 mov r9d,[wd_len]
 call umt5_encode
 test eax,eax
 jz fatal
 jmp .done
.cached:
 address esi,wd_path
 call map_file
 mov r12,rax
 mov r13,rdx
 mov eax,[wd_prompt]
 shl rax,2
 cmp rdx,rax
 ja fatal
 mov rax,rdx
 xor edx,edx
 mov ecx,[wd_dim]
 shl ecx,2
 div rcx
 test edx,edx
 jnz fatal
 mov rsi,r12
 mov rdi,[prompt]
 mov rcx,r13
 rep movsb
.done:
 mov rdi,r12
 mov rsi,r13
%ifdef WIN64
 call unmap
%else
 call deallocate
%endif
 restore

; Convert in place. Both counts are multiples of eight.
wd_half:
 xor eax,eax
.loop:
 vmovups ymm0,[rsi+rax*4]
 vcvtps2ph xmm1,ymm0,0
 vpand xmm2,xmm1,[wd_exp]
 vpcmpeqw xmm2,xmm2,[wd_exp]
 vptest xmm2,xmm2
 jnz fatal
 vmovdqu [rsi+rax*2],xmm1
 add eax,8
 cmp eax,edx
 jb .loop
 add rdx,rdx
 mov rdi,[wd_fd]
 jmp write_all

pack_wds:
 save
 cmp qword [arg_out],0
 je fatal
 cmp qword [arg_train],0
 jne fatal
 call wd_scan
 mov rsi,[arg_vae_enc]
 test rsi,rsi
 jz fatal
 call map_file
 mov r15,rax
 mov edi,7
 call validate
 call wd_schema
 mov [decoder_header],r15
 address r12,decoder_arenas
 address r13,decoder_table
 call upload_model
 mov rsi,[arg_f]
 test rsi,rsi
 jz .text
 call number
 test eax,eax
 jz fatal
 mov [wd_cap],eax
.text:
 mov rsi,[arg_t5]
 test rsi,rsi
 jz .dim
 call map_file
 cmp rdx,128
 jb fatal
 mov rcx,'WANASM01'
 cmp [rax],rcx
 jne fatal
 cmp dword [rax+8],1
 jne fatal
 cmp dword [rax+12],6
 jne fatal
 mov [t5_map],rax
 mov [t5_bytes],rdx
 mov eax,[rax+16]
 mov [wd_dim],eax
.dim:
 mov rsi,[arg_prompt_dim]
 test rsi,rsi
 jz .length
 call number
 cmp qword [t5_map],0
 je .set_dim
 cmp [wd_dim],eax
 jne fatal
.set_dim:
 mov [wd_dim],eax
.length:
 ; UMT5 has no stored sequence length. Match the tiny and full DiT defaults.
 cmp dword [wd_dim],64
 jne .override
 mov dword [wd_len],16
.override:
 mov rsi,[arg_prompt_length]
 test rsi,rsi
 jz .buffer
 call number
 mov [wd_len],eax
.buffer:
 mov eax,[wd_len]
 mov esi,[wd_dim]
 test eax,eax
 jz fatal
 test esi,esi
 jz fatal
 cmp eax,512
 ja fatal
 cmp esi,65536
 ja fatal
 test eax,7
 jnz fatal
 test esi,7
 jnz fatal
 imul esi,eax
 mov [wd_prompt],esi
 call reserve
 mov [prompt],rax
 mov edi,1
 mov rsi,[arg_threads]
 test rsi,rsi
 jz .pool
 call number
 mov edi,eax
.pool:
 call pool_start
 xor ebp,ebp
.next:
 with_table wd_names, mov rsi,[tbl+rbp*8]
 mov rdi,[wd_base]
.copy:
 lodsb
 stosb
 test al,al
 jnz .copy
 sub rdi,5
 mov [wd_ext],rdi
 cmp dword [rdi],'.ppm'
 sete byte [wd_ppm]
 call wd_media
 call wd_caption
 mov rdi,[drgb]
 mov rsi,[rgb]
 mov rdx,[rgb_bytes]
 checked wan_gpu_htod
 mov rax,[wd_z]
 mov [rsp],rax
 mov rdi,[decoder_header]
 address rsi,decoder_table
 mov rdx,[drgb]
 mov ecx,[wd_t]
 mov r8d,[wd_h]
 mov r9d,[wd_w]
 checked wan_gpu_encode
 mov rdi,[wd_host]
 mov rsi,[wd_z]
 mov edx,[latent_count]
 shl rdx,2
 checked wan_gpu_dtoh
 test ebp,ebp
 jnz .record
 ; Reserve a new file, publishing the header only after all records.
 mov rsi,[arg_out]
%ifdef WIN64
 call create_new
%else
 mov rdi,-100
 mov edx,193
 mov r10d,0o644
 sys 257
%endif
 mov [wd_fd],rax
 mov rdi,rax
 mov esi,64
 xor edx,edx
%ifdef WIN64
 call seek_file
%else
 sys 8
%endif
.record:
 mov rsi,[wd_host]
 mov edx,[latent_count]
 call wd_half
 mov rsi,[prompt]
 mov edx,[wd_prompt]
 call wd_half
 inc ebp
 cmp ebp,[wd_count]
 jb .next
 mov rdi,[wd_fd]
 xor esi,esi
 xor edx,edx
%ifdef WIN64
 call seek_file
%else
 sys 8
%endif
 address esi,wd_header
 mov edx,64
 call write_all
 mov qword [wd_fd],-1
 call close_file
 call pool_stop
 restore

; Require every expected ID, type and dimension before device upload.
; Negative extents are multiples of the model width, zero K means vector.
section .rodata
wd_layout:
 dw 0,16,0, 1,16,0, 2,32,32, 3,32,0
 dw 4,-1,216, 7,-1,0, 8,-4,0, 9,32,-108, 12,32,0
 dw 20,-4,0, 21,-12,-4, 22,-12,0, 23,-4,-4, 24,-4,0
%macro wd_block 3
%assign base_id 3000+16*%1
 dw base_id,-%2,0, base_id+1,-%3,-27*%2, base_id+4,-%3,0
 dw base_id+5,-%3,0, base_id+6,-%3,-27*%3, base_id+9,-%3,0
%if %2 != %3
 dw base_id+10,-%3,-%2, base_id+11,-%3,0
%endif
%endmacro
 wd_block 0,1,1
 wd_block 1,1,1
 wd_block 2,1,2
 wd_block 3,2,2
 wd_block 4,2,4
%assign wd_i 5
%rep 5
 wd_block wd_i,4,4
%assign wd_i wd_i+1
%endrep
 dw 3300,-1,-9, 3301,-1,0
 dw 3316,-2,-18, 3317,-2,0, 3318,-2,-6, 3321,-2,0
 dw 3332,-4,-36, 3333,-4,0, 3334,-4,-12, 3337,-4,0
wd_layout_end:
section .text
wd_schema:
 save
 address ebx,wd_layout
 mov ebp,[r15+20]
 neg ebp
.next:
 movzx edi,word [rbx]
 movsx esi,word [rbx+2]
 test esi,esi
 jns .rows
 imul esi,ebp
.rows:
 movsx edx,word [rbx+4]
 test edx,edx
 jns .cols
 imul edx,ebp
.cols:
 xor ecx,ecx
 test edx,edx
 setnz cl
 add ecx,ecx
 call tensor
 cmp [last_dtype],ecx
 jne fatal
 add rbx,6
 address_op cmp,rbx,wd_layout_end
 jb .next
 restore
