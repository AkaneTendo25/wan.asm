section .bss
decoder_arenas: resq 3
decoder_table: resq 17400
decoder_header: resq 1
drgb: resq 1
dyuv: resq 1
rgb_bytes: resq 1
ppm_path: resb 4096
ppm_header: resb 64
section .rodata
ppm_step: db "/step_"
byte_scale: dd 255.0
section .text

; rsi = path, edi = expected decoder family
load_decoder:
 save
 mov ebx,edi
 call map_file
 mov r15,rax
 mov edi,ebx
 call validate
 mov [decoder_header],r15
 ; A final VAE can replace the preview decoder. Release its weights first.
 address r12,decoder_arenas
 release_buffer decoder_arenas
 release_buffer decoder_arenas+8
 address r13,decoder_table
 call upload_model
 cmp qword [drgb],0
 jne .workspace
 imul eax,[frames],4
 sub eax,3
 mov ecx,[height]
 imul ecx,[pixels_w]
 imul rax,rcx
 imul rax,768
 mov [rgb_bytes],rax
 mov rsi,rax
 address rdi,drgb
 checked wan_gpu_alloc
 mov rsi,[rgb_bytes]
 imul ecx,[height],192
 imul ecx,[pixels_w]
 add rsi,rcx
 call allocate
 mov [rgb],rax
.workspace:
 xor edx,edx
%ifdef WIN64
 cmp ebx,2
 jne .ws_full
 cmp qword [arg_ui],0
 je .ws_full
 cmp qword [arg_vae],0
 je .ws_full
 cmp qword [arg_live_preview],0
 jne .ws_full
 mov ecx,1
 call decode_gpu_frames
 jmp .done
.ws_full:
%endif
 call decode_gpu
.done:
 restore

prepare_preview:
 cmp qword [arg_live_preview],0
 jne .load_tae
%ifdef WIN64
 cmp qword [arg_ui],0
 je .done
 cmp qword [arg_taehv],0
 je .done
%else
 jmp .done
%endif
.load_tae:
 mov rsi,[arg_taehv]
 test rsi,rsi
 jz fatal
 mov edi,2
 jmp load_decoder
.done:
 ret

decode_gpu:
 mov ecx,[frames]
decode_gpu_frames:
 sub rsp,8
 mov rax,[drgb]
 mov [rsp],rax
 mov rdi,[decoder_header]
 address rsi,decoder_table
 mov r8d,[height]
 mov r9d,[pixels_w]
 checked wan_gpu_decode
 add rsp,8
 ret

output_gpu:
 save
 mov rsi,[arg_vae]
 mov edi,4
 test rsi,rsi
 jnz .load
 mov rsi,[arg_taehv]
 test rsi,rsi
 jnz .tae
 cmp qword [arg_dump_latent],0
 je fatal
 jmp .done
.tae:
 cmp qword [decoder_header],0
 jne .ready
 mov edi,2
.load:
 call load_decoder
.ready:
 checked wan_gpu_sync
 measure begin
 mov rdx,[dz]
 call decode_gpu
 checked wan_gpu_sync
 measure t_decode
%ifdef WIN64
 cmp qword [arg_ui],0
 je .no_ui_capture
 call ui_capture_final_frames
 cmp qword [arg_dump_rgb],0
 jne .no_ui_capture
 cmp qword [arg_out],0
 je .done
.no_ui_capture:
%endif
 cmp qword [arg_dump_rgb],0
 je .video
 mov rdi,[rgb]
 mov rsi,[drgb]
 mov rdx,[rgb_bytes]
 checked wan_gpu_dtoh
 mov rsi,[arg_dump_rgb]
 test rsi,rsi
 jz .video
 call create_file
 mov rsi,[rgb]
 mov rdx,[rgb_bytes]
 call write_all
 call close_file
 cmp qword [arg_out],0
 je .done
.video:
 mov rsi,[arg_out]
 test rsi,rsi
 jnz .open
 address rsi,default_out
.open:
 call create_file
 mov rbx,rdi
 ; Convert once on device, then insert the Y4M frame markers on write.
 imul r14d,[pixels_w],8
 imul r15d,[height],8
 imul ebp,[frames],4
 sub ebp,3
 mov r12d,r14d
 imul r12d,r15d
 mov r13d,r12d
 shr r13d,2
 mov rsi,[rgb_bytes]
 shr rsi,3
 address rdi,dyuv
 checked wan_gpu_alloc
 gpu vae_clamp_rgb_y4m,r13d,256,ebp,[drgb],[dyuv],r13,r14,r12
 mov rdi,[rgb]
 mov rsi,[dyuv]
 mov rdx,[rgb_bytes]
 shr rdx,3
 checked wan_gpu_dtoh
 address rdi,ppm_header+64
 mov eax,r15d
 call decimal
 sub rdi,2
 mov word [rdi],' H'
 mov eax,r14d
 call decimal
 sub rdi,suffix-prefix
 address rsi,prefix
 mov ecx,suffix-prefix
 mov r12,rdi
 rep movsb
 mov rsi,r12
 address edx,ppm_header+64
 sub rdx,rsi
 mov rdi,rbx
 call write_all
 address rsi,suffix
 mov edx,headerlen
 call write_all
 mov r12,[rgb]
 imul r13,6
.frame:
 address rsi,marker
 mov edx,6
 call write_all
 mov rsi,r12
 mov rdx,r13
 call write_all
 add r12,r13
 dec ebp
 jnz .frame
 mov rdi,rbx
 call close_file
.done:
 restore

preview:
 save
 mov rdx,[dx0]
 call decode_gpu
 imul ebp,[height],64
 imul ebp,[pixels_w]
 imul ebx,ebp,3
 mov eax,[frames]
 dec eax
 imul rax,rbx
 mov rsi,[drgb]
 lea rsi,[rsi+rax*8]
 mov rdi,[rgb]
 lea rdx,[rbx*4]
 checked wan_gpu_dtoh
 address rdi,ppm_path
 mov rsi,[arg_live_preview]
.copy:
 address_op cmp,rdi,ppm_path+4070
 ja fatal
 lodsb
 test al,al
 jz .suffix
 stosb
 jmp .copy
.suffix:
 address rsi,ppm_step
 mov ecx,6
 rep movsb
 mov rsi,rdi
 lea eax,[r12+1]
 add rdi,2
 cmp eax,100
 jb .digits
 inc rdi
 cmp eax,1000
 jb .digits
 inc rdi
.digits:
 mov dword [rdi],'.ppm'
 mov byte [rdi+4],0
 mov byte [rsi],'0'
 call decimal
 address rsi,ppm_path
 call create_file
 mov r14,rdi
 address rdi,ppm_header+48
 mov dword [rdi],0x3535320a
 mov byte [rdi+4],10
 imul eax,[height],8
 call decimal
 dec rdi
 mov byte [rdi],' '
 imul eax,[pixels_w],8
 call decimal
 sub rdi,3
 mov word [rdi],'P6'
 mov byte [rdi+2],10
 mov rsi,rdi
 address edx,ppm_header+53
 sub rdx,rsi
 mov rdi,r14
 call write_all
 mov rsi,[rgb]
 lea rdi,[rsi+rbx*4]
 mov r15,rdi
 mov ecx,ebp
.loop:
 mov rdx,rsi
%rep 3
 movss xmm0,[rdx]
 mulss xmm0,[byte_scale]
 cvtss2si eax,xmm0
 stosb
 lea rdx,[rdx+rbp*4]
%endrep
 add rsi,4
 loop .loop
 mov rdi,r14
 mov rsi,r15
 mov edx,ebx
 call write_all
 call close_file
 restore
