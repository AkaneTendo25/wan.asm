default rel
section .rodata
options: db "--weights",0,"--taehv",0,"--prompt",0,"--noise",0,"--seed",0,"--dump-latent",0,"--out",0,"--threads",0,"--trace",0,"--one-step",0,"--frames",0,"--height",0,"--width",0,"--steps",0,"--shift",0,"--timesteps",0,"--dmd",0,"--vae",0,"--t5",0,"--prompt-text",0,"--dump-prompt",0,0
default_out: db "out.y4m",0
randscale: dd 0.000000059604644775390625
six: dd 6.0
section .bss
args:
arg_weights: resq 1
arg_taehv: resq 1
arg_prompt: resq 1
arg_noise: resq 1
arg_seed: resq 1
arg_dump_latent: resq 1
arg_out: resq 1
arg_threads: resq 1
arg_trace: resq 1
arg_one_step: resq 1
arg_f: resq 1
arg_h: resq 1
arg_w: resq 1
arg_steps: resq 1
arg_shift: resq 1
arg_times: resq 1
arg_dmd: resq 1
arg_vae: resq 1
arg_t5: resq 1
arg_text: resq 1
arg_dump_prompt: resq 1
rng_state: resd 1
rgb: resq 1
step_times: resd 1024
deltas: resd 1024
section .data
steps: dd 4
thousand: dq 1000.0
ten: dq 10.0
section .text
global _start:hidden
_start:
 lea r12,[rsp+16]
 lea r13,[args]
.parse:
 mov rdi,[r12]
 test rdi,rdi
 jz .run
 lea rsi,[options]
 xor ebx,ebx
.try:
 mov rdi,[r12]
.match:
 lodsb
 cmp al,[rdi]
 jne .skip
 inc rdi
 test al,al
 jnz .match
 add r12,8
 mov eax,1
 cmp ebx,9
 je .set
 cmp ebx,16
 je .set
 mov rax,[r12]
 test rax,rax
 jz fatal
 add r12,8
.set:
 mov [r13+rbx*8],rax
 jmp .parse
.skip:
 test al,al
 jz .advance
 lodsb
 jmp .skip
.advance:
 inc ebx
 cmp ebx,21
 jb .try
 jmp fatal
.run:
 mov rsi,[arg_weights]
 call map_file
 mov r15,rax
 mov r12,rdx
 xor edi,edi
 call validate
 lea rsi,[r15+16]
 lea rdi,[dim]
 mov ecx,4
 rep movsd
 add rsi,8
 mov ecx,3
 rep movsd
 mov eax,[dim]
 xor edx,edx
 div dword [heads]
 mov [hd],eax
 imul eax,[dim],6
 mov [sixdim],eax
%macro extent 2
 mov rsi,[%1]
 test rsi,rsi
 jnz %%parse
 cmp dword [r15+12],1
 je fatal
 jmp %%done
%%parse:
 call number
 test eax,eax
 jz fatal
 cmp eax,8192
 ja fatal
 mov [%2],eax
%%done:
%endmacro
 extent arg_f,frames
 extent arg_h,height
 extent arg_w,pixels_w
 mov eax,[height]
 shr eax,1
 jc fatal
 mov [grid_h],eax
 mov eax,[pixels_w]
 shr eax,1
 jc fatal
 mov [grid_w],eax
 mov eax,[frames]
 imul eax,[height]
 imul eax,[pixels_w]
 jo fatal
 cmp eax,0x3ffffff
 ja fatal
 mov [volume],eax
 imul ecx,eax,16
 mov [latent_count],ecx
 shr eax,2
 mov [seq],eax
 imul eax,[dim]
 jo fatal
 mov [elements],eax
 mov eax,[length]
 imul eax,[dim]
 jo fatal
 imul eax,4
 jo fatal
 mov [stride_kv],eax
 call schedule
 mov edi,1
 mov rsi,[arg_threads]
 test rsi,rsi
 jz .start
 call number
 mov edi,eax
.start:
 call pool_start
 buffer prompt,[length],[textdim]
 mov rsi,[arg_t5]
 test rsi,rsi
 jz .binary
 cmp qword [arg_text],0
 je fatal
 cmp qword [arg_prompt],0
 jne fatal
 call map_file
 cmp rdx,128
 jb fatal
 mov ebx,[textdim]
 cmp [rax+16],ebx
 jne fatal
 mov r13,rax
 mov r14,rdx
 mov rdi,rax
 mov rsi,rdx
 mov rdx,[arg_text]
 xor ecx,ecx
.strlen:
 cmp byte [rdx+rcx],0
 je .encode
 inc rcx
 jmp .strlen
.encode:
 mov r8,[prompt]
 mov r9d,[length]
 call umt5_encode
 test eax,eax
 jz fatal
 mov ebp,eax
 mov rdi,r13
 mov rsi,r14
 call deallocate
 mov rsi,[arg_dump_prompt]
 test rsi,rsi
 jz .buffers
 call create_file
 mov rsi,[prompt]
 imul edx,[textdim],4
 imul edx,ebp
 call write_all
 sys 3
 jmp .buffers
.binary:
 cmp qword [arg_text],0
 jne fatal
 cmp qword [arg_dump_prompt],0
 jne fatal
.buffers:
 buffer latent,[latent_count]
 ; Keep latent in region 0 across release(1), after unmapping UMT5.
 vmovdqu xmm0,[regions]
 vmovdqu xmm1,[regions+16]
 vmovdqu [regions],xmm1
 vmovdqu [regions+16],xmm0
 buffer pred,[latent_count]
 buffer tokens,[elements]
 buffer query,[elements]
 buffer key,[elements]
 buffer value,[elements]
 mov esi,[elements]
 cmp esi,[freq]
 cmovb esi,[freq]
 call reserve
 mov [normalized],rax
 mov esi,[hidden]
 imul esi,[seq]
 jo fatal
 cmp esi,[elements]
 cmovb esi,[elements]
 mov eax,[stride_kv]
 shr eax,2
 cmp esi,eax
 cmovb esi,eax
 call reserve
 mov [tmp],rax
 buffer context,[length],[dim]
 mov esi,[stride_kv]
 shr esi,1
 mov eax,[layers]
 imul rsi,rax
 call reserve
 mov [cache],rax
 buffer embedding,[dim]
 buffer mods,[sixdim]
 buffer projection,[sixdim]
 cmp qword [arg_trace],0
 je .prompt
 mov esi,[layers]
 inc esi
 mov eax,[elements]
 imul rsi,rax
 mov eax,[latent_count]
 add rsi,rax
 mov eax,[steps]
 imul rsi,rax
 jo fatal
 call reserve
 mov [trace],rax
 mov [trace_bytes],rsi
.prompt:
 cmp qword [arg_t5],0
 jne .noise
 mov rsi,[arg_prompt]
 call map_file
 mov rdi,[prompt]
 mov rsi,rax
 mov rcx,rdx
 mov rax,rdx
 xor edx,edx
 imul ebx,[textdim],4
 div rbx
 test edx,edx
 jnz fatal
 mov ebx,[length]
 cmp rax,rbx
 ja fatal
 rep movsb
.noise:
 mov rsi,[arg_noise]
 test rsi,rsi
 jz .random
 call map_file
 mov ecx,[latent_count]
 shl rcx,2
 cmp rdx,rcx
 jne fatal
 mov rsi,rax
 mov rdi,[latent]
 rep movsb
 mov eax,1337
 mov rsi,[arg_seed]
 test rsi,rsi
 jz .seed_set
 call number
.seed_set:
 mov [rng_state],eax
 jmp .pool
.random:
 mov rsi,[arg_seed]
 call number
 mov [rng_state],eax
 mov rdi,[latent]
 mov ecx,[latent_count]
 call fill_normal
.pool:
 call wan
 mov rdi,r15
 mov rsi,r12
 sys 11
 mov rsi,[arg_dump_latent]
 test rsi,rsi
 jz .trace
 call create_file
 mov rsi,[latent]
 mov edx,[latent_count]
 shl rdx,2
 call write_all
 call close_file
.trace:
 mov rsi,[arg_trace]
 test rsi,rsi
 jz .decode
 call create_file
 mov rsi,[trace]
 mov rdx,[trace_bytes]
 call write_all
 call close_file
.decode:
 cmp dword [arg_one_step],0
 jne .end
 mov edi,1
 call release
 mov rax,[arg_vae]
 test rax,rax
 jz .no_vae_arg
 mov [arg_taehv],rax
.no_vae_arg:
 cmp qword [arg_taehv],0
 jne .decoder
 cmp qword [arg_out],0
 jne fatal
 cmp qword [arg_dump_latent],0
 je fatal
 jmp .end
.decoder:
 buffer rgb,[volume],768
 mov rsi,[arg_taehv]
 call map_file
 mov r12,rax
 mov r13,rdx
 mov rdi,rax
 mov rsi,rdx
 mov rdx,[latent]
 mov ecx,[height]
 mov r8,[rgb]
 mov r9d,[pixels_w]
 mov r10d,[frames]
 call decode_impl
 mov rdi,r12
 mov rsi,r13
 sys 11
 mov rsi,[arg_out]
 test rsi,rsi
 jnz .video
 lea rsi,[default_out]
.video:
 call create_file
 mov rbx,rdi
 mov rsi,[rgb]
 imul edx,[pixels_w],8
 imul ecx,[height],8
 imul r8d,[frames],4
 sub r8d,3
 call video_rect
 mov rdi,rbx
 call close_file
.end:
 call pool_stop
 xor edi,edi
 call release
 xor edi,edi
 mov eax,60
 syscall
 ud2

create_file:
 mov rdi,-100
 mov edx,577
 mov r10d,0o644
 sys 257
 mov rdi,rax
 ret
close_file:
 mov eax,3
 syscall
 test rax,rax
 js fatal
 ret
number:
 test rsi,rsi
 jz fatal
 xor eax,eax
.digit:
 movzx edx,byte [rsi]
 sub edx,48
 cmp edx,9
 ja fatal
 imul rax,10
 add rax,rdx
 mov ecx,0xffffffff
 cmp rax,rcx
 ja fatal
 inc rsi
 cmp byte [rsi],0
 jne .digit
 ret

fill_normal:
 mov eax,[rng_state]
.sample:
 xor edx,edx
 mov ebx,12
.uniform:
 imul eax,1664525
 add eax,1013904223
 mov esi,eax
 shr esi,8
 add edx,esi
 dec ebx
 jnz .uniform
 vcvtsi2ss xmm0,xmm0,edx
 vmulss xmm0,xmm0,[randscale]
 vsubss xmm0,xmm0,[six]
 vmovss [rdi],xmm0
 add rdi,4
 dec ecx
 jnz .sample
 mov [rng_state],eax
 ret

schedule:
 push rbx
 mov rsi,[arg_times]
 test rsi,rsi
 jz .regular
 cmp qword [arg_shift],0
 jne fatal
 cmp qword [arg_steps],0
 jne fatal
 cmp qword [arg_one_step],0
 jne fatal
 lea rdi,[step_times]
 lea r8,[deltas]
 xor ecx,ecx
 mov ebx,1001
.time:
 xor eax,eax
.digits:
 movzx edx,byte [rsi]
 sub edx,48
 cmp edx,9
 ja fatal
 imul eax,10
 add eax,edx
 cmp eax,ebx
 jae fatal
 inc rsi
 cmp byte [rsi],','
 je .emit
 cmp byte [rsi],0
 jne .digits
.emit:
 test eax,eax
 jz fatal
 vcvtsi2ss xmm0,xmm0,eax
 vmovss [rdi+rcx*4],xmm0
 test ecx,ecx
 jz .first
 sub ebx,eax
 neg ebx
 vcvtsi2sd xmm0,xmm0,ebx
 vdivsd xmm0,xmm0,[thousand]
 vcvtsd2ss xmm0,xmm0,xmm0
 vmovss [r8+rcx*4-4],xmm0
.first:
 mov ebx,eax
 inc ecx
 inc rsi
 cmp byte [rsi-1],0
 jne .time
 neg ebx
 vcvtsi2sd xmm0,xmm0,ebx
 vdivsd xmm0,xmm0,[thousand]
 vcvtsd2ss xmm0,xmm0,xmm0
 vmovss [r8+rcx*4-4],xmm0
 mov [steps],ecx
 pop rbx
 ret
.regular:
 mov rsi,[arg_steps]
 test rsi,rsi
 jz .shift
 call number
 test eax,eax
 jz fatal
 cmp eax,1024
 ja fatal
 mov [steps],eax
.shift:
 vmovsd xmm3,[one]
 mov rsi,[arg_shift]
 test rsi,rsi
 jz .grid
 vxorpd xmm3,xmm3,xmm3
 vmovsd xmm4,[one]
 xor ebx,ebx
 xor ecx,ecx
.parse:
 movzx eax,byte [rsi]
 inc rsi
 cmp eax,'.'
 jne .digit
 test ebx,ebx
 jnz fatal
 inc ebx
 jmp .parse
.digit:
 sub eax,48
 cmp eax,9
 ja fatal
 inc ecx
 cmp ecx,12
 ja fatal
 vcvtsi2sd xmm0,xmm0,eax
 vfmadd132sd xmm3,xmm0,[ten]
 test ebx,ebx
 jz .next
 vmulsd xmm4,xmm4,[ten]
.next:
 cmp byte [rsi],0
 jne .parse
 vdivsd xmm3,xmm3,xmm4
 vxorpd xmm0,xmm0,xmm0
 vucomisd xmm3,xmm0
 jne .grid
 vmovsd xmm3,[one]
.grid:
 xor ecx,ecx
 lea rdi,[step_times]
 lea rsi,[deltas]
 vmovsd xmm1,[one]
.loop:
 vmulsd xmm0,xmm1,[thousand]
 vcvtsd2ss xmm0,xmm0,xmm0
 vmovss [rdi+rcx*4],xmm0
 inc ecx
 mov eax,[steps]
 sub eax,ecx
 ; sigma = shift*(N-i)/(shift*(N-i)+i)
 vcvtsi2sd xmm0,xmm0,eax
 vmulsd xmm0,xmm0,xmm3
 vcvtsi2sd xmm2,xmm2,ecx
 vaddsd xmm2,xmm2,xmm0
 vdivsd xmm0,xmm0,xmm2
 vsubsd xmm1,xmm0,xmm1
 vcvtsd2ss xmm1,xmm1,xmm1
 vmovss [rsi+rcx*4-4],xmm1
 vmovaps xmm1,xmm0
 cmp ecx,[steps]
 jb .loop
 cmp qword [arg_one_step],0
 je .done
 mov dword [steps],1
 mov dword [step_times],__float32__(500.0)
.done:
 pop rbx
 ret
