default rel
section .bss
latent: resq 1
prompt: resq 1
pred: resq 1
tokens: resq 1
tmp: resq 1
normalized: resq 1
query: resq 1
key: resq 1
value: resq 1
context: resq 1
cache: resq 1
embedding: resq 1
projection: resq 1
mods: resq 1
trace: resq 1
ck: resq 1
cv: resq 1
trace_bytes: resq 1
sixdim: resd 1
stride_kv: resd 1
section .text
%macro fetch 3-5 0,0
%ifnum %2
 mov edi,%2
%else
 lea edi,[%2]
%endif
 mov esi,%3
 mov edx,%4
 mov ecx,%5
 call tensor
 mov %1,rax
%endmacro

%macro linear 6-7 0
 fetch rsi,%3,%6,%5,2*(1-%7)
 mov rdi,[%1]
 mov rdx,[%2]
 mov ecx,%4
 mov r8d,%6
 mov r9d,%5
%if %7
 call gemm32
%else
 cmp dword [last_dtype],3
 je %%i8
 call gemm_avx2
 jmp %%after_gemm
%%i8:
 call gemm_i8
%%after_gemm:
%endif
 fetch rbx,%3+1,%6
 mov rdi,[%2]
 mov rdx,rbx
 mov r8d,%4
 mov r9d,%6
 call add_bias
%endmacro

%macro act 3
 mov rdi,[%1]
 mov esi,%2
 mov edx,%3
 call activation
%endmacro

%macro rms 3
 fetch rbx,%2,[dim]
 mov rdi,[%1]
 mov rsi,rdi
 mov rdx,rbx
 xor ecx,ecx
 mov r8d,%3
 mov r9d,1
 call norm
%endmacro

%macro normalize 2
 ; affine ID or 0, modulation offset
%ifnidn %1,0
 fetch rbx,%1,[dim]
 fetch rcx,%1+1,[dim]
 mov rdx,rbx
%else
 xor ecx,ecx
 xor edx,edx
%endif
 mov rdi,[tokens]
 mov rsi,[normalized]
 mov r8d,[seq]
 xor r9d,r9d
 call norm
%ifidn %1,0
 mov rdi,[normalized]
 mov rsi,rdi
 imul eax,[dim],%2*4
 mov rdx,[mods]
 add rdx,rax
 xor ecx,ecx
 call combine
%endif
%endmacro

%macro residual 1
 mov rdi,[tokens]
 mov rsi,[tmp]
%if %1
 imul eax,[dim],%1*4
 mov rdx,[mods]
 add rdx,rax
%else
 xor edx,edx
%endif
 mov ecx,1
 call combine
%endmacro

%macro snapshot 2
 mov rsi,[%1]
 test r14,r14
 jz %%skip
 mov rdi,r14
 mov ecx,%2
 rep movsd
 mov r14,rdi
%%skip:
%endmacro

%macro attend 3
 mov rdi,[query]
 mov rsi,[%1]
 mov rdx,[%2]
 mov rcx,[normalized]
 mov r8d,%3
 mov r9d,[hd]
 call attention
%endmacro

%macro block 1
 fetch rbx,%1,[sixdim]
 mov rdi,[mods]
 mov rsi,[projection]
 imul eax,[sixdim],4
%%modulate:
 sub eax,32
 vmovups ymm0,[rbx+rax]
 vaddps ymm0,ymm0,[rsi+rax]
 vmovups [rdi+rax],ymm0
 jnz %%modulate
 normalize 0,0
 linear normalized,query,%1+1,[seq],[dim],[dim]
 linear normalized,key,%1+3,[seq],[dim],[dim]
 linear normalized,value,%1+5,[seq],[dim],[dim]
 rms query,%1+9,[seq]
 rms key,%1+10,[seq]
 mov rdi,[query]
 mov esi,[hd]
 call rope
 mov rdi,[key]
 mov esi,[hd]
 call rope
 attend key,value,[seq]
 linear normalized,tmp,%1+7,[seq],[dim],[dim]
 residual 2
 normalize %1+11,0
 linear normalized,query,%1+13,[seq],[dim],[dim]
 rms query,%1+21,[seq]
 attend ck,cv,[length]
 linear normalized,tmp,%1+19,[seq],[dim],[dim]
 residual 0
 normalize 0,3
 linear normalized,tmp,%1+23,[seq],[dim],[hidden]
 mov esi,[hidden]
 imul esi,[seq]
 act tmp,esi,3
 linear tmp,normalized,%1+25,[seq],[hidden],[dim]
 mov rdi,[tokens]
 mov rsi,[normalized]
 imul eax,[dim],20
 mov rdx,[mods]
 add rdx,rax
 mov ecx,1
 call combine
 snapshot tokens,[elements]
%ifdef UEFI
 call uefi_progress_tick
%endif
%endmacro

%macro cache_text 1
 linear context,ck,%1+15,[length],[dim],[dim]
 rms ck,%1+22,[length]
 linear context,cv,%1+17,[length],[dim],[dim]
%endmacro


%macro each_layer 1
 mov ebp,1000
 mov rax,[cache]
 mov [ck],rax
%%loop:
 mov eax,[stride_kv]
 add rax,[ck]
 mov [cv],rax
 %1 rbp
 mov eax,[stride_kv]
 add rax,[cv]
 mov [ck],rax
 add ebp,64
 imul eax,[layers],64
 add eax,1000
 cmp ebp,eax
 jb %%loop
%endmacro

wan:
 save
 mov r14,[trace]
 linear prompt,tmp,2,[length],[textdim],[dim]
 mov esi,[length]
 imul esi,[dim]
 act tmp,esi,3
 linear tmp,context,4,[length],[dim],[dim]
 each_layer cache_text
 xor r13d,r13d
.step:
 mov rdi,[latent]
 mov rsi,[tmp]
 xor edx,edx
 call patch
 linear tmp,tokens,0,[seq],64,[dim]
 snapshot tokens,[elements]
 mov rdi,[normalized]
 lea rax,[step_times]
 mov esi,[rax+r13*4]
 mov edx,[freq]
 shr edx,1
 call sinusoidal_float
 linear normalized,tmp,6,1,[freq],[dim],1
 act tmp,[dim],2
 linear tmp,embedding,8,1,[dim],[dim],1
 mov rdi,[tmp]
 mov rsi,[embedding]
 mov ecx,[dim]
 rep movsd
 act tmp,[dim],2
 linear tmp,projection,10,1,[dim],[sixdim],1
 each_layer block
 imul esi,[dim],2
 fetch rbx,12,esi
 mov rdi,[mods]
 mov rsi,[embedding]
 imul eax,[dim],4
 lea rdx,[rbx+rax]
 lea rcx,[rdi+rax]
.head:
 sub eax,32
 vmovups ymm0,[rsi+rax]
 vaddps ymm1,ymm0,[rbx+rax]
 vaddps ymm2,ymm0,[rdx+rax]
 vmovups [rdi+rax],ymm1
 vmovups [rcx+rax],ymm2
 jnz .head
 normalize 0,0
 linear normalized,tmp,13,[seq],[dim],64
 snapshot tmp,[latent_count]
 mov rdi,[tmp]
 mov rsi,[pred]
 mov edx,1
 call patch
 cmp qword [arg_one_step],0
 jz .euler
 mov rdi,[latent]
 mov rsi,[pred]
 mov ecx,[latent_count]
 rep movsd
 jmp .done
.euler:
 cmp qword [arg_dmd],0
 jnz .dmd
 mov rdi,[latent]
 mov rsi,[pred]
 lea rax,[deltas]
 vbroadcastss ymm0,[rax+r13*4]
 mov eax,[latent_count]
 shl rax,2
.update:
 sub rax,32
 vmovups ymm1,[rsi+rax]
 vfmadd213ps ymm1,ymm0,[rdi+rax]
 vmovups [rdi+rax],ymm1
 jnz .update
 jmp .next_step
.dmd:
 lea rax,[step_times]
 vcvtss2sd xmm0,[rax+r13*4]
 vdivsd xmm0,xmm0,[thousand]
 vcvtsd2ss xmm1,xmm1,xmm0
 vxorps xmm2,xmm2,xmm2
 vsubss xmm1,xmm2,xmm1
 vbroadcastss ymm0,xmm1
 mov rdi,[latent]
 mov rsi,[pred]
 mov eax,[latent_count]
 shl rax,2
.dmd_x0:
 sub rax,32
 vmovups ymm1,[rsi+rax]
 vfmadd213ps ymm1,ymm0,[rdi+rax]
 vmovups [rdi+rax],ymm1
 jnz .dmd_x0
%ifdef UEFI
 mov edi,r13d
 call uefi_step_preview
%endif
 lea eax,[r13d+1]
 cmp eax,[steps]
 je .next_step
 mov rdi,[pred]
 mov ecx,[latent_count]
 call fill_normal
 lea rax,[step_times]
 vcvtss2sd xmm0,[rax+r13*4+4]
 vdivsd xmm0,xmm0,[thousand]
 vmovsd xmm1,[one]
 vsubsd xmm1,xmm1,xmm0
 vcvtsd2ss xmm0,xmm0,xmm0
 vcvtsd2ss xmm1,xmm1,xmm1
 vbroadcastss ymm0,xmm0
 vbroadcastss ymm1,xmm1
 mov rdi,[latent]
 mov rsi,[pred]
 mov eax,[latent_count]
 shl rax,2
.dmd_noise:
 sub rax,32
 vmovups ymm2,[rdi+rax]
 vmulps ymm2,ymm2,ymm1
 vfmadd231ps ymm2,ymm0,[rsi+rax]
 vmovups [rdi+rax],ymm2
 jnz .dmd_noise
.next_step:
 inc r13d
 cmp r13d,[steps]
 jnz .step
.done:
 restore
