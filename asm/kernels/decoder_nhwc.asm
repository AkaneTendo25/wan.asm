default rel
; Single producer, same dispatch barrier as GEMM on Linux and EFI.
section .bss
nh_fused: resd 1
nh_task: resq 1
nh_in: resq 1
nh_out: resq 1
nh_aux: resq 1
nh_count: resd 1
nh_c: resd 1
nh_hw: resd 1
nh_width: resd 1
nh_frames: resq 3
nh_weight: resq 1
nh_bias: resq 1
nh_dst: resq 1
nh_first: resd 1
nh_depth: resd 1
nh_dt: resd 1
nh_type: resd 1
nh_n: resd 1
nh_down2: resd 1
nh_input_w: resd 1
nh_input_h: resd 1

section .text
%include "kernels/winograd.asm"
; rdi source, rsi destination, rdx auxiliary pointer, ecx channels,
; r8d pixels, rax operation. Each ticket processes up to 128 pixels.
nh_run:
 mov [nh_task],rax
 mov [nh_in],rdi
 mov [nh_out],rsi
 mov [nh_aux],rdx
 mov [nh_c],ecx
 mov [nh_count],r8d
 sub rsp,8
 call run_jobs
 add rsp,8
 mov qword [nh_task],0
 ret

nh_worker:
 save
 mov r14d,[nh_c]
 mov r15,[nh_aux]
.next:
 mov eax,128
 lock xadd [ticket],eax
 cmp eax,[nh_count]
 jae .done
 mov r12d,eax
 add eax,128
 cmp eax,[nh_count]
 cmova eax,[nh_count]
 mov r13d,eax
 mov rax,r12
 imul rax,r14
 mov rbp,[nh_in]
 mov rbx,[nh_out]
 lea rbp,[rbp+rax*4]
 lea rbx,[rbx+rax*4]
 jmp [nh_task]
.done:
 restore

wv_rmsnorm:
 imul r8d,r9d
 lea rax,[nh_norm]
 jmp nh_run

nh_norm_silu:
 mov r11d,1
 jmp nh_norm.common
nh_norm:
 xor r11d,r11d
.common:
 vcvtsi2ss xmm4,xmm4,r14d
 vsqrtss xmm4,xmm4,xmm4
.pixel:
 vxorps ymm0,ymm0,ymm0
 xor eax,eax
.sum:
 vmovups ymm1,[rbp+rax*4]
 vfmadd231ps ymm0,ymm1,ymm1
 add eax,8
 cmp eax,r14d
 jb .sum
 vextractf128 xmm1,ymm0,1
 vaddps xmm0,xmm0,xmm1
 vhaddps xmm0,xmm0,xmm0
 vhaddps xmm0,xmm0,xmm0
 vsqrtss xmm0,xmm0,xmm0
 vmaxss xmm0,xmm0,[wv_eps]
 vdivss xmm0,xmm4,xmm0
 vbroadcastss ymm5,xmm0
 xor eax,eax
.scale:
 vmulps ymm1,ymm5,[rbp+rax*4]
 vmulps ymm1,ymm1,[r15+rax*4]
 test r11d,r11d
 jz .store
 ; Stable SiLU via exp(-abs(x)), keeping the result in registers.
 vmovaps ymm6,ymm1
 vbroadcastss ymm7,[abs_mask]
 vandps ymm0,ymm6,ymm7
 vxorps ymm1,ymm1,ymm1
 vsubps ymm0,ymm1,ymm0
 exp8_ps
 vbroadcastss ymm1,[wv_one]
 vaddps ymm2,ymm1,ymm0
 vblendvps ymm1,ymm1,ymm0,ymm6
 vmulps ymm1,ymm6,ymm1
 vdivps ymm1,ymm1,ymm2
.store:
 vmovups [rbx+rax*4],ymm1
 add eax,8
 cmp eax,r14d
 jb .scale
 lea rbp,[rbp+r14*4]
 lea rbx,[rbx+r14*4]
 inc r12d
 cmp r12d,r13d
 jb .pixel
 jmp nh_worker.next

; Source, destination, float count (multiple of eight).
nh_copy:
 mov ecx,8
 shr r8,3
 lea rax,[nh_copy_vectors]
 jmp nh_run

wv_add_inplace:
 xchg rdi,rsi
 mov r8d,edx
 shr r8d,3
 mov ecx,8
 lea rax,[nh_add]
 jmp nh_run

%macro nh_element 3
%1:
 vxorps ymm2,ymm2,ymm2
 sub r13,r12
 imul r13,r14
 xor eax,eax
%%loop:
 vmovups ymm0,[rbp+rax*4]
%if %2
 vaddps ymm0,ymm0,[rbx+rax*4]
%endif
%if %3
 vmaxps ymm0,ymm0,ymm2
%endif
 vmovups [rbx+rax*4],ymm0
 add eax,8
 cmp eax,r13d
 jb %%loop
 jmp nh_worker.next
%endmacro
nh_element nh_copy_vectors,0,0
nh_element nh_add,1,0
nh_element nh_relu,0,1
nh_element nh_resrelu,1,1

nh_bias_add:
 cmp r14d,3
 je .rgb
.pixel:
 xor eax,eax
.loop:
 vmovups ymm0,[r15+rax*4]
 vaddps ymm0,ymm0,[rbx+rax*4]
 vmovups [rbx+rax*4],ymm0
 add eax,8
 cmp eax,r14d
 jb .loop
 lea rbx,[rbx+r14*4]
 inc r12d
 cmp r12d,r13d
 jb .pixel
 jmp nh_worker.next
.rgb:
%rep 3
 vmovss xmm0,[r15]
 vaddss xmm0,xmm0,[rbx]
 vmovss [rbx],xmm0
 add r15,4
 add rbx,4
%endrep
 sub r15,12
 inc r12d
 cmp r12d,r13d
 jb .rgb
 jmp nh_worker.next

; [T,S,groups*C] -> [T,groups,S,C], also splits QKV.
nh_split:
 mov eax,r12d
 xor edx,edx
 div dword [nh_hw]
 mov r8d,[nh_hw]
 imul r8,r14
 imul rax,r8
 imul rax,r15
 imul rdx,r14
 add rax,rdx
 mov rdi,[nh_out]
 lea rdi,[rdi+rax*4]
 mov rax,r12
 imul rax,r15
 imul rax,r14
 mov rsi,[nh_in]
 lea rsi,[rsi+rax*4]
 mov r9d,r15d
.group:
 xor eax,eax
.copy:
 vmovups ymm0,[rsi+rax*4]
 vmovups [rdi+rax*4],ymm0
 add eax,8
 cmp eax,r14d
 jb .copy
 lea rsi,[rsi+r14*4]
 lea rdi,[rdi+r8*4]
 dec r9d
 jnz .group
 inc r12d
 cmp r12d,r13d
 jb nh_split
 jmp nh_worker.next

nh_nearest:
 mov [nh_width],edx
 imul r8d,edx
 lea rax,[nh_up]
 jmp nh_run
nh_up:
 mov eax,r12d
 xor edx,edx
 div dword [nh_width]
 lea eax,[r12*2]
 sub eax,edx
 imul rax,r14
 mov rdi,[nh_out]
 lea rdi,[rdi+rax*8]
 mov edx,[nh_width]
 imul rdx,r14
 lea rsi,[rdi+rdx*8]
 xor eax,eax
.loop:
 vmovups ymm0,[rbp+rax*4]
 vmovups [rdi],ymm0
 vmovups [rsi],ymm0
 vmovups [rdi+r14*4],ymm0
 vmovups [rsi+r14*4],ymm0
 add rdi,32
 add rsi,32
 add eax,8
 cmp eax,r14d
 jb .loop
 lea rbp,[rbp+r14*4]
 inc r12d
 cmp r12d,r13d
 jb nh_up
 jmp nh_worker.next

; TAEHV concatenation before MemBlock.
nh_pair:
 mov rdi,[nh_out]
 mov rax,r12
 imul rax,r14
 lea rdi,[rdi+rax*8]
 mov r8d,[nh_hw]
 imul r8,r14
 shl r8,2
 mov rsi,rbp
 sub rsi,r8
.pixel:
 xor eax,eax
.loop:
 vmovups ymm0,[rbp+rax*4]
 vmovups [rdi],ymm0
 vxorps ymm1,ymm1,ymm1
 cmp r12d,[nh_hw]
 jb .zero
 vmovups ymm1,[rsi+rax*4]
.zero:
 vmovups [rdi+r14*4],ymm1
 add rdi,32
 add eax,8
 cmp eax,r14d
 jb .loop
 lea rdi,[rdi+r14*4]
 lea rbp,[rbp+r14*4]
 lea rsi,[rsi+r14*4]
 inc r12d
 cmp r12d,r13d
 jb .pixel
 jmp nh_worker.next

; RGB HWC -> CHW, r15 nonzero for [-1,1] inputs.
nh_rgb:
 mov rdi,[nh_out]
 lea rdi,[rdi+r12*4]
 mov edx,[nh_count]
 shl rdx,2
 vxorps xmm3,xmm3,xmm3
 vmovss xmm4,[wv_one]
 vmovss xmm5,[wv_half]
.pixel:
 mov rsi,rdi
 mov ecx,3
.channel:
 vmovss xmm0,[rbp]
 test r15,r15
 jz .clip
 vfmadd213ss xmm0,xmm5,xmm5
.clip:
 vmaxss xmm0,xmm0,xmm3
 vminss xmm0,xmm0,xmm4
 vmovss [rsi],xmm0
 add rbp,4
 add rsi,rdx
 dec ecx
 jnz .channel
 add rdi,4
 inc r12d
 cmp r12d,r13d
 jb .pixel
 jmp nh_worker.next

; FP16 or INT8 weights. Keep dtype across the following bias lookup.
nh_tensor:
 sub rsp,8
 call tensor
 add rsp,8
 mov edx,[last_dtype]
 mov [nh_type],edx
 ret


wv_conv2d_frame:
 mov [nh_frames],rdi
 mov dword [nh_dt],1
nh_conv:
 save
 mov [nh_weight],rdx
 mov [nh_dst],rsi
 mov [nh_bias],rcx
 mov [nh_n],r9d
 cmp dword [wv_k],3
 jne .ordinary
 cmp r9d,3
 jne .internal
 cmp dword [nh_type],2
 jne .ordinary
 call nh_head
 restore
.internal:
 cmp dword [nh_down2],0
 jne .ordinary
 test r9d,15
 jnz .ordinary
 test r8d,15
 jnz .ordinary
 cmp r9d,64
 jb .ordinary
 cmp dword [nh_type],3
 jne .winograd
 call probe_vnni
 cmp dword [i8_vnni],0
 je .ordinary
.winograd:
 call wg_conv
 restore
.ordinary:
 mov qword [wg_residual],0
 mov ebp,r8d
 mov eax,[wv_k]
 imul eax,eax
 imul eax,ebp
 imul eax,[nh_dt]
 mov [nh_depth],eax
 mov r12d,[wv_h]
 imul r12d,[wv_w]
 mov r13d,r12d
 xor ebx,ebx
 cmp eax,ebp
 je .direct
 mov ecx,[nh_down2]
 mov edx,[wv_w]
 shl edx,cl
 mov [nh_input_w],edx
 mov edx,[wv_h]
 shl edx,cl
 mov [nh_input_h],edx
 mov eax,NH_FLOATS/48
 xor edx,edx
 div dword [nh_depth]
 imul r13d,eax,48
.tile:
 mov r14d,r12d
 sub r14d,ebx
 cmp r14d,r13d
 cmova r14d,r13d
 mov [nh_first],ebx
 mov [nh_c],ebp
 mov dword [nh_fused],1
 mov rdi,[wv_scratch]
 jmp .gemm
.direct:
 mov r14d,r12d
.gemm:
 mov rsi,[nh_weight]
 mov rdx,[nh_dst]
 mov ecx,r14d
 mov r8d,[nh_n]
 mov r9d,[nh_depth]
 cmp dword [nh_type],3
 je .int8
 call gemm_avx2
 jmp .advance
.int8:
 call gemm_i8
.advance:
 mov dword [nh_fused],0
 mov eax,[nh_n]
 imul rax,r14
 shl rax,2
 add [nh_dst],rax
 add ebx,r14d
 cmp ebx,r12d
 jb .tile
 mov rdx,[nh_bias]
 test rdx,rdx
 jz .done
 mov ecx,[nh_n]
 mov rax,r12
 imul rax,rcx
 shl rax,2
 mov rsi,[nh_dst]
 sub rsi,rax
 mov r8d,r12d
 lea rax,[nh_bias_add]
 call nh_run
.done:
 restore

; One row per output pixel. Null history and spatial halo are zero.
; A ticket owns all panels of 48 rows. Consume the im2col data while
; it is still local and quantize once, without nested pool dispatch.
nh_gemm_worker:
 save
.next:
 mov eax,1
 lock xadd [ticket],eax
 mov ebx,eax
 imul r12d,eax,48
 cmp r12d,[rows]
 jae .done
 lea r13d,[r12+48]
 cmp r13d,[rows]
 cmova r13d,[rows]
 mov r14d,[nh_c]
 call nh_im2col
 cmp dword [mode],3
 jne .fp
 mov eax,r12d
 mov ebp,r13d
 sub ebp,eax
 call quant_rows
 xor r15d,r15d
.i8panel:
 mov eax,ebx
 mov edx,r15d
 call int_tile
 inc r15d
 cmp r15d,[panels]
 jb .i8panel
 jmp .next
.fp:
 xor r15d,r15d
.panel:
 mov eax,ebx
 mov edx,r15d
 call fp_tile
 inc r15d
 cmp r15d,[panels]
 jb .panel
 jmp .next
.done:
 restore

nh_im2col:
 save
 mov eax,[nh_depth]
 imul rax,r12
 mov rdi,[wv_scratch]
 lea rdi,[rdi+rax*4]
 lea r15,[nh_frames]
 vxorps ymm0,ymm0,ymm0
.pixel:
 mov eax,[nh_first]
 add eax,r12d
 xor edx,edx
 div dword [wv_w]
 mov ecx,[nh_down2]
 shl eax,cl
 shl edx,cl
 mov ebp,eax
 mov ebx,edx
 xor r8d,r8d
.frame:
 mov r9,[r15+r8*8]
 mov r10d,[wv_k]
 shr r10d,1
 mov r11d,ebp
 sub r11d,r10d
.row:
 mov edx,ebx
 sub edx,r10d
.col:
 xor ecx,ecx
 test r9,r9
 jz .pad
 cmp r11d,[nh_input_h]
 jae .pad
 cmp edx,[nh_input_w]
 jae .pad
 mov eax,r11d
 imul eax,[nh_input_w]
 add eax,edx
 imul rax,r14
 lea rsi,[r9+rax*4]
 cmp r14d,3
 je .rgb
.copy:
 vmovups ymm1,[rsi+rcx*4]
 vmovups [rdi+rcx*4],ymm1
 add ecx,8
 cmp ecx,r14d
 jb .copy
 jmp .next
.rgb:
 vmovq xmm1,[rsi]
 vmovq [rdi],xmm1
 mov eax,[rsi+8]
 mov [rdi+8],eax
 jmp .next
.pad:
 cmp r14d,3
 je .rgb_pad
.vectors:
 vmovups [rdi+rcx*4],ymm0
 add ecx,8
 cmp ecx,r14d
 jb .vectors
 jmp .next
.rgb_pad:
 vmovq [rdi],xmm0
 vmovss [rdi+8],xmm0
.next:
 lea rdi,[rdi+r14*4]
 inc edx
 lea eax,[rbx+r10]
 cmp edx,eax
 jle .col
 inc r11d
 lea eax,[rbp+r10]
 cmp r11d,eax
 jle .row
 inc r8d
 cmp r8d,[nh_dt]
 jb .frame
 inc r12d
 cmp r12d,r13d
 jb .pixel
 restore

; The RGB head needs only three dot products. Unpack the three columns
; into interleaved vectors and walk NHWC rows directly, without im2col.
nh_head:
 mov [nh_depth],r8d
 mov rdi,[wv_scratch]
 mov rsi,[nh_weight]
 mov ecx,[nh_dt]
 imul ecx,r8d
 imul ecx,9
 shr ecx,3
.pack:
 xor edx,edx
.gather:
 mov eax,[rsi]
 mov [rdi+rdx*2],ax
 shr eax,16
 mov [rdi+rdx*2+32],ax
 mov ax,[rsi+4]
 mov [rdi+rdx*2+64],ax
 add rsi,32
 inc edx
 cmp edx,8
 jb .gather
%assign i 0
%rep 3
 vcvtph2ps ymm0,[rdi+i*32]
 vmovups [rdi+i*32],ymm0
%assign i i+1
%endrep
 add rdi,96
 dec ecx
 jnz .pack
 mov rsi,[nh_dst]
 mov r8d,[wv_h]
 imul r8d,[wv_w]
 mov ecx,3
 mov rdx,[nh_bias]
 lea rax,[nh_head_worker]
 jmp nh_run

nh_head_worker:
 mov r8d,[nh_depth]
 shl r8d,2
 lea r11,[nh_frames]
.pixel:
 vxorps ymm0,ymm0,ymm0
 vxorps ymm1,ymm1,ymm1
 vxorps ymm2,ymm2,ymm2
 mov eax,r12d
 xor edx,edx
 div dword [wv_w]
 mov ebp,eax
 dec ebp
 mov r9d,edx
 dec r9d
 xor r10d,r10d
 mov rdi,[wv_scratch]
.frame:
 mov rsi,[r11+r10*8]
 mov edx,ebp
.row:
 mov eax,edx
 imul eax,[wv_w]
 add eax,r9d
 movsxd rax,eax
 imul rax,r8
 add rax,rsi
 mov ecx,r9d
.col:
 test rsi,rsi
 jz .pad
 cmp edx,[wv_h]
 jae .pad
 cmp ecx,[wv_w]
 jae .pad
 lea r14,[rax+r8]
.loop:
 vmovups ymm3,[rax]
 vfmadd231ps ymm0,ymm3,[rdi]
 vfmadd231ps ymm1,ymm3,[rdi+32]
 vfmadd231ps ymm2,ymm3,[rdi+64]
 add rdi,96
 add rax,32
 cmp rax,r14
 jb .loop
 jmp .advance
.pad:
 add rax,r8
 add rdi,r8
 lea rdi,[rdi+r8*2]
.advance:
 inc ecx
 sub ecx,r9d
 cmp ecx,3
 lea ecx,[rcx+r9]
 jb .col
 inc edx
 sub edx,ebp
 cmp edx,3
 lea edx,[rdx+rbp]
 jb .row
 inc r10d
 cmp r10d,[nh_dt]
 jb .frame
 vhaddps ymm0,ymm0,ymm1
 vhaddps ymm2,ymm2,ymm2
 vhaddps ymm0,ymm0,ymm2
 vextractf128 xmm1,ymm0,1
 vaddps xmm0,xmm0,xmm1
 vmovq xmm1,[r15]
 vinsertps xmm1,xmm1,[r15+8],0x20
 vaddps xmm0,xmm0,xmm1
 vmovq [rbx],xmm0
 vextractps [rbx+8],xmm0,2
 add rbx,12
 mov r14d,3
 inc r12d
 cmp r12d,r13d
 jb .pixel
 jmp nh_worker.next
