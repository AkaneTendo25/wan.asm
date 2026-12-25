; Pure x86-64 NASM (AVX2 + FMA + F16C) 3D Causal Wan2.1_VAE Decoder
; Supports WANASM01 kind=4 (WanVAE Tiny) and kind=5 (official Wan2.1_VAE).
; Output contract matches decode_impl: planar TCHW FP32 [4*F-3, 3, 8*H, 8*W] in [0, 1].
default rel

section .rodata
align 16
wv_eps:  dd 1.0e-12
wv_half: dd 0.5
wv_one:  dd 1.0

; 32 CausalConv3d feat_cache slot descriptors: (ch_code, sp_shift)
; ch_code: 0 -> 16 (z_dim), 1 -> dim, 2 -> 2*dim, 4 -> 4*dim
; sp_shift: 0 -> 1x (H*W), 2 -> 4x (2H*2W), 4 -> 16x (4H*4W), 6 -> 64x (8H*8W)
wv_cache_spec:
 db 0,0                             ;  0: conv1
 db 4,0, 4,0                        ;  1..2: middle.0
 db 4,0, 4,0                        ;  3..4: middle.2
 db 4,0, 4,0, 4,0, 4,0, 4,0, 4,0    ;  5..10: upsamples.0,1,2
 db 4,0                             ; 11: upsamples.3.time_conv
 db 2,2, 4,2                        ; 12..13: upsamples.4 (2d->4d)
 db 4,2, 4,2, 4,2, 4,2              ; 14..17: upsamples.5,6
 db 4,2                             ; 18: upsamples.7.time_conv
 db 2,4, 2,4, 2,4, 2,4, 2,4, 2,4    ; 19..24: upsamples.8,9,10
 db 1,6, 1,6, 1,6, 1,6, 1,6, 1,6    ; 25..30: upsamples.12,13,14
 db 1,6                             ; 31: head.2

section .bss
alignb 8
wv_a:          resq 1
wv_b:          resq 1
wv_c:          resq 1
wv_stage:      resq 1
wv_scratch:    resq 1
wv_cache_slab: resq 1
wv_in_ptr:     resq 1
wv_out_ptr:    resq 1
wv_scale_mean: resq 1
wv_scale_std:  resq 1
wv_conv2_type: resd 1
wv_conv2_w:    resq 1
wv_conv2_b:    resq 1
wv_cache_ptr:  resq 32
wv_recent:     resq 32
wv_spare:      resq 2
wv_cache_len:  resd 32
wv_dim:        resd 1
wv_2d:         resd 1
wv_4d:         resd 1
wv_8d:         resd 1
wv_lat_h:      resd 1
wv_lat_w:      resd 1
wv_lat_f:      resd 1
wv_h:          resd 1
wv_w:          resd 1
wv_t:          resd 1
wv_k:          resd 1
wv_stage_t:    resd 1
wv_saved_used: resd 1

section .text

; ----------------------------------------------------------------------------
%include "kernels/decoder_nhwc.asm"

; One [O,3,k,k,C] matrix and one GEMM per spatial tile.
wv_conv3d_causal:
 save
 mov rbp, rsp
 sub rsp, 192
 mov [rbp-8], rdi          ; src
 mov [rbp-16], rsi         ; dst
 mov [rbp-20], edx         ; base_id
 mov [rbp-24], ecx         ; Cin
 mov [rbp-28], r8d         ; Cout
 mov [rbp-32], r9d         ; slot

 ; K = Cin * k * k
 mov eax, [wv_k]
 imul eax, eax
 imul eax, ecx
 mov r12d, eax             ; K

 mov edi,[rbp-20]
 mov esi,[rbp-28]
 imul edx,r12d,3
 mov ecx,2
 call nh_tensor
 mov [rbp-56],rax

 mov edi, [rbp-20]
 add edi, 3
 mov esi, [rbp-28]
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov [rbp-64], rax         ; B

 ; Compute frame sizes
 mov eax, [wv_h]
 imul eax, [wv_w]
 mov [rbp-96], rax         ; HW
 mov rcx, rax
 mov edx, [rbp-24]
 imul rcx, rdx
 mov [rbp-88], rcx         ; in_ffloats = Cin * HW
 shl rcx, 2
 mov [rbp-72], rcx         ; in_fbytes
 mov rcx, rax
 mov edx, [rbp-28]
 imul rcx, rdx
 shl rcx, 2
 mov [rbp-80], rcx         ; out_fbytes

 ; Build virtual frame pointer array ptrs[0..T+1] at [rbp-160]
 mov eax, [rbp-32]         ; slot
 lea r8, [wv_cache_ptr]
 mov r13, [r8 + rax*8]     ; cache_ptr
 lea r9, [wv_cache_len]
 mov r14d, [r9 + rax*4]    ; old cache_len (0=None, 1=1f, 2=2f, 3=Rep)

 xor eax, eax
 mov [rbp-160], rax        ; ptrs[0] = NULL
 mov [rbp-152], rax        ; ptrs[1] = NULL
 cmp dword [rbp-32],19
 jb .early
 test r14d,r14d
 jz .fill_in_ptrs
 mov eax,[rbp-32]
 lea r8,[wv_recent]
 mov rax,[r8+rax*8]
 mov [rbp-152],rax
 cmp r14d,2
 jb .fill_in_ptrs
 mov [rbp-160],r13
 jmp .fill_in_ptrs
.early:
 cmp r14d, 1
 jne .chk_len2
 mov [rbp-152], r13        ; ptrs[1] = cache[0]
 jmp .fill_in_ptrs
.chk_len2:
 cmp r14d, 4
 jne .linear
 mov [rbp-152], r13
 mov rax, r13
 add rax, [rbp-72]
 mov [rbp-160], rax
 jmp .fill_in_ptrs
.linear:
 cmp r14d, 2
 jne .fill_in_ptrs
 mov [rbp-160], r13        ; ptrs[0] = cache[0]
 mov rax, r13
 add rax, [rbp-72]
 mov [rbp-152], rax        ; ptrs[1] = cache[1]

.fill_in_ptrs:
 mov rax, [rbp-8]          ; src
 mov ecx, [wv_t]
 xor edx, edx
.fip:
 mov [rbp-144 + rdx*8], rax
 add rax, [rbp-72]
 inc edx
 cmp edx, ecx
 jb .fip

 ; Output frame loop ti = 0..T-1
 xor ebx, ebx
.out_t:
 cmp ebx, [wv_t]
 jae .update_cache
 mov rax, rbx
 imul rax, [rbp-80]
 add rax, [rbp-16]
 mov [rbp-104], rax        ; dst_t

 mov rsi,rax
 vmovdqu xmm0,[rbp-160+rbx*8]
 vmovdqu [nh_frames],xmm0
 mov rax,[rbp-144+rbx*8]
 mov [nh_frames+16],rax
 mov dword [nh_dt],3
 mov rdx,[rbp-56]
 mov rcx,[rbp-64]
 mov r8d,[rbp-24]
 mov r9d,[rbp-28]
 call nh_conv
 inc ebx
 jmp .out_t

 ; Update feat_cache[slot] from untouched src
.update_cache:
 ; Two-entry ring. State 2 is chronological, 4 is reversed.
 ; Overwrite only the older frame after all consumers have finished.
 mov ecx,[rbp-32]
 lea r9,[wv_cache_len]
 mov rdi,[rbp-8]
 cmp ecx,19
 jb .copy_history
 ; The last two stages consume one frame per call. Recycle the oldest
 ; input as the next normalization destination at this resolution.
 xor eax,eax
 cmp ecx,25
 setae al
 lea r8,[wv_spare]
 mov [r8+rax*8],r13
 lea r8,[wv_recent]
 mov rax,[r8+rcx*8]
 mov [r8+rcx*8],rdi
 lea r8,[wv_cache_ptr]
 mov [r8+rcx*8],rax
 cmp r14d,2
 jae .done
 inc dword [r9+rcx*4]
 jmp .done
.copy_history:
 mov rsi,r13
 mov r8,[rbp-88]
 mov eax,[wv_t]
 cmp eax,2
 jb .one
 sub eax,2
 imul rax,[rbp-72]
 add rdi,rax
 add r8,r8
 mov dword [r9+rcx*4],2
 jmp .copy
.one:
 mov dword [r9+rcx*4],1
 test r14d,r14d
 jz .copy
 ; State 3 (first temporal upsample) has a zero-filled first slot.
 mov dword [r9+rcx*4],2
 cmp r14d,2
 je .flip
 add rsi,[rbp-72]
 jmp .copy
.flip:
 mov dword [r9+rcx*4],4
.copy:
 call nh_copy

.done:
 mov rsp, rbp
 restore

; ----------------------------------------------------------------------------
 ; eax = history slot. Return the convolution input in rdi.
wv_rms_silu:
 cmp eax,19
 jb .run
 mov rsi,[wv_spare]
 cmp eax,25
 cmovae rsi,[wv_spare+8]
.run:
 imul r8d,r9d
 lea rax,[nh_norm_silu]
 sub rsp,8
 call nh_run
 add rsp,8
 mov rdi,[nh_out]
 ret

; wv_resblock(edi=base_id, esi=in_c, edx=out_c, ecx=cache_slot)
; Operates on [wv_a] in-place (uses [wv_b], [wv_c]). r15 = .wbin.
; ----------------------------------------------------------------------------
wv_resblock:
 save
 mov rbp, rsp
 sub rsp, 64
 mov [rbp-4], edi          ; base_id
 mov [rbp-8], esi          ; in_c
 mov [rbp-12], edx         ; out_c
 mov [rbp-16], ecx         ; slot
 mov eax, [wv_h]
 imul eax, [wv_w]
 mov [rbp-20], eax         ; HW

 ; 1. Normalize and activate wv_a for the first convolution
 mov edi, [rbp-4]
 mov esi, [rbp-8]
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov rdi, [wv_a]
 mov rsi, [wv_b]
 mov rdx, rax
 mov ecx, [rbp-8]
 mov r8d, [rbp-20]
 mov r9d, [wv_t]
 mov eax,[rbp-16]
 call wv_rms_silu
 mov dword [wv_k], 3
 mov rsi, [wv_c]
 mov edx, [rbp-4]
 inc edx
 mov ecx, [rbp-8]
 mov r8d, [rbp-12]
 mov r9d, [rbp-16]
 call wv_conv3d_causal

 ; 3. Normalize and activate wv_c for the second convolution
 mov edi, [rbp-4]
 add edi, 5
 mov esi, [rbp-12]
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov rdi, [wv_c]
 mov rsi, [wv_c]
 mov rdx, rax
 mov ecx, [rbp-12]
 mov r8d, [rbp-20]
 mov r9d, [wv_t]
 mov eax,[rbp-16]
 inc eax
 call wv_rms_silu
 mov dword [wv_k], 3
 mov rsi, [wv_b]
 mov edx, [rbp-4]
 add edx, 6
 mov ecx, [rbp-12]
 mov r8d, [rbp-12]
 mov r9d, [rbp-16]
 inc r9d
 ; Late blocks have an identity shortcut and one independently stored
 ; normalized frame. Winograd can accumulate directly into wv_a.
 cmp r9d,19
 jb .second
 mov rax,[wv_a]
 mov [wg_residual],rax
.second:
 call wv_conv3d_causal
 cmp qword [wg_residual],0
 je .separate
 mov qword [wg_residual],0
 mov rsp,rbp
 restore
.separate:
 ; 5. Shortcut + residual add -> wv_a
 mov eax, [rbp-8]
 cmp eax, [rbp-12]
 je .id_shortcut

 ; 1x1 shortcut conv: wv_a -> wv_c (per frame), then wv_a = wv_c + wv_b
 mov edi, [rbp-4]
 add edi, 10
 mov esi, [rbp-12]
 mov edx, [rbp-8]
 mov ecx, 2
 call nh_tensor
 mov [rbp-32], rax         ; W_sc

 mov edi, [rbp-4]
 add edi, 11
 mov esi, [rbp-12]
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov [rbp-40], rax         ; B_sc

 mov eax, [rbp-8]
 imul eax, [rbp-20]
 shl rax, 2
 mov [rbp-48], rax         ; in_fbytes
 mov eax, [rbp-12]
 imul eax, [rbp-20]
 shl rax, 2
 mov [rbp-56], rax         ; out_fbytes

 mov dword [wv_k], 1
 xor ebx, ebx
.sc_loop:
 cmp ebx, [wv_t]
 jae .sc_done
 mov rax, rbx
 imul rax, [rbp-48]
 mov rdi, [wv_a]
 add rdi, rax
 mov rax, rbx
 imul rax, [rbp-56]
 mov rsi, [wv_c]
 add rsi, rax
 mov rdx, [rbp-32]
 mov rcx, [rbp-40]
 mov r8d, [rbp-8]
 mov r9d, [rbp-12]
 call wv_conv2d_frame
 inc ebx
 jmp .sc_loop

.sc_done:
 ; Swap wv_a <-> wv_c so wv_a holds shortcut output
 mov rax, [wv_a]
 mov rdx, [wv_c]
 mov [wv_a], rdx
 mov [wv_c], rax

.id_shortcut:
 mov rdi, [wv_a]
 mov rsi, [wv_b]
 mov eax, [rbp-12]
 mov ecx, [rbp-20]
 imul rax, rcx
 mov ecx, [wv_t]
 imul rax, rcx
 mov rdx, rax
 call wv_add_inplace

 mov rsp, rbp
 restore

; ----------------------------------------------------------------------------
; wv_attention: decoder.middle.1 (1-head FlashAttention-2, C=4*dim, T=1)
; Operates on [wv_a] in-place. r15 = .wbin.
; ----------------------------------------------------------------------------
wv_attention:
 save
 mov rbp, rsp
 sub rsp, 64
 mov ebx, [wv_4d]          ; C = 4 * dim
 mov eax, [wv_h]
 imul eax, [wv_w]
 mov r12d, eax             ; S = H * W

 ; 1. RMS_norm(gamma=20): wv_a -> wv_b
 mov edi, 20
 mov esi, ebx
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov rdi, [wv_a]
 mov rsi, [wv_b]
 mov rdx, rax
 mov ecx, ebx
 mov r8d, r12d
 mov r9d, 1
 call wv_rmsnorm

 ; 2. to_qkv (1x1 conv C -> 3*C): wv_b -> wv_c
 imul r13d, ebx, 3         ; 3*C
 mov edi, 21
 mov esi, r13d
 mov edx, ebx
 mov ecx, 2
 call nh_tensor
 mov [rbp-8], rax
 mov edi, 22
 mov esi, r13d
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov dword [wv_k], 1
 mov rdi, [wv_b]
 mov rsi, [wv_c]
 mov rdx, [rbp-8]
 mov rcx, rax
 mov r8d, ebx
 mov r9d, r13d
 call wv_conv2d_frame

 ; Split contiguous QKV vectors for attention.
 mov [nh_hw],r12d
 mov r14,rbx
 imul r14,r12
 shl r14,2
 mov rdi,[wv_c]
 mov rsi,[wv_b]
 mov edx,3
 mov ecx,ebx
 mov r8d,r12d
 lea rax,[nh_split]
 call nh_run

 ; 4. FlashAttention-2 (heads=1, seq=S, kv_len=S, hd=C): wv_b(Q,K,V) -> wv_c(O)
 mov eax, [heads]
 mov [rbp-16], eax
 mov eax, [seq]
 mov [rbp-20], eax
 mov dword [heads], 1
 mov [seq], r12d

 mov rdi, [wv_b]           ; Q
 lea rsi, [rdi + r14]      ; K
 lea rdx, [rdi + r14*2]    ; V
 mov rcx, [wv_c]           ; O
 mov r8d, r12d             ; kv_len = S
 mov r9d, ebx              ; hd = C
 call attention

 mov eax, [rbp-16]
 mov [heads], eax
 mov eax, [rbp-20]
 mov [seq], eax

 ; 6. proj (1x1 conv C -> C): wv_b -> wv_c
 mov edi, 23
 mov esi, ebx
 mov edx, ebx
 mov ecx, 2
 call nh_tensor
 mov [rbp-8], rax
 mov edi, 24
 mov esi, ebx
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov dword [wv_k], 1
 mov rdi, [wv_c]
 mov rsi, [wv_b]
 mov rdx, [rbp-8]
 mov rcx, rax
 mov r8d, ebx
 mov r9d, ebx
 call wv_conv2d_frame

 ; 7. Residual add: wv_a += wv_c
 mov rdi, [wv_a]
 mov rsi, [wv_b]
 mov rax, rbx
 imul rax, r12
 mov rdx, rax
 call wv_add_inplace

 mov rsp, rbp
 restore

; ----------------------------------------------------------------------------
; wv_upsample(edi=base_id, esi=in_c, edx=out_c, ecx=is_3d, r8d=slot, r9=dst_buf)
; Reads [wv_a], writes upsampled [T_new, out_c, 2*H, 2*W] to dst_buf.
; Updates [wv_t] (if 3d and active), [wv_h] *= 2, [wv_w] *= 2. r15 = .wbin.
; ----------------------------------------------------------------------------
wv_upsample:
 save
 mov rbp, rsp
 sub rsp, 96
 mov [rbp-4], edi          ; base_id
 mov [rbp-8], esi          ; in_c
 mov [rbp-12], edx         ; out_c
 mov [rbp-16], ecx         ; is_3d
 mov [rbp-20], r8d         ; slot
 mov [rbp-32], r9          ; dst_buf

 mov rax, [wv_a]
 mov [rbp-40], rax         ; src_base

 ; Optional temporal upsample3d
 test ecx, ecx
 jz .spatial
 lea r10, [wv_cache_len]
 mov eax, [r10 + r8*4]
 test eax, eax
 jnz .do_time_conv
 ; First chunk (i=0): mark slot as 'Rep' (3) and skip time_conv
 mov dword [r10 + r8*4], 3
 jmp .spatial

.do_time_conv:
 mov dword [wv_k], 1
 mov rdi, [wv_a]
 mov rsi, [wv_b]
 mov edx, [rbp-4]
 add edx, 2                ; time_conv base = base_id + 2
 mov ecx, [rbp-8]          ; in_c
 mov r8d, ecx
 shl r8d, 1                ; 2 * in_c
 mov r9d, [rbp-20]         ; slot
 call wv_conv3d_causal
 ; Split time channels into the buffer distinct from spatial output.
 mov rdi,[wv_b]
 mov rsi,[wv_a]
 cmp rsi,[rbp-32]
 cmove rsi,[wv_stage]
 mov [rbp-40],rsi
 mov edx,2
 mov ecx,[rbp-8]
 mov r8d,[wv_h]
 imul r8d,[wv_w]
 mov [nh_hw],r8d
 imul r8d,[wv_t]
 lea rax,[nh_split]
 call nh_run
 shl dword [wv_t], 1

.spatial:
 ; Fetch resample.1 (3x3 Conv2d in_c -> out_c)
 mov edi, [rbp-4]
 mov esi, [rbp-12]
 mov edx, [rbp-8]
 imul edx, 9
 mov ecx, 2
 call nh_tensor
 mov [rbp-48], rax         ; W_res

 mov edi, [rbp-4]
 inc edi
 mov esi, [rbp-12]
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov [rbp-56], rax         ; B_res

 ; Compute old/new spatial dims and frame byte strides
 mov r12d, [wv_h]          ; old_h
 mov r13d, [wv_w]          ; old_w
 mov eax, r12d
 imul eax, r13d
 mov edx, [rbp-8]
 imul rax, rdx
 shl rax, 2
 mov [rbp-64], rax         ; in_fbytes

 lea eax, [r12d*2]
 mov [wv_h], eax           ; new_h = 2 * old_h
 lea ecx, [r13d*2]
 mov [wv_w], ecx           ; new_w = 2 * old_w
 imul eax, ecx
 mov edx, [rbp-12]
 imul rax, rdx
 shl rax, 2
 mov [rbp-72], rax         ; out_fbytes

 ; Upsample 1 frame at a time into [wv_c] (nearest 2x) -> dst_buf (3x3 conv)
 xor ebx, ebx
.tf:
 cmp ebx, [wv_t]
 jae .done
 mov rax, rbx
 imul rax, [rbp-64]
 mov rdi, [rbp-40]
 add rdi, rax              ; src_f
 mov rsi, [wv_c]
 mov edx, r13d             ; old_w
 mov ecx, [rbp-8]          ; planes = in_c
 mov r8d, r12d             ; old_h
 call nh_nearest

 mov rax, rbx
 imul rax, [rbp-72]
 mov rsi, [rbp-32]
 add rsi, rax              ; dst_f
 mov rdi, [wv_c]
 mov rdx, [rbp-48]
 mov rcx, [rbp-56]
 mov r8d, [rbp-8]
 mov r9d, [rbp-12]
 mov dword [wv_k], 3
 call wv_conv2d_frame

 inc ebx
 jmp .tf

.done:
 mov rsp, rbp
 restore

; ----------------------------------------------------------------------------
; wan_vae_decode_impl
; Called directly from decode_impl when (kind & -2) == 4.
; Inputs: rdi=wbin, rsi=bytes, rdx=latent[16,F,H,W], ecx=H, r8=out_rgb, r9d=W, r10d=F
; ----------------------------------------------------------------------------
wan_vae_decode_impl:
 save
 mov r15, rdi              ; .wbin base
 mov [wv_in_ptr], rdx
 mov [wv_lat_h], ecx
 mov [wv_out_ptr], r8
 mov [wv_lat_w], r9d
 mov [wv_lat_f], r10d

 ; Validate WANASM01 Wan2.1_VAE header & all 110 tensors
 mov rax, rdi
 mov rdx, rsi
 mov edi, 4
 call validate

 mov eax, [used]
 mov [wv_saved_used], eax

 ; Validate spatial/temporal extents
 mov eax, [wv_lat_h]
 test eax, eax
 jz fatal
 mov ecx, [wv_lat_w]
 test ecx, ecx
 jz fatal
 imul rax, rcx
 jo fatal
 cmp rax, 0x1ffffff
 ja fatal
 mov r12, rax              ; r12 = lat_h * lat_w (hw)

 mov eax, [wv_lat_f]
 test eax, eax
 jz fatal
 mov rcx, r12
 imul rcx, rax
 jo fatal
 cmp rcx, 0x3ffffff
 ja fatal

 ; Read base channel dim from header [+20]
 mov eax, [r15 + 20]
 mov [wv_dim], eax
 lea ecx, [eax*2]
 mov [wv_2d], ecx
 lea ecx, [eax*4]
 mov [wv_4d], ecx
 lea ecx, [eax*8]
 mov [wv_8d], ecx

 ; Allocate 4 working buffers of 128 * dim * hw floats each
 mov rsi, r12
 imul rsi, rax
 jo fatal
 shl rsi, 7                ; 128 * dim * hw
 jo fatal
 mov r13, rsi
 call reserve
 mov [wv_a], rax
 mov rsi, r13
 call reserve
 mov [wv_b], rax
 mov rsi, r13
 call reserve
 mov [wv_c], rax
 mov rsi, r13
 call reserve
 mov [wv_stage], rax

 mov esi,[wv_4d]
 imul esi,esi
 imul esi,3
 call wg_reserve
 mov esi,WG_FLOATS
 call reserve
 mov [wv_scratch], rax

 ; Two frames per slot plus one rotating frame for each late stage.
 mov eax, [wv_dim]
 imul rax, 1576 + 32 + 64
 add rax, 32
 imul rax, r12
 jo fatal
 mov rsi, rax
 call reserve
 mov [wv_cache_slab], rax

 ; Partition slab into 32 slot pointers and zero all cache lengths
 mov rdx, rax              ; running byte ptr
 lea rsi, [wv_cache_spec]
 lea rdi, [wv_cache_ptr]
 lea r8, [wv_cache_len]
 xor ecx, ecx
.init_cache:
 mov [rdi + rcx*8], rdx
 mov dword [r8 + rcx*4], 0
 movzx eax, byte [rsi + rcx*2]      ; ch_code (0->16, 1->d, 2->2d, 4->4d)
 test eax, eax
 jnz .ch_mul
 mov eax, 16
 jmp .ch_done
.ch_mul:
 imul eax, [wv_dim]
.ch_done:
 movzx r9d, byte [rsi + rcx*2 + 1]  ; sp_shift (0,2,4,6)
 mov r10, r12
 push rcx
 mov ecx, r9d
 shl r10, cl               ; spatial = hw << sp_shift
 pop rcx
 imul rax, r10             ; floats for 1 frame
 lea r11,[wv_recent]
 lea r10,[rdx+rax*4]
 mov [r11+rcx*8],r10
 lea rdx,[rdx+rax*8]
 inc ecx
 cmp ecx, 32
 jb .init_cache
 mov [wv_spare],rdx
 mov eax,[wv_dim]
 imul rax,r12
 shl rax,7
 add rdx,rax
 mov [wv_spare+8],rdx

 ; Fetch global tensors (scale_mean, scale_std, conv2.weight, conv2.bias)
 xor edi, edi
 mov esi, 16
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov [wv_scale_mean], rax

 mov edi, 1
 mov esi, 16
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov [wv_scale_std], rax

 mov edi, 2
 mov esi, 16
 mov edx, 16
 mov ecx, 2
 call nh_tensor
 mov [wv_conv2_w], rax
 mov [wv_conv2_type],edx

 mov edi, 3
 mov esi, 16
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov [wv_conv2_b], rax

 ; ==========================================================================
 ; Main temporal chunk loop: chunk_i = 0 .. F - 1
 ; ==========================================================================
 xor r14d, r14d            ; chunk_i
.chunk_loop:
 cmp r14d, [wv_lat_f]
 jae .all_done

 ; 1. Gather latent[:, chunk_i, :, :] [16, H, W] into wv_b and denormalize: z * std + mean
 mov rdi, [wv_b]
 mov r8, [wv_scale_std]
 mov r9, [wv_scale_mean]
 mov r10d, [wv_lat_f]
 imul r10, r12
 shl r10, 2                ; stride between channels in CTHW = F * hw * 4
 mov rax, r14
 imul rax, r12
 shl rax, 2
 add rax, [wv_in_ptr]      ; &latent[0, chunk_i, 0, 0]
 xor edx,edx
.pixel:
 mov rsi,rax
 xor ecx,ecx
.channel:
 vmovss xmm0,[rsi]
 vmovss xmm1,[r8+rcx*4]
 vfmadd213ss xmm0,xmm1,[r9+rcx*4]
 vmovss [rdi+rcx*4],xmm0
 add rsi,r10
 inc ecx
 cmp ecx,16
 jb .channel
 add rdi,64
 add rax,4
 inc edx
 cmp edx,r12d
 jb .pixel

 ; 2. conv2 (1x1, 16 -> 16): wv_b -> wv_a
 mov eax, [wv_lat_h]
 mov [wv_h], eax
 mov eax, [wv_lat_w]
 mov [wv_w], eax
 mov dword [wv_t], 1
 mov dword [wv_k], 1
 mov rdi, [wv_b]
 mov rsi, [wv_a]
 mov eax,[wv_conv2_type]
 mov [nh_type],eax
 mov rdx, [wv_conv2_w]
 mov rcx, [wv_conv2_b]
 mov r8d, 16
 mov r9d, 16
 call wv_conv2d_frame

 ; 3. decoder.conv1 (3x3x3, 16 -> 4d, base=4, slot=0): wv_a -> wv_b, then swap a<->b
 mov dword [wv_k], 3
 mov rdi, [wv_a]
 mov rsi, [wv_b]
 mov edx, 4
 mov ecx, 16
 mov r8d, [wv_4d]
 xor r9d, r9d
 call wv_conv3d_causal
 mov rax, [wv_a]
 mov rdx, [wv_b]
 mov [wv_a], rdx
 mov [wv_b], rax

 ; 4. middle: middle.0 (3000, slot 1) -> middle.1 (attn) -> middle.2 (3016, slot 3)
 mov edi, 3000
 mov esi, [wv_4d]
 mov edx, esi
 mov ecx, 1
 call wv_resblock

 call wv_attention

 mov edi, 3016
 mov esi, [wv_4d]
 mov edx, esi
 mov ecx, 3
 call wv_resblock

 ; 5. upsamples.0, 1, 2 (4d -> 4d, slots 5, 7, 9)
 mov edi, 3032
 mov esi, [wv_4d]
 mov edx, esi
 mov ecx, 5
 call wv_resblock

 mov edi, 3048
 mov esi, [wv_4d]
 mov edx, esi
 mov ecx, 7
 call wv_resblock

 mov edi, 3064
 mov esi, [wv_4d]
 mov edx, esi
 mov ecx, 9
 call wv_resblock

 ; 6. upsamples.3 (upsample3d: 4d -> 2d, slot 11 -> wv_a)
 mov edi, 3300
 mov esi, [wv_4d]
 mov edx, [wv_2d]
 mov ecx, 1
 mov r8d, 11
 mov r9, [wv_a]
 call wv_upsample

 ; 7. upsamples.4 (2d -> 4d WITH shortcut, slot 12), upsamples.5,6 (4d -> 4d, slots 14,16)
 mov edi, 3080
 mov esi, [wv_2d]
 mov edx, [wv_4d]
 mov ecx, 12
 call wv_resblock

 mov edi, 3096
 mov esi, [wv_4d]
 mov edx, esi
 mov ecx, 14
 call wv_resblock

 mov edi, 3112
 mov esi, [wv_4d]
 mov edx, esi
 mov ecx, 16
 call wv_resblock

 ; 8. upsamples.7 (upsample3d: 4d -> 2d, slot 18 -> wv_stage)
 mov edi, 3316
 mov esi, [wv_4d]
 mov edx, [wv_2d]
 mov ecx, 1
 mov r8d, 18
 mov r9, [wv_stage]
 call wv_upsample

 ; Save produced frame count (1 for i=0, 4 for i>=1) and stream 1 frame at a time
 ; through upsamples.8..14 + head (mathematically identical, cuts peak RAM by 60%).
 mov eax, [wv_t]
 mov [wv_stage_t], eax
 xor ebx, ebx              ; sub = 0..stage_t-1
.sub_frame:
 cmp ebx, [wv_stage_t]
 jae .chunk_next

 ; Copy wv_stage[sub] -> wv_a (2d * 4h * 4w floats = 32 * dim * hw)
 mov rax, r12
 shl rax, 4                ; 16 * hw (4h * 4w)
 mov ecx, [wv_2d]
 imul rcx, rax             ; floats per 4x frame
 mov rax, rcx
 shl rax, 2
 imul rax, rbx
 mov rsi, [wv_stage]
 add rsi, rax
 mov rdi, [wv_a]
 xchg rdi,rsi
 mov r8,rcx
 call nh_copy

 mov dword [wv_t], 1
 mov eax, [wv_lat_h]
 shl eax, 2
 mov [wv_h], eax           ; 4 * lat_h
 mov eax, [wv_lat_w]
 shl eax, 2
 mov [wv_w], eax           ; 4 * lat_w

 ; 9. upsamples.8, 9, 10 (2d -> 2d, slots 19, 21, 23)
 mov edi, 3128
 mov esi, [wv_2d]
 mov edx, esi
 mov ecx, 19
 call wv_resblock

 mov edi, 3144
 mov esi, [wv_2d]
 mov edx, esi
 mov ecx, 21
 call wv_resblock

 mov edi, 3160
 mov esi, [wv_2d]
 mov edx, esi
 mov ecx, 23
 call wv_resblock

 ; 10. upsamples.11 (upsample2d: 2d -> d -> wv_a)
 mov edi, 3332
 mov esi, [wv_2d]
 mov edx, [wv_dim]
 xor ecx, ecx
 xor r8d, r8d
 mov r9, [wv_a]
 call wv_upsample

 ; 11. upsamples.12, 13, 14 (d -> d, slots 25, 27, 29)
 mov edi, 3176
 mov esi, [wv_dim]
 mov edx, esi
 mov ecx, 25
 call wv_resblock

 mov edi, 3192
 mov esi, [wv_dim]
 mov edx, esi
 mov ecx, 27
 call wv_resblock

 mov edi, 3208
 mov esi, [wv_dim]
 mov edx, esi
 mov ecx, 29
 call wv_resblock

 ; 12. head: RMS_norm(8) -> SiLU -> CausalConv3d(9, d -> 3, slot 31)
 mov edi, 8
 mov esi, [wv_dim]
 xor edx, edx
 xor ecx, ecx
 call tensor
 mov r8d, [wv_h]
 imul r8d, [wv_w]          ; 8h * 8w
 mov rdi, [wv_a]
 mov rsi, [wv_b]
 mov rdx, rax
 mov ecx, [wv_dim]
 mov r9d, 1
 mov eax,31
 call wv_rms_silu
 mov dword [wv_k], 3
 mov rsi, [wv_c]
 mov edx, 9
 mov ecx, [wv_dim]
 mov r8d, 3
 mov r9d, 31
 call wv_conv3d_causal

 mov rdi,[wv_c]
 mov rsi,[wv_out_ptr]
 mov edx,1
 mov ecx,3
 mov r8d,[wv_h]
 imul r8d,[wv_w]
 imul eax,r8d,12
 add [wv_out_ptr],rax
 lea rax,[nh_rgb]
 call nh_run

 inc ebx
 jmp .sub_frame

.chunk_next:
 inc r14d
 jmp .chunk_loop

.all_done:
 mov edi, [wv_saved_used]
 call release
 restore
