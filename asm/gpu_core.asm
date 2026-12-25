default rel
%include "gpu/cuda_drv.asm"

; Single current context, single host thread. Borrow an existing context
; (e.g. PyTorch), otherwise create and own one on device zero.
; Launch ABI: int wan_gpu_NAME(const uint64_t *args, uint32_t gx, gy, gz).
; One slot per PTX argument, low bits for scalars. Grid counts are CTAs.
; The driver copies the by-value parameter block before returning.
; See "Slots" above each .entry. All tensors are dense device buffers.
; Operations use stream zero. A successful launch is asynchronous, so
; check wan_gpu_sync or an event before reading results or shutting down.
;
; Grids (omitted dimensions are 1, all divisions round up):
;   gemm_fp16, gemm_w8a8_nt   N/128, M/128  (NN=0, NT=1, TN=2)
;   quant_act_per_row_s8      M
;   layernorm, rmsnorm        M             (D divisible by 32)
;   rope, sinusoidal          pairs/256
;   patch and element ops     count/256
;   smooth_k                  H*D/16
;   sage_quant                S/64, H       (scales head-major)
;   flash, sage attention     Sq/64, H      (mask is [Sq/64,Sk/64])
; Only NT is supported for W8A8. Bias, gate, scales, modulation, LN
; parameters and LSE are float, time and RoPE tables double. Other
; floating tensors default to half. All dimensions must be positive.
%assign nf 0
%assign nm 0
%macro module 1
section .rodata
%defstr %%base %1
%strcat %%path "build/" %%base ".ptz"
ptx_%1: incbin %%path
db 0
%assign nm nm+1
%xdefine image%[nm] ptx_%1
%endmacro
%macro kernel 2
section .rodata
%defstr %%symbol %1
str_%1: db %%symbol,0
%xdefine func%[nf] str_%1
%assign owner%[nf] nm-1
section .text
%ifidni %1,gemm_nt
aligned_nt:
%else
global wan_gpu_%1:function
wan_gpu_%1:
%endif
%ifidni %1,gemm_fp16
    ; Only the unfused, full-width NT case can use eight warps.
    cmp dword [rdi+48], 1
    jne .general
    cmp dword [rdi+56], 128
    je aligned_nt
    cmp dword [rdi+56], 0
    jne .general
    test dword [rdi+32], 127
    jnz .general
    test dword [rdi+40], 31
    jz aligned_nt
.general:
%endif
    mov rax, [functions+nf*8]
    mov r8d, %2
    jmp launch
%assign nf nf+1
%endmacro
module gemm_fp16
kernel gemm_fp16,128
kernel gemm_nt,256
module gemm_w8a8
kernel quant_act_per_row_s8,256
kernel gemm_w8a8_nt,128
module norms_rope
kernel layernorm_adaln_fwd,32
kernel wan_rmsnorm_fwd,32
kernel rope_3d_fwd,256
kernel sinusoidal_1d,256
kernel patchify_conv3d,256
kernel unpatchify_head,256
kernel f16_to_f32,256
kernel f32_to_f16,256
kernel add_gated_residual,256
kernel add_residual,256
kernel modulate_add,256
module flash_attn_fwd
kernel flash_attn_fwd,128
module sage_attn_fwd
kernel smooth_k,256
kernel sage_quant,256
kernel sage_attn_fwd,128
module sampling
kernel cast_weights,256
kernel unpack_weights,256
kernel denoise,256
kernel delta_cache,256
kernel silu_half,256
module implicit
kernel implicit,256
%define GPU_IMPLICIT 1
module lora
kernel lora_pack,256
module vae_conv3d
kernel vae_latent,256
kernel vae_gather,256
kernel vae_post,256
kernel vae_norm,256
kernel vae_softmax,256
kernel vae_rgb,256
kernel vae_clamp_rgb_y4m,256
kernel vae_encode,256
module adamw_lora
kernel lora_hot_merge_fp16,128
kernel grad_l2_norm_reduce,256
kernel adamw_step_fp32,256
kernel train_mix,256
kernel train_small,128
module norms_bwd
kernel wan_rmsnorm_bwd,32
kernel layernorm_adaln_bwd,32
kernel rope_3d_bwd,256
kernel gelu_tanh_bwd,256
kernel silu_bwd,256
kernel unpatchify_head_bwd,256
kernel flow_matching_loss_bwd,256
module flash_attn_bwd
kernel flash_delta,128
kernel flash_dq,128
kernel flash_dkv,128

; Optional kernels are a suffix so the normal startup walk and kernel
; indices are independent of architecture-specific modules.
%assign eager_modules nm
%assign eager_functions nf
module gemm_mxfp4_sm120
kernel quant_act_mxfp4,32
kernel gemm_mxfp4_nt,32

section .bss
alignb 8
ptx_source: resb 1048576
modules: resq nm
functions: resq nf
section .text
launch:
    test rax, rax
    jz .bad
    sub rsp, 56
    mov [rsp+40], rdi
    lea rdi, [rsp+40]
    mov [rsp+24], rdi
    mov qword [rsp], 1
    mov qword [rsp+8], 0
    mov qword [rsp+16], 0
    mov qword [rsp+32], 0
    mov rdi, rax
    mov r9d, 1
    call cuLaunchKernel wrt ..plt
    add rsp, 56
    ret
.bad:
    mov eax, -1
    ret

global wan_gpu_device_name:function, wan_gpu_last_jit_info:function
wan_gpu_device_name:
    lea rax, [name_buf]
    ret
wan_gpu_last_jit_info:
    lea rax, [info_log]
    ret

unpack_ptx:
    push rdi
    lea rdi,[ptx_source]
.unpack:
    lodsb
    test al,al
    jz .ready
    movzx ecx,al
    js .match
    rep movsb
    jmp .unpack
.match:
    sub ecx,124
    lodsw
    movzx eax,ax
    push rsi
    mov rsi,rdi
    sub rsi,rax
    rep movsb
    pop rsi
    jmp .unpack
.ready:
    stosb
    pop rdi
    lea rsi,[ptx_source]
    mov rdx, rbx
    mov byte [rbx], 0
    jmp load_ptx

global wan_gpu_sm_version:function, wan_gpu_load_mxfp4:function
wan_gpu_sm_version:
    mov eax,[sm_version]
    ret

wan_gpu_load_mxfp4:
    cmp dword [sm_version],120
    jb .unsupported
    xor eax,eax
    cmp qword [modules+8*eager_modules],0
    jne .done
    push rbx
    lea rbx,[info_log]
.scan:
    cmp byte [rbx],0
    je .load
    inc rbx
    jmp .scan
.load:
    sub rsp,16
    mov rdi,rsp
    lea rsi,[ptx_gemm_mxfp4_sm120]
    call unpack_ptx
    test eax,eax
    jnz .out
%assign i eager_functions
%rep nf-eager_functions
    lea rdi,[functions+i*8]
    mov rsi,[rsp]
    lea rdx,[func%[i]]
    call cuModuleGetFunction wrt ..plt
    test eax,eax
    jnz .fail
%assign i i+1
%endrep
    mov rdx,[rsp]
    mov [modules+8*eager_modules],rdx
.out:
    add rsp,16
    pop rbx
.done:
    ret
.unsupported:
    mov eax,-2
    ret
.fail:
    mov ebx,eax
    mov rdi,[rsp]
    call cuModuleUnload wrt ..plt
    lea rdi,[functions+8*eager_functions]
    mov ecx,nf-eager_functions
    xor eax,eax
    rep stosq
    mov eax,ebx
    jmp .out

global wan_gpu_init:function
wan_gpu_init:
    push rbx
    xor eax, eax
    cmp qword [context], 0
    jne .out
    xor edi, edi
    call cuInit wrt ..plt
    test eax, eax
    jnz .out
    lea rdi, [device]
    xor esi, esi
    call cuDeviceGet wrt ..plt
    test eax, eax
    jnz .out
    lea rdi, [context]
    call cuCtxGetCurrent wrt ..plt
    test eax, eax
    jnz .out
    cmp qword [context], 0
    jne .load
    lea rdi, [context]
    xor esi, esi
    mov edx, [device]
    call cuCtxCreate_v2 wrt ..plt
    test eax, eax
    jnz .out
    mov dword [owned], 1
.load:
    lea rdi, [device]
    call cuCtxGetDevice wrt ..plt
    test eax, eax
    jnz .fail
    sub rsp,16
    mov rdi,rsp
    mov esi,75
    mov edx,[device]
    call cuDeviceGetAttribute wrt ..plt
    test eax,eax
    jnz .attr_done
    imul ebx,[rsp],10
    mov rdi,rsp
    mov esi,76
    mov edx,[device]
    call cuDeviceGetAttribute wrt ..plt
    test eax,eax
    jnz .attr_done
    add ebx,[rsp]
    mov [sm_version],ebx
.attr_done:
    add rsp,16
    test eax,eax
    jnz .fail
    lea rdi, [name_buf]
    mov esi, 256
    mov edx, [device]
    call cuDeviceGetName wrt ..plt
    test eax, eax
    jnz .fail
    lea rbx, [info_log]
%assign i 1
%rep eager_modules
    lea rdi, [modules+(i-1)*8]
    lea rsi, [image%[i]]
    call unpack_ptx
    test eax, eax
    jnz .fail
    mov rdi, rbx
    mov ecx, 16384
    repne scasb
    lea rbx, [rdi-1]
%assign i i+1
%endrep
%assign i 0
%rep eager_functions
    lea rdi, [functions+i*8]
    mov rsi, [modules+owner%[i]*8]
    lea rdx, [func%[i]]
    call cuModuleGetFunction wrt ..plt
    test eax, eax
    jnz .fail
    lea rdi, [func%[i]]
    mov rsi, [functions+i*8]
    call append_attributes
    test eax, eax
    jnz .fail
%assign i i+1
%endrep
.out:
    pop rbx
    ret
.fail:
    mov ebx, eax
    call wan_gpu_shutdown
    mov eax, ebx
    jmp .out

; Driver caches can suppress successful compiler logs. Always append actual
; loaded resource usage, separately labelled. rbx is the output cursor.
section .rodata
attr_shared: db " shared_bytes=",0
attr_regs: db " registers=",0
attr_local: db " local_bytes=",0
section .text
append_attributes:
    sub rsp, 24
    mov [rsp+8], rsi
    mov rsi, rdi
    call .string
%macro attribute 2
    lea rsi, [%1]
    call .string
    mov rdi, rsp
    mov esi, %2
    mov rdx, [rsp+8]
    call cuFuncGetAttribute wrt ..plt
    test eax, eax
    jnz .done
    mov eax, [rsp]
    call .decimal
%endmacro
    attribute attr_shared, 1
    attribute attr_regs, 4
    attribute attr_local, 3
    mov word [rbx], 10
    inc rbx
    xor eax, eax
.done:
    add rsp, 24
    ret
.string:
    lodsb
    test al, al
    jz .return
    mov [rbx], al
    inc rbx
    jmp .string
.decimal:
    xor edx, edx
    mov ecx, 10
    div ecx
    push rdx
    test eax, eax
    jz .digit
    call .decimal
.digit:
    pop rdx
    add dl, '0'
    mov [rbx], dl
    inc rbx
.return:
    ret

global wan_gpu_shutdown:function
wan_gpu_shutdown:
    mov dword [sm_version],0
    push rbx
    xor ebx, ebx
    xor eax, eax
    lea rdi, [functions]
    mov ecx, nf
    rep stosq
%assign i 0
%rep nm
    xor edi, edi
    xchg rdi, [modules+8*i]
    test rdi, rdi
    jz .next%[i]
    call cuModuleUnload wrt ..plt
    test ebx, ebx
    cmovz ebx, eax
.next%[i]:
%assign i i+1
%endrep
    xor edi, edi
    xchg rdi, [context]
    xor eax, eax
    xchg eax, [owned]
    test eax, eax
    jz .end
    call cuCtxDestroy_v2 wrt ..plt
    test ebx, ebx
    cmovz ebx, eax
.end:
    mov eax, ebx
    pop rbx
    ret

; int wan_gpu_kernel_attribute(unsigned index, int attribute, int *out).
; CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES=1, LOCAL_SIZE_BYTES=3, NUM_REGS=4.
; Uses the loaded function even when the JIT returns an empty info log.
extern cuFuncGetAttribute
global wan_gpu_kernel_attribute:function
wan_gpu_kernel_attribute:
    cmp edi, nf
    jae .bad
    mov eax, edi
    mov rdi, rdx
    lea rdx, [functions]
    mov rdx, [rdx+rax*8]
    jmp cuFuncGetAttribute wrt ..plt
.bad:
    mov eax, -1
    ret
%include "gpu/wan_vae_gpu.asm"
%include "gpu/wan_vae_enc_gpu.asm"
%ifdef GPU_EXE
%include "gpu/gpu_start.asm"
%endif
