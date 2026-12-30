default rel
%include "gpu/cuda_drv.asm"

; Single current context, single host thread. Borrow an existing context
; (e.g. PyTorch), otherwise create and own one on device zero.
; Launch ABI: int wan_gpu_NAME(const uint64_t *args, uint32_t gx, gy, gz).
; One slot per PTX argument, low bits for scalars. Grid counts are CTAs.
; The driver copies the by-value parameter block before returning.
; See "Slots" above each .entry. All tensors are dense device buffers.
; Operations default to stream zero. A successful launch is asynchronous, so
; check wan_gpu_sync or an event before reading results or shutting down.
;
; Grids (omitted dimensions are 1, all divisions round up):
;   gemm_fp16, gemm_w8a8_nt   N/128, M/128  (NN=0, NT=1, TN=2)
;   gemm_mxfp4_nt, gemm_nvfp4_nt   N/8, M/16 (native grid selected below)
;   quant_act_nvfp4, quant_grad_nvfp4_sr   M, 2*ceil(K/64)
;   repack_nvfp4_t            K/32, 2*ceil(N/64)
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
%macro module 1-3 0,0
section .rodata
%defstr %%base %1
%strcat %%path "build/" %%base ".ptz"
ptx_%1: incbin %%path
db 0
%assign nm nm+1
%xdefine image%[nm] ptx_%1
%assign replace_sm86%[nm] %2
%assign replace_sm120%[nm] %3
%endmacro
%macro kernel 2-4 0,0
section .rodata
%defstr %%symbol %1
str_%1: db %%symbol,0
%xdefine func%[nf] str_%1
%assign owner%[nf] nm-1
%assign has_sm86%[nf] %3
%assign has_sm120%[nf] %4
section .text
%ifidni %1,gemm_nt
aligned_nt:
%else
global wan_gpu_%1:function
wan_gpu_%1:
%endif
%ifdef xray_first
    cmp qword [functions+nf*8],0
    jne %%ready
    push rdi
    push rsi
    push rdx
    push rcx
    sub rsp,8
    call wan_gpu_load_xray
    add rsp,8
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    test eax,eax
    jz %%ready
    ret
%%ready:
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
%ifidni %1,gemm_nvfp4_nt
    %define fp4_launch
%endif
%ifidni %1,gemm_mxfp4_nt
    %define fp4_launch
%endif
%ifdef fp4_launch
    %undef fp4_launch
    mov r8d, %2
    cmp qword [sm120_sass_module], 0
    je .mx_launch
    mov esi, [rdi+32]
    add esi, 127
    shr esi, 7
    mov edx, [rdi+24]
    add edx, 127
    shr edx, 7
    mov r8d, 128
.mx_launch:
    mov rax, [functions+nf*8]
    jmp launch
%else
    mov rax, [functions+nf*8]
    mov r8d, %2
    jmp launch
%endif
%assign nf nf+1
%endmacro
module gemm_fp16,1,1
kernel gemm_fp16,128,1,1
kernel gemm_nt,256,1,1
module gemm_w8a8,0,1
kernel quant_act_per_row_s8,256,0,1
kernel gemm_w8a8_nt,128,1,1
module norms_rope,0,1
kernel layernorm_adaln_fwd,32,0,1
kernel wan_rmsnorm_fwd,32,0,1
kernel rope_3d_fwd,256,0,1
kernel sinusoidal_1d,256,0,1
kernel patchify_conv3d,256,0,1
kernel unpatchify_head,256,0,1
kernel f16_to_f32,256,0,1
kernel f32_to_f16,256,0,1
kernel add_gated_residual,256,0,1
kernel add_residual,256,0,1
kernel modulate_add,256,0,1
module flash_attn_fwd,1,1
kernel flash_attn_fwd,128,1,1
module sage_attn_fwd,0,1
kernel smooth_k,256,0,1
kernel sage_quant,256,0,1
kernel sage_attn_fwd,128,0,1
module sampling,0,1
kernel cast_weights,256,0,1
kernel unpack_weights,256,0,1
kernel denoise,256,0,1
kernel delta_cache,256,0,1
kernel silu_half,256,0,1
module implicit,0,1
kernel implicit,256,0,1
%define GPU_IMPLICIT 1
module lora,0,1
kernel lora_pack,256,0,1
module vae_conv3d,0,1
kernel vae_latent,256,0,1
kernel vae_gather,256,0,1
kernel vae_post,256,0,1
kernel vae_norm,256,0,1
kernel vae_softmax,256,0,1
kernel vae_rgb,256,0,1
kernel vae_clamp_rgb_y4m,256,0,1
kernel vae_encode,256,0,1
module adamw_lora,0,1
kernel lora_hot_merge_fp16,128,0,1
kernel grad_l2_norm_reduce,256,0,1
kernel adamw_step_fp32,256,0,1
kernel train_mix,256,0,1
kernel train_small,128,0,1
module norms_bwd,0,1
kernel wan_rmsnorm_bwd,32,0,1
kernel layernorm_adaln_bwd,32,0,1
kernel rope_3d_bwd,256,0,1
kernel gelu_tanh_bwd,256,0,1
kernel silu_bwd,256,0,1
kernel unpatchify_head_bwd,256,0,1
kernel flow_matching_loss_bwd,256,0,1
module flash_attn_bwd,0,1
kernel flash_delta,128,0,1
kernel flash_dq,128,0,1
kernel flash_dkv,128,0,1

; Optional kernels are a suffix so the normal startup walk and kernel
; indices are independent of architecture-specific modules.
%assign eager_modules nm
%assign eager_functions nf
module gemm_mxfp4_sm120,0,1
kernel quant_act_mxfp4,32,0,1
kernel gemm_mxfp4_nt,32,0,1
%assign nv_first nf
module gemm_nvfp4_sm120,0,1
kernel quant_act_nvfp4,32,0,1
kernel quant_grad_nvfp4_sr,32,0,1
kernel gemm_nvfp4_nt,32,0,1
kernel repack_nvfp4_t,256,0,1
%assign xray_first nf
module xray
kernel xray_xattn_token,256
kernel xray_act_hist,256
kernel prompt_slerp_f32,256

section .rodata
sass_active: db "sm86_sass=active",10,0
sass_fallback: db "sm86_sass=ptx_fallback",10,0
sass120_active: db "sm120_sass=active",10,0
sass120_fallback: db "sm120_sass=ptx_fallback",10,0
%ifdef WIN64
ptx_env: db "WAN_GPU_PTX",0
%else
environ_path: db "/proc/self/environ",0
ptx_env: db "WAN_GPU_PTX=1",0
%endif
align 16
%ifdef GPU_EXE
packed_sm86: incbin "build/sm86_kernels.ptz"
packed_sm120: incbin "build/sm120_kernels.ptz"
section .bss
alignb 16
sass_image: resb 1048576
%else
sm86_image: incbin "build/sm86_kernels.cubin"
align 16
sm120_image: incbin "build/sm120_kernels.cubin"
%endif

section .bss
alignb 16
ptx_source: resb 1048576
modules: resq nm
sm86_sass_module: resq 1 ; extra slots in the unload walk
sm120_sass_module: resq 1
force_ptx: resd 1
alignb 8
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
    mov r10,[cu_stream]
    mov [rsp+16],r10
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

unpack_image:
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
    ret

unpack_ptx:
    push rdi
    call unpack_image
    pop rdi
    lea rsi,[ptx_source]
    mov rdx, rbx
    mov byte [rbx], 0
    jmp load_ptx

; Only PTX modules occupy modules[0..nm). Native handles follow the array.
global wan_gpu_ptx_modules_loaded:function
wan_gpu_ptx_modules_loaded:
    xor eax,eax
%assign mi 0
%rep nm
    cmp qword [modules+8*mi],1
    sbb eax,-1
%assign mi mi+1
%endrep
    ret

global wan_gpu_sm_version:function
wan_gpu_sm_version:
    mov eax,[sm_version]
    ret

%macro load_optional 4
global wan_gpu_load_%1:function
wan_gpu_load_%1:
%ifidn %1,xray
    cmp dword [sm_version],86
%else
    cmp dword [sm_version],120
%endif
    jb .unsupported
    xor eax,eax
    cmp qword [functions+8*%2],0
    jne .done
    push rbx
%ifnidn %1,xray
    cmp qword [sm120_sass_module],0
    jne .load_sass
%endif
    lea rbx,[info_log]
.scan:
    cmp byte [rbx],0
    je .load
    inc rbx
    jmp .scan
.load:
    sub rsp,16
    mov rdi,rsp
%ifidn %1,xray
    lea rsi,[ptx_xray]
%else
    lea rsi,[ptx_gemm_%1_sm120]
%endif
    call unpack_ptx
    test eax,eax
    jnz .out
%assign i %2
%rep (%3-%2)
    lea rdi,[functions+i*8]
    mov rsi,[rsp]
    lea rdx,[func%[i]]
    call cuModuleGetFunction wrt ..plt
    test eax,eax
    jnz .fail
%assign i i+1
%endrep
    mov rdx,[rsp]
    mov [modules+8*(%4)],rdx
.out:
    add rsp,16
    pop rbx
.done:
    ret
%ifnidn %1,xray
.load_sass:
%assign i %2
%rep (%3-%2)
    lea rdi,[functions+i*8]
    mov rsi,[sm120_sass_module]
    lea rdx,[func%[i]]
    call cuModuleGetFunction wrt ..plt
    test eax,eax
    jnz .fail_sass
%assign i i+1
%endrep
    pop rbx
    xor eax,eax
    ret
.fail_sass:
    mov ebx,eax
    lea rdi,[functions+8*%2]
    mov ecx,(%3-%2)
    xor eax,eax
    rep stosq
    mov eax,ebx
    pop rbx
    ret
%endif
.unsupported:
    mov eax,-2
    ret
.fail:
    mov ebx,eax
    mov rdi,[rsp]
    call cuModuleUnload wrt ..plt
    lea rdi,[functions+8*%2]
    mov ecx,(%3-%2)
    xor eax,eax
    rep stosq
    mov eax,ebx
    jmp .out

%endmacro
load_optional mxfp4,eager_functions,nv_first,eager_modules
load_optional nvfp4,nv_first,xray_first,eager_modules+1
load_optional xray,xray_first,nf,eager_modules+2

; Applies on the next initialization. The environment also forces PTX.
global wan_gpu_set_force_ptx:function
wan_gpu_set_force_ptx:
    mov [force_ptx],edi
    ret

ptx_requested:
%ifdef WIN64
    sub rsp,8
    lea rcx,[ptx_env]
    mov rdx,rsp
    mov r8d,2
    win GetEnvironmentVariableA
    cmp eax,1
    jne .no
    cmp byte [rsp],'1'
    sete al
    add rsp,8
    ret
.no:
    add rsp,8
    xor eax,eax
    ret
%else
    lea rdi,[environ_path]
    xor esi,esi
.open:
    mov eax,2                   ; open read-only
    syscall
    cmp rax,-4
    je .open
    test eax,eax
    js .no
    mov edi,eax
    lea r8,[ptx_env]
    xor r9d,r9d                 ; matched prefix, -1 skips to next NUL
.read:
    lea rsi,[ptx_source]
    mov edx,4096
    xor eax,eax
    syscall
    cmp rax,-4
    je .read
    test eax,eax
    jle .close
    lea rdx,[rsi+rax]
.byte:
    lodsb
    test r9d,r9d
    js .skip
    cmp al,[r8+r9]
    jne .skip
    inc r9d
    test al,al
    jz .close
    jmp .next
.skip:
    neg al
    sbb r9d,r9d
.next:
    cmp rsi,rdx
    jb .byte
    jmp .read
.close:
    mov eax,3
    syscall
    xor eax,eax
    cmp r9d,14                 ; includes terminating NUL
    sete al
    ret
.no:
    xor eax,eax
    ret
%endif

%ifdef GPU_EXE
unpack_cubin_ptz:
    call unpack_image
    ; Scatter the sixteen byte planes back into the original ELF image.
    lea rsi,[ptx_source]
    sub rdi,rsi
    dec edi
    shr edi,4
    lea r8,[sass_image]
    mov edx,16
.plane:
    mov rcx,rdi
    mov r9,r8
.scatter:
    lodsb
    mov [r9],al
    add r9,16
    loop .scatter
    inc r8
    dec edx
    jnz .plane
    ret
%endif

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
    cmp dword [force_ptx],0
    jne .ptx
    call ptx_requested
    test eax,eax
    jnz .ptx
    cmp dword [sm_version],86
    je .load_sm86
    cmp dword [sm_version],120
    je .load_sm120
    jmp .ptx
.load_sm86:
%ifdef GPU_EXE
    lea rsi,[packed_sm86]
    call unpack_cubin_ptz
    lea rsi,[sass_image]
%else
    lea rsi,[sm86_image]
%endif
    lea rdi,[sm86_sass_module]
    xor edx,edx
    xor ecx,ecx
    xor r8d,r8d
    call cuModuleLoadDataEx wrt ..plt
    test eax,eax
    jnz .fail
    lea rsi,[sass_active]
    jmp .status
.load_sm120:
%ifdef GPU_EXE
    lea rsi,[packed_sm120]
    call unpack_cubin_ptz
    lea rsi,[sass_image]
%else
    lea rsi,[sm120_image]
%endif
    lea rdi,[sm120_sass_module]
    xor edx,edx
    xor ecx,ecx
    xor r8d,r8d
    call cuModuleLoadDataEx wrt ..plt
    test eax,eax
    jnz .fail
    lea rsi,[sass120_active]
    jmp .status
.ptx:
    lea rsi,[sass120_fallback]
    cmp dword [sm_version],120
    je .status
    lea rsi,[sass_fallback]
.status:
    call append_attributes.string
%assign i 1
%rep eager_modules
%if replace_sm86%[i]
    cmp qword [sm86_sass_module],0
    jne .loaded%[i]
%endif
%if replace_sm120%[i]
    cmp qword [sm120_sass_module],0
    jne .loaded%[i]
%endif
    lea rdi, [modules+(i-1)*8]
    lea rsi, [image%[i]]
    call unpack_ptx
    test eax, eax
    jnz .fail
    mov rdi, rbx
    mov ecx, 16384
    repne scasb
    lea rbx, [rdi-1]
.loaded%[i]:
%assign i i+1
%endrep
%assign i 0
%rep eager_functions
    lea rdi, [functions+i*8]
    mov rsi, [modules+owner%[i]*8]
%if has_sm86%[i]
    cmp qword [sm86_sass_module],0
    cmovne rsi,[sm86_sass_module]
%endif
%if has_sm120%[i]
    cmp qword [sm120_sass_module],0
    cmovne rsi,[sm120_sass_module]
%endif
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
    mov qword [cu_stream],0
%ifdef GPU_EXE
    call dit_cleanup
    call synth_cleanup
%endif
    drain_handles graph_exec,cuGraphExecDestroy
    drain_handles graph,cuGraphDestroy
    drain_handles stream,cuStreamDestroy_v2
    xor eax, eax
    lea rdi, [functions]
    mov ecx, nf
    rep stosq
%assign i 0
%rep nm+2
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
%ifndef WIN64
%ifndef GPU_EXE
%include "sys/linux_syscalls.inc"
%endif
section .bss
fb_base: resq 1
fb_width: resd 1
fb_height: resd 1
fb_stride: resd 1
fb_format: resd 1
%include "ui_draw.inc"
%include "uefi/demo_sine.inc"
%include "uefi/uefi_tracker.asm"
%endif

%include "gpu/synth_hud.asm"
