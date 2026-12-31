; Complete inference bundle. Boundary symbols include all resident bytes.
%define WAN_ALL 1
%macro boundary 1
 section .text
 %1 %+ _text:
 section .rodata
 %1 %+ _rodata:
 section .data
 %1 %+ _data:
 section .bss
 %1 %+ _bss:
%endmacro
boundary sm120_jit_core
%include "gpu/jit/sm120_jit_core.asm"
boundary gen_gemm_fp16
%include "gpu/jit/gen_gemm_fp16.asm"
boundary cubin_elf64
%include "gpu/jit/cubin_elf64.asm"
boundary ir_dit_kernels
%include "gpu/jit/ir_dit_kernels.inc"
boundary ir_taehv_kernels
%include "gpu/jit/ir_taehv_kernels.inc"
boundary gen_flash_attn
%include "gpu/jit/gen_flash_attn.asm"
boundary gen_implicit
%include "gpu/jit/gen_implicit.asm"
boundary gen_mxfp4_omma
%include "gpu/jit/gen_mxfp4_omma.asm"
boundary jit_bundle
; The final descriptor dword addresses the generator in a non-PIE image.
%macro entry120 6
 section .rodata
 %1: db %2,0
 section .data
 dq %1,0
 dd 0,%5
 db %3,%4,%6,0
 dd gen_ %+ %1
%endmacro
section .data
%define gen_conversion f16_ir
%define gen_gemm gen_gemm_fp16
kernels:
 entry120 gemm,"gemm_fp16",11,248,49152,1
 entry120 flash_attn_fwd,"flash_attn_fwd",10,232,32768,1
 entry120 implicit,"implicit",14,152,49152,1
 entry120 layernorm_adaln_fwd,"layernorm_adaln_fwd",8,40,0,0
 entry120 wan_rmsnorm_fwd,"wan_rmsnorm_fwd",5,32,0,0
 entry120 rope_3d_fwd,"rope_3d_fwd",7,32,0,0
 entry120 sinusoidal_1d,"sinusoidal_1d",4,40,0,0
 entry120 patchify_conv3d,"patchify_conv3d",6,24,0,0
 entry120 unpatchify_head,"unpatchify_head",6,24,0,0
 entry120 conversion,"f16_to_f32",3,16,0,0
 entry120 f32_to_f16,"f32_to_f16",3,16,0,0
 entry120 add_gated_residual,"add_gated_residual",6,24,0,0
 entry120 add_residual,"add_residual",4,16,0,0
 entry120 modulate_add,"modulate_add",4,16,0,0
 entry120 denoise,"denoise",10,32,0,0
 entry120 silu_half,"silu_half",3,24,0,0
 entry120 unpack_weights,"unpack_weights",7,32,0,0
 entry120 vae_latent,"vae_latent",7,24,0,0
 entry120 vae_gather,"vae_gather",9,64,0,0
 entry120 vae_post,"vae_post",6,32,0,0
 entry120 vae_rgb,"vae_rgb",9,48,0,0
 entry120 vae_clamp_rgb_y4m,"vae_clamp_rgb_y4m",5,40,0,0
 entry120 quant_act_mxfp4,"quant_act_mxfp4",4,24,0,0
 entry120 gemm_mxfp4_nt,"gemm_mxfp4_nt",13,255,49152,1
 entry120 quant_act_mxfp8,"quant_act_mxfp8",4,24,0,0
 entry120 gemm_mxfp8_nt,"gemm_mxfp8_nt",13,255,49152,1
kernel_count equ ($-kernels)/32

section .text
; SysV (128-byte aligned 2 MiB arena) -> RAX = ELF bytes, RDX = SASS bytes.
; SASS starts at arena, ELF at arena + 1 MiB. Shared compiler scratch.
global wan64k_jit_build_all
wan64k_jit_build_all:
 push rbx
 push r12
 push r13
 mov r12,rdi
 mov r13,rdi
 lea rbx,[kernels]
.next:
 mov rdi,r13
 mov [rbx+8],rdi
 mov esi,[rbx+28]
 call compile120
 mov [rbx+16],eax
 add r13,rax
 add rbx,32
 cmp rbx,kernels+kernel_count*32
 jb .next
 lea rdi,[r12+0x100000]
 lea rsi,[kernels]
 mov edx,kernel_count
 call build_cubin
 mov rdx,r13
 sub rdx,r12
 pop r13
 pop r12
 pop rbx
 ret
boundary jit_end
