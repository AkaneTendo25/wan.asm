; UEFI x86-64 PE32+ build (produces BOOTX64.EFI directly via `nasm -f bin`).
%define UEFI 1

%include "uefi/uefi_pe.inc"
%include "sys/memory.asm"
%include "kernels/math_avx2.asm"
%include "uefi/uefi_sys.asm"
%include "uefi/uefi_demo.asm"
%include "uefi/uefi_audio_hda.asm"
%include "uefi/uefi_tracker.asm"
%include "kernels/gemm_avx2.asm"
%include "kernels/norms_rope.asm"
%include "kernels/attention.asm"
%include "kernels/conv2d_im2col.asm"
%include "models/taehv_dec.asm"
%include "models/wan_vae_dec.asm"
%include "kernels/taehv_enc.asm"
%include "models/wan_dit.asm"
%include "kernels/gemm_q4.asm"
%include "models/umt5_enc.asm"

%ifndef UEFI_BS
section .text
gp_or_cpu:
    save
    mov rax,[fb_base]
    mov [gp_gop_base],rax
    add rax,[fb_size]
    mov [fb_end],rax
    call gp_try_dit
    test eax,eax
    jnz .ok
    mov r15,[wbin_ptr]
    call wan
.ok:
    restore

gp_or_cpu_vae:
    save
    cmp qword [wan_vae_ptr],0
    je .cpu
    mov rax,[fb_base]
    mov [gp_gop_base],rax
    add rax,[fb_size]
    mov [fb_end],rax
    mov rdi,[wan_vae_ptr]
    mov rsi,[wan_vae_size]
    mov rdx,[latent]
    mov ecx,[height]
    mov r8,[rgb]
    mov r9d,[pixels_w]
    mov r10d,[frames]
    call gp_try_vae
    test eax,eax
    jnz .ok
.cpu:
    mov rdi,[taehv_ptr]
    mov rsi,[taehv_size]
    cmp qword [wan_vae_ptr],0
    cmovne rdi,[wan_vae_ptr]
    cmovne rsi,[wan_vae_size]
    mov rdx,[latent]
    mov ecx,[height]
    mov r8,[rgb]
    mov r9d,[pixels_w]
    mov r10d,[frames]
    call decode_impl
.ok:
    restore

%define GP104_UNIFIED
%define GP104_LIVE
%unmacro say 1
%unmacro restore 0
%define gdt gp_gdt
%define gdtr gp_gdtr
%define idtr gp_idtr
%define idt gp_idt
menu_fb equ fb_base
%define fb_base gp_fb_base
%define height gp_height
%define key gp_key
%define efi_main gp_efi_main
%define vectors gp_vectors
%define panic gp_panic
%include "uefi/uefi_gp104_probe.asm"
%include "uefi/gp104_live.inc"
%endif

; Section end markers & exact PE32+ size calculations
section .text
text_end:
text_virt_size equ text_end - section..text.vstart
    align FILE_ALIGN, db 0
text_raw_end:
text_raw_size equ text_raw_end - section..text.vstart

section .rodata
rodata_end:
rodata_virt_size equ rodata_end - section..rodata.vstart
    align FILE_ALIGN, db 0
rodata_raw_end:
rodata_raw_size equ rodata_raw_end - section..rodata.vstart

section .data
data_end:
data_virt_size equ data_end - section..data.vstart
    align FILE_ALIGN, db 0
data_raw_end:
data_raw_size equ data_raw_end - section..data.vstart

reloc_virt_size equ reloc_end - reloc_start
reloc_raw_size  equ reloc_raw_end - reloc_start

section .bss
bss_end:
bss_virt_size equ bss_end - section..bss.vstart
