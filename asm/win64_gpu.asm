%include "gpu/win64_pe.inc"
%include "gpu/win64_abi.inc"
%include "gpu_core.asm"
%include "ui_draw.inc"
%include "uefi/uefi_demo.asm"
%include "uefi/uefi_tracker.asm"
%include "gpu/win32_ui.asm"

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
