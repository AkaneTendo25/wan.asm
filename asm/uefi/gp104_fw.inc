; All files are read with Boot Services active. Each slot has room for
; one extra byte so that a longer file fails even with a valid prefix.
section .bss
fw_ready: resb 1
section .data
fw_files:
%assign cursor 0x80000
%macro blob 4
    %1 equ cursor
    dd cursor,%2,%3
    dw __utf16__(%4),0
    %assign cursor (cursor+%2+256) & ~255
%endmacro
blob acr_bl,1280,0x5e6f9ff4,'\FW\GP104\acr\bl.bin'
blob acr_ucode_load,17152,0x282829d6,'\FW\GP104\acr\ucode_load.bin'
blob acr_ucode_unload,3328,0x3770aaa4,'\FW\GP104\acr\ucode_unload.bin'
blob acr_unload_bl,1280,0xd330415f,'\FW\GP104\acr\unload_bl.bin'
blob gr_fecs_bl,576,0x886e369a,'\FW\GP104\gr\fecs_bl.bin'
blob gr_fecs_data,2576,0x3993f067,'\FW\GP104\gr\fecs_data.bin'
blob gr_fecs_inst,22760,0x13893d5d,'\FW\GP104\gr\fecs_inst.bin'
blob gr_fecs_sig,192,0x0dc740ad,'\FW\GP104\gr\fecs_sig.bin'
blob gr_gpccs_bl,576,0x446eb9a2,'\FW\GP104\gr\gpccs_bl.bin'
blob gr_gpccs_data,1832,0x72e84c19,'\FW\GP104\gr\gpccs_data.bin'
blob gr_gpccs_inst,13307,0x1610c115,'\FW\GP104\gr\gpccs_inst.bin'
blob gr_gpccs_sig,192,0xe8d0fc70,'\FW\GP104\gr\gpccs_sig.bin'
blob gr_sw_bundle_init,7680,0x3b8221a3,'\FW\GP104\gr\sw_bundle_init.bin'
blob gr_sw_ctx,6216,0x968e2943,'\FW\GP104\gr\sw_ctx.bin'
blob gr_sw_method_init,12288,0x2c705082,'\FW\GP104\gr\sw_method_init.bin'
blob gr_sw_nonctx,2496,0xe410e8ed,'\FW\GP104\gr\sw_nonctx.bin'
blob nvdec_scrubber,3840,0x2c3bff17,'\FW\GP104\nvdec\scrubber.bin'
blob sec2_desc_1,656,0x87a62cc2,'\FW\GP104\sec2\desc-1.bin'
blob sec2_image_1,109568,0x4d8b8e84,'\FW\GP104\sec2\image-1.bin'
blob sec2_sig_1,192,0x38a5cbe5,'\FW\GP104\sec2\sig-1.bin'
    dd 0
%if cursor >= SRC
    %error Firmware overlaps DMA source
%endif

section .text
%ifndef GP104_LAYOUT_ONLY
read_gp104_fw:
    sub rsp,40
    lea rbx,[fw_files]
.next:
    lea r8,[rbx+12]
    mov r9d,1
    call open_file
    test rax,rax
    jnz .bad
    mov edi,[rbx]
    add rdi,[arena]
    mov eax,[rbx+4]
    inc eax
    mov [written],rax
    mov rcx,[file]
    lea rdx,[written]
    mov r8,rdi
    call [rcx+32]                 ; EFI_FILE_PROTOCOL.Read
    mov rbp,rax
    mov rcx,[file]
    call [rcx+16]
    or rax,rbp
    jnz .bad
    mov ecx,[rbx+4]
    cmp [written],rcx
    jne .bad
    mov rsi,rdi
    call crc32_bytes
    cmp eax,[rbx+8]
    jne .bad
    add rbx,12
.skip:
    add rbx,2
    cmp word [rbx-2],0
    jne .skip
    cmp dword [rbx],0
    jne .next
    mov byte [fw_ready],1
    line 'GP104_FW_CRC_OK'
    jmp .out
.bad:
    show 'GP104_FW_MISSING_OR_INVALID slot=',[rbx]
.out:
    add rsp,40
    ret

; gp102_fb_vpr_scrub_required uses CD0. gm200_acr_wpr_check uses CD4.
inspect_falcons:
    mov r15,[bar0]
    show 'VPR_INFO=',[r15+0x100cd0]
    mov ebx,[r15+0x100cd4]
    show 'WPR_INFO=',ebx
    and ebx,0xf
%assign idx 0
%rep 6
    mov dword [r15+0x100cd4],idx
    %defstr n idx
    %strcat label_wpr 'WPR_INFO_' n '='
    show label_wpr,[r15+0x100cd4]
%assign idx idx+1
%endrep
    mov [r15+0x100cd4],ebx
    show 'SEC2_CPUCTL=',[r15+0x87100]
    show 'PMU_CPUCTL=',[r15+0x10a100]
    show 'FECS_CPUCTL=',[r15+0x409100]
    show 'GPCCS_CPUCTL=',[r15+0x41a100]
    show 'PGRAPH_INTR=',[r15+0x400100]
    show 'PGRAPH_EXCEPTION=',[r15+0x400108]
    show 'SEC2_HWCFG=',[r15+0x87108]
    show 'SEC2_MAILBOX0=',[r15+0x87040]
    show 'PMC_ENABLE_FW=',[r15+0x200]
    cmp byte [fw_ready],1
    jne .done
%ifndef GP104_UNIFIED
    cmp byte [auto_mode],1
    jne .done
%endif
    mov r14,[arena]
    call build_wpr
    call start_acr
.done:
    ret

%endif
