; Intel HD Audio. Poll one verb at a time, no interrupt handler or refill.
section .rodata
render_msg: db 'MOD render ms=',0
; Fixed-size slot in the on-disk PE. The FAT image builder can populate
; this copy without changing section offsets or the source EFI.
embedded_signature: db 'WANMOD01'
embedded_size: dd embedded_mod_end - embedded_mod
embedded_mod:
    incbin "examples/hypernova.mod"
embedded_mod_end:
    times 6144 - (embedded_mod_end - embedded_mod) db 0
mod_path: dw '\','M','U','S','I','C','.','M','O','D',0
hda_msg: db 'HDA RUN 44100 stereo MUSIC.MOD',13,10,0
hda_embedded: db 'HDA RUN 44100 stereo embedded',13,10,0
mute_msg: db 'HDA toggle',13,10,0
section .bss
hda_command: resw 1
hda_touched: resb 1
hda_bar: resq 1
hda_bdf: resd 1
hda_dma: resq 1
hda_stream: resq 1
hda_codec: resd 1
hda_afg: resd 1
hda_first: resd 1
hda_end: resd 1
hda_wp: resd 1
section .text
hda_config:
    mov dx,0xcf8
    out dx,eax
    add dx,4
    in eax,dx
    ret

; Called before installing the identity map, or from the firmware build.
hda_find:
    mov r8d,0x80000000
    mov r9d,0x80010000
.scan:
    lea eax,[r8+8]
    call hda_config
    shr eax,16
    cmp ax,0x403
    je .found
    cmp ax,0x604
    jne .next
    lea eax,[r8+24]
    call hda_config
    and eax,0xff0000
    add eax,0x80010000
    cmp eax,r9d
    cmova r9d,eax
.next:
    add r8d,256
    cmp r8d,r9d
    jb .scan
    ret
.found:
%ifndef UEFI_BS
    cmp byte [auto_mode],0
    je .vendor_ok
    mov eax,r8d
    call hda_config
    cmp ax,0x8086
    jne .next
.vendor_ok:
%endif
    lea eax,[r8+16]
    call hda_config
    test al,1
    jnz .next
    mov ecx,eax
    and ecx,-16
    and al,6
    cmp al,4
    jne .low
    lea eax,[r8+20]
    call hda_config
    shl rax,32
    or rcx,rax
.low:
    test rcx,rcx
    jz .next
    mov [hda_bar],rcx
    mov [hda_bdf],r8d
    ret

hda_delay:
    imul rcx,[tsc_ms],2
    call ticks
    add rcx,rax
.wait:
    pause
    call ticks
    cmp rax,rcx
    jb .wait
    ret

; rbx controller, edi NID, eax verb+payload. Return eax response.
hda_verb:
    mov edx,edi
    shl edx,20
    or eax,edx
    or eax,[hda_codec]
    mov ecx,[hda_wp]
    inc cl
    mov [hda_wp],ecx
    mov rdx,[hda_dma]
    mov [rdx+rcx*4],eax
    mfence
    mov [rbx+0x48],cx
    mov eax,200000
.wait:
    cmp [rbx+0x58],cl
    je .ready
    pause
    dec eax
    jnz .wait
    ; Abort the entire graph walk on a dead codec.
    mov rsp,r15
    jmp hda_failed
.ready:
    mov byte [rbx+0x5d],1       ; acknowledge RINTCNT before queuing the next verb
    lfence
    mov eax,[rdx+1024+rcx*8]
    ret

%macro verb 1
    mov eax,%1
    call hda_verb
%endmacro

; Search backward from a pin through selectors and mixers. Reject cycles
; by limiting path depth. Select and unmute only on a successful return.
hda_route:
    save
    mov ebp,edi
    verb 0xf0009
    mov r12d,eax
    shr eax,20
    and eax,15
    jz .dac
    cmp eax,4
    ja .fail
    cmp eax,1
    je .fail
    cmp r14d,7
    jae .fail
    verb 0xf000e
    mov r13d,eax
    and r13d,127
    test al,128
    jnz .fail
    xor r10d,r10d
.child:
    cmp r10d,r13d
    jae .fail
    mov edi,ebp
    lea eax,[r10+0xf0200]
    call hda_verb
    movzx edi,al
    cmp edi,[hda_first]
    jb .next
    cmp edi,[hda_end]
    jae .next
    push r10
    push r11
    inc r14d
    call hda_route
    dec r14d
    pop r11
    pop r10
    test eax,eax
    jnz .select
.next:
    inc r10d
    jmp .child
.select:
    mov edi,ebp
    lea eax,[r10+0x70100]
    call hda_verb
    test r12b,2
    jz .power
    cmp r10d,15
    ja .power
    mov eax,r10d
    shl eax,8
    or eax,0x37000
    call hda_verb
    jmp .power
.dac:
    test r12d,0x200
    jnz .fail
    verb 0x70500
    verb 0x70610
    verb 0x24011
.power:
    test r12d,0x400
    jz .amp
    verb 0x70500
.amp:
    test r12b,4
    jz .success
    test r12b,8
    jnz .caps
    mov edi,[hda_afg]
.caps:
    verb 0xf0012
    mov edi,ebp
    and eax,127
    or eax,0x3b000
    call hda_verb
.success:
    mov eax,1
    restore
.fail:
    xor eax,eax
    restore

hda_start:
    save
%ifdef UEFI_BS
    call hda_find
%endif
    mov rbx,[hda_bar]
%ifdef UEFI_BS
    test rbx,rbx
    jz hda_done
%endif
    lea rdi,[mod_path]
    xor esi,esi
    call timed_load
    test rax,rax
    jnz .external
    mov edx,[embedded_size]
    test edx,edx
    jz hda_done
    cmp edx,6144
    ja hda_done
    lea rax,[embedded_mod]
.external:
    mov r12,rax
    mov r13,rdx
    ; One page for CORB/RIRB/BDL followed by contiguous PCM. PCI DMA
    ; is coherent on x86. Keep even the sample payload below 4 GiB.
%ifdef UEFI_BS
    sub rsp,48
    mov eax,0xffffffff
    mov [rsp+32],rax
    mov ecx,1
    mov edx,2
    mov r8d,1+(44100*30*4+4095)/4096
    lea r9,[rsp+32]
    mov rax,[efi_bs]
    call [rax+0x28]
    mov rcx,[rsp+32]
    add rsp,48
    test rax,rax
    jnz .release
    mov rax,rcx
%else
    mov esi,4096+44100*30*4
    call try_alloc_low
    test rax,rax
    jz .release
%endif
    mov [hda_dma],rax
    mov r14,rax
    call ticks
    xchg rax,r14
    lea rdi,[rax+4096]
    mov rsi,r12
    mov rdx,r13
    call tracker_render
    call ticks
    sub rax,r14
    xor edx,edx
    div qword [tsc_ms]
    lea rsi,[render_msg]
    call serial_str
    call serial_dec
    lea rsi,[str_crlf]
    call serial_str
.release:
    lea rdi,[embedded_mod]
    cmp rdi,r12
    je .resident
    mov rdi,r12
    mov rsi,r13
    call deallocate
.resident:
    cmp dword [pcm_bytes],0
    jne .play
    mov rdi,[hda_dma]
    test rdi,rdi
    jz hda_done
%ifdef UEFI_BS
    sub rsp,32
    mov rcx,rdi
    mov edx,1+(44100*30*4+4095)/4096
    mov rax,[efi_bs]
    call [rax+0x30]
    add rsp,32
%else
    mov esi,4096+44100*30*4
    call deallocate
%endif
    mov qword [hda_dma],0
    jmp hda_done
.play:
    test rbx,rbx
    jz hda_done
    mov r15,rsp
    mov eax,[hda_bdf]
    add eax,4
    call hda_config
    cmp byte [hda_touched],0
    jne .cmd_saved
    mov [hda_command],ax
    mov byte [hda_touched],1
.cmd_saved:
    or ax,6
    out dx,ax
    mov dword [rbx+0x20],0
    mov dword [rbx+8],0
    call hda_delay
    test byte [rbx+8],1
    jnz hda_done
    mov dword [rbx+8],1
    call hda_delay
    test byte [rbx+8],1
    jz hda_done
    movzx eax,word [rbx+14]
    and eax,0x7fff
    jz hda_done
    bsf eax,eax
    shl eax,28
    mov [hda_codec],eax
    mov rsi,[hda_dma]
    mov [rbx+0x40],esi
    mov dword [rbx+0x44],0
    mov byte [rbx+0x4e],2
    mov word [rbx+0x48],0
    mov word [rbx+0x4a],0x8000
    mov word [rbx+0x4a],0
    add esi,1024
    mov [rbx+0x50],esi
    mov dword [rbx+0x54],0
    mov byte [rbx+0x5e],2
    mov word [rbx+0x58],0x8000
    mov word [rbx+0x5a],1
    mov byte [rbx+0x5c],3
    mov byte [rbx+0x4c],2
    xor edi,edi
    verb 0xf0004
    movzx ebp,al
    shr eax,16
    mov edi,eax
.group:
    dec ebp
    js hda_failed
    verb 0xf0005
    cmp al,1
    je .audio
    inc edi
    jmp .group
.audio:
    mov [hda_afg],edi
    verb 0x70500
    call hda_delay
    verb 0xf0004
    movzx ebp,al
    shr eax,16
    mov [hda_first],eax
    add eax,ebp
    mov [hda_end],eax
    mov ebp,[hda_first]
.pin:
    cmp ebp,[hda_end]
    jae hda_failed
    mov edi,ebp
    inc ebp
    verb 0xf0009
    shr eax,20
    and eax,15
    cmp eax,4
    jne .pin
    verb 0xf000c
    test al,16
    jz .pin
    verb 0xf1c00
    shr eax,20
    and eax,15
    cmp eax,2
    ja .pin
    xor r14d,r14d
    call hda_route
    test eax,eax
    jz .pin
    lea edi,[rbp-1]
    verb 0x70c02
    verb 0x707c0
    movzx eax,word [rbx]
    test eax,0xf000
    jz hda_failed
    shr eax,8
    and eax,15
    shl eax,5
    lea rbp,[rbx+rax+0x80]
    mov byte [rbp],1
    call hda_delay
    mov byte [rbp],0
    call hda_delay
    mov rdi,[hda_dma]
    add rdi,3072
    lea rax,[rdi+1024]
    mov [rdi],rax
    mov ecx,[pcm_bytes]
    mov [rbp+8],ecx
    shr ecx,1
    mov [rdi+8],rcx
    add rax,rcx
    mov [rdi+16],rax
    mov [rdi+24],rcx
    mov [rbp+24],edi
    mov dword [rbp+28],0
    mov word [rbp+12],1
    mov word [rbp+18],0x4011
    mov byte [rbp+2],0x10
    mfence
    mov byte [rbp],2
    test byte [rbp],2
    jz hda_failed
    mov [hda_stream],rbp
    lea rsi,[hda_msg]
    lea rax,[embedded_mod]
    cmp r12,rax
    je .embedded_log
%ifdef GP104_LIVE
    lea rax,[live_embedded_mod]
    cmp r12,rax
    jne .log
.embedded_log:
%else
    jne .log
.embedded_log:
%endif
    lea rsi,[hda_embedded]
.log:
    call serial_str
hda_failed:
    mov byte [rbx+0x4c],0
    mov byte [rbx+0x5c],0
hda_done:
    restore

%ifndef UEFI_BS
hda_play_pcm:
    save
    mov rbx,[hda_bar]
    mov r12,[mod_base]
    jmp hda_start.play
%endif
hda_toggle:
    mov rax,[hda_stream]
    test rax,rax
    jz .done
    xor byte [rax],2
    lea rsi,[mute_msg]
    jmp serial_str
.done:
    ret
