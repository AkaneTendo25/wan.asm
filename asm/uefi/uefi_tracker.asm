; M.K. and 5CHN replay. Channel sample positions use 48.16 fixed point.
struc voice
 .data: resq 1
 .pos: resq 1
 .limit: resd 1
 .loop: resd 1
 .span: resd 1
 .pitch: resd 1
 .target: resd 1
 .volume: resd 1
 .tune: resd 1
 .step: resd 1
 .fx: resb 1
 .param: resb 1
 .porta: resb 1
 .vibrato: resb 1
 .phase: resd 1
 .instrument: resd 1
 .gain: resd 1
 .stage: resd 1
endstruc
section .rodata
; PAL sample rate multiplier, semitone offsets and signed MOD finetunes.
arp_ratio: dd 65536,69433,73562,77936,82570,87480,92682,98193,104032,110218,116772,123715,131072,138866,147123,155872
fine_ratio: dd 5270995,5309191,5347663,5386415,5425447,5464762,5504362,5544249,4975157,5011209,5047522,5084099,5120940,5158048,5195426,5233074
section .bss
pcm_bytes: resd 1
mod_base: resq 1
mod_output: resq 1
mod_samples: resq 31
mod_channels: resd 1
mod_voices: resb voice_size*5
mod_speed: resd 1
mod_bpm: resd 1
mod_order: resd 1
mod_row: resd 1
mod_tick: resd 1
mod_jump: resd 1
mod_break: resd 1
mod_echo: resd 2
mod_state_end:
%ifdef UEFI
%ifndef UEFI_BS
; One signed sample per voice per PCM frame for the live scope.
mod_scope: resb 44100*30*5
%endif
%endif
section .text
; rdi PCM, rsi module, rdx exact file size. Validate every referenced
; pattern and sample extent before exposing any pointer to the mixer.
tracker_render:
%ifmacro save 0
    save
%else
    ; Standalone ELF library has no executable syscall macros.
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
%endif
    mov [mod_base],rsi
    mov [mod_output],rdi
    mov dword [pcm_bytes],0
    lea rdi,[mod_voices]
    xor eax,eax
    mov ecx,mod_state_end-mod_voices
    rep stosb
%ifdef UEFI
%ifndef UEFI_BS
    lea rdi,[mod_scope]
    mov ecx,44100*30*5
    rep stosb
%endif
%endif
    cmp rdx,1084
    jb .done
    mov dword [mod_channels],4
    cmp dword [rsi+1080],'M.K.'
    je .format
%ifndef UEFI
    cmp dword [rsi+1080],'4CHN'
    je .format
%endif
    cmp dword [rsi+1080],'5CHN'
    jne .done
    inc dword [mod_channels]
.format:
    movzx ecx,byte [rsi+950]
    dec ecx
    cmp ecx,127
    ja .done
    xor eax,eax
.orders:
    movzx edi,byte [rsi+952+rcx]
    cmp eax,edi
    cmovb eax,edi
    dec ecx
    jns .orders
    inc eax
    imul eax,[mod_channels]
    shl eax,8
    lea rax,[rsi+rax+1084]
    add rdx,rsi
    lea rdi,[mod_samples]
    mov ecx,31
.samples:
    stosq
    movzx ebx,word [rsi+42]
    xchg bl,bh
    lea rax,[rax+rbx*2]
    add rsi,30
    loop .samples
    cmp rax,rdx
    ja .done
    mov dword [mod_speed],6
    mov dword [mod_bpm],125
    mov r12,[mod_output]
    lea r13,[r12+44100*30*4]
.row:
    mov rsi,[mod_base]
    mov eax,[mod_order]
    cmp al,[rsi+950]
    jae .end
    movzx eax,byte [rsi+952+rax]
    shl eax,6
    add eax,[mod_row]
    imul eax,[mod_channels]
    shl eax,2
    lea r14,[rsi+rax+1084]
    mov dword [mod_jump],-1
    mov dword [mod_break],-1
    mov dword [mod_tick],0
.tick:
%ifndef UEFI
    ; A note at an exact window boundary belongs to the new frame.
    cmp dword [telem_left],0
    jne .updating
    call telemetry_open
.updating:
%endif
    lea rbx,[mod_voices]
    xor ebp,ebp
.update:
    lea rsi,[r14+rbp*4]
    call mod_update
    add rbx,voice_size
    inc ebp
    cmp ebp,[mod_channels]
    jb .update
    mov eax,110250
    xor edx,edx
    div dword [mod_bpm]
    mov r15d,eax
%ifndef UEFI
    ; Snapshot after tick effects. Peaks and triggers accumulate in place,
    ; so a short final window needs no separate flush.
    cmp dword [telem_left],0
    je .snapshot
%endif
.mix:
%ifndef UEFI
    cmp dword [telem_left],0
    jne .mix_ready
    call telemetry_open
.snapshot:
    call telemetry_window
.mix_ready:
    dec dword [telem_left]
%endif
    xor r8d,r8d
    xor r9d,r9d
    lea rbx,[mod_voices]
    xor ebp,ebp
.voice:
    mov rsi,[rbx+voice.data]
    test rsi,rsi
    jz .next
    mov rax,[rbx+voice.pos]
    shr rax,16
    cmp eax,[rbx+voice.limit]
    jb .read
    mov ecx,[rbx+voice.span]
    cmp ecx,2
    jbe .next
    sub eax,[rbx+voice.limit]
    xor edx,edx
    div ecx
    mov eax,[rbx+voice.loop]
    add ecx,eax
    mov [rbx+voice.limit],ecx
    add eax,edx
    mov edx,eax
    shl rdx,16
    mov dx,[rbx+voice.pos]
    mov [rbx+voice.pos],rdx
.read:
    movsx eax,byte [rsi+rax]
    imul eax,[rbx+voice.volume]
    mov ecx,[rbx+voice.step]
    add [rbx+voice.pos],rcx
    cmp dword [mod_channels],5
    jne .pan
    ; Five-channel wavetable mode. Gain is Q15. C00 releases the
    ; current voice, a new trigger starts the attack from silence.
    mov ecx,[rbx+voice.gain]
    cmp dword [rbx+voice.stage],0
    jne .decay
    add ecx,128
    cmp ecx,32768
    jb .apply
    inc dword [rbx+voice.stage]
    jmp .apply
.decay:
    cmp dword [rbx+voice.stage],2
    je .release
    cmp ecx,24576
    jbe .apply
    sub ecx,4
    jmp .apply
.release:
    sub ecx,8
    jns .apply
    mov qword [rbx+voice.data],0
    jmp .next
.apply:
    mov [rbx+voice.gain],ecx
    imul eax,ecx
    sar eax,15
    cmp ebp,4
    jne .pan
    sar eax,1
    call mod_scope_sample
    add r9d,eax
    add r8d,eax
    jmp .next
.pan:
    call mod_scope_sample
    cmp ebp,1
    je .right
    cmp ebp,2
    je .right
    add r8d,eax
    jmp .next
.right:
    add r9d,eax
.next:
    add rbx,voice_size
    inc ebp
    cmp ebp,[mod_channels]
    jb .voice
    ; 150 ms low-pass cross feedback, gain 1/4. The already rendered
    ; output doubles as a stereo delay line.
    mov rax,r12
    sub rax,[mod_output]
    cmp rax,6615*4
    jb .store
%macro echo_tap 3
    movsx eax,word [r12-6615*4+%1]
    add eax,[mod_echo+%2]
    sar eax,1
    mov [mod_echo+%2],eax
    sar eax,2
    add %3,eax
%endmacro
    echo_tap 2,0,r8d
    echo_tap 0,4,r9d
.store:
    mov [r12],r8w
    mov [r12+2],r9w
    add r12,4
    cmp r12,r13
    jae .end
    dec r15d
    jnz .mix
    inc dword [mod_tick]
    mov eax,[mod_tick]
    cmp eax,[mod_speed]
    jb .tick
    mov eax,[mod_jump]
    mov ecx,[mod_break]
    cmp eax,-1
    jne .jump
    cmp ecx,-1
    jne .advance
    inc dword [mod_row]
    cmp dword [mod_row],64
    jb .row
.advance:
    mov eax,[mod_order]
    inc eax
.jump:
    cmp eax,[mod_order]
    jbe .end
    mov [mod_order],eax
    cmp ecx,64
    jb .set
    xor ecx,ecx
.set:
    mov [mod_row],ecx
    jmp .row
.end:
    sub r12,[mod_output]
%ifndef UEFI
    cmp byte [telem_active],0
    jne .exact
%endif
    and r12d,-256
%ifndef UEFI
.exact:
%endif
    mov [pcm_bytes],r12d
.done:
%ifmacro restore 0
    restore
%else
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
%endif

mod_scope_sample:
%ifndef UEFI
    mov rcx,[telem_frame]
    test rcx,rcx
    jz .skip
    mov edx,eax
    neg edx
    cmovs edx,eax
    shr edx,5
    cmp edx,255
    jbe .bounded
    mov dl,255
.bounded:
    cmp dl,[rcx+rbp]
    jbe .skip
    mov [rcx+rbp],dl
.skip:
%endif
%ifdef UEFI
%ifndef UEFI_BS
    mov rdx,r12
    sub rdx,[mod_output]
    shr rdx,2
    lea rdx,[rdx+rdx*4]
    add rdx,rbp
    lea rcx,[mod_scope]
    push rax
    sar eax,6
    mov [rcx+rdx],al
    pop rax
%endif
%endif
    ret

; rbx voice, rsi four-byte cell
mod_update:
    cmp dword [mod_tick],0
    jne .effect
    movzx eax,byte [rsi]
    and eax,0xf0
    movzx ecx,byte [rsi+2]
    mov edx,ecx
    and ecx,15
    mov [rbx+voice.fx],cl
    mov cl,[rsi+3]
    mov [rbx+voice.param],cl
    shr edx,4
    or eax,edx
    jz .note
    cmp eax,31
    ja .note
    mov [rbx+voice.instrument],eax
    imul edi,eax,30
    add rdi,[mod_base]
    movzx eax,byte [rdi+15]
    mov [rbx+voice.volume],eax
    movzx eax,byte [rdi+14]
    and eax,15
    mov [rbx+voice.tune],eax
.note:
    movzx eax,word [rsi]
    xchg ah,al
    and eax,4095
    jz .effect
    mov [rbx+voice.target],eax
    cmp byte [rbx+voice.fx],3
    je .effect
    mov [rbx+voice.pitch],eax
    mov eax,[rbx+voice.instrument]
    test eax,eax
    jz .effect
%ifndef UEFI
    mov rdx,[telem_frame]
    test rdx,rdx
    jz .no_trigger
    mov byte [rdx+5+rbp],1
.no_trigger:
%endif
    lea rdi,[mod_samples]
    mov rdx,[rdi+rax*8-8]
    mov [rbx+voice.data],rdx
    mov qword [rbx+voice.pos],0
    mov dword [rbx+voice.phase],0
    mov qword [rbx+voice.gain],0
    imul edi,eax,30
    add rdi,[mod_base]
%macro mod_words 2
    movzx eax,word [rdi+%1]
    xchg ah,al
    add eax,eax
    mov [rbx+%2],eax
%endmacro
    mod_words 12,voice.limit
    mod_words 16,voice.loop
    mod_words 18,voice.span
    add eax,[rbx+voice.loop]
    cmp eax,[rbx+voice.limit]
    jbe .effect
    mov dword [rbx+voice.span],0
.effect:
    movzx ecx,byte [rbx+voice.param]
    movzx edx,byte [rbx+voice.fx]
    mov edi,[rbx+voice.pitch]
    cmp dword [mod_tick],0
    jne .later
    cmp dl,3
    jne .vib
    test cl,cl
    jz .rate
    mov [rbx+voice.porta],cl
.vib:
    cmp dl,4
    jne .control
    mov al,[rbx+voice.vibrato]
    test cl,15
    jnz .depth
    and al,15
    or cl,al
.depth:
    test cl,0xf0
    jnz .speed
    mov al,[rbx+voice.vibrato]
    and al,0xf0
    or cl,al
.speed:
    mov [rbx+voice.vibrato],cl
.control:
    cmp dl,11
    jne .volume
    mov [mod_jump],ecx
.volume:
    cmp dl,12
    jne .break
    test ecx,ecx
    jnz .setvol
    cmp dword [mod_channels],5
    jne .setvol
    mov dword [rbx+voice.stage],2
    jmp .rate
.setvol:
    mov [rbx+voice.volume],ecx
.break:
    cmp dl,13
    jne .tempo
    mov eax,ecx
    shr eax,4
    imul eax,10
    and ecx,15
    add eax,ecx
    mov [mod_break],eax
.tempo:
    cmp dl,15
    jne .rate
    test ecx,ecx
    jz .rate
    cmp ecx,32
    jae .bpm
    mov [mod_speed],ecx
    jmp .rate
.bpm:
    mov [mod_bpm],ecx
    jmp .rate
.later:
    cmp dl,10
    jne .slide
    mov eax,ecx
    shr eax,4
    jnz .up
    neg ecx
    mov eax,ecx
.up:
    add [rbx+voice.volume],eax
    jmp .rate
.slide:
    cmp dl,4
    jne .linear
    movzx eax,byte [rbx+voice.vibrato]
    mov ecx,eax
    and ecx,15
    shr eax,4
    shl eax,2
    add [rbx+voice.phase],eax
    movzx eax,byte [rbx+voice.phase]
    lea rdx,[demo_sine]
    movzx eax,byte [rdx+rax]
    sub eax,127
    imul eax,ecx
    sar eax,6
    add edi,eax
    jmp .rate
.linear:
    cmp dl,3
    jne .down
    movzx ecx,byte [rbx+voice.porta]
    mov eax,[rbx+voice.target]
    cmp edi,eax
    ja .towards
    add edi,ecx
    cmp edi,eax
    cmova edi,eax
    jmp .save
.towards:
    sub edi,ecx
    cmp edi,eax
    cmovl edi,eax
    jmp .save
.down:
    cmp dl,1
    je .subtract
    cmp dl,2
    jne .rate
    add edi,ecx
    jmp .save
.subtract:
    sub edi,ecx
.save:
    mov eax,113
    cmp edi,eax
    cmovl edi,eax
    mov eax,856
    cmp edi,eax
    cmovg edi,eax
    mov [rbx+voice.pitch],edi
.rate:
    mov eax,[rbx+voice.volume]
    xor ecx,ecx
    test eax,eax
    cmovs eax,ecx
    mov ecx,64
    cmp eax,ecx
    cmova eax,ecx
    mov [rbx+voice.volume],eax
    mov eax,1
    cmp edi,eax
    cmovl edi,eax
    mov ecx,[rbx+voice.tune]
    lea rax,[fine_ratio]
    mov esi,[rax+rcx*4]
    cmp byte [rbx+voice.fx],0
    jne .divide
    mov eax,[mod_tick]
    xor edx,edx
    mov ecx,3
    div ecx
    test edx,edx
    jz .divide
    movzx eax,byte [rbx+voice.param]
    cmp edx,2
    je .low
    shr eax,4
.low:
    and eax,15
    lea rcx,[arp_ratio]
    mov eax,[rcx+rax*4]
    imul rsi,rax
    shr rsi,16
.divide:
    mov eax,esi
    xor edx,edx
    div edi
    mov [rbx+voice.step],eax
    ret

%ifndef UEFI
section .bss
telem_pcm: resb 44100*30*4
telem_frame: resq 1
telem_next: resq 1
telem_count: resd 1
telem_capacity: resd 1
telem_left: resd 1
telem_prev: resb 1
telem_active: resb 1
section .text
telemetry_open:
    mov eax,[telem_count]
    cmp eax,[telem_capacity]
    jae .full
    mov rdi,[telem_next]
    mov [telem_frame],rdi
    mov rsi,rdi
    xor eax,eax
    mov ecx,4
    rep stosq
    mov [telem_next],rdi
    inc dword [telem_count]
    ret
.full:
    mov qword [telem_frame],0
    ret

telemetry_window:
    mov dword [telem_left],735
    mov rsi,[telem_frame]
    test rsi,rsi
    jz .done
    mov eax,[mod_order]
    mov [rsi+10],al
    cmp al,[telem_prev]
    setne [rsi+22]
    mov [telem_prev],al
    mov eax,[mod_row]
    mov [rsi+11],al
    shl eax,14
    mov [rsi+14],ax
    mov eax,[mod_tick]
    shl eax,14
    xor edx,edx
    div dword [mod_speed]
    add [rsi+14],ax
    mov eax,[mod_bpm]
    mov [rsi+12],ax
    mov rax,r12
    sub rax,[mod_output]
    shr eax,2
    mov [rsi+16],eax
    mov eax,[mod_channels]
    mov [rsi+20],al
    mov eax,[mod_speed]
    mov [rsi+21],al
.done:
    ret

; SysV (data, bytes, optional PCM, cap, frames, limit, &written, &count).
; The delay line must remain available even for a null or short PCM sink.
global wan_gpu_mod_telemetry:function
wan_gpu_mod_telemetry:
    mov r10,[rsp+8]
    mov r11,[rsp+16]
    test r10,r10
    jz .bad
    test r11,r11
    jz .bad
    mov dword [r10],0
    mov dword [r11],0
    test rdi,rdi
    jz .bad
    test r9d,r9d
    jz .setup
    test r8,r8
    jz .bad
.setup:
    push rdx
    push rcx
    sub rsp,8
    mov [telem_next],r8
    mov [telem_capacity],r9d
    mov dword [telem_count],0
    mov dword [telem_left],0
    mov byte [telem_prev],255
    mov byte [telem_active],1
    mov edx,esi
    mov rsi,rdi
    lea rdi,[telem_pcm]
    call tracker_render
    mov byte [telem_active],0
    mov qword [telem_frame],0
    mov dword [telem_capacity],0
    add rsp,8
    pop rcx
    pop rdi
    mov eax,[pcm_bytes]
    test eax,eax
    jz .bad
    mov rdx,[rsp+16]
    mov esi,[telem_count]
    mov [rdx],esi
    test rdi,rdi
    jz .ok
    cmp ecx,eax
    cmova ecx,eax
    and ecx,-4
    mov rdx,[rsp+8]
    mov [rdx],ecx
    lea rsi,[telem_pcm]
    rep movsb
.ok:
    xor eax,eax
    ret
.bad:
    mov eax,-1
    ret
%endif
