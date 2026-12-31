; Offline stereo renderer. SysV void(void), shared CLI and HUD globals.
global wan64k_synth_render, wan64k_write_wav
global synth_pcm_ptr, synth_pcm_frames, synth_telem, synth_telem_count

section .data
wav_header: db "RIFF"
riff_size: dd 0
 db "WAVEfmt "
 dd 16
 dw 1,2
 dd 44100,176400
 dw 4,16
 db "data"
wav_bytes: dd 0

section .rodata
; F# minor, D, A, E. Semitone offsets from D1.
roots: db 4,0,7,2,4,0,2,4
bassline: db 0,12,0,7,0,0,12,7,0,12,7,0,12,7,0,12
melody: db 7,12,15,12, 16,12,7,12, 12,7,4,7, 11,7,4,2
        db 12,15,19,15, 16,19,16,12, 14,16,11,7, 15,12,7,12
chord: db 0,7,12,7, 0,12,7,19
abs_mask: times 4 dd 0x7fffffff
unity: times 4 dd 1.0
pan_l: dd 1.0,0.87,0.55,0.92
pan_r: dd 0.96,1.0,0.95,0.36
fb: dd 0.34
wet: dd 0.24
gain16: dd 31000.0
fade_rate: dd 0.00004535147
phase_scale: dd 0.0000015117158 ; 1 / (4 * 165375)
pitch_base: dd 3576101.0
ratio12: dd 1.059463094
saw_scale: dd 4.656612873e-10
kick_base: dd 0.005984
kick_sweep: dd 0.01539
pitch_decay: dd 0.99865
kick_decay: dd 0.999788
tick_gain: dd 0.16
tick_decay: dd 0.989
bass_decay: dd 0.99962
damping: dd 0.39
cut_min: dd 0.017
cut_rate: dd 0.0016
acid_gain: dd 0.37
lead_gain: dd 1.48
slew: dd 0.035
body: dd 1.25
bright: dd 0.36
lead_attack: dd 0.003
lead_release: dd 0.998
lead_decay: dd 0.99986
sustain: dd 0.46
arp_gain: dd 1.12
arp_decay: dd 0.99933
hat_decay: dd 0.9976
snare_decay: dd 0.9993
hat_gain: dd 0.17
vib_scale: dd 0.09817477
vib_depth: dd 2.0
fine_clock: dd 5270959.4,5309155.0,5347627.3,5386378.4,5425410.3,5464725.1,5504324.7,5544211.3,4975123.2,5011175.0,5047488.0,5084064.2,5120905.4,5158013.6,5195390.7,5233038.7
mod_gain: dd 0.00008545

section .bss
synth_pcm_ptr: resq 1
synth_pcm_frames: resd 1
synth_telem_count: resd 1
synth_telem: resb 1920*32
; Small offsets relative to rbp in the inner loop.
%macro state32 1
 %1 equ $-audio_state
 resd 1
%endmacro
audio_state:
 state32 grid
 state32 video_clock
 state32 window_n
 state32 energy
 state32 echo_index
 state32 noise_seed
 state32 noise_prev
 state32 kick_angle
 state32 sweep
 state32 kick_env
 state32 click_env
 state32 bass_phase
 state32 bass_freq
 state32 bass_env
 state32 cutoff
 state32 low
 state32 band
 state32 lead_a
 state32 lead_b
 state32 lead_freq
 state32 lead_env
 state32 lead_age
 state32 arp_phase
 state32 arp_freq
 state32 arp_env
 state32 hat_env
 state32 hat_rate
 state32 act
 state32 bass_smooth
 state32 arp_smooth
 state32 scratch_f
channels: resd 4
pitches: resd 64
echo_ring: resq 15504                  ; dotted eighth
module_ptr: resq 1
sample_ptrs: resq 32
%define VOICE_SIZE 80
voices: resb 4*VOICE_SIZE
row_tick: resd 1
beat_tick: resd 1
tick_len: resd 1
song_row: resd 1
tick_left: resd 1
tracker_speed: resd 1
tracker_bpm: resd 1
audio_end:

section .text
wan64k_write_wav:
 sub rsp,8
 mov rdi,[arg_out_audio]
 call create_file
 mov eax,[synth_pcm_frames]
 shl eax,2
 mov [wav_bytes],eax
 add eax,36
 mov [riff_size],eax
 mov esi,wav_header
 mov edx,44
 call write_all
 mov rsi,[synth_pcm_ptr]
 mov edx,[wav_bytes]
 add rsp,8
 jmp write_close

wan64k_synth_render:
 push rbp
 push rbx
 push r12
 push r13
 push r14
 push r15
 push rax
 mov ebp,audio_state
 mov edi,synth_telem
 mov ecx,audio_end-synth_telem
 xor eax,eax
 rep stosb
 mov eax,20
 mov rsi,[arg_seconds]
 test rsi,rsi
 jz .duration
 call number
 dec eax
 cmp eax,119
 ja fatal
 inc eax
.duration:
 imul edx,eax,16
 mov [synth_telem_count],edx
 imul eax,44100
 mov [synth_pcm_frames],eax
 lea esi,[rax*4]
 call allocate
 mov [synth_pcm_ptr],rax
 mov r12,rax
 mov rdi,[arg_music]
 test rdi,rdi
 jz .proc
 call mod_init
.proc:
 movss xmm0,[pitch_base]
 xor ecx,ecx
.notes:
 cvtss2si eax,xmm0
 mov [pitches+rcx*4],eax
 mulss xmm0,[ratio12]
 inc ecx
 cmp ecx,64
 jb .notes
 mov ebx,channels
 xor r13d,r13d
 mov r14d,-1
 mov r15d,synth_telem
 movups xmm7,[unity]
 movups xmm6,[abs_mask]
 mov dword [rbp+grid],165375
.sample:
 cmp dword [rbp+grid],165375
 jb .voice
 sub dword [rbp+grid],165375
 inc r14d
 cmp qword [module_ptr],0
 jne .voice
 call sequence
.voice:
 cmp qword [module_ptr],0
 je .math
 call mod_mix
 jmp .mix
.math:
 call oscillators
.mix:
 movups xmm0,[rbx]
 vandps xmm1,xmm0,xmm6
 movups xmm2,[r15]
 maxps xmm1,xmm2
 minps xmm1,xmm7
 movups [r15],xmm1
 vdpps xmm1,xmm0,[pan_l],0xf1
 vdpps xmm2,xmm0,[pan_r],0xf2
 orps xmm1,xmm2
 mov eax,[rbp+echo_index]
 movq xmm2,[echo_ring+rax*8]
 shufps xmm2,xmm2,0xe1
 vbroadcastss xmm3,[fb]
 vfmadd213ps xmm3,xmm2,xmm1
 movq [echo_ring+rax*8],xmm3
 inc eax
 cmp eax,15504
 jb .ring
 xor eax,eax
.ring:
 mov [rbp+echo_index],eax
 vbroadcastss xmm3,[wet]
 vfmadd231ps xmm1,xmm2,xmm3
 vandps xmm2,xmm1,xmm6
 addps xmm2,xmm7
 divps xmm1,xmm2
 mov eax,[synth_pcm_frames]
 sub eax,r13d
 cvtsi2ss xmm2,eax
 mulss xmm2,[fade_rate]
 minss xmm2,xmm7
 shufps xmm2,xmm2,0
 mulps xmm1,xmm2
 vbroadcastss xmm2,[gain16]
 mulps xmm1,xmm2
 cvtps2dq xmm1,xmm1
 packssdw xmm1,xmm1
 movd [r12+r13*4],xmm1
 pmaddwd xmm1,xmm1
 cvtdq2ps xmm1,xmm1
 addss xmm1,[rbp+energy]
 movss [rbp+energy],xmm1
 inc dword [rbp+window_n]
 add dword [rbp+grid],32
 add dword [rbp+video_clock],16
 cmp dword [rbp+video_clock],44100
 jb .next
 sub dword [rbp+video_clock],44100
 mov eax,r14d
 and eax,3
 imul eax,165375
 add eax,[rbp+grid]
 ; Beat phase at frame end, wrapped before conversion.
 cmp eax,661500
 jb .phase
 sub eax,661500
.phase:
 cvtsi2ss xmm0,eax
 mulss xmm0,[phase_scale]
 cmp qword [module_ptr],0
 je .hud
 ; Four rows per beat at the default six ticks/row.
 mov eax,[tick_len]
 mov ecx,[beat_tick]
 imul ecx,eax
 sub ecx,[tick_left]
 imul eax,24
 cmp ecx,eax
 jb .tracker_phase
 xor ecx,ecx
.tracker_phase:
 cvtsi2ss xmm0,ecx
 cvtsi2ss xmm2,eax
 divss xmm0,xmm2
.hud:
 movss [r15+20],xmm0
 cvtsi2ss xmm0,dword [rbp+act]
 movss [r15+24],xmm0
 cvtsi2ss xmm0,dword [rbp+window_n]
 divss xmm1,xmm0
 mulss xmm1,[saw_scale]
 sqrtss xmm1,xmm1
 movss [r15+28],xmm1
 movss xmm0,[r15]
 mulss xmm0,xmm0
 movss [r15+16],xmm0
 xor eax,eax
 mov [rbp+window_n],eax
 mov [rbp+energy],eax
 add r15d,32
 cmp dword [rbp+act],3
 je .next
 mov eax,r15d
 sub eax,synth_telem
 xor edx,edx
 mov ecx,80*32
 div ecx
 mov [rbp+act],eax
.next:
 inc r13d
 cmp r13d,[synth_pcm_frames]
 jb .sample
 pop rax
 pop r15
 pop r14
 pop r13
 pop r12
 pop rbx
 pop rbp
 ret

; r14 counts sixteenths. The last bar returns to the tonic.
sequence:
 cmp dword [synth_pcm_frames],882000
 jne .bars
 cmp r14d,160
 jbe .bars
 jmp .done
.bars:
 mov eax,r14d
 shr eax,4
 and eax,7
 cmp r14d,160
 jne .root
 mov eax,7
.root:
 movzx edx,byte [roots+rax]
 mov eax,r14d
 and eax,15
 movzx ecx,byte [bassline+rax]
 add ecx,edx
 mov ecx,[pitches+rcx*4]
 mov [rbp+bass_freq],ecx
 movss [rbp+bass_env],xmm7
 mov ecx,r14d
 and ecx,3
 jnz .accent
 movss [rbp+kick_env],xmm7
 movss [rbp+sweep],xmm7
 movss [rbp+click_env],xmm7
 mov dword [rbp+kick_angle],0
.accent:
 imul ecx,17
 add ecx,22
 mov esi,140
 cmp r14d,esi
 cmovb esi,r14d
 add ecx,esi
 cvtsi2ss xmm0,ecx
 mulss xmm0,[cut_rate]
 movss [rbp+cutoff],xmm0
 cmp r14d,43
 jb .done
 and eax,7
 movzx ecx,byte [chord+rax]
 add ecx,edx
 mov ecx,[pitches+rcx*4+36*4]
 mov [rbp+arp_freq],ecx
 movss [rbp+arp_env],xmm7
 movss [rbp+hat_env],xmm7
 movss xmm0,[hat_decay]
 cmp eax,4
 jne .hat
 movss xmm0,[snare_decay]
.hat:
 movss [rbp+hat_rate],xmm0
 cmp r14d,86
 jb .done
 test r14d,1
 jnz .done
 test r14d,2
 jz .note
 cmp r14d,128
 jb .done
.note:
 mov eax,r14d
 shr eax,2
 and eax,31
 movzx eax,byte [melody+rax]
 cmp r14d,160
 jne .phrase
 mov eax,12
.phrase:
 add eax,edx
 mov eax,[pitches+rax*4+24*4]
 mov [rbp+lead_freq],eax
 mov dword [rbp+lead_age],0
.done:
 ret

%macro decay_env 2
 movss xmm0,[rbp+%1]
 mulss xmm0,[%2]
 movss [rbp+%1],xmm0
%endmacro
; Signed phase x in [-1,1], parabolic sine x*(1-|x|).
%macro tone 2
 add [rbp+%1],eax
 cvtsi2ss %2,dword [rbp+%1]
 mulss %2,[saw_scale]
 vandps xmm5,%2,xmm6
 vsubss xmm5,xmm7,xmm5
 mulss %2,xmm5
%endmacro
oscillators:
 imul eax,[rbp+noise_seed],1664525
 add eax,1013904223
 mov [rbp+noise_seed],eax
 cvtsi2ss xmm4,eax
 mulss xmm4,[saw_scale]
 movaps xmm3,xmm4
 subss xmm4,[rbp+noise_prev]
 movss [rbp+noise_prev],xmm3
 decay_env sweep,pitch_decay
 mulss xmm0,[kick_sweep]
 addss xmm0,[kick_base]
 addss xmm0,[rbp+kick_angle]
 movss [rbp+kick_angle],xmm0
 fld dword [rbp+kick_angle]
 fsin
 fstp dword [rbp+scratch_f]
 decay_env kick_env,kick_decay
 mulss xmm0,[rbp+scratch_f]
 movaps xmm1,xmm0
 decay_env click_env,tick_decay
 mulss xmm0,[tick_gain]
 vfmadd231ss xmm1,xmm0,xmm4
 cmp dword [rbp+act],2
 jb .intro
 mulss xmm1,[body]
.intro:
 movss [rbx],xmm1

 ; Chamberlin state-variable low pass with accent-dependent sweep.
 mov eax,[rbp+bass_freq]
 add [rbp+bass_phase],eax
 cvtsi2ss xmm2,dword [rbp+bass_phase]
 mulss xmm2,[saw_scale]
 decay_env bass_env,bass_decay
 vmulss xmm1,xmm0,[rbp+cutoff]
 addss xmm1,[cut_min]
 movss xmm3,[rbp+band]
 movss xmm5,[rbp+low]
 vfmadd231ss xmm5,xmm1,xmm3
 movss [rbp+low],xmm5
 subss xmm2,xmm5
 vfnmadd231ss xmm2,xmm3,[damping]
 vfmadd231ss xmm3,xmm2,xmm1
 movss [rbp+band],xmm3
 subss xmm0,[rbp+bass_smooth]
 mulss xmm0,[slew]
 addss xmm0,[rbp+bass_smooth]
 movss [rbp+bass_smooth],xmm0
 mulss xmm0,xmm5
 mulss xmm0,[acid_gain]
 movss [rbx+4],xmm0

 mov eax,[rbp+lead_freq]
 tone lead_a,xmm1
 mov edx,eax
 shr edx,8
 add eax,edx
 tone lead_b,xmm2
 addss xmm1,xmm2
 ; Add an octave overtone for presence when the two fundamentals beat.
 mov edx,[rbp+lead_a]
 add edx,edx
 cvtsi2ss xmm2,edx
 mulss xmm2,[saw_scale]
 vandps xmm5,xmm2,xmm6
 vsubss xmm5,xmm7,xmm5
 mulss xmm2,xmm5
 vfmadd231ss xmm1,xmm2,[bright]
 mov eax,[rbp+lead_age]
 inc dword [rbp+lead_age]
 movss xmm0,[rbp+lead_env]
 cmp eax,400
 jae .decay
 addss xmm0,[lead_attack]
 minss xmm0,xmm7
 jmp .lead
.decay:
 cmp dword [synth_pcm_frames],882000
 jne .gate
 cmp r14d,160
 jb .gate
 cmp r14d,170
 jbe .hold
.gate:
 cmp eax,9200
 jae .release
.hold:
 mulss xmm0,[lead_decay]
 maxss xmm0,[sustain]
 jmp .lead
.release:
 mulss xmm0,[lead_release]
.lead:
 movss [rbp+lead_env],xmm0
 mulss xmm0,xmm1
 mulss xmm0,[lead_gain]
 movss [rbx+8],xmm0

 mov eax,[rbp+arp_freq]
 tone arp_phase,xmm1
 decay_env arp_env,arp_decay
 subss xmm0,[rbp+arp_smooth]
 mulss xmm0,[slew]
 addss xmm0,[rbp+arp_smooth]
 movss [rbp+arp_smooth],xmm0
 mulss xmm1,xmm0
 mulss xmm1,[arp_gain]
 decay_env hat_env,rbp+hat_rate
 mulss xmm0,[hat_gain]
 vfmadd231ss xmm1,xmm0,xmm4
 movss [rbx+12],xmm1
 ret

; 31-instrument ProTracker. All file offsets are checked before playback.
%macro words_to_bytes 2
 movzx %1,word %2
 bswap %1
 shr %1,15
%endmacro
mod_init:
 sub rsp,8
 call map_file
 add rsp,8
 cmp rdx,1084
 jb fatal
 mov [module_ptr],rax
 mov rsi,rax
 mov eax,[rsi+1080]
 xor eax,0x55555555
 cmp eax,0x7b1e7b18
 je .magic
 cmp eax,0x1b1d1661
 jne fatal
.magic:
 movzx ecx,byte [rsi+950]
 dec ecx
 cmp ecx,127
 ja fatal
 xor eax,eax
.order:
 movzx edi,byte [rsi+952+rcx]
 cmp edi,127
 ja fatal
 cmp eax,edi
 cmovb eax,edi
 dec ecx
 jns .order
 inc eax
 shl eax,10
 add eax,1084
 cmp rax,rdx
 ja fatal
 mov ecx,1084
.events:
 test byte [rsi+rcx],0xe0
 jnz fatal
 add ecx,4
 cmp ecx,eax
 jb .events
 lea rdi,[rsi+20]
 mov ecx,1
.instrument:
 lea r8,[rsi+rax]
 mov [sample_ptrs+rcx*8],r8
 cmp byte [rdi+25],64
 ja fatal
 cmp byte [rdi+24],15
 ja fatal
 words_to_bytes r8d,[rdi+22]
 add rax,r8
 cmp rax,rdx
 ja fatal
 words_to_bytes r9d,[rdi+28]
 cmp r9d,2
 jbe .next
 words_to_bytes r10d,[rdi+26]
 add r9d,r10d
 cmp r9d,r8d
 ja fatal
.next:
 add rdi,30
 inc ecx
 cmp ecx,32
 jb .instrument
 mov dword [row_tick],6
 mov dword [tracker_speed],6
 mov dword [tracker_bpm],125
 ret

; Voice: pointer, Q16.16 position (64-bit), increment, length,
; loop start/end, volume, instrument, period, effect, parameter,
; finetuned clock, portamento target and speed, vibrato phase/speed/depth.
mod_mix:
 dec dword [tick_left]
 jns .play
 mov eax,[row_tick]
 cmp eax,[tracker_speed]
 jb .ticks
 mov dword [row_tick],0
 mov rsi,[module_ptr]
 mov eax,[song_row]
 mov ecx,eax
 shr ecx,6
 movzx edx,byte [rsi+950]
 cmp ecx,edx
 jb .row
 xor eax,eax
 xor ecx,ecx
.row:
 lea edx,[rax+1]
 mov [song_row],edx
 and eax,63
 movzx ecx,byte [rsi+952+rcx]
 shl ecx,6
 add eax,ecx
 shl eax,4
 lea rdi,[rsi+rax+1084]
 mov edx,voices
.event:
 mov ecx,[rdi]
 bswap ecx
 mov eax,ecx
 shr eax,16
 mov r8d,eax
 shr r8d,8
 and r8d,16
 mov r9d,ecx
 shr r9d,12
 and r9d,15
 or r8d,r9d
 jz .period
 mov [rdx+36],r8d
 imul r8d,30
 movzx r8d,byte [rsi+r8+15]
 mov [rdx+32],r8d
.period:
 and eax,4095
 jz .effect
 mov r8d,[rdx+36]
 test r8d,r8d
 jz .effect
 mov [rdx+56],eax
 mov r9d,ecx
 and r9d,0xf00
 cmp r9d,0x300
 je .porta
 cmp r9d,0x500
 jne .trigger
.porta:
 cmp dword [rdx+40],0
 jne .effect
.trigger:
 mov dword [rdx+64],0
 mov [rdx+40],eax
 mov r9,[sample_ptrs+r8*8]
 mov [rdx],r9
 mov qword [rdx+8],0
 imul r8d,30
 lea r8,[rsi+r8-10]
 words_to_bytes r9d,[r8+22]
 mov [rdx+20],r9d
 words_to_bytes r9d,[r8+26]
 mov [rdx+24],r9d
 words_to_bytes r10d,[r8+28]
 cmp r10d,2
 ja .loop
 xor r9d,r9d
 xor r10d,r10d
.loop:
 add r10d,r9d
 mov [rdx+28],r10d
 movzx eax,byte [r8+24]
 mov eax,[fine_clock+rax*4]
 mov [rdx+52],eax
.effect:
 movzx eax,cl
 shr ecx,8
 and ecx,15
 mov [rdx+44],ecx
 mov [rdx+48],eax
 cmp ecx,4
 jne .porta_speed
 mov r8d,eax
 shr r8d,4
 jz .depth
 mov [rdx+68],r8d
.depth:
 and eax,15
 jz .advance
 mov [rdx+72],eax
 jmp .advance
.porta_speed:
 cmp ecx,3
 jne .offset
 test eax,eax
 jz .advance
 mov [rdx+60],eax
.offset:
 cmp ecx,9
 jne .volume
 shl eax,24
 mov [rdx+8],rax
.volume:
 cmp ecx,12
 jne .tempo
 cmp eax,64
 ja .advance
 mov [rdx+32],eax
.tempo:
 cmp ecx,15
 jne .jump
 test eax,eax
 jz .advance
 cmp eax,32
 jae .bpm
 mov [tracker_speed],eax
 jmp .advance
.bpm:
 mov [tracker_bpm],eax
 jmp .advance
.jump:
 cmp ecx,11
 jne .break
 shl eax,6
 mov [song_row],eax
 jmp .advance
.break:
 cmp ecx,13
 jne .advance
 shr eax,4
 imul eax,6
 movzx ecx,byte [rdi+3]
 sub ecx,eax
 and ecx,63
 mov eax,[song_row]
 add eax,63
 and eax,-64
 add eax,ecx
 mov [song_row],eax
.advance:
 add rdi,4
 add edx,VOICE_SIZE
 cmp edx,voices+4*VOICE_SIZE
 jb .event
.ticks:
 mov edi,voices
.fx:
 mov eax,[rdi+40]
 test eax,eax
 jz .next_fx
 mov ecx,[rdi+44]
 mov edx,[rdi+48]
 cmp ecx,14
 je .extended
 cmp dword [row_tick],0
 je .pitch
 test ecx,ecx
 jnz .regular
 ; Arpeggio cycles base, high nibble, low nibble.
 mov r8d,edx
 mov eax,[row_tick]
 xor edx,edx
 mov ecx,3
 div ecx
 mov eax,[rdi+40]
 test edx,edx
 jz .pitch
 cmp edx,1
 jne .arp_low
 shr r8d,4
.arp_low:
 and r8d,15
 cvtsi2ss xmm0,dword [pitches+r8*4]
 divss xmm0,[pitch_base]
 jmp .tune
.extended:
 mov r8d,edx
 and edx,15
 shr r8d,4
 cmp r8d,12
 jne .retrigger
 cmp edx,[row_tick]
 jne .pitch
 mov dword [rdi+32],0
 jmp .pitch
.retrigger:
 cmp dword [row_tick],0
 je .pitch
 cmp r8d,9
 jne .pitch
 test edx,edx
 jz .pitch
 mov ecx,edx
 mov eax,[row_tick]
 xor edx,edx
 div ecx
 mov eax,[rdi+40]
 test edx,edx
 jnz .pitch
 mov qword [rdi+8],0
 jmp .pitch
.regular:
 cmp ecx,5
 je .volume_slide
 cmp ecx,6
 je .volume_slide
 cmp ecx,10
 jne .vibrato
.volume_slide:
 mov ecx,edx
 shr ecx,4
 jnz .up
 neg edx
 mov ecx,edx
.up:
 add ecx,[rdi+32]
 xor edx,edx
 test ecx,ecx
 cmovs ecx,edx
 mov edx,64
 cmp ecx,edx
 cmova ecx,edx
 mov [rdi+32],ecx
 mov ecx,[rdi+44]
 cmp ecx,5
 je .portamento
.vibrato:
 cmp ecx,4
 je .wave
 cmp ecx,6
 jne .check_porta
.wave:
 mov ecx,[rdi+64]
 add ecx,[rdi+68]
 and ecx,63
 mov [rdi+64],ecx
 cvtsi2ss xmm1,ecx
 mulss xmm1,[vib_scale]
 movss [rbp+scratch_f],xmm1
 fld dword [rbp+scratch_f]
 fsin
 fimul dword [rdi+72]
 fmul dword [vib_depth]
 fistp dword [rbp+scratch_f]
 add eax,[rbp+scratch_f]
 mov ecx,1
 cmp eax,ecx
 cmovl eax,ecx
 jmp .pitch
.check_porta:
 cmp ecx,3
 jne .bend
.portamento:
 mov edx,[rdi+60]
 mov ecx,[rdi+56]
 cmp eax,ecx
 jb .raise
 sub eax,edx
 cmp eax,ecx
 cmovl eax,ecx
 jmp .save
.raise:
 add eax,edx
 cmp eax,ecx
 cmovg eax,ecx
 jmp .save
.bend:
 cmp ecx,2
 ja .pitch
 je .plus
 neg edx
.plus:
 add eax,edx
 mov ecx,113
 cmp eax,ecx
 cmovl eax,ecx
 mov ecx,856
 cmp eax,ecx
 cmovg eax,ecx
.save:
 mov [rdi+40],eax
.pitch:
 movaps xmm0,xmm7
.tune:
 mulss xmm0,[rdi+52]
 cvtsi2ss xmm1,eax
 divss xmm0,xmm1
 cvtss2si eax,xmm0
 mov [rdi+16],eax
.next_fx:
 add edi,VOICE_SIZE
 cmp edi,voices+4*VOICE_SIZE
 jb .fx
 inc dword [row_tick]
 mov eax,[beat_tick]
 cmp eax,24
 jb .beat
 xor eax,eax
.beat:
 inc eax
 mov [beat_tick],eax
 mov eax,110250
 xor edx,edx
 div dword [tracker_bpm]
 mov [tick_len],eax
 dec eax
 mov [tick_left],eax
.play:
 mov edi,voices
 xor ecx,ecx
.channel:
 xorps xmm0,xmm0
 mov rax,[rdi+8]
 mov rdx,rax
 shr rdx,16
 mov esi,[rdi+28]
 test esi,esi
 jz .check
 cmp edx,esi
 jb .check
 mov eax,[rdi+24]
 sub esi,eax
 sub edx,eax
 mov r8d,eax
 mov eax,edx
 xor edx,edx
 div esi
 add edx,r8d
 mov eax,edx
 shl rax,16
 mov ax,[rdi+8]
.check:
 cmp edx,[rdi+20]
 jae .store
 mov esi,[rdi+16]
 add rax,rsi
 mov [rdi+8],rax
 mov rsi,[rdi]
 movsx eax,byte [rsi+rdx]
 imul eax,[rdi+32]
 cvtsi2ss xmm0,eax
 mulss xmm0,[mod_gain]
.store:
 movss [rbx+rcx*4],xmm0
 add edi,VOICE_SIZE
 inc ecx
 cmp ecx,4
 jb .channel
 ret
