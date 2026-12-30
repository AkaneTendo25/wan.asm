section .rodata
syn_pcm_ext: db ".pcm",0
syn_video_ext: db ".bgra",0
syn_seed: db "1337",0
syn_low: dd 0.35
syn_high: dd 0.90
syn_live_base: dd 0.14
syn_live_gain: dd 0.24
syn_clip_base: dd 0.35
syn_clip_gain: dd 0.30
syn_pattern: dd 0.25
syn_quarter: dd 0.25
syn_half: dd 0.5
syn_bass: dd 0.75
syn_sixteen: dd 16.0
syn_morph_frames: dd 95.0
syn_kck_atk: dd 0.85
syn_kck_dec: dd 0.52
syn_beat_amp: dd 0.0
syn_punch_amp: dd 60.0
syn_hundred_f: dd 100.0
; 17-point SLERP arc-length LUT (u = 0/16 .. 16/16), mild ease default before GPU calibration
syn_morph_lut:
 dd 0.0000, 0.0602, 0.1841, 0.3363, 0.4530, 0.5302, 0.5949, 0.6217
 dd 0.6408, 0.6660, 0.6988, 0.7476, 0.8144, 0.8812, 0.9220, 0.9674, 1.0000
syn_manual_step: dd 0.05
syn_lora_step: dd 0.1
section .bss
syn_state: resb 64
syn_telem: resb 1800*32
syn_hist: resd 20
syn_map: resq 1
syn_packed: resq 1
syn_prev: resq 1
syn_beat: resq 1
syn_a: resq 1
syn_b: resq 1
syn_negative: resq 1
syn_index: resd 1
syn_limit: resd 1
syn_cursor: resd 1
syn_valid: resd 1
syn_carry: resd 1
syn_prev_frames: resd 1
syn_kck_env: resd 1
syn_pixels: resd 1
syn_area: resd 1
syn_times: resd 1024
syn_deltas: resd 1024
syn_ema: resd 1
syn_manual: resd 1
syn_lora_manual: resd 1
syn_fd: resq 1
syn_tokens: resd 18
syn_tokens_b: resd 18
syn_labels_a: resb 9*16
syn_labels_b: resb 9*16
syn_has_b_words: resd 1
syn_ids: resd 512
syn_path: resb 4096
section .text
synth_options:
 save
 mov dword [frames],5
%ifdef WIN64
 cmp qword [arg_ui],0
 jne .interactive
%endif
 cmp qword [arg_ui_record],0
 je fatal
.interactive:
 cmp qword [arg_music],0
 je fatal
 cmp qword [arg_seed],0
 jne .seed
 lea rax,[syn_seed]
 mov [arg_seed],rax
.seed:
 mov rsi,[arg_synth_mode]
 test rsi,rsi
 jz .script
 cmp byte [rsi],'c'
 je .clip
 cmp byte [rsi],'l'
 jne fatal
 cmp dword [rsi+1],'ive'
 jne fatal
 mov dword [hud_live],1
 jmp .script
.clip:
 cmp dword [rsi+1],'lip'
 jne fatal
.script:
 mov rsi,[arg_synth_script]
 test rsi,rsi
 jz .music
 cmp dword [rsi],'demo'
 jne fatal
 cmp byte [rsi+4],0
 jne fatal
 mov dword [hud_demo_mode],1
 mov dword [hud_fps],16
 mov dword [hud_live],1
.music:
 mov rsi,[arg_music]
 call map_file
 mov rdi,rax
 mov rsi,rdx
 xor edx,edx
 xor ecx,ecx
 lea r8,[syn_telem]
 mov r9d,1800
 lea rax,[telem_count]
 push rax
 lea rax,[syn_limit]
 push rax
 checked wan_gpu_mod_telemetry
 add rsp,16
 mov rsi,[arg_synth_frames]
 test rsi,rsi
 jz .auto
 call number
 test eax,eax
 jnz .limit
.auto:
 mov eax,[telem_count]
 inc eax
 shr eax,1
.limit:
 mov [syn_limit],eax
 mov eax,[xray_tok0]
 mov [hud_slot],eax
 restore

; Parse up to 9 words of a text prompt into 9x16 label table and 9x8 token spans.
; rdi = text ptr (may be 0), rsi = labels_dst (9*16), rdx = tokens_dst (9*8).
synth_parse_words:
 save
 mov r12,rdi
 mov r15,rdi
 mov r13,rsi
 mov r14,rdx
 xor eax,eax
.defaults:
 mov [r14+rax*8],eax
 mov [r14+rax*8+4],eax
 lea rcx,[rax*8]
 add rcx,rcx
 mov dword [r13+rcx],'TOK0'
 add [r13+rcx+3],al
 mov qword [r13+rcx+4],0
 mov dword [r13+rcx+12],0
 inc eax
 cmp eax,9
 jb .defaults
 xor ebx,ebx
 xor ebp,ebp
.next:
 test r12,r12
 jz .done
.spaces:
 mov al,[r12]
 test al,al
 jz .done
 cmp al,32
 ja .word
 inc r12
 jmp .spaces
.word:
 mov [r14],ebx
 xor ecx,ecx
.char:
 mov al,[r12]
 cmp al,32
 jbe .count
 inc r12
 cmp ecx,15
 jae .char
 cmp al,126
 jbe .ascii
 mov al,'?'
.ascii:
 mov [r13+rcx],al
 inc ecx
 jmp .char
.count:
 mov byte [r13+rcx],0
 mov rdi,[t5_map]
 mov rsi,[t5_bytes]
 mov rdx,r15
 mov rcx,r12
 sub rcx,rdx
 lea r8,[syn_ids]
 mov r9d,[length]
 call umt5_tokenize
 cmp eax,2
 jb .done
 lea ebx,[rax-1]
 sub eax,2
 cmp eax,[r14]
 jb .done
 mov [r14+4],eax
.advance:
 add r13,16
 add r14,8
 inc ebp
 cmp ebp,9
 jb .next
.done:
 restore

; Count pieces in successive prefixes for Prompt A and optional Prompt B.
synth_words:
 save
 mov rdi,[arg_text]
 lea rsi,[syn_labels_a]
 lea rdx,[syn_tokens]
 call synth_parse_words
 mov dword [syn_has_b_words],0
 mov rdi,[arg_text_b]
 test rdi,rdi
 jz .apply
 lea rsi,[syn_labels_b]
 lea rdx,[syn_tokens_b]
 call synth_parse_words
 mov dword [syn_has_b_words],1
.apply:
 call synth_sync_labels
 restore

synth_sync_labels:
 save
 lea rsi,[syn_labels_a]
 lea rdx,[syn_tokens]
 cmp dword [syn_has_b_words],0
 je .copy
 movss xmm0,[hud_alpha]
 ucomiss xmm0,[syn_half]
 jb .copy
 lea rsi,[syn_labels_b]
 lea rdx,[syn_tokens_b]
.copy:
 lea rdi,[hud_labels]
 mov ecx,18
 rep movsq
 mov eax,[hud_slot]
 cmp eax,9
 jae .done
 mov rax,[rdx+rax*8]
 mov [xray_tok0],rax
.done:
 restore

synth_token:
 mov [hud_slot],eax
 jmp synth_sync_labels

syn_open:
 mov rsi,[arg_ui_record]
 test rsi,rsi
 jz fatal
 lea rdi,[syn_path]
 mov ecx,4089
.copy:
 lodsb
 stosb
 test al,al
 jz .suffix
 loop .copy
 jmp fatal
.suffix:
 dec rdi
 mov rsi,rdx
.ext:
 lodsb
 stosb
 test al,al
 jnz .ext
 lea rsi,[syn_path]
 jmp create_file

synth_run:
 save
 lea rsi,[step_times]
 lea rdi,[syn_times]
 mov ecx,[steps]
 rep movsd
 lea rsi,[deltas]
 lea rdi,[syn_deltas]
 mov ecx,[steps]
 rep movsd
 mov eax,[height]
 imul eax,[pixels_w]
 mov [syn_area],eax
 imul esi,eax,80
 call reserve
 mov [syn_prev],rax
 imul esi,eax,80
 call reserve
 mov [syn_beat],rax
 mov esi,[seq]
 call reserve
 mov [syn_map],rax
 lea rax,[syn_hist]
 mov [syn_state+24],rax
 imul eax,[syn_area],64
 mov [syn_pixels],eax
 imul rsi,rax,3
 call allocate
 mov [syn_packed],rax
%macro syn_upload 2
 device_buf %1,[text_count],4
 mov rdi,[%1]
 mov rsi,[prompt+%2]
 mov edx,[text_count]
 shl rdx,2
 checked wan_gpu_htod
%endmacro
 syn_upload syn_a,0
 syn_upload syn_b,16
 cmp qword [arg_cfg],0
 je .decoder
 syn_upload syn_negative,8
.decoder:
 mov edi,2
 mov rsi,[arg_taehv]
 test rsi,rsi
 jnz .load
 mov edi,4
 mov rsi,[arg_vae]
 test rsi,rsi
 jz fatal
.load:
 call load_decoder
 mov eax,[arg_cuda_graph]
 mov [hud_graph],eax
 mov eax,[arg_mxfp4]
 mov [hud_mx],eax
 mov eax,[sm_version]
 mov [hud_sm],eax
 cmp qword [arg_lora],0
 setne byte [hud_has_lora]
%ifdef WIN64
 cmp qword [arg_ui],0
 je .record
 call ui_synth_start
 jmp .tick
%endif
.record:
 mov esi,1280*720*4
 call allocate
 mov [fb_base],rax
 lea rdx,[syn_pcm_ext]
 call syn_open
 lea rsi,[telem_pcm]
 mov edx,[pcm_bytes]
 call write_all
 call close_file
 lea rdx,[syn_video_ext]
 call syn_open
 mov [syn_fd],rdi
.tick:
%ifdef WIN64
 cmp qword [arg_ui],0
 je .offline
 call ui_synth_clock
 cmp dword [ui_quit],0
 jne .done
 jmp .telemetry
.offline:
%endif
 cmp dword [hud_demo_mode],0
 jne .offline_16
 mov eax,[syn_index]
 add rax,rax
 xor edx,edx
 mov ecx,[telem_count]
 div rcx
 mov eax,edx
 shl eax,5
 lea rsi,[syn_telem]
 add rsi,rax
 lea rdi,[syn_state+32]
 mov ecx,4
 rep movsq
 jmp .after_telem
.offline_16:
 ; Exact 16 fps -> 60 Hz telemetry index = floor(frame * 15 / 4), peak-hold over 4 ticks
 mov eax,[syn_index]
 imul eax,eax,15
 shr eax,2
 xor edx,edx
 mov ecx,[telem_count]
 div rcx
 mov r12d,edx
 mov eax,r12d
 shl eax,5
 lea rsi,[syn_telem]
 add rsi,rax
 lea rdi,[syn_state+32]
 mov ecx,4
 rep movsq
 mov ebx,1
.peak_loop:
 lea eax,[r12d+ebx]
 xor edx,edx
 mov ecx,[telem_count]
 div rcx
 mov eax,edx
 shl eax,5
 lea rsi,[syn_telem]
 add rsi,rax
 xor ecx,ecx
.peak_ch:
 mov al,[rsi+rcx]
 cmp al,[syn_state+32+rcx]
 jbe .peak_trig
 mov [syn_state+32+rcx],al
.peak_trig:
 mov al,[rsi+5+rcx]
 or [syn_state+37+rcx],al
 inc ecx
 cmp ecx,5
 jb .peak_ch
 inc ebx
 cmp ebx,4
 jb .peak_loop
 jmp .after_telem
.telemetry:
 shl eax,5
 lea rsi,[syn_telem]
 add rsi,rax
 lea rdi,[syn_state+32]
 mov ecx,4
 rep movsq
.after_telem:
 cmp qword [arg_synth_script],0
 je .controls
 mov dword [syn_manual],1
 mov dword [hud_live],1
 mov eax,[syn_index]
 ; Act 1 (0..63, 0-4s): Clean Fox reveal (generate once at frame 0, hold 64 frames)
 cmp eax,64
 jae .sc_64
 mov dword [hud_demo_act],0
 mov dword [xray_enabled],0
 mov dword [hud_alpha],0
 mov dword [hud_punch_q8],256
 mov dword [hud_kick_env],0
 test eax,eax
 jnz .controls
 mov eax,1
 call synth_token
 mov dword [syn_valid],0
 jmp .controls
.sc_64:
 ; Act 2a (64..95, 4-6s): Smooth X-Ray Spotlight FOX on frozen frame
 cmp eax,96
 jae .sc_96
 mov dword [hud_demo_act],1
 mov dword [xray_enabled],1
 mov dword [hud_alpha],0
 mov dword [hud_punch_q8],256
 cmp eax,64
 jne .controls
 mov eax,1
 call synth_token
 mov dword [syn_valid],0
 jmp .controls
.sc_96:
 ; Act 2b (96..127, 6-8s): Smooth X-Ray Spotlight FOREST on frozen frame
 cmp eax,128
 jae .sc_128
 mov dword [hud_demo_act],2
 mov dword [xray_enabled],1
 mov dword [hud_alpha],0
 mov dword [hud_punch_q8],256
 cmp eax,96
 jne .controls
 mov eax,8
 call synth_token
 mov dword [syn_valid],0
 jmp .controls
.sc_128:
 ; Act 3 (128..223, 8-14s, 96 frames): Smooth calibrated SLERP A->B on frozen z_anchor
 cmp eax,224
 jae .sc_224
 mov dword [hud_demo_act],4
 mov dword [xray_enabled],0
 mov dword [hud_punch_q8],256
 mov ecx,eax
 sub ecx,128
 cvtsi2ss xmm0,ecx
 mulss xmm0,[syn_sixteen]
 divss xmm0,[syn_morph_frames]
 minss xmm0,[syn_sixteen]
 cvttss2si edx,xmm0
 cmp edx,15
 jbe .lut_ok
 mov edx,15
.lut_ok:
 cvtsi2ss xmm1,edx
 subss xmm0,xmm1
 lea r8,[syn_morph_lut]
 movss xmm1,[r8+rdx*4]
 movss xmm2,[r8+rdx*4+4]
 subss xmm2,xmm1
 mulss xmm2,xmm0
 addss xmm1,xmm2
 movss [hud_alpha],xmm1
 mov dword [syn_valid],0
 jmp .controls
.sc_224:
 ; Act 4 (224..319, 14-20s, 96 frames): Music-Reactive Kick Drop (bounded cos/sin anchor oscillation)
 mov dword [hud_demo_act],5
 mov dword [xray_enabled],0
 mov eax,[unit]
 mov [hud_alpha],eax
 movzx eax,byte [syn_state+32]
 cvtsi2ss xmm0,eax
 divss xmm0,[byte_scale]
 movss xmm1,[syn_kck_env]
 movss xmm2,xmm0
 subss xmm2,xmm1
 movss xmm3,[syn_kck_dec]
 ucomiss xmm0,xmm1
 jbe .kck_upd
 movss xmm3,[syn_kck_atk]
.kck_upd:
 mulss xmm2,xmm3
 addss xmm1,xmm2
 movss [syn_kck_env],xmm1
 movss xmm0,xmm1
 mulss xmm0,[syn_hundred_f]
 cvtss2si eax,xmm0
 mov [hud_kick_env],eax
 movss xmm0,xmm1
 mulss xmm0,[syn_punch_amp]
 cvtss2si eax,xmm0
 add eax,256
 mov [hud_punch_q8],eax
 mov dword [syn_valid],0
.controls:
 movzx eax,byte [syn_state+34]
 cvtsi2ss xmm0,eax
 divss xmm0,[byte_scale]
 subss xmm0,[syn_ema]
 mulss xmm0,[syn_quarter]
 addss xmm0,[syn_ema]
 movss [syn_ema],xmm0
 cmp dword [syn_valid],0
 jne .display
 call synth_generate
.display:
 call synth_display
%ifdef WIN64
 cmp qword [arg_ui],0
 je .write
 call ui_blit_window
 inc dword [syn_index]
 jmp .tick
.write:
%endif
 mov rdi,[syn_fd]
 mov rsi,[fb_base]
 mov edx,1280*720*4
 call write_all
 inc dword [syn_index]
 mov eax,[syn_index]
 cmp eax,[syn_limit]
 jb .tick
 mov rdi,[syn_fd]
 call close_file
.done:
 restore

synth_generate:
 save
 mov dword [syn_cursor],0
 mov eax,5
 ; RoPE is ordered T,H,W. F=1 takes exactly the first plane of F=5.
 cmp dword [hud_live],0
 je .shape
 mov eax,1
.shape:
 mov [frames],eax
 imul eax,[syn_area]
 mov [volume],eax
 imul ecx,eax,16
 mov [latent_count],ecx
 shr eax,2
 mov [seq],eax
 imul eax,[dim]
 mov [elements],eax
 shr eax,1
 mov [pairs],eax
 cmp dword [syn_manual],0
 jne .sync_lbl
 mov eax,[syn_ema]
 mov [hud_alpha],eax
.sync_lbl:
 call synth_sync_labels
.lora:
 cmp dword [hud_has_lora],0
 je .context
 movss xmm0,[hud_lora]
 cmp dword [syn_lora_manual],0
 jne .morph
 movzx eax,byte [syn_state+33]
 cvtsi2ss xmm0,eax
 divss xmm0,[byte_scale]
 mulss xmm0,[syn_bass]
 addss xmm0,[syn_quarter]
 mulss xmm0,[adapter_scale]
.morph:
 call gpu_lora_morph
 mov eax,[lora_cur_scale]
 mov [hud_lora],eax
.context:
 call now
 mov r15,rax
 gpu prompt_slerp_f32,[length],1,1,[syn_a],[syn_b],[dtext],[length],[textdim],[hud_alpha]
 xor r13d,r13d
 call prepare_context_fast
 cmp qword [arg_cfg],0
 je .noise
 mov rdi,[dtext]
 mov rsi,[syn_negative]
 mov edx,[text_count]
 shl rdx,2
 checked wan_gpu_dtod
 mov r13d,1
 call prepare_context_fast
.noise:
 ; Exact unit-variance Gaussian noise anchor (immutable in demo mode, bounded cos/sin beat pulse).
 cmp dword [syn_carry],0
 je .noise_init
 mov eax,[frames]
 cmp eax,[syn_prev_frames]
 jne .noise_init
 cmp dword [hud_demo_mode],0
 je .free_walk
 cmp dword [hud_demo_act],5
 je .demo_beat
 ; Acts 1-3: 100% frozen immutable z_anchor
 mov rsi,[syn_prev]
 mov rdi,[latent]
 mov ecx,[latent_count]
 rep movsd
 jmp .upload_z
.demo_beat:
 ; Act 4: bounded anchor oscillation z = cos(theta)*z_anchor + sin(theta)*z_beat
 movss xmm0,[syn_kck_env]
 mulss xmm0,[syn_beat_amp]
 movaps xmm1,xmm0
 mulss xmm1,xmm1
 movss xmm2,[unit]
 subss xmm2,xmm1
 sqrtss xmm1,xmm2
 mov rdi,[latent]
 mov rsi,[syn_prev]
 mov rdx,[syn_beat]
 mov ecx,[latent_count]
.beat_mix:
 movss xmm2,[rsi]
 mulss xmm2,xmm1
 movss xmm3,[rdx]
 mulss xmm3,xmm0
 addss xmm2,xmm3
 movss [rdi],xmm2
 add rdi,4
 add rsi,4
 add rdx,4
 dec ecx
 jnz .beat_mix
 jmp .upload_z
.free_walk:
 mov rdi,[latent]
 mov ecx,[latent_count]
 call fill_normal
 movzx eax,byte [syn_state+32]
 cmp dword [hud_live],0
 je .clip_strength
 movzx edx,byte [syn_state+36]
 cmp eax,edx
 cmovb eax,edx
 cvtsi2ss xmm0,eax
 divss xmm0,[byte_scale]
 mulss xmm0,[syn_live_gain]
 addss xmm0,[syn_live_base]
 jmp .pat_boost
.clip_strength:
 cvtsi2ss xmm0,eax
 divss xmm0,[byte_scale]
 mulss xmm0,[syn_clip_gain]
 addss xmm0,[syn_clip_base]
.pat_boost:
 cmp byte [syn_state+54],0
 je .clamp
 addss xmm0,[syn_pattern]
.clamp:
 minss xmm0,[syn_high]
 movaps xmm1,xmm0
 mulss xmm1,xmm1
 movss xmm2,[unit]
 subss xmm2,xmm1
 sqrtss xmm1,xmm2
 mov rdi,[latent]
 mov rsi,[syn_prev]
 mov ecx,[latent_count]
.mix:
 movss xmm2,[rdi]
 mulss xmm2,xmm0
 movss xmm3,[rsi]
 mulss xmm3,xmm1
 addss xmm2,xmm3
 movss [rdi],xmm2
 movss [rsi],xmm2
 add rdi,4
 add rsi,4
 dec ecx
 jnz .mix
 jmp .upload_z
.noise_init:
 mov rdi,[syn_prev]
 mov ecx,[latent_count]
 call fill_normal
 mov rdi,[syn_beat]
 mov ecx,[latent_count]
 call fill_normal
 mov rsi,[syn_prev]
 mov rdi,[latent]
 mov ecx,[latent_count]
 rep movsd
 mov eax,[frames]
 mov [syn_prev_frames],eax
 mov dword [syn_carry],1
.upload_z:
 mov rdi,[dz]
 mov rsi,[latent]
 mov edx,[latent_count]
 shl rdx,2
 checked wan_gpu_htod
.schedule:
 lea rsi,[syn_times]
 lea rdi,[step_times]
 lea r8,[syn_deltas]
 lea r9,[deltas]
 lea r10,[time_table]
 xor ecx,ecx
.time:
 movss xmm1,[rsi+rcx*4]
 movss [rdi+rcx*4],xmm1
 cvtss2sd xmm1,xmm1
 movsd [r10+rcx*8],xmm1
 movss xmm1,[r8+rcx*4]
 movss [r9+rcx*4],xmm1
 inc ecx
 cmp ecx,[steps]
 jb .time
 mov rdi,[dtimes]
 mov rsi,r10
 imul edx,ecx,8
 checked wan_gpu_htod
.sample:
 call sample_gpu
 checked wan_gpu_sync
 call now
 sub rax,r15
 xor edx,edx
 mov ecx,1000
 div rcx
 mov [hud_dit],eax
 mov dword [hud_xray],0
 cmp qword [xray_enabled],0
 je .decode
 call now
 mov r15,rax
 mov rdi,[syn_map]
 mov rsi,[xray_map_dev]
 mov edx,[seq]
 shl rdx,2
 checked wan_gpu_dtoh
 lea rdi,[syn_hist]
 mov rsi,[xray_hist_dev]
 mov edx,80
 checked wan_gpu_dtoh
 call now
 sub rax,r15
 mov [hud_xray],eax
.decode:
 call now
 mov r15,rax
 mov rdx,[dz]
 call decode_gpu
 imul eax,[frames],4
 sub eax,3
 mov [syn_valid],eax
 mov edx,[syn_pixels]
 imul rdx,rax
 imul rdx,12
 mov rdi,[rgb]
 mov rsi,[drgb]
 checked wan_gpu_dtoh
 cmp dword [hud_demo_mode],0
 je .dec_time
 cmp dword [hud_demo_act],4
 jae .dec_time
 mov eax,32
 cmp dword [hud_demo_act],0
 jne .demo_hold
 mov eax,64
.demo_hold:
 mov [syn_valid],eax
.dec_time:
 call now
 sub rax,r15
 xor edx,edx
 mov ecx,1000
 div rcx
 mov [hud_vae],eax
 restore

synth_display:
 save
 mov eax,[syn_cursor]
 mov ecx,[syn_pixels]
 imul rax,rcx
 imul rax,12
 add rax,[rgb]
 mov rdi,[syn_packed]
 xorps xmm3,xmm3
 xor edx,edx
.pixel:
 lea rsi,[rax+rdx*4]
%rep 3
 movss xmm0,[rsi]
 maxss xmm0,xmm3
 minss xmm0,[unit]
 mulss xmm0,[byte_scale]
 cvtss2si r8d,xmm0
 mov [rdi],r8b
 inc rdi
 lea rsi,[rsi+rcx*4]
%endrep
 inc edx
 cmp edx,ecx
 jb .pixel
 lea r8,[syn_state]
 mov eax,[xray_enabled]
 mov [r8],eax
 mov eax,[grid_w]
 mov [r8+4],eax
 mov eax,[grid_h]
 mov [r8+8],eax
 mov eax,[xray_block]
 mov [r8+12],eax
 mov eax,[syn_cursor]
 add eax,3
 shr eax,2
 imul eax,[syn_area]
 add rax,[syn_map]
 mov [r8+16],rax
 mov rdi,[fb_base]
 mov rsi,[syn_packed]
 imul edx,[pixels_w],8
 imul ecx,[height],8
 call synth_hud_render
 cmp dword [frames],1
 jbe .hold_cur
 inc dword [syn_cursor]
.hold_cur:
 dec dword [syn_valid]
 restore

synth_cleanup:
 save
 cmp qword [arg_synth],0
 je .done
 release_buffer syn_a
 release_buffer syn_b
 release_buffer syn_negative
 release_buffer lora_raw
 release_buffer lora_space
 mov dword [morph_count],0
 mov dword [lora_cur_scale],0
.done:
 restore
