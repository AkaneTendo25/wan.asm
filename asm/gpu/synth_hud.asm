default rel
section .data
hud_labels:
%assign i 0
%rep 9
 db "TOK",'0'+i
 times 12 db 0
%assign i i+1
%endrep
hud_fps: dd 30
hud_sm: dd 86
hud_punch_q8: dd 256
section .rodata
hud_colors: dd 0xec4899,0xf59e0b,0x06b6d4,0xa855f7,0x22c55e
hud_names: db "KCK",0,"BAS",0,"LED",0,"ARP",0,"SNR",0
hud_lut: dd 0x451a03,0x6c2208,0x9a3412,0xb83c14,0xd44618,0xef521c,0xf5691e,0xf98020
 dd 0xfc9722,0xffad24,0xffbd3c,0xffcc54,0xffd86c,0xffe58a,0xfff0aa,0xfff8cc
hud_sat_lut: dw 48,80,106,128,148,166,182,196,208,220,230,238,244,250,254,256
hud_dim_lut: dw 72,110,132,148,162,174,186,196,206,214,222,230,238,244,250,256
hud_alpha_lut: dw 0,6,14,22,30,38,48,56,64,72,80,86,92,98,104,110
hud_panel_weight: times 4 dw 56
hud_floor_scale: dd 0.70
hud_spot_gain: dd 0.78
hud_qtr: dd 0.25
hud_lift_lin: dd 0.45
hud_lift_sqrt: dd 0.55
hud_glow_scale: dd 64.0
hud_255: dd 255.0
hud_amber_bgrx: dd 0x00ffad24
hud_eps: dd 1.0e-6
hud_hundred: dd 100.0
hud_thousand: dd 1000.0
hud_one: dd 1.0
hud_fifteen: dd 15.0
section .bss
hud_demo_mode: resd 1
hud_demo_act: resd 1
hud_kick_env: resd 1
hud_mx: resd 1
hud_live: resd 1
hud_has_lora: resd 1
hud_graph: resd 1
hud_slot: resd 1
hud_alpha: resd 1
hud_lora: resd 1
hud_dit: resd 1
hud_vae: resd 1
hud_xray: resd 1
hud_num: resb 20
hud_w: resd 1
hud_h: resd 1
hud_src_x0: resd 1
hud_src_y0: resd 1
hud_src_w: resd 1
hud_src_h: resd 1
hud_min: resd 1
hud_max: resd 1
hud_mean: resd 1
hud_floor: resd 1
hud_range: resd 1
hud_dx: resd 1
hud_dy: resd 1
hud_blur_a: resd 4096
hud_blur_b: resd 4096
section .text

%macro hrect 5
 mov edi,%1
 mov esi,%2
 mov edx,%3
 mov ecx,%4
 mov r8d,%5
 call gop_fill_rect
%endmacro
%macro htext 3-5 0xcbd5e1,1
 mov edi,%1
 mov esi,%2
%ifstr %3
 section .rodata
%%msg: db %3,0
 section .text
 lea rdx,[%%msg]
%else
 mov rdx,%3
%endif
 mov ecx,%4
 mov r8d,%5
 call gop_draw_str
%endmacro
%macro hnum 3-5 0,1
 mov eax,%3
 mov r9d,%4
 call hud_decimal
 htext %1,%2,rax,0xf1f5f9,%5
%endmacro
hud_decimal:
 lea r10,[hud_num+19]
 mov ecx,10
.digit:
 xor edx,edx
 div ecx
 add dl,'0'
 dec r10
 mov [r10],dl
 dec r9d
 jnz .check
 dec r10
 mov byte [r10],'.'
.check:
 test eax,eax
 jnz .digit
 test r9d,r9d
 jns .digit
 mov rax,r10
 ret

; SysV: BGRX destination, packed RGB, width, height, 64-byte HudState.
global wan_gpu_synth_hud_render:function
wan_gpu_synth_hud_render:
synth_hud_render:
 save
 mov [fb_base],rdi
 mov dword [fb_width],1280
 mov dword [fb_stride],1280
 mov dword [fb_height],720
 mov dword [fb_format],1
 mov r15,r8
 mov r14,rsi
 mov r12d,edx
 mov r13d,ecx
 mov eax,0x090b10
 mov ecx,1280*676
 rep stosd
 test r12d,r12d
 jz .bar
 test r13d,r13d
 jz .bar
 imul rax,r12,676
 imul rcx,r13,1280
 cmp rax,rcx
 ja .wide
 xor edx,edx
 div r13
 mov ecx,676
 jmp .fit
.wide:
 mov rax,rcx
 xor edx,edx
 div r12
 mov ecx,eax
 mov eax,1280
.fit:
 mov edx,1
 test eax,eax
 cmovz eax,edx
 test ecx,ecx
 cmovz ecx,edx
 mov [hud_w],eax
 mov [hud_h],ecx
 mov edx,1280
 sub edx,eax
 shr edx,1
 mov eax,676
 sub eax,ecx
 shr eax,1
 imul eax,1280
 add eax,edx
 mov rdi,[fb_base]
 lea rdi,[rdi+rax*4]
 xor r11d,r11d
 mov dword [hud_max],0
 mov dword [hud_mean],0
 cmp dword [r15],0
 je .video
 mov r11,[r15+16]
 test r11,r11
 jz .video
 mov eax,[r15+4]
 mul dword [r15+8]
 test eax,eax
 jnz .normalize
 xor r11d,r11d
 jmp .video
.normalize:
 movss xmm1,[r11]
 xor ecx,ecx
.raw_max:
 movss xmm3,[r11+rcx*4]
 maxss xmm1,xmm3
 inc ecx
 cmp ecx,eax
 jb .raw_max
 movss [hud_max],xmm1
 cmp eax,4096
 ja .blur_skip
 cmp dword [r15+4],2
 jb .blur_skip
 cmp dword [r15+8],2
 jb .blur_skip
 push rax
 push rdi
 mov rdi,r11
 lea rsi,[hud_blur_b]
 mov edx,[r15+4]
 mov ecx,[r15+8]
 call hud_blur_map
 lea rdi,[hud_blur_b]
 lea rsi,[hud_blur_b]
 mov edx,[r15+4]
 mov ecx,[r15+8]
 call hud_blur_map
 pop rdi
 pop rax
 lea r11,[hud_blur_b]
.blur_skip:
 movss xmm0,[r11]
 movaps xmm1,xmm0
 xorps xmm2,xmm2
 xor ecx,ecx
.reduce:
 movss xmm3,[r11+rcx*4]
 minss xmm0,xmm3
 maxss xmm1,xmm3
 addss xmm2,xmm3
 inc ecx
 cmp ecx,eax
 jb .reduce
 movss [hud_min],xmm0
 cvtsi2ss xmm3,eax
 divss xmm2,xmm3
 movss [hud_mean],xmm2
 mulss xmm2,[hud_floor_scale]
 movss [hud_floor],xmm2
 subss xmm1,xmm2
 mulss xmm1,[hud_spot_gain]
 xorps xmm2,xmm2
 ucomiss xmm1,[hud_eps]
 jbe .flat
 movss xmm2,[hud_one]
 divss xmm2,xmm1
.flat:
 movss [hud_range],xmm2
%macro hratio 3
 mov eax,[r15+%1]
 dec eax
 cvtsi2ss xmm0,eax
 mov eax,[%2]
 dec eax
 jnz %%ok
 inc eax
%%ok:
 cvtsi2ss xmm1,eax
 divss xmm0,xmm1
 movss [%3],xmm0
%endmacro
 hratio 4,hud_w,hud_dx
 hratio 8,hud_h,hud_dy
.video:
 mov dword [hud_src_x0],0
 mov dword [hud_src_y0],0
 mov [hud_src_w],r12d
 mov [hud_src_h],r13d
 cmp dword [hud_demo_mode],0
 je .zoom_done
 cmp dword [hud_demo_act],5
 jne .zoom_done
 mov eax,[hud_kick_env]
 test eax,eax
 jle .zoom_done
 imul eax,44
 xor edx,edx
 mov ecx,100
 div ecx
 mov ecx,eax
 add ecx,ecx
 cmp ecx,r12d
 jae .zoom_done
 mov [hud_src_x0],eax
 mov edx,r12d
 sub edx,ecx
 mov [hud_src_w],edx
 imul eax,r13d
 xor edx,edx
 div r12d
 mov [hud_src_y0],eax
 add eax,eax
 mov edx,r13d
 sub edx,eax
 mov [hud_src_h],edx
.zoom_done:
 xor ebp,ebp
.row:
 mov eax,ebp
 mov ecx,[hud_src_h]
 imul rax,rcx
 xor edx,edx
 div dword [hud_h]
 add eax,[hud_src_y0]
 imul rax,r12
 lea rsi,[rax+rax*2]
 add rsi,r14
 test r11,r11
 jz .start
 cvtsi2ss xmm6,ebp
 mulss xmm6,[hud_dy]
 cvttss2si eax,xmm6
 cvtsi2ss xmm0,eax
 subss xmm6,xmm0
 mov ecx,[r15+8]
 dec ecx
 cmp eax,ecx
 cmova eax,ecx
 mov edx,[r15+4]
 imul eax,edx
 lea r8,[r11+rax*4]
 lea r9,[r8+rdx*4]
 imul ecx,edx
 cmp eax,ecx
 cmovae r9,r8
.start:
 xor ebx,ebx
.col:
 mov eax,ebx
 mov ecx,[hud_src_w]
 imul rax,rcx
 xor edx,edx
 div dword [hud_w]
 add eax,[hud_src_x0]
 lea rax,[rax+rax*2]
 movzx edx,word [rsi+rax]
 movzx eax,byte [rsi+rax+2]
 shl eax,16
 or eax,edx
 bswap eax
 shr eax,8
 test r11,r11
 jz .no_xray_px
 movd xmm5,eax
 cvtsi2ss xmm4,ebx
 mulss xmm4,[hud_dx]
 cvttss2si eax,xmm4
 cvtsi2ss xmm0,eax
 subss xmm4,xmm0
 mov ecx,[r15+4]
 dec ecx
 cmp eax,ecx
 cmova eax,ecx
 lea edx,[rax+1]
 cmovae edx,ecx
 movss xmm0,[r8+rax*4]
 movss xmm1,[r8+rdx*4]
 movss xmm2,[r9+rax*4]
 movss xmm3,[r9+rdx*4]
 subss xmm1,xmm0
 subss xmm3,xmm2
 mulss xmm1,xmm4
 mulss xmm3,xmm4
 addss xmm0,xmm1
 addss xmm2,xmm3
 subss xmm2,xmm0
 mulss xmm2,xmm6
 addss xmm0,xmm2
 subss xmm0,[hud_floor]
 mulss xmm0,[hud_range]
 xorps xmm1,xmm1
 maxss xmm0,xmm1
 minss xmm0,[hud_one]
 movaps xmm7,xmm0
 mulss xmm7,xmm7
 mulss xmm7,[hud_glow_scale]
 movaps xmm1,xmm0
 sqrtss xmm1,xmm1
 mulss xmm1,[hud_lift_sqrt]
 mulss xmm0,[hud_lift_lin]
 addss xmm0,xmm1
 mulss xmm0,[hud_255]
 cvtss2si eax,xmm0
 movd xmm8,eax
 movd r10d,xmm5
 mov ecx,r10d
 and ecx,0xff
 mov edx,r10d
 shr edx,8
 and edx,0xff
 add edx,edx
 add ecx,edx
 mov edx,r10d
 shr edx,16
 and edx,0xff
 add edx,ecx
 shr edx,2
 imul edx,edx,0x010101
 movd xmm2,edx
 pmovzxbw xmm2,xmm2
 pmovzxbw xmm5,xmm5
 movd eax,xmm8
 imul edx,eax,144
 shr edx,8
 add edx,112
 movd xmm10,edx
 pshuflw xmm10,xmm10,0
 mov ecx,256
 sub ecx,edx
 movd xmm11,ecx
 pshuflw xmm11,xmm11,0
 pmullw xmm5,xmm10
 pmullw xmm2,xmm11
 paddw xmm5,xmm2
 psrlw xmm5,8
 imul edx,eax,188
 shr edx,8
 add edx,68
 movd xmm10,edx
 pshuflw xmm10,xmm10,0
 pmullw xmm5,xmm10
 psrlw xmm5,8
 cvtss2si edx,xmm7
 test edx,edx
 jz .pack_spot
 movd xmm10,edx
 pshuflw xmm10,xmm10,0
 mov ecx,256
 sub ecx,edx
 movd xmm11,ecx
 pshuflw xmm11,xmm11,0
 pmovzxbw xmm0,[hud_amber_bgrx]
 pmullw xmm0,xmm10
 pmullw xmm5,xmm11
 paddw xmm5,xmm0
 psrlw xmm5,8
.pack_spot:
 packuswb xmm5,xmm5
 movd eax,xmm5
 jmp .store
.no_xray_px:
 mov edx,[hud_punch_q8]
 cmp edx,256
 jbe .store
 sub edx,256
 cmp edx,255
 jbe .punch_ok
 mov edx,255
.punch_ok:
 movd xmm5,eax
 pmovzxbw xmm5,xmm5
 movdqa xmm2,xmm5
 movd xmm10,edx
 pshuflw xmm10,xmm10,0
 pmullw xmm2,xmm10
 psrlw xmm2,8
 paddusw xmm5,xmm2
 packuswb xmm5,xmm5
 movd eax,xmm5
.store:
 stosd
 inc ebx
 cmp ebx,[hud_w]
 jb .col
 mov eax,1280
 sub eax,ebx
 lea rdi,[rdi+rax*4]
 inc ebp
 cmp ebp,[hud_h]
 jb .row
.bar:
 cmp dword [hud_demo_mode],0
 je .bar_std
 call hud_demo_overlay
 jmp .done
.bar_std:
 hrect 0,676,1280,44,0x0d111a
 hrect 0,676,1280,1,0x233044
 xor ebx,ebx
 mov ebp,12
.vu:
 lea rax,[hud_colors]
 mov r12d,[rax+rbx*4]
 cmp byte [r15+37+rbx],0
 je .normal
 mov r12d,0xffffff
.normal:
 lea rax,[hud_names]
 lea rax,[rax+rbx*4]
 htext ebp,687,rax,r12d
 hrect ebp,702,48,7,0x233044
 movzx eax,byte [r15+32+rbx]
 imul eax,48
 add eax,255
 shr eax,8
 hrect ebp,702,eax,7,r12d
 add ebp,57
 inc ebx
 cmp ebx,5
 jb .vu
 htext 308,687,"SLERP A<->B",0x67e8f9
 movss xmm0,[hud_alpha]
 mulss xmm0,[hud_hundred]
 cvtss2si ebx,xmm0
 hnum 389,687,ebx
 htext 409,687,"%"
 hrect 308,702,120,7,0x233044
 imul eax,ebx,120
 xor edx,edx
 mov ecx,100
 div ecx
 hrect 308,702,eax,7,0x06b6d4
 htext 453,687,"LORA:"
 cmp dword [hud_has_lora],0
 je .off
 movss xmm0,[hud_lora]
 mulss xmm0,[hud_hundred]
 cvtss2si eax,xmm0
 hnum 490,687,eax,2
 jmp .mode
.off:
 htext 490,687,"OFF",0x94a3b8
.mode:
 hrect 555,687,110,23,0x183955
 hrect 558,684,104,29,0x183955
 cmp dword [hud_live],0
 jne .live
 htext 563,692,"CLIP F=5",0x67e8f9,2
 jmp .tempo
.live:
 htext 563,692,"LIVE F=1",0xf9a8d4,2
.tempo:
 htext 680,687,"BPM"
 movzx eax,word [r15+44]
 hnum 706,687,eax
 htext 680,703,"ORD:ROW"
 movzx eax,byte [r15+42]
 hnum 729,703,eax
 htext 748,703,":"
 movzx eax,byte [r15+43]
 hnum 757,703,eax
 htext 782,687,"FPS"
 hnum 808,687,[hud_fps]
 mov ebp,850
 mov ebx,695
 call hud_backend
 cmp dword [hud_graph],0
 je .eager
 htext 990,695,"GRAPH:ON",0x22c55e
 jmp .tab
.eager:
 htext 990,695,"GRAPH:OFF"
.tab:
 htext 1152,692,"TAB:X-RAY",0x67e8f9,2
 cmp dword [r15],0
 je .done
 call hud_panel
.done:
 restore

hud_backend:
 save
 htext ebp,ebx,"SM",0x94a3b8
 add ebp,12
 hnum ebp,ebx,[hud_sm]
 add ebp,24
 cmp dword [hud_mx],0
 je .fp
 htext ebp,ebx,"MXFP4",0xf59e0b
 jmp .done
.fp:
 htext ebp,ebx,"FP16",0x67e8f9
.done:
 restore

hud_panel:
 save
 mov rdi,[fb_base]
 add rdi,(12*1280+936)*4
 mov edx,652
 mov eax,0x0b101b
 movd xmm1,eax
 pmovzxbw xmm1,xmm1
 movq xmm2,[hud_panel_weight]
 movaps xmm3,xmm1
 pmullw xmm3,xmm2
 psllw xmm1,8
 psubw xmm1,xmm3
.row:
 mov ecx,332
.pixel:
 movd xmm0,[rdi]
 pmovzxbw xmm0,xmm0
 pmullw xmm0,xmm2
 paddw xmm0,xmm1
 psrlw xmm0,8
 packuswb xmm0,xmm0
 movd eax,xmm0
 stosd
 loop .pixel
 add rdi,(1280-332)*4
 dec edx
 jnz .row
 hrect 936,12,332,1,0x1e3a5f
 hrect 936,663,332,1,0x1e3a5f
 hrect 936,12,1,652,0x1e3a5f
 hrect 1267,12,1,652,0x1e3a5f
 htext 954,32,"X-RAY // B",0x67e8f9,2
 mov eax,[r15+12]
 add eax,100
 xor r9d,r9d
 call hud_decimal
 inc rax
 htext 1074,32,rax,0xffffff,2
 mov ebp,1174
 mov ebx,36
 call hud_backend
 hrect 954,62,296,1,0x1e3a5f
 htext 954,80,"CROSS-ATTN TOKEN",0xe2e8f0,2
 xor ebx,ebx
 mov ebp,112
 lea r12,[hud_labels]
.slot:
 mov r13d,0x94a3b8
 cmp ebx,[hud_slot]
 jne .label
 hrect 954,ebp,296,17,0x15516a
 mov r13d,0xffffff
.label:
 add ebp,5
 lea eax,[rbx+1]
 hnum 966,ebp,eax
 htext 992,ebp,r12,r13d
 add r12,16
 add ebp,15
 inc ebx
 cmp ebx,9
 jb .slot
 htext 954,305,"MAX"
 movss xmm0,[hud_max]
 mulss xmm0,[hud_thousand]
 cvtss2si eax,xmm0
 hnum 993,305,eax,3
 htext 1110,305,"MEAN"
 movss xmm0,[hud_mean]
 mulss xmm0,[hud_thousand]
 cvtss2si eax,xmm0
 hnum 1154,305,eax,3
 hrect 954,328,296,1,0x1e3a5f
 htext 954,345,"ACTIVATION HISTOGRAM",0xe2e8f0,2
 mov r12,[r15+24]
 test r12,r12
 jz .stats
 mov r13d,1
 xor ebx,ebx
.max:
 cmp r13d,[r12+rbx*4]
 cmovb r13d,[r12+rbx*4]
 inc ebx
 cmp ebx,16
 jb .max
 xor ebx,ebx
 mov ebp,956
.bin:
 mov eax,[r12+rbx*4]
 imul rax,94
 xor edx,edx
 div r13
 mov r14d,469
 sub r14d,eax
 mov r10d,0x06b6d4
 cmp ebx,8
 jb .clip
 mov r10d,0xa855f7
.clip:
 mov ecx,ebx
 and ecx,7
 cmp ecx,7
 jne .draw
 mov r10d,0xef4444
.draw:
 hrect ebp,r14d,14,eax,r10d
 add ebp,18
 inc ebx
 cmp ebx,16
 jb .bin
 hrect 954,469,296,1,0x334155
 htext 954,487,"CLIP %",0xef4444
 mov eax,[r12+64]
 imul rax,10000
 xor edx,edx
 mov ecx,[r12+68]
 test ecx,ecx
 jz .metric
 div rcx
 hnum 1004,487,eax,2
.metric:
 cmp dword [r12+76],0
 je .amax
 htext 1110,487,"MAX SCALE"
 hnum 1182,487,[r12+72]
 jmp .stats
.amax:
 htext 1110,487,"AMAX"
 movss xmm0,[r12+72]
 mulss xmm0,[hud_hundred]
 cvtss2si eax,xmm0
 hnum 1182,487,eax,2
.stats:
 hrect 954,514,296,1,0x1e3a5f
 htext 954,534,"TELEMETRY",0xe2e8f0,2
 cmp dword [hud_graph],0
 je .off
 htext 954,570,"GRAPH: ACTIVE",0x22c55e
 jmp .times
.off:
 htext 954,570,"GRAPH: OFF"
.times:
 htext 954,592,"DIT MS"
 hnum 1110,592,[hud_dit]
 htext 954,614,"VAE MS"
 hnum 1110,614,[hud_vae]
 htext 954,636,"XRAY US"
 hnum 1110,636,[hud_xray]
 restore

; Separable [1,2,1]/4 spatial blur: rdi=src, rsi=dst, edx=gw, ecx=gh (uses hud_blur_a)
hud_blur_map:
 save
 mov r12,rdi
 mov r13,rsi
 mov r14d,edx
 mov r15d,ecx
 lea r8,[hud_blur_a]
 xor ebx,ebx
.hrow:
 mov eax,ebx
 imul eax,r14d
 lea r9,[r12+rax*4]
 lea r10,[r8+rax*4]
 xor ebp,ebp
.hcol:
 mov eax,ebp
 dec eax
 test eax,eax
 jns .hl_ok
 xor eax,eax
.hl_ok:
 lea edx,[ebp+1]
 cmp edx,r14d
 jb .hr_ok
 lea edx,[r14d-1]
.hr_ok:
 movss xmm0,[r9+rbp*4]
 addss xmm0,xmm0
 addss xmm0,[r9+rax*4]
 addss xmm0,[r9+rdx*4]
 mulss xmm0,[hud_qtr]
 movss [r10+rbp*4],xmm0
 inc ebp
 cmp ebp,r14d
 jb .hcol
 inc ebx
 cmp ebx,r15d
 jb .hrow
 xor ebx,ebx
.vrow:
 mov eax,ebx
 dec eax
 test eax,eax
 jns .vu_ok
 xor eax,eax
.vu_ok:
 lea edx,[ebx+1]
 cmp edx,r15d
 jb .vd_ok
 lea edx,[r15d-1]
.vd_ok:
 imul eax,r14d
 imul edx,r14d
 mov ecx,ebx
 imul ecx,r14d
 lea r9,[r8+rax*4]
 lea r10,[r8+rcx*4]
 lea r11,[r8+rdx*4]
 lea r12,[r13+rcx*4]
 xor ebp,ebp
.vcol:
 movss xmm0,[r10+rbp*4]
 addss xmm0,xmm0
 addss xmm0,[r9+rbp*4]
 addss xmm0,[r11+rbp*4]
 mulss xmm0,[hud_qtr]
 movss [r12+rbp*4],xmm0
 inc ebp
 cmp ebp,r14d
 jb .vcol
 inc ebx
 cmp ebx,r15d
 jb .vrow
 restore

; Dark translucent rounded-feel box helper: edi=x, esi=y, edx=w, ecx=h
hud_glass_rect:
 save
 mov r12d,edi
 mov r13d,esi
 mov r14d,edx
 mov r15d,ecx
 imul rax,rsi,1280
 add rax,rdi
 mov rdi,[fb_base]
 lea rdi,[rdi+rax*4]
 mov eax,0x090d16
 movd xmm1,eax
 pmovzxbw xmm1,xmm1
 movq xmm2,[hud_panel_weight]
 movaps xmm3,xmm1
 pmullw xmm3,xmm2
 psllw xmm1,8
 psubw xmm1,xmm3
 mov edx,r15d
.grow:
 mov ecx,r14d
.gpx:
 movd xmm0,[rdi]
 pmovzxbw xmm0,xmm0
 pmullw xmm0,xmm2
 paddw xmm0,xmm1
 psrlw xmm0,8
 packuswb xmm0,xmm0
 movd eax,xmm0
 stosd
 loop .gpx
 mov eax,1280
 sub eax,r14d
 lea rdi,[rdi+rax*4]
 dec edx
 jnz .grow
 hrect r12d,r13d,r14d,1,0x1e3a5f
 lea eax,[r13d+r15d-1]
 hrect r12d,eax,r14d,1,0x1e3a5f
 hrect r12d,r13d,1,r15d,0x1e3a5f
 lea eax,[r12d+r14d-1]
 hrect eax,r13d,1,r15d,0x1e3a5f
 restore

; Clean single-focus cinematic HUD for --synth-script demo (120 BPM @ 16 fps)
hud_demo_overlay:
 save
 ; Bottom clean MOD bar
 hrect 0,676,1280,44,0x0d111a
 hrect 0,676,1280,1,0x233044
 xor ebx,ebx
 mov ebp,16
.dvu:
 lea rax,[hud_colors]
 mov r12d,[rax+rbx*4]
 cmp byte [r15+37+rbx],0
 je .dnorm
 mov r12d,0xffffff
.dnorm:
 lea rax,[hud_names]
 lea rax,[rax+rbx*4]
 htext ebp,687,rax,r12d
 hrect ebp,702,52,7,0x233044
 movzx eax,byte [r15+32+rbx]
 imul eax,52
 add eax,255
 shr eax,8
 hrect ebp,702,eax,7,r12d
 add ebp,64
 inc ebx
 cmp ebx,5
 jb .dvu
 htext 400,692,"5-CHN .MOD IN ASM  120 BPM",0x94a3b8,2
 htext 760,692,"F=1 832X480",0x94a3b8,2
 htext 930,692,"CUDA GRAPH",0x22c55e,2
 htext 1094,692,"WAN.ASM",0x67e8f9,2

 ; Top-left Act headline pill (3x bitmap text = 21px tall)
 mov edi,16
 mov esi,14
 mov edx,364
 mov ecx,48
 call hud_glass_rect
 mov eax,[hud_demo_act]
 cmp eax,0
 jne .h1
 htext 30,27,"WAN.ASM 1.3B",0xffffff,3
 jmp .badge
.h1:
 cmp eax,1
 jne .h2
 htext 30,27,"X-RAY: FOX",0xffad24,3
 jmp .badge
.h2:
 cmp eax,2
 jne .h4
 htext 30,27,"X-RAY: FOREST",0xffad24,3
 jmp .badge
.h4:
 cmp eax,4
 jne .h5
 htext 30,27,"PROMPT MORPH",0x67e8f9,3
 jmp .badge
.h5:
 htext 30,27,"BEAT SYNC",0xf9a8d4,3

.badge:
 ; Top-right 2x telemetry pill (live inference latency and FPS)
 mov edi,844
 mov esi,14
 mov edx,420
 mov ecx,52
 call hud_glass_rect
 cmp dword [hud_mx],0
 je .badge_fp16
 htext 860,20,"RTX 5090  MXFP4  F=1  4 STEPS",0xf8fafc,2
 jmp .badge_ms
.badge_fp16:
 htext 860,20,"RTX 5090  FP16  F=1  4 STEPS",0xf8fafc,2
.badge_ms:
 htext 860,42,"LIVE ",0x94a3b8,2
 mov ebx,[hud_dit]
 add ebx,[hud_vae]
 cmp ebx,1
 jae .ms_ok
 mov ebx,1
.ms_ok:
 hnum 920,42,ebx,0,2
 htext 964,42,"MS ",0x67e8f9,2
 mov eax,10000
 xor edx,edx
 div ebx
 hnum 1000,42,eax,1,2
 htext 1052,42,"FPS / REC 16FPS",0x94a3b8,2

.card_check:
 ; Act 0: Bold mobile-readable engineering hook bar at bottom of viewport
 mov eax,[hud_demo_act]
 test eax,eax
 jnz .right_card
 mov edi,16
 mov esi,596
 mov edx,1248
 mov ecx,64
 call hud_glass_rect
 htext 32,604,"346 KB X86-64 ASM + PTX   0 PYTHON / PYTORCH / C / LIBC",0xf8fafc,2
 htext 32,634,"WAN2.1-1.3B + 5-CHN .MOD SYNTH   ONLY LIBCUDA.SO.1",0x67e8f9,2
 jmp .done

.right_card:
 mov edi,936
 mov esi,78
 mov edx,328
 mov ecx,204
 call hud_glass_rect
 mov eax,[hud_demo_act]
 cmp eax,2
 ja .card_morph

 ; Act 2 (1..2): 2-word smooth Attention Spotlight card (FOX / FOREST)
 htext 956,92,"ATTENTION X-RAY",0x94a3b8,2
 hrect 956,112,288,1,0x1e3a5f
 ; FOX
 mov ecx,0x475569
 cmp dword [hud_demo_act],1
 jne .w_fox
 hrect 956,120,288,38,0x451a03
 hrect 956,120,6,38,0xffad24
 mov ecx,0xffad24
.w_fox:
 htext 974,128,"FOX",ecx,3
 ; FOREST
 mov ecx,0x475569
 cmp dword [hud_demo_act],2
 jne .w_forest
 hrect 956,166,288,38,0x451a03
 hrect 956,166,6,38,0xffad24
 mov ecx,0xffad24
.w_forest:
 htext 974,174,"FOREST",ecx,3
 ; Peak attention readout (2x)
 htext 956,222,"PEAK ",0x94a3b8,2
 movss xmm0,[hud_max]
 mulss xmm0,[hud_thousand]
 cvtss2si eax,xmm0
 hnum 1020,222,eax,3,2
 htext 956,256,"BLOCK 15  256-LVL BLUR",0x64748b
 jmp .done

.card_morph:
 cmp eax,4
 jne .card_beat
 ; Act 3: Identity-locked Prompt SLERP card (2x readable)
 htext 956,92,"SLERP A -> B",0x67e8f9,2
 hrect 956,112,288,1,0x1e3a5f
 htext 956,128,"SNOWY FOREST",0xe2e8f0,2
 hrect 956,156,288,16,0x1e293b
 movss xmm0,[hud_alpha]
 mulss xmm0,[hud_hundred]
 cvtss2si ebx,xmm0
 imul eax,ebx,288
 xor edx,edx
 mov ecx,100
 div ecx
 hrect 956,156,eax,16,0x06b6d4
 htext 956,184,"NEON STREET",0xf9a8d4,2
 hnum 956,220,ebx,0,2
 htext 996,220,"%",0x67e8f9,2
 htext 1026,220,"SAME FOX SEED",0x94a3b8,2
 htext 956,252,"FROZEN Z-ANCHOR",0x64748b,2
 jmp .done

.card_beat:
 ; Act 4: Beat Sync card (2x readable)
 htext 956,92,"BEAT SYNC",0xf9a8d4,2
 hrect 956,112,288,1,0x1e3a5f
 htext 956,126,"120 BPM KICK",0xe2e8f0,2
 hrect 956,154,288,18,0x1e293b
 mov eax,[hud_kick_env]
 imul eax,288
 xor edx,edx
 mov ecx,100
 div ecx
 mov r8d,0xec4899
 cmp dword [hud_kick_env],45
 jb .kbar
 mov r8d,0xffad24
.kbar:
 hrect 956,154,eax,18,r8d
 cmp dword [hud_graph],0
 je .no_gr
 htext 956,186,"0 HOST CALLS [GRAPH]",0x22c55e,2
 jmp .arch_lbl
.no_gr:
 htext 956,186,"LIVE DIT + TAEHV",0x22c55e,2
.arch_lbl:
 htext 956,216,"346 KB ASM  0 PYTHON",0x67e8f9,2
 htext 956,246,"5-CHN .MOD IN ASM",0x94a3b8,2

.done:
 restore
