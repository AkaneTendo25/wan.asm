section .rodata
demo_sine:
    db 127,130,133,136,139,143,146,149,152,155,158,161,164,167,170,173
    db 176,178,181,184,187,190,192,195,198,200,203,205,208,210,212,215
    db 217,219,221,223,225,227,229,231,233,234,236,238,239,240,242,243
    db 244,245,247,248,249,249,250,251,252,252,253,253,253,254,254,254
    db 254,254,254,254,253,253,253,252,252,251,250,249,249,248,247,245
    db 244,243,242,240,239,238,236,234,233,231,229,227,225,223,221,219
    db 217,215,212,210,208,205,203,200,198,195,192,190,187,184,181,178
    db 176,173,170,167,164,161,158,155,152,149,146,143,139,136,133,130
    db 127,124,121,118,115,111,108,105,102,99,96,93,90,87,84,81
    db 78,76,73,70,67,64,62,59,56,54,51,49,46,44,42,39
    db 37,35,33,31,29,27,25,23,21,20,18,16,15,14,12,11
    db 10,9,7,6,5,5,4,3,2,2,1,1,1,0,0,0
    db 0,0,0,0,1,1,1,2,2,3,4,5,5,6,7,9
    db 10,11,12,14,15,16,18,20,21,23,25,27,29,31,33,35
    db 37,39,42,44,46,49,51,54,56,59,62,64,67,70,73,76
    db 78,81,84,87,90,93,96,99,102,105,108,111,115,118,121,124

align 4
d_f_127:      dd 127.0
d_f_inv127:   dd 0.0078740157          ; 1.0 / 127.0
d_f_eps:      dd 0.0001
d_f_atan_c1:  dd 0.97239411
d_f_atan_c3:  dd 0.19194795
d_f_rad2idx:  dd 40.7436654            ; 128.0 / pi
d_f_tdepth:   dd 3600.0
d_f_tfog:     dd 1.45
d_f_r1:       dd 1.55
d_f_r2:       dd 0.62
d_f_zdist:    dd 4.35
d_f_zscale:   dd 65535.0
d_f_pscale:   dd 0.94
d_f_lx:       dd -0.45
d_f_ly:       dd 0.62
d_f_lz:       dd 0.64
d_f_hx:       dd -0.26
d_f_hy:       dd 0.36
d_f_hz:       dd 0.896
d_f_one:      dd 1.0
d_f_zero:     dd 0.0
d_f_amb:      dd 0.18
d_f_diffk:    dd 0.85
d_f_245:      dd 245.0
d_f_255:      dd 255.0
d_f_rim_r:    dd 55.0
d_f_rim_g:    dd 175.0
d_f_rim_b:    dd 255.0
d_f_base_r:   dd 150.0
d_f_base_g:   dd 120.0
d_f_base_b:   dd 170.0
d_f_var_r:    dd 95.0
d_f_var_g:    dd 115.0
d_f_var_b:    dd 80.0

demo_logo: db 'WAN.ASM',0
%ifdef WIN64
demo_text: db '   WAN.ASM   /   NATIVE WIN64 GPU   /   ZERO PYTORCH   /   PURE X86-64 + PTX   /   VIDEO DIFFUSION   /   '
%else
demo_text: db '   WAN.ASM   /   3D BARE-METAL UEFI   /   NO OS   /   PURE X86-64 AVX2   /   VIDEO DIFFUSION   /   '
%endif
demo_len equ $-demo_text
demo_fps: db 'GOP frames=',0
demo_ms: db ' elapsed_ms=',0
demo_msg: db 'GOP menu ready',13,10,0

section .bss
alignb 8
demo_buf:     resq 1
demo_aux:     resq 1
demo_aux_sz:  resq 1
demo_lut:     resq 1                    ; tw*th*4 bytes: u, v, fog, 0
demo_half:    resq 1                    ; tw*th*4 bytes: RGBX half-res 3D buffer
demo_zbuf:    resq 1                    ; tw*th*2 bytes: uint16 Z-buffer
demo_tex:     resq 1                    ; 256*256*4 bytes: procedural neon tunnel texture
demo_sinf:    resq 1                    ; 256*4 bytes: float32 sin LUT
demo_front:   resq 1
demo_next:    resq 1
demo_start:   resq 1
demo_pitch:   resd 1
demo_phase:   resd 1
demo_frames:  resd 1
demo_tw:      resd 1
demo_th:      resd 1
demo_npix:    resd 1
demo_tor_cx:  resd 1
demo_tor_cy:  resd 1
demo_tor_sc:  resd 1                    ; float32 perspective scale
demo_sA:      resd 1
demo_cA:      resd 1
demo_sB:      resd 1
demo_cB:      resd 1
demo_char:    resw 1

section .text
demo_init:
    save
    lea rsi,[demo_msg]
    call serial_str
    cmp dword [cfg_intro],0
    je .done

    ; Allocate full-res backbuffer
    mov esi,[fb_width]
    imul esi,[fb_height]
    shl rsi,2
    call allocate_raw
    test rax,rax
    jz .done
    mov [demo_buf],rax

    ; Half-res 3D dimensions
    mov eax,[fb_width]
    shr eax,1
    mov [demo_tw],eax
    mov ecx,[fb_height]
    shr ecx,1
    mov [demo_th],ecx
    imul eax,ecx
    mov [demo_npix],eax

    ; Torus center (right-of-center so menu config text sits cleanly on left)
    mov eax,[demo_tw]
    imul eax,eax,3
    shr eax,2
    mov [demo_tor_cx],eax
    mov eax,[demo_th]
    shr eax,1
    add eax,10
    mov [demo_tor_cy],eax
    cvtsi2ss xmm0,dword [demo_th]
    mulss xmm0,[d_f_pscale]
    movss [demo_tor_sc],xmm0

    ; Allocate single contiguous auxiliary slab for 3D LUT, half-FB, Z-buffer, texture, sin_f32
    mov eax,[demo_npix]
    imul rsi,rax,10
    add rsi,263168                      ; 256*256*4 + 256*4
    mov [demo_aux_sz],rsi
    call allocate_raw
    test rax,rax
    jz .fail_aux
    mov [demo_aux],rax

    mov ecx,[demo_npix]
    mov [demo_lut],rax
    lea rdx,[rax+rcx*4]
    mov [demo_half],rdx
    lea rdx,[rdx+rcx*4]
    mov [demo_zbuf],rdx
    lea rdx,[rdx+rcx*2]
    mov [demo_tex],rdx
    add rdx,262144
    mov [demo_sinf],rdx

    ; 1. Build float32 sin LUT from 256-byte demo_sine
    lea rsi,[demo_sine]
    mov rdi,[demo_sinf]
    movss xmm1,[d_f_127]
    movss xmm2,[d_f_inv127]
    xor ecx,ecx
.mk_sin:
    movzx eax,byte [rsi+rcx]
    cvtsi2ss xmm0,eax
    subss xmm0,xmm1
    mulss xmm0,xmm2
    movss [rdi+rcx*4],xmm0
    inc ecx
    cmp ecx,256
    jb .mk_sin

    ; 2. Procedural 256x256 cyber-plasma + glowing grid tunnel texture
    mov rdi,[demo_tex]
    lea r15,[demo_sine]
    xor r8d,r8d                         ; v = 0..255
.tex_v:
    xor r9d,r9d                         ; u = 0..255
.tex_u:
    ; Plasma waves
    mov eax,r9d
    shl eax,1
    and eax,255
    movzx r10d,byte [r15+rax]           ; sin(2u)
    mov eax,r8d
    shl eax,1
    and eax,255
    movzx r11d,byte [r15+rax]           ; sin(2v)
    lea eax,[r9+r8]
    and eax,255
    movzx edx,byte [r15+rax]            ; sin(u+v)
    add r10d,r11d
    add r10d,edx
    shr r10d,2                          ; p in 0..191

    ; Base deep indigo-violet-cyan gradient
    mov eax,r10d
    shr eax,2
    add eax,14                          ; R
    mov ebx,r10d
    shr ebx,1
    add ebx,26                          ; G
    mov ecx,r10d
    add ecx,68                          ; B
    cmp ecx,255
    jbe .b_ok
    mov ecx,255
.b_ok:
    ; Cyber grid lines every 32 texels + energy rings every 64 along v
    mov edx,r9d
    and edx,31
    cmp edx,2
    jb .grid_hi
    mov edx,r8d
    and edx,31
    cmp edx,2
    jb .grid_hi
    mov edx,r8d
    and edx,63
    cmp edx,4
    jb .ring_hi
    jmp .pack_tex
.ring_hi:
    add eax,95
    add ebx,30
    add ecx,110
    jmp .clamp_tex
.grid_hi:
    add eax,25
    add ebx,155
    add ecx,175
.clamp_tex:
    cmp eax,255
    jbe .cr
    mov eax,255
.cr:
    cmp ebx,255
    jbe .cg
    mov ebx,255
.cg:
    cmp ecx,255
    jbe .pack_tex
    mov ecx,255
.pack_tex:
    shl eax,16
    shl ebx,8
    or eax,ebx
    or eax,ecx
    mov [rdi],eax
    add rdi,4
    inc r9d
    cmp r9d,256
    jb .tex_u
    inc r8d
    cmp r8d,256
    jb .tex_v

    ; 3. Precompute half-res 3D tunnel LUT (u=atan2, v=depth, fog=distance)
    mov rdi,[demo_lut]
    mov r12d,[demo_tw]
    mov r13d,[demo_th]
    mov r14d,r12d
    shr r14d,1                          ; cx
    mov r15d,r13d
    shr r15d,1                          ; cy
    xor r8d,r8d                         ; y = 0..th-1
.lut_y:
    mov eax,r8d
    sub eax,r15d
    cvtsi2ss xmm7,eax                   ; dy
    movaps xmm6,xmm7
    mulss xmm6,xmm6                     ; dy^2
    xor r9d,r9d                         ; x = 0..tw-1
.lut_x:
    mov eax,r9d
    sub eax,r14d
    cvtsi2ss xmm5,eax                   ; dx
    movaps xmm0,xmm5
    mulss xmm0,xmm0                     ; dx^2
    addss xmm0,xmm6
    sqrtss xmm0,xmm0                    ; dist = sqrt(dx^2 + dy^2)

    ; v = int(3600 / (dist + 1)) & 255
    movaps xmm1,xmm0
    addss xmm1,[d_f_one]
    movss xmm2,[d_f_tdepth]
    divss xmm2,xmm1
    cvttss2si ebx,xmm2
    and ebx,255                         ; ebx = v

    ; fog = clamp(int(dist * 1.45), 0, 255)
    movaps xmm1,xmm0
    mulss xmm1,[d_f_tfog]
    cvttss2si ecx,xmm1
    cmp ecx,255
    jbe .fog_ok
    mov ecx,255
.fog_ok:
    ; Fast SSE2 octant atan2(dy, dx) -> u in 0..255
    mov eax,r9d
    sub eax,r14d                        ; idx_x = dx
    mov edx,r8d
    sub edx,r15d                        ; idx_y = dy
    mov r10d,eax
    sar r10d,31                         ; sign_x (-1 if dx<0)
    xor eax,r10d
    sub eax,r10d                        ; |dx|
    mov r11d,edx
    sar r11d,31                         ; sign_y (-1 if dy<0)
    xor edx,r11d
    sub edx,r11d                        ; |dy|

    cmp eax,edx
    jb .oct_swap
    ; |dx| >= |dy|: t = |dy| / (|dx| + eps)
    cvtsi2ss xmm1,edx
    cvtsi2ss xmm2,eax
    addss xmm2,[d_f_eps]
    divss xmm1,xmm2
    movaps xmm2,xmm1
    mulss xmm2,xmm2
    mulss xmm2,[d_f_atan_c3]
    movss xmm3,[d_f_atan_c1]
    subss xmm3,xmm2
    mulss xmm1,xmm3
    mulss xmm1,[d_f_rad2idx]
    cvttss2si eax,xmm1                  ; a in 0..32
    jmp .oct_quad
.oct_swap:
    ; |dy| > |dx|: t = |dx| / (|dy| + eps), a = 64 - atan(t)
    cvtsi2ss xmm1,eax
    cvtsi2ss xmm2,edx
    addss xmm2,[d_f_eps]
    divss xmm1,xmm2
    movaps xmm2,xmm1
    mulss xmm2,xmm2
    mulss xmm2,[d_f_atan_c3]
    movss xmm3,[d_f_atan_c1]
    subss xmm3,xmm2
    mulss xmm1,xmm3
    mulss xmm1,[d_f_rad2idx]
    cvttss2si edx,xmm1
    mov eax,64
    sub eax,edx                         ; a in 32..64
.oct_quad:
    test r10d,r10d
    jns .qx_pos
    mov edx,128
    sub edx,eax
    mov eax,edx
.qx_pos:
    test r11d,r11d
    jns .qy_pos
    neg eax
.qy_pos:
    and eax,255                         ; u in 0..255
    shl ebx,8
    shl ecx,16
    or eax,ebx
    or eax,ecx
    mov [rdi],eax
    add rdi,4

    inc r9d
    cmp r9d,r12d
    jb .lut_x
    inc r8d
    cmp r8d,r13d
    jb .lut_y

    call ticks
    mov [demo_start],rax
    jmp .done

.fail_aux:
    mov rdi,[demo_buf]
    mov qword [demo_buf],0
    mov esi,[fb_width]
    imul esi,[fb_height]
    shl rsi,2
    call deallocate
.done:
    restore

demo_free:
    mov rdi,[demo_aux]
    test rdi,rdi
    jz .free_buf
    mov qword [demo_aux],0
    mov rsi,[demo_aux_sz]
    call deallocate
.free_buf:
    mov rdi,[demo_buf]
    test rdi,rdi
    jz .done
    call ticks
    sub rax,[demo_start]
    xor edx,edx
    div qword [tsc_ms]
    push rax
    lea rsi,[demo_fps]
    call serial_str
    mov eax,[demo_frames]
    call serial_dec
    lea rsi,[demo_ms]
    call serial_str
    pop rax
    call serial_dec
    lea rsi,[str_crlf]
    call serial_str
    mov qword [demo_buf],0
    mov esi,[fb_width]
    imul esi,[fb_height]
    shl rsi,2
    jmp deallocate
.done:
    ret

demo_draw:
    save
    mov rax,[demo_buf]
    test rax,rax
    jz .done
    xchg [fb_base],rax
    mov [demo_front],rax
    mov eax,[fb_width]
    xchg [fb_stride],eax
    mov [demo_pitch],eax

    ; 60 Hz animation clock
    call ticks
    sub rax,[demo_start]
    imul rax,60
    xor edx,edx
    imul rcx,[tsc_ms],1000
    div rcx
    mov [demo_phase],eax
    inc rax
    imul rax,rcx
    xor edx,edx
    mov ecx,60
    div rcx
    add rax,[demo_start]
    mov [demo_next],rax

    ; === PASS 1: Software 3D Textured Tunnel + Depth Fog + Z-Buffer Clear ===
    mov rsi,[demo_lut]
    mov rdi,[demo_half]
    mov rbx,[demo_zbuf]
    mov r12,[demo_tex]
    mov ecx,[demo_npix]
    mov r8d,[demo_phase]                ; u_off = phase (camera spin)
    imul r9d,r8d,3                      ; v_off = phase * 3 (forward flight)
.tun_loop:
    mov eax,[rsi]
    add rsi,4
    mov edx,eax
    add edx,r8d
    and edx,255                         ; u
    mov r10d,eax
    shr r10d,8
    add r10d,r9d
    and r10d,255                        ; v
    shl r10d,8
    or r10d,edx
    mov r11d,[r12+r10*4]                ; texel 0x00RRGGBB
    shr eax,16
    and eax,255                         ; fog 0..255
    ; Shade R, G, B by depth fog
    mov edx,r11d
    and edx,0x00FF00FF
    imul edx,eax
    shr edx,8
    and edx,0x00FF00FF
    and r11d,0x0000FF00
    imul r11d,eax
    shr r11d,8
    and r11d,0x0000FF00
    or edx,r11d
    mov [rdi],edx
    add rdi,4
    mov word [rbx],0
    add rbx,2
    dec ecx
    jnz .tun_loop

    ; === PASS 2: Rotating 3D Phong-Shaded Torus with Z-Buffer ===
    mov r15,[demo_sinf]
    mov eax,[demo_phase]
    shl eax,1
    and eax,255
    movss xmm0,[r15+rax*4]
    movss [demo_sA],xmm0
    add eax,64
    and eax,255
    movss xmm0,[r15+rax*4]
    movss [demo_cA],xmm0

    mov eax,[demo_phase]
    imul eax,eax,3
    and eax,255
    movss xmm0,[r15+rax*4]
    movss [demo_sB],xmm0
    add eax,64
    and eax,255
    movss xmm0,[r15+rax*4]
    movss [demo_cB],xmm0

    mov r12d,[demo_tw]
    mov r13d,[demo_th]
    mov r14,[demo_half]
    mov rbx,[demo_zbuf]
    xor r8d,r8d                         ; phi = 0..254 step 2 (128 steps)
.tor_phi:
    mov eax,r8d
    movss xmm10,[r15+rax*4]             ; sp = sin(phi)
    add eax,64
    and eax,255
    movss xmm11,[r15+rax*4]             ; cp = cos(phi)

    ; Iridescent chrome-gold-cyan base tint varying along phi + phase
    mov eax,r8d
    add eax,[demo_phase]
    and eax,255
    movss xmm12,[r15+rax*4]             ; sin(phi+t) in -1..1
    add eax,85
    and eax,255
    movss xmm13,[r15+rax*4]             ; shifted +120 deg
    add eax,85
    and eax,255
    movss xmm14,[r15+rax*4]             ; shifted +240 deg

    xor r9d,r9d                         ; theta = 0..252 step 4 (64 steps)
.tor_theta:
    mov eax,r9d
    movss xmm8,[r15+rax*4]              ; st = sin(theta)
    add eax,64
    and eax,255
    movss xmm9,[r15+rax*4]              ; ct = cos(theta)

    ; Point on torus: r = R1 + R2*ct; x0=r*cp, y0=r*sp, z0=R2*st
    movaps xmm0,xmm9
    mulss xmm0,[d_f_r2]
    addss xmm0,[d_f_r1]                 ; r
    movaps xmm1,xmm0
    mulss xmm1,xmm11                    ; x0
    movaps xmm2,xmm0
    mulss xmm2,xmm10                    ; y0
    movaps xmm3,xmm8
    mulss xmm3,[d_f_r2]                 ; z0

    ; Rotate point by Rx(A) then Ry(B)
    ; y1 = y0*cA - z0*sA; z1 = y0*sA + z0*cA
    movaps xmm4,xmm2
    mulss xmm4,[demo_cA]
    movaps xmm5,xmm3
    mulss xmm5,[demo_sA]
    subss xmm4,xmm5                     ; y1 (= y2)
    movaps xmm5,xmm2
    mulss xmm5,[demo_sA]
    movaps xmm6,xmm3
    mulss xmm6,[demo_cA]
    addss xmm5,xmm6                     ; z1
    ; x2 = x0*cB + z1*sB; z2 = -x0*sB + z1*cB
    movaps xmm6,xmm1
    mulss xmm6,[demo_cB]
    movaps xmm7,xmm5
    mulss xmm7,[demo_sB]
    addss xmm6,xmm7                     ; x2
    mulss xmm5,[demo_cB]
    mulss xmm1,[demo_sB]
    subss xmm5,xmm1                     ; z2

    ; Perspective projection
    addss xmm5,[d_f_zdist]
    movss xmm0,[d_f_one]
    divss xmm0,xmm5                     ; ooz = 1 / (z2 + 4.35)
    movaps xmm7,xmm0
    mulss xmm7,[demo_tor_sc]            ; scale * ooz
    mulss xmm6,xmm7
    cvttss2si esi,xmm6
    add esi,[demo_tor_cx]               ; px
    mulss xmm4,xmm7
    cvttss2si edi,xmm4
    mov eax,[demo_tor_cy]
    sub eax,edi
    mov edi,eax                         ; py

    ; Bounds check for 3x3 splat (1 <= px < tw-1, 1 <= py < th-1)
    cmp esi,1
    jl .next_theta
    lea eax,[r12-1]
    cmp esi,eax
    jge .next_theta
    cmp edi,1
    jl .next_theta
    lea eax,[r13-1]
    cmp edi,eax
    jge .next_theta

    ; Quick Z-check at center before shading
    movaps xmm7,xmm0
    mulss xmm7,[d_f_zscale]
    cvttss2si ebp,xmm7                  ; z16
    mov eax,edi
    imul eax,r12d
    add eax,esi                         ; center pixel index
    movzx edx,word [rbx+rax*2]
    cmp ebp,edx
    jle .next_theta

    ; Rotate normal (ct*cp, ct*sp, st) by Rx(A) then Ry(B)
    movaps xmm1,xmm9
    mulss xmm1,xmm11                    ; nx0
    movaps xmm2,xmm9
    mulss xmm2,xmm10                    ; ny0
    movaps xmm3,xmm8                    ; nz0

    movaps xmm4,xmm2
    mulss xmm4,[demo_cA]
    movaps xmm5,xmm3
    mulss xmm5,[demo_sA]
    subss xmm4,xmm5                     ; ny2
    movaps xmm5,xmm2
    mulss xmm5,[demo_sA]
    movaps xmm6,xmm3
    mulss xmm6,[demo_cA]
    addss xmm5,xmm6                     ; nz1
    movaps xmm6,xmm1
    mulss xmm6,[demo_cB]
    movaps xmm7,xmm5
    mulss xmm7,[demo_sB]
    addss xmm6,xmm7                     ; nx2
    mulss xmm5,[demo_cB]
    mulss xmm1,[demo_sB]
    subss xmm5,xmm1                     ; nz2

    ; Diffuse = max(0, dot(N, L))
    movaps xmm0,xmm6
    mulss xmm0,[d_f_lx]
    movaps xmm1,xmm4
    mulss xmm1,[d_f_ly]
    addss xmm0,xmm1
    movaps xmm1,xmm5
    mulss xmm1,[d_f_lz]
    addss xmm0,xmm1
    maxss xmm0,[d_f_zero]               ; diff
    mulss xmm0,[d_f_diffk]
    addss xmm0,[d_f_amb]                ; shade = 0.18 + 0.85*diff

    ; Specular = max(0, dot(N, H))^16
    movaps xmm1,xmm6
    mulss xmm1,[d_f_hx]
    movaps xmm2,xmm4
    mulss xmm2,[d_f_hy]
    addss xmm1,xmm2
    movaps xmm2,xmm5
    mulss xmm2,[d_f_hz]
    addss xmm1,xmm2
    maxss xmm1,[d_f_zero]
    mulss xmm1,xmm1                     ; ^2
    mulss xmm1,xmm1                     ; ^4
    mulss xmm1,xmm1                     ; ^8
    mulss xmm1,xmm1                     ; ^16

    ; Rim glow = (1 - max(0, nz2))^2
    movaps xmm2,xmm5
    maxss xmm2,[d_f_zero]
    movss xmm3,[d_f_one]
    subss xmm3,xmm2
    mulss xmm3,xmm3                     ; rim

    ; Compute RGB channels
    ; R = clamp(shade*(150 + 95*xmm12) + 245*spec + 55*rim, 0, 255)
    movaps xmm4,xmm12
    mulss xmm4,[d_f_var_r]
    addss xmm4,[d_f_base_r]
    mulss xmm4,xmm0
    movaps xmm5,xmm1
    mulss xmm5,[d_f_245]
    addss xmm4,xmm5
    movaps xmm5,xmm3
    mulss xmm5,[d_f_rim_r]
    addss xmm4,xmm5
    minss xmm4,[d_f_255]
    maxss xmm4,[d_f_zero]
    cvttss2si r10d,xmm4                 ; R

    ; G = clamp(shade*(120 + 115*xmm13) + 245*spec + 175*rim, 0, 255)
    movaps xmm4,xmm13
    mulss xmm4,[d_f_var_g]
    addss xmm4,[d_f_base_g]
    mulss xmm4,xmm0
    movaps xmm5,xmm1
    mulss xmm5,[d_f_245]
    addss xmm4,xmm5
    movaps xmm5,xmm3
    mulss xmm5,[d_f_rim_g]
    addss xmm4,xmm5
    minss xmm4,[d_f_255]
    maxss xmm4,[d_f_zero]
    cvttss2si r11d,xmm4                 ; G

    ; B = clamp(shade*(170 + 80*xmm14) + 255*spec + 255*rim, 0, 255)
    movaps xmm4,xmm14
    mulss xmm4,[d_f_var_b]
    addss xmm4,[d_f_base_b]
    mulss xmm4,xmm0
    movaps xmm5,xmm1
    mulss xmm5,[d_f_255]
    addss xmm4,xmm5
    movaps xmm5,xmm3
    mulss xmm5,[d_f_rim_b]
    addss xmm4,xmm5
    minss xmm4,[d_f_255]
    maxss xmm4,[d_f_zero]
    cvttss2si ecx,xmm4                  ; B

    shl r10d,16
    shl r11d,8
    or r10d,r11d
    or r10d,ecx                         ; final 0x00RRGGBB color

    ; Splat 3x3 solid Z-tested stamp around (px, py)
    mov ecx,eax
    sub ecx,r12d
    dec ecx                             ; top-left of 3x3
    mov edx,3
.splat_row:
    ; 3 horizontal pixels
    cmp bp,[rbx+rcx*2]
    jbe .sp1
    mov [rbx+rcx*2],bp
    mov [r14+rcx*4],r10d
.sp1:
    cmp bp,[rbx+rcx*2+2]
    jbe .sp2
    mov [rbx+rcx*2+2],bp
    mov [r14+rcx*4+4],r10d
.sp2:
    cmp bp,[rbx+rcx*2+4]
    jbe .sp3
    mov [rbx+rcx*2+4],bp
    mov [r14+rcx*4+8],r10d
.sp3:
    add ecx,r12d
    dec edx
    jnz .splat_row

.next_theta:
    add r9d,4
    cmp r9d,256
    jb .tor_theta
    add r8d,2
    cmp r8d,256
    jb .tor_phi

    ; === PASS 3: Fast 2x2 Upscale half_fb -> demo_buf (full resolution) ===
    mov rsi,[demo_half]
    mov rdi,[fb_base]
    mov r12d,[demo_tw]
    mov r13d,[demo_th]
    mov r14d,[fb_width]
    shl r14,2                           ; full row bytes
    xor r8d,r8d
.up_y:
    mov rdx,rdi
    lea rbx,[rdi+r14]
    mov ecx,r12d
.up_x:
    mov eax,[rsi]
    add rsi,4
    mov [rdx],eax
    mov [rdx+4],eax
    mov [rbx],eax
    mov [rbx+4],eax
    add rdx,8
    add rbx,8
    dec ecx
    jnz .up_x
    lea rdi,[rdi+r14*2]
    inc r8d
    cmp r8d,r13d
    jb .up_y

    ; === PASS 4: Crisp Full-Res Demoscene Overlay (Copperbar + Logo + Scroller + Config Box) ===
    ; Sleek top neon copperbar accent
    lea r15,[demo_sine]
    mov eax,[demo_phase]
    and eax,255
    movzx eax,byte [r15+rax]
    shr eax,3
    add eax,22
    mov ebp,eax
    mov r12d,-8
.cbar:
    mov eax,r12d
    imul eax,eax
    neg eax
    add eax,68
    imul r8d,eax,0x000203
    add r8d,0x0c1438
    xor edi,edi
    lea esi,[rbp+r12]
    mov edx,[fb_width]
    mov ecx,1
    call gop_fill_rect
    inc r12d
    cmp r12d,8
    jle .cbar

    ; 3D extruded WAN.ASM logo at top-left/center
    mov eax,[fb_width]
    xor edx,edx
    mov ecx,104
    div ecx
    lea r12d,[rax+1]
    mov ebx,8
.logo:
    mov edi,[fb_width]
    shr edi,1
    imul eax,r12d,21
    sub edi,eax
    add edi,ebx
    mov esi,68
    add esi,ebx
    lea rdx,[demo_logo]
    mov ecx,0x0b0724
    test ebx,ebx
    jnz .layer
    mov ecx,0xfff099
.layer:
    mov r8d,r12d
    call gop_draw_str
    sub ebx,4
    jns .logo

    ; Clean dark bordered panel on the LEFT for menu config text (keeps 3D torus clear on right!)
    mov edi,20
    mov esi,[fb_height]
    shr esi,1
    sub esi,28
    mov edx,556
    mov ecx,48
    mov r8d,0x101428
    call gop_fill_rect
    ; Top & bottom cyan borders on config panel
    mov edi,20
    mov esi,[fb_height]
    shr esi,1
    sub esi,28
    mov edx,556
    mov ecx,2
    mov r8d,0x38bdf8
    call gop_fill_rect
    mov edi,20
    mov esi,[fb_height]
    shr esi,1
    add esi,18
    mov edx,556
    mov ecx,2
    mov r8d,0x38bdf8
    call gop_fill_rect

    ; Smooth rainbow sine-scroller at bottom
    mov eax,[demo_phase]
    shl eax,1
    xor edx,edx
    mov ecx,18
    div ecx
    mov ebx,edx
    neg ebx
    xor edx,edx
    mov ecx,demo_len
    div ecx
    mov ebp,edx
.scroll:
    lea rax,[demo_text]
    mov al,[rax+rbp]
    mov [demo_char],al
    test ebx,ebx
    js .advance
    mov eax,ebx
    shr eax,1
    add eax,[demo_phase]
    movzx eax,al
    movzx eax,byte [r15+rax]
    mov ecx,eax
    shl ecx,16
    or ecx,0x00d8ff
    shr eax,2
    imul esi,[fb_height],3
    shr esi,2
    sub esi,12
    add esi,eax
    mov edi,ebx
    lea rdx,[demo_char]
    mov r8d,3
    call gop_draw_str
.advance:
    inc ebp
    cmp ebp,demo_len
    jb .more
    xor ebp,ebp
.more:
    add ebx,18
    cmp ebx,[fb_width]
    jb .scroll
.done:
    restore

demo_present:
    save
    mov rsi,[demo_buf]
    test rsi,rsi
    jz .done
    mov rdi,[demo_front]
    mov [fb_base],rdi
    mov eax,[demo_pitch]
    mov [fb_stride],eax
    sub eax,[fb_width]
    mov edx,[fb_height]
.row:
    mov ecx,[fb_width]
    rep movsd
    lea rdi,[rdi+rax*4]
    dec edx
    jnz .row
    sfence
    inc dword [demo_frames]
.done:
    restore
