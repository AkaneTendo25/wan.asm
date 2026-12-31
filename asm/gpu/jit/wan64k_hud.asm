; A single output frame, a sidebar in packed full-range YUV444, and
; (demo only) up to three unscaled source frames for the dissolve.
boundary wan64k_hud
%define LUMA (1280*720)
section .rodata
hud_header: db "YUV4MPEG2 W1280 H720 F16:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL",10
hud_header_len equ $-hud_header
hud_zoom: dd 0.045
hud_width: dd 960.0
hud_height: dd 720.0
hud_unit: dd 1.0
hud_fixed: dd 16384.0
section .bss
hud_fd: resq 1
hud_index: resd 1
hud_audio: resd 1
hud_row: resq 1
hud_total: resd 1
hud_clip: resd 1
hud_last: resd 1
hud_overlap: resd 1
hud_tail: resq 1
hud_size: resd 1
hud_src: resq 1
hud_buf: resb LUMA*3/2
panel: resd 320*720
section .text
hud_stream:
 save
 mov rdi,[arg_out]
 test rdi,rdi
 jnz .open
 mov edi,default_out
.open:
 call create_file
 mov [hud_fd],rdi
 mov esi,hud_header
 mov edx,hud_header_len
 call write_all
 mov eax,[synth_telem_count]
 mov [hud_total],eax
 cmp qword [video],0
 je .clip
 imul eax,[vd_hw],3
 shr eax,1
 mov [hud_size],eax
 mov ecx,[output_frames]
 cmp qword [arg_demo],0
 jne .demo
 mov [hud_total],ecx
 jmp .clip
.demo:
 mov eax,[hud_total]
 sub eax,ecx
 jbe .clip
 ; last clip index = ceil((total - decoded) / stride).
 xor esi,esi
 cmp ecx,5
 jb .stride
 mov esi,1
 je .stride
 mov esi,3
.stride:
 mov [hud_overlap],esi
 sub ecx,esi
 lea eax,[rax+rcx-1]
 xor edx,edx
 div ecx
 mov [hud_last],eax
 imul esi,[hud_size]
 test esi,esi
 jz .clip
 call allocate
 mov [hud_tail],rax
.clip:
 mov r12,[video]
 mov r13d,[output_frames]
 cmp qword [video],0
 jne .gpu_clip
 mov r13d,[hud_total]
.gpu_clip:
 mov ebx,[hud_overlap]
 cmp dword [hud_clip],0
 je .limit
 test ebx,ebx
 jz .limit
 ; Equal weights for one frame, 1/4, 1/2, 3/4 for three.
 mov rsi,[hud_tail]
 mov rdi,r12
 mov edx,ebx
.mix:
 mov ecx,[hud_size]
.pixel:
 movdqu xmm0,[rsi]
 movdqu xmm1,[rdi]
 movdqa xmm2,xmm0
 pavgb xmm2,xmm1
 cmp edx,2
 je .store
 jb .late
 pavgb xmm2,xmm0
 jmp .store
.late:
 cmp ebx,1
 je .store
 pavgb xmm2,xmm1
.store:
 movdqu [rdi],xmm2
 add rsi,16
 add rdi,16
 sub ecx,16
 jnz .pixel
 dec edx
 jnz .mix
.limit:
 mov eax,[hud_clip]
 cmp eax,[hud_last]
 je .frame
 sub r13d,ebx
.frame:
 mov [hud_src],r12
 mov eax,[hud_index]
 xor edx,edx
 div dword [synth_telem_count]
 mov [hud_audio],edx
 shl edx,5
 add edx,synth_telem
 mov [hud_row],rdx
 call hud_render
 mov rdi,[hud_fd]
 mov esi,marker
 mov edx,6
 call write_all
 mov esi,hud_buf
 mov edx,LUMA*3/2
 call write_all
 inc dword [hud_index]
 mov eax,[hud_index]
 cmp eax,[hud_total]
 jae .done
 mov eax,[hud_size]
 add r12,rax
 dec r13d
 jnz .frame
 imul ebx,eax
 mov ecx,ebx
 mov rsi,r12
 mov rdi,[hud_tail]
 rep movsb
 inc dword [hud_clip]
 cmp qword [arg_prompt2],0
 je .noise
 cvtsi2sd xmm0,dword [hud_clip]
 cvtsi2sd xmm1,dword [hud_last]
 divsd xmm0,xmm1
 movsd [morph],xmm0
 call wan64k_slerp_prompt
.noise:
 mov rdi,[latent]
 mov ecx,[latent_count]
 call fill_normal
 call wan64k_run_dit
 call wan64k_decode_taehv
 jmp .clip
.done:
 sys 3
 restore

hud_render:
 save
 mov rsi,[hud_src]
 mov edi,hud_buf
 test rsi,rsi
 jnz .scale
 mov ecx,LUMA/4
 mov eax,0x10101010
 rep stosd
 mov eax,0x80808080
 mov ecx,LUMA/8
 rep stosd
 jmp .right
.scale:
 cvtsi2ss xmm0,dword [vd_w]
 divss xmm0,[hud_width]
 cvtsi2ss xmm1,dword [vd_h]
 divss xmm1,[hud_height]
 minss xmm0,xmm1
 mov rax,[hud_row]
 movss xmm1,[rax+16]
 mulss xmm1,[hud_zoom]
 addss xmm1,[hud_unit]
 divss xmm0,xmm1
 mulss xmm0,[hud_fixed]
 cvtss2si ebp,xmm0
 mov r8d,[vd_w]
 mov r9d,[vd_h]
 mov r10d,960
 mov r11d,720
 call hud_plane
 shr r8d,1
 shr r9d,1
 shr r10d,1
 shr r11d,1
 call hud_plane
 call hud_plane
.right:
 call hud_panel
 call hud_pack
 restore

; Pixel-centred inverse cover transform. Q14 step, Q8 interpolation
; fractions. Clamp to [0, dimension-1) so both neighbours always exist.
%macro hud_axis 3
 mov %1,%2
 shl %1,14
 sub %1,16384
 lea eax,[%3-1]
 imul eax,ebp
 sub %1,eax
 sar %1,1
%endmacro
%macro hud_coord 3
 mov %1,%2
 xor eax,eax
 test %1,%1
 cmovs %1,eax
 lea eax,[%3-1]
 shl eax,14
 dec eax
 cmp %1,eax
 cmova %1,eax
%endmacro
hud_plane:
 push rsi
 hud_axis r12d,r8d,r10d
 hud_axis r13d,r9d,r11d
 mov r14d,r11d
.row:
 hud_coord edx,r13d,r9d
 mov ebx,edx
 shr ebx,14
 imul ebx,r8d
 add rbx,rsi
 shr edx,6
 movzx edx,dl
 movd xmm0,edx
 lea r15,[rbx+r8]
 mov ecx,r12d
 push r10
.col:
 hud_coord edx,ecx,r8d
 mov eax,edx
 shr eax,14
 shr edx,6
 movzx edx,dl
 push rcx
 movzx ecx,byte [rbx+rax]
 movzx esi,byte [rbx+rax+1]
 sub esi,ecx
 imul esi,edx
 shl ecx,8
 add esi,ecx
 movzx ecx,byte [r15+rax]
 movzx eax,byte [r15+rax+1]
 sub eax,ecx
 imul eax,edx
 shl ecx,8
 add eax,ecx
 sub eax,esi
 movd edx,xmm0
 imul eax,edx
 shl esi,8
 lea eax,[rax+rsi+32768]
 shr eax,16
 stosb
 pop rcx
 add ecx,ebp
 dec r10d
 jnz .col
 pop r10
 mov rsi,[rsp]
 mov eax,320
 cmp r10d,960
 je .pitch
 shr eax,1
.pitch:
 add edi,eax
 add r13d,ebp
 dec r14d
 jnz .row
 pop rsi
 mov eax,r8d
 imul eax,r9d
 add rsi,rax
 ret

; Convert RGB constants once at assembly time (BT.601 full range).
; Two guard bits per lane let four chroma samples add without carry.
%define hr(c) (((c)>>16)&255)
%define hg(c) (((c)>>8)&255)
%define hb(c) ((c)&255)
%define hy(c) ((19595*hr(c)+38470*hg(c)+7471*hb(c)+32768)>>16)
%define hu(c) ((8421376-11059*hr(c)-21709*hg(c)+32768*hb(c))>>16)
%define hv(c) ((8421376+32768*hr(c)-27439*hg(c)-5329*hb(c))>>16)
%define ink(c) (hy(c)+(hu(c)<<10)+(hv(c)<<20))
%define cyan ink(0x00e5ff)
%define amber ink(0xffbe55)
%define snow ink(0xdceeff)
%define steel ink(0x90adca)
%define lime ink(0x81ffbe)
%define rule ink(0x1e3a5f)
%define xy(x,y) (panel+4*((y)*320+(x)))
hud_pack:
 mov esi,panel
 mov edi,hud_buf+960
 mov ebx,hud_buf+LUMA+480
 mov ebp,360
.row:
 mov ecx,160
.pair:
 mov eax,[rsi]
 mov edx,[rsi+4]
 mov [rdi],al
 mov [rdi+1],dl
 add eax,edx
 mov edx,[rsi+1280]
 mov [rdi+1280],dl
 add eax,edx
 mov edx,[rsi+1284]
 mov [rdi+1281],dl
 add eax,edx
 shr eax,12
 mov [rbx],al
 shr eax,10
 mov [rbx+LUMA/4],al
 inc ebx
 add esi,8
 add edi,2
 dec ecx
 jnz .pair
 add esi,1280
 add edi,2240
 add ebx,480
 dec ebp
 jnz .row
 ret

section .rodata
; 5 columns per glyph, LSB at the top, ASCII space through underscore.
hud_font:
 db 0,0,0,0,0, 0,0,95,0,0, 0,7,0,7,0, 20,127,20,127,20
 db 36,42,127,42,18, 35,19,8,100,98, 54,73,85,34,80, 0,0,7,0,0
 db 0,28,34,65,0, 0,65,34,28,0, 20,8,62,8,20, 8,8,62,8,8
 db 0,80,48,0,0, 8,8,8,8,8, 0,96,96,0,0, 32,16,8,4,2
 db 62,81,73,69,62, 0,66,127,64,0, 98,81,73,73,70, 34,65,73,73,54
 db 24,20,18,127,16, 39,69,69,69,57, 60,74,73,73,48, 1,113,9,5,3
 db 54,73,73,73,54, 6,73,73,41,30, 0,54,54,0,0, 0,86,54,0,0
 db 8,20,34,65,0, 20,20,20,20,20, 0,65,34,20,8, 2,1,81,9,6
 db 62,65,93,85,94, 126,9,9,9,126, 127,73,73,73,54, 62,65,65,65,34
 db 127,65,65,34,28, 127,73,73,73,65, 127,9,9,9,1, 62,65,73,73,122
 db 127,8,8,8,127, 0,65,127,65,0, 32,64,65,63,1, 127,8,20,34,65
 db 127,64,64,64,64, 127,2,12,2,127, 127,4,8,16,127, 62,65,65,65,62
 db 127,9,9,9,6, 62,65,81,33,94, 127,9,25,41,70, 38,73,73,73,50
 db 1,1,127,1,1, 63,64,64,64,63, 31,32,64,32,31, 127,32,24,32,127
 db 99,20,8,20,99, 3,4,120,4,3, 97,81,73,69,67, 0,127,65,65,0
 db 2,4,8,16,32, 0,65,65,127,0, 4,2,1,2,4, 64,64,64,64,64
hud_pipe: db 0,0,127,0,0
hud_title: db "WAN64K",0
hud_sub: db "SM120 RUNTIME JIT",0
hud_elf: db "ELF  : ",0
hud_max: db " / 65536 B",0
hud_sass: db "SASS : ",0
hud_ms: db " MS",0
hud_jit: db " B    JIT ",0
hud_cubin: db "CUBIN: ",0
hud_ram: db " B IN RAM",0
hud_badge: db "0 PTX | 0 CUBIN | 0 PCM",0
hud_dit: db "DIT ",0
hud_tae: db " MS   TAE ",0
hud_act: db "ACT ",0
hud_morph: db "/4    MORPH ",0
hud_num: db "    FRAME ",0
hud_live: db "LIVE SM120 SASS [RAM]",0
hud_synth: db "4-CH RAM SYNTH 128 BPM",0
hud_mod: db "4-CH MOD OVERRIDE",0
hud_ch: db "KCK",0,"BAS",0,"LED",0,"ARP",0
hud_colors: dd ink(0xec4899),ink(0xf59e0b),ink(0x06b6d4),ink(0xa855f7)
hud_hundred: dq 100.0
hud_meter: dd 258.0
hud_digits: db "0123456789ABCDEF"
section .text
; EDI points to a panel pixel. ESI string, EDX ink, EBX pixel width.
hud_text:
 movzx eax,byte [rsi]
 inc esi
 test al,al
 jz .done
 cmp al,'|'
 jne .glyph
 mov eax,hud_pipe
 jmp .columns
.glyph:
 lea eax,[rax+rax*4+hud_font-160]
.columns:
 lea r8d,[rax+5]
.column:
 mov cl,[rax]
 mov r9d,edi
.bit:
 shr cl,1
 jnc .skip
 mov [r9],edx
 cmp ebx,4
 je .skip
 mov [r9+4],edx
 mov [r9+1280],edx
 mov [r9+1284],edx
.skip:
 add r9d,1280
 cmp ebx,4
 je .next
 add r9d,1280
.next:
 test cl,cl
 jnz .bit
 add edi,ebx
 inc eax
 cmp eax,r8d
 jb .column
 add edi,ebx
 jmp hud_text
.done:
 ret

%macro label_h 4-5 1
 mov edi,xy(%1,%2)
 mov esi,%3
 mov edx,%4
 mov ebx,4*%5
 call hud_text
%endmacro
%macro bar_h 5
 mov edi,xy(%1,%2)
 mov ecx,%3
 mov edx,%4
 mov eax,%5
 call hud_rect
%endmacro
hud_rect:
 push rcx
 push rdi
 rep stosd
 pop rdi
 pop rcx
 add edi,1280
 dec edx
 jnz hud_rect
 ret
hud_hex:
 rol rax,4
 mov r8d,eax
 and r8d,15
 mov dl,[hud_digits+r8]
 mov [rdi],dl
 inc edi
 loop hud_hex
 ret
hud_fixed2:
 xor edx,edx
 mov ecx,100
 div rcx
 push rdx
 call decimal
 mov al,'.'
 stosb
 pop rax
 mov ecx,10
 xor edx,edx
 div ecx
 mov ah,dl
 add ax,0x3030
 stosw
 ret
hud_time:
 xor edx,edx
 mov ecx,10000
 div rcx
 jmp hud_fixed2
%macro append_h 1
 mov esi,%1
 call copy_string
 dec edi
%endmacro
%macro show_h 2
 mov byte [rdi],0
 label_h 14,%1,line,%2
%endmacro
hud_panel:
 bar_h 0,0,320,720,ink(0x080c14)
 bar_h 0,0,2,720,rule
 bar_h 0,0,2,32,cyan
 bar_h 14,154,292,1,rule
 bar_h 14,398,292,1,rule
 bar_h 14,540,292,1,rule
 label_h 14,12,hud_title,cyan,2
 label_h 102,15,hud_sub,amber,2
 mov edi,line
 mov rax,[elf_bytes]
 mov esi,hud_elf
 call metric
 append_h hud_max
 show_h 37,snow
 bar_h 14,50,292,4,rule
 imul ecx,[elf_bytes],292
 shr ecx,16
 cmp ecx,292
 jbe .budget
 mov ecx,292
.budget:
 bar_h 14,50,ecx,4,cyan
 mov edi,line
 mov rax,[sass_bytes]
 mov esi,hud_sass
 call metric
 append_h hud_jit
 mov rax,[jit_ms]
 call hud_time
 append_h hud_ms
 show_h 62,snow
 mov edi,line
 mov rax,[cubin_bytes]
 mov esi,hud_cubin
 call metric
 append_h hud_ram
 show_h 76,steel
 bar_h 14,90,292,24,ink(0x225d60)
 bar_h 15,91,290,22,ink(0x0b2028)
 label_h 23,95,hud_badge,lime,2
 mov edi,line
 append_h hud_dit
 mov rax,[dit_ms]
 call hud_time
 append_h hud_tae
 mov rax,[tae_ms]
 call hud_time
 append_h hud_ms
 show_h 122,snow
 mov edi,line
 mov rax,[hud_row]
 cvtss2si eax,[rax+24]
 inc eax
 mov esi,hud_act
 call metric
 append_h hud_morph
 movsd xmm0,[morph]
 mulsd xmm0,[hud_hundred]
 cvtsd2si eax,xmm0
 call hud_fixed2
 mov eax,[hud_index]
 mov esi,hud_num
 call metric
 show_h 137,amber
 call hud_code
 call hud_sound
 jmp hud_torus

section .rodata
; Bits 11:0 exclude the predicate. Keep operand forms distinct.
%macro op_h 2
 dw %1
%%start: db %2,0
 times 10-($-%%start) db 0
%endmacro
hud_ops:
 op_h 0x23c,"HMMA"
 op_h 0x47f,"OMMA.SF"
 op_h 0x47a,"QMMA.SF"
 op_h 0xfae,"LDGSTS"
 op_h 0x83b,"LDSM"
 op_h 0x223,"FFMA"
 op_h 0x823,"FFMA"
 op_h 0x221,"FADD"
 op_h 0x421,"FADD"
 op_h 0x821,"FADD"
 op_h 0x220,"FMUL"
 op_h 0x820,"FMUL"
 op_h 0x224,"IMAD"
 op_h 0x824,"IMAD"
 op_h 0x825,"IMAD"
 op_h 0x227,"IMAD"
 op_h 0x827,"IMAD"
 op_h 0x210,"IADD3"
 op_h 0x810,"IADD3"
 op_h 0x212,"LOP3"
 op_h 0x812,"LOP3"
 op_h 0x981,"LDG"
 op_h 0x986,"STG"
 op_h 0x984,"LDS"
 op_h 0x388,"STS"
 op_h 0xf89,"SHFL"
 op_h 0x308,"MUFU"
 op_h 0x947,"BRA"
 op_h 0xb1d,"BAR"
 op_h 0x94d,"EXIT"
 op_h 0x202,"MOV"
 op_h 0x802,"MOV"
 op_h 0x207,"SEL"
 op_h 0x807,"SEL"
 op_h 0x310,"F2F"
 op_h 0x918,"NOP"
 op_h 0x7ac,"LDCU"
 op_h 0x919,"S2R"
 op_h 0xb82,"LDC"
 op_h 0x848,"VIMNMX"
 op_h 0x819,"SHF"
 op_h 0x306,"I2F"
 op_h 0x305,"F2I"
 op_h 0x20c,"ISETP"
 op_h 0x80c,"ISETP"
 op_h 0xc0c,"ISETP"
 op_h 0xc35,"IADD"
 op_h 0x9af,"LDGDEPBAR"
 op_h 0x805,"CS2R"
 op_h 0x91a,"DEPBAR"
 op_h 0x23e,"F2FP"
 op_h 0x230,"HADD2"
 op_h 0x209,"FMNMX"
 op_h 0x20b,"FSETP"
 op_h 0x81c,"PLOP3"
 op_h 0x245,"I2FP"
 op_h 0x228,"DMUL"
 op_h 0x229,"DADD"
 op_h 0x22b,"DFMA"
 op_h 0x311,"F2I"
 op_h 0x312,"I2F"
 op_h 0x313,"FRND"
 op_h 0x240,"HMNMX2"
 op_h 0x243,"F2IP"
 dw -1
section .text
hud_code:
 label_h 14,163,hud_live,cyan,2
 ; Begin near the first tensor tile. Advance three scanlines per frame.
 imul eax,[hud_index],3
 xor edx,edx
 mov ecx,13
 div ecx
 imul r13d,edx,-1280
 add r13d,xy(14,195)
 add eax,472
 shl eax,4
 xor edx,edx
 div dword [sass_bytes]
 mov r12d,edx
 mov edi,line
 mov al,'+'
 stosb
 mov eax,r12d
 shl rax,44
 mov ecx,5
 call hud_hex
 mov byte [rdi],0
 label_h 272,167,line,steel
 mov r14d,15
.row:
 mov r15,[sass_ptr]
 add r15,r12
 mov edi,line
 mov eax,r12d
 shl rax,48
 mov ecx,4
 call hud_hex
 mov byte [rdi],0
 mov edi,r13d
 mov esi,line
 mov edx,steel
 call hud_text
 movzx eax,word [r15]
 and eax,4095
 mov esi,hud_ops
.find:
 cmp ax,[rsi]
 je .found
 cmp word [rsi],-1
 je .unknown
 add esi,12
 jmp .find
.unknown:
 mov edi,line
 mov word [rdi],'OP'
 add edi,2
 shl rax,52
 mov ecx,3
 call hud_hex
 mov byte [rdi],0
 mov esi,line-2
.found:
 mov edx,snow
 cmp esi,hud_ops+24
 ja .load
 mov edx,amber
 jmp .name
.load:
 cmp esi,hud_ops+48
 ja .name
 mov edx,lime
.name:
 add esi,2
 lea edi,[r13+5*6*4]
 call hud_text
 mov edi,line
 mov rax,[r15+8]
 mov ecx,16
 call hud_hex
 mov al,' '
 stosb
 mov rax,[r15]
 mov ecx,16
 call hud_hex
 mov byte [rdi],0
 lea edi,[r13+15*6*4]
 mov esi,line
 mov edx,ink(0x82b9cd)
 call hud_text
 add r12d,16
 cmp r12d,[sass_bytes]
 jb .next
 xor r12d,r12d
.next:
 add r13d,13*1280
 dec r14d
 jnz .row
 ret

section .bss
hud_peak: resd 4
section .text
hud_sound:
 mov esi,hud_synth
 cmp qword [arg_music],0
 je .title
 mov esi,hud_mod
.title:
 label_h 14,406,esi,amber,2
 xor r12d,r12d
 mov r13d,xy(14,428)
 mov r14,[hud_row]
.vu:
 mov edi,r13d
 lea esi,[hud_ch+r12*4]
 mov edx,snow
 mov ebx,4
 call hud_text
 lea edi,[r13+32*4]
 mov ecx,258
 mov edx,6
 mov eax,rule
 call hud_rect
 movss xmm0,[r14+r12*4]
 mulss xmm0,[hud_meter]
 cvtss2si ecx,xmm0
 mov eax,[hud_colors+r12*4]
 lea edi,[r13+32*4]
 mov edx,6
 call hud_rect
 mov eax,[hud_peak+r12*4]
 sub eax,4
 cmp eax,ecx
 cmovl eax,ecx
 mov [hud_peak+r12*4],eax
 lea edi,[r13+rax*4+32*4]
 mov ecx,2
 mov edx,6
 mov eax,snow
 call hud_rect
 add r13d,14*1280
 inc r12d
 cmp r12d,4
 jb .vu
 bar_h 14,486,292,46,rule
 bar_h 15,487,290,44,ink(0x0a1623)
 bar_h 15,509,290,1,rule
 imul eax,[hud_audio],44100
 shr eax,4
 mov rsi,[synth_pcm_ptr]
 lea rsi,[rsi+rax*4]
 mov edi,xy(16,509)
 xor ebx,ebx
.wave:
 movsx eax,word [rsi]
 movsx edx,word [rsi+2]
 add eax,edx
 imul eax,-21
 sar eax,16
 cdqe
 imul rax,1280
 mov edx,1280
 cmp ebx,eax
 jle .trace
 neg rdx
.trace:
 mov dword [rdi+rbx],cyan
 cmp ebx,eax
 je .sample
 add rbx,rdx
 jmp .trace
.sample:
 add rsi,32
 add edi,4
 cmp edi,xy(304,509)
 jb .wave
 ret

section .rodata
tor_start: dd 0.62,0.27,0.0
tor_rates: dd 0.051,0.033,0.026
tor_u: dd 0.34906585
tor_v: dd 0.62831853
tor_r: dd 0.36
tor_d: dd 4.5
tor_f: dd 210.0
tor_pulse: dd 16.0
tor_depth: dd 5.0
tor_shades:
%assign i 0
%rep 16
 dd ink(0x073374+i*0x000d09)
%assign i i+1
%endrep
section .bss
tor_rot: resd 6
tor_points: resd 19*11*3
section .text
%macro tor_rotate 3
 movss xmm4,%1
 mulss xmm4,[tor_rot+8*%3]
 movss xmm5,%2
 mulss xmm5,[tor_rot+8*%3+4]
 subss xmm4,xmm5
 mulss %2,[tor_rot+8*%3]
 mulss %1,[tor_rot+8*%3+4]
 addss %2,%1
 movss %1,xmm4
%endmacro
hud_torus:
 xor ecx,ecx
.angles:
 fild dword [hud_index]
 fmul dword [tor_rates+rcx*4]
 fadd dword [tor_start+rcx*4]
 fsincos
 fstp dword [tor_rot+rcx*8]
 fstp dword [tor_rot+rcx*8+4]
 inc ecx
 cmp ecx,3
 jb .angles
 mov rax,[hud_row]
 movss xmm7,[rax+16]
 mulss xmm7,[tor_pulse]
 addss xmm7,[tor_f]
 mov edi,tor_points
 xor ecx,ecx
.ring:
 mov [rsp-4],ecx
 fild dword [rsp-4]
 fmul dword [tor_u]
 fsincos
 fstp dword [rsp-8]
 fstp dword [rsp-12]
 xor edx,edx
.tube:
 mov [rsp-4],edx
 fild dword [rsp-4]
 fmul dword [tor_v]
 fsincos
 fmul dword [tor_r]
 fld1
 faddp
 fstp dword [rsp-4]
 fmul dword [tor_r]
 fstp dword [rsp-16]
 movss xmm0,[rsp-4]
 movss xmm1,xmm0
 mulss xmm0,[rsp-8]
 mulss xmm1,[rsp-12]
 movss xmm2,[rsp-16]
 tor_rotate xmm1,xmm2,0
 tor_rotate xmm2,xmm0,1
 tor_rotate xmm0,xmm1,2
 movss xmm3,[tor_d]
 subss xmm3,xmm2
 movss xmm4,xmm7
 divss xmm4,xmm3
 mulss xmm0,xmm4
 mulss xmm1,xmm4
 cvtss2si eax,xmm0
 add eax,160
 stosd
 cvtss2si eax,xmm1
 add eax,628
 stosd
 mulss xmm2,[tor_depth]
 cvtss2si eax,xmm2
 add eax,8
 stosd
 inc edx
 cmp edx,11
 jb .tube
 inc ecx
 cmp ecx,19
 jb .ring
 ; Duplicated seams make both neighbours constant displacements.
 mov r12d,tor_points
 mov r13d,18
.outer:
 mov r14d,10
.inner:
 lea rsi,[r12+12]
 call tor_edge
 lea rsi,[r12+132]
 call tor_edge
 add r12d,12
 dec r14d
 jnz .inner
 add r12d,12
 dec r13d
 jnz .outer
 ret

; Symmetric Bresenham, signed dy. Clip before computing the address.
tor_edge:
 mov eax,[r12+8]
 add eax,[rsi+8]
 shr eax,1
 mov r15d,[tor_shades+rax*4]
 mov edi,[r12]
 mov ebp,[r12+4]
 mov r8d,[rsi]
 mov r9d,[rsi+4]
 mov r10d,1
 mov r11d,1
 mov ebx,r8d
 sub ebx,edi
 jns .dx
 neg ebx
 neg r10d
.dx:
 mov ecx,ebp
 sub ecx,r9d
 jle .dy
 neg ecx
 neg r11d
.dy:
 lea edx,[rbx+rcx]
.plot:
 lea eax,[rdi-10]
 cmp eax,300
 jae .advance
 lea eax,[rbp-546]
 cmp eax,164
 jae .advance
 imul eax,ebp,320
 add eax,edi
 cmp byte [panel+rax*4],r15b
 jae .advance
 mov [panel+rax*4],r15d
.advance:
 cmp edi,r8d
 jne .step
 cmp ebp,r9d
 je .end
.step:
 lea eax,[rdx*2]
 cmp eax,ecx
 jl .vertical
 add edx,ecx
 add edi,r10d
.vertical:
 cmp eax,ebx
 jg .plot
 add edx,ebx
 add ebp,r11d
 jmp .plot
.end:
 ret

