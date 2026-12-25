default rel
section .rodata
ycoef: dq 0.299,0.587,0.114
ucoef: dq -0.168736,-0.331264,0.5
vcoef: dq 0.5,-0.418688,-0.081312
rgbscale: dq 255.0
chscale: dq 63.75
center: dq 128.0
prefix: db "YUV4MPEG2 W"
suffix: db " F16:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL",10
headerlen equ $-suffix
marker: db "FRAME",10
section .text
%macro component 4
 vmulsd xmm6,%1,[%4]
 vfmadd231sd xmm6,%2,[%4+8]
 vfmadd231sd xmm6,%3,[%4+16]
%ifidn %4,ycoef
 vmulsd xmm6,xmm6,[rgbscale]
%else
 vmulsd xmm6,xmm6,[chscale]
 vaddsd xmm6,xmm6,[center]
%endif
 vcvtsd2si eax,xmm6
 xor r11d,r11d
 test eax,eax
 cmovs eax,r11d
 mov r11d,255
 cmp eax,r11d
 cmovg eax,r11d
%endmacro

global yuv
; one planar RGB frame, byte output, width, height
yuv:
 test edx,edx
 jle .bad
 test ecx,ecx
 jle .bad
 test dl,1
 jnz .bad
 test cl,1
 jnz .bad
 imul ecx,edx
 jo .bad
 lea r8,[rsi+rcx]
 xor r9d,r9d
.row:
 mov r10d,edx
.col:
 vxorpd xmm3,xmm3,xmm3
 vxorpd xmm4,xmm4,xmm4
 vxorpd xmm5,xmm5,xmm5
%rep 2
%rep 2
 lea rax,[rdi+r9*4]
 vcvtss2sd xmm0,xmm0,[rax]
 vcvtss2sd xmm1,xmm1,[rax+rcx*4]
 vcvtss2sd xmm2,xmm2,[rax+rcx*8]
 vaddsd xmm3,xmm3,xmm0
 vaddsd xmm4,xmm4,xmm1
 vaddsd xmm5,xmm5,xmm2
 component xmm0,xmm1,xmm2,ycoef
 mov [rsi+r9],al
 inc r9d
%endrep
 lea r9d,[r9+rdx-2]
%endrep
 sub r9d,edx
 sub r9d,edx
 add r9d,2
 component xmm3,xmm4,xmm5,ucoef
 mov [r8],al
 component xmm3,xmm4,xmm5,vcoef
 mov r11d,ecx
 shr r11d,2
 mov [r8+r11],al
 inc r8
 sub r10d,2
 jnz .col
 add r9d,edx
 cmp r9d,ecx
 jb .row
 xor eax,eax
 vzeroupper
 ret
.bad:
 mov eax,-1
 vzeroupper
 ret

global video
video:
 mov edx,64
 mov ecx,64
 mov r8d,9
global video_rect
video_rect:
 save
 mov r12,rdi
 mov r13,rsi
 mov r14d,edx
 mov r15d,ecx
 mov ebx,r8d
 imul edx,ecx
 jo fatal
 lea rbp,[rdx+rdx*2]
 shr rbp,1
 mov rsi,rbp
 add rsi,128
 call allocate
 mov [rsp],rax
 lea rdi,[rax+64]
 lea rsi,[suffix]
 mov ecx,headerlen
 rep movsb
 lea rdi,[rax+64]
 mov eax,r15d
 call decimal
 sub rdi,2
 mov word [rdi],' H'
 mov eax,r14d
 call decimal
 sub rdi,suffix-prefix
 mov rsi,rdi
 lea rax,[prefix]
 mov ecx,suffix-prefix
.copy:
 mov dl,[rax]
 mov [rdi],dl
 inc rdi
 inc rax
 loop .copy
 mov rdx,[rsp]
 add rdx,64+headerlen
 sub rdx,rsi
 mov rdi,r12
 call write_all
.frame:
 mov rdi,r13
 mov rsi,[rsp]
 mov edx,r14d
 mov ecx,r15d
 call yuv
 test eax,eax
 jnz fatal
 mov rdi,r12
 lea rsi,[marker]
 mov edx,6
 call write_all
 mov rsi,[rsp]
 mov rdx,rbp
 call write_all
 lea r13,[r13+rbp*8]
 dec ebx
 jnz .frame
 mov rdi,[rsp]
 lea rsi,[rbp+128]
%ifdef WIN64
 call deallocate
%else
 sys 11
%endif
 restore

decimal:
 mov ecx,10
.loop:
 xor edx,edx
 div ecx
 add dl,48
 dec rdi
 mov [rdi],dl
 test eax,eax
 jnz .loop
 ret
