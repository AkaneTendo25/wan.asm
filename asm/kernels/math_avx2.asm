default rel
section .rodata
upper: dq 88.0
lower: dq -88.0
log2e: dq 1.4426950408889634
ln2: dq 0.6931471805599453
one: dq 1.0
two: dq 2.0
half: dq 0.5
gel_a: dq 0.044715
gel_b: dq 0.7978845608028654
three: dq 3.0
base: dq 10000.0
poly: dq 1e+0,1e+0,5e-1,1.6666666666666666e-1,4.1666666666666664e-2,8.333333333333333e-3,1.388888888888889e-3,1.984126984126984e-4,2.48015873015873e-5,2.7557319223985893e-6,2.755731922398589e-7,2.505210838544172e-8,2.08767569878681e-9,1.6059043836821613e-10
section .text
; Four lanes, double reduction and Horner evaluation for FP32 rounding.
exp4:
 vbroadcastsd ymm1,[upper]
 vminpd ymm0,ymm0,ymm1
 vbroadcastsd ymm1,[lower]
 vmaxpd ymm0,ymm0,ymm1
 vbroadcastsd ymm1,[log2e]
 vmulpd ymm1,ymm1,ymm0
 vroundpd ymm1,ymm1,0
 vbroadcastsd ymm2,[ln2]
 vfnmadd231pd ymm0,ymm1,ymm2
 vcvtpd2dq xmm1,ymm1
 vpmovsxdq ymm1,xmm1
 mov eax,1023
 vmovd xmm2,eax
 vpbroadcastq ymm2,xmm2
 vpaddq ymm1,ymm1,ymm2
 vpsllq ymm1,ymm1,52
 vbroadcastsd ymm2,[poly+104]
%assign i 12
%rep 13
 vbroadcastsd ymm3,[poly+i*8]
 vfmadd213pd ymm2,ymm0,ymm3
%assign i i-1
%endrep
 vmulpd ymm0,ymm2,ymm1
 ret

section .bss
act_ptr: resq 1
act_count: resd 1
act_op: resd 1
act_jobs: resd 1
act_active: resd 1

section .text
global activation
; activation(float *x, count, op) 0 exp,1 tanh,2 silu,3 gelu,4 clamp
activation:
 cmp dword [workers],0
 je activation_serial
 cmp esi,8192
 jb activation_serial
 mov [act_ptr],rdi
 mov [act_count],esi
 mov [act_op],edx
 mov eax,esi
 add eax,16383
 shr eax,14
 mov [act_jobs],eax
 mov dword [act_active],1
 sub rsp,8
 call run_jobs
 add rsp,8
 mov dword [act_active],0
 ret

act_worker:
 sub rsp,8
.next:
 mov eax,1
 lock xadd [ticket],eax
 cmp eax,[act_jobs]
 jae .done
 mov ecx,eax
 shl rcx,14
 mov esi,[act_count]
 sub esi,ecx
 cmp esi,16384
 jbe .len_ok
 mov esi,16384
.len_ok:
 mov rdi,[act_ptr]
 lea rdi,[rdi+rcx*4]
 mov edx,[act_op]
 call activation_serial
 jmp .next
.done:
 add rsp,8
 ret

activation_serial:
 sub rsp,24
.loop:
 test esi,esi
 jz .end
 cmp esi,4
 jb .tail
 vcvtps2pd ymm0,[rdi]
 jmp .eval
.tail:
 vxorps xmm0,xmm0,xmm0
 vmovss xmm0,[rdi]
 vcvtps2pd ymm0,xmm0
.eval:
 vmovapd ymm4,ymm0
 test edx,edx
 jz .exp
 cmp edx,2
 je .neg
 cmp edx,4
 jne .gel
 vbroadcastsd ymm5,[three]
 vdivpd ymm0,ymm0,ymm5
.gel:
 cmp edx,3
 jne .double
 vmulpd ymm1,ymm0,ymm0
 vbroadcastsd ymm2,[gel_a]
 vbroadcastsd ymm3,[one]
 vfmadd213pd ymm1,ymm2,ymm3
 vmulpd ymm0,ymm0,ymm1
 vbroadcastsd ymm1,[gel_b]
 vmulpd ymm0,ymm0,ymm1
.double:
 vaddpd ymm0,ymm0,ymm0
.neg:
 vxorpd ymm1,ymm1,ymm1
 vsubpd ymm0,ymm1,ymm0
.exp:
 call exp4
 test edx,edx
 jz .store
 vbroadcastsd ymm1,[one]
 vaddpd ymm0,ymm0,ymm1
 cmp edx,2
 jae .product
 vbroadcastsd ymm2,[two]
 vdivpd ymm0,ymm2,ymm0
 vsubpd ymm0,ymm0,ymm1
 jmp .store
.product:
 cmp edx,4
 jne .mul
 vbroadcastsd ymm2,[two]
 vdivpd ymm0,ymm2,ymm0
 vsubpd ymm0,ymm0,ymm1
 vmulpd ymm0,ymm0,ymm5
 jmp .store
.mul:
 vdivpd ymm0,ymm4,ymm0
.store:
 vcvtpd2ps xmm0,ymm0
 cmp esi,4
 jb .single
 vmovups [rdi],xmm0
 add rdi,16
 sub esi,4
 jmp .loop
.single:
 vmovss [rdi],xmm0
 add rdi,4
 dec esi
 jmp .loop
.end:
 add rsp,24
 vzeroupper
 ret

; angle(position, index, half width) via x87, outputs cos,sin on stack
%macro angle 3
 mov [rsp-4],%1
 mov [rsp-8],%2
 mov [rsp-12],%3
 fild dword [rsp-8]
 fchs
 fidiv dword [rsp-12]
 fld qword [base]
 fyl2x
 fld st0
 frndint
 fxch
 fsub st0,st1
 f2xm1
 fld1
 faddp
 fscale
 fstp st1
%ifidn %1,esi
 fmul dword [rsp-4]
%else
 fimul dword [rsp-4]
%endif
 fsincos
%endmacro
global sinusoidal
sinusoidal:
 vcvtsi2ss xmm0,xmm0,esi
 vmovd esi,xmm0
sinusoidal_float:
 xor ecx,ecx
.loop:
 angle esi,ecx,edx
 fstp dword [rdi]
 fstp dword [rdi+rdx*4]
 add rdi,4
 inc ecx
 cmp ecx,edx
 jb .loop
 ret
