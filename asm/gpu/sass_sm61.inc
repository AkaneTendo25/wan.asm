; GP104. Operands are register numbers, PT=7, !P0=8, RZ=255.
%define ZR 255
%define TID_X 33
%define TID_Y 34
%define TID_Z 35
%define CTA_X 37
%define CTA_Y 38
%define CTA_Z 39
%define LANEID 0
%define ctrl(s,y,w,r,m,u) ((s)|((y)<<4)|((w)<<5)|((r)<<8)|((m)<<11)|((u)<<17))
%define alu ctrl(6,1,7,7,0,0)
%define slow ctrl(4,1,0,7,0,0)
%define storectl ctrl(4,1,7,0,0,0)
%define flow ctrl(15,0,7,7,0,0)
%define abc(d,a,b,c) ((d)|((a)<<8)|((b)<<20)|((c)<<39))
%define ab(d,a,b) abc(d,a,b,0)
%macro SASS_BEGIN 0
 %assign count 0
 %assign pending 0
%endmacro
; Optional third argument is a predicate. Scoreboard 0 is consumed
; immediately by default. Explicit schedules use barriers 1..5.
%macro emit 1-3 alu,7
 %assign slot count % 3
 %xdefine word%[slot] ((%1) | ((%3)<<16))
 %assign ctl%[slot] (%2) | (pending<<11)
 %assign pending (((((%2)>>5)&7)=0) || ((((%2)>>8)&7)=0))
 %assign count count+1
 %if slot=2
  dq ctl0 | (ctl1<<21) | (ctl2<<42),word0,word1,word2
 %endif
%endmacro
%define snop emit 0x50b0000000000f00
%macro SASS_END 0
 %rep (3-count% 3)% 3
  snop
 %endrep
%endmacro
%macro mark 1
 SASS_END
 .L_%1:
%endmacro
%macro branch 2
 %assign _br_off ((count % 3) + 2) * 8
 emit 0xe24000000000000f | ((((.L_%1 - $ - _br_off) & 0xffffff)) << 20),flow,%2
%endmacro
%define quit emit 0xe30000000000000f,flow
%define sr(d,s) emit 0xf0c8000000000000|ab(d,0,s),slow
%define movr(d,b) emit 0x5c98078000000000|ab(d,0,b)
%define movc(d,o) emit 0x4c98078000000000|ab(d,0,(o)/4)
%define arg(d,i) movc(d,0x140+8*(i))
%define movi(d,v) emit 0x3898078000000000|ab(d,0,(v)&0x7ffff)|(((v)&0x80000)<<37)
%define li(d,v) emit 0x010000000000f000|ab(d,0,(v)&0xffffffff)
%define fl(d,v) li(d,__float32__(v))
%define sel(d,a,b,p) emit 0x5ca0000000000000|abc(d,a,b,p)
%define shl_i(d,a,b) emit 0x3848000000000000|ab(d,a,b)
%define shr_i(d,a,b) emit 0x3828000000000000|ab(d,a,b)
%define sar_i(d,a,b) emit 0x3829000000000000|ab(d,a,b)
%define lop(d,a,b,f) emit 0x5c40000000000000|ab(d,a,b)|((f)<<41)
%define mask(d,a,b) emit 0x3840000000000000|ab(d,a,(b)&0x7ffff)|(((b)&0x80000)<<37)
%define lop3(d,a,b,c,t) emit 0x5be7000000000000|abc(d,a,b,c)|((t)<<28)
%define addi(d,a,b) emit 0x1c00000000000000|ab(d,a,(b)&0xffffffff)
%define iadd(d,a,b) emit 0x5c10000000000000|ab(d,a,b)
%define isub(d,a,b) emit 0x5c10000000000000|ab(d,a,b)|(1<<48)
%define iadd3(d,a,b,c) emit 0x5cc0000000000000|abc(d,a,b,c)
%define xmad(d,a,b,c) emit 0x5b00000000000000|abc(d,a,b,c)
%define isc(d,a,b,s) emit 0x5c18000000000000|abc(d,a,b,s)
%define imnmx(d,a,b,p) emit 0x5c21000000000000|abc(d,a,b,p)
%define dp4(d,a,b,c) emit 0x53fa800000000000|abc(d,a,b,c)
%define ffma(d,a,b,c) emit 0x5980000000000000|abc(d,a,b,c)
%define fnma(d,a,b,c) emit 0x5981000000000000|abc(d,a,b,c)
%define fmul(d,a,b) emit 0x5c68000000000000|ab(d,a,b)
%define fadd(d,a,b) emit 0x5c58000000000000|ab(d,a,b)
%define fsub(d,a,b) emit 0x5c58200000000000|ab(d,a,b)
%define fmax(d,a,b) emit 0x5c60000000000000|abc(d,a,b,15)
%define fmin(d,a,b) emit 0x5c60000000000000|abc(d,a,b,7)
%define mufu(d,a,f) emit 0x5080000000000000|ab(d,a,f),slow
%macro exp2_f 2
 emit 0x5c90008000000000|ab(%1,255,%2),alu
 mufu(%1,%1,2)
%endmacro
%define ex2(d,a) exp2_f d,a
%define lg2(d,a) mufu(d,a,3)
%define rcp(d,a) mufu(d,a,4)
%define rsq(d,a) mufu(d,a,5)
%define i2f(d,b) emit 0x5cb8000000002a00|ab(d,0,b),slow
%define s8_to_f(d,b,s) emit 0x5cb8000000002200|ab(d,0,b)|((s)<<41),slow
%define f2i(d,b) emit 0x5cb0000000001a00|ab(d,0,b),slow
%define h2f(d,b) emit 0x5ca8000000000600|ab(d,0,b),slow
%define h2f_hi(d,b) emit 0x5ca8000000000600|ab(d,0,b)|(1<<41),slow
%define f2h(d,b) emit 0x5ca8000000000900|ab(d,0,b),slow
%define ldg(d,a,t,o) emit 0xeed0200000000000|ab(d,a,o)|((t)<<48),slow
%define stg(d,a,t,o) emit 0xeed8200000000000|ab(d,a,o)|((t)<<48),storectl
%define lds(d,a,t,o) emit 0xef48000000000000|ab(d,a,o)|((t)<<48),slow
%define sts(d,a,t,o) emit 0xef58000000000000|ab(d,a,o)|((t)<<48),storectl
%define shfl(d,a,i,m) emit 0xef17007c30000000|ab(d,a,i)|((m)<<30),slow
%define sync_cta emit 0xf0a81b8000000000,flow
%define iset(p,a,b,cmp) emit 0x5b61000000000007|abc((p)<<3,a,b,7)|((cmp)<<49),flow
%define uset(p,a,b,cmp) emit 0x5b60000000000007|abc((p)<<3,a,b,7)|((cmp)<<49),flow
%define fset(p,a,b,cmp) emit 0x5bb0000000000007|abc((p)<<3,a,b,7)|((cmp)<<48),flow
; Byte offset register plus a 64-bit kernel parameter, including carry.
%macro ptr 3
 emit 0x4c10800000000000|ab(%1,%3,80+2*(%2))
 emit 0x4c10080000000000|ab(%1+1,ZR,81+2*(%2))
%endmacro
%macro ptr64 4
 emit 0x4c10800000000000|ab(%1,%3,80+2*(%2))
 emit 0x4c10080000000000|ab(%1+1,%4,81+2*(%2))
%endmacro
%macro advance 2
 emit 0x1c10000000000000|ab(%1,%1,%2)
 emit 0x5c10080000000000|ab(%1+1,%1+1,ZR)
%endmacro
%macro adv_reg 2
 emit 0x5c10800000000000|ab(%1,%1,%2)
 emit 0x5c10080000000000|ab(%1+1,%1+1,ZR)
%endmacro
%macro adv_s32 3
 sar_i(%3,%2,31)
 emit 0x5c10800000000000|ab(%1,%1,%2)
 emit 0x5c10080000000000|ab(%1+1,%1+1,%3)
%endmacro
%macro add64 3
 emit 0x5c10800000000000|ab(%1,%2,%3)
 emit 0x5c10080000000000|ab(%1+1,%2+1,%3+1)
%endmacro
%macro sub64 3
 emit 0x5c10800000000000|ab(%1,%2,%3)|(1<<48)
 emit 0x5c10080000000000|ab(%1+1,%2+1,%3+1)|(1<<48)
%endmacro

; Branchless exact unsigned 32-bit divmod for 0 <= num < 2^24, 1 <= den < 2^24.
; q=%1, r=%2, num=%3, den=%4, t1=%5, t2=%6 (all distinct; clobbers P0).
%macro udivmod_u32 6
 i2f(%5,%3)
 i2f(%6,%4)
 rcp(%2,%6)
 fmul(%1,%5,%2)
 fnma(%5,%1,%6,%5)
 ffma(%1,%5,%2,%1)
 f2i(%1,%1)
 mad32 %5,%1,%4,ZR,%6,%2
 uset(0,%5,%3,4)
 addi(%1,%1,-1),alu,0
 isub(%5,%5,%4),alu,0
 isub(%2,%3,%5)
 uset(0,%2,%4,6)
 addi(%1,%1,1),alu,0
 isub(%2,%2,%4),alu,0
%endmacro

; Low 32 bits of a*b+c, using two scratch registers (distinct from
; each other and the inputs). Single XMAD suffices for 16-bit indices.
%macro mad32 6
 emit 0x5b20000000000000|abc(%5,%2,%3,ZR)
 emit 0x5b00000800000000|abc(%5,%2,%3,%5)
 xmad(%6,%2,%3,%4)
 isc(%1,%5,%6,16)
%endmacro

; FP32 quotient refined with fused residuals for normal-range operands.
; dst, numerator, denominator, reciprocal scratch, residual scratch
%macro quotient 5
 rcp(%4,%3)
 fmul(%1,%2,%4)
 %rep 2
 fnma(%5,%1,%3,%2)
 ffma(%1,%5,%4,%1)
 %endrep
%endmacro

; FP64 intermediates reproduce the CPU rounding of RoPE and GELU.
%define f2d(d,b) emit 0x5ca8000000000b00|ab(d,0,b),slow
%define d2f(d,b) emit 0x5ca8000000000e00|ab(d,0,b),slow
%define d2i(d,b) emit 0x5cb0000000001e00|ab(d,0,b),slow
%define i2d(d,b) emit 0x5cb8000000002b00|ab(d,0,b),slow
%define dmul(d,a,b) emit 0x5c80000000000000|ab(d,a,b),slow
%define dadd(d,a,b) emit 0x5c70000000000000|ab(d,a,b),slow
%define dfma(d,a,b,c) emit 0x5b70000000000000|abc(d,a,b,c),slow
%define dnma(d,a,b,c) emit 0x5b71000000000000|abc(d,a,b,c),slow
%macro constant64 2
 li(%1,__float64__(%2))
 li(%1+1,__float64__(%2)>>32)
%endmacro
