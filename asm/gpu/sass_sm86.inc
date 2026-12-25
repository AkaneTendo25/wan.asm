; Ampere sm_86 (128-bit SASS) macro assembler for NASM.
; Operands are register numbers: R0..R254, RZ=255.
; Predicates: P0..P6=0..6, PT=7, !P0..!P6=8..14, !PT=15.
; Control word lives in bits 41..61 of the upper 64-bit instruction word (hi):
;   s = stall cycles (0..15), y = no-yield (1 = !Y, 0 = Y),
;   w = write scoreboard barrier (0..5, 7 = none),
;   r = read scoreboard barrier (0..5, 7 = none),
;   m = wait barrier bitmask (bit i waits on SB_i, 0..63),
;   u = register reuse bitmask (bit 0..2 = srcA/B/C .reuse).

%define ZR 255
%define PT 7
%define NPT 15
%define P0 0
%define P1 1
%define P2 2
%define P3 3
%define P4 4
%define P5 5
%define P6 6
%define NP0 8
%define NP1 9
%define NP2 10
%define NP3 11
%define NP4 12
%define NP5 13
%define NP6 14

; Special registers (S2R)
%define SR_LANEID  0x00
%define SR_TID_X   0x21
%define SR_TID_Y   0x22
%define SR_TID_Z   0x23
%define SR_CTAID_X 0x25
%define SR_CTAID_Y 0x26
%define SR_CTAID_Z 0x27

; Parameter constant bank base on sm_86 (c[0x0][0x160..])
%define PARAM_BASE 0x160

; Control word builder (for upper 64-bit word hi)
%define ctrl(s,y,w,r,m,u) ((((s)&15)<<41)|(((y)&1)<<45)|(((w)&7)<<46)|(((r)&7)<<49)|(((m)&63)<<52)|(((u)&15)<<58))
%define ctl_alu    ctrl(6,1,7,7,0,0)
%define ctl_fast   ctrl(1,1,7,7,0,0)
%define ctl_slow   ctrl(2,1,0,7,0,0)
%define ctl_store  ctrl(4,1,7,0,0,0)
%define ctl_flow   ctrl(5,1,7,7,0,0)
%define ctl_nop    ctrl(0,0,7,7,0,0)
%define ctl_bar    ctrl(6,1,7,7,0,0)

; Operand bit helpers for lower 64-bit word (lo)
%define p_fld(p)   (((p)&15)<<12)
%define d_fld(d)   (((d)&255)<<16)
%define a_fld(a)   (((a)&255)<<24)
%define b_fld(b)   (((b)&255)<<32)
%define imm32(v)   (((v)&0xffffffff)<<32)
%define cbank(b,o) (((((o)>>2)&0x3fff)<<40)|(((b)&31)<<54))
%define soff24(o)  (((o)&0xffffff)<<40)

%macro SASS_BEGIN 0
 %assign pc_cur 0
 %assign sb_pending 0
%endmacro

; Core 128-bit instruction emitter.
; Usage: emit86 lo, hi [, control_word [, pred]]
; When auto-scheduling (default), scoreboard SB0 written by a slow instruction
; is automatically waited on by the next instruction unless control_word sets
; an explicit wait mask or barrier.
%macro emit86 2-4 ctl_alu,PT
 %ifdef schedule86
  emit86_raw %1, %2, schedule86, predicate86
  %exitmacro
 %endif
 %assign %%ctl (%3)
 %if ((%%ctl >> 52) & 63) == 0 && sb_pending
  %assign %%ctl (%%ctl | (1<<52))
  %assign sb_pending 0
 %endif
 %if (((%%ctl >> 46) & 7) == 0) || (((%%ctl >> 49) & 7) == 0)
  %assign sb_pending 1
 %endif
 dq ((%1) | p_fld(%4)), ((%2) | %%ctl)
 %assign pc_cur pc_cur+16
%endmacro

; Raw 128-bit emitter (no automatic SB0 wait injection, for manual pipelining).
%macro emit86_raw 3-4 PT
 dq ((%1) | p_fld(%4)), ((%2) | (%3))
 %assign pc_cur pc_cur+16
%endmacro

%macro snop86 0-1 ctl_nop
 emit86_raw 0x0000000000000918, 0x0000000000000000, %1, PT
%endmacro

%macro mark86 1
 %assign %1 pc_cur
%endmacro

; Kernel epilogue: trailing self-branch + NOP padding to 128-byte boundary
; (Ampere instruction prefetch guard matching ptxas output).
%macro SASS_END 0
 emit86_raw 0xfffffff000000947, 0x000000000383ffff, ctl_nop, PT
 %rep ((128 - (pc_cur % 128)) % 128) / 16
  snop86
 %endrep
 %if (pc_cur % 128) == 0
  ; ensure at least one cache-line pad if already aligned after BRA
 %endif
%endmacro

; Control flow
%define quit86 emit86 0x000000000000094d, 0x0000000003800000, ctl_flow
%macro quit86_p 1
 emit86 0x000000000000094d, 0x0000000003800000, ctl_flow, %1
%endmacro

; Relative branch: target_pc - (pc_cur + 16), 48-bit signed offset in lo[32..63], hi[0..15]
%macro bra86 1-2 PT
 %assign %%rel ((%1) - (pc_cur + 16))
 emit86 (0x0000000000000947 | ((%%rel & 0xffffffff) << 32)), (0x0000000003800000 | ((%%rel >> 32) & 0x3ffff)), ctl_flow, %2
%endmacro

; Special registers & moves
%define uldc_ur4       emit86 0x0000460000040ab9, 0x0000000000000a00, ctrl(2,1,7,7,0,0)
%define s2r(d,sr)      emit86 (0x0919|d_fld(d)), (((sr)&255)<<8), ctl_slow
%define movc(d,o)      emit86 (0x0a02|d_fld(d)|cbank(0,o)), 0x0000000000000f00
%define movr(d,b)      emit86 (0x0202|d_fld(d)|b_fld(b)), 0x0000000000000f00
%define movi(d,v)      emit86 (0x0424|d_fld(d)|a_fld(ZR)|imm32(v)), 0x00000000078e00ff
%define fli(d,v)       movi(d,__float32__(v))
%define arg_lo(d,i)    movc(d, PARAM_BASE + 8*(i))
%define arg_hi(d,i)    movc(d, PARAM_BASE + 8*(i) + 4)

; Integer arithmetic & address calculation
; IMAD Rd, Ra, Rb, Rc (32-bit multiply-add)
%define imad(d,a,b,c)       emit86 (0x0224|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000078e0200|((c)&255))
%define imad_i(d,a,imm,c)   emit86 (0x0824|d_fld(d)|a_fld(a)|imm32(imm)), (0x00000000078e0000|((c)&255))
%define imad_shl(d,a,mul,c) imad_i(d,a,mul,c)
; IADD3 Rd, Ra, Rb, Rc (3-input 32-bit add)
%define iadd3(d,a,b,c)      emit86 (0x0210|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000007ffe000|((c)&255))
%define iadd3_i(d,a,imm,c)  emit86 (0x0810|d_fld(d)|a_fld(a)|imm32(imm)), (0x0000000007ffe000|((c)&255))
%define iadd3_c(d,a,o,c)    emit86 (0x0a10|d_fld(d)|a_fld(a)|cbank(0,o)), (0x0000000007ffe000|((c)&255))
; IADD3 with carry-out predicate P_out (for 64-bit pointer addition)
%define iadd3_cc(d,po,a,b,c)     emit86 (0x0210|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000007f0e000|(((po)&7)<<17)|((c)&255))
%define iadd3_x(d,a,b,c,pi)      emit86 (0x0210|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000007fe400|(((pi)&7)<<23)|((c)&255))
%define iadd3_c_cc(d,po,a,o,c)   emit86 (0x0a10|d_fld(d)|a_fld(a)|cbank(0,o)), (0x0000000007f0e000|(((po)&7)<<17)|((c)&255))
; LEA Rd, P_carry, Ra, c[0][off], sh  and  LEA.HI.X Rd, Ra, c[0][off], RZ, sh, P_carry
%define lea_c(d,po,a,o,sh)       emit86 (0x0a11|d_fld(d)|a_fld(a)|cbank(0,o)), (0x00000000078000ff|(((sh)&31)<<11)|(((po)&7)<<17))
%define lea_hi_c(d,a,o,sh,pi)    emit86 (0x0a11|d_fld(d)|a_fld(a)|cbank(0,o)), (0x00000000000f04ff|(((sh)&31)<<11)|(((pi)&7)<<23))
%define lea_r(d,po,a,b,sh)       emit86 (0x0211|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000078000ff|(((sh)&31)<<11)|(((po)&7)<<17))
%define lea_hi_r(d,a,b,sh,pi)    emit86 (0x0211|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000000f04ff|(((sh)&31)<<11)|(((pi)&7)<<23))
; 64-bit pointer offset: ptr_pair = arg(idx) + (reg << sh) using carry predicate P6
%macro ptr_arg_shl 4
 lea_c(%1, P6, %3, PARAM_BASE + 8*(%2), %4)
 lea_hi_c((%1)+1, %3, PARAM_BASE + 8*(%2) + 4, %4, P6)
%endmacro

; Bitwise & shift (LOP3.LUT, SHF)
; LUT truth tables: A=0xF0, B=0xCC, C=0xAA. (A&B)=0xC0, (A|B)=0xFC, (A^B)=0x3C
%define lop3_r(d,a,b,c,lut)   emit86 (0x0212|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000078e0000|(((lut)&255)<<8)|((c)&255))
%define lop3_i(d,a,imm,c,lut) emit86 (0x0812|d_fld(d)|a_fld(a)|imm32(imm)), (0x00000000078e0000|(((lut)&255)<<8)|((c)&255))
%define and_i(d,a,imm)        lop3_i(d,a,imm,ZR,0xC0)
%define or_i(d,a,imm)         lop3_i(d,a,imm,ZR,0xFC)
%define xor_i(d,a,imm)        lop3_i(d,a,imm,ZR,0x3C)
%define xor_r(d,a,b)          lop3_r(d,a,b,ZR,0x3C)
%define shl_i(d,a,sh)         emit86 (0x0819|d_fld(d)|a_fld(a)|imm32(sh)), 0x00000000000006ff
%define shr_u_i(d,a,sh)       emit86 (0x0819|d_fld(d)|a_fld(ZR)|imm32(sh)), (0x0000000000011600|((a)&255))

; Integer comparisons: ISETP.<cmp>.U32.AND Pd, PT, Ra, imm/Rb, PT
; cmp: LT=1, EQ=2, LE=3, GT=4, NE=5, GE=6
%define isetp_u_i(pd,a,imm,cmp) emit86 (0x080c|a_fld(a)|imm32(imm)), (0x0000000003f00070|(((pd)&7)<<17)|(((cmp)&7)<<12))
%define isetp_u_r(pd,a,b,cmp)   emit86 (0x020c|a_fld(a)|b_fld(b)), (0x0000000003f00070|(((pd)&7)<<17)|(((cmp)&7)<<12))
%define isetp_s_r(pd,a,b,cmp)   emit86 (0x020c|a_fld(a)|b_fld(b)), (0x0000000003f00270|(((pd)&7)<<17)|(((cmp)&7)<<12))

; Global memory (64-bit address [Ra.64 + off24])
; Width field in hi[9..11]: U16=2(0x1500), 32=4(0x1900), 64=5(0x1b00), 128=6(0x1d00)
%define ldg_u16(d,a,o)  emit86 (0x0981|d_fld(d)|a_fld(a)|(4<<32)|soff24(o)), 0x000000000c1e1500, ctl_slow
%define ldg_32(d,a,o)   emit86 (0x0981|d_fld(d)|a_fld(a)|(4<<32)|soff24(o)), 0x000000000c1e1900, ctl_slow
%define ldg_64(d,a,o)   emit86 (0x0981|d_fld(d)|a_fld(a)|(4<<32)|soff24(o)), 0x000000000c1e1b00, ctl_slow
%define ldg_128(d,a,o)  emit86 (0x0981|d_fld(d)|a_fld(a)|(4<<32)|soff24(o)), 0x000000000c1e1d00, ctl_slow
%define stg_u16(a,s,o)  emit86 (0x0986|a_fld(a)|b_fld(s)|soff24(o)), 0x000000000c101504, ctl_store
%define stg_32(a,s,o)   emit86 (0x0986|a_fld(a)|b_fld(s)|soff24(o)), 0x000000000c101904, ctl_store
%define stg_64(a,s,o)   emit86 (0x0986|a_fld(a)|b_fld(s)|soff24(o)), 0x000000000c101b04, ctl_store
%define stg_128(a,s,o)  emit86 (0x0986|a_fld(a)|b_fld(s)|soff24(o)), 0x000000000c101d04, ctl_store

; Shared memory (LDS / STS)
%define sts_32(a,s,o)   emit86 (0x0388|a_fld(a)|b_fld(s)|soff24(o)), 0x0000000000000800, ctl_store
%define lds_32(d,a,o)   emit86 (0x0984|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000000800, ctl_slow

; Async copy Global -> Shared (Ampere LDGSTS.E.BYPASS.128) + barrier pipeline
; Guarded zero-fill form: [Rd_smem + soff], [Ra_gmem.64], P_zfill (0..6, PT=7, !P0=8..14)
%define ldgsts_128_z(d,a,soff,pz) emit86 (0x0fae|d_fld(d)|a_fld(a)|(((soff)&0xfffff)<<44)), (0x0000000008101c44|(((pz)&15)<<23)), ctl_store
%define ldgsts_128(d,a,soff)      ldgsts_128_z(d,a,soff,PT)
%define ldgdepbar                 emit86 0x00000000000009af, 0x0000000000000000, ctrl(1,1,0,7,0,0)
%macro depbar_le0 0
 emit86_raw 0x000080000000091a, 0x0000000000000000, ctrl(4,0,7,7,0,0), PT
 %assign sb_pending 0
%endmacro
%define bar_sync0                 emit86_raw 0x0000000000000b1d, 0x0000000000010000, ctl_bar, PT

; Warp matrix load from shared memory (LDSM.16.M88.{2,4} and .MT88.{2,4})
%define ldsm_x2(d,a,o)    emit86 (0x083b|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000000100, ctl_slow
%define ldsm_x4(d,a,o)    emit86 (0x083b|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000000200, ctl_slow
%define ldsm_t_x2(d,a,o)  emit86 (0x083b|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000004100, ctl_slow
%define ldsm_t_x4(d,a,o)  emit86 (0x083b|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000004200, ctl_slow

; Tensor Core MMA instructions (Ampere sm_86)
; HMMA.16816.F32 Rd, Ra, Rb, Rc (D[4] = A[4] * B[2] + C[4], FP16 inputs -> FP32 accum)
%define hmma_16816(d,a,b,c) emit86 (0x023c|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000000001800|((c)&255)), ctrl(15,0,7,7,0,0)
; IMMA.16832.S8.S8 Rd, Ra.ROW, Rb.COL, Rc (D[4] = A[4] * B[2] + C[4], S8 inputs -> S32 accum)
%define imma_16832(d,a,b,c) emit86 (0x0237|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000000405c00|((c)&255)), ctrl(15,0,7,7,0,0)

; FP32 & conversion & warp shuffle
%define ffma(d,a,b,c)  emit86 (0x0223|d_fld(d)|a_fld(a)|b_fld(b)), ((c)&255)
%define fmul(d,a,b)    emit86 (0x0220|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000000400000
%define fadd(d,a,b)    emit86 (0x0221|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000000000000
%define fmax(d,a,b)    emit86 (0x0209|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000007800000
%define fmin(d,a,b)    emit86 (0x0209|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000003800000
%define mufu_ex2(d,a)  emit86 (0x0308|d_fld(d)|b_fld(a)), 0x0000000000000800, ctl_slow
%define mufu_rcp(d,a)  emit86 (0x0308|d_fld(d)|b_fld(a)), 0x0000000000001000, ctl_slow
%define i2fp_s32(d,a)  emit86 (0x0245|d_fld(d)|b_fld(a)), 0x0000000000201400
%define f2fp_ab(d,a,b) emit86 (0x023e|d_fld(d)|a_fld(a)|b_fld(b)), 0x00000000000000ff
%define shfl_bfly(d,a,lane_xor) emit86 (0x0f89|d_fld(d)|a_fld(a)|(((lane_xor)&31)<<53)|(0x1f<<40)|(3<<58)), 0x00000000000e0000, ctl_slow
%define mufu_lg2(d,a)  emit86 (0x308|d_fld(d)|b_fld(a)), 0xc00, ctl_slow
%define fsub(d,a,b)    emit86 (0x221|d_fld(d)|a_fld(a)|b_fld(b)|(1<<63)), 0
%define fsetp_neu(p,a,b) emit86 (0x20b|a_fld(a)|b_fld(b)), (0x3f0d000|((p)<<17))

; Kernel declaration macro (compatible with pack_cubin_sm86.py)
; Usage: kernel86 name, argc, regs, shared_bytes, barriers
%macro kernel86 5
 align 128, db 0
 global %1
 %1:
 SASS_BEGIN
 uldc_ur4
%endmacro

; A scheduled instruction overrides the default control and predicate.
; Drain any automatic SB0 dependency before entering a scheduled region.
%macro issue86 3+
 %assign schedule86 %1
 %assign predicate86 %2
 %3
 %undef schedule86
 %undef predicate86
%endmacro

; Label-relative branches also accept forward references in flat binaries.
%macro jump86 1-2 PT
 dq 0x947 | p_fld(%2) | (((%1-$-16)&0xffffffff)<<32)
 dq 0x3800000 | (((%1-$-8)>>32)&0x3ffff) | ctl_flow
 %assign pc_cur pc_cur+16
%endmacro

%define GRID_X 0x0c
%define GRID_Y 0x10
%define sel86(d,a,b,p)      emit86 (0x207|d_fld(d)|a_fld(a)|b_fld(b)), ((p)<<23)
%define imad_wide_i(d,a,v,c) emit86 (0x825|d_fld(d)|a_fld(a)|imm32(v)), (0x78e0000|(c))
%define imad_hi_u(d,a,b,c)  emit86 (0x227|d_fld(d)|a_fld(a)|b_fld(b)), (0x78e0000|(c))
%define imad_sub(d,a,v,c)   emit86 (0x824|d_fld(d)|a_fld(a)|imm32(v)), (0x78e0a00|(c))
%define imin_u_i(d,a,v)     emit86 (0x817|d_fld(d)|a_fld(a)|imm32(v)), 0x3800000
%define i2f_u_rp(d,b)       emit86 (0x306|d_fld(d)|b_fld(b)), 0x209000, ctl_slow
%define f2i_u_trunc(d,b)    emit86 (0x305|d_fld(d)|b_fld(b)), 0x21f000, ctl_slow
%define iadd3_i_cc(d,p,a,v,c) emit86 (0x810|d_fld(d)|a_fld(a)|imm32(v)), (0x7f0e000|((p)<<17)|(c))
%define isetp_s_i(p,a,v,cmp) emit86 (0x80c|a_fld(a)|imm32(v)), (0x3f00270|((p)<<17)|((cmp)<<12))
%define isetp_u_c(p,a,o,cmp) emit86 (0xa0c|a_fld(a)|cbank(0,o)), (0x3f00070|((p)<<17)|((cmp)<<12))
; PLOP3.LUT Pd, PT, Pa, Pb, PT, 0xa8, 0 (Pa OR Pb)
%define por86(d,a,b)        emit86 0x81c, (0x701570|((d)<<17)|((a)<<23)|((b)<<13))
%define clear_pair(d)       emit86 (0x805|d_fld(d)), 0x1ff00
%define fmul_i(d,a,v)       emit86 (0x820|d_fld(d)|a_fld(a)|imm32(v)), 0x400000
%define fadd_i(d,a,v)       emit86 (0x421|d_fld(d)|a_fld(a)|imm32(v)), 0
%define ffma_i(d,a,v,c)     emit86 (0x823|d_fld(d)|a_fld(a)|imm32(v)), (c)
; ptxas lowers cvt.f32.f16 to HADD2.F32 with negative zero on Ampere.
%define half_float(d,b,h)   emit86 (0x230|d_fld(d)|a_fld(ZR)|b_fld(b)|((2+(h))<<60)), 0x4100
%define sts_64(a,b,o)       emit86 (0x388|a_fld(a)|b_fld(b)|soff24(o)), 0xa00, ctl_store
%define lds_128(d,a,o)      emit86 (0x984|d_fld(d)|a_fld(a)|soff24(o)), 0xc00, ctl_slow
%define warpsync86(b)       emit86 (0x348|b_fld(b)), 0x3800000, ctl_bar
%define depbar_le1          emit86_raw 0x80400000091a, 0, ctrl(4,0,7,7,0,0)
%define imma_raw(d,a,b,c,ctl) emit86_raw (0x237|d_fld(d)|a_fld(a)|b_fld(b)), (0x405c00|(c)), ctl
%define hmma_raw(d,a,b,c,ctl) emit86_raw (0x23c|d_fld(d)|a_fld(a)|b_fld(b)), (0x1800|(c)), ctl
%define ldsm_raw(d,a,o,t,ctl,p) emit86_raw (0x83b|d_fld(d)|a_fld(a)|soff24(o)), (0x200|((t)<<14)), ctl, p
%define ldgsts_raw(d,a,o,z,ctl,p) emit86_raw (0xfae|d_fld(d)|a_fld(a)|(((o)&0xfffff)<<44)), (0x8101c44|((z)<<23)), ctl, p
