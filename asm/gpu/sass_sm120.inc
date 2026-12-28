; Blackwell sm_120 (128-bit SASS) macro assembler for NASM.
; Operands are register numbers: R0..R254, RZ=255; UR0..UR62, URZ=63.
; Predicates: P0..P6=0..6, PT=7, !P0..!P6=8..14, !PT=15.
; Control word lives in bits 41..61 of the upper 64-bit instruction word (hi):
;   s = stall cycles (0..15), y = no-yield (1 = !Y, 0 = Y),
;   w = write scoreboard barrier (0..5, 7 = none),
;   r = read scoreboard barrier (0..5, 7 = none),
;   m = wait barrier bitmask (bit i waits on SB_i, 0..63),
;   u = register reuse bitmask (bit 0..2 = srcA/B/C .reuse).

%define ZR 255
%define URZ 63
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

; Special registers (S2R / S2UR)
%define SR_LANEID  0x00
%define SR_TID_X   0x21
%define SR_TID_Y   0x22
%define SR_TID_Z   0x23
%define SR_CTAID_X 0x25
%define SR_CTAID_Y 0x26
%define SR_CTAID_Z 0x27

; Constant bank 0 layout on sm_120 (verified against ptxas-blackwell + RTX 5090)
%define DESC_BASE  0x358
%define GRID_X     0x370
%define GRID_Y     0x374
%define GRID_Z     0x378
%define PARAM_BASE 0x380

; Control word builder (for upper 64-bit word hi)
%define ctrl(s,y,w,r,m,u) ((((s)&15)<<41)|(((y)&1)<<45)|(((w)&7)<<46)|(((r)&7)<<49)|(((m)&63)<<52)|(((u)&15)<<58))
%define ctl_alu    ctrl(6,1,7,7,0,0)
%define ctl_fast   ctrl(1,1,7,7,0,0)
%define ctl_slow   ctrl(2,1,0,7,0,0)
%define ctl_store  ctrl(4,1,7,0,0,0)
%define ctl_flow   ctrl(5,1,7,7,0,0)
%define ctl_nop    ctrl(0,0,7,7,0,0)
%define ctl_bar    ctrl(6,1,7,7,0,0)
%define ctl_pred   ctrl(13,0,7,7,0,0)

; Operand bit helpers for lower 64-bit word (lo)
%define p_fld(p)    (((p)&15)<<12)
%define d_fld(d)    (((d)&255)<<16)
%define a_fld(a)    (((a)&255)<<24)
%define b_fld(b)    (((b)&255)<<32)
%define imm32(v)    (((v)&0xffffffff)<<32)
%define ldc_off(o)  ((((o)>>2)&0x3fff)<<40)
%define ldcu_off(o) ((((o)>>2)&0x3fff)<<39)
%define soff24(o)   (((o)&0xffffff)<<40)

%macro SASS_BEGIN 0
 %assign pc_cur 0
 %assign sb_pending 0
%endmacro

; Core 128-bit instruction emitter.
; Usage: emit120 lo, hi [, control_word [, pred]]
; Auto-waits on SB0 set by any prior slow/store instruction unless explicit wait mask is set.
%macro emit120 2-4 ctl_alu,PT
 %ifdef schedule120
  emit120_raw %1, %2, schedule120, predicate120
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
%macro emit120_raw 3-4 PT
 dq ((%1) | p_fld(%4)), ((%2) | (%3))
 %assign pc_cur pc_cur+16
%endmacro

%macro snop120 0-1 ctl_nop
 emit120_raw 0x0000000000000918, 0x0000000000000000, %1, PT
%endmacro

%macro mark120 1
 %assign %1 pc_cur
%endmacro

; Kernel epilogue: SM120 trailing self-branch + NOP padding to 128-byte boundary.
%macro SASS_END 0
 emit120_raw 0xfffffffc00fc0947, 0x000000000383ffff, ctl_nop, PT
 %rep ((128 - (pc_cur % 128)) % 128) / 16
  snop120
 %endrep
%endmacro

; Control flow
%define quit120 emit120 0x000000000000094d, 0x0000000003800000, ctl_flow
%macro quit120_p 1
 emit120 0x000000000000094d, 0x0000000003800000, ctl_flow, %1
%endmacro

; SM120 relative branch: rel = target - (pc_cur + 16), 16-byte aligned.
; lo[16..23] = (rel >> 2) & 0xff; lo[32..63] = ((rel >> 10) << 2) & 0xffffffff; hi[0..17] = (rel >> 40) & 0x3ffff.
%macro bra120 1-2 PT
 %assign %%rel ((%1) - (pc_cur + 16))
 emit120 (0x0000000000000947 | (((%%rel >> 2) & 0xff) << 16) | ((((%%rel >> 10) << 2) & 0xffffffff) << 32)), (0x0000000003800000 | ((%%rel >> 40) & 0x3ffff)), ctl_flow, %2
%endmacro

; Label-relative branch supporting forward references in flat binaries.
%macro jump120 1-2 PT
 %assign %%ctl ctl_flow
 %if sb_pending
  %assign %%ctl (%%ctl | (1<<52))
  %assign sb_pending 0
 %endif
 dq (0x0947 | p_fld(%2) | ((((%1-$-16) >> 2) & 0xff) << 16) | (((((%1-$-16) >> 10) << 2) & 0xffffffff) << 32))
 dq (0x03800000 | (((%1-$-8) >> 40) & 0x3ffff) | %%ctl)
 %assign pc_cur pc_cur+16
%endmacro

; Special registers, uniform constant loads, and moves
; Mandatory SM120 prologue: load memory descriptor into UR4 from c[0x0][0x358]
%define ldcu_ur4        emit120 (0x07ac|d_fld(4)|a_fld(ZR)|ldcu_off(DESC_BASE)), 0x0000000008000a00, ctl_slow
%define ldcu_32(ud,o)   emit120 (0x07ac|d_fld(ud)|a_fld(ZR)|ldcu_off(o)), 0x0000000008000800, ctl_slow
%define ldcu_64(ud,o)   emit120 (0x07ac|d_fld(ud)|a_fld(ZR)|ldcu_off(o)), 0x0000000008000a00, ctl_slow
%define ldcu_128(ud,o)  emit120 (0x07ac|d_fld(ud)|a_fld(ZR)|ldcu_off(o)), 0x0000000008000c00, ctl_slow
%define ldc_32(d,o)     emit120 (0x0b82|d_fld(d)|a_fld(ZR)|ldc_off(o)), 0x0000000000000800, ctl_slow
%define ldc_64(d,o)     emit120 (0x0b82|d_fld(d)|a_fld(ZR)|ldc_off(o)), 0x0000000000000a00, ctl_slow
%define s2r(d,sr)       emit120 (0x0919|d_fld(d)), (((sr)&255)<<8), ctl_slow
%define s2ur(ud,sr)     emit120 (0x09c3|d_fld(ud)), (((sr)&255)<<8), ctl_slow
%define movc(d,o)       ldc_32(d,o)
%define movr(d,b)       emit120 (0x0202|d_fld(d)|b_fld(b)), 0x0000000000000f00
%define movr64(d,b)     emit120 (0x0202|d_fld(d)|b_fld(b)), 0x0000000000010f00
%define movi(d,v)       emit120 (0x0802|d_fld(d)|imm32(v)), 0x0000000000000f00
%define fli(d,v)        movi(d,__float32__(v))
%define clear_pair(d)   emit120 (0x0805|d_fld(d)), 0x000000000001ff00
%define arg_lo(d,i)     ldc_32(d, PARAM_BASE + 8*(i))
%define arg_hi(d,i)     ldc_32(d, PARAM_BASE + 8*(i) + 4)
%define arg_64(d,i)     ldc_64(d, PARAM_BASE + 8*(i))

; Integer arithmetic & 64-bit address calculation
%define imad(d,a,b,c)        emit120 (0x0224|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000078e0200|((c)&255))
%define imad_i(d,a,imm,c)    emit120 (0x0824|d_fld(d)|a_fld(a)|imm32(imm)), (0x00000000078e0200|((c)&255))
%define imad_shl(d,a,mul,c)  emit120 (0x0824|d_fld(d)|a_fld(a)|imm32(mul)), (0x00000000078e0000|((c)&255))
%define imad_sub(d,a,v,c)    emit120 (0x0824|d_fld(d)|a_fld(a)|imm32(v)), (0x00000000078e0a00|((c)&255))
%define imad_wide_i(d,a,v,c) emit120 (0x0825|d_fld(d)|a_fld(a)|imm32(v)), (0x00000000078e0000|((c)&255))
%define imad_wide_s_i(d,a,v,c) emit120 (0x0825|d_fld(d)|a_fld(a)|imm32(v)), (0x00000000078e0200|((c)&255))
%define imad_hi_u(d,a,b,c)   emit120 (0x0227|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000078e0000|((c)&255))
%define imad_hi_u_i(d,a,v,c) emit120 (0x0827|d_fld(d)|a_fld(a)|imm32(v)), (0x00000000078e0000|((c)&255))
%define imad_hi_s_i(d,a,v,c) emit120 (0x0827|d_fld(d)|a_fld(a)|imm32(v)), (0x00000000078e0200|((c)&255))

; IADD3 (3-input 32-bit add) & IADD (2-input + carry + 64-bit with UR)
%define iadd3(d,a,b,c)        emit120 (0x0210|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000007ffe000|((c)&255))
%define iadd3_i(d,a,imm,c)    emit120 (0x0810|d_fld(d)|a_fld(a)|imm32(imm)), (0x0000000007ffe000|((c)&255))
%define iadd3_cc(d,po,a,b,c)  emit120 (0x0210|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000007f0e000|(((po)&7)<<17)|((c)&255))
%define iadd3_i_cc(d,po,a,v,c) emit120 (0x0810|d_fld(d)|a_fld(a)|imm32(v)), (0x0000000007f0e000|(((po)&7)<<17)|((c)&255))
%define iadd3_x(d,a,b,c,pi)   emit120 (0x0210|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000007fe400|(((pi)&7)<<23)|((c)&255))
%define iadd(d,a,b)           emit120 (0x0235|d_fld(d)|a_fld(a)|b_fld(b)), 0x00000000078e0000
%define iadd_i(d,a,imm)       emit120 (0x0835|d_fld(d)|a_fld(a)|imm32(imm)), 0x00000000078e0000
%define iadd_cc(d,po,a,b)     emit120 (0x0235|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000007800000|(((po)&7)<<17))
%define iadd_x(d,a,b,pi)      emit120 (0x0235|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000000e0400|(((pi)&7)<<23))
%define iadd64_u(d,a,ub)      emit120 (0x0c35|d_fld(d)|a_fld(a)|b_fld(ub)), 0x000000000f8e0200
%define lea_r(d,po,a,b,sh)    emit120 (0x0211|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000078000ff|(((sh)&31)<<11)|(((po)&7)<<17))
%define lea_hi_r(d,a,b,sh,pi) emit120 (0x0211|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000000f04ff|(((sh)&31)<<11)|(((pi)&7)<<23))

; 64-bit pointer offset: ptr_pair(even) = arg(idx) + (idx_reg << sh)
; Uses UR6..7 as uniform base register (does not clobber UR4 or any extra GPR).
%macro ptr_arg_shl 4
 ldcu_64(6, PARAM_BASE + 8*(%2))
 imad_shl(%1, %3, (1<<(%4)), ZR)
 imad_hi_u_i((%1)+1, %3, (1<<(%4)), ZR)
 iadd64_u(%1, %1, 6)
%endmacro

; Signed 64-bit pointer offset: ptr_pair(even) = arg(idx) + (sext(idx_reg) << sh)
%macro ptr_arg_shl_s 4
 ldcu_64(6, PARAM_BASE + 8*(%2))
 imad_shl(%1, %3, (1<<(%4)), ZR)
 imad_hi_s_i((%1)+1, %3, (1<<(%4)), ZR)
 iadd64_u(%1, %1, 6)
%endmacro

; Bitwise, shift, permute, min/max, comparisons, select
%define lop3_r(d,a,b,c,lut)   emit120 (0x0212|d_fld(d)|a_fld(a)|b_fld(b)), (0x00000000078e0000|(((lut)&255)<<8)|((c)&255))
%define lop3_i(d,a,imm,c,lut) emit120 (0x0812|d_fld(d)|a_fld(a)|imm32(imm)), (0x00000000078e0000|(((lut)&255)<<8)|((c)&255))
%define and_i(d,a,imm)        lop3_i(d,a,imm,ZR,0xC0)
%define and_r(d,a,b)          lop3_r(d,a,b,ZR,0xC0)
%define or_i(d,a,imm)         lop3_i(d,a,imm,ZR,0xFC)
%define or_r(d,a,b)           lop3_r(d,a,b,ZR,0xFC)
%define xor_i(d,a,imm)        lop3_i(d,a,imm,ZR,0x3C)
%define xor_r(d,a,b)          lop3_r(d,a,b,ZR,0x3C)
%define shl_i(d,a,sh)         emit120 (0x0819|d_fld(d)|a_fld(a)|imm32(sh)), 0x00000000000006ff
%define shr_u_i(d,a,sh)       emit120 (0x0819|d_fld(d)|a_fld(ZR)|imm32(sh)), (0x0000000000011600|((a)&255))
%define shr_s_i(d,a,sh)       emit120 (0x0819|d_fld(d)|a_fld(ZR)|imm32(sh)), (0x0000000000011400|((a)&255))
%define prmt_i(d,a,sel,c)     emit120 (0x0816|d_fld(d)|a_fld(a)|imm32(sel)), ((c)&255)
%define imin_u_i(d,a,v)       emit120 (0x0848|d_fld(d)|a_fld(a)|imm32(v)), 0x0000000003fe0000
%define imin_u_r(d,a,b)       emit120 (0x0248|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000003fe0000
%define imax_u_r(d,a,b)       emit120 (0x0248|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000007fe0000
%define imin_s_r(d,a,b)       emit120 (0x0248|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000003fe0100
%define imax_s_r(d,a,b)       emit120 (0x0248|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000007fe0100
%define imin_s_i(d,a,v)       emit120 (0x0848|d_fld(d)|a_fld(a)|imm32(v)), 0x0000000003fe0100
%define imax_s_i(d,a,v)       emit120 (0x0848|d_fld(d)|a_fld(a)|imm32(v)), 0x0000000007fe0100

; Integer comparisons: ISETP.<cmp>.{U32,S32}.AND Pd, PT, Ra, imm/Rb/URb, PT
; cmp: LT=1, EQ=2, LE=3, GT=4, NE=5, GE=6
%define isetp_u_i(pd,a,imm,cmp) emit120 (0x080c|a_fld(a)|imm32(imm)), (0x0000000003f00070|(((pd)&7)<<17)|(((cmp)&7)<<12)), ctl_pred
%define isetp_s_i(pd,a,imm,cmp) emit120 (0x080c|a_fld(a)|imm32(imm)), (0x0000000003f00270|(((pd)&7)<<17)|(((cmp)&7)<<12)), ctl_pred
%define isetp_u_r(pd,a,b,cmp)   emit120 (0x020c|a_fld(a)|b_fld(b)), (0x0000000003f00070|(((pd)&7)<<17)|(((cmp)&7)<<12)), ctl_pred
%define isetp_s_r(pd,a,b,cmp)   emit120 (0x020c|a_fld(a)|b_fld(b)), (0x0000000003f00270|(((pd)&7)<<17)|(((cmp)&7)<<12)), ctl_pred
%define isetp_u_ur(pd,a,ub,cmp) emit120 (0x0c0c|a_fld(a)|b_fld(ub)), (0x000000000bf00070|(((pd)&7)<<17)|(((cmp)&7)<<12)), ctl_pred
%define sel120(d,a,b,p)         emit120 (0x0207|d_fld(d)|a_fld(a)|b_fld(b)), (((p)&15)<<23)
%define sel120_i(d,a,v,p)       emit120 (0x0807|d_fld(d)|a_fld(a)|imm32(v)), (((p)&15)<<23)
; PLOP3.LUT Pd, PT, Pa, Pb, PT, lut, 0 (OR / AND on predicates Pa, Pb)
%define por120(d,a,b)           emit120 0x081c, (0x00701570|(((d)&7)<<17)|(((a)&15)<<23)|(((b)&15)<<13)), ctl_pred
%define pand120(d,a,b)          emit120 0x081c, (0x00701070|(((d)&7)<<17)|(((a)&15)<<23)|(((b)&15)<<13)), ctl_pred

; Global memory (64-bit address desc[UR4][Ra.64 + off24])
; Width in hi[9..11]: U8=0(0x1100), S8=1(0x1300), U16=2(0x1500), S16=3(0x1700), 32=4(0x1900), 64=5(0x1b00), 128=6(0x1d00)
%define ldg_u8(d,a,o)   emit120 (0x0981|d_fld(d)|a_fld(a)|(4<<32)|soff24(o)), 0x000000000c1e1100, ctl_slow
%define ldg_s8(d,a,o)   emit120 (0x0981|d_fld(d)|a_fld(a)|(4<<32)|soff24(o)), 0x000000000c1e1300, ctl_slow
%define ldg_u16(d,a,o)  emit120 (0x0981|d_fld(d)|a_fld(a)|(4<<32)|soff24(o)), 0x000000000c1e1500, ctl_slow
%define ldg_s16(d,a,o)  emit120 (0x0981|d_fld(d)|a_fld(a)|(4<<32)|soff24(o)), 0x000000000c1e1700, ctl_slow
%define ldg_32(d,a,o)   emit120 (0x0981|d_fld(d)|a_fld(a)|(4<<32)|soff24(o)), 0x000000000c1e1900, ctl_slow
%define ldg_64(d,a,o)   emit120 (0x0981|d_fld(d)|a_fld(a)|(4<<32)|soff24(o)), 0x000000000c1e1b00, ctl_slow
%define ldg_128(d,a,o)  emit120 (0x0981|d_fld(d)|a_fld(a)|(4<<32)|soff24(o)), 0x000000000c1e1d00, ctl_slow
%define stg_u8(a,s,o)   emit120 (0x0986|a_fld(a)|b_fld(s)|soff24(o)), 0x000000000c101104, ctl_store
%define stg_u16(a,s,o)  emit120 (0x0986|a_fld(a)|b_fld(s)|soff24(o)), 0x000000000c101504, ctl_store
%define stg_32(a,s,o)   emit120 (0x0986|a_fld(a)|b_fld(s)|soff24(o)), 0x000000000c101904, ctl_store
%define redg_max_u32(a,s) emit120 (0x098e|a_fld(a)|b_fld(s)), 0x000000000d12e104, ctl_store
%define redg_add_f32(a,s) emit120 (0x09a6|a_fld(a)|b_fld(s)), 0x000000000c12f304, ctl_store
%define stg_64(a,s,o)   emit120 (0x0986|a_fld(a)|b_fld(s)|soff24(o)), 0x000000000c101b04, ctl_store
%define stg_128(a,s,o)  emit120 (0x0986|a_fld(a)|b_fld(s)|soff24(o)), 0x000000000c101d04, ctl_store

; Shared memory (LDS / STS)
%define lds_u8(d,a,o)   emit120 (0x0984|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000000000, ctl_slow
%define lds_u16(d,a,o)  emit120 (0x0984|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000000400, ctl_slow
%define lds_32(d,a,o)   emit120 (0x0984|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000000800, ctl_slow
%define lds_64(d,a,o)   emit120 (0x0984|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000000a00, ctl_slow
%define lds_128(d,a,o)  emit120 (0x0984|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000000c00, ctl_slow
%define sts_u8(a,s,o)   emit120 (0x0388|a_fld(a)|b_fld(s)|soff24(o)), 0x0000000000000000, ctl_store
%define sts_u16(a,s,o)  emit120 (0x0388|a_fld(a)|b_fld(s)|soff24(o)), 0x0000000000000400, ctl_store
%define sts_32(a,s,o)   emit120 (0x0388|a_fld(a)|b_fld(s)|soff24(o)), 0x0000000000000800, ctl_store
%define sts_64(a,s,o)   emit120 (0x0388|a_fld(a)|b_fld(s)|soff24(o)), 0x0000000000000a00, ctl_store
%define sts_128(a,s,o)  emit120 (0x0388|a_fld(a)|b_fld(s)|soff24(o)), 0x0000000000000c00, ctl_store

; Async copy Global -> Shared (SM120 LDGSTS.E.BYPASS.128) + barrier pipeline
%define ldgsts_128_z(d,a,soff,pz) emit120 (0x0fae|d_fld(d)|a_fld(a)|(((soff)&0xfffff)<<44)), (0x0000000008181804|(((pz)&15)<<23)), ctl_store
%define ldgsts_128(d,a,soff)      ldgsts_128_z(d,a,soff,PT)
%define ldgsts_raw(d,a,o,z,ctl,p) emit120_raw (0x0fae|d_fld(d)|a_fld(a)|(((o)&0xfffff)<<44)), (0x0000000008181804|(((z)&15)<<23)), ctl, p
%define ldgdepbar                 emit120 0x00000000000009af, 0x0000000000000000, ctrl(1,1,0,7,0,0)
%macro depbar_le0 0
 emit120_raw 0x000080000000091a, 0x0000000000000000, ctrl(4,0,7,7,0,0), PT
 %assign sb_pending 0
%endmacro
%define depbar_le1                emit120_raw 0x000080400000091a, 0x0000000000000000, ctrl(4,0,7,7,0,0), PT
%define bar_sync0                 emit120_raw 0x0000000000000b1d, 0x0000000000010000, ctl_bar, PT

; Warp matrix load from shared memory (LDSM.16.M88.{2,4} and .MT88.{2,4})
%define ldsm_x2(d,a,o)             emit120 (0x083b|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000000100, ctl_slow
%define ldsm_x4(d,a,o)             emit120 (0x083b|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000000200, ctl_slow
%define ldsm_t_x2(d,a,o)           emit120 (0x083b|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000004100, ctl_slow
%define ldsm_t_x4(d,a,o)           emit120 (0x083b|d_fld(d)|a_fld(a)|soff24(o)), 0x0000000000004200, ctl_slow
%define ldsm_raw(d,a,o,t,ctl,p)    emit120_raw (0x083b|d_fld(d)|a_fld(a)|soff24(o)), (0x0000000000000200|((t)<<14)), ctl, p

; Tensor Core MMA instructions (Blackwell sm_120)
; HMMA.16816.F32 Rd[4], Ra[4], Rb[2], Rc[4]
%define hmma_16816(d,a,b,c)        emit120 (0x023c|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000000001800|((c)&255)), ctrl(15,0,7,7,0,0)
%define hmma_raw(d,a,b,c,ctl)      emit120_raw (0x023c|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000000001800|((c)&255)), ctl
%define hmma_16816_bf16(d,a,b,c)        emit120 (0x023c|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000000041800|((c)&255)), ctrl(15,0,7,7,0,0)
%define hmma_bf16_raw(d,a,b,c,ctl)      emit120_raw (0x023c|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000000041800|((c)&255)), ctl
; HMMA.16816.F16 Rd[2], Ra[4], Rb[2], Rc[2]
%define hmma_16816_f16(d,a,b,c)    emit120 (0x023c|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000000000800|((c)&255)), ctrl(15,0,7,7,0,0)
%define hmma_f16_raw(d,a,b,c,ctl)  emit120_raw (0x023c|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000000000800|((c)&255)), ctl
; IMMA.16832.S8.S8 Rd[4], Ra[4].ROW, Rb[2].COL, Rc[4]
%define imma_16832(d,a,b,c)        emit120 (0x0237|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000000405c00|((c)&255)), ctrl(15,0,7,7,0,0)
%define imma_raw(d,a,b,c,ctl)      emit120_raw (0x0237|d_fld(d)|a_fld(a)|b_fld(b)), (0x0000000000405c00|((c)&255)), ctl
; OMMA.SF.16864.F32.E2M1.E2M1.E8 Rd[4], Ra[4], Rb[2], Rc[4], Rsa, Rsb, URZ
%define omma_sf_16864(d,a,b,c,sa,sb) emit120 (0x047f|d_fld(d)|a_fld(a)|b_fld(b)|(((sa)&255)<<40)|(((sb)&255)<<52)|(7<<60)), (0x0000000000083e00|((c)&255)), ctrl(15,0,7,7,0,0)
%define omma_raw(d,a,b,c,sa,sb,ctl)  emit120_raw (0x047f|d_fld(d)|a_fld(a)|b_fld(b)|(((sa)&255)<<40)|(((sb)&255)<<52)|(7<<60)), (0x0000000000083e00|((c)&255)), ctl
%define omma_sf_16864_ue4m3(d,a,b,c,sa,sb) emit120 (0x047f|d_fld(d)|a_fld(a)|b_fld(b)|(((sa)&255)<<40)|(((sb)&255)<<52)|(7<<60)), (0x0000000000043e00|((c)&255)), ctrl(15,0,7,7,0,0)
%define omma_ue4m3_raw(d,a,b,c,sa,sb,ctl)  emit120_raw (0x047f|d_fld(d)|a_fld(a)|b_fld(b)|(((sa)&255)<<40)|(((sb)&255)<<52)|(7<<60)), (0x0000000000043e00|((c)&255)), ctl

; FP32, FP16, MXFP4, FP64, conversions & warp shuffles
%define ffma(d,a,b,c)          emit120 (0x0223|d_fld(d)|a_fld(a)|b_fld(b)), ((c)&255)
%define ffma_i(d,a,v,c)        emit120 (0x0823|d_fld(d)|a_fld(a)|imm32(v)), ((c)&255)
%define fmul(d,a,b)            emit120 (0x0220|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000000400000
%define fmul_i(d,a,v)          emit120 (0x0820|d_fld(d)|a_fld(a)|imm32(v)), 0x0000000000400000
%define fadd(d,a,b)            emit120 (0x0221|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000000000000
%define fadd_sat0(d,b)         emit120 (0x0221|d_fld(d)|a_fld(ZR)|b_fld(b)), 0x0000000000002000
%define fadd_i(d,a,v)          emit120 (0x0421|d_fld(d)|a_fld(a)|imm32(v)), 0x0000000000000000
%define fsub(d,a,b)            emit120 (0x0221|d_fld(d)|a_fld(a)|b_fld(b)|(1<<63)), 0x0000000000000000
%define fabs(d,a)              emit120 (0x0221|d_fld(d)|a_fld(a)|b_fld(ZR)|(1<<63)), 0x0000000000000200
%define fneg(d,a)              emit120 (0x0221|d_fld(d)|a_fld(ZR)|b_fld(a)|(1<<63)), 0x0000000000000000
%define fmax(d,a,b)            emit120 (0x0209|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000007800000
%define fmin(d,a,b)            emit120 (0x0209|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000003800000
%define fsel(d,a,b,p)          emit120 (0x0208|d_fld(d)|a_fld(a)|b_fld(b)), (((p)&15)<<23)
%define fsetp_r(p,a,b,cmp)     emit120 (0x020b|a_fld(a)|b_fld(b)), (0x0000000003f00000|(((p)&7)<<17)|(((cmp)&15)<<12)), ctl_pred
%define fsetp_i(p,a,v,cmp)     emit120 (0x080b|a_fld(a)|imm32(v)), (0x0000000003f00000|(((p)&7)<<17)|(((cmp)&15)<<12)), ctl_pred
%define fsetp_neu(p,a,b)       fsetp_r(p,a,b,13)
%define mufu_cos(d,a)          emit120 (0x0308|d_fld(d)|b_fld(a)), 0x0000000000000000, ctl_slow
%define mufu_sin(d,a)          emit120 (0x0308|d_fld(d)|b_fld(a)), 0x0000000000000400, ctl_slow
%define mufu_ex2(d,a)          emit120 (0x0308|d_fld(d)|b_fld(a)), 0x0000000000000800, ctl_slow
%define mufu_lg2(d,a)          emit120 (0x0308|d_fld(d)|b_fld(a)), 0x0000000000000c00, ctl_slow
%define mufu_rcp(d,a)          emit120 (0x0308|d_fld(d)|b_fld(a)), 0x0000000000001000, ctl_slow
%define mufu_rsq(d,a)          emit120 (0x0308|d_fld(d)|b_fld(a)), 0x0000000000001400, ctl_slow
%define mufu_sqrt(d,a)         emit120 (0x0308|d_fld(d)|b_fld(a)), 0x0000000000002000, ctl_slow
%define mufu_tanh(d,a)         emit120 (0x0308|d_fld(d)|b_fld(a)), 0x0000000000002400, ctl_slow
%define i2fp_s32(d,a)          emit120 (0x0245|d_fld(d)|b_fld(a)), 0x0000000000201400
%define i2fp_u32(d,a)          emit120 (0x0245|d_fld(d)|b_fld(a)), 0x0000000000201000
%define i2f_u_rp(d,b)          emit120 (0x0306|d_fld(d)|b_fld(b)), 0x0000000000209000, ctl_slow
%define f2i_s_rni(d,b)         emit120 (0x0305|d_fld(d)|b_fld(b)), 0x0000000000203100, ctl_slow
%define f2i_s_trunc(d,b)       emit120 (0x0305|d_fld(d)|b_fld(b)), 0x000000000020f100, ctl_slow
%define f2i_u_trunc(d,b)       emit120 (0x0305|d_fld(d)|b_fld(b)), 0x000000000020f000, ctl_slow
%define f2ip_u8_rni(d,b)       emit120 (0x0243|d_fld(d)|a_fld(ZR)|b_fld(b)), 0x00000000000004ff
%define hmax2_zero(d,a)        emit120 (0x200000ff00000240|d_fld(d)|a_fld(a)), 0x0000000007800000
%define f2fp_ab(d,a,b)         emit120 (0x023e|d_fld(d)|a_fld(a)|b_fld(b)), 0x00000000000000ff
%define f2fp_e2m1(d,a,b)       emit120 (0x023e|d_fld(d)|a_fld(a)|b_fld(b)), 0x00000000042070ff
%define f2fp_e4m3(d,a,b)       emit120 (0x023e|d_fld(d)|a_fld(a)|b_fld(b)), 0x00000000048070ff
%define f2fp_f16_e4m3(d,b)     emit120 (0x023e|d_fld(d)|a_fld(ZR)|b_fld(b)), 0x00000000020006ff
%define f2fp_f16_e2m1(d,b)     emit120 (0x023e|d_fld(d)|a_fld(ZR)|b_fld(b)), 0x00000000020402ff
%define half_float(d,b,h)      emit120 (0x0230|d_fld(d)|a_fld(ZR)|b_fld(b)|((2+(h))<<60)), 0x0000000000004100
%define shfl_bfly(d,a,lane_xor) emit120 (0x0f89|d_fld(d)|a_fld(a)|(((lane_xor)&31)<<53)|(0x1f<<40)|(3<<58)), 0x00000000000e0000, ctl_slow

; FP64 (for exact 3D RoPE and sinusoidal embeddings)
%define f2f_f64_f32(d,b)       emit120 (0x0310|d_fld(d)|b_fld(b)), 0x0000000000201800, ctl_slow
%define f2f_f32_f64(d,b)       emit120 (0x0310|d_fld(d)|b_fld(b)), 0x0000000000301000, ctl_slow
%define f2i_s32_f64_rni(d,b)   emit120 (0x0311|d_fld(d)|b_fld(b)), 0x0000000000301100, ctl_slow
%define i2f_f64_u32(d,b)       emit120 (0x0312|d_fld(d)|b_fld(b)), 0x0000000000201800, ctl_slow
%define i2f_f64_s32(d,b)       emit120 (0x0312|d_fld(d)|b_fld(b)), 0x0000000000201c00, ctl_slow
%define frnd_f64_rni(d,b)      emit120 (0x0313|d_fld(d)|b_fld(b)), 0x0000000000301800, ctl_slow
%define dadd(d,a,c)            emit120 (0x0229|d_fld(d)|a_fld(a)), ((c)&255), ctl_slow
%define dsub(d,a,c)            emit120 (0x0229|d_fld(d)|a_fld(a)), (0x0000000000000800|((c)&255)), ctl_slow
%define dmul(d,a,b)            emit120 (0x0228|d_fld(d)|a_fld(a)|b_fld(b)), 0x0000000000000000, ctl_slow
%define dfma(d,a,b,c)          emit120 (0x022b|d_fld(d)|a_fld(a)|b_fld(b)), ((c)&255), ctl_slow

; Kernel declaration macro (compatible with tools/pack_cubin_sm120.py)
; Usage: kernel120 name, argc, regs, shared_bytes, barriers
%macro kernel120 5
 align 128, db 0
 global %1
 %1:
 SASS_BEGIN
 ldcu_ur4
%endmacro

; Explicit schedule + predicate override (drains SB0 beforehand if caller sets wait mask).
%macro issue120 3+
 %assign schedule120 %1
 %assign predicate120 %2
 %3
 %undef schedule120
 %undef predicate120
%endmacro
