; Direct sm_120 training kernels. All arguments occupy 8-byte slots.
; R2 = global thread index, %1 = count slot.
%macro train_index 1
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)
 arg_lo(3,%1)
 isetp_u_r(P0,2,3,6)
 quit120_p P0
%endmacro

%macro train_optional 2
 arg_64(4,%1)
 or_r(4,4,5)
 isetp_u_i(P0,4,0,2)
 jump120 %2,P0
%endmacro

%macro train_flag 2
 and_i(4,3,%1)
 isetp_u_i(P0,4,0,2)
 jump120 %2,P0
%endmacro

; a, b?, c, n, s, flags, g?, d, r?
kernel120 train_mix,9,24,0,0
 train_index 3
 arg_lo(3,5)
 arg_lo(6,4)
 ptr_arg_shl 8,0,2,2
 ldg_32(7,8,0)
 train_optional 1,.scale
 ptr_arg_shl 8,1,2,2
 ldg_32(10,8,0)
 ffma(7,10,6,7)
 jump120 .gate
.scale:
 fmul(7,7,6)
.gate:
 train_optional 6,.gelu
 arg_lo(10,7)
 udivmod_u32 13,14,2,10,15,16
 ptr_arg_shl 8,6,14,2
 ldg_32(10,8,0)
 fmul(7,7,10)
.gelu:
 train_flag 2,.residual
 fmul(10,7,7)
 fmul(10,10,7)
 ffma_i(10,10,0x3d372713,7)
 fmul_i(10,10,0x3f4c422a)
 fmul_i(10,10,0xc038aa3b)
 mufu_ex2(10,10)
 fadd_i(10,10,0x3f800000)
 mufu_rcp(10,10)
 fmul(7,7,10)
.residual:
 train_flag 4,.store
 ptr_arg_shl 8,8,2,1
 ldg_u16(10,8,0)
 half_float(10,10,0)
 fadd(7,7,10)
.store:
 train_flag 1,.half
 ptr_arg_shl 8,2,2,2
 stg_32(8,7,0)
 quit120
.half:
 ptr_arg_shl 8,2,2,1
 f2fp_ab(7,ZR,7)
 stg_u16(8,7,0)
 quit120
 SASS_END

; 64-bit element index R16:17 = row * pitch + column.
%macro train_offset 3
 imad(16,%1,%2,ZR)
 imad_hi_u(17,%1,%2,ZR)
 iadd3_cc(16,P5,16,%3,ZR)
 snop120 pred_ready
 iadd3_x(17,ZR,17,ZR,P5)
%endmacro

; R18:19 = arg + (R16:17 << shift)
%macro train_address 2
 add64_r 18,16,16
 %if %2 = 2
  add64_r 18,18,18
 %endif
 ldcu_64(6,PARAM_BASE+8*(%1))
 iadd64_u(18,18,6)
%endmacro

%macro small_input 8
 train_flag %2,%%normal
 train_offset %3,%4,%5
 jump120 %%load
%%normal:
 train_offset %5,%6,%3
%%load:
 train_flag %7,%%float
 train_address %1,1
 ldg_u16(%8,18,0)
 half_float(%8,%8,0)
 jump120 %%done
%%float:
 train_address %1,2
 ldg_32(%8,18,0)
 drain_sb0
%%done:
%endmacro

; A, B, C, m, n, d, flags. R1=i, R2=j, R9=k.
kernel120 train_small,7,24,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_Y)
 s2r(2,SR_CTAID_X)
 imad_i(2,2,128,0)
 arg_lo(7,4)
 isetp_u_r(P0,2,7,6)
 quit120_p P0
 arg_lo(3,6)
 arg_lo(6,3)
 arg_lo(8,5)
 movr(9,ZR)
 movr(10,ZR)
.loop:
 isetp_u_r(P0,9,8,6)
 jump120 .write,P0
 small_input 0,4,9,6,1,8,1,11
 small_input 1,8,2,8,9,7,2,12
 ffma(10,11,12,10)
 iadd3_i(9,9,1,ZR)
 jump120 .loop
.write:
 train_offset 1,7,2
 train_address 2,2
 stg_32(18,10,0)
 quit120
 SASS_END

; w, g, m, v, mirror, n, lr, wd, clip, b1, b2, c1, c2, eps
kernel120 adamw_step_fp32,14,32,0,0
 train_index 5
 %assign ai 0
 %rep 4
  ptr_arg_shl 4+2*ai,ai,2,2
  ldg_32(12+ai,4+2*ai,0)
  %assign ai ai+1
 %endrep
 %assign ai 0
 %rep 8
  arg_lo(16+ai,6+ai)
  %assign ai ai+1
 %endrep
 movi(24,0x3f800000)
 fmul(13,13,18)
 fsub(25,24,19)
 fmul(25,25,13)
 ffma(14,14,19,25)
 fmul(13,13,13)
 fsub(25,24,20)
 fmul(25,25,13)
 ffma(15,15,20,25)
 stg_32(8,14,0)
 stg_32(10,15,0)
 fmul(14,14,21)
 fmul(15,15,22)
 ; Correct the square root with its FMA residual. Avoid 0/0.
 mufu_sqrt(25,15)
 isetp_u_i(P0,15,0,2)
 jump120 .denom,P0
 fneg(26,25)
 ffma(26,26,25,15)
 mufu_rcp(27,25)
 fmul_i(27,27,0x3f000000)
 ffma(25,26,27,25)
.denom:
 fadd(25,25,23)
 fdiv_f32 14,14,25,26,27,28,29
 ffma(14,12,17,14)
 fneg(16,16)
 ffma(12,16,14,12)
 stg_32(4,12,0)
 ptr_arg_shl 6,4,2,1
 f2fp_ab(13,ZR,12)
 stg_u16(6,13,0)
 quit120
 SASS_END

; X, dY, dX, D, eps, gamma? [, scale?, gate?, residual?]
; R6=column, R7=width, R8=float(width), R9=mean, R10..12=ss,dot,sumdy.
; Uniform trip count keeps all lanes participating in the butterfly.
%macro norm_load 4
 %if %4
  train_optional %1,%%done
 %endif
 %if %1 >= 5 && %1 <= 7
  ptr_arg_shl 18,%1,6,2
 %else
  train_address %1,%2
 %endif
 movr(%3,ZR)
 %if %2 = 1
  issue120 ctl_slow,P1,ldg_u16(%3,18,0)
  snop120 wait120(1)
  half_float(%3,%3,0)
 %else
  issue120 ctl_slow,P1,ldg_32(%3,18,0)
  snop120 wait120(1)
 %endif
 %if %1 = 6
  fadd_i(%3,%3,0x3f800000)
 %endif
 %if %1 >= 5 && %1 <= 7
  fmul(14,14,%3)
 %elif %1 = 8
  fadd(14,14,%3)
 %endif
%%done:
%endmacro

; %1: AdaLN, %2: 0 mean, 1 moments, 2 output
%macro norm_pass 2
 movr(6,0)
 movr(3,ZR)
%%loop:
 isetp_u_r(P1,6,7,1)
 train_offset 1,7,6
 norm_load 0,1,13,0
 %if %2 = 0
  fadd(9,9,13)
 %else
  norm_load 1,2,14,0
  norm_load 5,2,15,1
  %if %1
   fsub(13,13,9)
   norm_load 6,2,15,1
   norm_load 7,2,15,1
  %endif
  %if %2 = 1
   issue120 ctl_alu,P1,ffma(10,13,13,10)
   issue120 ctl_alu,P1,ffma(11,13,14,11)
   %if %1
    issue120 ctl_alu,P1,fadd(12,12,14)
   %endif
  %else
   %if %1
    fsub(14,14,12)
   %endif
   ffma(14,13,11,14)
   fmul(14,14,20)
   %if %1
    norm_load 8,2,15,1
   %endif
   train_address 2,2
   issue120 ctl_store,P1,stg_32(18,14,0)
   snop120 wait120(1)
  %endif
 %endif
 iadd3_i(6,6,32,ZR)
 iadd3_i(3,3,32,ZR)
 isetp_u_r(P0,3,7,1)
 jump120 %%loop,P0
%endmacro

%macro norm_backward 1
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 arg_lo(7,3)
 i2fp_u32(8,7)
 %if %1
  movr(9,ZR)
  norm_pass 1,0
  warp_sum_f32 9,15
  fdiv_f32 9,9,8,21,22,23,24
  movr(12,ZR)
 %endif
 movr(10,ZR)
 movr(11,ZR)
 norm_pass %1,1
 warp_sum_f32 10,15
 warp_sum_f32 11,15
 %if %1
  warp_sum_f32 12,15
  fdiv_f32 12,12,8,21,22,23,24
 %endif
 fdiv_f32 10,10,8,21,22,23,24
 arg_lo(15,4)
 fadd(10,10,15)
 mufu_rsq(20,10)
 fdiv_f32 11,11,8,21,22,23,24
 fdiv_f32 11,11,10,21,22,23,24
 fneg(11,11)
 norm_pass %1,2
 quit120
 SASS_END
%endmacro

kernel120 wan_rmsnorm_bwd,6,32,0,0
 norm_backward 0

kernel120 layernorm_adaln_bwd,9,32,0,0
 norm_backward 1

; X (half), dY, dX, count
%macro activation_inputs 0
 train_index 3
 ptr_arg_shl 4,0,2,1
 ldg_u16(6,4,0)
 half_float(6,6,0)
 ptr_arg_shl 4,1,2,2
 ldg_32(7,4,0)
 movi(8,0x3f800000)
%endmacro

%macro activation_store 0
 fmul(7,7,11)
 ptr_arg_shl 4,2,2,2
 stg_32(4,7,0)
 quit120
 SASS_END
%endmacro

kernel120 gelu_tanh_bwd,4,16,0,0
 activation_inputs
 fmul(9,6,6)
 ffma_i(10,9,0x3e095d4f,8)
 ffma_i(9,9,0x3d372713,8)
 fmul_i(6,6,0x3f4c422a)
 fmul(9,9,6)
 fmul(10,10,6)
 mufu_tanh(9,9)
 fneg(11,9)
 ffma(11,11,9,8)
 fadd(9,9,8)
 ffma(11,10,11,9)
 fmul_i(11,11,0x3f000000)
 activation_store

kernel120 silu_bwd,4,16,0,0
 activation_inputs
 fmul_i(9,6,0xbfb8aa3b)
 mufu_ex2(9,9)
 fadd(9,9,8)
 mufu_rcp(9,9)
 fsub(10,8,9)
 ffma(10,10,6,8)
 fmul(11,10,9)
 activation_store

; dY, dX, cos64, sin64, pairs, H, halfD
kernel120 rope_3d_bwd,7,24,0,0
 train_index 4
 arg_lo(4,5)
 arg_lo(5,6)
 udivmod_u32 7,8,2,5,9,10
 udivmod_u32 11,12,7,4,9,13
 imad(14,11,5,8)
 ptr_arg_shl 16,0,2,3
 ldg_64(18,16,0)
 ptr_arg_shl 16,2,14,3
 ldg_64(6,16,0)
 ptr_arg_shl 16,3,14,3
 ldg_64(8,16,0)
 f2f_f64_f32(10,18)
 fp64_wait
 f2f_f64_f32(12,19)
 fp64_wait
 dmul(14,10,6)
 fp64_wait
 dfma(14,12,8,14)
 fp64_wait
 xor_i(9,9,0x80000000)
 dmul(20,12,6)
 fp64_wait
 dfma(20,10,8,20)
 fp64_wait
 f2f_f32_f64(18,14)
 fp64_wait
 f2f_f32_f64(19,20)
 fp64_wait
 ptr_arg_shl 16,1,2,3
 stg_64(16,18,0)
 quit120
 SASS_END

; dY, dX, count, F, H, W. Gather 16 channels per pixel.
kernel120 unpatchify_head_bwd,6,24,0,0
 train_index 2
 arg_lo(4,3)
 arg_lo(5,4)
 arg_lo(6,5)
 shr_u_i(7,2,6)
 and_i(8,2,63)
 and_i(9,8,15)
 shr_u_i(8,8,4)
 shr_u_i(10,6,1)
 udivmod_u32 13,11,7,10,14,15
 and_i(12,8,1)
 imad_i(11,11,2,12)
 shr_u_i(8,8,1)
 imad_i(13,13,2,8)
 imad(10,4,5,ZR)
 imad(13,9,10,13)
 imad(13,13,6,11)
 ptr_arg_shl 16,0,13,2
 ldg_32(18,16,0)
 ptr_arg_shl 16,1,2,2
 stg_32(16,18,0)
 quit120
 SASS_END

; Shared ABI: Q K V O dO LSE Delta dQ dK dV Sq Sk H D scale
kernel120 flash_delta,15,24,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 s2r(2,SR_CTAID_Y)
 arg_lo(3,10)
 arg_lo(4,12)
 arg_lo(5,13)
 shr_u_i(6,0,5)
 imad_i(1,1,4,6)
 isetp_u_r(P0,1,3,6)
 quit120_p P0
 and_i(0,0,31)
 imad(6,1,4,2)
 imad(6,6,5,ZR)
 imad_i(6,0,2,6)
 movr(7,ZR)
 movr(8,ZR)
.loop:
 ptr_arg_shl 10,3,6,1
 ldg_32(12,10,0)
 ptr_arg_shl 10,4,6,1
 ldg_32(13,10,0)
 half_float(14,12,0)
 half_float(15,13,0)
 ffma(7,14,15,7)
 half_float(14,12,1)
 half_float(15,13,1)
 ffma(7,14,15,7)
 iadd3_i(6,6,64,ZR)
 iadd3_i(8,8,64,ZR)
 isetp_u_r(P0,8,5,1)
 jump120 .loop,P0
 warp_sum_f32 7,14
 isetp_u_i(P0,0,0,5)
 quit120_p P0
 imad(6,2,3,1)
 ptr_arg_shl 10,6,6,2
 stg_32(10,7,0)
 quit120
 SASS_END

; Both passes use the same fragment layout, with transposed scores for dKV.
; X=0..63, Y=64..127 (dKV), S=128, G=136, A=144, B=148,
; P=152, R=156, L=160, T=164. R168..172 = Sq,Sk,H,D,scale.
; R173..179 = head, blockrow, row, col, copyrow, segment, swizzled dest.
; R180..182 = la, rb, tile. R183..191 scratch. P6=wide, P4=in_dim.

; %1 first row, %2 limit, %3/%4 operand slots, %5 rows/8, %6 SMEM base.
%macro flash_copy_pair 6
 iadd3(183,%1,177,ZR)
 imad(184,183,170,173)
 imad(184,184,171,ZR)
 imad_i(184,178,8,184)
 ptr_arg_shl 186,%3,184,1
 ptr_arg_shl 188,%4,184,1
 imad(185,170,171,ZR)
 imad_wide_i(190,185,16,ZR)
 %assign %%i 0
 %rep %5
  isetp_u_r(P0,183,%2,1)
  pand120(P0,P0,P4)
  ; Like attention_copy, true copies 16 bytes, false zero-fills.
  ldgsts_128_z(179,186,%6+2048*%%i,P0)
  ldgsts_128_z(179,188,%6+2048*(%5+%%i),P0)
  %assign %%i %%i+1
  %if %%i < %5
   add64_r 186,186,190
   add64_r 188,188,190
   iadd3_i(183,183,8,ZR)
  %endif
 %endrep
 ldgdepbar
 depbar_le0
%endmacro

; Query statistics indexed by output row (dQ) or streaming column (dKV).
%macro flash_stats 1
 %assign %%i 0
 %rep 2+2*%1
  %if %1
   iadd3(183,182,176,ZR)
   iadd3_i(183,183,(%%i/2)*8+(%%i&1),ZR)
  %else
   iadd3_i(183,175,8*%%i,ZR)
  %endif
  isetp_u_r(P0,183,168,1)
  imad(184,173,168,183)
  ptr_arg_shl 186,5,184,2
  ptr_arg_shl 188,6,184,2
  movi(160+%%i,0x7f800000)
  movr(164+%%i,ZR)
  issue120 ctl_slow,P0,ldg_32(160+%%i,186,0)
  snop120 wait120(1)
  issue120 ctl_slow,P0,ldg_32(164+%%i,188,0)
  snop120 wait120(1)
  %assign %%i %%i+1
 %endrep
%endmacro

%macro flash_dot 3
 ldsm_x4(144,184,%2)
 ldsm_x4(148,185,%3)
 ; LDSM B0,B2 and B1,B3 must form adjacent register pairs.
 movr(186,149)
 movr(149,150)
 movr(150,186)
 hmma_16816(%1,144,148,%1)
 hmma_16816(%1+4,144,150,%1+4)
%endmacro

%macro flash_scores 1
 %assign %%i 0
 %rep 8
  %if %1
   %assign %%j (%%i/4)*2+(%%i&1)
  %else
   %assign %%j (%%i/2)&1
   iadd3(183,182,176,ZR)
   iadd3_i(183,183,(%%i/4)*8+(%%i&1),ZR)
   isetp_u_r(P0,183,169,6)
  %endif
  fmul(128+%%i,128+%%i,172)
  fsub(128+%%i,128+%%i,160+%%j)
  fmul_i(128+%%i,128+%%i,0x3fb8aa3b)
  mufu_ex2(128+%%i,128+%%i)
  fsub(136+%%i,136+%%i,164+%%j)
  %if !%1
   issue120 ctl_alu,P0,movr(128+%%i,ZR)
  %endif
  fmul(136+%%i,136+%%i,128+%%i)
  fmul_i(136+%%i,136+%%i,0x42800000)
  %assign %%i %%i+1
 %endrep
 %assign %%i 0
 %rep 4
  f2fp_ab(156+%%i,137+2*%%i,136+2*%%i)
  %if %1
   f2fp_ab(152+%%i,129+2*%%i,128+2*%%i)
  %endif
  %assign %%i %%i+1
 %endrep
%endmacro

; Write pairs from the two 8-row halves of each MMA fragment.
%macro flash_write 3
 %assign %%j 0
 %rep 2
  iadd3_i(183,175,8*%%j,ZR)
  isetp_u_r(P0+%%j,183,%3,1)
  imad(184,183,170,173)
  imad(184,184,171,176)
  ptr_arg_shl 186+2*%%j,%1,184,2
  %assign %%j %%j+1
 %endrep
 %assign %%i 0
 %rep 16
  %if %%i = 8
   jump120 %%end,NP6
  %endif
  %assign %%j 0
  %rep 2
   %assign %%r %2+4*%%i+2*%%j
   %if %2 = 0
    fmul(%%r,%%r,172)
    fmul(%%r+1,%%r+1,172)
   %endif
   issue120 ctl_store,P0+%%j,stg_64(186+2*%%j,%%r,32*%%i)
   snop120 wait120(1)
   %assign %%j %%j+1
  %endrep
  %assign %%i %%i+1
 %endrep
%%end:
%endmacro

%macro flash_backward 1
 arg_lo(168,10)
 arg_lo(169,11)
 arg_lo(170,12)
 arg_lo(171,13)
 arg_lo(172,14)
 s2r(173,SR_CTAID_Y)
 s2r(174,SR_CTAID_X)
 shl_i(174,174,6)
 s2r(183,SR_TID_X)
 shr_u_i(184,183,5)
 and_i(185,183,31)
 imad_i(175,184,16,174)
 shr_u_i(186,185,2)
 iadd3(175,175,186,ZR)
 and_i(176,185,3)
 shl_i(176,176,1)
 shr_u_i(177,183,4)
 and_i(178,183,15)
 xor_r(179,183,177)
 shl_i(179,179,4)
 shr_u_i(186,171,3)
 isetp_u_r(P4,178,186,1)
 isetp_u_i(P6,171,128,2)
 ; ldmatrix address = row*256 + ((row&7) ^ (lane>>4))*16.
 and_i(186,185,15)
 shr_u_i(187,185,4)
 and_i(188,186,7)
 xor_r(188,188,187)
 imad_i(188,186,16,188)
 shl_i(188,188,4)
 imad_i(180,184,4096,188)
 iadd3_i(181,188,32768,ZR)
 %if %1
  flash_copy_pair 174,169,1,2,8,0
 %else
  flash_copy_pair 174,168,0,4,8,0
  flash_stats 0
 %endif
 %assign %%i 0
 %rep 64+64*%1
  movr(%%i,ZR)
  %assign %%i %%i+1
 %endrep
 movr(182,ZR)
%%tile:
 %if %1
  flash_copy_pair 182,168,0,4,2,32768
  flash_stats 1
 %else
  flash_copy_pair 182,169,1,2,2,32768
 %endif
 bar_sync0
 %assign %%i 0
 %rep 16
  movr(128+%%i,ZR)
  %assign %%i %%i+1
 %endrep
 movr(183,ZR)
 shl_i(187,171,1)
%%dot:
 xor_r(184,180,183)
 xor_r(185,181,183)
 flash_dot 128,0,0
 flash_dot 136,16384,4096
 iadd3_i(183,183,32,ZR)
 isetp_u_r(P0,183,187,1)
 jump120 %%dot,P0
 flash_scores %1
 %assign %%i 0
 %rep 8
  %if %%i = 4
   jump120 %%next,NP6
  %endif
  xor_i(185,181,32*%%i)
  ldsm_t_x4(148,185,0)
  hmma_16816(8*%%i,156,148,8*%%i)
  hmma_16816(8*%%i+4,156,150,8*%%i+4)
  %if %1
   ldsm_t_x4(148,185,4096)
   hmma_16816(64+8*%%i,152,148,64+8*%%i)
   hmma_16816(68+8*%%i,152,150,68+8*%%i)
  %endif
  %assign %%i %%i+1
 %endrep
%%next:
 bar_sync0
 iadd3_i(182,182,16,ZR)
 isetp_u_r(P0,182,169-%1,1)
 jump120 %%tile,P0
 fmul_i(172,172,0x3c800000)
 flash_write 7+%1,0,168+%1
 %if %1
  flash_write 9,64,169
 %endif
 quit120
 SASS_END
%endmacro

kernel120 flash_dq,15,200,40960,1
 flash_backward 0

kernel120 flash_dkv,15,200,40960,1
 flash_backward 1

; XOR pairs disjoint halves at each stage. Lane zero sees the same
; binary tree as SHFL.DOWN, including zero-filled out-of-range lanes.
%macro train_reduce 1
 %assign mask_bit 16
 %rep 5
  shfl_bfly(7,6,mask_bit)
  fadd(6,6,7)
  %assign mask_bit mask_bit >> 1
 %endrep
 and_i(0,0,31)
 isetp_u_i(P1,0,0,5)
 quit120_p P1
 arg_64(8,%1)
 redg_add_f32(8,6)
 quit120
 SASS_END
%endmacro

%macro train_mask 1
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)
 arg_lo(3,%1)
 isetp_u_r(P0,2,3,1)
 movr(6,ZR)
%endmacro

kernel120 grad_l2_norm_reduce,3,16,0,0
 train_mask 2
 ptr_arg_shl 8,0,2,2
 issue120 ctl_slow,P0,ldg_32(6,8,0)
 snop120 wait120(1)
 fmul(6,6,6)
 train_reduce 1

kernel120 flow_matching_loss_bwd,8,24,0,0
 train_mask 6
 isetp_u_i(P1,3,0,2)
 quit120_p P1
 ptr_arg_shl 8,0,2,1
 issue120 ctl_slow,P0,ldg_u16(4,8,0)
 snop120 wait120(1)
 half_float(4,4,0)
 ptr_arg_shl 8,1,2,2
 issue120 ctl_slow,P0,ldg_32(5,8,0)
 snop120 wait120(1)
 fsub(5,5,4)
 arg_lo(10,7)
 ffma(4,10,5,4)
 ptr_arg_shl 8,3,2,2
 issue120 ctl_store,P0,stg_32(8,4,0)
 snop120 wait120(1)
 arg_64(12,2)
 or_r(11,12,13)
 isetp_u_i(P1,11,0,2)
 quit120_p P1
 imad_wide_i(8,2,4,12)
 issue120 ctl_slow,P0,ldg_32(6,8,0)
 snop120 wait120(1)
 issue120 ctl_alu,P0,fsub(6,6,5)
 ; Refine RCP for the positive normal integer denominator.
 i2fp_u32(10,3)
 mufu_rcp(11,10)
 fneg(10,10)
 movi(12,0x3f800000)
 ffma(13,10,11,12)
 ffma(11,11,13,11)
 ffma(13,10,11,12)
 ffma(11,11,13,11)
 fadd(4,6,6)
 fmul(4,4,11)
 ptr_arg_shl 8,4,2,2
 issue120 ctl_store,P0,stg_32(8,4,0)
 snop120 wait120(1)
 fmul(6,6,6)
 fmul(6,6,11)
 train_reduce 5

; One 64x64 weight tile per CTA. Rank is padded to a multiple of 16.
; R12:13 = ap, R14:15 = bp, R16:17 = A stride, R18:19 = W step.
; R20..23 = wr,wb,rd,rb. R32..39 = W addresses, R40..55 = old W.
%macro merge_mma 1
 %assign frag 0
 %rep 8
  %1(72+4*frag,56+4*(frag/4),64+2*(frag % 4),72+4*frag)
  %assign frag frag+1
 %endrep
%endmacro

kernel120 lora_hot_merge_fp16,8,112,18432,1
 arg_64(2,0)
 arg_64(6,2)
 or_r(26,6,7)
 isetp_u_i(P0,26,0,2)
 jump120 .indirect,P0
 arg_64(4,1)
 arg_lo(8,4)
 arg_lo(9,5)
 arg_lo(10,6)
 arg_lo(11,7)
 jump120 .tile
.indirect:
 s2r(26,SR_CTAID_Z)
 imad_wide_i(28,26,64,2)
 ldg_64(2,28,0)
 ldg_64(4,28,8)
 ldg_64(6,28,16)
 ldg_32(8,28,32)
 ldg_32(9,28,40)
 ldg_32(10,28,48)
 ldg_32(11,28,56)
 drain_sb0
.tile:
 isetp_u_i(P2,11,0,5)
 s2r(0,SR_TID_X)
 and_i(1,0,31)
 s2r(24,SR_CTAID_Y)
 s2r(25,SR_CTAID_X)
 imad_i(24,24,64,ZR)
 imad_i(25,25,64,ZR)
 shr_u_i(26,0,3)
 and_i(27,0,7)
 imad_i(20,26,9,27)
 imad_i(20,20,16,ZR)
 imad(26,26,8,25)
 imad_i(26,27,8,26)
 imad_wide_i(12,26,2,4)
 imad_wide_i(16,8,32,ZR)
 and_i(26,0,32)
 iadd(25,25,26)
 and_i(27,1,15)
 imad_i(22,27,72,26)
 shr_u_i(28,1,4)
 imad_i(22,28,8,22)
 iadd(22,22,22)

 shr_u_i(26,0,1)
 and_i(27,0,1)
 imad_i(21,26,9,27)
 imad_i(21,21,16,ZR)
 iadd(26,26,24)
 imad(26,26,9,ZR)
 imad_i(26,27,8,26)
 imad_wide_i(14,26,2,2)
 and_i(26,0,64)
 shr_u_i(26,26,1)
 iadd(24,24,26)
 and_i(27,1,15)
 iadd(27,27,26)
 imad_i(23,27,9,28)
 imad_i(23,23,16,ZR)

 shr_u_i(26,1,2)
 iadd(24,24,26)
 and_i(27,1,3)
 imad_i(27,27,8,25)
 imad(26,24,8,27)
 imad_wide_i(32,26,2,6)
 imad_wide_i(18,8,16,ZR)
 %assign row_id 0
 %rep 4
  %if row_id
   add64_r 32+2*row_id,30+2*row_id,18
  %endif
  ldg_128(40+4*row_id,32+2*row_id,0)
  %assign row_id row_id+1
 %endrep
 %assign acc_id 72
 %rep 16
  clear_pair(acc_id)
  %assign acc_id acc_id+2
 %endrep
.loop:
 isetp_u_i(P1,9,64,1)
 jump120 .strip,P1
 bar_sync0
 %assign strip_id 0
 %rep 4
  ldgsts_128(20,12,2304*strip_id)
  ldgsts_128(21,14,9216+32*strip_id)
  add64_r 12,12,16
  iadd3_i_cc(14,P5,14,32,ZR)
  snop120 pred_ready
  iadd3_x(15,15,ZR,ZR,P5)
  %assign strip_id strip_id+1
 %endrep
 ldgdepbar
 depbar_le0
 bar_sync0
 movi(30,4)
 jump120 .compute
.strip:
 ldg_128(56,12,0)
 ldg_128(60,14,0)
 drain_sb0
 bar_sync0
 sts_128(20,56,0)
 sts_128(21,60,9216)
 add64_r 12,12,16
 iadd3_i_cc(14,P5,14,32,ZR)
 snop120 pred_ready
 iadd3_x(15,15,ZR,ZR,P5)
 movi(30,1)
 bar_sync0
.compute:
 ldsm_x4(56,23,9216)
 ldsm_x4(60,23,11520)
 ldsm_t_x4(64,22,0)
 ldsm_t_x4(68,22,32)
 jump120 .bf,P2
 merge_mma hmma_16816
 jump120 .next
.bf:
 merge_mma hmma_16816_bf16
.next:
 iadd_i(9,9,-16)
 iadd_i(30,30,-1)
 isetp_u_i(P0,30,0,2)
 jump120 .consumed,P0
 iadd_i(22,22,2304)
 iadd_i(23,23,32)
 jump120 .compute
.consumed:
 issue120 ctl_alu,NP1,iadd_i(22,22,-6912)
 issue120 ctl_alu,NP1,iadd_i(23,23,-96)
 isetp_u_i(P0,9,0,5)
 jump120 .loop,P0

 ; Each warp owns 32 rows of 36 floats. Scatter pairs, gather octets.
 bar_sync0
 shr_u_i(26,0,5)
 imad_i(26,26,4608,ZR)
 shr_u_i(27,1,2)
 imad_i(26,27,144,26)
 and_i(27,1,3)
 imad_i(20,27,8,26)
 imad_i(22,27,32,26)
 %assign row_id 0
 %rep 4
  %assign col_id 0
  %rep 4
   sts_64(20,72+16*(row_id/2)+2*(row_id % 2)+4*col_id,1152*row_id+32*col_id)
   %assign col_id col_id+1
  %endrep
  %assign row_id row_id+1
 %endrep
 drain_sb0
 bar_sync0
 %assign row_id 0
 %rep 4
  lds_128(56,22,1152*row_id)
  lds_128(60,22,1152*row_id+16)
  %assign col_id 0
  %rep 4
   half_float(64,40+4*row_id+col_id,0)
   half_float(65,40+4*row_id+col_id,1)
   ffma(64,56+2*col_id,10,64)
   ffma(65,57+2*col_id,10,65)
   f2fp_ab(68+col_id,65,64)
   %assign col_id col_id+1
  %endrep
  stg_128(32+2*row_id,68,0)
  %assign row_id row_id+1
 %endrep
 quit120
 SASS_END
