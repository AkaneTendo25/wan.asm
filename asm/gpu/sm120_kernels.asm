; Native Blackwell sm_120 (128-bit SASS) kernels for wan.asm.
; Core GEMM kernels: gemm_nt, gemm_fp16, gemm_w8a8_nt, quant_act_per_row_s8.
; Single parameter block ABI (PARAM_BASE = 0x380, DESC_BASE = 0x358 -> UR4).
bits 64
%ifdef MAPFILE
 [map symbols MAPFILE]
%endif
%include "gpu/sass_sm120.inc"

%define quick ctrl(2,1,7,7,0,0)
%define wait120(m) ctrl(1,1,7,7,m,0)
%define async_read(b) ctrl(2,1,b,7,0,0)
%define async_store(b) ctrl(2,1,7,b,0,0)
%define pred_ready ctrl(13,0,7,7,0,0)
%define fast(op) issue120 ctl_fast,PT,op

%macro drain_sb0 0
 %if sb_pending
  snop120 wait120(1)
  %assign sb_pending 0
 %endif
%endmacro

; Group adjacent CTAs along M. Divide the linear index by the number
; of rows left in this group using a refined reciprocal and two corrections.
; R16 = tid, R17 = lane, R18 = warp. R20..22 = M,N,K.
%macro tile_origin 3
 s2r(0,SR_CTAID_Y)
 s2r(12,SR_CTAID_X)
 s2r(16,SR_TID_X)
 movc(2,GRID_X)
 movc(3,GRID_Y)
 arg_lo(20,3)
 arg_lo(21,4)
 arg_lo(22,5)
 and_i(4,0,%1-1)
 imad_sub(5,0,1,4)
 imad(6,4,2,12)
 imad_sub(7,3,1,5)
 imin_u_i(7,7,%1)
 and_i(17,16,31)
 shr_u_i(18,16,5)
 i2f_u_rp(8,7)
 mufu_rcp(8,8)
 iadd3_i(8,8,0xffffffe,ZR)
 f2i_u_trunc(11,8)
 imad_sub(9,ZR,1,7)
 imad(9,9,11,ZR)
 movi(10,0)
 imad_hi_u(11,11,9,10)
 imad_hi_u(11,11,6,ZR)
 imad_sub(9,ZR,1,11)
 imad(6,7,9,6)
 %rep 2
  issue120 pred_ready,PT,isetp_u_r(P0,6,7,6)
  issue120 ctl_alu,P0,imad_sub(6,6,1,7)
  issue120 ctl_alu,P0,iadd3_i(11,11,1,ZR)
 %endrep
 iadd3(6,6,5,ZR)
 shl_i(%2,6,7)
 shl_i(%3,11,7)
%endmacro

; For B, exchange lane bits 3 and 4 so LDSM writes adjacent K sectors
; into each HMMA register pair. No fragment shuffles in the inner loop.
; Inputs: operand (0=A), warp rows. Outputs: R30=row, R31=K sector, R32=smem byte offset.
%macro matrix_lane 2
 %if %1
  and_i(30,17,7)
  shr_u_i(31,17,1)
  and_i(31,31,8)
  iadd3(30,30,31,ZR)
  shr_u_i(31,17,3)
  and_i(31,31,1)
  and_i(32,18,1)
  imad_i(30,32,64,30)
 %else
  and_i(30,17,15)
  shr_u_i(31,17,4)
  shr_u_i(32,18,1)
  imad_i(30,32,%2,30)
 %endif
 shr_u_i(32,30,1)
 and_i(32,32,3)
 xor_r(32,32,31)
 imad_i(32,30,4,32)
 shl_i(32,32,4)
%endmacro

; One 16x64 stripe of eight independent accumulators. The second
; K half uses a disjoint set of fragments. Keep A in the reuse cache.
%macro stripe 4-5 hmma_raw
 %assign %%j 0
 %rep 8
  %assign %%d (%1)+4*%%j
  %5(%%d,%2,(%3)+2*%%j,%%d,ctrl(1,1,7,7,(%4)*(%%j=0),0))
  %assign %%j %%j+1
 %endrep
%endmacro

; R0..63 accumulators, R64..87 and R88..111 fragment sets,
; R112..119 global pointers, R120 write lane, R121..122 read lanes,
; R125 remaining K for the producer, R123..124 tile origin.
%macro nt_setup 0
 tile_origin 16,123,124
 shr_u_i(23,16,2)
 and_i(24,16,3)
 shl_i(24,24,3)
 shr_u_i(25,16,3)
 and_i(25,25,3)
 xor_r(25,25,16)
 shl_i(120,25,4)
 %assign %%b 0
 %rep 2
  iadd3(26,23,123+%%b,ZR)
  imad(27,26,22,24)
  ptr_arg_shl 112+4*%%b,%%b,27,1
  imad_wide_i(114+4*%%b,22,128,112+4*%%b)
  isetp_u_r(2*%%b,26,20+%%b,1)
  iadd3_i(26,26,64,ZR)
  isetp_u_r(2*%%b+1,26,20+%%b,1)
  matrix_lane %%b,32
  movr(121+%%b,32)
  %assign %%b %%b+1
 %endrep
 movr(125,22)
%endmacro

; SB0 counts committed groups. SB1 protects source pointers through
; the last async read. P0..3 select full sectors or hardware zero-fill.
%macro nt_copy 1
 issue120 pred_ready,PT,isetp_s_i(P4,125,0,4)
 %rep 3
  issue120 ctl_fast,NPT,lds_32(ZR,ZR,0)
 %endrep
 %assign %%i 0
 %rep 4
  ldgsts_raw(120,112+2*%%i,(%1)*16384+4096*%%i,%%i,ctrl(4,1,7,1,0,0),P4)
  %assign %%i %%i+1
 %endrep
 ldgdepbar
 %assign sb_pending 0
 issue120 ctrl(1,1,7,7,2,0),PT,iadd3_i_cc(112,P4,112,64,ZR)
 fast(iadd3_i_cc(114,P5,114,64,ZR))
 fast(iadd3_i_cc(116,P6,116,64,ZR))
 fast(iadd3_i(125,125,-32,ZR))
 fast(iadd3_x(113,ZR,113,ZR,P4))
 fast(iadd3_x(115,ZR,115,ZR,P5))
 fast(iadd3_x(117,ZR,117,ZR,P6))
 issue120 ctrl(4,1,7,7,0,0),PT,iadd3_i_cc(118,P4,118,64,ZR)
 fast(iadd3_x(119,ZR,119,ZR,P4))
%endmacro

%macro nt_load 2
 %assign %%f 64+24*(%2)
 %assign %%i 0
 %rep 6
  ldsm_raw(%%f+4*%%i,121+(%%i>=2),(%1)*16384+1024*%%i+6144*(%%i>=2),0,async_read(2+(%2)),PT)
  %assign %%i %%i+1
 %endrep
%endmacro

%macro nt_step 1
 depbar_le1
 bar_sync0
 ; Issue the next copy while the first LDSM set is in flight.
 nt_load %1,0
 nt_copy ((%1)+2) % 3
 snop120 ctrl(1,1,7,7,12,0)
 fast(xor_i(121,121,32))
 xor_i(122,122,32)
 nt_load %1,1
 stripe 0,64,72,0
 stripe 32,68,72,0
 snop120 ctrl(1,1,7,7,12,0)
 fast(xor_i(121,121,32))
 xor_i(122,122,32)
 fast(isetp_s_i(P6,125,-64,3))
 stripe 0,88,96,0
 stripe 32,92,96,0
 jump120 .done,P6
%endmacro

; Convert the warp origin to the first accumulator pair.
%macro output_lane 3
 s2r(64+%1,SR_TID_X)
 %assign %%r 64+(%1)
 shr_u_i(%%r+1,%%r,6)
 imad_i(%%r+2,%%r+1,%1,%2)
 and_i(%%r+1,%%r,32)
 imad_i(%%r+3,%%r+1,2,%3)
 and_i(%%r+4,%%r,31)
 shr_u_i(%%r+5,%%r+4,2)
 and_i(%%r+6,%%r+4,3)
 iadd3(%%r+2,%%r+2,%%r+5,ZR)
 imad_i(%%r+3,%%r+6,2,%%r+3)
%endmacro

; Rr+2, Rr+3 = row and column. UR8 holds M. Each warp covers 64 valid columns.
%macro plain_output 2
 %assign %%i 0
 %rep (%1)/8
  %assign %%a 32*(%%i/2)+2*(%%i&1)
  issue120 pred_ready,PT,isetp_u_ur(P0,%2+2,8,6)
  issue120 quick,PT,imad(%2+7,%2+2,%2+8,%2+3)
  quit120_p P0
  %assign %%j 0
  %rep 8
   issue120 quick,PT,f2fp_ab(%%a+4*%%j,%%a+4*%%j+1,%%a+4*%%j)
   %assign %%j %%j+1
  %endrep
  ptr_arg_shl %2+10,2,%2+7,1
  fast(iadd3_i(%2+2,%2+2,8,ZR))
  %assign %%j 0
  %rep 8
   issue120 async_store(1),PT,stg_32(%2+10,%%a+4*%%j,16*%%j)
   %assign %%j %%j+1
  %endrep
  snop120 wait120(2)
  %assign %%i %%i+1
 %endrep
 quit120
%endmacro

; NT fast path requires N divisible by 128 and K divisible by 32.
; flags=128 reads a float scale instead of the gate pointer.
kernel120 gemm_nt,11,128,49152,1
 nt_setup
 nt_copy 0
 nt_copy 1
 %assign i 0
 %rep 32
  fast(clear_pair(2*i))
  %assign i i+1
 %endrep
.loop:
 nt_step 0
 nt_step 1
 nt_step 2
 jump120 .loop
.done:
 depbar_le0
 output_lane 32,123,124
 arg_lo(104,4)
 arg_lo(105,7)
 ldcu_32(8,PARAM_BASE+24)
 drain_sb0
 issue120 pred_ready,PT,isetp_u_i(P0,105,128,2)
 jump120 .adapter,P0
 plain_output 32,96

.adapter:
 ; Reuse shared storage only after every warp has drained its copies.
 ; Each warp owns 16 rows of 72 floats. Lanes read back eight columns.
 bar_sync0
 shr_u_i(64,96,5)
 imad_i(64,64,4608,ZR)
 imad_i(65,101,288,64)
 imad_i(65,102,8,65)
 shr_u_i(66,100,3)
 and_i(67,100,7)
 imad_i(68,66,288,64)
 imad_i(68,67,32,68)
 imad_sub(98,98,1,101)
 shl_i(102,102,1)
 imad_sub(99,99,1,102)
 iadd3(98,98,66,ZR)
 imad_i(99,67,8,99)
 arg_lo(69,9)
 drain_sb0
 %assign half_id 0
 %rep 2
  %assign i 0
  %rep 16
   issue120 async_store(1),PT,sts_64(65,32*half_id+2*i,32*(i/2)+2304*(i&1))
   %assign i i+1
  %endrep
  snop120 wait120(2)
  bar_sync0
  movr(71,68)
  movi(72,4)
  %assign apply_rows pc_cur
  isetp_u_ur(P0,98,8,1)
  imad(73,98,104,99)
  ptr_arg_shl 74,2,73,1
  issue120 async_read(1),P0,ldg_128(76,74,0)
  issue120 async_read(2),PT,lds_128(80,71,0)
  issue120 async_read(2),PT,lds_128(84,71,16)
  fast(iadd3_i(98,98,4,ZR))
  fast(iadd3_i(72,72,-1,ZR))
  snop120 wait120(6)
  %assign i 0
  %rep 8
   issue120 quick,PT,half_float(88+i,76+i/2,i&1)
   %assign i i+1
  %endrep
  %assign i 0
  %rep 8
   fast(ffma(80+i,80+i,69,88+i))
   %assign i i+1
  %endrep
  %assign i 0
  %rep 4
   issue120 quick,PT,f2fp_ab(76+i,81+2*i,80+2*i)
   %assign i i+1
  %endrep
  issue120 pred_ready,PT,isetp_u_i(P1,72,0,5)
  issue120 async_store(1),P0,stg_128(74,76,0)
  issue120 ctrl(4,1,7,7,2,0),PT,iadd3_i(71,71,1152,ZR)
  bra120 apply_rows,P1
  bar_sync0
  %assign half_id half_id+1
 %endrep
 quit120
 SASS_END

; General GEMM. P0/P1 transpose A/B. Each thread stages four
; 16-byte sectors of each operand, counting down K independently.
; Optional log2(element bytes). Only half operands can be transposed.
%macro operand 1-2 1
 %assign %%b %1
 %assign %%p 192+8*%%b
 %assign %%l 231+4*%%b
 %assign %%r 208+8*%%b
 %assign %%dim 20+%%b
 matrix_lane %%b,64
 %if %2
  jump120 %%trans,%%b
 %endif
 shr_u_i(23,16,2)
 iadd3(23,23,228+%%b,ZR)
 and_i(24,16,3)
 shl_i(24,24,4-%2)
 imad(25,23,22,24)
 %if %2
  ptr_arg_shl %%p,%%b,25,1
 %else
  ptr_arg_shl %%p,%%b,25,0
 %endif
 movi(226+%%b,64)
 movi(239+%%b,0)
 shr_u_i(26,16,3)
 and_i(26,26,3)
 xor_r(26,26,16)
 shl_i(224+%%b,26,4)
 xor_i(33,32,32)
 %assign %%j 0
 %rep 4
  %if %%j
   imad_wide_i(%%p+2*%%j,22,(32<<%2)*%%j,%%p)
   iadd3_i(23,23,32,ZR)
  %endif
  isetp_u_r(P2,23,%%dim,1)
  imad_sub(27,22,1,24)
  sel120(%%l+%%j,27,ZR,P2)
  iadd3_i(%%r+%%j,32,1024*%%j,ZR)
  iadd3_i(%%r+4+%%j,33,1024*%%j,ZR)
  %assign %%j %%j+1
 %endrep
 %if !%2
  %exitmacro
 %endif
 jump120 %%ready
%%trans:
 and_i(23,16,15)
 imad_i(23,23,8,228+%%b)
 shr_u_i(24,16,4)
 imad(25,24,%%dim,23)
 ptr_arg_shl %%p,%%b,25,1
 shl_i(226+%%b,%%dim,6)
 shr_u_i(239+%%b,%%dim,26)
 xor_r(26,16,24)
 shl_i(224+%%b,26,4)
 isetp_u_r(P2,23,%%dim,1)
 and_i(33,30,7)
 shr_u_i(34,30,3)
 shl_i(35,31,7)
 imad_i(35,33,16,35)
 xor_r(35,35,34)
 xor_r(35,35,33)
 shl_i(35,35,4)
 %assign %%j 0
 %rep 4
  %if %%j
   imad_wide_i(%%p+2*%%j,%%dim,16*%%j,%%p)
   iadd3_i(24,24,8,ZR)
  %endif
  imad_sub(27,22,1,24)
  sel120(%%l+%%j,27,ZR,P2)
  xor_i(%%r+%%j,35,32*%%j)
  iadd3_i(%%r+4+%%j,%%r+%%j,4096,ZR)
  %assign %%j %%j+1
 %endrep
%%ready:
%endmacro

%macro general_copy 1-2 32
 fast(isetp_s_i(P6,230,0,4))
 %assign %%b 0
 %rep 2
  %assign %%p 192+8*%%b
  %assign %%l 231+4*%%b
  %assign %%j 0
  %rep 4
   fast(isetp_s_i(2+%%j,%%l+%%j,0,4))
   %assign %%j %%j+1
  %endrep
  %assign %%j 0
  %rep 4
   fast(iadd3_i(%%l+%%j,%%l+%%j,-%2,ZR))
   %assign %%j %%j+1
  %endrep
  issue120 quick,NPT,lds_32(ZR,ZR,0)
  issue120 quick,NPT,lds_32(ZR,ZR,0)
  issue120 ctrl(5,1,7,7,0,0),NPT,lds_32(ZR,ZR,0)
  %assign %%j 0
  %rep 4
   ldgsts_raw(224+%%b,%%p+2*%%j,16384*(%1)+8192*%%b+2048*%%j,2+%%j,ctrl(4,1,7,1,0,0),P6)
   %assign %%j %%j+1
  %endrep
  %assign %%j 0
  %rep 4
   issue120 wait120(2*(%%j=0)),PT,iadd3_cc(%%p+2*%%j,2+%%j,%%p+2*%%j,226+%%b,ZR)
   %assign %%j %%j+1
  %endrep
  %assign %%j 0
  %rep 4
   fast(iadd3_x(%%p+2*%%j+1,239+%%b,%%p+2*%%j+1,ZR,2+%%j))
   %assign %%j %%j+1
  %endrep
  %assign %%b %%b+1
 %endrep
 ldgdepbar
 %assign sb_pending 0
 iadd3_i(230,230,-%2,ZR)
%endmacro

%macro general_load 2-3 1
 %assign %%i 0
 %rep 8
  %assign %%b %%i/4
  %assign %%addr 208+8*%%b+4*(%2)+(%%i&3)
  %assign %%f 128+32*(%2)+4*%%i
  %assign %%off 16384*(%1)+8192*%%b
  %if %3
   ldsm_raw(%%f,%%addr,%%off,0,async_read(2+2*(%2)+%%b),8+%%b)
   ldsm_raw(%%f,%%addr,%%off,1,async_read(2+2*(%2)+%%b),%%b)
  %else
   ldsm_raw(%%f,%%addr,%%off,0,async_read(2+2*(%2)+%%b),PT)
  %endif
  %assign %%i %%i+1
 %endrep
%endmacro

%macro general_step 1
 depbar_le1
 bar_sync0
 general_load %1,0
 general_copy ((%1)+2) % 3
 general_load %1,1
 stripe 0,128,144,12
 stripe 32,132,144,0
 stripe 64,136,144,0
 stripe 96,140,144,0
 fast(isetp_s_i(P6,230,-64,3))
 stripe 0,160,176,48
 stripe 32,164,176,0
 stripe 64,168,176,0
 stripe 96,172,176,0
 jump120 .done,P6
%endmacro

; NN=0, NT=1, TN=2. M, N and K are positive multiples of eight.
; R0..127 accumulators, R128..191 fragments, R192..207 global
; addresses, R208..225 shared offsets, R226..240 strides and bounds.
kernel120 gemm_fp16,11,248,49152,1
 tile_origin 8,228,229
 arg_lo(23,6)
 isetp_u_i(P0,23,2,2)
 isetp_u_i(P1,23,1,5)
 movr(230,22)
 operand 0
 operand 1
 general_copy 0
 general_copy 1
 %assign i 0
 %rep 64
  fast(clear_pair(2*i))
  %assign i i+1
 %endrep
.loop:
 general_step 0
 general_step 1
 general_step 2
 jump120 .loop
.done:
 depbar_le0
 output_lane 64,228,229
 arg_lo(136,4)
 arg_lo(137,7)
 ldcu_32(8,PARAM_BASE+24)
 drain_sb0
 issue120 pred_ready,PT,isetp_u_i(P0,137,0,5)
 jump120 .fused,P0
 iadd3_i(138,131,56,ZR)
 issue120 pred_ready,PT,isetp_u_r(P0,138,136,6)
 jump120 .fused,P0
 plain_output 64,128

; The conditional branches below are uniform within each warp for
; dimensions divisible by eight. P6 is reserved for pointer carries.
%macro skip_unset 2
 and_i(139,137,%1)
 issue120 pred_ready,PT,isetp_u_i(P0,139,0,2)
 jump120 %2,P0
%endmacro

; Four column predicates per group. R144..151 hold column indices.
%macro columns 1
 %assign %%j 0
 %rep 4
  issue120 quick,PT,isetp_u_r(%%j,144+4*(%1)+%%j,136,1)
  %assign %%j %%j+1
 %endrep
 snop120 pred_ready
%endmacro

; Load a bias or gate vector once for all eight rows.
%macro broadcast 1
 ptr_arg_shl 140,%1,131,2
 %assign %%g 0
 %rep 2
  columns %%g
  %assign %%j 4*%%g
  %rep 4
   issue120 async_read(1+%%g),%%j&3,ldg_64(152+2*%%j,140,32*%%j)
   %assign %%j %%j+1
  %endrep
  %assign %%g %%g+1
 %endrep
 snop120 wait120(6)
 %assign %%i 0
 %rep 128
  %assign %%v 152+2*((%%i/4)&7)+(%%i&1)
  %if %1=8
   fast(fadd(%%i,%%i,%%v))
  %else
   fast(fmul(%%i,%%i,%%v))
  %endif
  %assign %%i %%i+1
 %endrep
%endmacro

; Evaluate x * rcp(1 + exp2(t)) in groups of 16. Keep the two
; roundings of the GELU scale factors in the same order as the PTX.
%macro activation 1
 %assign %%base 0
 %rep 8
  %assign %%s 0
  %rep 9
   %assign %%i 0
   %rep 16
    %assign %%x %%base+%%i
    %assign %%t 152+%%i
    %if %%s=0 && %1=2
     fast(fmul(%%t,%%x,%%x))
    %elif %%s=1 && %1=2
     fast(fmul(%%t,%%t,%%x))
    %elif %%s=2 && %1=2
     fast(ffma_i(%%t,%%t,0x3d372713,%%x))
    %elif %%s=3 && %1=2
     fast(fmul_i(%%t,%%t,0x3f4c422a))
    %elif %%s=4
     %if %1=2
      fast(fmul_i(%%t,%%t,0xc038aa3b))
     %else
      fast(fmul_i(%%t,%%x,0xbfb8aa3b))
     %endif
    %elif %%s=5
     issue120 async_read(1+%%i/4),PT,mufu_ex2(%%t,%%t)
    %elif %%s=6
     issue120 wait120((2<<(%%i/4))*((%%i&3)=0)),PT,fadd_i(%%t,%%t,0x3f800000)
    %elif %%s=7
     issue120 async_read(1+%%i/4),PT,mufu_rcp(%%t,%%t)
    %elif %%s=8
     issue120 wait120((2<<(%%i/4))*((%%i&3)=0)),PT,fmul(%%x,%%x,%%t)
    %endif
    %assign %%i %%i+1
   %endrep
   %assign %%s %%s+1
  %endrep
  %assign %%base %%base+16
 %endrep
%endmacro

%macro fused_output 0-2 1,0
.fused:
 issue120 pred_ready,PT,isetp_u_r(P0,131,136,6)
 quit120_p P0
 %assign j 0
 %rep 8
  fast(iadd3_i(144+j,131,8*j,ZR))
  %assign j j+1
 %endrep
 skip_unset 1,.gelu
 broadcast 8
.gelu:
 skip_unset 2,.silu
 activation 2
.silu:
 skip_unset 4,.gate
 activation 4
.gate:
 skip_unset 8,.residual
 broadcast 9
.residual:
 ; Either gate or explicit residual requests the FP16 skip input.
 and_i(139,137,24)
 isetp_u_i(P4,139,0,2)
 and_i(139,137,32)
 isetp_u_i(P5,139,0,5)
 %assign row 0
 %rep 8
  %assign acc 32*(row/2)+2*(row&1)
  issue120 pred_ready,PT,isetp_u_ur(P0,130,8,6)
  quit120_p P0
  imad(135,130,136,131)
  iadd3_i(130,130,8,ZR)
  jump120 .store%+row,P4
  ptr_arg_shl 140,10,135,1
  %assign g 0
  %rep 2
   columns g
   %assign j 4*g
   %rep 4
    issue120 async_read(1+g),j&3,ldg_32(152+j,140,16*j)
    %assign j j+1
   %endrep
   %assign g g+1
  %endrep
  snop120 wait120(6)
  %assign j 0
  %rep 16
   issue120 quick,PT,half_float(160+j,152+j/2,j&1)
   %assign j j+1
  %endrep
  %assign j 0
  %rep 16
   %assign x acc+4*(j/2)+(j&1)
   fast(fadd(x,x,160+j))
   %assign j j+1
  %endrep
.store%+row:
  jump120 .wide%+row,P5
  %assign j 0
  %rep 8
   issue120 quick,PT,f2fp_ab(acc+4*j,acc+4*j+1,acc+4*j)
   %assign j j+1
  %endrep
  %assign width 1
  %rep 2
   %if width=2
.wide%+row:
   %endif
   ptr_arg_shl 140,2,135,width
   %if %2 && width=2
    nv_accumulate_row row,acc
   %endif
   %assign g 0
   %rep 2
    columns g
    %assign j 4*g
    %rep 4
     %if width=1
      issue120 async_store(1+g),j&3,stg_32(140,acc+4*j,16*j)
     %else
      issue120 async_store(1+g),j&3,stg_64(140,acc+4*j,32*j)
     %endif
     %assign j j+1
    %endrep
    %assign g g+1
   %endrep
   %if width=1
    jump120 .next%+row
   %endif
   %assign width width+1
  %endrep
.next%+row:
  snop120 wait120(6)
  %assign row row+1
 %endrep
 quit120
 %if %1
  SASS_END
 %endif
%endmacro
 fused_output

; Each stage contains two K32 fragments. SB2/3 guard the first A/B
; pair, SB4/5 the second. R230 is two stages ahead of the consumer
; on entry and three ahead after general_copy.
%macro int8_step 1
 depbar_le1
 bar_sync0
 general_load %1,0,0
 general_copy ((%1)+2) % 3,64
 general_load %1,1,0
 stripe 0,128,144,12,imma_raw
 stripe 32,132,144,0,imma_raw
 stripe 64,136,144,0,imma_raw
 stripe 96,140,144,0,imma_raw
 fast(isetp_s_i(P6,230,-128,3))
 stripe 0,160,176,48,imma_raw
 stripe 32,164,176,0,imma_raw
 stripe 64,168,176,0,imma_raw
 stripe 96,172,176,0,imma_raw
 jump120 .done,P6
%endmacro

; R168..175 hold one scale per row. Overlap both scale loads with
; conversion, then round the row product before applying sw.
%macro dequantize 0
 ptr_arg_shl 140,11,130,2
 ptr_arg_shl 142,12,131,2
 %assign j 0
 %rep 8
  fast(iadd3_i(144+j,131,8*j,ZR))
  fast(iadd3_i(176+j,130,8*j,ZR))
  %assign j j+1
 %endrep
 %assign g 0
 %rep 2
  %assign j 4*g
  %rep 4
   issue120 quick,PT,isetp_u_ur(j&3,176+j,8,1)
   %assign j j+1
  %endrep
  snop120 pred_ready
  %assign j 4*g
  %rep 4
   issue120 async_read(1+g),j&3,ldg_32(168+j,140,32*j)
   %assign j j+1
  %endrep
  columns g
  %assign j 4*g
  %rep 4
   issue120 async_read(3+g),j&3,ldg_64(152+2*j,142,32*j)
   %assign j j+1
  %endrep
  %assign g g+1
 %endrep
 %assign i 0
 %rep 128
  fast(i2fp_s32(i,i))
  %assign i i+1
 %endrep
 snop120 wait120(6)
 %assign i 0
 %rep 128
  fast(fmul(i,i,168+2*(i/32)+((i/2)&1)))
  %assign i i+1
 %endrep
 snop120 wait120(24)
 %assign i 0
 %rep 128
  fast(fmul(i,i,152+2*((i/4)&7)+(i&1)))
  %assign i i+1
 %endrep
%endmacro

; NT signed bytes, M/N multiples of 8, K a multiple of 16.
kernel120 gemm_w8a8_nt,13,248,49152,1
 tile_origin 8,228,229
 movr(230,22)
 operand 0,0
 operand 1,0
 general_copy 0,64
 general_copy 1,64
 %assign i 0
 %rep 64
  fast(clear_pair(2*i))
  %assign i i+1
 %endrep
.loop:
 int8_step 0
 int8_step 1
 int8_step 2
 jump120 .loop
.done:
 depbar_le0
 output_lane 64,228,229
 arg_lo(136,4)
 arg_lo(137,7)
 ldcu_32(8,PARAM_BASE+24)
 drain_sb0
 dequantize
 fused_output

; Per-row symmetric INT8 activation quantization.
; Grid (M, 1, 1), block 256 threads (8 warps), 32 bytes shared memory.
; Slots: [0]=*X (fp16), [1]=*Q (s8), [2]=*scale (f32), [3]=K (u32).
; Vectorized 8xFP16->8xS8 fast path when K%8==0 and pointers aligned; exact scalar fallback.
kernel120 quant_act_per_row_s8,4,40,32,1
 s2r(0,SR_TID_X)          ; R0 = tid
 and_i(1,0,31)            ; R1 = lane
 shr_u_i(2,0,5)           ; R2 = warp
 s2r(3,SR_CTAID_X)        ; R3 = row
 arg_lo(4,3)              ; R4 = K
 imad(5,3,4,ZR)           ; R5 = row * K
 movr(6,ZR)               ; R6 = amax = 0.0f
 ; Check vector fast path: (K & 7) == 0 && (X_lo & 15) == 0 && (Q_lo & 7) == 0
 arg_lo(16,0)
 arg_lo(17,1)
 and_i(16,16,15)
 and_i(17,17,7)
 or_r(16,16,17)
 and_i(17,4,7)
 or_r(16,16,17)
 isetp_u_i(P5,16,0,2)     ; P5 = vectorized_ok
 jump120 .scalar_pass0,NP5

 ; Vectorized Pass 0: 8 FP16s (128-bit load) per thread per step (uniform loop, zero divergence)
 shr_u_i(19,4,3)          ; R19 = K / 8
 imad(20,3,19,ZR)         ; R20 = row * (K/8)
 movi(21,0)               ; R21 = base = 0
.vec_pass0:
 isetp_u_r(P0,21,19,6)    ; uniform: base >= K/8?
 jump120 .reduce,P0
 iadd3(7,21,0,ZR)         ; i8 = base + tid
 isetp_u_r(P1,7,19,1)     ; P1 = (i8 < K/8)
 iadd3(8,20,7,ZR)         ; j8 = row*(K/8) + i8
 ptr_arg_shl 10,0,8,4     ; R10..11 = X + 16*j8
 movr(24,ZR)
 movr(25,ZR)
 movr(26,ZR)
 movr(27,ZR)
 issue120 ctl_slow,P1,ldg_128(24,10,0)
 snop120 wait120(1)
 %assign sb_pending 0
 %assign k 0
 %rep 8
  half_float(12,24+k/2,k&1)
  fabs(13,12)
  fmax(6,6,13)
  %assign k k+1
 %endrep
 iadd3_i(21,21,256,ZR)
 jump120 .vec_pass0

.scalar_pass0:
 movi(21,0)               ; R21 = base = 0
.sp0_loop:
 isetp_u_r(P0,21,4,6)     ; uniform: base >= K?
 jump120 .reduce,P0
 iadd3(7,21,0,ZR)         ; i = base + tid
 isetp_u_r(P1,7,4,1)      ; P1 = (i < K)
 iadd3(8,5,7,ZR)
 ptr_arg_shl 10,0,8,1
 movr(9,ZR)
 issue120 ctl_slow,P1,ldg_u16(9,10,0)
 snop120 wait120(1)
 %assign sb_pending 0
 half_float(12,9,0)
 fabs(13,12)
 fmax(6,6,13)
 iadd3_i(21,21,256,ZR)
 jump120 .sp0_loop

.reduce:
 %assign x 16
 %rep 5
  shfl_bfly(13,6,x)
  fmax(6,6,13)
  %assign x x/2
 %endrep
 shl_i(16,2,2)
 isetp_u_i(P0,1,0,2)
 issue120 ctl_store,P0,sts_32(16,6,0)
 snop120 wait120(1)
 %assign sb_pending 0
 bar_sync0
 and_i(16,1,7)
 shl_i(16,16,2)
 lds_32(6,16,0)
 %assign x 4
 %rep 3
  shfl_bfly(13,6,x)
  fmax(6,6,13)
  %assign x x/2
 %endrep

 ; scale = (amax == 0.0) ? 1.0 : (amax / 127.0) with IEEE NR refinement
 fli(13,0.007874015748031496)
 fmul(14,6,13)
 fli(16,-127.0)
 ffma(16,16,14,6)
 ffma(14,16,13,14)
 fsetp_i(P0,6,0x00000000,2)
 fli(17,1.0)
 fsel(14,17,14,P0)
 ; inv_scale = rcp.rn.f32(scale) via MUFU.RCP + 1 Newton-Raphson step
 mufu_rcp(15,14)
 fneg(16,14)
 ffma(16,16,15,17)
 ffma(15,15,16,15)
 ; Thread 0 writes scale[row]
 isetp_u_i(P0,0,0,2)
 ptr_arg_shl 10,2,3,2
 issue120 ctl_store,P0,stg_32(10,14,0)
 snop120 wait120(1)
 %assign sb_pending 0

 jump120 .scalar_pass1,NP5
 movi(21,0)
.vec_pass1:
 isetp_u_r(P0,21,19,6)
 jump120 .done,P0
 iadd3(7,21,0,ZR)
 isetp_u_r(P1,7,19,1)
 iadd3(8,20,7,ZR)
 ptr_arg_shl 10,0,8,4
 movr(24,ZR)
 movr(25,ZR)
 movr(26,ZR)
 movr(27,ZR)
 issue120 ctl_slow,P1,ldg_128(24,10,0)
 snop120 wait120(1)
 %assign sb_pending 0
 %assign k 0
 %rep 8
  half_float(12,24+k/2,k&1)
  fmul(13,12,15)
  f2i_s_rni(30+k,13)
  imin_s_i(30+k,30+k,127)
  imax_s_i(30+k,30+k,-127)
  %assign k k+1
 %endrep
 ; Pack 8 signed bytes R30..37 -> R28..29 (little-endian)
 prmt_i(16,30,0x0040,31)
 prmt_i(17,32,0x0040,33)
 prmt_i(28,16,0x5410,17)
 prmt_i(16,34,0x0040,35)
 prmt_i(17,36,0x0040,37)
 prmt_i(29,16,0x5410,17)
 ptr_arg_shl 10,1,8,3
 issue120 ctl_store,P1,stg_64(10,28,0)
 snop120 wait120(1)
 %assign sb_pending 0
 iadd3_i(21,21,256,ZR)
 jump120 .vec_pass1

.scalar_pass1:
 movi(21,0)
.sp1_loop:
 isetp_u_r(P0,21,4,6)
 jump120 .done,P0
 iadd3(7,21,0,ZR)
 isetp_u_r(P1,7,4,1)
 iadd3(8,5,7,ZR)
 ptr_arg_shl 10,0,8,1
 movr(9,ZR)
 issue120 ctl_slow,P1,ldg_u16(9,10,0)
 snop120 wait120(1)
 %assign sb_pending 0
 half_float(12,9,0)
 fmul(13,12,15)
 f2i_s_rni(18,13)
 imin_s_i(18,18,127)
 imax_s_i(18,18,-127)
 ptr_arg_shl 10,1,8,0
 issue120 ctl_store,P1,stg_u8(10,18,0)
 snop120 wait120(1)
 %assign sb_pending 0
 iadd3_i(21,21,256,ZR)
 jump120 .sp1_loop

.done:
 quit120
 SASS_END

; =============================================================================
; Blackwell MXFP4 (quant_act_mxfp4 + 128x128 pipelined gemm_mxfp4_nt)
; =============================================================================

; Grid (rows, 2*ceil(K/64)), block 32 threads (1 warp = one 32-element UE8M0 block).
; Slots: [0]=*x (fp16), [1]=*q (u8 packed e2m1x2), [2]=*s (u8 ue8m0), [3]=K (u32).
kernel120 quant_act_mxfp4,4,24,0,0
 s2r(0,SR_CTAID_X)        ; R0 = row
 s2r(1,SR_CTAID_Y)        ; R1 = block
 s2r(2,SR_TID_X)          ; R2 = lane (0..31)
 movc(3,GRID_Y)           ; R3 = nblocks = 2*ceil(K/64)
 arg_lo(4,3)              ; R4 = K
 imad(5,0,3,1)            ; R5 = j = row*nblocks + block
 imad_i(6,1,32,2)         ; R6 = i = block*32 + lane
 isetp_u_r(P0,6,4,1)      ; P0 = (i < K)
 imad(7,0,4,6)            ; R7 = row*K + i
 ptr_arg_shl 8,0,7,1      ; R8..9 = x + 2*(row*K + i)
 movr(10,ZR)
 issue120 ctl_slow,P0,ldg_u16(10,8,0)
 snop120 wait120(1)
 %assign sb_pending 0
 half_float(11,10,0)      ; R11 = a (fp32)
 fabs(12,11)              ; R12 = peak
 %assign x 16
 %rep 5
  shfl_bfly(13,12,x)
  fmax(12,12,13)
  %assign x x/2
 %endrep
 shr_u_i(14,12,23)        ; R14 = e = peak_bits >> 23
 isetp_u_i(P0,14,0,5)     ; P0 = (e != 0)
 iadd3_i(15,14,-2,ZR)     ; R15 = e - 2
 sel120_i(14,15,127,P0)   ; R14 = (e != 0) ? (e - 2) : 127
 ptr_arg_shl 8,2,5,0      ; R8..9 = s + j
 isetp_u_i(P0,2,0,2)      ; P0 = (lane == 0)
 issue120 ctl_store,P0,stg_u8(8,14,0)
 snop120 wait120(1)
 %assign sb_pending 0
 movi(15,254)
 imad_sub(15,15,1,14)     ; R15 = 254 - e
 shl_i(15,15,23)          ; R15 = 2^(127 - e) in fp32
 fmul(11,11,15)           ; R11 = a * inv_scale
 shfl_bfly(13,11,1)       ; R13 = b (neighbor lane)
 and_i(15,2,1)
 isetp_u_i(P0,15,0,2)     ; P0 = ((lane & 1) == 0)
 f2fp_e2m1(16,13,11)      ; R16 = pack(hi=b, lo=a)
 shr_u_i(17,2,1)          ; R17 = lane >> 1
 imad_i(17,5,16,17)       ; R17 = j*16 + (lane >> 1)
 ptr_arg_shl 8,1,17,0     ; R8..9 = q + j*16 + (lane >> 1)
 issue120 ctl_store,P0,stg_u8(8,16,0)
 snop120 wait120(1)
 %assign sb_pending 0
 quit120
 SASS_END

; 128x128 3-stage pipelined Blackwell MXFP4 GEMM (OMMA.SF.16864.F32.E2M1.E2M1.E8).
; Grid (ceil(N/128), ceil(M/128)), block 128 threads (4 warps), 48 KiB SMEM.
; Supports arbitrary M, N, K >= 1 (including odd N tail & odd K_blocks) and all flags.
; Persistent loop predicates: P0 = ((lane&2)==0) A-scale loader, P1 = ((lane&3)==0) B-scale loader.
; Registers:
;   R0..127   accumulators (4 A-stripes x 8 B-stripes x 4 fp32)
;   R128..191 ping-pong LDSM fragments (128..159 half 0, 160..191 half 1)
;   R192..207 8 global data pointers (4 A + 4 B)
;   R208..209 LDSM read base offsets (A, B; XOR 32 between half 0 and half 1)
;   R210      LDGSTS write offset
;   R211      k_bytes_left (producer)
;   R212      k_rem_lane (stride_bytes - (tid&3)*16)
;   R213      k_scale_left (K_blocks remaining for consumer)
;   R214      row_valid_bits (bits 0..3 = A rows < M, bits 4..7 = B rows < N)
;   R215      packed tile origin: (m0>>7) | ((n0>>7)<<16)
;   R216..223 4 A-scale 64-bit pointers (clamped to M-1)
;   R224..239 8 B-scale 64-bit pointers (clamped to N-1)
;   R240..243 sa0..sa3 (current half A UE8M0 scale pairs)
;   R244..251 sb0..sb7 (current half B UE8M0 scale pairs)

%macro mxfp4_copy 1
 fast(isetp_s_i(P6,211,0,4))
 issue120 pred_ready,PT,isetp_s_i(P2,212,0,4)
 sel120(244,214,ZR,P2)
 %assign %%b 0
 %rep 2
  %assign %%p 192+8*%%b
  fast(and_i(240,244,1<<(4*%%b+0)))
  fast(and_i(241,244,1<<(4*%%b+1)))
  fast(and_i(242,244,1<<(4*%%b+2)))
  issue120 ctrl(4,1,7,7,0,0),PT,and_i(243,244,1<<(4*%%b+3))
  fast(isetp_u_i(P2,240,0,5))
  fast(isetp_u_i(P3,241,0,5))
  fast(isetp_u_i(P4,242,0,5))
  issue120 pred_ready,PT,isetp_u_i(P5,243,0,5)
  %assign %%j 0
  %rep 4
   ldgsts_raw(210,%%p+2*%%j,16384*(%1)+8192*%%b+2048*%%j,2+%%j,ctrl(4,1,7,1,0,0),P6)
   %assign %%j %%j+1
  %endrep
  %assign %%j 0
  %rep 4
   issue120 wait120(2*(%%j=0)),PT,iadd3_i_cc(%%p+2*%%j,2+%%j,%%p+2*%%j,64,ZR)
   %assign %%j %%j+1
  %endrep
  %assign %%j 0
  %rep 4
   fast(iadd3_x(%%p+2*%%j+1,ZR,%%p+2*%%j+1,ZR,2+%%j))
   %assign %%j %%j+1
  %endrep
  %assign %%b %%b+1
 %endrep
 ldgdepbar
 %assign sb_pending 0
 fast(iadd3_i(211,211,-64,ZR))
 iadd3_i(212,212,-64,ZR)
%endmacro

%macro mxfp4_load 2
 %assign %%i 0
 %rep 8
  %assign %%b %%i/4
  %assign %%f 128+32*(%2)+4*%%i
  %assign %%off 16384*(%1)+8192*%%b+1024*(%%i&3)
  ldsm_raw(%%f,208+%%b,%%off,0,async_read(2+2*(%2)+%%b),PT)
  %assign %%i %%i+1
 %endrep
%endmacro

%macro mxfp4_load_scales 1
 %assign %%s 0
 %rep 4
  issue120 async_read(1),P0,fp4_scale_load(240+%%s,216+2*%%s,%1)
  %assign %%s %%s+1
 %endrep
 %assign %%j 0
 %rep 8
  issue120 async_read(1),P1,fp4_scale_load(244+%%j,224+2*%%j,%1)
  %assign %%j %%j+1
 %endrep
%endmacro

%macro mxfp4_advance_scales 0
 %assign %%g 0
 %rep 3
  %assign %%j 0
  %rep 4
   %assign %%r 216+8*%%g+2*%%j
   issue120 quick,PT,iadd3_i_cc(%%r,2+%%j,%%r,4<<nv_format,ZR)
   %assign %%j %%j+1
  %endrep
  %assign %%j 0
  %rep 4
   %assign %%r 216+8*%%g+2*%%j
   fast(iadd3_x(%%r+1,ZR,%%r+1,ZR,2+%%j))
   %assign %%j %%j+1
  %endrep
  %assign %%g %%g+1
 %endrep
%endmacro

%macro omma_stripe 6
 %assign %%j 0
 %rep 8
  %assign %%d (%1)+4*%%j
  fp4_mma(%%d,%2,(%3)+2*%%j,%%d,%5,(%6)+%%j,ctrl(1,1,7,7,(%4)*(%%j=0),0))
  %assign %%j %%j+1
 %endrep
%endmacro

%macro mxfp4_step 1
 depbar_le1
 bar_sync0
 mxfp4_load %1,0
 mxfp4_copy ((%1)+2) % 3
 snop120 wait120(12)
 fast(xor_i(208,208,32))
 xor_i(209,209,32)
 mxfp4_load_scales 0
 mxfp4_load %1,1
 omma_stripe 0,128,144,2,240,244
 omma_stripe 32,132,144,0,241,244
 omma_stripe 64,136,144,0,242,244
 omma_stripe 96,140,144,0,243,244
 iadd3_i(213,213,-1,ZR)
 issue120 pred_ready,PT,isetp_s_i(P6,213,0,3)
 jump120 .done,P6
 mxfp4_load_scales (2<<nv_format)
 omma_stripe 0,160,176,50,240,244
 fast(xor_i(208,208,32))
 fast(xor_i(209,209,32))
 omma_stripe 32,164,176,0,241,244
 omma_stripe 64,168,176,0,242,244
 omma_stripe 96,172,176,0,243,244
 mxfp4_advance_scales
 iadd3_i(213,213,-1,ZR)
 issue120 pred_ready,PT,isetp_s_i(P6,213,0,3)
 jump120 .done,P6
%endmacro

; Shared 128x128 pipeline, parameterized by log2(scale bytes / 2).
%macro fp4_gemm 1
 %assign nv_format %1
 %if nv_format
  %define fp4_scale_load(d,a,o) ldg_32(d,a,o)
  %define fp4_mma(d,a,b,c,sa,sb,ctl) omma_ue4m3_raw(d,a,b,c,sa,sb,ctl)
 %else
  %define fp4_scale_load(d,a,o) ldg_u16(d,a,o)
  %define fp4_mma(d,a,b,c,sa,sb,ctl) omma_raw(d,a,b,c,sa,sb,ctl)
 %endif
 tile_origin 8,248,249
 shl_i(215,11,16)
 or_r(215,215,6)          ; R215 = (m0>>7) | ((n0>>7)<<16)
 iadd3_i(213,22,63,ZR)
 shr_u_i(213,213,6)       ; R213 = K_blocks = ceil(K/64)
 shl_i(22,213,5)          ; R22  = stride_bytes = K_blocks * 32
 shl_i(19,213,1+nv_format) ; two MX or four NV scale bytes per K64
 movr(211,22)             ; R211 = k_bytes_left
 shr_u_i(26,16,3)
 and_i(26,26,3)
 xor_r(26,26,16)
 shl_i(210,26,4)          ; R210 = smem_wr
 and_i(24,16,3)
 shl_i(24,24,4)           ; R24  = (tid&3)*16
 imad_sub(212,22,1,24)    ; R212 = k_rem_lane = stride_bytes - col_bytes
 movi(214,0)
 %assign b 0
 %rep 2
  matrix_lane b,64
  movr(208+b,32)
  shr_u_i(23,16,2)
  iadd3(23,23,248+b,ZR)
  imad(25,23,22,24)
  ptr_arg_shl 192+8*b,b,25,0
  %assign j 0
  %rep 4
   %if j
    imad_wide_i(192+8*b+2*j,22,32*j,192+8*b)
    iadd3_i(23,23,32,ZR)
   %endif
   isetp_u_r(P2,23,20+b,1)
   or_i(27,214,1<<(4*b+j))
   sel120(214,27,214,P2)
   %assign j j+1
  %endrep
  %assign b b+1
 %endrep
 ; Scale pointers: A (ps0..ps3 -> R216..223) and B (pt0..pt7 -> R224..239), clamped to M-1 / N-1
 shr_u_i(23,17,2)         ; R23 = quad (0..7)
 and_i(24,17,1)
 shl_i(24,24,3)           ; R24 = (lane&1)*8
 shr_u_i(25,18,1)
 imad_i(25,25,64,248)
 iadd3(25,25,23,24)       ; R25 = m_warp + quad + 8*(lane&1)
 iadd3_i(26,20,-1,ZR)     ; R26 = M - 1
 %assign s 0
 %rep 4
  iadd3_i(27,25,16*s,ZR)
  imin_u_r(27,27,26)
  imad(28,27,19,ZR)
  ptr_arg_shl 216+2*s,11,28,0
  %assign s s+1
 %endrep
 and_i(25,18,1)
 imad_i(25,25,64,249)
 iadd3(25,25,23,ZR)       ; R25 = n_warp + quad
 iadd3_i(26,21,-1,ZR)     ; R26 = N - 1
 %assign j 0
 %rep 8
  iadd3_i(27,25,8*j,ZR)
  imin_u_r(27,27,26)
  imad(28,27,19,ZR)
  ptr_arg_shl 224+2*j,12,28,0
  %assign j j+1
 %endrep
 ; Persistent predicates P0/P1 for scale loads
 and_i(27,17,2)
 isetp_u_i(P0,27,0,2)
 and_i(27,17,3)
 isetp_u_i(P1,27,0,2)
 %assign i 0
 %rep 6
  fast(clear_pair(240+2*i))
  %assign i i+1
 %endrep
 mxfp4_copy 0
 mxfp4_copy 1
 %assign i 0
 %rep 64
  fast(clear_pair(2*i))
  %assign i i+1
 %endrep
.loop:
 mxfp4_step 0
 mxfp4_step 1
 mxfp4_step 2
 jump120 .loop
.done:
 depbar_le0
 %if nv_format
  nv_alpha 180,13,182
  nv_alpha 181,14,182
  fmul(180,180,181)
  %assign i 0
  %rep 128
   fast(fmul(i,i,180))
   %assign i i+1
  %endrep
 %endif
 and_i(250,215,0xffff)
 shl_i(250,250,7)         ; R250 = m0
 shr_u_i(251,215,16)
 shl_i(251,251,7)         ; R251 = n0
 output_lane 64,250,251
 arg_lo(136,4)
 arg_lo(137,7)
 ldcu_32(8,PARAM_BASE+24)
 drain_sb0
 and_i(138,136,1)
 issue120 pred_ready,PT,isetp_u_i(P0,138,0,5)
 jump120 .odd_n,P0
 %if nv_format
  ; Half accumulation uses the scalar path to round only once.
  and_i(138,137,96)
  isetp_u_i(P0,138,64,2)
  jump120 .odd_n,P0
 %endif
 issue120 pred_ready,PT,isetp_u_i(P0,137,0,5)
 jump120 .fused,P0
 and_i(138,128,32)
 imad_i(138,138,2,251)
 iadd3_i(138,138,64,ZR)
 issue120 pred_ready,PT,isetp_u_r(P0,138,136,4)
 jump120 .fused,P0
 plain_output 64,128
 fused_output 0,%1

; Arbitrary odd-N epilogue (via SMEM stash, 4 passes x 16 rows x 64 cols = 16 KiB across 4 warps).
.odd_n:
 bar_sync0
 shr_u_i(140,128,5)       ; R140 = warp (0..3)
 shl_i(141,140,12)        ; R141 = smem_warp = warp * 4096
 shr_u_i(142,128,6)
 imad_i(142,142,64,250)   ; R142 = m_warp
 and_i(143,128,32)
 imad_i(143,143,2,251)    ; R143 = n_warp
 imad_i(146,133,256,141)
 imad_i(146,134,8,146)    ; R146 = smem_warp + quad*256 + qlane*8
 %assign pass 0
 %rep 4
  %assign j 0
  %rep 8
   issue120 async_store(1),PT,sts_64(146,32*pass+4*j,32*j)
   issue120 async_store(1),PT,sts_64(146,32*pass+4*j+2,2048+32*j)
   %assign j j+1
  %endrep
  snop120 wait120(2)
  bar_sync0
  movr(150,132)           ; R150 = idx = lane (0..31)
  movi(151,32)            ; R151 = 32 iterations -> 1024 elems per warp
.odd_loop%+pass:
  shr_u_i(152,150,6)      ; r_loc (0..15)
  and_i(153,150,63)       ; c_loc (0..63)
  iadd3_i(154,152,16*pass,142) ; r_g
  iadd3(155,153,143,ZR)        ; c_g
  isetp_u_ur(P0,154,8,1)       ; r_g < M
  isetp_u_r(P1,155,136,1)      ; c_g < N
  pand120(P0,P0,P1)            ; P0 = valid
  shl_i(156,150,2)
  iadd3(156,156,141,ZR)
  lds_32(160,156,0)            ; R160 = val
  ; flags & 1: bias
  and_i(157,137,1)
  isetp_u_i(P2,157,0,2)
  jump120 .odd_gelu%+pass,P2
  ptr_arg_shl 162,8,155,2
  movr(164,ZR)
  issue120 async_read(1),P0,ldg_32(164,162,0)
  snop120 wait120(2)
  fadd(160,160,164)
.odd_gelu%+pass:
  and_i(157,137,2)
  isetp_u_i(P2,157,0,2)
  jump120 .odd_silu%+pass,P2
  fmul(164,160,160)
  fmul(164,164,160)
  ffma_i(164,164,0x3d372713,160)
  fmul_i(164,164,0x3f4c422a)
  fmul_i(164,164,0xc038aa3b)
  mufu_ex2(164,164)
  fadd_i(164,164,0x3f800000)
  mufu_rcp(164,164)
  fmul(160,160,164)
.odd_silu%+pass:
  and_i(157,137,4)
  isetp_u_i(P2,157,0,2)
  jump120 .odd_gate%+pass,P2
  fmul_i(164,160,0xbfb8aa3b)
  mufu_ex2(164,164)
  fadd_i(164,164,0x3f800000)
  mufu_rcp(164,164)
  fmul(160,160,164)
.odd_gate%+pass:
  and_i(157,137,8)
  isetp_u_i(P2,157,0,2)
  jump120 .odd_res%+pass,P2
  ptr_arg_shl 162,9,155,2
  movr(164,ZR)
  issue120 async_read(1),P0,ldg_32(164,162,0)
  snop120 wait120(2)
  fmul(160,160,164)
.odd_res%+pass:
  imad(158,154,136,155)        ; R158 = r_g*N + c_g
  and_i(157,137,24)
  isetp_u_i(P2,157,0,2)
  jump120 .odd_store%+pass,P2
  ptr_arg_shl 162,10,158,1
  movr(164,ZR)
  issue120 async_read(1),P0,ldg_u16(164,162,0)
  snop120 wait120(2)
  half_float(164,164,0)
  fadd(160,160,164)
.odd_store%+pass:
  and_i(157,137,32)
  isetp_u_i(P2,157,0,5)
  jump120 .odd_fp32%+pass,P2
  %if nv_format
   ptr_arg_shl 162,2,158,1
   nv_add_old 1
   f2fp_ab(164,ZR,160)
  %else
   f2fp_ab(164,ZR,160)
   ptr_arg_shl 162,2,158,1
  %endif
  issue120 async_store(1),P0,stg_u16(162,164,0)
  snop120 wait120(2)
  jump120 .odd_next%+pass
.odd_fp32%+pass:
  ptr_arg_shl 162,2,158,2
  %if nv_format
   nv_add_old 2
  %endif
  issue120 async_store(1),P0,stg_32(162,160,0)
  snop120 wait120(2)
.odd_next%+pass:
  iadd3_i(150,150,32,ZR)
  iadd3_i(151,151,-1,ZR)
  isetp_u_i(P2,151,0,5)
  jump120 .odd_loop%+pass,P2
  bar_sync0
  %assign pass pass+1
 %endrep
 quit120
 SASS_END
 %undef fp4_mma
 %undef fp4_scale_load
%endmacro

kernel120 gemm_mxfp4_nt,13,255,49152,1
 fp4_gemm 0
%include "gpu/sm120_nvfp4_kernels.asm"

; =============================================================================
; FlashAttention + SageAttention (4 kernels)
;   flash_attn_fwd, smooth_k, sage_quant, sage_attn_fwd
; =============================================================================

; Exact unsigned 32-bit divmod: q = n / d, r = n % d (d >= 1).
; Args: dst_q (MUST be odd; dst_q-1 clobbered as zero low word), dst_r, src_n, src_d, tmp0, tmp1
%macro udivmod_u32 6
 %if ((%1) & 1) == 0
  %error "udivmod_u32: dst_q must be odd (dst_q-1 is zero low word)"
 %endif
 %if (%1) == (%3) || (%1) == (%4) || ((%1)-1) == (%3) || ((%1)-1) == (%4)
  %error "udivmod_u32: dst_q / dst_q-1 cannot alias src_n or src_d"
 %endif
 i2f_u_rp(%5,%4)
 mufu_rcp(%5,%5)
 iadd3_i(%5,%5,0xffffffe,ZR)
 f2i_u_trunc(%1,%5)
 imad_sub(%6,ZR,1,%4)
 imad(%6,%6,%1,ZR)
 movi((%1)-1,0)
 imad_hi_u(%1,%1,%6,(%1)-1)
 imad_hi_u(%1,%1,%3,ZR)
 imad_sub(%6,ZR,1,%1)
 imad(%2,%4,%6,%3)
 %rep 2
  issue120 pred_ready,PT,isetp_u_r(P0,%2,%4,6)
  issue120 ctl_alu,P0,imad_sub(%2,%2,1,%4)
  issue120 ctl_alu,P0,iadd3_i(%1,%1,1,ZR)
 %endrep
%endmacro

; Flash attention, grid (ceil(Sq/64), H), four warps of 16 queries.
; Slots: [0]=Q, [1]=K, [2]=V, [3]=O, [4]=LSE, [5]=Sq, [6]=Sk, [7]=H, [8]=D, [9]=scale.
; Registers: R0..63 O, R64..95 Q, R96..127 S/P, R128..159 ping-pong LDSM,
; R160..175 swizzled K/V read addresses, R176..179 m0/m1/l0/l1, R180 scale,
; R181 pitch, R182 qid, R183 col, R184 head, R185 keys_left, R186 copy_rows_left,
; R187 smem_wr, R189 tile_stride, R190 keys_left_lane, R192..223 K/V ptrs.
; Persistent predicate P5 = (D == 128).
%macro attention_setup 0
 s2r(96,SR_TID_X)
 s2r(97,SR_CTAID_X)
 s2r(184,SR_CTAID_Y)
 arg_lo(98,7)
 arg_lo(99,8)
 arg_lo(185,6)
 arg_lo(180,9)
 imad(181,98,99,ZR)
 imad(100,184,99,ZR)
 isetp_u_i(P5,99,128,2)
 and_i(183,96,3)
 shr_u_i(101,96,5)
 shr_u_i(102,96,2)
 and_i(102,102,7)
 imad_i(182,97,64,102)
 imad_i(182,101,16,182)
 imad_i(103,183,2,100)
 imad(104,182,181,103)
 imad_i(105,181,8,104)
 ptr_arg_shl 106,0,104,1
 ptr_arg_shl 108,0,105,1
 iadd3_i(110,182,8,ZR)
 ldcu_32(8,PARAM_BASE+40)
 drain_sb0
 isetp_u_ur(P0,182,8,1)
 isetp_u_ur(P1,110,8,1)
 %assign %%i 0
 %rep 16
  fast(clear_pair(64+2*%%i))
  %assign %%i %%i+1
 %endrep
 %assign %%i 0
 %rep 32
  %if %%i=16
   jump120 %%short,NP5
  %endif
  issue120 async_read(2),%%i&1,ldg_32(64+%%i,106+2*(%%i&1),16*(%%i/2))
  %assign %%i %%i+1
 %endrep
%%short:
 shr_u_i(111,96,4)
 and_i(112,96,15)
 xor_r(187,96,111)
 shl_i(187,187,4)
 shr_u_i(113,99,3)
 isetp_u_r(P4,112,113,1)
 imad_sub(186,185,1,111)
 shl_i(190,183,1)
 imad_sub(190,185,1,190)
 shl_i(189,181,7)
 imad_i(114,112,8,100)
 imad(114,111,181,114)
 issue120 ctl_alu,NP4,movi(186,-1)
 snop120 wait120(4)
 %assign %%i 0
 %rep 8
  imad_i(115,181,8*%%i,114)
  ptr_arg_shl 192+2*%%i,1,115,1
  ptr_arg_shl 208+2*%%i,2,115,1
  %assign %%i %%i+1
 %endrep
 and_i(116,96,7)
 shr_u_i(117,96,1)
 and_i(117,117,8)
 iadd3(118,116,117,ZR)
 shr_u_i(119,96,3)
 and_i(119,119,1)
 xor_r(120,116,119)
 imad_i(120,118,16,120)
 shl_i(160,120,4)
 and_i(118,96,15)
 shr_u_i(119,96,4)
 and_i(119,119,1)
 xor_r(120,116,119)
 imad_i(120,118,16,120)
 shl_i(168,120,4)
 %assign %%i 1
 %rep 7
  fast(xor_i(160+%%i,160,32*%%i))
  fast(xor_i(168+%%i,168,32*%%i))
  %assign %%i %%i+1
 %endrep
 fast(movi(176,0xff800000))
 fast(movi(177,0xff800000))
 fast(clear_pair(178))
 %assign %%i 0
 %rep 32
  fast(clear_pair(2*%%i))
  %assign %%i %%i+1
 %endrep
%endmacro

%macro attention_copy 1
 %assign %%i 2*(%1)
 %rep 2
  %assign %%j 0
  %rep 4
   issue120 ctrl(2+11*(%%j=3),1-(%%j=3),7,7,0,0),PT,isetp_s_i(%%j,186,32*(%%i&1)+8*%%j,4)
   %assign %%j %%j+1
  %endrep
  %assign %%j 0
  %rep 4
   ldgsts_raw(187,192+8*%%i+2*%%j,8192*%%i+2048*%%j,%%j,async_store(1),PT)
   %assign %%j %%j+1
  %endrep
  %assign %%i %%i+1
 %endrep
 ldgdepbar
 %assign sb_pending 0
 snop120 wait120(2)
 %assign %%i 2*(%1)
 %rep 2
  %assign %%j 0
  %rep 4
   fast(iadd3_cc(192+8*%%i+2*%%j,%%j,192+8*%%i+2*%%j,189,ZR))
   %assign %%j %%j+1
  %endrep
  snop120 pred_ready
  %assign %%j 0
  %rep 4
   fast(iadd3_x(193+8*%%i+2*%%j,ZR,193+8*%%i+2*%%j,ZR,%%j))
   %assign %%j %%j+1
  %endrep
  %assign %%i %%i+1
 %endrep
%endmacro

%macro attention_load 2
 %assign %%j 0
 %rep 4
  %if %1
   %assign %%addr 168+4*((%2)/4)+%%j
   %assign %%offset 16384+4096*((%2)&3)
  %else
   %assign %%addr 160+(%2)
   %assign %%offset 4096*%%j
  %endif
  ldsm_raw(128+16*((%2)&1)+4*%%j,%%addr,%%offset,%1,async_read(2+((%2)&1)),PT)
  %assign %%j %%j+1
 %endrep
%endmacro

%macro attention_mma 1
 %assign %%i 0
 %rep 8
  %if %%i=4
   jump120 %%done,NP5
  %endif
  %if (%%i&3)=0
   attention_load %1,%%i
  %endif
  %if (%%i&3)!=3
   attention_load %1,%%i+1
  %endif
  %assign %%j 0
  %rep 8
   %if %1
    %assign %%dst 32*(%%i/4)+4*%%j
    %assign %%src 96+4*(%%i&3)
   %else
    %assign %%dst 96+4*%%j
    %assign %%src 64+4*%%i
   %endif
   %assign %%acc %%dst
   %if !%1 && %%i=0
    %assign %%acc ZR
   %endif
   hmma_raw(%%dst,%%src,128+16*(%%i&1)+2*%%j,%%acc,ctrl(1+14*(%%j=7),0,7,7,(4<<(%%i&1))*(%%j=0),0))
   %assign %%j %%j+1
  %endrep
  %assign %%i %%i+1
 %endrep
%%done:
%endmacro

%macro attention_quad 2
 %assign %%x 2
 %rep 2
  issue120 async_read(3),PT,shfl_bfly(150,%2,%%x)
  issue120 async_read(3),PT,shfl_bfly(151,%2+1,%%x)
  issue120 wait120(8),PT,%1(%2,%2,150)
  issue120 ctl_alu,PT,%1(%2+1,%2+1,151)
  %assign %%x %%x/2
 %endrep
%endmacro

%macro attention_fold 2
 %assign %%n 8
 %rep 3
  %assign %%i 0
  %rep %%n
   issue120 ctrl(1+5*(%%i=%%n-1),1,7,7,0,0),PT,%1(%2+%%i,%2+%%i,%2+%%n+%%i)
   %assign %%i %%i+1
  %endrep
  %assign %%n %%n/2
 %endrep
%endmacro

%macro attention_softmax 0
 %assign %%i 0
 %rep 32
  fast(fmul(96+%%i,96+%%i,180))
  %assign %%i %%i+1
 %endrep
 jump120 %%full,NP4
 %assign %%i 0
 %rep 4
  %assign %%j 0
  %rep 4
   issue120 ctrl(2+11*(%%j=3),1-(%%j=3),7,7,0,0),PT,isetp_s_i(%%j,190,16*%%i+8*(%%j/2)+(%%j&1),3)
   %assign %%j %%j+1
  %endrep
  %assign %%j 0
  %rep 8
   issue120 ctl_fast,2*(%%j/4)+(%%j&1),movi(96+8*%%i+%%j,0xff800000)
   %assign %%j %%j+1
  %endrep
  %assign %%i %%i+1
 %endrep
%%full:
 %assign %%i 0
 %rep 16
  fast(fmax(128+%%i,96+2*%%i,97+2*%%i))
  %assign %%i %%i+1
 %endrep
 attention_fold fmax,128
 fast(fmax(128,128,176))
 fmax(129,129,177)
 attention_quad fmax,128
 fast(fsub(130,176,128))
 fast(fsub(131,177,129))
 fast(movr(176,128))
 movr(177,129)
 fast(fmul_i(130,130,0x3fb8aa3b))
 fmul_i(131,131,0x3fb8aa3b)
 %assign %%i 0
 %rep 32
  fast(fsub(96+%%i,96+%%i,128+((%%i/2)&1)))
  %assign %%i %%i+1
 %endrep
 issue120 async_read(1),PT,mufu_ex2(130,130)
 issue120 async_read(1),PT,mufu_ex2(131,131)
 %assign %%i 0
 %rep 32
  fast(fmul_i(96+%%i,96+%%i,0x3fb8aa3b))
  %assign %%i %%i+1
 %endrep
 %assign %%i 0
 %rep 32
  issue120 async_read(2),PT,mufu_ex2(96+%%i,96+%%i)
  %assign %%i %%i+1
 %endrep
 snop120 wait120(2)
 %assign %%i 0
 %rep 64
  %if %%i=32
   jump120 %%scaled,NP5
  %endif
  fast(fmul(%%i,%%i,130+((%%i/2)&1)))
  %assign %%i %%i+1
 %endrep
%%scaled:
 snop120 wait120(4)
 %assign %%i 0
 %rep 16
  fast(fadd(132+%%i,96+2*%%i,97+2*%%i))
  fast(f2fp_ab(96+%%i,97+2*%%i,96+2*%%i))
  %assign %%i %%i+1
 %endrep
 attention_fold fadd,132
 attention_quad fadd,132
 fast(ffma(178,178,130,132))
 ffma(179,179,131,133)
 iadd3_i(185,185,-64,ZR)
 iadd3_i(190,190,-64,ZR)
 isetp_s_i(P6,185,0,4)
%endmacro

%macro attention_output 1
 ldcu_32(8,PARAM_BASE+40)
 drain_sb0
 issue120 pred_ready,PT,isetp_u_ur(P0,182,8,6)
 quit120_p P0
 arg_lo(96,5)
 imad(97,184,96,182)
 ptr_arg_shl 98,4,97,2
 isetp_u_i(P1,183,0,2)
 mufu_lg2(100,178+%1)
 ffma_i(100,100,0x3f317218,176+%1)
 issue120 async_store(1),P1,stg_32(98,100,0)
 fsetp_neu(P2,178+%1,ZR)
 mufu_rcp(101,178+%1)
 movr(102,101)
 issue120 ctl_alu,NP2,movr(102,ZR)
 arg_lo(103,8)
 imad(104,184,103,ZR)
 imad_i(104,183,2,104)
 imad(105,182,181,104)
 ptr_arg_shl 106,3,105,1
 %assign %%i 0
 %rep 2
  %if %%i=1
   jump120 %%done,NP5
  %endif
  %assign %%j 0
  %rep 8
   %assign %%r 32*%%i+4*%%j+2*(%1)
   fast(fmul(%%r,%%r,102))
   fast(fmul(%%r+1,%%r+1,102))
   %assign %%j %%j+1
  %endrep
  snop120 ctrl(6,1,7,7,0,0)
  %assign %%j 0
  %rep 8
   %assign %%r 32*%%i+4*%%j+2*(%1)
   fast(f2fp_ab(112+8*%%i+%%j,%%r+1,%%r))
   %assign %%j %%j+1
  %endrep
  snop120 ctrl(6,1,7,7,0,0)
  %assign %%j 0
  %rep 8
   issue120 async_store(1),PT,stg_32(106,112+8*%%i+%%j,128*%%i+16*%%j)
   %assign %%j %%j+1
  %endrep
  %assign %%i %%i+1
 %endrep
%%done:
 snop120 wait120(2)
%endmacro

kernel120 flash_attn_fwd,10,232,32768,1
 attention_setup
 attention_copy 0
.tile:
 attention_copy 1
 fast(iadd3_i(186,186,-64,ZR))
 fast(isetp_u_i(P4,185,64,1))
 issue120 pred_ready,PT,isetp_u_i(P6,185,64,3)
 depbar_le1
 bar_sync0
 attention_mma 0
 depbar_le0
 bar_sync0
 jump120 .last,P6
 attention_copy 0
.last:
 attention_softmax
 attention_mma 1
 bar_sync0
 jump120 .tile,P6
 attention_output 0
 iadd3_i(182,182,8,ZR)
 attention_output 1
 quit120
 SASS_END

; Smooth K (subtract per-channel mean over sequence).
; Grid (H*D/16, 1, 1), block 256, 1024 B SMEM.
; Slots: [0]=*K (fp16), [1]=*out (fp16), [2]=S (u32), [3]=width (u32).
kernel120 smooth_k,4,32,1024,1
 s2r(0,SR_TID_X)          ; R0 = tid
 s2r(1,SR_CTAID_X)        ; R1 = bx
 arg_lo(2,2)              ; R2 = S
 arg_lo(3,3)              ; R3 = width
 and_i(4,0,15)            ; R4 = a = tid & 15
 imad_i(5,1,16,4)         ; R5 = i = bx*16 + a
 shr_u_i(6,0,4)           ; R6 = k = tid >> 4
 imad(7,6,3,5)            ; R7 = j = k*width + i
 shl_i(8,3,4)             ; R8 = d = width << 4
 movr(9,ZR)               ; R9 = sum = 0.0f
 iadd3_i(20,2,15,ZR)
 and_i(20,20,-16)         ; R20 = S_pad = ceil(S/16)*16 (uniform CTA loop before bar_sync0)
.sum_loop:
 isetp_u_r(P0,6,20,6)     ; k >= S_pad
 jump120 .reduce,P0
 isetp_u_r(P1,6,2,1)      ; P1 = (k < S)
 ptr_arg_shl 10,0,7,1
 movr(12,ZR)
 issue120 ctl_slow,P1,ldg_u16(12,10,0)
 snop120 wait120(1)
 half_float(12,12,0)
 issue120 ctl_alu,P1,fadd(9,9,12)
 iadd3(7,7,8,ZR)
 iadd3_i(6,6,16,ZR)
 jump120 .sum_loop
.reduce:
 shl_i(12,0,2)
 sts_32(12,9,0)
 drain_sb0
 bar_sync0
 shl_i(12,4,2)            ; R12 = a * 4
 movr(9,ZR)
 %assign m 0
 %rep 16
  lds_32(13,12,64*m)
  fadd(9,9,13)
  %assign m m+1
 %endrep
 ; Exact fp32 divide: mean = sum / (float)S (1 NR step)
 i2fp_u32(14,2)           ; R14 = (float)S
 mufu_rcp(15,14)          ; R15 = rcp(S)
 fneg(16,14)              ; R16 = -S
 movi(17,0x3f800000)
 ffma(17,16,15,17)        ; R17 = 1.0 - S*inv
 ffma(15,15,17,15)        ; R15 = refined inv = 1/S
 fmul(18,9,15)            ; R18 = q = sum * inv
 ffma(19,16,18,9)         ; R19 = rem = sum - q*S
 ffma(9,19,15,18)         ; R9  = mean = q + rem*inv
 shr_u_i(6,0,4)           ; R6 = k = tid >> 4
 imad(7,6,3,5)            ; R7 = j = k*width + i
.sub_loop:
 isetp_u_r(P0,6,2,6)
 jump120 .done,P0
 ptr_arg_shl 10,0,7,1
 ldg_u16(12,10,0)
 half_float(12,12,0)
 fsub(12,12,9)
 f2fp_ab(12,ZR,12)
 ptr_arg_shl 10,1,7,1
 stg_u16(10,12,0)
 drain_sb0
 iadd3(7,7,8,ZR)
 iadd3_i(6,6,16,ZR)
 jump120 .sub_loop
.done:
 quit120
 SASS_END

; SageAttention per-block INT8 quantizer.
; Grid (ceil(S/64), H, 1), block 256, 32 B SMEM.
; Slots: [0]=*X (fp16), [1]=*Q (s8), [2]=*scale (fp32), [3]=S, [4]=H, [5]=D.
kernel120 sage_quant,6,48,32,1
 s2r(0,SR_TID_X)          ; R0 = tid
 s2r(1,SR_CTAID_X)        ; R1 = bx
 s2r(2,SR_CTAID_Y)        ; R2 = by (head)
 and_i(3,0,31)            ; R3 = lane
 shr_u_i(4,0,5)           ; R4 = warp
 arg_lo(5,3)              ; R5 = S
 arg_lo(6,4)              ; R6 = H
 arg_lo(7,5)              ; R7 = D
 movc(8,GRID_X)           ; R8 = grid_x
 shl_i(9,1,6)             ; R9 = bx * 64
 imad_sub(10,5,1,9)       ; R10 = S - bx*64
 imin_u_i(10,10,64)       ; R10 = rows = min(S - bx*64, 64)
 imad(11,10,7,ZR)         ; R11 = n = rows * D
 iadd3_i(12,11,255,ZR)
 and_i(12,12,0xffffff00)  ; R12 = n_pad (uniform multiple of 256 for converged shfl!)
 imad(13,9,6,2)           ; R13 = bx*64*H + by
 imad(13,13,7,ZR)         ; R13 = base = (bx*64*H + by) * D
 imad(14,2,8,1)           ; R14 = scale_idx = by*grid_x + bx
 imad(15,6,7,ZR)          ; R15 = pitch = H * D
 ; Precompute init (row0, col0) = divmod(tid, D) and step (drow, dcol) = divmod(256, D)
 ; Note: udivmod_u32 dst_q must be odd (dst_q-1 used as zero low word).
 udivmod_u32 17,18,0,7,24,25      ; R17=row0 (R16 scratch), R18=col0
 movi(16,256)
 udivmod_u32 21,22,16,7,24,25     ; R21=drow (R20 scratch), R22=dcol
 ; Pass 0: max(abs(X)) over uniform loop 0..n_pad-1
 movr(24,0)               ; R24 = i = tid
 movr(25,17)              ; R25 = row
 movr(26,18)              ; R26 = col
 movr(27,ZR)              ; R27 = max_abs = 0.0f
.p0_loop:
 isetp_u_r(P0,24,12,6)    ; i >= n_pad (uniform across CTA!)
 jump120 .p0_reduce,P0
 isetp_u_r(P1,24,11,1)    ; P1 = (i < n)
 imad(28,25,15,26)        ; R28 = row*pitch + col
 iadd3(28,28,13,ZR)       ; R28 = base + row*pitch + col
 ptr_arg_shl 30,0,28,1
 movr(32,ZR)
 issue120 ctl_slow,P1,ldg_u16(32,30,0)
 snop120 wait120(1)
 %assign sb_pending 0
 half_float(32,32,0)
 fabs(32,32)
 fmax(27,27,32)
 iadd3(26,26,22,ZR)       ; col += dcol
 iadd3(25,25,21,ZR)       ; row += drow
 isetp_u_r(P2,26,7,6)     ; col >= D
 issue120 ctl_alu,P2,imad_sub(26,26,1,7)
 issue120 ctl_alu,P2,iadd3_i(25,25,1,ZR)
 iadd3_i(24,24,256,ZR)
 jump120 .p0_loop
.p0_reduce:
 %assign x 16
 %rep 5
  shfl_bfly(28,27,x)
  fmax(27,27,28)
  %assign x x/2
 %endrep
 shl_i(28,4,2)            ; R28 = warp * 4
 isetp_u_i(P0,3,0,2)      ; lane == 0
 issue120 ctl_store,P0,sts_32(28,27,0)
 snop120 wait120(1)
 %assign sb_pending 0
 bar_sync0
 and_i(28,3,7)
 shl_i(28,28,2)
 lds_32(27,28,0)
 %assign x 16
 %rep 5
  shfl_bfly(28,27,x)
  fmax(27,27,28)
  %assign x x/2
 %endrep
 ; scale = (max_abs == 0) ? 1.0f : (max_abs / 127.0f), inv_scale = 1.0f / scale
 fsetp_neu(P0,27,ZR)      ; P0 = (max_abs != 0)
 movi(28,0x42fe0000)      ; 127.0f
 mufu_rcp(29,28)
 fneg(30,28)
 movi(31,0x3f800000)
 ffma(31,30,29,31)
 ffma(29,29,31,29)        ; exact 1/127.0f
 fmul(32,27,29)
 ffma(33,30,32,27)
 ffma(32,33,29,32)        ; R32 = max_abs / 127.0f
 movi(33,0x3f800000)
 fsel(32,32,33,P0)        ; R32 = scale
 ; inv_scale = 1.0f / scale (1 NR step)
 mufu_rcp(34,32)
 fneg(30,32)
 movi(31,0x3f800000)
 ffma(31,30,34,31)
 ffma(34,34,31,34)        ; R34 = inv_scale
 ptr_arg_shl 36,2,14,2
 isetp_u_i(P0,0,0,2)      ; tid == 0
 issue120 ctl_store,P0,stg_32(36,32,0)
 snop120 wait120(1)
 %assign sb_pending 0
 ; Pass 1: quantize X -> Q (s8)
 movr(24,0)
 movr(25,17)
 movr(26,18)
.p1_loop:
 isetp_u_r(P0,24,11,6)    ; i >= n
 jump120 .done,P0
 imad(28,25,15,26)
 iadd3(28,28,13,ZR)
 ptr_arg_shl 30,0,28,1
 ldg_u16(32,30,0)
 half_float(32,32,0)
 fmul(32,32,34)
 f2i_s_rni(32,32)
 imin_s_i(32,32,127)
 imax_s_i(32,32,-127)
 ptr_arg_shl 30,1,28,0
 stg_u8(30,32,0)
 drain_sb0
 iadd3(26,26,22,ZR)
 iadd3(25,25,21,ZR)
 isetp_u_r(P2,26,7,6)
 issue120 ctl_alu,P2,imad_sub(26,26,1,7)
 issue120 ctl_alu,P2,iadd3_i(25,25,1,ZR)
 iadd3_i(24,24,256,ZR)
 jump120 .p1_loop
.done:
 quit120
 SASS_END

; SageAttention forward: INT8 Q@K^T (IMMA.16832) + online softmax + FP16 P@V (HMMA.16816 F16/F32).
; Grid (ceil(Sq/64), H), block 128 (4 warps x 16 queries), 32 KiB SMEM.
; Slots: [0]=*Q(s8), [1]=*K(s8), [2]=*V(fp16), [3]=*O(fp16), [4]=*LSE(fp32),
;        [5]=Sq, [6]=Sk, [7]=H, [8]=D, [9]=scale(f32), [10]=*sq, [11]=*sk,
;        [12]=*mask(u8/NULL), [13]=pv_fp32_acc(u32).
; Registers:
;   R0..63    O (FP32 accumulators)
;   R64..79   Q (INT8 fragments, 8 regs for D=64 / 16 regs for D=128)
;   R80       sq_scale = sq[h, bx] * scale
;   R81       nk = ceil(Sk / 64)
;   R82       tile (0..nk-1)
;   R83       pv_fp32_acc
;   R84..85   sk_ptr (advances +4 per tile)
;   R86..87   mask_ptr (advances +1 per tile if non-null)
;   R88       has_mask (mask_lo | mask_hi)
;   R91       v_tile_stride = pitch * 128 (bytes for 64 fp16 rows)
;   R92       k_tile_stride = pitch * 64  (bytes for 64 int8 rows)
;   R96..127  S (int32 -> fp32) / P (R96..111 fp16x2) + R112..127 FP16 O-accum scratch
;   R128..159 ping-pong LDSM fragments
;   R160..163 swizzled K read addresses (xor 0, 32, 64, 96)
;   R168..175 swizzled V read addresses (xor 0..224)
;   R176..179 m0, m1, l0, l1
;   R180      tile_scale = sq_scale * sk[h, tile]
;   R181      pitch = H * D
;   R182      qid
;   R183      col = lane & 3
;   R184      head = ctaid_y
;   R185      keys_left
;   R187      smem_wr
;   R188      k_valid_rows (-1 if col16 >= D>>4)
;   R189      v_valid_rows (-1 if col16 >= D>>3)
;   R190      keys_left_lane
;   R192..207 8 K global pointers (int8)
;   R208..223 8 V global pointers (fp16)
; Persistent predicate: P5 = (D == 128).

%macro sage_copy_k 0
 %assign %%i 0
 %rep 2
  %assign %%j 0
  %rep 4
   issue120 ctrl(2+11*(%%j=3),1-(%%j=3),7,7,0,0),PT,isetp_s_i(%%j,188,32*%%i+8*%%j,4)
   %assign %%j %%j+1
  %endrep
  %assign %%j 0
  %rep 4
   ldgsts_raw(187,192+8*%%i+2*%%j,8192*%%i+2048*%%j,%%j,async_store(1),PT)
   %assign %%j %%j+1
  %endrep
  %assign %%i %%i+1
 %endrep
 ldgdepbar
 %assign sb_pending 0
%endmacro

%macro sage_copy_v 0
 %assign %%i 2
 %rep 2
  %assign %%j 0
  %rep 4
   issue120 ctrl(2+11*(%%j=3),1-(%%j=3),7,7,0,0),PT,isetp_s_i(%%j,189,32*(%%i&1)+8*%%j,4)
   %assign %%j %%j+1
  %endrep
  %assign %%j 0
  %rep 4
   ldgsts_raw(187,192+8*%%i+2*%%j,8192*%%i+2048*%%j,%%j,async_store(1),PT)
   %assign %%j %%j+1
  %endrep
  %assign %%i %%i+1
 %endrep
 ldgdepbar
 %assign sb_pending 0
%endmacro

%macro sage_advance_ptrs 0
 %assign %%i 0
 %rep 2
  %assign %%j 0
  %rep 4
   fast(iadd3_cc(192+8*%%i+2*%%j,%%j,192+8*%%i+2*%%j,92,ZR))
   %assign %%j %%j+1
  %endrep
  snop120 pred_ready
  %assign %%j 0
  %rep 4
   fast(iadd3_x(193+8*%%i+2*%%j,ZR,193+8*%%i+2*%%j,ZR,%%j))
   %assign %%j %%j+1
  %endrep
  %assign %%i %%i+1
 %endrep
 %assign %%i 2
 %rep 2
  %assign %%j 0
  %rep 4
   fast(iadd3_cc(192+8*%%i+2*%%j,%%j,192+8*%%i+2*%%j,91,ZR))
   %assign %%j %%j+1
  %endrep
  snop120 pred_ready
  %assign %%j 0
  %rep 4
   fast(iadd3_x(193+8*%%i+2*%%j,ZR,193+8*%%i+2*%%j,ZR,%%j))
   %assign %%j %%j+1
  %endrep
  %assign %%i %%i+1
 %endrep
%endmacro

%macro sage_mma_qk 0
 %assign %%i 0
 %rep 4
  %if %%i=2
   jump120 %%qk_done,NP5
  %endif
  %if (%%i&1)=0
   attention_load 0,%%i
  %endif
  %if (%%i&1)=0
   attention_load 0,%%i+1
  %endif
  %assign %%j 0
  %rep 8
   %assign %%dst 96+4*%%j
   %assign %%src 64+4*%%i
   %assign %%acc %%dst
   %if %%i=0
    %assign %%acc ZR
   %endif
   imma_raw(%%dst,%%src,128+16*(%%i&1)+2*%%j,%%acc,ctrl(1+14*(%%j=7),0,7,7,(4<<(%%i&1))*(%%j=0),0))
   %assign %%j %%j+1
  %endrep
  %assign %%i %%i+1
 %endrep
%%qk_done:
%endmacro

; FP16-accum P @ V using R112..R127 as 16 FP16x2 accumulators (two passes: cols 0..63, then 64..127 if D=128).
%macro sage_mma_pv_f16 0
 %assign %%half 0
 %rep 2
  %if %%half=1
   jump120 %%pv16_done,NP5
  %endif
  %assign %%k 0
  %rep 16
   fast(f2fp_ab(112+%%k,32*%%half+2*%%k+1,32*%%half+2*%%k))
   %assign %%k %%k+1
  %endrep
  snop120 ctrl(6,1,7,7,0,0)
  %assign %%i 4*%%half
  %rep 4
   %if (%%i&3)=0
    attention_load 1,%%i
   %endif
   %if (%%i&3)!=3
    attention_load 1,%%i+1
   %endif
   %assign %%j 0
   %rep 8
    %assign %%dst 112+2*%%j
    %assign %%src 96+4*(%%i&3)
    hmma_f16_raw(%%dst,%%src,128+16*(%%i&1)+2*%%j,%%dst,ctrl(1+14*(%%j=7),0,7,7,(4<<(%%i&1))*(%%j=0),0))
    %assign %%j %%j+1
   %endrep
   %assign %%i %%i+1
  %endrep
  %assign %%k 0
  %rep 16
   fast(half_float(32*%%half+2*%%k,112+%%k,0))
   fast(half_float(32*%%half+2*%%k+1,112+%%k,1))
   %assign %%k %%k+1
  %endrep
  snop120 ctrl(6,1,7,7,0,0)
  %assign %%half %%half+1
 %endrep
%%pv16_done:
%endmacro

kernel120 sage_attn_fwd,14,232,32768,1
 s2r(96,SR_TID_X)
 s2r(97,SR_CTAID_X)
 s2r(184,SR_CTAID_Y)
 arg_lo(98,7)             ; H
 arg_lo(99,8)             ; D
 arg_lo(185,6)            ; Sk (keys_left)
 arg_lo(80,9)             ; scale
 arg_lo(83,13)            ; pv_fp32_acc
 movc(100,GRID_X)
 imad(100,184,100,97)     ; by*grid_x + bx
 ptr_arg_shl 102,10,100,2 ; &sq[by, bx]
 ldg_32(104,102,0)
 fmul(80,80,104)          ; R80 = sq_scale = sq[h, bx] * scale
 iadd3_i(81,185,63,ZR)
 shr_u_i(81,81,6)         ; R81 = nk = ceil(Sk/64)
 movi(82,0)               ; R82 = tile = 0
 imad(100,184,81,ZR)      ; by * nk
 ptr_arg_shl 84,11,100,2  ; R84..85 = &sk[by, 0]
 arg_lo(86,12)
 arg_hi(87,12)
 or_r(88,86,87)           ; R88 = has_mask
 imad(100,97,81,ZR)       ; bx * nk
 isetp_u_i(P0,88,0,5)
 issue120 ctl_alu,P0,iadd3_cc(86,P1,86,100,ZR)
 issue120 ctl_alu,P0,iadd3_x(87,ZR,87,ZR,P1)
 imad(181,98,99,ZR)       ; R181 = pitch = H * D
 shl_i(92,181,6)          ; R92 = k_tile_stride = pitch * 64
 shl_i(91,181,7)          ; R91 = v_tile_stride = pitch * 128
 imad(100,184,99,ZR)      ; R100 = head * D
 isetp_u_i(P5,99,128,2)   ; P5 = (D == 128)
 and_i(183,96,3)          ; col = lane & 3
 shr_u_i(101,96,5)        ; warp
 shr_u_i(102,96,2)
 and_i(102,102,7)         ; row in warp
 imad_i(182,97,64,102)
 imad_i(182,101,16,182)   ; R182 = qid
 imad_i(103,183,4,100)    ; head*D + col*4 (int8 bytes!)
 imad(104,182,181,103)
 imad_i(105,181,8,104)
 ptr_arg_shl 106,0,104,0  ; &Q[qid, head, col*4] (shift 0 = int8!)
 ptr_arg_shl 108,0,105,0  ; &Q[qid+8, head, col*4]
 iadd3_i(110,182,8,ZR)
 ldcu_32(8,PARAM_BASE+40) ; UR8 = Sq
 drain_sb0
 isetp_u_ur(P0,182,8,1)
 isetp_u_ur(P1,110,8,1)
 %assign i 0
 %rep 8
  fast(clear_pair(64+2*i))
  %assign i i+1
 %endrep
 %assign i 0
 %rep 16
  %if i=8
   jump120 .sage_q_short,NP5
  %endif
  issue120 async_read(2),i&1,ldg_32(64+i,106+2*(i&1),16*(i/2))
  %assign i i+1
 %endrep
.sage_q_short:
 shr_u_i(111,96,4)        ; row_in_group (0..7)
 and_i(112,96,15)         ; col16 (0..15)
 xor_r(187,96,111)
 shl_i(187,187,4)         ; R187 = smem_wr
 shr_u_i(113,99,4)        ; D >> 4 (4 for D=64, 8 for D=128)
 isetp_u_r(P3,112,113,1)  ; P3 = k_col_valid
 shr_u_i(113,99,3)        ; D >> 3 (8 for D=64, 16 for D=128)
 isetp_u_r(P4,112,113,1)  ; P4 = v_col_valid
 imad_sub(188,185,1,111)  ; k_valid_rows
 movr(189,188)            ; v_valid_rows
 issue120 ctl_alu,NP3,movi(188,-1)
 issue120 ctl_alu,NP4,movi(189,-1)
 shl_i(190,183,1)
 imad_sub(190,185,1,190)  ; R190 = keys_left_lane = Sk - 2*col
 imad_i(114,112,16,100)
 imad(114,111,181,114)    ; K base byte offset (int8)
 imad_i(122,112,8,100)
 imad(122,111,181,122)    ; V base elem offset (fp16)
 snop120 wait120(4)       ; wait Q loads (SB2)
 %assign i 0
 %rep 8
  imad_i(115,181,8*i,114)
  ptr_arg_shl 192+2*i,1,115,0
  imad_i(115,181,8*i,122)
  ptr_arg_shl 208+2*i,2,115,1
  %assign i i+1
 %endrep
 ; Swizzled K (R160..163) and V (R168..175) LDSM addresses
 and_i(116,96,7)
 shr_u_i(117,96,1)
 and_i(117,117,8)
 iadd3(118,116,117,ZR)
 shr_u_i(119,96,3)
 and_i(119,119,1)
 xor_r(120,116,119)
 imad_i(120,118,16,120)
 shl_i(160,120,4)
 and_i(118,96,15)
 shr_u_i(119,96,4)
 and_i(119,119,1)
 xor_r(120,116,119)
 imad_i(120,118,16,120)
 shl_i(168,120,4)
 %assign i 1
 %rep 3
  fast(xor_i(160+i,160,32*i))
  %assign i i+1
 %endrep
 %assign i 1
 %rep 7
  fast(xor_i(168+i,168,32*i))
  %assign i i+1
 %endrep
 fast(movi(176,0xff800000))
 fast(movi(177,0xff800000))
 fast(clear_pair(178))
 %assign i 0
 %rep 32
  fast(clear_pair(2*i))
  %assign i i+1
 %endrep
.sage_tile:
 isetp_u_i(P0,88,0,2)     ; has_mask == 0?
 jump120 .sage_active,P0
 ldg_u8(128,86,0)
 isetp_u_i(P0,128,0,2)
 jump120 .sage_skip,P0
.sage_active:
 ldg_32(180,84,0)         ; sk[h, tile]
 fmul(180,180,80)         ; R180 = tile_scale
 sage_copy_k
 sage_copy_v
 snop120 wait120(2)
 depbar_le1               ; wait K copy (V remains in flight!)
 bar_sync0
 sage_mma_qk              ; IMMA.16832 Q @ K^T -> S[0..31] (int32)
 depbar_le0               ; wait V copy
 bar_sync0
 ; Convert int32 S[0..31] -> fp32 in place
 %assign i 0
 %rep 32
  fast(i2fp_s32(96+i,96+i))
  %assign i i+1
 %endrep
 snop120 ctrl(6,1,7,7,0,0)
 isetp_u_i(P4,185,64,1)   ; tail tile? (keys_left < 64)
 attention_softmax        ; scales S by R180, updates m/l/O, packs P[0..15]
 isetp_u_i(P0,83,0,5)     ; pv_fp32_acc != 0?
 jump120 .sage_pv_f32,P0
 sage_mma_pv_f16
 jump120 .sage_pv_done
.sage_pv_f32:
 attention_mma 1
.sage_pv_done:
 bar_sync0
 jump120 .sage_advance
.sage_skip:
 ; Advance keys_left / keys_left_lane (skipped attention_softmax)
 iadd3_i(185,185,-64,ZR)
 iadd3_i(190,190,-64,ZR)
.sage_advance:
 sage_advance_ptrs
 fast(iadd3_i(188,188,-64,ZR))
 fast(iadd3_i(189,189,-64,ZR))
 iadd3_i_cc(84,P0,84,4,ZR)
 iadd3_x(85,ZR,85,ZR,P0)
 isetp_u_i(P0,88,0,5)
 issue120 ctl_alu,P0,iadd3_i_cc(86,P1,86,1,ZR)
 issue120 ctl_alu,P0,iadd3_x(87,ZR,87,ZR,P1)
 iadd3_i(82,82,1,ZR)
 isetp_u_r(P0,82,81,1)
 jump120 .sage_tile,P0
 attention_output 0
 iadd3_i(182,182,8,ZR)
 attention_output 1
 quit120
 SASS_END

; =============================================================================
; Elementwise, norms, RoPE, implicit conv, and LoRA pack (13 kernels)
; =============================================================================

; Full warp butterfly fp32 sum reduction in reg %1 (clobbers %2).
%macro warp_sum_f32 2
 %assign %%x 16
 %rep 5
  shfl_bfly(%2,%1,%%x)
  fadd(%1,%1,%2)
  %assign %%x %%x/2
 %endrep
%endmacro

; Exact fp32 divide: %1 = %2 / %3 (clobbers %4..%7).
%macro fdiv_f32 7
 mufu_rcp(%4,%3)          ; inv0
 fneg(%5,%3)              ; -d
 movi(%6,0x3f800000)
 ffma(%6,%5,%4,%6)        ; 1 - d*inv0
 ffma(%4,%4,%6,%4)        ; refined inv
 fmul(%7,%2,%4)           ; q = n * inv
 ffma(%6,%5,%7,%2)        ; rem = n - q*d
 ffma(%1,%6,%4,%7)        ; q + rem*inv
%endmacro

; FP64 pipeline sync (Blackwell consumer sm_120 1/64-rate FP64 pipe).
%macro fp64_wait 0
 drain_sb0
 %rep 4
  snop120 ctrl(15,0,7,7,0,0)
 %endrep
%endmacro

%macro mov_f64_imm 3
 movi(%1,%3)
 movi((%1)+1,%2)
%endmacro

; Horner step: %1 = %1 * %2 + double(hi=%3, lo=%4), uses R28..29 as scratch.
%macro horner_f64 4
 movi(28,%4)
 movi(29,%3)
 dfma(%1,%1,%2,28)
 fp64_wait
%endmacro

; 1. layernorm_adaln_fwd: 1 warp per row, block 32.
; Slots: [0]=*X(f16), [1]=*Y(f16), [2]=D, [3]=eps(f32), [4]=*gamma(f32/0),
;        [5]=*beta(f32/0), [6]=*scale(f32/0), [7]=*shift(f32/0).
kernel120 layernorm_adaln_fwd,8,40,0,0
 s2r(0,SR_TID_X)          ; R0 = lane (0..31)
 s2r(1,SR_CTAID_X)        ; R1 = row
 arg_lo(2,2)              ; R2 = D
 arg_lo(3,3)              ; R3 = eps
 imad(4,1,2,ZR)           ; R4 = row * D
 ptr_arg_shl 6,0,4,1      ; R6..7 = &X[row, 0]
 ptr_arg_shl 8,1,4,1      ; R8..9 = &Y[row, 0]
 i2fp_u32(10,2)           ; R10 = (float)D
 iadd3_i(11,2,31,ZR)
 and_i(11,11,-32)         ; R11 = D_pad (uniform warp loop)
 ; Pass 0: mean
 movr(12,ZR)              ; R12 = sum
 movr(13,0)               ; R13 = i = lane
.ln_p0:
 isetp_u_r(P0,13,11,6)
 jump120 .ln_p0_done,P0
 isetp_u_r(P1,13,2,1)
 shl_i(14,13,1)
 iadd3_cc(16,P2,6,14,ZR)
 snop120 pred_ready
 iadd3_x(17,ZR,7,ZR,P2)
 movr(18,ZR)
 issue120 ctl_slow,P1,ldg_u16(18,16,0)
 snop120 wait120(1)
 half_float(18,18,0)
 issue120 ctl_alu,P1,fadd(12,12,18)
 iadd3_i(13,13,32,ZR)
 jump120 .ln_p0
.ln_p0_done:
 warp_sum_f32 12,14
 fdiv_f32 20,12,10,22,23,24,25 ; R20 = mean
 ; Pass 1: variance
 movr(12,ZR)
 movr(13,0)
.ln_p1:
 isetp_u_r(P0,13,11,6)
 jump120 .ln_p1_done,P0
 isetp_u_r(P1,13,2,1)
 shl_i(14,13,1)
 iadd3_cc(16,P2,6,14,ZR)
 snop120 pred_ready
 iadd3_x(17,ZR,7,ZR,P2)
 movr(18,ZR)
 issue120 ctl_slow,P1,ldg_u16(18,16,0)
 snop120 wait120(1)
 half_float(18,18,0)
 fsub(18,18,20)
 issue120 ctl_alu,P1,ffma(12,18,18,12)
 iadd3_i(13,13,32,ZR)
 jump120 .ln_p1
.ln_p1_done:
 warp_sum_f32 12,14
 fdiv_f32 21,12,10,22,23,24,25 ; R21 = var
 fadd(21,21,3)
 mufu_rsq(21,21)          ; R21 = inv_std
 ; Uniform non-null flags for gamma(P3), beta(P4), scale(P5)
 arg_lo(22,4)
 arg_hi(23,4)
 or_r(22,22,23)
 isetp_u_i(P3,22,0,5)
 arg_lo(22,5)
 arg_hi(23,5)
 or_r(22,22,23)
 isetp_u_i(P4,22,0,5)
 arg_lo(22,6)
 arg_hi(23,6)
 or_r(22,22,23)
 isetp_u_i(P5,22,0,5)
 ; Pass 2: normalize + affine + AdaLN
 movr(13,0)
.ln_p2:
 isetp_u_r(P0,13,2,6)
 jump120 .ln_done,P0
 shl_i(14,13,1)
 iadd3_cc(16,P2,6,14,ZR)
 snop120 pred_ready
 iadd3_x(17,ZR,7,ZR,P2)
 ldg_u16(18,16,0)
 half_float(18,18,0)
 fsub(18,18,20)
 fmul(18,18,21)
 jump120 .ln_no_gamma,NP3
 ptr_arg_shl 26,4,13,2
 ldg_32(28,26,0)
 fmul(18,18,28)
.ln_no_gamma:
 jump120 .ln_no_beta,NP4
 ptr_arg_shl 26,5,13,2
 ldg_32(28,26,0)
 fadd(18,18,28)
.ln_no_beta:
 jump120 .ln_no_scale,NP5
 ptr_arg_shl 26,6,13,2
 ldg_32(28,26,0)
 ptr_arg_shl 26,7,13,2
 ldg_32(29,26,0)
 fadd_i(28,28,0x3f800000)
 ffma(18,18,28,29)
.ln_no_scale:
 f2fp_ab(18,ZR,18)
 iadd3_cc(16,P2,8,14,ZR)
 snop120 pred_ready
 iadd3_x(17,ZR,9,ZR,P2)
 stg_u16(16,18,0)
 drain_sb0
 iadd3_i(13,13,32,ZR)
 jump120 .ln_p2
.ln_done:
 quit120
 SASS_END

; 2. wan_rmsnorm_fwd: 1 warp per row, block 32.
; Slots: [0]=*X(f16), [1]=*Y(f16), [2]=D, [3]=eps(f32), [4]=*gamma(f32/0).
kernel120 wan_rmsnorm_fwd,5,32,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 arg_lo(2,2)
 arg_lo(3,3)
 imad(4,1,2,ZR)
 ptr_arg_shl 6,0,4,1
 ptr_arg_shl 8,1,4,1
 i2fp_u32(10,2)
 iadd3_i(11,2,31,ZR)
 and_i(11,11,-32)
 movr(12,ZR)
 movr(13,0)
.rms_p1:
 isetp_u_r(P0,13,11,6)
 jump120 .rms_p1_done,P0
 isetp_u_r(P1,13,2,1)
 shl_i(14,13,1)
 iadd3_cc(16,P2,6,14,ZR)
 snop120 pred_ready
 iadd3_x(17,ZR,7,ZR,P2)
 movr(18,ZR)
 issue120 ctl_slow,P1,ldg_u16(18,16,0)
 snop120 wait120(1)
 half_float(18,18,0)
 issue120 ctl_alu,P1,ffma(12,18,18,12)
 iadd3_i(13,13,32,ZR)
 jump120 .rms_p1
.rms_p1_done:
 warp_sum_f32 12,14
 fdiv_f32 21,12,10,22,23,24,25
 fadd(21,21,3)
 mufu_rsq(21,21)
 arg_lo(22,4)
 arg_hi(23,4)
 or_r(22,22,23)
 isetp_u_i(P3,22,0,5)
 movr(13,0)
.rms_p2:
 isetp_u_r(P0,13,2,6)
 jump120 .rms_done,P0
 shl_i(14,13,1)
 iadd3_cc(16,P2,6,14,ZR)
 snop120 pred_ready
 iadd3_x(17,ZR,7,ZR,P2)
 ldg_u16(18,16,0)
 half_float(18,18,0)
 fmul(18,18,21)
 jump120 .rms_no_gamma,NP3
 ptr_arg_shl 26,4,13,2
 ldg_32(28,26,0)
 fmul(18,18,28)
.rms_no_gamma:
 f2fp_ab(18,ZR,18)
 iadd3_cc(16,P2,8,14,ZR)
 snop120 pred_ready
 iadd3_x(17,ZR,9,ZR,P2)
 stg_u16(16,18,0)
 drain_sb0
 iadd3_i(13,13,32,ZR)
 jump120 .rms_p2
.rms_done:
 quit120
 SASS_END

; 3. rope_3d_fwd: FP64 complex rotation, block 256.
; Slots: [0]=*X(f16), [1]=*Y(f16), [2]=*cos64(f64), [3]=*sin64(f64), [4]=pairs, [5]=H, [6]=halfD.
kernel120 rope_3d_fwd,7,32,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,4)              ; R3 = pairs
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 arg_lo(4,5)              ; R4 = H
 arg_lo(5,6)              ; R5 = halfD
 udivmod_u32 7,8,2,5,9,10 ; R7 = i/halfD, R8 = u = i%halfD
 udivmod_u32 11,12,7,4,9,13 ; R11 = (i/halfD)/H
 imad(14,11,5,8)          ; R14 = j = seq_idx*halfD + u
 ptr_arg_shl 16,0,2,2     ; &X[2*i]
 ldg_32(18,16,0)          ; R18 = {h1, h0}
 half_float(19,18,0)      ; R19 = (f32)h0
 half_float(20,18,1)      ; R20 = (f32)h1
 ptr_arg_shl 16,2,14,3    ; &cos64[j]
 ldg_64(6,16,0)           ; R6..7 = q0 = cos64
 ptr_arg_shl 16,3,14,3    ; &sin64[j]
 ldg_64(8,16,0)           ; R8..9 = q1 = sin64
 f2f_f64_f32(10,19)       ; R10..11 = q2 = (f64)h0
 fp64_wait
 f2f_f64_f32(12,20)       ; R12..13 = q3 = (f64)h1
 fp64_wait
 dmul(14,10,6)            ; R14..15 = q2*q0
 fp64_wait
 dmul(22,12,8)            ; R22..23 = q3*q1
 fp64_wait
 dsub(14,14,22)           ; R14..15 = q4 = q2*q0 - q3*q1
 fp64_wait
 dmul(24,12,6)            ; R24..25 = q3*q0
 fp64_wait
 dfma(24,10,8,24)         ; R24..25 = q6 = q2*q1 + q3*q0
 fp64_wait
 f2f_f32_f64(19,14)
 fp64_wait
 f2f_f32_f64(20,24)
 fp64_wait
 f2fp_ab(18,20,19)
 ptr_arg_shl 16,1,2,2     ; &Y[2*i]
 stg_32(16,18,0)
 drain_sb0
 quit120
 SASS_END

; 4. sinusoidal_1d: exact FP64 sinusoidal time embeddings, block 256.
; Slots: [0]=*time64(f64), [1]=*Y(f32), [2]=halfD, [3]=pairs.
kernel120 sinusoidal_1d,4,40,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,3)              ; R3 = pairs
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 arg_lo(4,2)              ; R4 = halfD
 udivmod_u32 31,32,2,4,33,34 ; R31 = j = i/halfD, R32 = u = i%halfD
 ptr_arg_shl 6,0,31,3     ; &time64[j]
 ldg_64(6,6,0)            ; R6..7 = q0 = time64[j]
 i2f_f64_u32(8,32)        ; R8..9 = (f64)u
 fp64_wait
 i2f_f64_u32(10,4)        ; R10..11 = (f64)halfD
 fp64_wait
 ; Exact 53-bit FP64 division q1 = u / halfD via FP32 rcp + 2 NR + rem
 i2fp_u32(20,4)
 mufu_rcp(20,20)
 f2f_f64_f32(12,20)       ; R12..13 = y0
 fp64_wait
 movr(24,10)
 xor_i(25,11,0x80000000)  ; R24..25 = -halfD
 mov_f64_imm 26,0x3ff00000,0x00000000 ; 1.0
 %rep 2
  dfma(28,24,12,26)
  fp64_wait
  dfma(12,12,28,12)
  fp64_wait
 %endrep
 dmul(14,8,12)            ; R14..15 = q1 = u * y
 fp64_wait
 dfma(28,24,14,8)
 fp64_wait
 dfma(14,28,12,14)        ; exact u / halfD
 fp64_wait
 ; q1 *= -log2(10000) = -13.287712379549449
 mov_f64_imm 28,0xc02a934f,0x0979a371
 dmul(14,14,28)
 fp64_wait
 f2i_s32_f64_rni(16,14)   ; R16 = a = rni(q1)
 fp64_wait
 i2f_f64_s32(10,16)       ; R10..11 = (f64)a
 fp64_wait
 dsub(14,14,10)           ; q1 -= (f64)a
 fp64_wait
 mov_f64_imm 28,0x3fe62e42,0xfefa39ef ; ln(2)
 dmul(14,14,28)
 fp64_wait
 ; R10..11 = 2^a
 iadd3_i(16,16,1023,ZR)
 shl_i(11,16,20)
 movi(10,0)
 ; 14-term exp(q1) Horner in R18..19
 clear_pair(18)
 horner_f64 18,14,0x3de61246,0x13a86d09
 horner_f64 18,14,0x3e21eed8,0xeff8d898
 horner_f64 18,14,0x3e5ae645,0x67f544e4
 horner_f64 18,14,0x3e927e4f,0xb7789f5c
 horner_f64 18,14,0x3ec71de3,0xa556c734
 horner_f64 18,14,0x3efa01a0,0x1a01a01a
 horner_f64 18,14,0x3f2a01a0,0x1a01a01a
 horner_f64 18,14,0x3f56c16c,0x16c16c17
 horner_f64 18,14,0x3f811111,0x11111111
 horner_f64 18,14,0x3fa55555,0x55555555
 horner_f64 18,14,0x3fc55555,0x55555555
 horner_f64 18,14,0x3fe00000,0x00000000
 horner_f64 18,14,0x3ff00000,0x00000000
 horner_f64 18,14,0x3ff00000,0x00000000
 ; q3 = q3 * 2^a * time64
 dmul(18,18,10)
 fp64_wait
 dmul(18,18,6)
 fp64_wait
 ; Range reduction mod 2*pi
 mov_f64_imm 28,0x3fc45f30,0x6dc9c883 ; 1/(2*pi)
 dmul(20,18,28)
 fp64_wait
 frnd_f64_rni(20,20)
 fp64_wait
 mov_f64_imm 28,0xc01921fb,0x54442d18 ; -2*pi
 dfma(18,20,28,18)        ; R18..19 = reduced angle q3
 fp64_wait
 dmul(10,18,18)           ; R10..11 = q2 = q3*q3
 fp64_wait
 ; 12-term cos(q3) Horner in R22..23
 clear_pair(22)
 horner_f64 22,10,0xbb90ce39,0x6db7f853
 horner_f64 22,10,0x3c1e542b,0xa4020225
 horner_f64 22,10,0xbca68278,0x63b97d97
 horner_f64 22,10,0x3d2ae7f3,0xe733b81f
 horner_f64 22,10,0xbda93974,0xa8c07c9d
 horner_f64 22,10,0x3e21eed8,0xeff8d898
 horner_f64 22,10,0xbe927e4f,0xb7789f5c
 horner_f64 22,10,0x3efa01a0,0x1a01a01a
 horner_f64 22,10,0xbf56c16c,0x16c16c17
 horner_f64 22,10,0x3fa55555,0x55555555
 horner_f64 22,10,0xbfe00000,0x00000000
 horner_f64 22,10,0x3ff00000,0x00000000
 f2f_f32_f64(35,22)       ; R35 = (f32)cos
 fp64_wait
 ; 12-term sin(q3)/q3 Horner in R22..23
 clear_pair(22)
 horner_f64 22,10,0xbb4761b4,0x1316381a
 horner_f64 22,10,0x3bd71b8e,0xf6dcf572
 horner_f64 22,10,0xbc62f49b,0x46814157
 horner_f64 22,10,0x3ce952c7,0x7030ad4a
 horner_f64 22,10,0xbd6ae7f3,0xe733b81f
 horner_f64 22,10,0x3de61246,0x13a86d09
 horner_f64 22,10,0xbe5ae645,0x67f544e4
 horner_f64 22,10,0x3ec71de3,0xa556c734
 horner_f64 22,10,0xbf2a01a0,0x1a01a01a
 horner_f64 22,10,0x3f811111,0x11111111
 horner_f64 22,10,0xbfc55555,0x55555555
 horner_f64 22,10,0x3ff00000,0x00000000
 dmul(22,22,18)
 fp64_wait
 f2f_f32_f64(36,22)       ; R36 = (f32)sin
 fp64_wait
 imad(2,31,4,2)           ; out_idx = j*halfD + i
 ptr_arg_shl 6,1,2,2      ; &Y[out_idx]
 stg_32(6,35,0)
 iadd3(2,2,4,ZR)
 ptr_arg_shl 6,1,2,2      ; &Y[out_idx + halfD]
 stg_32(6,36,0)
 drain_sb0
 quit120
 SASS_END

; 5. patchify_conv3d: block 256.
; Slots: [0]=*X(f16), [1]=*Y(f16), [2]=count, [3]=F, [4]=H, [5]=W.
kernel120 patchify_conv3d,6,24,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,2)              ; count
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 arg_lo(4,3)              ; F
 arg_lo(5,4)              ; H
 arg_lo(6,5)              ; W
 shr_u_i(7,2,6)           ; j = i >> 6
 and_i(8,2,63)            ; u = i & 63
 shr_u_i(9,8,2)           ; c = u >> 2
 and_i(8,8,3)             ; u = u & 3
 shr_u_i(10,6,1)          ; a = W >> 1
 udivmod_u32 13,11,7,10,14,15 ; R13 = j/a, R11 = b = j%a
 and_i(12,8,1)            ; v = u & 1
 imad_i(11,11,2,12)       ; b = b*2 + v
 shr_u_i(8,8,1)           ; u >>= 1
 imad_i(13,13,2,8)        ; j = j*2 + u
 imad(10,4,5,ZR)          ; a = F * H
 imad(13,9,10,13)         ; j = c*a + j
 imad(13,13,6,11)         ; j = j*W + b
 ptr_arg_shl 16,0,13,1
 ldg_u16(18,16,0)
 ptr_arg_shl 16,1,2,1
 stg_u16(16,18,0)
 drain_sb0
 quit120
 SASS_END

; 6. unpatchify_head: block 256.
; Slots: [0]=*X(f16), [1]=*Y(f16), [2]=count, [3]=F, [4]=H, [5]=W.
kernel120 unpatchify_head,6,24,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)
 arg_lo(3,2)
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 arg_lo(4,3)
 arg_lo(5,4)
 arg_lo(6,5)
 shr_u_i(7,2,6)
 and_i(8,2,63)
 and_i(9,8,15)            ; c = u & 15
 shr_u_i(8,8,4)           ; u >>= 4
 shr_u_i(10,6,1)          ; a = W >> 1
 udivmod_u32 13,11,7,10,14,15
 and_i(12,8,1)
 imad_i(11,11,2,12)
 shr_u_i(8,8,1)
 imad_i(13,13,2,8)
 imad(10,4,5,ZR)
 imad(13,9,10,13)
 imad(13,13,6,11)
 ptr_arg_shl 16,0,2,1
 ldg_u16(18,16,0)
 ptr_arg_shl 16,1,13,1
 stg_u16(16,18,0)
 drain_sb0
 quit120
 SASS_END

; 7. f16_to_f32: block 256.
; Slots: [0]=*X(f16), [1]=*Y(f32), [2]=count.
kernel120 f16_to_f32,3,16,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)
 arg_lo(3,2)
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 ptr_arg_shl 4,0,2,1
 ldg_u16(6,4,0)
 half_float(6,6,0)
 ptr_arg_shl 4,1,2,2
 stg_32(4,6,0)
 drain_sb0
 quit120
 SASS_END

; 8. f32_to_f16: block 256.
; Slots: [0]=*X(f32), [1]=*Y(f16), [2]=count.
kernel120 f32_to_f16,3,16,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)
 arg_lo(3,2)
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 ptr_arg_shl 4,0,2,2
 ldg_32(6,4,0)
 f2fp_ab(6,ZR,6)
 ptr_arg_shl 4,1,2,1
 stg_u16(4,6,0)
 drain_sb0
 quit120
 SASS_END

; 9. add_gated_residual: block 256.
; Slots: [0]=*X(f16), [1]=*Y(f16), [2]=count, [3]=*residual(f16), [4]=*gate(f32), [5]=D.
kernel120 add_gated_residual,6,24,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)
 arg_lo(3,2)
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 arg_lo(4,5)              ; D
 udivmod_u32 7,8,2,4,9,10 ; R8 = u = i % D
 ptr_arg_shl 12,0,2,1
 ldg_u16(14,12,0)
 half_float(14,14,0)
 ptr_arg_shl 12,3,2,1
 ldg_u16(15,12,0)
 half_float(15,15,0)
 ptr_arg_shl 12,4,8,2
 ldg_32(16,12,0)
 ffma(14,14,16,15)
 f2fp_ab(14,ZR,14)
 ptr_arg_shl 12,1,2,1
 stg_u16(12,14,0)
 drain_sb0
 quit120
 SASS_END

; 10. add_residual: block 256.
; Slots: [0]=*X(f16), [1]=*Y(f16), [2]=count, [3]=*residual(f16).
kernel120 add_residual,4,16,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)
 arg_lo(3,2)
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 ptr_arg_shl 4,0,2,1
 ldg_u16(6,4,0)
 half_float(6,6,0)
 ptr_arg_shl 4,3,2,1
 ldg_u16(7,4,0)
 half_float(7,7,0)
 fadd(6,6,7)
 f2fp_ab(6,ZR,6)
 ptr_arg_shl 4,1,2,1
 stg_u16(4,6,0)
 drain_sb0
 quit120
 SASS_END

; 11. modulate_add: block 256 (fp32 + fp32 -> fp32).
; Slots: [0]=*X(f32), [1]=*Y(f32), [2]=count, [3]=*residual(f32).
kernel120 modulate_add,4,16,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)
 arg_lo(3,2)
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 ptr_arg_shl 4,0,2,2
 ldg_32(6,4,0)
 ptr_arg_shl 4,3,2,2
 ldg_32(7,4,0)
 fadd(6,6,7)
 ptr_arg_shl 4,1,2,2
 stg_32(4,6,0)
 drain_sb0
 quit120
 SASS_END

; 12. implicit: Causal THWC 3x3(x3) implicit GEMM (128x128x32 HMMA, 3-stage 48 KiB SMEM).
; Slots: [0]=*X(f16), [1]=*W(f16), [2]=*Y(f16), [3]=M, [4]=N, [5]=K,
;        [6]=layout, [7]=flags, [8]=*bias(f32), [9]=unused, [10]=*residual(f16),
;        [11]=H, [12]=W_dim, [13]=C.
; Persistent predicates across K-loop: P2 = (nb+a < N), P3 = (nb+a+64 < N).
; Registers: R0..63 accum, R64..111 LDSM, R112..119 ga0/ga1/gb0/gb1,
;   R120 smem_wr, R121..122 rd_a/rd_b, R123..124 ma/nb, R125 rem_k,
;   R126 bits0, R127 bits1, R128 ch, R129 col, R130 row, R131 ic,
;   R132..133 rowgap, R134..135 rowgap+framegap, R138..143 scratch.
%macro imp_bits_and_ptr 5
 ; %1=v_off(0/64), %2=bits_reg, %3=ptr_even, %4=a_reg, %5=b_reg
 ; Uses R33=ht, R34=wd, R35=ic, R20=M, R123=ma; scratch R40..50.
 iadd3(40,123,%4,ZR)
 %if %1 != 0
  iadd3_i(40,40,%1,ZR)    ; R40 = v = ma + a + off
 %endif
 udivmod_u32 43,44,40,34,45,46 ; R43 = v/wd, R44 = ix = v%wd
 udivmod_u32 47,48,43,33,45,46 ; R48 = iy = (v/wd)%ht
 isetp_u_i(P0,44,0,2)     ; ix == 0
 movi(%2,0x1ff)
 issue120 ctl_alu,P0,movi(%2,0x1b6)
 iadd3_i(44,44,1,ZR)
 isetp_u_r(P0,44,34,2)    ; ix+1 == wd
 issue120 ctl_alu,P0,and_i(%2,%2,0xdb)
 isetp_u_i(P0,48,0,2)     ; iy == 0
 issue120 ctl_alu,P0,and_i(%2,%2,0x1f8)
 iadd3_i(48,48,1,ZR)
 isetp_u_r(P0,48,33,2)    ; iy+1 == ht
 issue120 ctl_alu,P0,and_i(%2,%2,0x3f)
 isetp_u_r(P0,40,20,6)    ; v >= M
 issue120 ctl_alu,P0,movi(%2,0)
 imad_i(45,%2,512,%2)
 shl_i(46,%2,18)
 or_r(%2,46,45)           ; repeat 9-bit mask 3x (27 bits)
 imad_sub(40,40,1,34)     ; v - wd
 iadd3_i(40,40,-1,ZR)     ; v - wd - 1 (signed)
 imad(45,40,35,%5)        ; (v - wd - 1)*ic + b (signed)
 ptr_arg_shl_s %3,0,45,1  ; X + sext(u)*2
%endmacro

%macro imp_add64 2
 ; Add 64-bit value in %2..%2+1 to %1..%1+1 (uses P5).
 iadd3_cc(%1,P5,%1,%2,ZR)
 snop120 pred_ready
 iadd3_x((%1)+1,(%1)+1,(%2)+1,ZR,P5)
%endmacro

%macro imp_copy 1
 and_i(138,126,1)
 isetp_u_i(P0,138,0,5)
 and_i(138,127,1)
 isetp_u_i(P1,138,0,5)
 issue120 pred_ready,PT,isetp_s_i(P4,125,0,4)
 %assign %%i 0
 %rep 4
  ldgsts_raw(120,112+2*%%i,(%1)*16384+4096*%%i,%%i,ctrl(4,1,7,1,0,0),P4)
  %assign %%i %%i+1
 %endrep
 ldgdepbar
 %assign sb_pending 0
 snop120 wait120(2)
 fast(iadd3_i_cc(112,P4,112,64,ZR))
 fast(iadd3_i_cc(114,P5,114,64,ZR))
 fast(iadd3_i_cc(116,P6,116,64,ZR))
 snop120 pred_ready
 fast(iadd3_x(113,ZR,113,ZR,P4))
 fast(iadd3_x(115,ZR,115,ZR,P5))
 fast(iadd3_x(117,ZR,117,ZR,P6))
 iadd3_i_cc(118,P4,118,64,ZR)
 snop120 pred_ready
 iadd3_x(119,ZR,119,ZR,P4)
 iadd3_i(125,125,-32,ZR)
 iadd3_i(128,128,-32,ZR)
 isetp_u_i(P5,128,0,5)    ; ch != 0 (CTA-uniform)
 jump120 %%cont,P5
 movr(128,131)            ; ch = ic
 shr_u_i(126,126,1)
 shr_u_i(127,127,1)
 iadd3_i(129,129,-1,ZR)
 isetp_u_i(P5,129,0,5)    ; col != 0 (CTA-uniform)
 jump120 %%cont,P5
 movi(129,3)              ; col = 3
 iadd3_i(130,130,-1,ZR)
 isetp_u_i(P5,130,0,2)    ; row == 0 (CTA-uniform)
 jump120 %%frame,P5
 imp_add64 112,132
 imp_add64 114,132
 jump120 %%cont
%%frame:
 movi(130,3)
 imp_add64 112,134
 imp_add64 114,134
%%cont:
%endmacro

%macro imp_step 1
 depbar_le1
 bar_sync0
 nt_load %1,0
 imp_copy ((%1)+2) % 3
 snop120 ctrl(1,1,7,7,12,0)
 fast(xor_i(121,121,32))
 xor_i(122,122,32)
 nt_load %1,1
 stripe 0,64,72,0
 stripe 32,68,72,0
 snop120 ctrl(1,1,7,7,12,0)
 fast(xor_i(121,121,32))
 xor_i(122,122,32)
 fast(isetp_s_i(P6,125,-64,3))
 stripe 0,88,96,0
 stripe 32,92,96,0
 jump120 .imp_done,P6
%endmacro

kernel120 implicit,14,152,49152,1
 tile_origin 16,123,124   ; R16=tid, R17=lane, R18=warp, R20=M, R21=N, R22=K, R123=ma, R124=nb
 shr_u_i(23,16,2)         ; R23 = a = tid >> 2
 and_i(24,16,3)
 shl_i(24,24,3)           ; R24 = b = (tid & 3) << 3
 shr_u_i(25,16,3)
 and_i(25,25,3)
 xor_r(25,25,16)
 shl_i(120,25,4)          ; R120 = smem_wr
 arg_lo(33,11)            ; R33 = ht (H)
 arg_lo(34,12)            ; R34 = wd (W)
 arg_lo(35,13)            ; R35 = ic (C)
 movr(131,35)             ; R131 = ic
 movr(128,35)             ; R128 = ch = ic
 movi(129,3)              ; R129 = col = 3
 movi(130,3)              ; R130 = row = 3
 ; rowgap = (wd - 3) * ic * 2 (64-bit signed)
 iadd3_i(36,34,-3,ZR)
 imad(36,36,35,ZR)
 imad_shl(132,36,2,ZR)
 imad_hi_s_i(133,36,2,ZR)
 ; framegap = (ht - 3) * wd * ic * 2 (64-bit signed)
 iadd3_i(36,33,-3,ZR)
 imad(36,36,34,ZR)
 imad(36,36,35,ZR)
 imad_shl(134,36,2,ZR)
 imad_hi_s_i(135,36,2,ZR)
 ; R134..135 = rowgap + framegap
 imp_add64 134,132
 ; ga0/bits0 and ga1/bits1
 imp_bits_and_ptr 0,126,112,23,24
 imp_bits_and_ptr 64,127,114,23,24
 ; gb0/gb1 and persistent P2/P3
 iadd3(26,23,124,ZR)
 imad(27,26,22,24)
 ptr_arg_shl 116,1,27,1
 imad_wide_i(118,22,128,116)
 isetp_u_r(P2,26,21,1)    ; P2 = (nb+a < N)
 iadd3_i(26,26,64,ZR)
 isetp_u_r(P3,26,21,1)    ; P3 = (nb+a+64 < N)
 matrix_lane 0,32
 movr(121,32)
 matrix_lane 1,32
 movr(122,32)
 movr(125,22)             ; R125 = rem_k = K
 imp_copy 0
 imp_copy 1
 %assign i 0
 %rep 32
  fast(clear_pair(2*i))
  %assign i i+1
 %endrep
.imp_loop:
 imp_step 0
 imp_step 1
 imp_step 2
 jump120 .imp_loop
.imp_done:
 depbar_le0
 output_lane 32,123,124   ; R98=m, R99=n
 arg_lo(104,4)            ; R104 = N
 arg_lo(105,7)            ; R105 = flags
 ldcu_32(8,PARAM_BASE+24) ; UR8 = M
 drain_sb0
 and_i(106,105,1)
 isetp_u_i(P5,106,0,5)    ; P5 = has_bias
 and_i(106,105,16)
 isetp_u_i(P6,106,0,5)    ; P6 = has_residual
 ; Preload bias pairs R64..79 (zero if no bias or col >= N)
 %assign j 0
 %rep 8
  clear_pair(64+2*j)
  iadd3_i(107,99,8*j,ZR)
  isetp_u_r(P0,107,104,1)
  pand120(P1,P0,P5)
  ptr_arg_shl 108,8,107,2
  issue120 ctl_slow,P1,ldg_64(64+2*j,108,0)
  snop120 wait120(1)
  %assign j j+1
 %endrep
 ; Write 4 rows (m+0, m+8, m+16, m+24), per-col bounds check
 %assign ri 0
 %rep 4
  %assign a 32*(ri/2)+2*(ri&1)
  issue120 pred_ready,PT,isetp_u_ur(P0,98,8,6)
  quit120_p P0
  imad(103,98,104,99)     ; row*N + n
  ptr_arg_shl 106,2,103,1 ; &Y[row, n]
  ptr_arg_shl 108,10,103,1 ; &residual[row, n]
  %assign j 0
  %rep 8
   iadd3_i(110,99,8*j,ZR)
   isetp_u_r(P0,110,104,1)
   fadd(a+4*j,a+4*j,64+2*j)
   fadd(a+4*j+1,a+4*j+1,65+2*j)
   pand120(P1,P0,P6)
   movr(111,ZR)
   issue120 ctl_slow,P1,ldg_32(111,108,16*j)
   snop120 wait120(1)
   half_float(112,111,0)
   half_float(113,111,1)
   issue120 ctl_alu,P1,fadd(a+4*j,a+4*j,112)
   issue120 ctl_alu,P1,fadd(a+4*j+1,a+4*j+1,113)
   f2fp_ab(111,a+4*j+1,a+4*j)
   issue120 ctl_store,P0,stg_32(106,111,16*j)
   snop120 wait120(1)
   %assign j j+1
  %endrep
  %if ri < 3
   iadd3_i(98,98,8,ZR)
  %endif
  %assign ri ri+1
 %endrep
 quit120
 SASS_END

; 13. lora_pack: unpack unaligned fp16/bf16/fp32 LoRA B & A into padded workspace + gate.
; Slots: [0]=raw_B, [1]=raw_A, [2]=workspace, [3]=M, [4]=N, [5]=rank, [6]=K,
;        [7]=B_fmt, [8]=A_fmt, [9]=mult(f32).
kernel120 lora_pack,10,32,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,3)              ; R3 = M
 arg_lo(4,4)              ; R4 = N
 arg_lo(5,5)              ; R5 = rank
 arg_lo(6,6)              ; R6 = K
 ; Write gate[i] = mult if i < N
 isetp_u_r(P0,2,4,1)
 jump120 .lp_no_gate,NP0
 arg_lo(7,9)              ; R7 = mult
 iadd3(8,3,4,ZR)          ; M + N
 imad(8,8,6,ZR)           ; (M+N)*K
 shl_i(8,8,1)             ; (M+N)*K*2 bytes
 imad_i(8,2,4,8)          ; + i*4 bytes
 ptr_arg_shl 10,2,8,0
 stg_32(10,7,0)
 drain_sb0
.lp_no_gate:
 ptr_arg_shl 12,2,2,1     ; R12..13 = dst = workspace + i*2
 imad(7,3,6,ZR)           ; R7 = count = M * K
 isetp_u_r(P0,2,7,6)      ; i >= M*K?
 jump120 .lp_down,P0
 ; Up matrix B[M, rank] -> workspace[M, K]
 arg_64(14,0)             ; R14..15 = raw_B
 arg_lo(16,7)             ; R16 = B_fmt
 udivmod_u32 19,20,2,6,21,22 ; R19 = row = i/K, R20 = col = i%K
 isetp_u_r(P0,20,5,6)     ; P0 = (col >= rank)
 imad(17,19,5,20)         ; R17 = j = row*rank + col
 jump120 .lp_load
.lp_down:
 imad_sub(17,2,1,7)       ; R17 = j = i - M*K
 imad(7,4,6,ZR)           ; count = N * K
 isetp_u_r(P0,17,7,6)     ; j >= N*K?
 quit120_p P0
 arg_64(14,1)             ; R14..15 = raw_A
 arg_lo(16,8)             ; R16 = A_fmt
 ; Complete tiles: ((M|N)&127) | (K&31) == 0 -> transpose A
 or_r(18,3,4)
 and_i(18,18,127)
 and_i(19,6,31)
 or_r(18,18,19)
 isetp_u_i(P1,18,0,5)
 jump120 .lp_plain,P1
 udivmod_u32 19,20,17,6,21,22 ; R19 = x = j/K, R20 = y = j%K
 isetp_u_r(P0,20,5,6)     ; P0 = (y >= rank)
 imad(17,20,4,19)         ; R17 = y*N + x
 jump120 .lp_load
.lp_plain:
 imad(7,4,5,ZR)           ; N * rank
 isetp_u_r(P0,17,7,6)     ; P0 = (j >= N*rank)
.lp_load:
 movi(24,0)
 jump120 .lp_store,P0     ; padded zero
 ; Unaligned byte load at src + j * (fmt == 2 ? 4 : 2)
 isetp_u_i(P1,16,2,2)     ; fmt == 2 (fp32)?
 movi(18,2)
 issue120 ctl_alu,P1,movi(18,4)
 imad(20,17,18,ZR)        ; lo(j * stride)
 imad_hi_u(21,17,18,ZR)   ; hi(j * stride)
 iadd3_cc(14,P2,14,20,ZR)
 snop120 pred_ready
 iadd3_x(15,15,21,ZR,P2)
 ldg_u8(24,14,0)
 ldg_u8(25,14,1)
 shl_i(25,25,8)
 or_r(24,24,25)           ; R24 = u16 low
 isetp_u_i(P1,16,0,2)     ; fmt == 0 (fp16)?
 jump120 .lp_store,P1
 isetp_u_i(P1,16,1,2)     ; fmt == 1 (bf16)?
 jump120 .lp_f32,NP1
 shl_i(24,24,16)          ; bf16 -> f32
 f2fp_ab(24,ZR,24)        ; f32 -> f16
 jump120 .lp_store
.lp_f32:
 ldg_u8(26,14,2)
 ldg_u8(27,14,3)
 shl_i(26,26,16)
 shl_i(27,27,24)
 or_r(24,24,26)
 or_r(24,24,27)
 f2fp_ab(24,ZR,24)
.lp_store:
 stg_u16(12,24,0)
 drain_sb0
 quit120
 SASS_END


; =============================================================================
; Sampling (5) + 3D VAE / TAEHV (8) = 13 kernels
; =============================================================================

; 64-bit integer add: %1..%1+1 = %2..%2+1 + %3..%3+1 (clobbers P5).
%macro add64_r 3
 iadd3_cc(%1,P5,%2,%3,ZR)
 snop120 pred_ready
 iadd3_x((%1)+1,(%2)+1,(%3)+1,ZR,P5)
%endmacro

; 64-bit integer sub: %1..%1+1 = %2..%2+1 - %3..%3+1 (clobbers %4..%4+1, P5).
%macro sub64_r 4
 xor_i(%4,%3,-1)
 xor_i((%4)+1,(%3)+1,-1)
 iadd3_i_cc(%4,P5,%4,1,ZR)
 snop120 pred_ready
 iadd3_x((%4)+1,(%4)+1,ZR,ZR,P5)
 iadd3_cc(%1,P5,%2,%4,ZR)
 snop120 pred_ready
 iadd3_x((%1)+1,(%2)+1,(%4)+1,ZR,P5)
%endmacro

; Full warp butterfly fp32 max reduction in reg %1 (clobbers %2).
%macro warp_max_f32 2
 %assign %%x 16
 %rep 5
  shfl_bfly(%2,%1,%%x)
  fmax(%1,%1,%2)
  %assign %%x %%x/2
 %endrep
%endmacro

; -----------------------------------------------------------------------------
; sampling.ptx (5 kernels)
; -----------------------------------------------------------------------------

; 1. unpack_weights: unpack [N/16,K,16] fp16 or [N/16,K/4,16,4] int8 panels.
; Slots: [0]=a(*src), [1]=b(*dst_f16/0), [2]=n, [3]=k, [4]=m, [5]=c(*scale), [6]=d(*dst_i8/0).
kernel120 unpack_weights,7,32,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,2)              ; R3 = n
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 arg_lo(4,3)              ; R4 = k
 arg_lo(5,4)              ; R5 = m
 udivmod_u32 21,7,2,4,8,9 ; R21 = r = i/k (R20 scratch), R7 = j = i%k
 movr(6,21)
 and_i(10,6,15)           ; R10 = l = r & 15
 and_i(11,6,-16)          ; R11 = u = r & ~15
 isetp_u_i(P0,5,3,2)      ; m == 3 (INT8)?
 jump120 .uw_int8,P0
 ; FP16 panel
 iadd3_i(12,4,1,ZR)
 and_i(12,12,-2)          ; v = (k + 1) & ~1
 imad(13,11,12,10)        ; w = u*v + l
 imad_i(13,7,16,13)       ; w = j*16 + w
 ptr_arg_shl 14,0,13,1
 ldg_u16(16,14,0)
 jump120 .uw_store
.uw_int8:
 iadd3_i(12,4,3,ZR)
 and_i(12,12,-4)          ; v = (k + 3) & ~3
 and_i(13,7,-4)           ; w = j & ~3
 and_i(7,7,3)             ; j &= 3
 imad_i(7,10,4,7)         ; j = l*4 + j
 imad_i(7,13,16,7)        ; j = w*16 + j
 imad(7,11,12,7)          ; j = u*v + j
 ptr_arg_shl 14,0,7,0
 ldg_s8(12,14,0)          ; R12 = (s32)(s8)src[j]
 arg_lo(18,6)
 arg_hi(19,6)
 or_r(18,18,19)
 isetp_u_i(P0,18,0,2)     ; d == 0?
 jump120 .uw_dequant,P0
 ptr_arg_shl 14,6,2,0
 stg_u8(14,12,0)
 drain_sb0
 arg_lo(18,1)
 arg_hi(19,1)
 or_r(18,18,19)
 isetp_u_i(P0,18,0,2)     ; b == 0?
 quit120_p P0
.uw_dequant:
 i2fp_s32(16,12)          ; x = (f32)(s32)v
 ptr_arg_shl 14,5,6,2
 ldg_32(17,14,0)          ; y = scale[r]
 fmul(16,16,17)
 f2fp_ab(16,ZR,16)
.uw_store:
 ptr_arg_shl 14,1,2,1
 stg_u16(14,16,0)
 drain_sb0
 quit120
 SASS_END

; 2. denoise: CFG + Euler/x0/noise flow-matching update.
; Slots: [0]=a(*latent), [1]=b(*pos), [2]=n, [3]=c(*neg/0), [4]=d(*x0),
;        [5]=e(*next_noise/0), [6]=f(cfg), [7]=g(dt), [8]=q(sigma), [9]=u(mode).
kernel120 denoise,10,32,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,2)              ; R3 = n
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 ptr_arg_shl 4,1,2,2
 ldg_32(10,4,0)           ; R10 = y = pos[i]
 arg_lo(6,3)
 arg_hi(7,3)
 or_r(6,6,7)
 isetp_u_i(P0,6,0,2)      ; c == 0?
 jump120 .dn_nocfg,P0
 ptr_arg_shl 4,3,2,2
 ldg_32(11,4,0)           ; R11 = z = neg[i]
 arg_lo(12,6)             ; R12 = cfg
 fsub(10,10,11)
 ffma(10,10,12,11)        ; y = (y - z)*cfg + z
.dn_nocfg:
 ptr_arg_shl 14,0,2,2     ; R14..15 = &latent[i]
 ldg_32(13,14,0)          ; R13 = x = latent[i]
 arg_lo(16,8)             ; R16 = sigma
 fneg(16,16)              ; -sigma
 ffma(11,16,10,13)        ; R11 = z = (-sigma)*y + x
 ptr_arg_shl 4,4,2,2
 stg_32(4,11,0)           ; x0[i] = z
 arg_lo(17,7)             ; R17 = dt
 ffma(13,17,10,13)        ; x = dt*y + x
 arg_lo(18,9)             ; R18 = mode
 isetp_u_i(P0,18,1,2)
 issue120 ctl_alu,P0,movr(13,10)
 isetp_u_i(P0,18,2,2)
 issue120 ctl_alu,P0,movr(13,11)
 arg_lo(6,5)
 arg_hi(7,5)
 or_r(6,6,7)
 isetp_u_i(P0,6,0,2)      ; e == 0?
 jump120 .dn_store,P0
 ptr_arg_shl 4,5,2,2
 ldg_32(10,4,0)           ; y = next_noise[i]
 fsub(10,10,11)           ; y - z
 ffma(13,17,10,11)        ; x = dt*(y - z) + z
.dn_store:
 stg_32(14,13,0)
 drain_sb0
 quit120
 SASS_END

; 3. delta_cache: store (u==0) or apply (u!=0) residual cache delta.
; Slots: [0]=a(*buf_f16), [1]=b(*ref_f16), [2]=n, [3]=c(*cache_f32), [4]=f(scale), [5]=u(mode).
kernel120 delta_cache,6,24,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,2)
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 ptr_arg_shl 4,0,2,1      ; &a[i]
 ptr_arg_shl 6,1,2,1      ; &b[i]
 ptr_arg_shl 8,3,2,2      ; &c[i]
 ldg_u16(10,6,0)
 half_float(10,10,0)      ; R10 = x = (f32)b[i]
 arg_lo(11,5)             ; u
 isetp_u_i(P0,11,0,5)     ; u != 0?
 jump120 .dc_apply,P0
 ldg_u16(12,4,0)
 half_float(12,12,0)      ; y = (f32)a[i]
 fsub(12,12,10)
 stg_32(8,12,0)
 drain_sb0
 quit120
.dc_apply:
 ldg_32(12,8,0)           ; y = c[i]
 arg_lo(13,4)             ; scale
 ffma(10,12,13,10)        ; x = y*scale + x
 f2fp_ab(10,ZR,10)
 stg_u16(4,10,0)
 drain_sb0
 quit120
 SASS_END

; 4. silu_half: fp32 -> SiLU -> fp16.
; Slots: [0]=a(*src_f32), [1]=b(*dst_f16), [2]=n.
kernel120 silu_half,3,24,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)
 arg_lo(3,2)
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 ptr_arg_shl 4,0,2,2
 ldg_32(6,4,0)            ; R6 = x
 fmul_i(7,6,0xbfb8aa3b)   ; -x * log2(e)
 mufu_ex2(7,7)
 fadd_i(7,7,0x3f800000)   ; 1 + exp(-x)
 fdiv_f32 6,6,7,8,9,10,11 ; x / (1 + exp(-x))
 f2fp_ab(6,ZR,6)
 ptr_arg_shl 4,1,2,1
 stg_u16(4,6,0)
 drain_sb0
 quit120
 SASS_END

; 5. cast_weights: unaligned fp16/bf16/fp32 -> fp32/fp16.
; Slots: [0]=src, [1]=dst, [2]=n, [3]=fmt(0=f16,1=bf16,2=f32), [4]=kind(0=f32,2=f16).
kernel120 cast_weights,5,24,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,2)              ; R3 = n
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 arg_lo(4,3)              ; R4 = fmt
 arg_lo(5,4)              ; R5 = kind
 isetp_u_i(P1,4,2,2)      ; wide = (fmt == 2)
 movi(6,2)
 issue120 ctl_alu,P1,movi(6,4)
 arg_64(8,0)              ; R8..9 = src
 imad(10,2,6,ZR)
 imad_hi_u(11,2,6,ZR)
 add64_r 8,8,10
 ldg_u8(12,8,0)
 ldg_u8(13,8,1)
 shl_i(13,13,8)
 or_r(12,12,13)           ; R12 = lo 16 bits
 isetp_u_i(P0,4,0,2)      ; fmt == 0 (fp16)?
 jump120 .cw_not_f16,NP0
 half_float(12,12,0)
 jump120 .cw_store
.cw_not_f16:
 jump120 .cw_f32,P1
 shl_i(12,12,16)          ; bf16 -> f32
 jump120 .cw_store
.cw_f32:
 ldg_u8(14,8,2)
 ldg_u8(15,8,3)
 shl_i(14,14,16)
 shl_i(15,15,24)
 or_r(12,12,14)
 or_r(12,12,15)
.cw_store:
 isetp_u_i(P0,5,0,2)      ; kind == 0 (fp32)?
 jump120 .cw_out_f16,NP0
 ptr_arg_shl 8,1,2,2
 stg_32(8,12,0)
 drain_sb0
 quit120
.cw_out_f16:
 f2fp_ab(12,ZR,12)
 ptr_arg_shl 8,1,2,1
 stg_u16(8,12,0)
 drain_sb0
 quit120
 SASS_END

; -----------------------------------------------------------------------------
; vae_conv3d.ptx (8 kernels)
; -----------------------------------------------------------------------------

; 6. vae_latent: CTHW f32 -> THWC f16 with affine denorm or 3*tanh(x/3).
; Slots: [0]=*CTHW(f32), [1]=*THWC(f16), [2]=*mean(f32/0), [3]=*std(f32),
;        [4]=total_pixels, [5]=chunk_pixels, [6]=first_pixel.
kernel120 vae_latent,7,24,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 shr_u_i(3,2,4)           ; R3 = p = i >> 4
 and_i(4,2,15)            ; R4 = c = i & 15
 arg_lo(5,5)              ; n = chunk_pixels
 isetp_u_r(P0,3,5,6)
 quit120_p P0
 arg_lo(6,6)              ; off = first_pixel
 arg_lo(7,4)              ; t = total_pixels
 iadd3(3,3,6,ZR)          ; p + off
 imad(3,4,7,3)            ; c*t + p + off
 ptr_arg_shl 8,0,3,2
 ldg_32(10,8,0)           ; R10 = f
 arg_lo(12,2)
 arg_hi(13,2)
 or_r(12,12,13)
 isetp_u_i(P0,12,0,2)     ; mean == 0?
 jump120 .vl_clamp,P0
 ptr_arg_shl 8,2,4,2
 ldg_32(11,8,0)           ; mean[c]
 ptr_arg_shl 8,3,4,2
 ldg_32(12,8,0)           ; std[c]
 ffma(10,10,12,11)        ; f*std + mean
 jump120 .vl_out
.vl_clamp:
 fmul_i(10,10,0x3eaaaaab) ; f / 3
 mufu_tanh(10,10)
 fmul_i(10,10,0x40400000) ; * 3
.vl_out:
 f2fp_ab(10,ZR,10)
 ptr_arg_shl 8,1,2,1
 stg_u16(8,10,0)
 drain_sb0
 quit120
 SASS_END

; Helper for vae_gather FAST 3x3 tap: load 128-bit if pred reg %2 != 0, else 0, store at [R12..13], R12..13 += R14..15.
; %1 = addr even reg, %2 = pred GPR (or ZR for unconditional load).
%macro vg_fast_tap 2
 %if %2 == ZR
  ldg_128(40,%1,0)
 %else
  clear_pair(40)
  clear_pair(42)
  isetp_u_i(P0,%2,0,5)
  issue120 ctl_slow,P0,ldg_128(40,%1,0)
  snop120 wait120(1)
 %endif
 stg_128(12,40,0)
 drain_sb0
 add64_r 12,12,14
%endmacro

; 7. vae_gather: 16-byte sector im2col/pair/upsample gather for VAE & TAEHV.
; Slots: [0]=*src, [1]=*dst, [2]=m(tile_pixels), [3]=base, [4]=h, [5]=w, [6]=c(C/8), [7]=taps, [8]=up.
kernel120 vae_gather,9,64,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,2)              ; R3 = m
 arg_lo(4,3)              ; R4 = base
 arg_lo(5,4)              ; R5 = h
 arg_lo(6,5)              ; R6 = w
 arg_lo(7,6)              ; R7 = c
 arg_lo(8,7)              ; R8 = taps
 arg_lo(9,8)              ; R9 = up
 udivmod_u32 23,11,2,7,20,21 ; R23 = p = i/c (R22 scratch), R11 = col = i%c
 movr(10,23)
 isetp_u_r(P0,10,3,6)
 quit120_p P0
 imad(20,10,8,ZR)         ; p * taps
 imad(20,20,7,11)         ; p*taps*c + col
 ptr_arg_shl 12,1,20,4    ; R12..13 = b = dst + (p*taps*c + col)*16
 imad_shl(14,7,16,ZR)
 imad_hi_u_i(15,7,16,ZR)  ; R14..15 = step = c*16 (64-bit)
 isetp_u_i(P0,8,2,5)      ; taps != 2?
 jump120 .vg_spatial,P0
 ; taps == 2: [current, previous] pair
 imad(22,10,7,11)
 ptr_arg_shl 20,0,22,4    ; R20..21 = a = &src[p, col]
 imad(18,5,6,ZR)          ; hw = h*w
 isetp_u_r(P1,10,18,6)    ; P1 = valid = (p >= hw)
 ldg_128(40,20,0)         ; v0..v3
 imad(22,18,7,ZR)         ; hw*c
 imad_shl(24,22,16,ZR)
 imad_hi_u_i(25,22,16,ZR) ; R24..25 = hw*c*16
 sub64_r 20,20,24,48      ; a -= hw*c*16
 clear_pair(44)
 clear_pair(46)
 issue120 ctl_slow,P1,ldg_128(44,20,0)
 snop120 wait120(1)
 stg_128(12,40,0)
 drain_sb0
 add64_r 12,12,14
 stg_128(12,44,0)
 drain_sb0
 quit120
.vg_spatial:
 iadd3(10,10,4,ZR)        ; p += base
 udivmod_u32 21,19,10,6,22,23 ; R21 = z = p/w (R20 scratch), R19 = x = p%w
 udivmod_u32 25,20,21,5,22,23 ; R25 = z = z/h (R24 scratch), R20 = y = z%h
 movr(21,25)
 ; up == 2: x=2x+1, y=2y+1, h*=2, w*=2
 isetp_u_i(P0,9,2,2)
 issue120 ctl_alu,P0,shl_i(19,19,1)
 issue120 ctl_alu,P0,iadd3_i(19,19,1,ZR)
 issue120 ctl_alu,P0,shl_i(20,20,1)
 issue120 ctl_alu,P0,iadd3_i(20,20,1,ZR)
 issue120 ctl_alu,P0,iadd3(5,5,5,ZR)
 issue120 ctl_alu,P0,iadd3(6,6,6,ZR)
 ; up == 3: z = 2z + 1
 isetp_u_i(P0,9,3,2)
 issue120 ctl_alu,P0,shl_i(21,21,1)
 issue120 ctl_alu,P0,iadd3_i(21,21,1,ZR)
 ; if up > 1: up = 0
 isetp_u_i(P0,9,1,4)
 issue120 ctl_alu,P0,movi(9,0)
 ; h >>= up; w >>= up; (up is 0 or 1)
 isetp_u_i(P0,9,1,2)
 issue120 ctl_alu,P0,shr_u_i(5,5,1)
 issue120 ctl_alu,P0,shr_u_i(6,6,1)
 imad(18,5,6,ZR)          ; hw = h * w
 ; taps == 1: nearest frame copy
 isetp_u_i(P0,8,1,5)
 jump120 .vg_conv,P0
 shr_u_i(22,19,1)         ; dx = x >> 1
 shr_u_i(23,20,1)         ; dy = y >> 1
 imad(24,23,6,22)         ; dy*w + dx
 imad(24,21,18,24)        ; z*hw + dy*w + dx
 imad(24,24,7,11)         ; *c + col
 ptr_arg_shl 26,0,24,4
 ldg_128(40,26,0)
 stg_128(12,40,0)
 drain_sb0
 quit120
.vg_conv:
 isetp_u_i(P0,8,18,2)
 jump120 .vg_general,P0
 isetp_u_i(P0,8,3,2)
 jump120 .vg_general,P0
 ; FAST 3x3 path (taps == 9 or 27)
 movr(22,19)              ; dx = x
 movr(23,20)              ; dy = y
 isetp_u_i(P0,9,1,2)
 issue120 ctl_alu,P0,shr_u_i(22,22,1)
 issue120 ctl_alu,P0,shr_u_i(23,23,1)
 imad(24,23,6,22)
 imad(24,21,18,24)
 imad(24,24,7,11)
 ptr_arg_shl 22,0,24,4    ; R22..23 = center
 imad(26,6,7,ZR)
 imad_shl(24,26,16,ZR)
 imad_hi_u_i(25,26,16,ZR) ; R24..25 = row = w*c*16
 imad(28,18,7,ZR)
 imad_shl(26,28,16,ZR)
 imad_hi_u_i(27,28,16,ZR) ; R26..27 = frame = hw*c*16
 ; west=step, east=step, north=row, south=row
 movr(28,14)
 movr(29,15)
 movr(30,14)
 movr(31,15)
 movr(32,24)
 movr(33,25)
 movr(34,24)
 movr(35,25)
 isetp_u_i(P0,9,0,2)
 jump120 .vg_bounds,P0
 and_i(46,19,1)
 isetp_u_i(P0,46,0,2)     ; (x&1)==0 -> east=0, else west=0
 issue120 ctl_alu,P0,movi(30,0)
 issue120 ctl_alu,P0,movi(31,0)
 issue120 ctl_alu,NP0,movi(28,0)
 issue120 ctl_alu,NP0,movi(29,0)
 and_i(46,20,1)
 isetp_u_i(P0,46,0,2)     ; (y&1)==0 -> south=0, else north=0
 issue120 ctl_alu,P0,movi(34,0)
 issue120 ctl_alu,P0,movi(35,0)
 issue120 ctl_alu,NP0,movi(32,0)
 issue120 ctl_alu,NP0,movi(33,0)
 shl_i(6,6,1)             ; w <<= 1
 shl_i(5,5,1)             ; h <<= 1
.vg_bounds:
 ; Store left/right/top/bottom as 0/1 in R48..51
 isetp_u_i(P0,19,0,5)
 movi(48,0)
 issue120 ctl_alu,P0,movi(48,1) ; R48 = left
 iadd3_i(19,19,1,ZR)
 isetp_u_r(P0,19,6,1)
 movi(49,0)
 issue120 ctl_alu,P0,movi(49,1) ; R49 = right
 isetp_u_i(P0,20,0,5)
 movi(50,0)
 issue120 ctl_alu,P0,movi(50,1) ; R50 = top
 iadd3_i(20,20,1,ZR)
 isetp_u_r(P0,20,5,1)
 movi(51,0)
 issue120 ctl_alu,P0,movi(51,1) ; R51 = bottom
 and_r(52,48,50)          ; R52 = inside0 (left & top)
 and_r(53,49,50)          ; R53 = inside2 (right & top)
 and_r(54,48,51)          ; R54 = inside6 (left & bottom)
 and_r(55,49,51)          ; R55 = inside8 (right & bottom)
.vg_fast:
 sub64_r 36,22,32,46      ; R36..37 = prev = center - north
 add64_r 38,22,34         ; R38..39 = next = center + south
 ; Row -1: prev-west, prev, prev+east
 sub64_r 44,36,28,46
 vg_fast_tap 44,52
 vg_fast_tap 36,50
 add64_r 44,36,30
 vg_fast_tap 44,53
 ; Row 0: center-west, center, center+east
 sub64_r 44,22,28,46
 vg_fast_tap 44,48
 vg_fast_tap 22,ZR
 add64_r 44,22,30
 vg_fast_tap 44,49
 ; Row +1: next-west, next, next+east
 sub64_r 44,38,28,46
 vg_fast_tap 44,54
 vg_fast_tap 38,51
 add64_r 44,38,30
 vg_fast_tap 44,55
 add64_r 22,22,26         ; center += frame
 iadd3_i(8,8,-9,ZR)
 isetp_u_i(P0,8,0,5)
 jump120 .vg_fast,P0
 quit120
.vg_general:
 isetp_u_i(P0,8,18,2)
 movi(22,0)
 issue120 ctl_alu,P0,movi(22,1) ; R22 = pair
 isetp_u_i(P0,8,3,2)
 movi(23,0)
 issue120 ctl_alu,P0,movi(23,1) ; R23 = point
 movi(24,0)               ; R24 = k = 0
 movi(32,3)               ; R32 = 3 (divisor)
.vg_gen_loop:
 movr(25,24)
 isetp_u_i(P0,22,0,5)
 issue120 ctl_alu,P0,shr_u_i(25,25,1) ; j = k >> pair
 udivmod_u32 47,26,25,32,44,45 ; R26 = dx = j%3, R47 = j/3 (R46 scratch)
 movr(25,47)
 udivmod_u32 47,27,25,32,44,45 ; R27 = dy = j%3, R47 = dt = j/3 (R46 scratch)
 movr(28,47)
 iadd3(26,26,19,ZR)
 iadd3_i(26,26,-1,ZR)     ; dx + x - 1
 iadd3(27,27,20,ZR)
 iadd3_i(27,27,-1,ZR)     ; dy + y - 1
 isetp_u_i(P0,9,1,2)      ; up == 1?
 issue120 ctl_alu,P0,shr_u_i(26,26,1)
 issue120 ctl_alu,P0,shr_u_i(27,27,1)
 isetp_u_i(P0,23,0,5)     ; point?
 issue120 ctl_alu,P0,movr(26,19)
 issue120 ctl_alu,P0,movr(27,20)
 issue120 ctl_alu,P0,movr(28,24)
 iadd3(28,28,21,ZR)       ; dt += z
 isetp_u_i(P0,22,0,5)     ; pair?
 and_i(29,24,1)           ; k & 1
 issue120 ctl_alu,P0,imad_sub(28,21,1,29) ; dt = z - (k & 1)
 isetp_u_r(P1,26,6,1)     ; dx < w
 isetp_u_r(P2,27,5,1)     ; dy < h
 pand120(P1,P1,P2)
 isetp_s_i(P2,28,0,6)     ; dt >= 0 (signed)
 pand120(P1,P1,P2)
 imad(29,27,6,26)         ; dy*w + dx
 imad(29,28,18,29)        ; dt*hw + dy*w + dx
 imad(29,29,7,11)         ; *c + col
 ptr_arg_shl 30,0,29,4    ; R30..31 = a
 clear_pair(40)
 clear_pair(42)
 issue120 ctl_slow,P1,ldg_128(40,30,0)
 snop120 wait120(1)
 stg_128(12,40,0)
 drain_sb0
 add64_r 12,12,14
 iadd3_i(24,24,1,ZR)
 isetp_u_r(P0,24,8,1)
 jump120 .vg_gen_loop,P0
 quit120
 SASS_END

; 8. vae_post: mode 0 = ReLU fp16x2, mode 1 = temporal split, mode 2 = QKV split.
; Slots: [0]=*src, [1]=*dst, [2]=n(pixels), [3]=c(C), [4]=mode, [5]=hw.
kernel120 vae_post,6,32,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,2)              ; n
 arg_lo(4,3)              ; c
 arg_lo(5,4)              ; mode
 arg_lo(6,5)              ; hw
 iadd3_i(7,5,1,ZR)        ; r = mode + 1
 imad(3,3,7,ZR)           ; n *= r
 shr_u_i(4,4,3)           ; c >>= 3 (sectors of 8 fp16 = 16 bytes)
 udivmod_u32 21,9,2,4,10,11 ; R21 = p = i/c (R20 scratch), R9 = j = i%c
 movr(8,21)
 isetp_u_r(P0,8,3,6)
 quit120_p P0
 ptr_arg_shl 12,0,2,4
 ldg_128(16,12,0)         ; R16..19 (aligned to 4!)
 isetp_u_i(P0,5,0,5)      ; mode != 0?
 jump120 .vp_split,P0
 hmax2_zero(16,16)
 hmax2_zero(17,17)
 hmax2_zero(18,18)
 hmax2_zero(19,19)
 jump120 .vp_done
.vp_split:
 udivmod_u32 21,10,8,7,12,13 ; R10 = d = p%r, R21 = p/r (R20 scratch)
 movr(8,21)
 udivmod_u32 21,8,8,6,12,13  ; R21 = t = p/hw (R20 scratch), R8 = p%hw
 movr(11,21)
 imad(11,11,7,10)         ; t = t*r + d
 imad(8,11,6,8)           ; p = t*hw + p
 imad(2,8,4,9)            ; i = p*c + j
.vp_done:
 ptr_arg_shl 12,1,2,4
 stg_128(12,16,0)
 drain_sb0
 quit120
 SASS_END

; 9. vae_norm: RMSNorm (1 warp per pixel, 8 warps/CTA = block 256) + optional SiLU.
; Slots: [0]=*src(f16), [1]=*dst(f16), [2]=*gamma(f32), [3]=n(pixels), [4]=c(C), [5]=silu.
kernel120 vae_norm,6,36,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 shr_u_i(2,0,5)           ; warp
 imad_i(3,1,8,2)          ; row = ctaid.x * 8 + warp
 arg_lo(4,3)              ; n
 isetp_u_r(P0,3,4,6)
 quit120_p P0
 arg_lo(5,4)              ; c
 arg_lo(6,5)              ; silu
 imad(7,3,5,ZR)           ; row * c
 ptr_arg_shl 8,0,7,1      ; R8..9 = a
 ptr_arg_shl 10,1,7,1     ; R10..11 = b
 and_i(12,0,31)           ; R12 = lane
 iadd3_i(13,5,31,ZR)
 and_i(13,13,-32)         ; R13 = c_pad (uniform warp loop)
 movr(14,ZR)              ; R14 = sum = 0.0f
 movr(15,12)              ; R15 = j = lane
.vn_sum:
 isetp_u_r(P0,15,13,6)
 jump120 .vn_red,P0
 isetp_u_r(P1,15,5,1)
 shl_i(16,15,1)
 iadd3_cc(18,P2,8,16,ZR)
 snop120 pred_ready
 iadd3_x(19,ZR,9,ZR,P2)
 movr(20,ZR)
 issue120 ctl_slow,P1,ldg_u16(20,18,0)
 snop120 wait120(1)
 half_float(20,20,0)
 issue120 ctl_alu,P1,ffma(14,20,20,14)
 iadd3_i(15,15,32,ZR)
 jump120 .vn_sum
.vn_red:
 warp_sum_f32 14,16
 i2fp_u32(17,5)           ; (f32)c
 fdiv_f32 14,14,17,22,23,24,25
 movi(17,0x17800000)
 fmax(14,14,17)
 mufu_rsq(14,14)          ; R14 = inv_rms
 isetp_u_i(P3,6,0,5)      ; P3 = silu != 0 (uniform)
 movr(15,12)              ; l = lane
.vn_write:
 isetp_u_r(P0,15,5,6)
 quit120_p P0
 shl_i(16,15,1)
 iadd3_cc(18,P2,8,16,ZR)
 snop120 pred_ready
 iadd3_x(19,ZR,9,ZR,P2)
 ldg_u16(20,18,0)
 half_float(20,20,0)
 ptr_arg_shl 18,2,15,2
 ldg_32(21,18,0)          ; gamma[l]
 fmul(20,20,14)
 fmul(20,20,21)
 jump120 .vn_nosilu,NP3
 fmul_i(21,20,0xbfb8aa3b)
 mufu_ex2(21,21)
 fadd_i(21,21,0x3f800000)
 fdiv_f32 20,20,21,22,23,24,25
.vn_nosilu:
 f2fp_ab(20,ZR,20)
 iadd3_cc(18,P2,10,16,ZR)
 snop120 pred_ready
 iadd3_x(19,ZR,11,ZR,P2)
 stg_u16(18,20,0)
 drain_sb0
 iadd3_i(15,15,32,ZR)
 jump120 .vn_write
 SASS_END

; 10. vae_softmax: in-place scaled softmax (1 warp per query, 8 warps/CTA = block 256).
; Slots: [0]=*scores(f16), [1]=n(pixels), [2]=s(padded_pixels), [3]=c(C).
kernel120 vae_softmax,4,32,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 shr_u_i(2,0,5)           ; warp
 imad_i(3,1,8,2)          ; row = ctaid.x * 8 + warp
 arg_lo(4,1)              ; n
 isetp_u_r(P0,3,4,6)
 quit120_p P0
 arg_lo(5,2)              ; s
 arg_lo(6,3)              ; c
 imad(7,3,5,ZR)           ; row * s
 ptr_arg_shl 8,0,7,1      ; R8..9 = a
 and_i(10,0,31)           ; R10 = lane
 iadd3_i(11,4,31,ZR)
 and_i(11,11,-32)         ; R11 = n_pad
 i2fp_u32(12,6)
 mufu_rsq(12,12)
 fmul_i(12,12,0x3fb8aa3b) ; R12 = u = log2(e) / sqrt(c)
 ; Pass 1: max
 movi(13,0xff800000)      ; R13 = m = -inf
 movr(14,10)              ; j = lane
.vs_max:
 isetp_u_r(P0,14,11,6)
 jump120 .vs_mred,P0
 isetp_u_r(P1,14,4,1)
 shl_i(15,14,1)
 iadd3_cc(16,P2,8,15,ZR)
 snop120 pred_ready
 iadd3_x(17,ZR,9,ZR,P2)
 movr(18,ZR)
 issue120 ctl_slow,P1,ldg_u16(18,16,0)
 snop120 wait120(1)
 half_float(18,18,0)
 issue120 ctl_alu,P1,fmax(13,13,18)
 iadd3_i(14,14,32,ZR)
 jump120 .vs_max
.vs_mred:
 warp_max_f32 13,15
 ; Pass 2: sum exp
 movr(19,ZR)              ; R19 = f = 0.0f
 movr(14,10)
.vs_sum:
 isetp_u_r(P0,14,11,6)
 jump120 .vs_sred,P0
 isetp_u_r(P1,14,4,1)
 shl_i(15,14,1)
 iadd3_cc(16,P2,8,15,ZR)
 snop120 pred_ready
 iadd3_x(17,ZR,9,ZR,P2)
 movr(18,ZR)
 issue120 ctl_slow,P1,ldg_u16(18,16,0)
 snop120 wait120(1)
 half_float(18,18,0)
 fsub(18,18,13)
 fmul(18,18,12)
 mufu_ex2(18,18)
 snop120 wait120(1)
 issue120 ctl_alu,P1,fadd(19,19,18)
 iadd3_i(14,14,32,ZR)
 jump120 .vs_sum
.vs_sred:
 warp_sum_f32 19,15
 mufu_rcp(19,19)          ; R19 = 1/sum
 ; Pass 3: write 0..s-1
 movr(14,10)              ; l = lane
.vs_write:
 isetp_u_r(P0,14,5,6)
 quit120_p P0
 shl_i(15,14,1)
 iadd3_cc(16,P2,8,15,ZR)
 snop120 pred_ready
 iadd3_x(17,ZR,9,ZR,P2)
 ldg_u16(18,16,0)
 half_float(18,18,0)
 fsub(18,18,13)
 fmul(18,18,12)
 mufu_ex2(18,18)
 fmul(18,18,19)
 isetp_u_r(P1,14,4,6)     ; l >= n -> 0.0
 issue120 ctl_alu,P1,movr(18,ZR)
 f2fp_ab(18,ZR,18)
 stg_u16(16,18,0)
 drain_sb0
 iadd3_i(14,14,32,ZR)
 jump120 .vs_write
 SASS_END

; 11. vae_rgb: 3-channel RGB head (1 warp per pixel, 8 warps/CTA = block 256).
; Slots: [0]=*tile(f16), [1]=*weight(f16), [2]=*out(f32), [3]=n(pixels),
;        [4]=hw, [5]=k, [6]=base, [7]=*bias(f32), [8]=wan.
kernel120 vae_rgb,9,48,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 shr_u_i(2,0,5)           ; warp
 imad_i(3,1,8,2)          ; R3 = i = ctaid.x * 8 + warp
 arg_lo(4,3)              ; R4 = n
 isetp_u_r(P0,3,4,6)
 quit120_p P0
 arg_lo(5,4)              ; R5 = hw
 arg_lo(6,5)              ; R6 = k
 arg_lo(7,6)              ; R7 = base
 arg_lo(8,8)              ; R8 = wan
 and_i(9,0,31)            ; R9 = lane
 movr(10,ZR)              ; R10 = r
 movr(11,ZR)              ; R11 = g
 movr(12,ZR)              ; R12 = f (b)
 isetp_u_i(P0,8,1,3)      ; wan <= 1 -> PACKED
 jump120 .vrgb_packed,P0
 ; Wan C=96 3x3x3 implicit RGB head (wan = output width)
 udivmod_u32 37,31,3,5,32,33 ; R31 = idx = i % hw (R36..37 scratch)
 udivmod_u32 37,34,31,8,32,33 ; R34 = col = idx % wan
 isetp_u_i(P0,34,0,2)
 movi(13,0x1ff)
 issue120 ctl_alu,P0,movi(13,0x1b6)
 iadd3_i(34,34,1,ZR)
 isetp_u_r(P0,34,8,2)
 issue120 ctl_alu,P0,and_i(13,13,0xdb)
 isetp_u_r(P0,31,8,1)     ; idx < wan
 issue120 ctl_alu,P0,and_i(13,13,0x1f8)
 iadd3(31,31,8,ZR)
 isetp_u_r(P0,31,5,6)     ; idx + wan >= hw
 issue120 ctl_alu,P0,and_i(13,13,0x3f)
 imad_i(30,13,512,13)
 shl_i(13,13,18)
 or_r(13,13,30)           ; R13 = 27-bit mask
 ; a = arg[0] + sext(i - wan - 1)*192 + lane*2
 imad_sub(30,3,1,8)
 iadd3_i(30,30,-1,ZR)
 imad_shl(18,30,192,ZR)
 imad_hi_s_i(19,30,192,ZR)
 ldcu_64(6,PARAM_BASE+0)
 iadd64_u(18,18,6)
 imad_shl(30,9,2,ZR)
 movi(31,0)
 add64_r 18,18,30         ; R18..19 = a
 ptr_arg_shl 20,1,9,1     ; R20..21 = w = weight + lane*2
 ; gap = sext(wan - 3) * 192
 iadd3_i(30,8,-3,ZR)
 imad_shl(22,30,192,ZR)
 imad_hi_s_i(23,30,192,ZR) ; R22..23 = gap
 ; plane = sext(hw - wan*3) * 192
 imad_i(30,8,3,ZR)
 imad_sub(30,5,1,30)
 imad_shl(24,30,192,ZR)
 imad_hi_s_i(25,30,192,ZR) ; R24..25 = plane
 movi(14,3)               ; R14 = step = 3
.vrgb_plane:
 movi(15,3)               ; R15 = row = 3
.vrgb_row:
 movi(16,3)               ; R16 = col = 3
.vrgb_tap:
 and_i(30,13,1)
 isetp_u_i(P1,30,0,5)     ; P1 = tap valid
 %assign ch 0
 %rep 3
  movr(26,ZR)
  issue120 ctl_slow,P1,ldg_u16(26,18,64*ch)
  snop120 wait120(1)
  half_float(26,26,0)
  ldg_u16(27,20,64*ch)
  half_float(27,27,0)
  ffma(10,26,27,10)
  ldg_u16(28,20,5184+64*ch)
  half_float(28,28,0)
  ffma(11,26,28,11)
  ldg_u16(29,20,10368+64*ch)
  half_float(29,29,0)
  ffma(12,26,29,12)
  %assign ch ch+1
 %endrep
 shr_u_i(13,13,1)
 iadd3_i_cc(18,P5,18,192,ZR)
 snop120 pred_ready
 iadd3_x(19,19,ZR,ZR,P5)
 iadd3_i_cc(20,P5,20,192,ZR)
 snop120 pred_ready
 iadd3_x(21,21,ZR,ZR,P5)
 iadd3_i(16,16,-1,ZR)
 isetp_u_i(P0,16,0,5)
 jump120 .vrgb_tap,P0
 add64_r 18,18,22         ; a += gap
 iadd3_i(15,15,-1,ZR)
 isetp_u_i(P0,15,0,5)
 jump120 .vrgb_row,P0
 add64_r 18,18,24         ; a += plane
 iadd3_i(14,14,-1,ZR)
 isetp_u_i(P0,14,0,5)
 jump120 .vrgb_plane,P0
 jump120 .vrgb_reduce
.vrgb_packed:
 imad(30,3,6,ZR)          ; i * k
 ptr_arg_shl 18,0,30,1    ; R18..19 = a + i*k*2
 imad_shl(22,6,2,ZR)
 imad_hi_u_i(23,6,2,ZR)   ; R22..23 = k*2 (row stride in weight)
 iadd3_i(14,6,31,ZR)
 and_i(14,14,-32)         ; R14 = k_pad
 movr(15,9)               ; R15 = j = lane
.vrgb_psum:
 isetp_u_r(P0,15,14,6)
 jump120 .vrgb_reduce,P0
 isetp_u_r(P1,15,6,1)
 shl_i(30,15,1)
 iadd3_cc(24,P5,18,30,ZR)
 snop120 pred_ready
 iadd3_x(25,ZR,19,ZR,P5)
 movr(26,ZR)
 issue120 ctl_slow,P1,ldg_u16(26,24,0)
 snop120 wait120(1)
 half_float(26,26,0)
 ptr_arg_shl 24,1,15,1    ; &w[j]
 movr(27,ZR)
 issue120 ctl_slow,P1,ldg_u16(27,24,0)
 snop120 wait120(1)
 half_float(27,27,0)
 issue120 ctl_alu,P1,ffma(10,26,27,10)
 add64_r 24,24,22
 movr(27,ZR)
 issue120 ctl_slow,P1,ldg_u16(27,24,0)
 snop120 wait120(1)
 half_float(27,27,0)
 issue120 ctl_alu,P1,ffma(11,26,27,11)
 add64_r 24,24,22
 movr(27,ZR)
 issue120 ctl_slow,P1,ldg_u16(27,24,0)
 snop120 wait120(1)
 half_float(27,27,0)
 issue120 ctl_alu,P1,ffma(12,26,27,12)
 iadd3_i(15,15,32,ZR)
 jump120 .vrgb_psum
.vrgb_reduce:
 warp_sum_f32 10,30
 warp_sum_f32 11,30
 warp_sum_f32 12,30
 isetp_u_i(P0,9,0,5)      ; lane != 0 -> exit
 quit120_p P0
 arg_64(18,7)             ; *bias
 ldg_32(26,18,0)
 fadd(10,10,26)
 ldg_32(26,18,4)
 fadd(11,11,26)
 ldg_32(26,18,8)
 fadd(12,12,26)
 iadd3(3,3,7,ZR)          ; i += base
 udivmod_u32 37,31,3,5,32,33 ; R37 = t = i / hw (R36 scratch)
 movr(30,37)
 isetp_u_i(P0,8,0,2)      ; wan == 0?
 jump120 .vrgb_out,P0
 movi(26,0x3f000000)      ; 0.5f
 ffma(10,10,26,26)
 ffma(11,11,26,26)
 ffma(12,12,26,26)
.vrgb_out:
 imad(3,30,5,3)
 imad(3,30,5,3)           ; i += 2*t*hw
 ptr_arg_shl 18,2,3,2     ; &out[i]
 fadd_sat0(10,10)
 fadd_sat0(11,11)
 fadd_sat0(12,12)
 stg_32(18,10,0)
 imad_shl(22,5,4,ZR)
 imad_hi_u_i(23,5,4,ZR)   ; hw * 4
 add64_r 18,18,22
 stg_32(18,11,0)
 add64_r 18,18,22
 stg_32(18,12,0)
 drain_sb0
 quit120
 SASS_END

; 12. vae_clamp_rgb_y4m: planar f32 RGB -> full-range YUV420p (1 thread per 2x2 square).
; Grid: (ceil(n/256), T, 1), block 256.
; Slots: [0]=*src(f32), [1]=*dst(u8), [2]=n(squares/frame), [3]=w, [4]=hw.
kernel120 vae_clamp_rgb_y4m,5,40,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,2)              ; R3 = n
 isetp_u_r(P0,2,3,6)
 quit120_p P0
 arg_lo(4,3)              ; R4 = w
 arg_lo(5,4)              ; R5 = hw
 s2r(6,SR_CTAID_Y)        ; R6 = t
 imad(7,6,5,ZR)           ; R7 = j = t * hw
 ; src += j * 12 (64-bit)
 imad_shl(8,7,12,ZR)
 imad_hi_u_i(9,7,12,ZR)
 ldcu_64(6,PARAM_BASE+0)
 iadd64_u(8,8,6)          ; R8..9 = src
 ; dst += t*n*2 + j (64-bit)
 arg_64(10,1)             ; R10..11 = dst
 imad(12,6,3,ZR)
 imad_hi_u(13,6,3,ZR)     ; t * n
 add64_r 10,10,12
 add64_r 10,10,12         ; dst += 2*t*n
 movr(12,7)
 movi(13,0)
 add64_r 10,10,12         ; dst += t*hw
 ; uv = dst + hw + i
 iadd3(12,5,2,ZR)
 movi(13,0)
 add64_r 14,10,12         ; R14..15 = uv
 ; i = (2*i / w)*w + 2*i (top-left pixel index)
 shl_i(7,2,1)
 udivmod_u32 21,17,7,4,18,19 ; R21 = k = (2*i)/w (R20 scratch)
 movr(16,21)
 imad(2,16,4,7)           ; R2 = i_tl
 ; plane_bytes = hw * 4 (64-bit in R16..17)
 imad_shl(16,5,4,ZR)
 imad_hi_u_i(17,5,4,ZR)
 movr(20,ZR)              ; R20 = u (sum R)
 movr(21,ZR)              ; R21 = v (sum G)
 movr(22,ZR)              ; R22 = s (sum B)
 movi(23,0)               ; R23 = l = 0..3
.y4m_sq:
 and_i(24,23,1)           ; a = l & 1
 shr_u_i(25,23,1)         ; b = l >> 1
 imad(24,25,4,24)         ; b*w + a
 iadd3(24,24,2,ZR)        ; j = i_tl + b*w + a
 imad_shl(26,24,4,ZR)
 imad_hi_u_i(27,24,4,ZR)
 add64_r 26,8,26          ; &src[j]
 ldg_32(28,26,0)          ; r
 add64_r 26,26,16
 ldg_32(29,26,0)          ; g
 add64_r 26,26,16
 ldg_32(30,26,0)          ; f (b)
 fadd(20,20,28)
 fadd(21,21,29)
 fadd(22,22,30)
 fmul_i(31,28,0x3e991687) ; r * 0.299
 ffma_i(31,29,0x3f1645a2,31) ; + g * 0.587
 ffma_i(31,30,0x3de978d5,31) ; + b * 0.114
 fmul_i(31,31,0x437f0000) ; * 255.0
 f2ip_u8_rni(32,31)
 movr(26,24)
 movi(27,0)
 add64_r 26,10,26         ; &dst[j]
 stg_u8(26,32,0)
 drain_sb0
 iadd3_i(23,23,1,ZR)
 isetp_u_i(P0,23,4,1)
 jump120 .y4m_sq,P0
 ; Cb = (u*-0.168736 + v*-0.331264 + s*0.5)*63.75 + 128.0
 fmul_i(31,20,0xbe2cc921)
 ffma_i(31,21,0xbea99b6f,31)
 ffma_i(31,22,0x3f000000,31)
 movi(33,0x43000000)      ; 128.0
 ffma_i(31,31,0x427f0000,33) ; * 63.75 + 128.0
 f2ip_u8_rni(32,31)
 stg_u8(14,32,0)
 ; Cr = (u*0.5 + v*-0.418688 + s*-0.081312)*63.75 + 128.0
 fmul_i(31,20,0x3f000000)
 ffma_i(31,21,0xbed65e46,31)
 ffma_i(31,22,0xbda686e8,31)
 ffma_i(31,31,0x427f0000,33)
 f2ip_u8_rni(32,31)
 movr(26,3)
 movi(27,0)
 add64_r 14,14,26
 stg_u8(14,32,0)
 drain_sb0
 quit120
 SASS_END

; 13. vae_encode: m==0 -> planar [0,1] RGB to THWC8 f16; m!=0 -> THWC32 f16 to normalized CTHW f32.
; Slots: [0]=*src, [1]=*dst, [2]=n(pixels), [3]=t(HW_or_total), [4]=*mean(f32/0), [5]=*std(f32), [6]=off.
kernel120 vae_encode,7,32,0,0
 s2r(0,SR_TID_X)
 s2r(1,SR_CTAID_X)
 imad_i(2,1,256,0)        ; R2 = i
 arg_lo(3,2)              ; R3 = n
 arg_lo(4,3)              ; R4 = t
 arg_lo(6,4)
 arg_hi(7,4)
 or_r(6,6,7)
 isetp_u_i(P0,6,0,5)      ; mean != 0 -> MU
 jump120 .ve_mu,P0
 ; RGB -> THWC8 f16
 shr_u_i(8,2,3)           ; p = i >> 3
 isetp_u_r(P0,8,3,6)
 quit120_p P0
 and_i(9,2,7)             ; c = i & 7
 isetp_u_i(P1,9,3,1)      ; P1 = c < 3
 movr(10,ZR)              ; h = 0
 udivmod_u32 21,12,8,4,13,14 ; R21 = j = p / t (R20 scratch)
 movr(11,21)
 imad_i(11,11,2,9)        ; j*2 + c
 imad(11,11,4,8)          ; (j*2 + c)*t + p
 ptr_arg_shl 16,0,11,2
 movr(18,ZR)
 issue120 ctl_slow,P1,ldg_32(18,16,0)
 snop120 wait120(1)
 movi(19,0xbf800000)      ; -1.0f
 issue120 ctl_alu,P1,ffma_i(18,18,0x40000000,19) ; f*2.0 - 1.0
 issue120 ctl_alu,P1,f2fp_ab(10,ZR,18)
 ptr_arg_shl 16,1,2,1
 stg_u16(16,10,0)
 drain_sb0
 quit120
.ve_mu:
 shr_u_i(8,2,4)           ; p = i >> 4
 isetp_u_r(P0,8,3,6)
 quit120_p P0
 and_i(9,2,15)            ; c = i & 15
 imad_i(11,8,32,9)        ; j = p*32 + c
 ptr_arg_shl 16,0,11,1
 ldg_u16(18,16,0)
 half_float(18,18,0)      ; f = (f32)src[j]
 ptr_arg_shl 16,4,9,2
 ldg_32(19,16,0)          ; mean[c]
 fsub(18,18,19)
 ptr_arg_shl 16,5,9,2
 ldg_32(19,16,0)          ; std[c]
 fdiv_f32 18,18,19,20,21,22,23
 arg_lo(12,6)             ; off
 iadd3(8,8,12,ZR)         ; p + off
 imad(11,9,4,8)           ; c*t + (p + off)
 ptr_arg_shl 16,1,11,2
 stg_32(16,18,0)
 drain_sb0
 quit120
 SASS_END

%include "gpu/sm120_train_kernels.asm"
