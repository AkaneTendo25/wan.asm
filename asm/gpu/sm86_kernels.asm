; Native sm_86 GEMM. Grid (ceil(N/128), ceil(M/128)), single
; parameter block with eight-byte slots A,B,C,M,N,K,layout,flags,bias,gate,skip.
; INT8 appends FP32 row and column scale pointers sa,sw.
bits 64
%ifdef MAPFILE
 [map symbols MAPFILE]
%endif
%include "gpu/sass_sm86.inc"

%define quick ctrl(2,1,7,7,0,0)
%define wait86(m) ctrl(1,1,7,7,m,0)
%define async_read(b) ctrl(2,1,b,7,0,0)
%define async_store(b) ctrl(2,1,7,b,0,0)
%define pred_ready ctrl(13,0,7,7,0,0)
%define fast(op) issue86 ctl_fast,PT,op

; Group adjacent CTAs along M. Divide the linear index by the number
; of rows left in this group using a refined reciprocal and two corrections.
; R16 = tid, R17 = lane, R18 = warp. R20..22 = M,N,K.
%macro tile_origin 3
 s2r(0,SR_CTAID_Y)
 s2r(12,SR_CTAID_X)
 s2r(16,SR_TID_X)
 movc(2,GRID_X)
 movc(3,GRID_Y)
 fast(arg_lo(20,3))
 fast(arg_lo(21,4))
 fast(arg_lo(22,5))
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
  issue86 ctrl(13,0,7,7,0,0),PT,isetp_u_r(P0,6,7,6)
  issue86 ctl_alu,P0,imad_sub(6,6,1,7)
  issue86 ctl_alu,P0,iadd3_i(11,11,1,ZR)
 %endrep
 iadd3(6,6,5,ZR)
 shl_i(%2,6,7)
 shl_i(%3,11,7)
%endmacro

; For B, exchange lane bits 3 and 4 so LDSM writes adjacent K sectors
; into each HMMA register pair. No fragment shuffles in the inner loop.
; Inputs: operand (0=A), warp rows. Outputs: R30=row, R31=K sector.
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
  %5(%%d,%2,(%3)+2*%%j,%%d,ctrl(1,1,7,7,(%4)*(%%j=0),(%%j<7)))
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
 issue86 ctrl(13,0,7,7,0,0),PT,isetp_s_i(P4,125,0,4)
 %rep 3
  issue86 ctl_fast,NPT,lds_32(ZR,ZR,0)
 %endrep
 %assign %%i 0
 %rep 4
  ldgsts_raw(120,112+2*%%i,(%1)*16384+4096*%%i,%%i,ctrl(4,1,7,1,0,0),P4)
  %assign %%i %%i+1
 %endrep
 ldgdepbar
 %assign sb_pending 0
 issue86 ctrl(1,1,7,7,2,0),PT,iadd3_i_cc(112,P4,112,64,ZR)
 fast(iadd3_i_cc(114,P5,114,64,ZR))
 fast(iadd3_i_cc(116,P6,116,64,ZR))
 fast(iadd3_i(125,125,-32,ZR))
 fast(iadd3_x(113,ZR,113,ZR,P4))
 fast(iadd3_x(115,ZR,115,ZR,P5))
 fast(iadd3_x(117,ZR,117,ZR,P6))
 issue86 ctrl(4,1,7,7,0,0),PT,iadd3_i_cc(118,P4,118,64,ZR)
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
 snop86 ctrl(1,1,7,7,12,0)
 fast(xor_i(121,121,32))
 xor_i(122,122,32)
 nt_load %1,1
 stripe 0,64,72,0
 stripe 32,68,72,0
 snop86 ctrl(1,1,7,7,12,0)
 fast(xor_i(121,121,32))
 xor_i(122,122,32)
 fast(isetp_s_i(P6,125,-64,3))
 stripe 0,88,96,0
 stripe 32,92,96,0
 jump86 .done,P6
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

; Rr+2, Rr+3 = row and column. Each warp covers 64 valid columns.
%macro plain_output 2
 %assign %%i 0
 %rep (%1)/8
  %assign %%a 32*(%%i/2)+2*(%%i&1)
  issue86 ctrl(13,0,7,7,0,0),PT,isetp_u_c(P0,%2+2,PARAM_BASE+24,6)
  issue86 quick,PT,imad(%2+7,%2+2,%2+8,%2+3)
  quit86_p P0
  %assign %%j 0
  %rep 8
   issue86 quick,PT,f2fp_ab(%%a+4*%%j,%%a+4*%%j+1,%%a+4*%%j)
   %assign %%j %%j+1
  %endrep
  ptr_arg_shl %2+10,2,%2+7,1
  fast(iadd3_i(%2+2,%2+2,8,ZR))
  %assign %%j 0
  %rep 8
   issue86 async_store(1),PT,stg_32(%2+10,%%a+4*%%j,16*%%j)
   %assign %%j %%j+1
  %endrep
  snop86 wait86(2)
  %assign %%i %%i+1
 %endrep
 quit86
%endmacro

; NT fast path requires N divisible by 128 and K divisible by 32.
; flags=128 reads a float scale instead of the gate pointer.
kernel86 gemm_nt,11,128,49152,1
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
 jump86 .loop
.done:
 depbar_le0
 output_lane 32,123,124
 arg_lo(104,4)
 arg_lo(105,7)
 issue86 ctrl(13,0,7,7,0,0),PT,isetp_u_i(P0,105,128,2)
 jump86 .adapter,P0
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
 movi(70,-1)
 %assign half_id 0
 %rep 2
  %assign i 0
  %rep 16
   issue86 async_store(1),PT,sts_64(65,32*half_id+2*i,32*(i/2)+2304*(i&1))
   %assign i i+1
  %endrep
  issue86 ctrl(6,1,7,7,2,0),PT,warpsync86(70)
  movr(71,68)
  movi(72,4)
  %assign apply_rows pc_cur
  isetp_u_c(P0,98,PARAM_BASE+24,1)
  imad(73,98,104,99)
  ptr_arg_shl 74,2,73,1
  issue86 async_read(1),P0,ldg_128(76,74,0)
  issue86 async_read(2),PT,lds_128(80,71,0)
  issue86 async_read(2),PT,lds_128(84,71,16)
  fast(iadd3_i(98,98,4,ZR))
  fast(iadd3_i(72,72,-1,ZR))
  snop86 wait86(6)
  %assign i 0
  %rep 8
   issue86 quick,PT,half_float(88+i,76+i/2,i&1)
   %assign i i+1
  %endrep
  %assign i 0
  %rep 8
   fast(ffma(80+i,80+i,69,88+i))
   %assign i i+1
  %endrep
  %assign i 0
  %rep 4
   issue86 quick,PT,f2fp_ab(76+i,81+2*i,80+2*i)
   %assign i i+1
  %endrep
  issue86 ctrl(13,0,7,7,0,0),PT,isetp_u_i(P1,72,0,5)
  issue86 async_store(1),P0,stg_128(74,76,0)
  issue86 ctrl(4,1,7,7,2,0),PT,iadd3_i(71,71,1152,ZR)
  bra86 apply_rows,P1
  warpsync86(70)
  %assign half_id half_id+1
 %endrep
 quit86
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
  jump86 %%trans,%%b
 %endif
 shr_u_i(23,16,2)
 iadd3(23,23,228+%%b,ZR)
 and_i(24,16,3)
 shl_i(24,24,4-%2)
 imad(25,23,22,24)
 %if %2
  ptr_arg_shl %%p,%%b,25,1
 %else
  arg_lo(28,%%b)
  arg_hi(29,%%b)
  imad_wide_i(%%p,25,1,28)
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
  sel86(%%l+%%j,27,ZR,P2)
  iadd3_i(%%r+%%j,32,1024*%%j,ZR)
  iadd3_i(%%r+4+%%j,33,1024*%%j,ZR)
  %assign %%j %%j+1
 %endrep
 %if !%2
  %exitmacro
 %endif
 jump86 %%ready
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
  sel86(%%l+%%j,27,ZR,P2)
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
  %rep 3
   issue86 quick,NPT,lds_32(ZR,ZR,0)
  %endrep
  %assign %%j 0
  %rep 4
   ldgsts_raw(224+%%b,%%p+2*%%j,16384*(%1)+8192*%%b+2048*%%j,2+%%j,ctrl(4,1,7,1,0,0),P6)
   %assign %%j %%j+1
  %endrep
  %assign %%j 0
  %rep 4
   issue86 wait86(2*(%%j=0)),PT,iadd3_cc(%%p+2*%%j,2+%%j,%%p+2*%%j,226+%%b,ZR)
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
 jump86 .done,P6
%endmacro

; NN=0, NT=1, TN=2. M, N and K are positive multiples of eight.
; R0..127 accumulators, R128..191 fragments, R192..207 global
; addresses, R208..225 shared offsets, R226..238 strides and bounds.
kernel86 gemm_fp16,11,248,49152,1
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
 jump86 .loop
.done:
 depbar_le0
 output_lane 64,228,229
 arg_lo(136,4)
 arg_lo(137,7)
 issue86 pred_ready,PT,isetp_u_i(P0,137,0,5)
 jump86 .fused,P0
 iadd3_i(138,131,56,ZR)
 issue86 pred_ready,PT,isetp_u_r(P0,138,136,6)
 jump86 .fused,P0
 plain_output 64,128

; The conditional branches below are uniform within each warp for
; dimensions divisible by eight. P6 is reserved for pointer carries.
%macro skip_unset 2
 and_i(139,137,%1)
 issue86 pred_ready,PT,isetp_u_i(P0,139,0,2)
 jump86 %2,P0
%endmacro

; Four column predicates per group. R144..151 hold column indices.
%macro columns 1
 %assign %%j 0
 %rep 4
  issue86 quick,PT,isetp_u_r(%%j,144+4*(%1)+%%j,136,1)
  %assign %%j %%j+1
 %endrep
 snop86 ctrl(9,0,7,7,0,0)
%endmacro

; Load a bias or gate vector once for all eight rows.
%macro broadcast 1
 ptr_arg_shl 140,%1,131,2
 %assign %%g 0
 %rep 2
  columns %%g
  %assign %%j 4*%%g
  %rep 4
   issue86 async_read(1+%%g),%%j&3,ldg_64(152+2*%%j,140,32*%%j)
   %assign %%j %%j+1
  %endrep
  %assign %%g %%g+1
 %endrep
 snop86 wait86(6)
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
     issue86 async_read(1+%%i/4),PT,mufu_ex2(%%t,%%t)
    %elif %%s=6
     issue86 wait86((2<<(%%i/4))*((%%i&3)=0)),PT,fadd_i(%%t,%%t,0x3f800000)
    %elif %%s=7
     issue86 async_read(1+%%i/4),PT,mufu_rcp(%%t,%%t)
    %elif %%s=8
     issue86 wait86((2<<(%%i/4))*((%%i&3)=0)),PT,fmul(%%x,%%x,%%t)
    %endif
    %assign %%i %%i+1
   %endrep
   %assign %%s %%s+1
  %endrep
  %assign %%base %%base+16
 %endrep
%endmacro

%macro fused_output 0
.fused:
 issue86 pred_ready,PT,isetp_u_r(P0,131,136,6)
 quit86_p P0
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
  issue86 pred_ready,PT,isetp_u_c(P0,130,PARAM_BASE+24,6)
  quit86_p P0
  imad(135,130,136,131)
  iadd3_i(130,130,8,ZR)
  jump86 .store%+row,P4
  ptr_arg_shl 140,10,135,1
  %assign g 0
  %rep 2
   columns g
   %assign j 4*g
   %rep 4
    issue86 async_read(1+g),j&3,ldg_32(152+j,140,16*j)
    %assign j j+1
   %endrep
   %assign g g+1
  %endrep
  snop86 wait86(6)
  %assign j 0
  %rep 16
   issue86 quick,PT,half_float(160+j,152+j/2,j&1)
   %assign j j+1
  %endrep
  %assign j 0
  %rep 16
   %assign x acc+4*(j/2)+(j&1)
   fast(fadd(x,x,160+j))
   %assign j j+1
  %endrep
.store%+row:
  jump86 .wide%+row,P5
  %assign j 0
  %rep 8
   issue86 quick,PT,f2fp_ab(acc+4*j,acc+4*j+1,acc+4*j)
   %assign j j+1
  %endrep
  %assign width 1
  %rep 2
   %if width=2
.wide%+row:
   %endif
   ptr_arg_shl 140,2,135,width
   %assign g 0
   %rep 2
    columns g
    %assign j 4*g
    %rep 4
     %if width=1
      issue86 async_store(1+g),j&3,stg_32(140,acc+4*j,16*j)
     %else
      issue86 async_store(1+g),j&3,stg_64(140,acc+4*j,32*j)
     %endif
     %assign j j+1
    %endrep
    %assign g g+1
   %endrep
   %if width=1
    jump86 .next%+row
   %endif
   %assign width width+1
  %endrep
.next%+row:
  snop86 wait86(6)
  %assign row row+1
 %endrep
 quit86
 SASS_END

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
 jump86 .done,P6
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
   issue86 quick,PT,isetp_u_c(j&3,176+j,PARAM_BASE+24,1)
   %assign j j+1
  %endrep
  snop86 ctrl(9,0,7,7,0,0)
  %assign j 4*g
  %rep 4
   issue86 async_read(1+g),j&3,ldg_32(168+j,140,32*j)
   %assign j j+1
  %endrep
  columns g
  %assign j 4*g
  %rep 4
   issue86 async_read(3+g),j&3,ldg_64(152+2*j,142,32*j)
   %assign j j+1
  %endrep
  %assign g g+1
 %endrep
 %assign i 0
 %rep 128
  fast(i2fp_s32(i,i))
  %assign i i+1
 %endrep
 snop86 wait86(6)
 %assign i 0
 %rep 128
  fast(fmul(i,i,168+2*(i/32)+((i/2)&1)))
  %assign i i+1
 %endrep
 snop86 wait86(24)
 %assign i 0
 %rep 128
  fast(fmul(i,i,152+2*((i/4)&7)+(i&1)))
  %assign i i+1
 %endrep
%endmacro

; NT signed bytes, M/N multiples of 8, K a multiple of 16.
kernel86 gemm_w8a8_nt,13,248,49152,1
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
 jump86 .loop
.done:
 depbar_le0
 output_lane 64,228,229
 arg_lo(136,4)
 arg_lo(137,7)
 dequantize
 fused_output

; Flash attention, grid (ceil(Sq/64), H), four warps of 16 queries.
; Slots Q,K,V,O,LSE,Sq,Sk,H,D,scale. R0:63 O, R64:95 Q, R96:127 S,
; R128:159 ping-pong fragments, R160:175 swizzled K/V read addresses,
; R176:179 running maxima and sums, R180 scale, R181 pitch, R182 qid,
; R183 column, R184 head, R185 keys left, R186 valid copy rows left,
; R187 shared write address, R189 tile stride, R190 keys left in lane,
; R192:223 K and V global pointers. P5 selects D=128 throughout.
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
 isetp_u_c(P0,182,PARAM_BASE+40,1)
 isetp_u_c(P1,110,PARAM_BASE+40,1)
 %assign i 0
 %rep 16
  fast(clear_pair(64+2*i))
  %assign i i+1
 %endrep
 %assign i 0
 %rep 32
  %if i=16
   jump86 %%short,NP5
  %endif
  issue86 async_read(2),i&1,ldg_32(64+i,106+2*(i&1),16*(i/2))
  %assign i i+1
 %endrep
%%short:
 ; A thread copies eight sectors per matrix, spaced eight rows apart.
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
 issue86 ctl_alu,NP4,movi(186,-1)
 snop86 wait86(4)
 %assign i 0
 %rep 8
  imad_i(115,181,8*i,114)
  ptr_arg_shl 192+2*i,1,115,1
  ptr_arg_shl 208+2*i,2,115,1
  %assign i i+1
 %endrep
 ; Swap bits 3 and 4 for K so each pair spans the reduction dimension.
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
 %rep 7
  fast(xor_i(160+i,160,32*i))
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
%endmacro

%macro attention_copy 1
 %assign i 2*(%1)
 %rep 2
  %assign j 0
  %rep 4
   issue86 ctrl(2+7*(j=3),1,7,7,0,0),PT,isetp_s_i(j,186,32*(i&1)+8*j,4)
   %assign j j+1
  %endrep
  %assign j 0
  %rep 4
   ldgsts_raw(187,192+8*i+2*j,8192*i+2048*j,j,async_store(1),PT)
   %assign j j+1
  %endrep
  %assign i i+1
 %endrep
 ldgdepbar
 %assign sb_pending 0
 ; Advance the pointers while the copies are in flight.
 snop86 wait86(2)
 %assign i 2*(%1)
 %rep 2
  %assign j 0
  %rep 4
   fast(iadd3_cc(192+8*i+2*j,j,192+8*i+2*j,189,ZR))
   %assign j j+1
  %endrep
  %assign j 0
  %rep 4
   fast(iadd3_x(193+8*i+2*j,ZR,193+8*i+2*j,ZR,j))
   %assign j j+1
  %endrep
  %assign i i+1
 %endrep
%endmacro

; Four LDSM instructions feed eight independent HMMAs. Load the next
; stripe before consuming the current stripe. For V, traverse four
; output stripes for each group of 16 keys.
%macro attention_load 2
 %assign j 0
 %rep 4
  %if %1
   %assign addr 168+4*((%2)/4)+j
   %assign offset 16384+4096*((%2)&3)
  %else
   %assign addr 160+(%2)
   %assign offset 4096*j
  %endif
  ldsm_raw(128+16*((%2)&1)+4*j,addr,offset,%1,async_read(2+((%2)&1)),PT)
  %assign j j+1
 %endrep
%endmacro

%macro attention_mma 1
 %assign i 0
 %rep 8
  %if i=4
   jump86 %%done,NP5
  %endif
  %if (i&3)=0
   attention_load %1,i
  %endif
  %if (i&3)!=3
   attention_load %1,i+1
  %endif
  %assign j 0
  %rep 8
   %if %1
    %assign dst 32*(i/4)+4*j
    %assign src 96+4*(i&3)
   %else
    %assign dst 96+4*j
    %assign src 64+4*i
   %endif
   %assign acc dst
   %if !%1 && i=0
    %assign acc ZR
   %endif
   hmma_raw(dst,src,128+16*(i&1)+2*j,acc,ctrl(1+14*(j=7 && (i&3)=3),0,7,7,(4<<(i&1))*(j=0),j<7))
   %assign j j+1
  %endrep
  %assign i i+1
 %endrep
%%done:
%endmacro

; Reduce the two query rows separately across a four-lane group.
%macro attention_quad 2
 %assign x 2
 %rep 2
  issue86 async_read(3),PT,shfl_bfly(150,%2,x)
  issue86 async_read(3),PT,shfl_bfly(151,%2+1,x)
  issue86 wait86(8),PT,%1(%2,%2,150)
  issue86 ctl_alu,PT,%1(%2+1,%2+1,151)
  %assign x x/2
 %endrep
%endmacro

; Fold sixteen pairwise results into one value per query row.
%macro attention_fold 2
 %assign n 8
 %rep 3
  %assign i 0
  %rep n
   issue86 ctrl(1+3*(i=n-1),1,7,7,0,0),PT,%1(%2+i,%2+i,%2+n+i)
   %assign i i+1
  %endrep
  %assign n n/2
 %endrep
%endmacro

%macro attention_softmax 0
 %assign i 0
 %rep 32
  fast(fmul(96+i,96+i,180))
  %assign i i+1
 %endrep
 jump86 %%full,NP4
 %assign i 0
 %rep 4
  %assign j 0
  %rep 4
   issue86 ctrl(2+7*(j=3),1,7,7,0,0),PT,isetp_s_i(j,190,16*i+8*(j/2)+(j&1),3)
   %assign j j+1
  %endrep
  %assign j 0
  %rep 8
   issue86 ctl_fast,2*(j/4)+(j&1),movi(96+8*i+j,0xff800000)
   %assign j j+1
  %endrep
  %assign i i+1
 %endrep
%%full:
 %assign i 0
 %rep 16
  fast(fmax(128+i,96+2*i,97+2*i))
  %assign i i+1
 %endrep
 attention_fold fmax,128
 fast(fmax(128,128,176))
 fmax(129,129,177)
 attention_quad fmax,128
 fast(fsub(130,176,128))
 fast(fsub(131,177,129))
 fast(movr(176,128))
 fast(movr(177,129))
 fast(fmul_i(130,130,0x3fb8aa3b))
 fast(fmul_i(131,131,0x3fb8aa3b))
 %assign i 0
 %rep 32
  fast(fsub(96+i,96+i,128+((i/2)&1)))
  %assign i i+1
 %endrep
 issue86 async_read(1),PT,mufu_ex2(130,130)
 issue86 async_read(1),PT,mufu_ex2(131,131)
 %assign i 0
 %rep 32
  fast(fmul_i(96+i,96+i,0x3fb8aa3b))
  %assign i i+1
 %endrep
 %assign i 0
 %rep 32
  issue86 async_read(2),PT,mufu_ex2(96+i,96+i)
  %assign i i+1
 %endrep
 snop86 wait86(2)
 %assign i 0
 %rep 64
  %if i=32
   jump86 %%scaled,NP5
  %endif
  fast(fmul(i,i,130+((i/2)&1)))
  %assign i i+1
 %endrep
%%scaled:
 snop86 wait86(4)
 ; Pack in place after reading each FP32 pair for the denominator.
 %assign i 0
 %rep 16
  fast(fadd(132+i,96+2*i,97+2*i))
  fast(f2fp_ab(96+i,97+2*i,96+2*i))
  %assign i i+1
 %endrep
 attention_fold fadd,132
 attention_quad fadd,132
 fast(ffma(178,178,130,132))
 fast(ffma(179,179,131,133))
 fast(iadd3_i(185,185,-64,ZR))
 fast(iadd3_i(190,190,-64,ZR))
 isetp_s_i(P6,185,0,4)
%endmacro

%macro attention_output 1
 issue86 pred_ready,PT,isetp_u_c(P0,182,PARAM_BASE+40,6)
 quit86_p P0
 arg_lo(96,5)
 imad(97,184,96,182)
 ptr_arg_shl 98,4,97,2
 isetp_u_i(P1,183,0,2)
 mufu_lg2(100,178+%1)
 ffma_i(100,100,0x3f317218,176+%1)
 issue86 async_store(1),P1,stg_32(98,100,0)
 fsetp_neu(P2,178+%1,ZR)
 mufu_rcp(101,178+%1)
 movr(102,101)
 issue86 ctl_alu,NP2,movr(102,ZR)
 arg_lo(103,8)
 imad(104,184,103,ZR)
 imad_i(104,183,2,104)
 imad(105,182,181,104)
 ptr_arg_shl 106,3,105,1
 %assign i 0
 %rep 2
  %if i=1
   jump86 %%done,NP5
  %endif
  %assign j 0
  %rep 8
   %assign r 32*i+4*j+2*(%1)
   fast(fmul(r,r,102))
   fast(fmul(r+1,r+1,102))
   %assign j j+1
  %endrep
  %assign j 0
  %rep 8
   %assign r 32*i+4*j+2*(%1)
   fast(f2fp_ab(112+8*i+j,r+1,r))
   %assign j j+1
  %endrep
  %assign j 0
  %rep 8
   issue86 async_store(1),PT,stg_32(106,112+8*i+j,128*i+16*j)
   %assign j j+1
  %endrep
  %assign i i+1
 %endrep
%%done:
 snop86 wait86(2)
%endmacro

kernel86 flash_attn_fwd,10,226,32768,1
 attention_setup
 attention_copy 0
.tile:
 ; K is already in flight. Defer the V wait until all K reads finish.
 attention_copy 1
 fast(iadd3_i(186,186,-64,ZR))
 fast(isetp_u_i(P4,185,64,1))
 fast(isetp_u_i(P6,185,64,3))
 depbar_le1
 bar_sync0
 attention_mma 0
 depbar_le0
 bar_sync0
 ; Refill the K half during softmax and P @ V.
 jump86 .last,P6
 attention_copy 0
.last:
 attention_softmax
 attention_mma 1
 bar_sync0
 jump86 .tile,P6
 attention_output 0
 iadd3_i(182,182,8,ZR)
 attention_output 1
 quit86
 SASS_END
