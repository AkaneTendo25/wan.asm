; NVFP4 ABI (8-byte slots, dimensions/flags/seeds in low u32).
; q[R,32*ceil(C/64)] low nibble first, s[R,4*ceil(C/64)] UE4M3.
; Quant grid (R,2*ceil(C/64)), 32 threads: x,q,s,C,amax*,flags[,seed_lo,seed_hi].
; Bit 0 selects FP32 instead of FP16. Zero the single device float amax,
; launch with bit 1 set, then clear bit 1 and launch in the same stream.
; All later kernels read amax unchanged. Input values must be finite.
; NT slots: Aq,Bq,C,M,N,K,1,flags,bias,gate,residual,As,Bs,amaxA*,amaxB*.
; alpha = amax > 0 ? amax * (1/2688) : 1. Only amax is stored.
; Flags: bias=1, GELU=2, SiLU=4, gate + residual=8, residual=16,
; FP32 output=32, add old C after fusion=64. Bias and gate are FP32,
; residual is FP16. Use 33 for tr_project, 32/96 with W^T for dX.
; Host grid (ceil(N/8),ceil(M/16)) becomes 128x128 tiles for SASS.
; Repack grid (ceil(K/32),2*ceil(N/64)), 256 threads: q,s,qt,st,N,K.
; Reuse the original amax for qt,st. No metadata write or host readback.

%macro nv_alpha 3
 arg_64(%3,%2)
 ldg_32(%1,%3,0)
 isetp_u_i(P2,%1,0,5)
 fmul_i(%1,%1,0x39c30c31)
 sel120_i(%1,%1,0x3f800000,P2)
%endmacro

; Philox4x32-7 counter (row*C+i,row,0,0), return high 24 bits of x.
%macro nv_philox 0
 movr(20,7)
 movr(21,0)
 movr(22,ZR)
 movr(23,ZR)
 arg_lo(24,6)
 arg_lo(25,7)
 %rep 7
  imad_hi_u_i(26,22,0xcd9e8d57,ZR)
  imad_hi_u_i(27,20,0xd2511f53,ZR)
  xor_r(26,26,21)
  xor_r(27,27,23)
  imad_i(21,22,0xcd9e8d57,ZR)
  imad_i(23,20,0xd2511f53,ZR)
  xor_r(20,26,24)
  xor_r(22,27,25)
  iadd3_i(24,24,0x9e3779b9,ZR)
  iadd3_i(25,25,0xbb67ae85,ZR)
 %endrep
 shr_u_i(20,20,8)
 i2fp_u32(20,20)
 fmul_i(20,20,0x33800000)
%endmacro

; In each binade, floor(a/delta) + offset gives the lower code.
; Compare the fractional part before adding offset to preserve tiny values.
%macro nv_sr 0
 nv_philox
 fabs(21,11)
 movi(22,0x40c00000)
 fmin(21,21,22)
 isetp_u_i(P1,21,0x40000000,1)
 isetp_u_i(P2,21,0x40800000,6)
 fmul_i(22,21,0x40000000)
 fmul_i(23,21,0x3f000000)
 sel120(21,22,21,P1)
 sel120(21,23,21,P2)
 sel120_i(24,ZR,2,P1)
 sel120_i(24,24,4,P2+8)
 f2i_u_trunc(22,21)
 i2fp_u32(23,22)
 fsub(21,21,23)
 fsetp_r(P1,20,21,1)
 iadd(22,22,24)
 issue120 ctl_alu,P1,iadd3_i(22,22,1,ZR)
 shr_u_i(23,11,28)
 and_i(23,23,8)
 isetp_u_i(P1,22,0,5)
 or_r(23,23,22)
 sel120(11,23,ZR,P1)
 shfl_bfly(13,11,1)
 imad_i(16,13,16,11)
%endmacro

; Common output: R2=lane, R5=linear output group of 32, R11=value,
; R18=alpha, R12=half-warp peak. Preserve R0..7 and R28+.
%macro nv_peak 0
 fabs(12,11)
 %assign %%step 8
 %rep 4
  shfl_bfly(13,12,%%step)
  fmax(12,12,13)
  %assign %%step %%step/2
 %endrep
%endmacro

%macro nv_pack 3
 fmul_i(14,18,0x40c00000)
 mufu_rcp(14,14)
 fmul(14,12,14)
 f2fp_e4m3(15,ZR,14)
 shr_u_i(17,2,4)
 imad_i(17,5,2,17)
 ptr_arg_shl 8,%2,17,0
 and_i(17,2,15)
 isetp_u_i(P0,17,0,2)
 issue120 ctl_store,P0,stg_u8(8,15,0)
 snop120 wait120(1)
 f2fp_f16_e4m3(14,15)
 half_float(14,14,0)
 fmul(14,14,18)
 isetp_u_i(P0,14,0,5)
 mufu_rcp(14,14)
 sel120(14,14,ZR,P0)
 fmul(11,11,14)
 sel120(11,11,ZR,P0) ; canonical zero for a zero scale
 %if %3
  nv_sr
 %else
  shfl_bfly(13,11,1)
  f2fp_e2m1(16,13,11)
 %endif
 shr_u_i(17,2,1)
 imad_i(17,5,16,17)
 ptr_arg_shl 8,%1,17,0
 and_i(17,2,1)
 isetp_u_i(P0,17,0,2)
 issue120 ctl_store,P0,stg_u8(8,16,0)
 snop120 wait120(1)
%endmacro

%macro nv_quant 1
 s2r(0,SR_CTAID_X)
 s2r(1,SR_CTAID_Y)
 s2r(2,SR_TID_X)
 movc(3,GRID_Y)
 arg_lo(4,3)
 arg_lo(19,5)
 imad(5,0,3,1)
 imad_i(6,1,32,2)
 imad(7,0,4,6)
 isetp_u_r(P0,6,4,1)
 movr(10,ZR)
 and_i(13,19,1)
 isetp_u_i(P1,13,0,5)
 jump120 .float,P1
 ptr_arg_shl 8,0,7,1
 issue120 ctl_slow,P0,ldg_u16(10,8,0)
 snop120 wait120(1)
 half_float(11,10,0)
 jump120 .peak
.float:
 ptr_arg_shl 8,0,7,2
 issue120 ctl_slow,P0,ldg_32(10,8,0)
 snop120 wait120(1)
 movr(11,10)
.peak:
 nv_peak
 and_i(13,19,2)
 isetp_u_i(P1,13,0,2)
 jump120 .pack,P1
 shfl_bfly(13,12,16)
 fmax(12,12,13)
 arg_64(8,4)
 isetp_u_i(P0,2,0,2)
 issue120 ctl_store,P0,redg_max_u32(8,12)
 snop120 wait120(1)
 quit120
.pack:
 nv_alpha 18,4,8
 nv_pack 1,2,%1
 quit120
 SASS_END
%endmacro

kernel120 quant_act_nvfp4,6,24,0,0
 nv_quant 0
kernel120 quant_grad_nvfp4_sr,8,32,0,0
 nv_quant 1

%macro nv_accumulate_row 2
 skip_unset 64,.noadd%+%1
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
 %assign %%j 0
 %rep 16
  %assign %%x %2+4*(%%j/2)+(%%j&1)
  fast(fadd(%%x,%%x,152+%%j))
  %assign %%j %%j+1
 %endrep
.noadd%+%1:
%endmacro

%macro nv_add_old 1
 and_i(157,137,64)
 isetp_u_i(P2,157,0,5)
 pand120(P2,P0,P2)
 %if %1=1
  issue120 async_read(1),P2,ldg_u16(164,162,0)
  snop120 wait120(2)
  half_float(164,164,0)
 %else
  issue120 async_read(1),P2,ldg_32(164,162,0)
  snop120 wait120(2)
 %endif
 issue120 ctl_alu,P2,fadd(160,160,164)
%endmacro

kernel120 gemm_nvfp4_nt,15,255,49152,1
 fp4_gemm 1

; Eight warps cover four rows each. Store [row][col], read [col][row].
kernel120 repack_nvfp4_t,6,40,4224,1
 s2r(0,SR_CTAID_X)
 s2r(1,SR_CTAID_Y)
 s2r(3,SR_TID_X)
 and_i(2,3,31)
 shr_u_i(3,3,5)
 arg_lo(4,4)
 arg_lo(6,5)
 movc(7,GRID_Y)
 iadd3_i(28,6,63,ZR)
 shr_u_i(28,28,6)
 imad_i(29,0,32,2)
 imad_i(30,1,32,3)
 imad_i(31,3,33,2)
 shl_i(31,31,2)
 and_i(32,2,1)
 isetp_u_i(P1,32,0,5)
 %assign t 0
 %rep 4
  isetp_u_r(P0,30,4,1)
  imad(33,30,28,ZR)
  shl_i(33,33,5)
  shr_u_i(34,29,1)
  iadd(33,33,34)
  ptr_arg_shl 8,0,33,0
  shr_u_i(34,33,3)
  ptr_arg_shl 14,1,34,0
  movr(10,ZR)
  movr(12,ZR)
  issue120 async_read(1),P0,ldg_u8(10,8,0)
  issue120 async_read(1),P0,ldg_u8(12,14,0)
  snop120 wait120(2)
  f2fp_f16_e2m1(10,10)
  f2fp_f16_e4m3(12,12)
  half_float(11,10,0)
  half_float(13,10,1)
  sel120(11,13,11,P1)
  half_float(12,12,0)
  fmul(11,11,12)
  sts_32(31,11,t*1056)
  iadd3_i(30,30,8,ZR)
  %assign t t+1
 %endrep
 bar_sync0
 imad_i(31,2,33,3)
 shl_i(31,31,2)
 imad_i(30,0,32,3)
 movi(18,0x3f800000)
 %assign t 0
 %rep 4
  isetp_u_r(P0,30,6,6)
  quit120_p P0
  imad(5,30,7,1)
  lds_32(11,31,t*32)
  nv_peak
  nv_pack 2,3,0
  iadd3_i(30,30,8,ZR)
  %assign t t+1
 %endrep
 quit120
 SASS_END
