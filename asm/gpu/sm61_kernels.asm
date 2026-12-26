%include "gpu/sass_sm61.inc"
; Each entry starts on a bundle boundary. The optional NASM map
; supplies offsets to the ELF writer, without a header in raw text.
%ifdef MAPFILE
[map symbols MAPFILE]
%endif
%macro kernel 4
 %1:
 %1 %+ _regs equ %3
 %1 %+ _shared equ %4
 SASS_BEGIN
%endmacro
%macro finish 0
 quit
 SASS_END
%endmacro
%macro linear_index 0
 sr(0,TID_X)
 sr(2,CTA_X)
 movc(3,8)
 xmad(0,2,3,0)
%endmacro
; name, number of 8-byte arguments, register count, static shared bytes
kernel vec_add_sm61,4,16,0
 linear_index
 arg(4,3)
 iset(0,0,4,6)
 quit,0
 shl_i(0,0,2)
 ptr 6,0,0
 ptr 8,1,0
 ptr 10,2,0
 ldg(12,6,4,0)
 ldg(13,8,4,0)
 fadd(12,12,13)
 stg(12,10,4,0)
 finish

%ifndef GP104_VEC_ONLY
kernel abi_sm61,1,10,0
 sr(0,TID_X)
 sr(5,TID_Y)
 lop(0,0,5,1)
 sr(5,TID_Z)
 lop(0,0,5,1)
 sr(5,CTA_X)
 lop(0,0,5,1)
 sr(5,CTA_Y)
 lop(0,0,5,1)
 sr(5,CTA_Z)
 lop(0,0,5,1)
 iset(0,0,ZR,4)
 quit,0
 ptr 2,0,ZR
 %assign j 0
 %rep 8
 movc(4,j*4)
 stg(4,2,4,j*4)
 %assign j j+1
 %endrep
 finish

; 64x64x64 tile. 256 threads, each accumulates a 4x4 outer product.
; A[M,K], B[N,K] signed bytes, sa[M], sw[N], bias[N], C[M,N], K, N.
; M padded to 64 by caller. N and K multiples of 64.
kernel gemm_w8a8_sm61,8,80,10240
 sr(0,TID_X)
 sr(2,CTA_X)
 sr(3,CTA_Y)
 arg(4,6)
 arg(5,7)
 shr_i(6,0,2)
 mask(7,0,3)
 shl_i(7,7,4)
 isc(8,3,6,6)
 isc(9,2,6,6)
 xmad(10,8,4,7)
 xmad(11,9,4,7)
 ptr 12,0,10
 ptr 14,1,11
 li(8,80)
 xmad(9,6,8,7)
 mask(6,0,15)
 shr_i(7,0,4)
 xmad(10,7,8,ZR)
 xmad(11,6,8,ZR)
 isc(6,2,6,6)
 isc(7,3,7,6)
 %assign j 0
 %rep 16
 movr(32+j,ZR)
 %assign j j+1
 %endrep
 mark tile
 emit 0xeed6200000000000|ab(16,12,0),ctrl(4,1,1,7,0,0)
 emit 0xeed6200000000000|ab(20,14,0),ctrl(4,1,2,7,0,0)
 sync_cta
 emit 0xef5e000000000000|ab(16,9,0),ctrl(4,1,7,0,6,0)
 sts(20,9,6,5120)
 sync_cta
 %assign chunk 0
 %rep 4
 %assign j 0
 %rep 4
 emit 0xef4e000000000000|ab(48+4*j,10,1280*j+chunk*16),ctrl(2,1,1,7,0,0)
 emit 0xef4e000000000000|ab(64+4*j,11,5120+1280*j+chunk*16),ctrl(2,1,2,7,0,0)
 %assign j j+1
 %endrep
 %assign j 0
 %rep 64
 %assign r j/4 % 4
 %assign col j % 4
 %assign dst 32+4*r+col
 emit 0x53fa800000000000|abc(dst,48+4*r+j/16,64+4*col+j/16,dst),ctrl(1,1,7,7,6*(j=0),0)
 %assign j j+1
 %endrep
 %assign chunk chunk+1
 %endrep
 advance 12,64
 advance 14,64
 addi(4,4,-64)
 iset(0,4,ZR,4)
 branch tile,0
 shl_i(8,6,2)
 shl_i(9,7,2)
 ptr 12,2,9
 ptr 14,3,8
 ptr 16,4,8
 %assign j 0
 %rep 4
 ldg(20+j,12,4,64*j)
 ldg(24+j,14,4,64*j)
 ldg(28+j,16,4,64*j)
 %assign j j+1
 %endrep
 %assign r 0
 %rep 4
 addi(9,7,16*r)
 xmad(10,9,5,6)
 shl_i(10,10,2)
 ptr 18,5,10
 %assign col 0
 %rep 4
 %assign dst 32+4*r+col
 i2f(dst,dst)
 fmul(11,20+r,24+col)
 fmul(dst,dst,11)
 fadd(dst,dst,28+col)
 stg(dst,18,4,64*col)
 %assign col col+1
 %endrep
 %assign r r+1
 %endrep
 finish

%macro warp_reduce 3
 %assign delta 16
 %rep 5
 shfl(%2,%1,delta,3)
 %if %3
 fmax(%1,%1,%2)
 %else
 fadd(%1,%1,%2)
 %endif
 %assign delta delta/2
 %endrep
%endmacro

; FP32 projection for embedding and output layers. One warp per dot.
; A, W (row-major), bias, output, K, N. K multiple of 64.
kernel linear_sm61,6,32,0
 sr(0,TID_X)
 sr(2,CTA_X)
 sr(3,CTA_Y)
 arg(4,4)
 arg(5,5)
 shl_i(0,0,1)
 xmad(6,3,4,0)
 xmad(7,2,4,0)
 shl_i(6,6,2)
 shl_i(7,7,2)
 ptr 8,0,6
 ptr 10,1,7
 movr(12,ZR)
 mark dotloop
 emit 0xeed5200000000000|ab(16,8,0),ctrl(4,1,1,7,0,0)
 emit 0xeed5200000000000|ab(20,10,0),slow
 emit 0x5980000000000000|abc(12,16,20,12),ctrl(6,1,7,7,2,0)
 ffma(12,17,21,12)
 advance 8,256
 advance 10,256
 addi(4,4,-64)
 iset(0,4,ZR,4)
 branch dotloop,0
 warp_reduce 12,13,0
 iset(0,0,ZR,4)
 quit,0
 shl_i(6,2,2)
 ptr 8,2,6
 xmad(7,3,5,2)
 shl_i(7,7,2)
 ptr 10,3,7
 ldg(14,8,4,0)
 fadd(12,12,14)
 stg(12,10,4,0)
 finish

; [sequence,heads,128]. Grid (ceil(Sq/4),heads), block (32,4).
; Q,K,V,O,Sq,Sk,heads. One online softmax state per warp.
kernel flash_attn_fwd_sm61,7,48,0
 sr(0,TID_X)
 sr(2,TID_Y)
 sr(3,CTA_X)
 sr(4,CTA_Y)
 arg(5,4)
 arg(6,5)
 arg(7,6)
 isc(2,3,2,2)
 iset(0,2,5,6)
 quit,0
 xmad(3,2,7,4)
 shl_i(0,0,4)
 isc(8,3,0,9)
 isc(9,4,0,9)
 ptr 10,0,8
 ptr 12,1,9
 ptr 14,2,9
 ptr 16,3,8
 shl_i(7,7,9)
 fl(18,0.12751743082459868)
 li(19,0xff7fffff)
 movr(20,ZR)
 movr(24,ZR)
 movr(25,ZR)
 movr(26,ZR)
 movr(27,ZR)
 ldg(28,10,6,0)
 mark keyloop
 emit 0xeed6200000000000|ab(32,12,0),ctrl(4,1,1,7,0,0)
 emit 0xeed6200000000000|ab(36,14,0),ctrl(4,1,2,7,0,0)
 addi(6,6,-1)
 iset(0,6,ZR,4)
 emit 0x5c68000000000000|ab(21,28,32),ctrl(6,1,7,7,2,0)
 ffma(21,29,33,21)
 ffma(21,30,34,21)
 ffma(21,31,35,21)
 warp_reduce 21,22,0
 fmul(21,21,18)
 fmax(22,21,19)
 fsub(23,19,22)
 fsub(21,21,22)
 movr(19,22)
 ex2(23,23)
 ex2(21,21)
 ffma(20,20,23,21)
 emit 0x5c10800000000000|ab(12,12,7)
 emit 0x5c10080000000000|ab(13,13,ZR)
 emit 0x5c10800000000000|ab(14,14,7)
 emit 0x5c10080000000000|ab(15,15,ZR)
 %assign j 0
 %rep 4
 emit 0x5c68000000000000|ab(24+j,24+j,23),ctrl(2,1,7,7,0,0)
 %assign j j+1
 %endrep
 %assign j 0
 %rep 4
 emit 0x5980000000000000|abc(24+j,36+j,21,24+j),ctrl(2,1,7,7,4*(j=0),0)
 %assign j j+1
 %endrep
 branch keyloop,0
 rcp(20,20)
 %assign j 0
 %rep 4
 fmul(24+j,24+j,20)
 %assign j j+1
 %endrep
 stg(24,16,6,0)
 finish

; Eight warps. Store each lane to a separate word, read lane 0 of
; each warp, then reduce the eight partials within each group of 8.
%macro block_reduce 1
 warp_reduce 12,13,%1
 shl_i(14,0,2)
 mask(15,0,7)
 shl_i(15,15,7)
 sync_cta
 sts(12,14,4,0)
 sync_cta
 lds(12,15,4,0)
 %assign delta 4
 %rep 3
 shfl(13,12,delta,3)
 %if %1
 fmax(12,12,13)
 %else
 fadd(12,12,13)
 %endif
 %assign delta delta/2
 %endrep
%endmacro

; X,Y,scale,shift,rms,adaln. Width 1536. RMS uses zero shift.
kernel rmsnorm_mod_sm61,6,36,1024
 sr(0,TID_X)
 sr(2,CTA_X)
 li(3,1536)
 xmad(4,2,3,0)
 shl_i(4,4,2)
 shl_i(5,0,2)
 ptr 6,0,4
 ptr 8,1,4
 ptr 10,2,5
 ptr 16,3,5
 arg(18,4)
 arg(19,5)
 fl(20,0.0006510416666666666)
 fl(21,0.000001)
 fl(22,1.0)
 movr(12,ZR)
 %assign j 0
 %rep 6
 ldg(24+j,6,4,j*1024)
 fadd(12,12,24+j)
 %assign j j+1
 %endrep
 block_reduce 0
 fmul(23,12,20)
 iset(0,18,ZR,4)
 sel(23,ZR,23,0)
 movr(12,ZR)
 %assign j 0
 %rep 6
 fsub(24+j,24+j,23)
 ffma(12,24+j,24+j,12)
 %assign j j+1
 %endrep
 block_reduce 0
 ffma(12,12,20,21)
 rsq(12,12)
 iset(0,19,ZR,4)
 sel(22,22,ZR,0)
 %assign j 0
 %rep 6
 ldg(30,10,4,j*1024)
 ldg(31,16,4,j*1024)
 fadd(30,30,22)
 fmul(32,24+j,12)
 ffma(32,32,30,31)
 stg(32,8,4,j*1024)
 %assign j j+1
 %endrep
 finish

; X, signed byte output, scales, K. K=1536 or 8960.
kernel quant_act_s8_sm61,4,32,1024
 sr(0,TID_X)
 sr(2,CTA_X)
 arg(3,3)
 xmad(4,2,3,0)
 shl_i(5,4,2)
 ptr 6,0,5
 ptr 8,1,4
 shl_i(5,2,2)
 ptr 10,2,5
 movr(16,6)
 movr(17,7)
 movr(18,3)
 fl(12,0.00000001)
 li(19,0x7fffffff)
 mark maxloop
 ldg(20,16,4,0)
 lop(20,20,19,0)
 fmax(12,12,20)
 advance 16,1024
 addi(18,18,-256)
 iset(0,18,ZR,4)
 branch maxloop,0
 block_reduce 1
 fl(21,127.0)
 quotient 22,12,21,23,24
 iset(0,0,ZR,2)
 emit 0xeedc200000000000|ab(22,10,0),storectl,0
 quotient 22,21,12,23,24
 mark quantloop
 ldg(20,6,4,0)
 fmul(20,20,22)
 f2i(20,20)
 stg(20,8,0,0)
 advance 6,1024
 advance 8,256
 addi(3,3,-256)
 iset(0,3,ZR,4)
 branch quantloop,0
 finish

; Grid.x * block.x equals row width. Grid.y selects row.
%macro row_offsets 0
 linear_index
 sr(4,CTA_Y)
 movc(5,0x14)
 xmad(5,5,3,ZR)
 xmad(6,4,5,0)
 shl_i(6,6,2)
 shl_i(7,0,2)
%endmacro

; SiLU or tanh-approximate GELU via sigmoid. X,Y,gelu.
kernel silu_mul_sm61,3,24,0
 row_offsets
 ptr 8,0,6
 ptr 10,1,6
 arg(12,2)
 ldg(13,8,4,0)
 fl(14,1.0)
 fl(15,-1.4426950408889634)
 fl(16,0.044715)
 fl(17,1.5957691216057308)
 fmul(18,13,13)
 ffma(18,18,16,14)
 fmul(18,18,17)
 iset(0,12,ZR,4)
 sel(18,18,14,0)
 fmul(18,18,13)
 fmul(18,18,15)
 ex2(18,18)
 fadd(18,18,14)
 rcp(18,18)
 fmul(18,18,13)
 stg(18,10,4,0)
 finish

; X, addend, gate vector, Y. Y = X * gate + addend.
kernel gate_add_sm61,4,20,0
 row_offsets
 ptr 8,0,6
 ptr 10,1,6
 ptr 12,2,7
 ptr 14,3,6
 ldg(16,8,4,0)
 ldg(17,10,4,0)
 ldg(18,12,4,0)
 fmul(16,16,18)
 fadd(16,16,17)
 stg(16,14,4,0)
 finish

; X,Y,cos_sin[seq,64,2]. Block of 64 lanes per (head,token).
kernel rope_3d_sm61,3,24,0
 row_offsets
 shl_i(6,6,1)
 mask(7,7,255)
 shl_i(7,7,1)
 isc(7,4,7,9)
 ptr 8,0,6
 ptr 10,1,6
 ptr 12,2,7
 ldg(14,8,5,0)
 ldg(16,12,5,0)
 fmul(18,14,16)
 fnma(18,15,17,18)
 fmul(19,15,16)
 ffma(19,14,17,19)
 stg(18,10,5,0)
 finish

; Index table is in bytes. Gather channel-major input or scatter
; head output (pixel-major within each 2x2 patch).
kernel patchify_sm61,4,16,0
 linear_index
 shl_i(0,0,2)
 ptr 4,2,0
 ldg(6,4,4,0)
 arg(7,3)
 iset(0,7,ZR,4)
 sel(8,0,6,0)
 sel(9,6,0,0)
 ptr 10,0,8
 ptr 12,1,9
 ldg(14,10,4,0)
 stg(14,12,4,0)
 finish

; Frequencies, output, FP32 timestep. Exactly 128 threads.
kernel time_embed_sm61,3,16,0
 sr(0,TID_X)
 shl_i(0,0,2)
 ptr 2,0,0
 ptr 4,1,0
 arg(6,2)
 ldg(7,2,4,0)
 fmul(7,7,6)
 emit 0x5c90000000000000|ab(8,255,7)
 mufu(9,8,0)
 mufu(10,8,1)
 stg(9,4,4,0)
 stg(10,4,4,512)
 finish

; X,V,noise,Y,sigma,next,1-next. Last step uses next=0.
kernel euler_step_sm61,7,24,0
 linear_index
 shl_i(0,0,2)
 ptr 4,0,0
 ptr 6,1,0
 ptr 8,2,0
 ptr 10,3,0
 arg(12,4)
 arg(13,5)
 arg(14,6)
 ldg(16,4,4,0)
 ldg(17,6,4,0)
 ldg(18,8,4,0)
 fnma(16,17,12,16)
 fmul(16,16,14)
 ffma(16,18,13,16)
 stg(16,10,4,0)
 finish

; CPU-compatible projections. Row-major input, transposed W[K,N].
; One output per thread, serial FFMA chain in increasing K order.
kernel ordered_linear_sm61,6,40,0
 linear_index
 sr(4,CTA_Y)
 arg(5,4)
 arg(6,5)
 xmad(7,4,5,ZR)
 shl_i(7,7,2)
 shl_i(8,0,2)
 ptr 10,0,7
 ptr 12,1,8
 ptr 14,2,8
 xmad(9,4,6,0)
 shl_i(9,9,2)
 ptr 16,3,9
 shl_i(6,6,2)
 movr(18,ZR)
 mark ordered_dot
 ldg(20,10,6,0)
 %assign j 0
 %rep 4
 emit 0xeed4200000000000|ab(24+j,12,0),ctrl(4,1,j+1,0,0,0)
 emit 0x5c10800000000000|ab(12,12,6)
 emit 0x5c10080000000000|ab(13,13,ZR)
 %assign j j+1
 %endrep
 %assign j 0
 %rep 4
 emit 0x5980000000000000|abc(18,20+j,24+j,18),ctrl(6,1,7,7,2<<j,0)
 %assign j j+1
 %endrep
 advance 10,16
 addi(5,5,-4)
 iset(0,5,ZR,4)
 branch ordered_dot,0
 ldg(19,14,4,0)
 fadd(18,18,19)
 stg(18,16,4,0)
 finish

; One warp per 1536-wide row. Replicate the serial reductions with
; indexed shuffles so every lane can normalize its own 48 values.
kernel ordered_norm_sm61,6,80,0
 sr(0,TID_X)
 sr(2,CTA_X)
 li(3,1536)
 xmad(4,2,3,0)
 shl_i(4,4,2)
 shl_i(5,0,2)
 ptr 6,0,4
 ptr 8,1,4
 ptr 10,2,5
 ptr 16,3,5
 arg(18,4)
 arg(19,5)
 fl(20,1536.0)
 fl(21,0.000001)
 fl(22,1.0)
 movr(12,ZR)
 movr(13,ZR)
 %assign j 0
 %rep 48
 ldg(32+j,6,4,j*128)
 %assign j j+1
 %endrep
 %macro serial_reduce 1
 movr(24,6)
 movr(25,7)
 li(26,48)
 mark %%serial_loop
 ldg(27,24,4,0)
 %if %1
 fsub(27,27,14)
 %endif
 %assign j 0
 %rep 32
 shfl(28,27,j,0)
 %if %1
 ffma(13,28,28,13)
 %else
 fadd(12,12,28)
 %endif
 %assign j j+1
 %endrep
 advance 24,128
 addi(26,26,-1)
 iset(0,26,ZR,4)
 branch %%serial_loop,0
 %endmacro
 serial_reduce 0
 quotient 14,12,20,23,24
 iset(0,18,ZR,4)
 sel(14,ZR,14,0)
 serial_reduce 1
 quotient 15,13,20,23,24
 fadd(15,15,21)
 rsq(23,15)
 fl(24,0.5)
 fmul(24,23,24)
 fmul(25,23,15)
 %rep 2
 fnma(26,25,25,15)
 ffma(25,26,24,25)
 %endrep
 iset(0,19,ZR,4)
 sel(22,22,ZR,0)
 %assign j 0
 %rep 48
 ldg(30,10,4,j*128)
 ldg(31,16,4,j*128)
 fadd(30,30,22)
 fsub(27,32+j,14)
 quotient 28,27,25,23,24
 fmul(29,28,30)
 fadd(29,29,31)
 ffma(28,28,30,31)
 sel(28,28,29,0)
 stg(28,8,4,j*128)
 %assign j j+1
 %endrep
 finish

kernel ordered_rope_sm61,3,36,0
 row_offsets
 shl_i(6,6,1)
 mask(7,7,255)
 shl_i(7,7,2)
 isc(7,4,7,10)
 ptr 8,0,6
 ptr 10,1,6
 ptr 12,2,7
 ldg(14,8,5,0)
 ldg(16,12,6,0)
 f2d(20,14)
 f2d(22,15)
 dmul(24,16,20)
 dnma(24,18,22,24)
 dmul(26,16,22)
 dfma(26,18,20,26)
 d2f(28,24)
 d2f(29,26)
 stg(28,10,5,0)
 finish

; Evaluate the same sigmoid polynomial as activation_serial. The LUT
; is independent of the model, with the highest coefficient last.
kernel ordered_act_sm61,4,52,0
 row_offsets
 ptr 8,0,6
 ptr 10,1,6
 arg(12,2)
 ptr 14,3,ZR
 ldg(13,8,4,0)
 f2d(16,13)
 constant64 18,1.0
 constant64 20,0.044715
 constant64 22,0.7978845608028654
 dmul(24,16,16)
 dfma(24,24,20,18)
 dmul(24,24,16)
 dmul(24,24,22)
 dadd(24,24,24)
 iset(0,12,ZR,4)
 sel(24,24,16,0)
 sel(25,25,17,0)
 constant64 26,-1.0
 dmul(24,24,26)
 constant64 26,88.0
 emit 0x5c50000000000000|abc(24,24,26,7),slow
 constant64 26,-88.0
 emit 0x5c50000000000000|abc(24,24,26,15),slow
 constant64 26,1.4426950408889634
 dmul(28,24,26)
 d2i(30,28)
 i2d(28,30)
 constant64 26,0.6931471805599453
 dnma(24,28,26,24)
 addi(30,30,1023)
 shl_i(33,30,20)
 movr(32,ZR)
 ldg(34,14,5,104)
 %assign j 12
 %rep 13
 ldg(36,14,5,j*8)
 dfma(34,34,24,36)
 %assign j j-1
 %endrep
 dmul(34,34,32)
 dadd(34,34,18)
 d2f(38,34)
 rcp(38,38)
 f2d(40,38)
 dmul(42,16,40)
 %rep 2
 dnma(44,42,34,16)
 dfma(42,44,40,42)
 %endrep
 d2f(46,42)
 stg(46,10,4,0)
 finish

; Cody-Waite range reduction and degree-six exp for nonpositive x.
; Constants and evaluation order follow the AVX2 attention path.
%macro exp_poly 1
 fl(40,-88.0)
 fmax(%1,%1,40)
 fl(40,1.44269504)
 fmul(41,%1,40)
 f2i(42,41)
 i2f(41,42)
 fl(40,0.693359375)
 fnma(%1,41,40,%1)
 fl(40,-0.000212194440)
 fnma(%1,41,40,%1)
 fl(43,0.00138888889)
 fl(40,0.00833333377)
 ffma(43,43,%1,40)
 fl(40,0.0416666679)
 ffma(43,43,%1,40)
 fl(40,0.166666672)
 ffma(43,43,%1,40)
 fl(40,0.5)
 ffma(43,43,%1,40)
 fl(40,1.0)
 ffma(43,43,%1,40)
 ffma(43,43,%1,40)
 addi(42,42,127)
 shl_i(42,42,23)
 fmul(%1,43,42)
%endmacro

; Same online update, grouped in 64-key tiles to match the CPU.
; 64 threads per (query,head). K,V rows padded to a multiple of 64
; with finite values. Argument 7 is the first query of this launch.
kernel ordered_attn_sm61,8,96,768
 sr(0,TID_X)
 sr(2,CTA_X)
 sr(3,CTA_Y)
 arg(4,7)
 iadd(2,2,4)
 arg(4,5)
 arg(5,6)
 xmad(6,2,5,3)
 shl_i(7,0,3)
 isc(6,6,7,9)
 ptr 8,0,6
 ptr 10,3,6
 xmad(12,0,5,3)
 shl_i(12,12,9)
 ptr 14,1,12
 isc(12,3,7,9)
 ptr 16,2,12
 ldg(18,8,5,0)
 fl(20,0.0883883461356163)
 fmul(18,18,20)
 fmul(19,19,20)
 sts(18,7,5,0)
 sync_cta
 shl_i(6,0,2)
 mask(8,6,28)
 li(9,0x1)
 shr_i(9,0,5)
 lop(9,9,9,0)
 shl_i(9,9,7)
 li(12,128)
 lop(9,9,12,2)
 shl_i(5,5,15)
 movr(18,ZR)
 movr(19,ZR)
 fl(20,-1.0e30)
 movr(21,ZR)
 movr(22,ZR)
 mark att_tile
 %assign j 0
 %rep 8
 movr(24+j,ZR)
 %assign j j+1
 %endrep
 %assign part 0
 %rep 8
 %assign j 0
 %rep 4
 emit 0xeed6200000000000|ab(48+4*j,14,part*64+16*j),ctrl(3,1,1,7,0,0)
 emit 0xef4e000000000000|ab(64+4*j,ZR,part*64+16*j),ctrl(3,1,2,7,0,0)
 %assign j j+1
 %endrep
 %assign j 0
 %rep 16
 %assign dst 24+(j % 8)
 emit 0x5980000000000000|abc(dst,48+j,64+j,dst),ctrl(2,1,7,7,6*(j=0),0)
 %assign j j+1
 %endrep
 %assign part part+1
 %endrep
 %assign j 0
 %rep 4
 fadd(24+2*j,24+2*j,25+2*j)
 %assign j j+1
 %endrep
 fadd(24,24,26)
 fadd(28,28,30)
 fadd(24,24,28)
 iadd(25,22,0)
 iset(0,25,4,6)
 fl(26,-1.0e30)
 sel(24,26,24,0)
 movr(25,24)
 warp_reduce 25,26,1
 sync_cta
 sts(25,6,4,512)
 sync_cta
 lds(26,9,4,512)
 fmax(25,25,26)
 fmax(25,25,20)
 fsub(26,20,25)
 fsub(24,24,25)
 movr(20,25)
 exp_poly 26
 exp_poly 24
 sync_cta
 sts(24,6,4,512)
 sync_cta
 movr(25,ZR)
 %assign j 0
 %rep 8
 lds(27,8,4,512+j*32)
 fadd(25,25,27)
 %assign j j+1
 %endrep
 shfl(27,25,4,3)
 fadd(25,25,27)
 shfl(27,25,1,3)
 fadd(25,25,27)
 shfl(27,25,2,3)
 fadd(25,25,27)
 ffma(21,21,26,25)
 fmul(18,18,26)
 fmul(19,19,26)
 ; Grid.y is the head count. The production stride is 12 * 512.
 %assign part 0
 %rep 8
 %assign j 0
 %rep 8
 emit 0xeed5200000000000|ab(48+2*j,16,(part*8+j)*6144),ctrl(3,1,1,7,0,0)
 %assign j j+1
 %endrep
 emit 0xef4e000000000000|ab(64,ZR,512+part*32),ctrl(3,1,2,7,0,0)
 emit 0xef4e000000000000|ab(68,ZR,528+part*32),ctrl(3,1,2,7,0,0)
 %assign j 0
 %rep 8
 emit 0x5980000000000000|abc(18,48+2*j,64+j,18),ctrl(3,1,7,7,6*(j=0),0)
 emit 0x5980000000000000|abc(19,49+2*j,64+j,19),ctrl(3,1,7,7,0,0)
 %assign j j+1
 %endrep
 %assign part part+1
 %endrep
 emit 0x5c10800000000000|ab(14,14,5)
 emit 0x5c10080000000000|ab(15,15,ZR)
 emit 0x5c10800000000000|ab(16,16,5)
 emit 0x5c10080000000000|ab(17,17,ZR)
 addi(22,22,64)
 iset(0,22,4,1)
 branch att_tile,0
 fl(23,1.0)
 quotient 24,23,21,25,26
 fmul(18,18,24)
 fmul(19,19,24)
 stg(18,10,5,0)
 finish
%include "gpu/sm61_train_kernels.asm"
%include "gpu/sm61_vae_kernels.asm"
%endif
