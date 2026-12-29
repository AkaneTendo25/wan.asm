; Pascal (sm_61) LoRA QLoRA training kernels: W8A32 forward/backward,
; zero-atomic FP32 GEMM (NT/NN/TN), and FP16/FP32 conversion.
; Included from asm/gpu/sm61_kernels.asm inside %ifndef GP104_VEC_ONLY.

; Convert FP32[N] -> FP16[N]. Grid (ceil(N/256), 1), block 256.
kernel f32_to_f16_sm61,3,16,0
 sr(0,TID_X)
 sr(2,CTA_X)
 isc(0,2,0,8)
 arg(4,2)
 iset(0,0,4,6)
 quit,0
 shl_i(5,0,2)
 shl_i(6,0,1)
 ptr 8,0,5
 ptr 10,1,6
 ldg(12,8,4,0)
 f2h(12,12)
 stg(12,10,2,0)
 finish

; Convert FP16[N] -> FP32[N]. Grid (ceil(N/256), 1), block 256.
kernel f16_to_f32_sm61,3,16,0
 sr(0,TID_X)
 sr(2,CTA_X)
 isc(0,2,0,8)
 arg(4,2)
 iset(0,0,4,6)
 quit,0
 shl_i(5,0,1)
 shl_i(6,0,2)
 ptr 8,0,5
 ptr 10,1,6
 ldg(12,8,2,0)
 h2f(12,12)
 stg(12,10,4,0)
 finish

; W8A32 forward: Y[M,N] = (X[M,K] @ W_int8[N,K]^T) * sw[N] + bias[N].
; 64x64 output tile, BK=16, 256 threads (4x4 per thread).
; N and K multiples of 64; M arbitrary >= 1.
; Args: X, W, sw, bias, Y, M, N, K.
kernel gemm_w8a32_fwd_sm61,8,80,10240
 sr(0,TID_X)
 sr(2,CTA_X)
 sr(3,CTA_Y)
 arg(4,5)
 arg(5,6)
 arg(6,7)
 shr_i(7,0,2)
 mask(8,0,3)
 shl_i(8,8,2)
 isc(9,3,7,6)
 isc(10,2,7,6)
 iset(1,9,4,1)
 xmad(11,9,6,8)
 shl_i(11,11,2)
 ptr 12,0,11
 xmad(11,10,6,8)
 ptr 14,1,11
 li(28,80)
 shl_i(29,8,2)
 xmad(11,7,28,29)
 shr_i(7,0,4)
 mask(8,0,15)
 xmad(9,7,28,ZR)
 xmad(10,8,28,ZR)
 isc(28,3,7,6)
 isc(29,2,8,6)
 %assign j 0
 %rep 16
 movr(32+j,ZR)
 %assign j j+1
 %endrep
 mark w8f_tile
 movr(16,ZR)
 movr(17,ZR)
 movr(18,ZR)
 movr(19,ZR)
 ldg(16,12,6,0),1
 ldg(20,14,4,0)
 s8_to_f(24,20,0)
 s8_to_f(25,20,1)
 s8_to_f(26,20,2)
 s8_to_f(27,20,3)
 sync_cta
 sts(16,11,6,0)
 sts(24,11,6,5120)
 sync_cta
 %assign chunk 0
 %rep 4
 %assign j 0
 %rep 4
 emit 0xef4e000000000000|ab(48+4*j,9,1280*j+chunk*16),ctrl(2,1,1,7,0,0)
 emit 0xef4e000000000000|ab(64+4*j,10,5120+1280*j+chunk*16),ctrl(2,1,2,7,0,0)
 %assign j j+1
 %endrep
 %assign kk 0
 %rep 4
 %assign r 0
 %rep 4
 %assign c 0
 %rep 4
 emit 0x5980000000000000|abc(32+4*r+c,48+4*r+kk,64+4*c+kk,32+4*r+c),ctrl(1,1,7,7,6*(kk=0 && r=0 && c=0),0)
 %assign c c+1
 %endrep
 %assign r r+1
 %endrep
 %assign kk kk+1
 %endrep
 %assign chunk chunk+1
 %endrep
 advance 12,64
 advance 14,16
 addi(6,6,-16)
 iset(0,6,ZR,4)
 branch w8f_tile,0
 shl_i(16,29,2)
 ptr 18,2,16
 ptr 20,3,16
 %assign c 0
 %rep 4
 ldg(52+c,18,4,64*c)
 ldg(48+c,20,4,64*c)
 %assign c c+1
 %endrep
 %assign r 0
 %rep 4
 addi(16,28,16*r)
 iset(0,16,4,1)
 xmad(17,16,5,29)
 shl_i(17,17,2)
 ptr 18,4,17
 %assign c 0
 %rep 4
 ffma(32+4*r+c,32+4*r+c,52+c,48+c)
 stg(32+4*r+c,18,4,64*c),0
 %assign c c+1
 %endrep
 %assign r r+1
 %endrep
 finish

; W8 backward: dX[M,K] = (accum ? dX : 0) + (dY[M,N] * sw[N]) @ W_int8[N,K].
; W_int8[N,K] read coalesced along K without transpose.
; 64x64 output tile, BN=16, 256 threads (4 rows x 4 contiguous K cols).
; N and K multiples of 64; M arbitrary >= 1.
; Args: dY, W, sw, dX, M, N, K, accum.
kernel gemm_w8_bwd_sm61,8,80,9216
 sr(0,TID_X)
 sr(2,CTA_X)
 sr(3,CTA_Y)
 arg(4,4)
 arg(5,5)
 arg(6,6)
 arg(7,7)
 ; dY and sw loader indices
 shr_i(19,0,2)
 mask(20,0,3)
 shl_i(20,20,2)
 isc(21,3,19,6)
 iset(1,21,4,1)
 xmad(22,21,5,20)
 shl_i(22,22,2)
 ptr 12,0,22
 shl_i(22,20,2)
 ptr 16,2,22
 li(23,80)
 xmad(11,19,23,22)
 ; W loader indices: wn = tid>>4 (0..15), wk = (tid&15)<<2 (0..60)
 shr_i(19,0,4)
 mask(20,0,15)
 shl_i(20,20,2)
 isc(21,2,20,6)
 xmad(22,19,6,21)
 ptr 14,1,22
 shl_i(8,19,8)
 shl_i(22,20,2)
 iadd(8,8,22)
 addi(8,8,5120)
 shl_i(18,6,4)
 ; Compute indices: t_row = tid>>4, t_col4 = (tid&15)<<2
 xmad(9,19,23,ZR)
 addi(10,22,5120)
 isc(28,3,19,6)
 isc(29,2,20,6)
 %assign j 0
 %rep 16
 movr(32+j,ZR)
 %assign j j+1
 %endrep
 mark w8b_tile
 movr(20,ZR)
 movr(21,ZR)
 movr(22,ZR)
 movr(23,ZR)
 ldg(20,12,6,0),1
 ldg(24,16,6,0)
 fmul(20,20,24)
 fmul(21,21,25)
 fmul(22,22,26)
 fmul(23,23,27)
 ldg(19,14,4,0)
 s8_to_f(24,19,0)
 s8_to_f(25,19,1)
 s8_to_f(26,19,2)
 s8_to_f(27,19,3)
 sync_cta
 sts(20,11,6,0)
 sts(24,8,6,0)
 sync_cta
 %assign chunk 0
 %rep 4
 %assign j 0
 %rep 4
 emit 0xef4e000000000000|ab(48+4*j,9,1280*j+chunk*16),ctrl(2,1,1,7,0,0)
 emit 0xef4e000000000000|ab(64+4*j,10,(chunk*4+j)*256),ctrl(2,1,2,7,0,0)
 %assign j j+1
 %endrep
 %assign kk 0
 %rep 4
 %assign r 0
 %rep 4
 %assign c 0
 %rep 4
 emit 0x5980000000000000|abc(32+4*r+c,48+4*r+kk,64+4*kk+c,32+4*r+c),ctrl(1,1,7,7,6*(kk=0 && r=0 && c=0),0)
 %assign c c+1
 %endrep
 %assign r r+1
 %endrep
 %assign kk kk+1
 %endrep
 %assign chunk chunk+1
 %endrep
 advance 12,64
 advance 16,64
 adv_reg 14,18
 addi(5,5,-16)
 iset(0,5,ZR,4)
 branch w8b_tile,0
 iset(2,7,ZR,4)
 %assign r 0
 %rep 4
 addi(19,28,16*r)
 iset(0,19,4,6)
 quit,0
 xmad(20,19,6,29)
 shl_i(20,20,2)
 ptr 22,3,20
 movr(24,ZR)
 movr(25,ZR)
 movr(26,ZR)
 movr(27,ZR)
 ldg(24,22,6,0),2
 fadd(32+4*r+0,32+4*r+0,24)
 fadd(32+4*r+1,32+4*r+1,25)
 fadd(32+4*r+2,32+4*r+2,26)
 fadd(32+4*r+3,32+4*r+3,27)
 stg(32+4*r,22,6,0)
 %assign r r+1
 %endrep
 finish

; General zero-atomic FP32 tiled GEMM (16x16 output tile, BK=16, 256 threads).
; Handles arbitrary M, N, K >= 1 (all LoRA rank=16 ops and FP32 head bwd).
; Args: A, B, C, M, N, K, alpha_f32_bits, beta_f32_bits.
; Shared memory: sA[16][17] (0..1087) + sB[16][17] (1088..2175) = 2176 bytes.

; Issue four independent A/B pairs before consuming either scoreboard.
; R24..31 are dead after the shared stores. Retain the scalar K order,
; including the zero-filled tail, and the original 32-register allocation.
%macro fp32_tile_dot 0
 %assign base_k 0
 %rep 4
  %assign j 0
  %rep 4
   emit 0xef4c000000000000|ab(24+j,17,(base_k+j)*4),ctrl(2,1,1,7,0,0)
   emit 0xef4c000000000000|ab(28+j,18,(base_k+j)*68),ctrl(2,1,2,7,0,0)
   %assign j j+1
  %endrep
  %assign j 0
  %rep 4
   emit 0x5980000000000000|abc(19,24+j,28+j,19),ctrl(6,1,7,7,6*(j=0),0)
   %assign j j+1
  %endrep
  %assign base_k base_k+4
 %endrep
%endmacro

; NT: C[M,N] = beta * C[M,N] + alpha * (A[M,K] @ B[N,K]^T)
kernel gemm_fp32_nt_sm61,8,32,2176
 sr(0,TID_X)
 sr(2,CTA_X)
 sr(3,CTA_Y)
 arg(4,3)
 arg(5,4)
 arg(6,5)
 mask(7,0,15)
 shr_i(8,0,4)
 isc(9,3,8,4)
 isc(10,2,7,4)
 isc(11,2,8,4)
 li(12,68)
 shl_i(13,7,2)
 shl_i(14,8,2)
 xmad(15,8,12,13)
 xmad(16,7,12,14)
 addi(16,16,1088)
 xmad(17,8,12,ZR)
 addi(18,13,1088)
 movr(19,ZR)
 movr(20,ZR)
 mark gnt_loop
 iadd(21,20,7)
 iset(0,9,4,1)
 iset(1,21,6,1)
 sel(22,9,ZR,0)
 sel(23,21,ZR,1)
 xmad(24,22,6,23)
 shl_i(24,24,2)
 ptr 24,0,24
 ldg(26,24,4,0)
 sel(26,26,ZR,0)
 sel(26,26,ZR,1)
 iset(2,11,5,1)
 sel(22,11,ZR,2)
 xmad(24,22,6,23)
 shl_i(24,24,2)
 ptr 24,1,24
 ldg(27,24,4,0)
 sel(27,27,ZR,2)
 sel(27,27,ZR,1)
 sync_cta
 sts(26,15,4,0)
 sts(27,16,4,0)
 sync_cta
 fp32_tile_dot
 addi(20,20,16)
 iset(0,20,6,1)
 branch gnt_loop,0
 iset(0,9,4,1)
 quit,8
 iset(1,10,5,1)
 quit,9
 arg(22,6)
 arg(23,7)
 fmul(19,19,22)
 xmad(24,9,5,10)
 shl_i(24,24,2)
 ptr 24,2,24
 iset(2,23,ZR,5)
 movr(26,ZR)
 ldg(26,24,4,0),2
 ffma(19,26,23,19)
 stg(19,24,4,0)
 finish

; NN: C[M,N] = beta * C[M,N] + alpha * (A[M,K] @ B[K,N])
kernel gemm_fp32_nn_sm61,8,32,2176
 sr(0,TID_X)
 sr(2,CTA_X)
 sr(3,CTA_Y)
 arg(4,3)
 arg(5,4)
 arg(6,5)
 mask(7,0,15)
 shr_i(8,0,4)
 isc(9,3,8,4)
 isc(10,2,7,4)
 li(12,68)
 shl_i(13,7,2)
 xmad(15,8,12,13)
 addi(16,15,1088)
 xmad(17,8,12,ZR)
 addi(18,13,1088)
 movr(19,ZR)
 movr(20,ZR)
 mark gnn_loop
 iadd(21,20,7)
 iset(0,9,4,1)
 iset(1,21,6,1)
 sel(22,9,ZR,0)
 sel(23,21,ZR,1)
 xmad(24,22,6,23)
 shl_i(24,24,2)
 ptr 24,0,24
 ldg(26,24,4,0)
 sel(26,26,ZR,0)
 sel(26,26,ZR,1)
 iadd(21,20,8)
 iset(1,21,6,1)
 iset(2,10,5,1)
 sel(22,21,ZR,1)
 sel(23,10,ZR,2)
 xmad(24,22,5,23)
 shl_i(24,24,2)
 ptr 24,1,24
 ldg(27,24,4,0)
 sel(27,27,ZR,1)
 sel(27,27,ZR,2)
 sync_cta
 sts(26,15,4,0)
 sts(27,16,4,0)
 sync_cta
 fp32_tile_dot
 addi(20,20,16)
 iset(0,20,6,1)
 branch gnn_loop,0
 iset(0,9,4,1)
 quit,8
 iset(1,10,5,1)
 quit,9
 arg(22,6)
 arg(23,7)
 fmul(19,19,22)
 xmad(24,9,5,10)
 shl_i(24,24,2)
 ptr 24,2,24
 iset(2,23,ZR,5)
 movr(26,ZR)
 ldg(26,24,4,0),2
 ffma(19,26,23,19)
 stg(19,24,4,0)
 finish

; TN: C[M,N] = beta * C[M,N] + alpha * (A[K,M]^T @ B[K,N])
kernel gemm_fp32_tn_sm61,8,32,2176
 sr(0,TID_X)
 sr(2,CTA_X)
 sr(3,CTA_Y)
 arg(4,3)
 arg(5,4)
 arg(6,5)
 mask(7,0,15)
 shr_i(8,0,4)
 isc(9,3,8,4)
 isc(10,2,7,4)
 isc(11,3,7,4)
 li(12,68)
 shl_i(13,7,2)
 shl_i(14,8,2)
 xmad(15,7,12,14)
 xmad(16,8,12,13)
 addi(16,16,1088)
 xmad(17,8,12,ZR)
 addi(18,13,1088)
 movr(19,ZR)
 movr(20,ZR)
 mark gtn_loop
 iadd(21,20,8)
 iset(1,21,6,1)
 iset(0,11,4,1)
 sel(22,21,ZR,1)
 sel(23,11,ZR,0)
 xmad(24,22,4,23)
 shl_i(24,24,2)
 ptr 24,0,24
 ldg(26,24,4,0)
 sel(26,26,ZR,1)
 sel(26,26,ZR,0)
 iset(2,10,5,1)
 sel(23,10,ZR,2)
 xmad(24,22,5,23)
 shl_i(24,24,2)
 ptr 24,1,24
 ldg(27,24,4,0)
 sel(27,27,ZR,1)
 sel(27,27,ZR,2)
 sync_cta
 sts(26,15,4,0)
 sts(27,16,4,0)
 sync_cta
 fp32_tile_dot
 addi(20,20,16)
 iset(0,20,6,1)
 branch gtn_loop,0
 iset(0,9,4,1)
 quit,8
 iset(1,10,5,1)
 quit,9
 arg(22,6)
 arg(23,7)
 fmul(19,19,22)
 xmad(24,9,5,10)
 shl_i(24,24,2)
 ptr 24,2,24
 iset(2,23,ZR,5)
 movr(26,ZR)
 ldg(26,24,4,0),2
 ffma(19,26,23,19)
 stg(19,24,4,0)
 finish

; FlashAttention-2 forward with base-2 LSE[Sq, H] output (consistent with ex2).
; [sequence, heads, 128]. Grid (ceil(Sq/4), heads), block (32, 4).
; Args: Q, K, V, O, LSE, Sq, Sk, heads.
kernel flash_attn_fwd_lse_sm61,8,48,0
 sr(0,TID_X)
 sr(2,TID_Y)
 sr(3,CTA_X)
 sr(4,CTA_Y)
 arg(5,5)
 arg(6,6)
 arg(7,7)
 isc(2,3,2,2)
 iset(0,2,5,6)
 quit,0
 xmad(3,2,7,4)
 shl_i(42,3,2)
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
 mark flse_loop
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
 adv_reg 12,7
 adv_reg 14,7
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
 branch flse_loop,0
 lg2(40,20)
 fadd(40,19,40)
 ptr 44,4,42
 iset(1,0,ZR,2)
 stg(40,44,4,0),1
 rcp(20,20)
 %assign j 0
 %rep 4
 fmul(24+j,24+j,20)
 %assign j j+1
 %endrep
 stg(24,16,6,0)
 finish

; FlashAttention-2 backward stage 1: D[q, h] = sum_d (dO[q,h,d] * O[q,h,d]).
; Grid (ceil(Sq/4), heads), block (32, 4). Zero atomics, 0 SMEM.
; Args: O, dO, D, Sq, heads.
kernel flash_delta_sm61,5,28,0
 sr(0,TID_X)
 sr(2,TID_Y)
 sr(3,CTA_X)
 sr(4,CTA_Y)
 arg(5,3)
 arg(6,4)
 isc(2,3,2,2)
 iset(0,2,5,6)
 quit,0
 xmad(3,2,6,4)
 shl_i(7,3,2)
 shl_i(8,0,4)
 isc(9,3,8,9)
 ptr 10,0,9
 ptr 12,1,9
 ptr 14,2,7
 ldg(16,10,6,0)
 ldg(20,12,6,0)
 fmul(24,16,20)
 ffma(24,17,21,24)
 ffma(24,18,22,24)
 ffma(24,19,23,24)
 warp_reduce 24,25,0
 iset(1,0,ZR,2)
 stg(24,14,4,0),1
 finish

; FlashAttention-2 backward stage 2: dQ[Sq, H, 128].
; One warp owns one query row (zero atomics, 0 SMEM).
; Grid (ceil(Sq/4), heads), block (32, 4).
; Args: Q, K, V, dO, LSE, D, dQ, Sq, Sk, heads.
kernel flash_dq_sm61,10,52,0
 sr(0,TID_X)
 sr(2,TID_Y)
 sr(3,CTA_X)
 sr(4,CTA_Y)
 arg(5,7)
 arg(6,8)
 arg(7,9)
 isc(2,3,2,2)
 iset(0,2,5,6)
 quit,0
 xmad(3,2,7,4)
 shl_i(8,3,2)
 shl_i(0,0,4)
 isc(9,3,0,9)
 isc(10,4,0,9)
 ptr 12,0,9
 ldg(28,12,6,0)
 ptr 12,3,9
 ldg(40,12,6,0)
 ptr 12,4,8
 ldg(19,12,4,0)
 ptr 12,5,8
 ldg(20,12,4,0)
 ptr 12,1,10
 ptr 14,2,10
 ptr 16,6,9
 shl_i(7,7,9)
 fl(18,0.12751743082459868)
 movr(24,ZR)
 movr(25,ZR)
 movr(26,ZR)
 movr(27,ZR)
 mark fdq_loop
 emit 0xeed6200000000000|ab(32,12,0),ctrl(4,1,1,7,0,0)
 emit 0xeed6200000000000|ab(36,14,0),ctrl(4,1,2,7,0,0)
 addi(6,6,-1)
 iset(0,6,ZR,4)
 emit 0x5c68000000000000|ab(21,28,32),ctrl(6,1,7,7,2,0)
 ffma(21,29,33,21)
 ffma(21,30,34,21)
 ffma(21,31,35,21)
 warp_reduce 21,22,0
 emit 0x5c68000000000000|ab(23,40,36),ctrl(6,1,7,7,4,0)
 ffma(23,41,37,23)
 ffma(23,42,38,23)
 ffma(23,43,39,23)
 warp_reduce 23,22,0
 fmul(21,21,18)
 fsub(21,21,19)
 ex2(21,21)
 fsub(23,23,20)
 fmul(23,23,21)
 ffma(24,32,23,24)
 ffma(25,33,23,25)
 ffma(26,34,23,26)
 ffma(27,35,23,27)
 adv_reg 12,7
 adv_reg 14,7
 branch fdq_loop,0
 fl(18,0.08838834764831845)
 fmul(24,24,18)
 fmul(25,25,18)
 fmul(26,26,18)
 fmul(27,27,18)
 stg(24,16,6,0)
 finish

; FlashAttention-2 backward stage 3: dK[Sk, H, 128] and dV[Sk, H, 128].
; One warp owns one key/value row (zero atomics, 0 SMEM).
; Grid (ceil(Sk/4), heads), block (32, 4).
; Args: Q, K, V, dO, LSE, D, dK, dV, Sq, Sk, heads.
kernel flash_dkv_sm61,11,56,0
 sr(0,TID_X)
 sr(2,TID_Y)
 sr(3,CTA_X)
 sr(4,CTA_Y)
 arg(5,8)
 arg(6,9)
 arg(7,10)
 isc(2,3,2,2)
 iset(0,2,6,6)
 quit,0
 xmad(3,2,7,4)
 shl_i(0,0,4)
 isc(52,3,0,9)
 isc(9,4,0,9)
 shl_i(10,4,2)
 ptr 12,1,52
 ldg(28,12,6,0)
 ptr 12,2,52
 ldg(32,12,6,0)
 ptr 12,0,9
 ptr 14,3,9
 ptr 16,4,10
 ptr 18,5,10
 shl_i(50,7,9)
 shl_i(51,7,2)
 fl(20,0.12751743082459868)
 movr(24,ZR)
 movr(25,ZR)
 movr(26,ZR)
 movr(27,ZR)
 movr(44,ZR)
 movr(45,ZR)
 movr(46,ZR)
 movr(47,ZR)
 mark fdkv_loop
 emit 0xeed6200000000000|ab(36,12,0),ctrl(4,1,1,7,0,0)
 emit 0xeed6200000000000|ab(40,14,0),ctrl(4,1,2,7,0,0)
 ldg(22,16,4,0)
 ldg(23,18,4,0)
 addi(5,5,-1)
 iset(0,5,ZR,4)
 emit 0x5c68000000000000|ab(21,36,28),ctrl(6,1,7,7,2,0)
 ffma(21,37,29,21)
 ffma(21,38,30,21)
 ffma(21,39,31,21)
 warp_reduce 21,48,0
 emit 0x5c68000000000000|ab(49,40,32),ctrl(6,1,7,7,4,0)
 ffma(49,41,33,49)
 ffma(49,42,34,49)
 ffma(49,43,35,49)
 warp_reduce 49,48,0
 fmul(21,21,20)
 fsub(21,21,22)
 ex2(21,21)
 fsub(49,49,23)
 fmul(49,49,21)
 ffma(44,40,21,44)
 ffma(45,41,21,45)
 ffma(46,42,21,46)
 ffma(47,43,21,47)
 ffma(24,36,49,24)
 ffma(25,37,49,25)
 ffma(26,38,49,26)
 ffma(27,39,49,27)
 adv_reg 12,50
 adv_reg 14,50
 adv_reg 16,51
 adv_reg 18,51
 branch fdkv_loop,0
 fl(20,0.08838834764831845)
 fmul(24,24,20)
 fmul(25,25,20)
 fmul(26,26,20)
 fmul(27,27,20)
 ptr 12,6,52
 stg(24,12,6,0)
 ptr 14,7,52
 stg(44,14,6,0)
 finish

; =====================================================================
; Elemental backward kernels, zero-atomic reductions & AdamW
; =====================================================================

; 3D RoPE backward (inverse rotation, safe in-place dY == dX).
; Grid (12, seq), block 64. Args: dY, dX, cos_sin[seq, 64, 2].
kernel rope_3d_bwd_sm61,3,24,0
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
 ffma(18,15,17,18)
 fmul(19,15,16)
 fnma(19,14,17,19)
 stg(18,10,5,0)
 finish

; RMSNorm backward (width=1536, frozen w, safe in-place dX == dY).
; Grid (M, 1), block 256. Args: X, dY, w, dX.
kernel rmsnorm_bwd_sm61,4,44,1024
 sr(0,TID_X)
 sr(2,CTA_X)
 li(3,1536)
 xmad(4,2,3,0)
 shl_i(4,4,2)
 shl_i(5,0,2)
 ptr 6,0,4
 ptr 8,1,4
 ptr 10,2,5
 ptr 16,3,4
 fl(20,0.0006510416666666666)
 fl(21,0.000001)
 movr(12,ZR)
 %assign j 0
 %rep 6
 ldg(24+j,6,4,j*1024)
 ffma(12,24+j,24+j,12)
 %assign j j+1
 %endrep
 block_reduce 0
 ffma(12,12,20,21)
 rsq(36,12)
 movr(12,ZR)
 %assign j 0
 %rep 6
 fmul(24+j,24+j,36)
 ldg(30+j,8,4,j*1024)
 ldg(40,10,4,j*1024)
 fmul(30+j,30+j,40)
 ffma(12,30+j,24+j,12)
 %assign j j+1
 %endrep
 block_reduce 0
 fmul(38,12,20)
 %assign j 0
 %rep 6
 fnma(30+j,24+j,38,30+j)
 fmul(30+j,30+j,36)
 stg(30+j,16,4,j*1024)
 %assign j j+1
 %endrep
 finish

; LayerNorm / adaLN backward + optional residual add (width=1536).
; adaln!=0 uses effective scale (scale + 1.0); has_res!=0 adds dRes.
; Safe in-place for dX == dY and dX == dRes; dRes may be 0 when has_res==0.
; Grid (M, 1), block 256. Args: X, dY, scale, dX, dRes, adaln, has_res.
kernel layernorm_adaln_bwd_sm61,7,44,1024
 sr(0,TID_X)
 sr(2,CTA_X)
 li(3,1536)
 xmad(4,2,3,0)
 shl_i(4,4,2)
 shl_i(5,0,2)
 ptr 6,0,4
 ptr 8,1,4
 ptr 10,2,5
 ptr 16,3,4
 ptr 18,4,4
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
 movr(12,ZR)
 %assign j 0
 %rep 6
 fsub(24+j,24+j,23)
 ffma(12,24+j,24+j,12)
 %assign j j+1
 %endrep
 block_reduce 0
 ffma(12,12,20,21)
 rsq(36,12)
 arg(39,5)
 iset(0,39,ZR,5)
 sel(22,22,ZR,0)
 movr(12,ZR)
 movr(38,ZR)
 %assign j 0
 %rep 6
 fmul(24+j,24+j,36)
 ldg(30+j,8,4,j*1024)
 ldg(40,10,4,j*1024)
 fadd(40,40,22)
 fmul(30+j,30+j,40)
 fadd(12,12,30+j)
 ffma(38,30+j,24+j,38)
 %assign j j+1
 %endrep
 block_reduce 0
 fmul(37,12,20)
 movr(12,38)
 block_reduce 0
 fmul(38,12,20)
 arg(39,6)
 iset(0,39,ZR,5)
 %assign j 0
 %rep 6
 fsub(30+j,30+j,37)
 fnma(30+j,24+j,38,30+j)
 fmul(30+j,30+j,36)
 movr(40,ZR)
 ldg(40,18,4,j*1024),0
 fadd(30+j,30+j,40)
 stg(30+j,16,4,j*1024)
 %assign j j+1
 %endrep
 finish

; Gated residual branch backward: dX[row, col] = dY[row, col] * gate[col].
; Safe in-place dX == dY. Grid (width/256, seq), block 256. Args: dY, gate, dX.
kernel gate_bwd_sm61,3,20,0
 row_offsets
 ptr 8,0,6
 ptr 10,1,7
 ptr 12,2,6
 ldg(14,8,4,0)
 ldg(15,10,4,0)
 fmul(14,14,15)
 stg(14,12,4,0)
 finish

; Tanh-approximate GELU backward matching silu_mul_sm61 (gelu=1).
; Safe in-place dX == dY. Grid (width/256, seq), block 256. Args: X, dY, dX.
kernel gelu_tanh_bwd_sm61,3,24,0
 row_offsets
 ptr 8,0,6
 ptr 10,1,6
 ptr 12,2,6
 ldg(14,8,4,0)
 ldg(15,10,4,0)
 fl(16,1.0)
 fl(17,0.044715)
 fl(18,1.5957691216057308)
 fmul(19,14,14)
 ffma(20,19,17,16)
 fmul(20,20,18)
 fmul(20,20,14)
 fl(21,-1.4426950408889634)
 fmul(20,20,21)
 ex2(20,20)
 fadd(20,20,16)
 rcp(20,20)
 fl(21,0.134145)
 ffma(19,19,21,16)
 fmul(19,19,18)
 fsub(21,16,20)
 fmul(21,21,20)
 fmul(21,21,19)
 ffma(20,14,21,20)
 fmul(20,20,15)
 stg(20,12,4,0)
 finish

; Flow-matching interpolation: x_t[i] = x0[i] + t * (eps[i] - x0[i]).
; Grid (ceil(N/256), 1), block 256. Args: x0, eps, x_t, N, t_bits.
kernel flow_xt_sm61,5,20,0
 sr(0,TID_X)
 sr(2,CTA_X)
 isc(3,2,0,8)
 arg(4,3)
 arg(5,4)
 iset(0,3,4,6)
 quit,0
 shl_i(7,3,2)
 ptr 8,0,7
 ptr 10,1,7
 ptr 12,2,7
 ldg(14,8,4,0)
 ldg(15,10,4,0)
 fsub(15,15,14)
 ffma(14,5,15,14)
 stg(14,12,4,0)
 finish

; Zero-atomic flow-matching MSE loss + d_vel backward.
; err = pred - (eps - x0), d_vel = (2/N)*err, partial_loss[CTA_X] = sum(err^2)/N.
; Reduce partial_loss with grad_norm_final_sm61(..., take_sqrt=0).
; Grid (ceil(N/256), 1), block 256. Args: x0, eps, pred, d_vel, partial_loss, N.
kernel flow_loss_bwd_sm61,6,28,1024
 sr(0,TID_X)
 sr(2,CTA_X)
 isc(3,2,0,8)
 arg(4,5)
 iset(1,3,4,1)
 shl_i(7,3,2)
 i2f(20,4)
 fl(21,1.0)
 quotient 22,21,20,23,24
 fadd(25,22,22)
 ptr 8,0,7
 ptr 10,1,7
 ptr 16,2,7
 ptr 18,3,7
 movr(20,ZR)
 movr(21,ZR)
 movr(23,ZR)
 ldg(20,8,4,0),1
 ldg(21,10,4,0),1
 ldg(23,16,4,0),1
 fsub(21,21,20)
 fsub(23,23,21)
 fmul(24,23,25)
 stg(24,18,4,0),1
 fmul(23,23,23)
 fmul(23,23,22)
 sel(12,23,ZR,1)
 block_reduce 0
 shl_i(7,2,2)
 ptr 8,4,7
 iset(0,0,ZR,2)
 stg(12,8,4,0),0
 finish

; Zero-atomic 2-stage L2 norm stage 1: per-block sum of squares (grid-stride).
; Loop branch uses CTA-uniform base < N (no divergent BRA before warp shfl).
; Grid (G, 1) (e.g. G=256), block 256. Args: src, partials[G], N.
kernel grad_norm_part_sm61,3,24,1024
 sr(0,TID_X)
 sr(2,CTA_X)
 shl_i(16,2,8)
 iadd(3,16,0)
 movc(4,0x14)
 shl_i(4,4,8)
 arg(5,2)
 movr(12,ZR)
 mark gnp_loop
 iset(1,3,5,1)
 shl_i(6,3,2)
 ptr 8,0,6
 movr(10,ZR)
 ldg(10,8,4,0),1
 ffma(12,10,10,12)
 iadd(3,3,4)
 iadd(16,16,4)
 iset(0,16,5,1)
 branch gnp_loop,0
 block_reduce 0
 shl_i(6,2,2)
 ptr 8,1,6
 iset(0,0,ZR,2)
 stg(12,8,4,0),0
 finish

; Zero-atomic reduction stage 2: sum partials[0..count-1], optional sqrt.
; Loop branch uses CTA-uniform base < count (no divergent BRA before warp shfl).
; Used for both grad L2 norm (take_sqrt=1) and flow_loss_bwd (take_sqrt=0).
; Grid (1, 1), block 256. Args: partials, out, count, take_sqrt.
kernel grad_norm_final_sm61,4,28,1024
 sr(0,TID_X)
 movr(3,0)
 movr(16,ZR)
 arg(5,2)
 arg(6,3)
 movr(12,ZR)
 mark gnf_loop
 iset(1,3,5,1)
 shl_i(7,3,2)
 ptr 8,0,7
 movr(10,ZR)
 ldg(10,8,4,0),1
 fadd(12,12,10)
 addi(3,3,256)
 addi(16,16,256)
 iset(0,16,5,1)
 branch gnf_loop,0
 block_reduce 0
 li(23,0x00800000)
 iset(1,12,23,6)
 rsq(22,12)
 sel(22,22,ZR,1)
 fmul(20,12,22)
 fl(24,0.5)
 fmul(24,20,24)
 fl(25,1.5)
 fnma(24,24,22,25)
 fmul(20,20,24)
 iset(1,6,ZR,5)
 sel(12,20,12,1)
 ptr 8,1,ZR
 iset(0,0,ZR,2)
 stg(12,8,4,0),0
 finish

; Decoupled AdamW FP32 master update + optional FP16 mirror (if H != 0).
; Grid-stride safe for N > 16.7M (e.g. 21.87M LoRA params). Grid (G, 1), block 256.
; Args: W, G, M, V, H, N, lr, wd, clip, b1, b2, c1, c2, eps.
kernel adamw_sm61,14,36,0
 sr(0,TID_X)
 sr(2,CTA_X)
 shl_i(35,2,8)
 iadd(0,35,0)
 movc(2,0x14)
 shl_i(2,2,8)
 arg(3,5)
 arg(4,6)
 arg(5,7)
 arg(6,8)
 arg(7,9)
 arg(8,10)
 arg(9,11)
 arg(10,12)
 arg(11,13)
 fl(12,1.0)
 fsub(13,12,8)
 fsub(12,12,7)
 movc(14,0x140+8*4)
 movc(15,0x140+8*4+4)
 lop(14,14,15,1)
 iset(2,14,ZR,5)
 mark adam_loop
 iset(0,0,3,6)
 quit,0
 shl_i(14,0,2)
 ptr 16,0,14
 ptr 18,1,14
 ptr 20,2,14
 ptr 22,3,14
 ldg(24,16,4,0)
 ldg(25,18,4,0)
 ldg(26,20,4,0)
 ldg(27,22,4,0)
 fmul(25,25,6)
 fmul(28,25,12)
 ffma(26,26,7,28)
 fmul(25,25,25)
 fmul(28,25,13)
 ffma(27,27,8,28)
 stg(26,20,4,0)
 stg(27,22,4,0)
 fmul(28,26,9)
 fmul(29,27,10)
 li(31,0x00800000)
 iset(1,29,31,6)
 rsq(32,29)
 sel(32,32,ZR,1)
 fmul(30,29,32)
 fl(31,0.5)
 fmul(31,30,31)
 fl(33,1.5)
 fnma(31,31,32,33)
 fmul(30,30,31)
 fadd(30,30,11)
 quotient 31,28,30,32,33
 ffma(31,24,5,31)
 fnma(24,4,31,24)
 stg(24,16,4,0)
 shl_i(14,0,1)
 ptr 16,4,14
 f2h(34,24)
 stg(34,16,2,0),2
 iadd(0,0,2)
 iadd(35,35,2)
 iset(0,35,3,1)
 branch adam_loop,0
 finish
