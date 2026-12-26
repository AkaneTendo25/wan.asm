; Pascal (sm_61) 3D Wan2.1_VAE / TAEHV kernels (pure direct SASS, zero PTX).
; Included from asm/gpu/sm61_kernels.asm inside %ifndef GP104_VEC_ONLY.
; Kernels: gemm_fp16_sm61, vae_latent_sm61, vae_gather_sm61, vae_post_sm61,
;          vae_norm_sm61, vae_softmax_sm61, vae_rgb_sm61.

; ---------------------------------------------------------------------------
; 1. gemm_fp16_sm61: 64x64x16 FP16->FP32->FP16 GEMM (NT layout=1, NN layout=0).
; Grid: (ceil(N/64), ceil(M/64), 1), Block: (256, 1, 1).
; Slots: [0]=*A(f16), [1]=*B(f16), [2]=*C(f16), [3]=M, [4]=N, [5]=K,
;        [6]=layout (1=NT, 0=NN), [7]=flags (bit0=bias, bit4=residual),
;        [8]=*bias(f32), [9]=*gate(unused), [10]=*residual(f16).
; Requires K%4==0 and N%4==0 (all WAN_VAE dims are multiples of 8); M arbitrary.
; ---------------------------------------------------------------------------
kernel gemm_fp16_sm61,11,80,10240
 sr(0,TID_X)
 sr(2,CTA_X)
 sr(3,CTA_Y)
 arg(4,3)                  ; R4 = M
 arg(5,4)                  ; R5 = N
 arg(6,5)                  ; R6 = K
 arg(7,6)                  ; R7 = layout (1=NT, 0=NN)
 ; P4 = (layout == 1)
 uset(4,7,ZR,5)            ; P4 = (layout != 0) -> NT
 ; A loader: a_row = tid>>2 (0..63), a_k4 = (tid&3)<<2 (0,4,8,12)
 shr_i(8,0,2)              ; R8 = a_row
 mask(10,0,3)
 shl_i(10,10,2)            ; R10 = a_k4
 isc(9,3,8,6)              ; R9 = gm_a = cta_y*64 + a_row
 uset(1,9,4,1)             ; P1 = (gm_a < M)
 mad32 20,9,6,10,21,22     ; R20 = gm_a*K + a_k4
 shl_i(20,20,1)            ; byte offset (f16)
 ptr 12,0,20               ; R12..13 = A_ptr
 li(23,80)                 ; 20 f32 stride = 80 bytes/row
 shl_i(21,10,2)            ; a_k4 * 4 bytes
 xmad(11,8,23,21)          ; R11 = As_wr = a_row*80 + a_k4*4
 ; B loader setup: depends on P4 (NT vs NN)
 shr_i(31,0,4)             ; R31 = t_row = tid>>4 (also bn_k for NN)
 branch gfp16_b_nn,12      ; !P4 -> NN
 ; NT: B[N,K], b_row = a_row (R8), b_k4 = a_k4 (R10)
 isc(9,2,8,6)              ; R9 = gn_b = cta_x*64 + b_row
 uset(3,9,5,1)             ; P3 = (gn_b < N)
 mad32 20,9,6,10,21,22     ; R20 = gn_b*K + b_k4
 shl_i(20,20,1)
 ptr 14,1,20               ; R14..15 = B_ptr
 movr(18,ZR)
 movr(19,ZR)
 branch gfp16_b_done,7
 mark gfp16_b_nn
 ; NN: B[K,N], bn_k = tid>>4 (R31, 0..15), bn_n4 = (tid&15)<<2 (0,4..60)
 mask(20,0,15)
 shl_i(20,20,2)            ; R20 = bn_n4
 isc(9,2,20,6)             ; R9 = gn_b = cta_x*64 + bn_n4
 uset(3,9,5,1)             ; P3 = (gn_b < N)
 mad32 21,31,5,9,22,24     ; R21 = bn_k*N + gn_b
 shl_i(21,21,1)
 ptr 14,1,21               ; R14..15 = B_ptr
 shl_i(22,31,2)            ; bn_k * 4 bytes
 xmad(18,20,23,22)         ; R18 = Bs_wr_nn = bn_n4*80 + bn_k*4
 shl_i(19,5,5)             ; R19 = B_step_nn = 16*N*2 bytes
 mark gfp16_b_done
 ; Compute indices: t_row = tid>>4 (R31), t_col = tid&15
 mask(20,0,15)
 xmad(8,31,23,ZR)          ; R8 = As_rd = t_row*80
 xmad(9,20,23,ZR)          ; R9 = Bs_rd = t_col*80
 isc(28,3,31,6)            ; R28 = c_row0 = cta_y*64 + t_row
 isc(29,2,20,6)            ; R29 = c_col0 = cta_x*64 + t_col
 %assign j 0
 %rep 16
 movr(32+j,ZR)
 %assign j j+1
 %endrep
 movr(30,ZR)               ; R30 = k_base = 0
 mark gfp16_kloop
 ; Load 4 FP16 of A -> unpack 4 FP32 in R20..23
 iadd(1,30,10)             ; R1 = k_base + a_k4
 sel(1,1,6,1)              ; if !P1 (gm_a>=M), R1 = K
 uset(2,1,6,1)             ; P2 = (gm_a < M) && (k_base + a_k4 < K)
 movr(16,ZR)
 movr(17,ZR)
 ldg(16,12,5,0),2          ; @P2 LDG.E.64 (4 f16)
 h2f(20,16)
 h2f_hi(21,16)
 h2f(22,17)
 h2f_hi(23,17)
 ; Load 4 FP16 of B -> unpack 4 FP32 in R24..27
 branch gfp16_ld_nn,12     ; !P4 -> NN
 ; NT load
 iadd(1,30,10)             ; k_base + b_k4
 sel(1,1,6,3)              ; if !P3 (gn_b>=N), R1 = K
 uset(2,1,6,1)
 movr(16,ZR)
 movr(17,ZR)
 ldg(16,14,5,0),2
 h2f(24,16)
 h2f_hi(25,16)
 h2f(26,17)
 h2f_hi(27,17)
 sync_cta
 sts(20,11,6,0)
 sts(24,11,6,5120)
 sync_cta
 advance 14,32
 branch gfp16_ld_done,7
 mark gfp16_ld_nn
 ; NN load
 iadd(1,30,31)             ; k_base + bn_k
 sel(1,1,6,3)              ; if !P3 (gn_b>=N), R1 = K
 uset(2,1,6,1)
 movr(16,ZR)
 movr(17,ZR)
 ldg(16,14,5,0),2
 h2f(24,16)
 h2f_hi(25,16)
 h2f(26,17)
 h2f_hi(27,17)
 sync_cta
 sts(20,11,6,0)
 sts(24,18,4,5120)
 sts(25,18,4,5200)
 sts(26,18,4,5280)
 sts(27,18,4,5360)
 sync_cta
 adv_reg 14,19
 mark gfp16_ld_done
 ; 4 chunks of 4x4 outer products (64 FFMAs)
 %assign chunk 0
 %rep 4
 %assign j 0
 %rep 4
 emit 0xef4e000000000000|ab(48+4*j,8,1280*j+chunk*16),ctrl(2,1,1,7,0,0)
 emit 0xef4e000000000000|ab(64+4*j,9,5120+1280*j+chunk*16),ctrl(2,1,2,7,0,0)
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
 advance 12,32
 addi(30,30,16)
 uset(0,30,6,1)            ; k_base < K?
 branch gfp16_kloop,0
 ; Epilogue: bias (flags bit 0), residual skip (flags bit 4), store FP16 C
 arg(7,7)                  ; R7 = flags
 mask(8,7,1)
 uset(1,8,ZR,5)            ; P1 = has_bias
 mask(9,7,16)
 uset(2,9,ZR,5)            ; P2 = has_skip
 ; Preload bias[c_col0 + 16*c] into R52..55 (0.0 if !P1 or out of bounds)
 movr(52,ZR)
 movr(53,ZR)
 movr(54,ZR)
 movr(55,ZR)
 branch gfp16_no_bias,9    ; !P1 -> skip bias loads
 %assign c 0
 %rep 4
 addi(10,29,16*c)
 uset(0,10,5,1)            ; gn < N?
 shl_i(11,10,2)
 ptr 12,8,11
 ldg(52+c,12,4,0),0
 %assign c c+1
 %endrep
 mark gfp16_no_bias
 ; Store 4x4 elements with exact M/N bounds checks
 %assign r 0
 %rep 4
 addi(10,28,16*r)          ; R10 = gm = c_row0 + 16*r
 uset(3,10,4,1)            ; P3 = (gm < M)
 branch gfp16_row_done_%[r],11 ; !P3 -> next r
 %assign c 0
 %rep 4
 addi(11,29,16*c)          ; R11 = gn = c_col0 + 16*c
 uset(0,11,5,1)            ; P0 = (gn < N)
 branch gfp16_col_done_%[r]_%[c],8 ; !P0 -> next c
 mad32 16,10,5,11,18,19    ; gm*N + gn
 shl_i(16,16,1)            ; byte offset (f16)
 fadd(32+4*r+c,32+4*r+c,52+c)
 branch gfp16_no_skip_%[r]_%[c],10 ; !P2 -> no residual
 ptr 20,10,16
 ldg(22,20,2,0)
 h2f(22,22)
 fadd(32+4*r+c,32+4*r+c,22)
 mark gfp16_no_skip_%[r]_%[c]
 f2h(22,32+4*r+c)
 ptr 20,2,16
 stg(22,20,2,0)
 mark gfp16_col_done_%[r]_%[c]
 %assign c c+1
 %endrep
 mark gfp16_row_done_%[r]
 %assign r r+1
 %endrep
 finish

; ---------------------------------------------------------------------------
; 2. vae_latent_sm61: CTHW f32 -> THWC f16 with affine denorm or 3*tanh(x/3).
; Grid: (ceil(chunk_pixels/16), 1, 1), Block: (256, 1, 1).
; Slots: [0]=*CTHW(f32), [1]=*THWC(f16), [2]=*mean(f32 or 0), [3]=*std(f32),
;        [4]=total_pixels, [5]=chunk_pixels, [6]=first_pixel.
; ---------------------------------------------------------------------------
; Full 32-bit linear thread index (handles grid.x >= 65536, i.e. i >= 2^24).
%macro linear_index_32 0
 sr(0,TID_X)
 sr(2,CTA_X)
 movc(3,8)
 mad32 0,2,3,0,4,5
%endmacro

kernel vae_latent_sm61,7,24,0
 linear_index_32           ; R0 = i = cta_x*blockDim.x + tid_x
 shr_i(2,0,4)              ; R2 = p = i >> 4
 mask(3,0,15)              ; R3 = c = i & 15
 arg(4,5)                  ; R4 = chunk_pixels
 uset(0,2,4,6)             ; p >= n?
 quit,0
 arg(5,6)                  ; R5 = first_pixel
 arg(6,4)                  ; R6 = total_pixels
 iadd(2,2,5)               ; p + first_pixel
 mad32 7,3,6,2,8,9         ; idx = c * total_pixels + p + first_pixel
 shl_i(7,7,2)
 ptr 10,0,7
 ldg(12,10,4,0)            ; R12 = f
 ; Check mean == 0 (64-bit)
 movc(14,0x140+8*2)
 movc(15,0x140+8*2+4)
 lop(14,14,15,1)           ; lo | hi
 uset(0,14,ZR,2)           ; mean == 0?
 branch vl_clamp,0
 shl_i(14,3,2)             ; c * 4
 ptr 10,2,14
 ldg(13,10,4,0)            ; mean[c]
 ptr 10,3,14
 ldg(15,10,4,0)            ; std[c]
 ffma(12,12,15,13)         ; f = f*std + mean
 branch vl_out,7
 mark vl_clamp
 ; 3 * tanh(f/3) = 3 * (1 - 2 / (exp2(2*log2(e)*z) + 1)), z = clamp(f/3, -20, 20)
 fl(13,0.3333333432674408) ; 1/3
 fmul(12,12,13)
 fl(14,-20.0)
 fl(15,20.0)
 fmax(12,12,14)
 fmin(12,12,15)
 fl(13,2.885390043258667)  ; 2 * log2(e)
 fmul(12,12,13)
 ex2(12,12)                ; exp(2z)
 fl(14,1.0)
 fadd(12,12,14)            ; exp(2z) + 1
 fl(15,2.0)
 quotient 13,15,12,16,17   ; 2 / (exp(2z) + 1)
 fsub(12,14,13)            ; 1 - 2/(exp(2z)+1) = tanh(z)
 fl(15,3.0)
 fmul(12,12,15)
 mark vl_out
 f2h(12,12)
 shl_i(7,0,1)
 ptr 10,1,7
 stg(12,10,2,0)
 finish

; Helper for vae_gather_sm61 FAST 3x3 tap:
; Load 128-bit from [addr_reg] if pred_gpr != 0 else 0, store at [R12..13], R12..13 += R14..15.
%macro vg61_tap 2
 %if %2 == ZR
  ldg(40,%1,6,0)
 %else
  movr(40,ZR)
  movr(41,ZR)
  movr(42,ZR)
  movr(43,ZR)
  uset(0,%2,ZR,5)
  ldg(40,%1,6,0),0
 %endif
 stg(40,12,6,0)
 add64 12,12,14
%endmacro

; ---------------------------------------------------------------------------
; 3. vae_gather_sm61: 16-byte sector im2col / pair / nearest-upsample gather.
; Grid: (ceil(m * c / 256), 1, 1), Block: (256, 1, 1).
; Slots: [0]=*src, [1]=*dst, [2]=m(tile_pixels), [3]=base, [4]=h, [5]=w,
;        [6]=c(C/8), [7]=taps, [8]=up.
; ---------------------------------------------------------------------------
kernel vae_gather_sm61,9,64,0
 linear_index_32           ; R0 = i
 arg(3,2)                  ; R3 = m
 arg(4,3)                  ; R4 = base
 arg(5,4)                  ; R5 = h
 arg(6,5)                  ; R6 = w
 arg(7,6)                  ; R7 = c
 arg(8,7)                  ; R8 = taps
 arg(9,8)                  ; R9 = up
 udivmod_u32 10,11,0,7,20,21 ; R10 = p = i/c, R11 = col = i%c
 uset(0,10,3,6)            ; p >= m?
 quit,0
 ; dst_ptr R12..13 = dst + (p*taps*c + col) * 16
 mad32 20,10,8,ZR,22,23
 mad32 20,20,7,11,22,23
 shl_i(20,20,4)
 ptr 12,1,20
 ; step R14..15 = c * 16 (64-bit)
 shl_i(14,7,4)
 movr(15,ZR)
 ; taps == 2: [current, previous] pair
 li(20,2)
 uset(0,8,20,5)            ; taps != 2?
 branch vg_spatial,0
 mad32 20,10,7,11,22,23
 shl_i(20,20,4)
 ptr 20,0,20               ; R20..21 = &src[p, col]
 mad32 18,5,6,ZR,22,23     ; R18 = hw = h * w
 uset(1,10,18,6)           ; P1 = (p >= hw)
 ldg(40,20,6,0)
 mad32 24,18,7,ZR,22,23
 shl_i(24,24,4)
 movr(25,ZR)
 sub64 20,20,24
 movr(44,ZR)
 movr(45,ZR)
 movr(46,ZR)
 movr(47,ZR)
 ldg(44,20,6,0),1
 stg(40,12,6,0)
 add64 12,12,14
 stg(44,12,6,0)
 quit
 mark vg_spatial
 iadd(10,10,4)             ; p += base
 udivmod_u32 21,19,10,6,22,23 ; R21 = p/w, R19 = x = p%w
 udivmod_u32 24,20,21,5,22,23 ; R24 = z = (p/w)/h, R20 = y = (p/w)%h
 movr(21,24)               ; R21 = z
 ; up == 2: x=2x+1, y=2y+1, h*=2, w*=2
 li(22,2)
 uset(0,9,22,2)
 branch vg_not_up2,8
 shl_i(19,19,1)
 addi(19,19,1)
 shl_i(20,20,1)
 addi(20,20,1)
 shl_i(5,5,1)
 shl_i(6,6,1)
 mark vg_not_up2
 ; up == 3: z = 2z + 1
 li(22,3)
 uset(0,9,22,2)
 branch vg_not_up3,8
 shl_i(21,21,1)
 addi(21,21,1)
 mark vg_not_up3
 ; if up > 1: up = 0
 li(22,1)
 uset(0,9,22,4)
 movr(9,ZR),alu,0
 ; if up == 1: h >>= 1, w >>= 1
 uset(0,9,22,2)
 branch vg_not_up1_dim,8
 shr_i(5,5,1)
 shr_i(6,6,1)
 mark vg_not_up1_dim
 mad32 18,5,6,ZR,22,23     ; R18 = hw = h * w
 ; taps == 1: nearest frame copy
 li(22,1)
 uset(0,8,22,5)            ; taps != 1?
 branch vg_conv,0
 shr_i(22,19,1)            ; dx = x >> 1
 shr_i(23,20,1)            ; dy = y >> 1
 mad32 24,23,6,22,25,26    ; dy*w + dx
 mad32 24,21,18,24,25,26   ; z*hw + dy*w + dx
 mad32 24,24,7,11,25,26    ; *c + col
 shl_i(24,24,4)
 ptr 26,0,24
 ldg(40,26,6,0)
 stg(40,12,6,0)
 quit
 mark vg_conv
 li(22,18)
 uset(0,8,22,2)
 branch vg_general,0
 li(22,3)
 uset(0,8,22,2)
 branch vg_general,0
 ; FAST 3x3 path (taps == 9 or 27)
 movr(22,19)               ; dx = x
 movr(23,20)               ; dy = y
 li(24,1)
 uset(0,9,24,2)            ; up == 1?
 branch vg_no_sh_dxy,8
 shr_i(22,22,1)
 shr_i(23,23,1)
 mark vg_no_sh_dxy
 mad32 24,23,6,22,25,26    ; dy*w + dx
 mad32 24,21,18,24,25,26   ; z*hw + dy*w + dx
 mad32 24,24,7,11,25,26    ; *c + col
 shl_i(24,24,4)
 ptr 22,0,24               ; R22..23 = center
 mad32 24,6,7,ZR,25,26
 shl_i(24,24,4)
 movr(25,ZR)               ; R24..25 = row = w*c*16
 mad32 26,18,7,ZR,28,29
 shl_i(26,26,4)
 movr(27,ZR)               ; R26..27 = frame = hw*c*16
 ; west=R28..29, east=R30..31, north=R32..33, south=R34..35
 movr(28,14)
 movr(29,15)
 movr(30,14)
 movr(31,15)
 movr(32,24)
 movr(33,25)
 movr(34,24)
 movr(35,25)
 uset(0,9,ZR,2)            ; up == 0?
 branch vg_bounds,0
 mask(46,19,1)
 uset(0,46,ZR,2)           ; (x&1)==0 -> east=0, else west=0
 movr(30,ZR),alu,0
 movr(31,ZR),alu,0
 movr(28,ZR),alu,8
 movr(29,ZR),alu,8
 mask(46,20,1)
 uset(0,46,ZR,2)           ; (y&1)==0 -> south=0, else north=0
 movr(34,ZR),alu,0
 movr(35,ZR),alu,0
 movr(32,ZR),alu,8
 movr(33,ZR),alu,8
 shl_i(6,6,1)              ; w <<= 1
 shl_i(5,5,1)              ; h <<= 1
 mark vg_bounds
 ; R48=left, R49=right, R50=top, R51=bottom (0 or 1)
 li(46,1)
 uset(0,19,ZR,5)
 sel(48,46,ZR,0)           ; left = (x != 0)
 addi(19,19,1)
 uset(0,19,6,1)
 sel(49,46,ZR,0)           ; right = (x+1 < w)
 uset(0,20,ZR,5)
 sel(50,46,ZR,0)           ; top = (y != 0)
 addi(20,20,1)
 uset(0,20,5,1)
 sel(51,46,ZR,0)           ; bottom = (y+1 < h)
 lop(52,48,50,0)           ; inside0 = left & top
 lop(53,49,50,0)           ; inside2 = right & top
 lop(54,48,51,0)           ; inside6 = left & bottom
 lop(55,49,51,0)           ; inside8 = right & bottom
 mark vg_fast
 sub64 36,22,32            ; R36..37 = prev = center - north
 add64 38,22,34            ; R38..39 = next = center + south
 ; Row -1
 sub64 44,36,28
 vg61_tap 44,52
 vg61_tap 36,50
 add64 44,36,30
 vg61_tap 44,53
 ; Row 0
 sub64 44,22,28
 vg61_tap 44,48
 vg61_tap 22,ZR
 add64 44,22,30
 vg61_tap 44,49
 ; Row +1
 sub64 44,38,28
 vg61_tap 44,54
 vg61_tap 38,51
 add64 44,38,30
 vg61_tap 44,55
 add64 22,22,26            ; center += frame
 addi(8,8,-9)
 uset(0,8,ZR,5)
 branch vg_fast,0
 quit
 mark vg_general
 li(46,1)
 li(22,18)
 uset(0,8,22,2)
 sel(22,46,ZR,0)           ; R22 = pair
 li(23,3)
 uset(0,8,23,2)
 sel(23,46,ZR,0)           ; R23 = point
 movr(24,ZR)               ; R24 = k = 0
 li(32,3)                  ; R32 = 3
 mark vg_gen_loop
 movr(25,24)
 uset(0,22,ZR,5)           ; pair != 0?
 branch vg_gen_nosh,8
 shr_i(25,25,1)            ; j = k >> 1
 mark vg_gen_nosh
 udivmod_u32 47,26,25,32,44,45 ; R26 = dx = j%3, R47 = j/3
 movr(25,47)
 udivmod_u32 28,27,25,32,44,45 ; R27 = dy = j%3, R28 = dt = j/3
 iadd(26,26,19)
 addi(26,26,-1)            ; dx = dx + x - 1
 iadd(27,27,20)
 addi(27,27,-1)            ; dy = dy + y - 1
 li(46,1)
 uset(0,9,46,2)            ; up == 1?
 branch vg_gen_noup,8
 shr_i(26,26,1)
 shr_i(27,27,1)
 mark vg_gen_noup
 uset(0,23,ZR,5)           ; point != 0?
 movr(26,19),alu,0
 movr(27,20),alu,0
 movr(28,24),alu,0
 iadd(28,28,21)            ; dt += z
 uset(0,22,ZR,5)           ; pair != 0?
 branch vg_gen_nopair,8
 mask(29,24,1)
 isub(28,21,29)            ; dt = z - (k & 1)
 mark vg_gen_nopair
 ; valid = (dx < w) && (dy < h) && ((int)dt >= 0)  (all 3 unsigned checks: dt < 0x80000000!)
 li(46,1)
 uset(0,26,6,1)
 sel(33,46,ZR,0)
 uset(0,27,5,1)
 sel(34,46,ZR,0)
 iset(0,28,ZR,6)           ; signed dt >= 0
 sel(35,46,ZR,0)
 lop(33,33,34,0)
 lop(33,33,35,0)
 uset(1,33,ZR,5)           ; P1 = valid
 mad32 29,27,6,26,44,45    ; dy*w + dx
 mad32 29,28,18,29,44,45   ; dt*hw + dy*w + dx
 mad32 29,29,7,11,44,45    ; *c + col
 shl_i(29,29,4)
 ptr 30,0,29
 movr(40,ZR)
 movr(41,ZR)
 movr(42,ZR)
 movr(43,ZR)
 ldg(40,30,6,0),1
 stg(40,12,6,0)
 add64 12,12,14
 addi(24,24,1)
 uset(0,24,8,1)
 branch vg_gen_loop,0
 finish

; ---------------------------------------------------------------------------
; 4. vae_post_sm61: mode 0=ReLU f16, mode 1=temporal split, mode 2=QKV split.
; Grid: (ceil(n * (mode+1) * (c/8) / 256), 1, 1), Block: (256, 1, 1).
; Slots: [0]=*src, [1]=*dst, [2]=n(pixels), [3]=c(C), [4]=mode, [5]=hw.
; ---------------------------------------------------------------------------
kernel vae_post_sm61,6,32,0
 linear_index_32           ; R0 = i
 arg(3,2)                  ; R3 = n
 arg(4,3)                  ; R4 = c
 arg(5,4)                  ; R5 = mode
 arg(6,5)                  ; R6 = hw
 addi(7,5,1)               ; R7 = r = mode + 1
 mad32 3,3,7,ZR,10,11      ; n *= r
 shr_i(4,4,3)              ; c >>= 3 (16-byte sectors)
 udivmod_u32 8,9,0,4,10,11 ; R8 = p = i/c, R9 = j = i%c
 uset(0,8,3,6)             ; p >= n?
 quit,0
 shl_i(10,0,4)
 ptr 12,0,10
 ldg(16,12,6,0)            ; R16..19 = 8 fp16
 uset(0,5,ZR,5)            ; mode != 0?
 branch vp_split,0
 ; mode 0: ReLU on 8 fp16 in R16..19
 %assign w 0
 %rep 4
 h2f(20,16+w)
 h2f_hi(21,16+w)
 fmax(20,20,ZR)
 fmax(21,21,ZR)
 f2h(20,20)
 f2h(21,21)
 shl_i(21,21,16)
 lop(16+w,20,21,1)
 %assign w w+1
 %endrep
 branch vp_done,7
 mark vp_split
 udivmod_u32 22,10,8,7,12,13 ; R22 = p/r, R10 = d = p%r
 udivmod_u32 11,8,22,6,12,13 ; R11 = t = (p/r)/hw, R8 = p_rem = (p/r)%hw
 mad32 11,11,7,10,12,13    ; t = t*r + d
 mad32 8,11,6,8,12,13      ; p = t*hw + p_rem
 mad32 0,8,4,9,12,13       ; i = p*c + j
 mark vp_done
 shl_i(10,0,4)
 ptr 12,1,10
 stg(16,12,6,0)
 finish

; ---------------------------------------------------------------------------
; 5. vae_norm_sm61: Channel RMSNorm (1 warp/pixel, 8 warps/CTA) + optional SiLU.
; Grid: (ceil(n / 8), 1, 1), Block: (256, 1, 1).
; Slots: [0]=*src(f16), [1]=*dst(f16), [2]=*gamma(f32), [3]=n, [4]=c, [5]=silu.
; ---------------------------------------------------------------------------
kernel vae_norm_sm61,6,32,0
 sr(0,TID_X)
 sr(1,CTA_X)
 shr_i(2,0,5)              ; warp = tid >> 5
 isc(3,1,2,3)              ; row = cta_x*8 + warp
 arg(4,3)                  ; R4 = n
 uset(0,3,4,6)             ; row >= n?
 quit,0
 arg(5,4)                  ; R5 = c
 arg(6,5)                  ; R6 = silu
 mad32 7,3,5,ZR,8,9        ; row * c
 shl_i(7,7,1)              ; byte offset (f16)
 ptr 8,0,7                 ; R8..9 = src_row
 ptr 10,1,7                ; R10..11 = dst_row
 mask(12,0,31)             ; R12 = lane
 addi(13,5,31)
 mask(13,13,-32)           ; R13 = c_pad (uniform across warp)
 movr(14,ZR)               ; R14 = sum = 0.0f
 movr(15,12)               ; R15 = j = lane
 mark vn_sum
 uset(0,15,13,6)
 branch vn_red,0
 uset(1,15,5,1)            ; P1 = (j < c)
 shl_i(16,15,1)
 movr(18,8)
 movr(19,9)
 adv_reg 18,16
 movr(20,ZR)
 ldg(20,18,2,0),1
 h2f(20,20)
 ffma(14,20,20,14),alu,1
 addi(15,15,32)
 branch vn_sum,7
 mark vn_red
 warp_reduce 14,16,0
 i2f(17,5)                 ; (f32)c
 quotient 21,14,17,22,23   ; sum / c
 li(17,0x17800000)         ; 2^-48 (~3.55e-15, exact match for vae_conv3d.ptx)
 fmax(14,21,17)
 rsq(14,14)                ; R14 = inv_rms
 uset(3,6,ZR,5)            ; P3 = (silu != 0)
 movr(15,12)               ; l = lane
 mark vn_write
 uset(0,15,5,6)
 quit,0
 shl_i(16,15,1)
 movr(18,8)
 movr(19,9)
 adv_reg 18,16
 ldg(20,18,2,0)
 h2f(20,20)
 shl_i(17,15,2)
 ptr 22,2,17
 ldg(21,22,4,0)            ; gamma[l]
 fmul(20,20,14)
 fmul(20,20,21)
 branch vn_nosilu,11       ; !P3 -> skip SiLU
 li(21,0xbfb8aa3b)         ; -log2(e)
 fmul(21,20,21)
 ex2(21,21)
 fl(22,1.0)
 fadd(21,21,22)
 quotient 23,20,21,24,25
 movr(20,23)
 mark vn_nosilu
 f2h(20,20)
 movr(18,10)
 movr(19,11)
 adv_reg 18,16
 stg(20,18,2,0)
 addi(15,15,32)
 branch vn_write,7
 finish

; ---------------------------------------------------------------------------
; 6. vae_softmax_sm61: In-place scaled softmax (1 warp/query, 8 warps/CTA).
; Grid: (ceil(n / 8), 1, 1), Block: (256, 1, 1).
; Slots: [0]=*scores(f16), [1]=n(pixels), [2]=s(padded_pixels), [3]=c(C).
; ---------------------------------------------------------------------------
kernel vae_softmax_sm61,4,28,0
 sr(0,TID_X)
 sr(1,CTA_X)
 shr_i(2,0,5)              ; warp
 isc(3,1,2,3)              ; row = cta_x*8 + warp
 arg(4,1)                  ; R4 = n
 uset(0,3,4,6)             ; row >= n?
 quit,0
 arg(5,2)                  ; R5 = s (padded)
 arg(6,3)                  ; R6 = c
 mad32 7,3,5,ZR,8,9        ; row * s
 shl_i(7,7,1)              ; byte offset
 ptr 8,0,7                 ; R8..9 = scores_row
 mask(10,0,31)             ; R10 = lane
 addi(11,4,31)
 mask(11,11,-32)           ; R11 = n_pad (uniform)
 i2f(12,6)
 rsq(12,12)
 li(13,0x3fb8aa3b)         ; log2(e)
 fmul(12,12,13)            ; R12 = u = log2(e) / sqrt(c)
 ; Pass 1: max
 li(13,0xff800000)         ; R13 = m = -inf
 movr(14,10)               ; j = lane
 mark vs_max
 uset(0,14,11,6)
 branch vs_mred,0
 uset(1,14,4,1)            ; P1 = (j < n)
 shl_i(15,14,1)
 movr(16,8)
 movr(17,9)
 adv_reg 16,15
 movr(18,ZR)
 ldg(18,16,2,0),1
 h2f(18,18)
 fmax(13,13,18),alu,1
 addi(14,14,32)
 branch vs_max,7
 mark vs_mred
 warp_reduce 13,15,1
 ; Pass 2: sum exp
 movr(19,ZR)               ; R19 = sum = 0.0f
 movr(14,10)
 mark vs_sum
 uset(0,14,11,6)
 branch vs_sred,0
 uset(1,14,4,1)
 shl_i(15,14,1)
 movr(16,8)
 movr(17,9)
 adv_reg 16,15
 movr(18,ZR)
 ldg(18,16,2,0),1
 h2f(18,18)
 fsub(18,18,13)
 fmul(18,18,12)
 ex2(18,18)
 fadd(19,19,18),alu,1
 addi(14,14,32)
 branch vs_sum,7
 mark vs_sred
 warp_reduce 19,15,0
 fl(20,1.0)
 quotient 21,20,19,22,23   ; R21 = 1 / sum
 movr(19,21)
 ; Pass 3: write 0..s-1
 movr(14,10)               ; l = lane
 mark vs_write
 uset(0,14,5,6)
 quit,0
 shl_i(15,14,1)
 movr(16,8)
 movr(17,9)
 adv_reg 16,15
 ldg(18,16,2,0)
 h2f(18,18)
 fsub(18,18,13)
 fmul(18,18,12)
 ex2(18,18)
 fmul(18,18,19)
 uset(1,14,4,6)            ; l >= n?
 movr(18,ZR),alu,1
 f2h(18,18)
 stg(18,16,2,0)
 addi(14,14,32)
 branch vs_write,7
 finish

; ---------------------------------------------------------------------------
; 7. vae_rgb_sm61: 3-channel RGB head (1 warp/pixel, 8 warps/CTA).
; Grid: (ceil(n / 8), 1, 1), Block: (256, 1, 1).
; Slots: [0]=*tile(f16), [1]=*weight(f16), [2]=*out(f32 planar), [3]=n,
;        [4]=hw, [5]=k, [6]=base, [7]=*bias(f32), [8]=wan.
; ---------------------------------------------------------------------------
kernel vae_rgb_sm61,9,48,0
 sr(0,TID_X)
 sr(1,CTA_X)
 shr_i(2,0,5)              ; warp
 isc(3,1,2,3)              ; R3 = i = cta_x*8 + warp
 arg(4,3)                  ; R4 = n
 uset(0,3,4,6)
 quit,0
 arg(5,4)                  ; R5 = hw
 arg(6,5)                  ; R6 = k
 arg(7,6)                  ; R7 = base
 arg(8,8)                  ; R8 = wan
 mask(9,0,31)              ; R9 = lane
 movr(10,ZR)               ; R10 = r
 movr(11,ZR)               ; R11 = g
 movr(12,ZR)               ; R12 = b
 li(30,1)
 uset(0,8,30,3)            ; wan <= 1?
 branch vrgb_packed,0
 ; Wan C=96 implicit 3x3x3 RGB head (wan = output width W)
 udivmod_u32 36,31,3,5,32,33 ; R31 = idx = i % hw
 udivmod_u32 36,34,31,8,32,33 ; R34 = col = idx % wan
 li(13,0x1ff)
 li(30,0x1b6)
 uset(0,34,ZR,2)           ; col == 0
 sel(13,30,13,0)
 addi(34,34,1)
 uset(0,34,8,2)            ; col + 1 == wan
 branch vrgb_no_r,8
 mask(13,13,0xdb)
 mark vrgb_no_r
 uset(0,31,8,1)            ; idx < wan
 branch vrgb_no_t,8
 mask(13,13,0x1f8)
 mark vrgb_no_t
 iadd(31,31,8)
 uset(0,31,5,6)            ; idx + wan >= hw
 branch vrgb_no_b,8
 mask(13,13,0x3f)
 mark vrgb_no_b
 ; Replicate 9-bit mask across 3 temporal planes -> 27-bit mask
 shl_i(30,13,9)
 lop(30,30,13,1)
 shl_i(13,13,18)
 lop(13,13,30,1)
 ; a = arg[0] + sext((i - wan - 1) * 192) + lane*2
 isub(30,3,8)
 addi(30,30,-1)
 li(31,192)
 mad32 30,30,31,ZR,32,33
 sar_i(32,30,31)
 ptr64 18,0,30,32          ; R18..19 = arg[0] + sext((i-wan-1)*192)
 shl_i(30,9,1)             ; lane * 2
 adv_reg 18,30
 ptr 20,1,30               ; R20..21 = weight + lane*2
 ; gap = sext((wan - 3) * 192) in R22..23
 addi(30,8,-3)
 mad32 22,30,31,ZR,32,33
 sar_i(23,22,31)
 ; plane = sext((hw - wan * 3) * 192) in R24..25
 li(34,3)
 mad32 30,8,34,ZR,32,33
 isub(30,5,30)
 mad32 24,30,31,ZR,32,33
 sar_i(25,24,31)
 li(14,3)                  ; step = 3
 mark vrgb_plane
 li(15,3)                  ; row = 3
 mark vrgb_row
 li(16,3)                  ; col = 3
 mark vrgb_tap
 mask(30,13,1)
 uset(1,30,ZR,5)           ; P1 = tap valid
 %assign ch 0
 %rep 3
 movr(26,ZR)
 ldg(26,18,2,64*ch),1
 h2f(26,26)
 ldg(27,20,2,64*ch)
 h2f(27,27)
 ffma(10,26,27,10)
 ldg(28,20,2,5184+64*ch)
 h2f(28,28)
 ffma(11,26,28,11)
 ldg(29,20,2,10368+64*ch)
 h2f(29,29)
 ffma(12,26,29,12)
 %assign ch ch+1
 %endrep
 shr_i(13,13,1)
 advance 18,192
 advance 20,192
 addi(16,16,-1)
 uset(0,16,ZR,5)
 branch vrgb_tap,0
 add64 18,18,22            ; a += gap
 addi(15,15,-1)
 uset(0,15,ZR,5)
 branch vrgb_row,0
 add64 18,18,24            ; a += plane
 addi(14,14,-1)
 uset(0,14,ZR,5)
 branch vrgb_plane,0
 branch vrgb_reduce,7
 mark vrgb_packed
 mad32 30,3,6,ZR,32,33     ; i * k
 shl_i(30,30,1)
 ptr 18,0,30               ; R18..19 = tile + i*k*2
 shl_i(22,6,1)
 movr(23,ZR)               ; R22..23 = k*2
 addi(14,6,31)
 mask(14,14,-32)           ; R14 = k_pad
 movr(15,9)                ; R15 = j = lane
 mark vrgb_psum
 uset(0,15,14,6)
 branch vrgb_reduce,0
 uset(1,15,6,1)            ; P1 = (j < k)
 shl_i(30,15,1)
 movr(24,18)
 movr(25,19)
 adv_reg 24,30
 movr(26,ZR)
 ldg(26,24,2,0),1
 h2f(26,26)
 ptr 24,1,30               ; &w[0, j]
 movr(27,ZR)
 ldg(27,24,2,0),1
 h2f(27,27)
 ffma(10,26,27,10),alu,1
 add64 24,24,22            ; &w[1, j]
 movr(27,ZR)
 ldg(27,24,2,0),1
 h2f(27,27)
 ffma(11,26,27,11),alu,1
 add64 24,24,22            ; &w[2, j]
 movr(27,ZR)
 ldg(27,24,2,0),1
 h2f(27,27)
 ffma(12,26,27,12),alu,1
 addi(15,15,32)
 branch vrgb_psum,7
 mark vrgb_reduce
 warp_reduce 10,30,0
 warp_reduce 11,30,0
 warp_reduce 12,30,0
 uset(0,9,ZR,5)            ; lane != 0?
 quit,0
 ptr 18,7,ZR               ; R18..19 = *bias
 ldg(26,18,4,0)
 fadd(10,10,26)
 ldg(26,18,4,4)
 fadd(11,11,26)
 ldg(26,18,4,8)
 fadd(12,12,26)
 iadd(3,3,7)               ; i += base
 udivmod_u32 30,31,3,5,32,33 ; R30 = t = i / hw
 uset(0,8,ZR,2)            ; wan == 0?
 branch vrgb_out,0
 fl(26,0.5)
 ffma(10,10,26,26)
 ffma(11,11,26,26)
 ffma(12,12,26,26)
 mark vrgb_out
 ; out_idx = i + 2*t*hw = 3*t*hw + pix
 mad32 3,30,5,3,32,33
 mad32 3,30,5,3,32,33
 shl_i(3,3,2)
 ptr 18,2,3                ; R18..19 = &out[3*t*hw + pix]
 fl(26,1.0)
 fmax(10,10,ZR)
 fmin(10,10,26)
 fmax(11,11,ZR)
 fmin(11,11,26)
 fmax(12,12,ZR)
 fmin(12,12,26)
 stg(10,18,4,0)
 shl_i(22,5,2)             ; hw * 4
 movr(23,ZR)
 add64 18,18,22
 stg(11,18,4,0)
 add64 18,18,22
 stg(12,18,4,0)
 finish
