; MXFP4 IR. As in the FP16 generator, slots 241..254 are variables,
; so use aliases for literal high registers across pointer expansions.
section .rodata
quant_load_reduce_ir:
 db shr_ir(5,2,3),ANDI,6,2,7,MADI,5,1,32,5,CMPU,0,5,3,6,quit_ir(0)
 db SHL,7,5,5,MADI,7,6,4,7
 db MAD,16,0,4,ZR,HI,17,0,4,ZR
 db CC,16,0,16,7,ZR,ADDX,17,ZR,17,ZR,0
 db CC,16,0,16,16,ZR,ADDX,17,17,17,ZR,0
 db LDCU64,6,ZR,112,ADD64,16,16,6
 db ADDI,9,7,4,ZR,CMPU,0,9,4,3,ANDI,9,16,7,CMPUI,1,9,0,2,PAND,0,0,1,BRA,1,8
 db LD64,10,16,4,0
 db HALF,12,10,2,ZR,HALF,13,10,3,ZR,HALF,14,11,2,ZR,HALF,15,11,3,ZR,BRA,2,PT
 db MARK,1
 repeat_ir 4,D,12,1,A,0,1,B,0,2
 db ADDI,9,7,A,ZR,CMPU,0,9,4,1,MOV,10,ZR
 db raw(LD16,SLOW,P0),10,16,4,B,wait_nop(1),RESET_SB,HALF,D,10,2,ZR,END_IR
 db MARK,2,ABSF,18,12,ZR,1
 db ABSF,19,13,ZR,1,FMAX,18,18,19
 db ABSF,19,14,ZR,1,FMAX,18,18,19
 db ABSF,19,15,ZR,1,FMAX,18,18,19
 %assign lane_xor 4
 %rep 3
  db SHFL,19,18,lane_xor,31,3,FMAX,18,18,19
  %assign lane_xor lane_xor/2
 %endrep
 db END_IR

quant_scale_mul_ir:
 db MAD,7,0,3,5,ptr_ir(16,2,7,0),CMPUI,0,6,0,2,raw(ST8,STORE,P0),16,9,0
 imm32_ir 254
 db MOVI,10,IMM,SUBMAD,10,10,1,9,SHL,10,10,23
 db FMUL,12,12,10,FMUL,13,13,10,FMUL,14,14,10,FMUL,15,15,10,END_IR

gen_quant_act_mxfp4:
 db ldcu_ur4_ir,S2R,0,SR_CTAID_X,S2R,1,SR_CTAID_Y,S2R,2,SR_TID_X
 db arg_lo_ir(4,3),ADDI,3,4,63,ZR,shr_ir(3,3,6),SHL,3,3,1
 invoke_ir quant_load_reduce_ir
 imm32_ir -2
 db shr_ir(9,18,23),CMPUI,0,9,0,5,ADDI,10,9,IMM,ZR,SELI,9,10,127,0
 invoke_ir quant_scale_mul_ir
 db PACK4,11,13,12,PACK4,19,15,14,SHL,19,19,8,ORR,11,11,19
 db MADI,18,7,8,6,wait_nop(1),RESET_SB,ptr_ir(16,1,18,1)
 db ST16,16,11,0,DRAIN,quit_ir(PT),END_IR

gen_quant_act_mxfp8:
 db ldcu_ur4_ir,S2R,0,SR_CTAID_X,S2R,1,SR_CTAID_Y,S2R,2,SR_TID_X
 db arg_lo_ir(4,3),ADDI,3,4,31,ZR,shr_ir(3,3,5)
 invoke_ir quant_load_reduce_ir
 imm32_ir 0x3b124924
 db FMULI,19,18,IMM
 imm32_ir 0x7fffff
 db ADDI,9,19,IMM,ZR,shr_ir(9,9,23),CMPUI,0,18,0,5,SELI,9,9,127,0
 invoke_ir quant_scale_mul_ir
 db PACK8,11,13,12,PACK8,19,15,14,SHL,19,19,16,ORR,11,11,19
 db MADI,18,7,8,6,wait_nop(1),RESET_SB,ptr_ir(16,1,18,2)
 db ST32,16,11,0,DRAIN,quit_ir(PT),END_IR

%define tmp8 185
%define mbase 186
%define nbase 187
%define maskreg 188
%define stage_rd 189
%define stage_wr 190
%define mx_sync raw(SYNC,ALU,PT)
gen_gemm_mxfp4_nt:
 invoke_ir tile_origin_ir
 set_ir mbase,248
 set_ir nbase,249
 set_ir maskreg,244
 db SHL,mbase,6,7,SHL,nbase,11,7,SHL,215,11,16,ORR,215,215,6
 db ADDI,213,22,63,ZR,shr_ir(213,213,6),SHL,22,213,5,SHL,19,213,1,MOV,211,22
 set_ir C,0
 invoke_ir mx_prologue_ir
 ; Each stage consumes two K64 fragments while filling the next free slot.
 %assign stage 0
 %rep 3
  set_ir stage_rd,16*stage
  set_ir stage_wr,8*((stage+2) % 3)
  invoke_ir mx_step
  %assign stage stage+1
 %endrep
 invoke_ir mx_epilogue_ir
 db END_IR

gen_gemm_mxfp8_nt:
 invoke_ir tile_origin_ir
 set_ir tmp8,160
 set_ir mbase,248
 set_ir nbase,249
 set_ir maskreg,244
 db SHL,mbase,6,7,SHL,nbase,11,7,SHL,215,11,16,ORR,215,215,6
 db ADDI,213,22,31,ZR,shr_ir(213,213,5),SHL,22,213,5,MOV,19,213,MOV,211,22
 set_ir C,1
 invoke_ir mx_prologue_ir
 ; Each stage consumes two K32 FP8 fragments while filling the next free slot.
 %assign stage 0
 %rep 3
  set_ir stage_rd,16*stage
  set_ir stage_wr,8*((stage+2) % 3)
  set_ir Y,190+2*stage
  set_ir Z,191+2*stage
  invoke_ir mx8_step
  %assign stage stage+1
 %endrep
 invoke_ir mx_epilogue_ir
 db END_IR

mx_prologue_ir:
 db shr_ir(26,16,3),ANDI,26,26,3,XORR,26,26,16,SHL,210,26,4
 db ANDI,24,16,3,SHL,24,24,4,SUBMAD,212,22,1,24,MOVI,214,0
 %assign mat 0
 %rep 2
  %if mat
   db ANDI,30,17,7,shr_ir(31,17,1),ANDI,31,31,8,ADD3,30,30,31,ZR
   db shr_ir(31,17,3),ANDI,31,31,1,ANDI,32,18,1
  %else
   db ANDI,30,17,15,shr_ir(31,17,4),shr_ir(32,18,1)
  %endif
  db MADI,30,32,64,30,shr_ir(32,30,1),ANDI,32,32,3,XORR,32,32,31
  db MADI,32,30,4,32,SHL,32,32,4,MOV,208+mat,32,shr_ir(23,16,2)
  db ADD3,23,23,mbase+mat,ZR,MAD,25,23,22,24,ptr_ir(192+8*mat,mat,25,0)
  %assign row 0
  %rep 4
   %if row
    db WIDE,192+8*mat+2*row,22,32*row,192+8*mat,ADDI,23,23,32,ZR
   %endif
   db CMPU,P2,23,20+mat,1,ORI,27,214,1<<(4*mat+row),SEL,214,27,214,P2
   %assign row row+1
  %endrep
  %assign mat mat+1
 %endrep
 imm32_ir -1
 db shr_ir(23,17,2),ANDI,24,17,1,SHL,24,24,3,shr_ir(25,18,1)
 db MADI,25,25,64,mbase,ADD3,25,25,23,24,ADDI,26,20,IMM,ZR
 repeat_ir 4,D,216,2,A,0,16
 db ADDI,27,25,A,ZR,MINUR,27,27,26,MAD,28,27,19,ZR,ptr_ir(D,11,28,0),END_IR
 db ANDI,25,18,1,MADI,25,25,64,nbase,ADD3,25,25,23,ZR,ADDI,26,21,IMM,ZR
 repeat_ir 8,D,224,2,A,0,8
 db ADDI,27,25,A,ZR,MINUR,27,27,26,MAD,28,27,19,ZR,ptr_ir(D,12,28,0),END_IR
 db IF_EQ,C,1,20,ORR,27,19,216,ORR,27,27,224,ANDI,27,27,1,SHL,27,27,8,ORR,214,214,27
 db ANDI,27,17,2,CMPUI,0,27,0,2,ANDI,27,17,3,CMPUI,1,27,0,2
 repeat_ir 6,D,240,2
 db fast_ir(CLEAR),D,END_IR
 repeat_ir 2,stage_wr,0,8
 invoke_ir mx_copy
 db END_IR
 repeat_ir 64,D,0,2
 db fast_ir(CLEAR),D,END_IR,MARK,1,END_IR

mx_epilogue_ir:
 db BRA,1,PT,MARK,2,raw(DEPBAR,DEPCTL,PT),0,2,RESET_SB
 set_ir mbase,250
 set_ir nbase,251
 imm32_ir 0xffff
 db ANDI,mbase,215,IMM,SHL,mbase,mbase,7,shr_ir(nbase,215,16),SHL,nbase,nbase,7
 db S2R,128,SR_TID_X,shr_ir(129,128,6),MADI,130,129,64,mbase
 db ANDI,129,128,32,MADI,131,129,2,nbase,ANDI,132,128,31
 db shr_ir(133,132,2),ANDI,134,132,3,ADD3,130,130,133,ZR,MADI,131,134,2,131
 db arg_lo_ir(136,4),arg_lo_ir(137,7),LDCU,8,ZR,115,DRAIN
 db ANDI,138,136,1,raw(CMPUI,PRED,PT),0,138,0,5,BRA,3,0
 db raw(CMPUI,PRED,PT),0,137,0,5,BRA,7,0
 db ANDI,138,128,32,MADI,138,138,2,nbase,ADDI,138,138,64,ZR
 db raw(CMPU,PRED,PT),0,138,136,4,BRA,7,0
 invoke_ir gemm_output_ir

 ; Odd N: stash one stripe per warp and use scalar predicated stores.
 db MARK,3,mx_sync,shr_ir(140,128,5),SHL,141,140,12,shr_ir(142,128,6)
 db MADI,142,142,64,mbase,ANDI,143,128,32,MADI,143,143,2,nbase
 imm32_ir 256
 db MADI,146,133,IMM,141,MADI,146,134,8,146
 repeat_ir 4,H,0,32,J,0,16,G,40,8,EF,41,8,L1,42,8,L2,43,8,180,44,8,181,45,8,182,46,8,183,47,8
 repeat_ir 8,D,H,4,A,0,1,B,64,1
 db PLUS,C,D,2,raw(STS64,store_ir(1),PT),146,D,A,raw(STS64,store_ir(1),PT),146,C,B,END_IR
 db wait_nop(2),mx_sync,MOV,150,132,MOVI,151,32,MARK,G
 db shr_ir(152,150,6),ANDI,153,150,63,ADDI,154,152,J,142,ADD3,155,153,143,ZR
 db CMPUR,0,154,8,1,CMPU,1,155,136,1,PAND,0,0,1,SHL,156,150,2,ADD3,156,156,141,ZR,LDS,160,156
 db ANDI,157,137,1,CMPUI,2,157,0,2,BRA,EF,P2,ptr_ir(162,8,155,2)
 invoke_ir mx_scalar_load
 db FADD,160,160,164,MARK,EF,ANDI,157,137,2,CMPUI,2,157,0,2,BRA,L1,P2
 db FMUL,164,160,160,FMUL,164,164,160
 imm32_ir 0x3d372713
 db FMAI,164,164,IMM,160
 imm32_ir 0x3f4c422a
 db FMULI,164,164,IMM
 imm32_ir 0xc038aa3b
 db FMULI,164,164,IMM
 invoke_ir mx_sigmoid
 db MARK,L1,ANDI,157,137,4,CMPUI,2,157,0,2,BRA,L2,P2
 imm32_ir 0xbfb8aa3b
 db FMULI,164,160,IMM
 invoke_ir mx_sigmoid
 db MARK,L2,ANDI,157,137,8,CMPUI,2,157,0,2,BRA,180,P2,ptr_ir(162,9,155,2)
 invoke_ir mx_scalar_load
 db FMUL,160,160,164,MARK,180,MAD,158,154,136,155
 db ANDI,157,137,24,CMPUI,2,157,0,2,BRA,181,P2,ptr_ir(162,10,158,1)
 db MOV,164,ZR,raw(LD16,read_ir(1),P0),164,162,4,0,wait_nop(2),HALF,164,164,2,ZR,FADD,160,160,164
 db MARK,181,ANDI,157,137,32,CMPUI,2,157,0,5,BRA,182,P2
 db PACK,164,ZR,160,ptr_ir(162,2,158,1),raw(ST16,store_ir(1),P0),162,164,0,wait_nop(2),BRA,183,PT
 db MARK,182,ptr_ir(162,2,158,2),raw(ST32,store_ir(1),P0),162,160,0,wait_nop(2)
 imm32_ir -1
 db MARK,183,ADDI,150,150,32,ZR,ADDI,151,151,IMM,ZR,CMPUI,2,151,0,5,BRA,G,P2
 db mx_sync,END_IR,quit_ir(PT),END_IR
mx_scalar_load:
 db MOV,164,ZR,raw(LD32,read_ir(1),P0),164,162,4,0,wait_nop(2),END_IR
mx_sigmoid:
 imm32_ir 0x3f800000
 db EX2,164,164,FADDI,164,164,IMM,RCP,164,164,FMUL,160,160,164,END_IR

mx_copy:
 db fast_ir(CMPSI),6,211,0,4,raw(CMPSI,PRED,PT),2,212,0,4,SEL,maskreg,214,ZR,2
 %assign mat 0
 %rep 2
  %assign i 0
  %rep 4
   set_ir D,240+i
   %if i=3
    db raw(ANDI,STALL4,PT),D,maskreg,1<<(4*mat+i)
   %else
    db fast_ir(ANDI),D,maskreg,1<<(4*mat+i)
   %endif
   %assign i i+1
  %endrep
  repeat_ir 3,D,240,1,A,2,1
  db fast_ir(CMPUI),A,D,0,5,END_IR
  db PLUS,D,240,3,raw(CMPUI,PRED,PT),5,D,0,5
  db PLUS,G,stage_wr,4*mat
  repeat_ir 4,D,192+8*mat,2,A,G,1,B,2,1
  db raw(LDGSTS,COPYCTL,P6),210,D,A,B,END_IR
  repeat_ir 4,D,192+8*mat,2,A,2,1,B,wait_ir(2),0
  db raw(ICC,B,PT),D,A,D,64,ZR
  set_ir B,FAST
  db END_IR
  repeat_ir 4,D,193+8*mat,2,A,2,1
  db fast_ir(ADDX),D,ZR,D,ZR,A,END_IR
  %assign mat mat+1
 %endrep
 imm32_ir -64
 db LDGBAR,RESET_SB,fast_ir(ADDI),211,211,IMM,ZR,ADDI,212,212,IMM,ZR,END_IR

mx_step:
 db raw(DEPBAR,DEPCTL,PT),1,2,mx_sync
 %assign half 0
 %rep 2
  repeat_ir 2,G,128+32*half,16,H,208,1,J,stage_rd,8,EF,read_ir(2+2*half),1
  repeat_ir 4,D,G,4,A,J,1
  db raw(LDSM4,EF,PT),D,H,A,0,END_IR,END_IR
  %if !half
   invoke_ir mx_copy
   db wait_nop(12),fast_ir(XORI),208,208,32,XORI,209,209,32
   set_ir C,0
   invoke_ir mx_scales
  %endif
  %assign half half+1
 %endrep
 set_ir H,128
 set_ir J,144
 set_ir G,wait_ir(2)
 invoke_ir mx_mma
 set_ir C,2
 invoke_ir mx_scales
 set_ir H,160
 set_ir J,176
 set_ir G,WAIT50
 invoke_ir mx_mma
 db END_IR
mx_scales:
 repeat_ir 12,D,240,1,A,216,2,B,0,1,EF,0,0
 db IF_EQ,B,4,4,PLUS,EF,0,1,raw(LD16,read_ir(1),EF),D,A,4,C,END_IR,END_IR
mx_mma:
 repeat_ir 4,EF,0,32,V,H,4,W,240,1
 ; The high nibble of the B-scale field selects PT (bits 60..63).
 set_ir X,0x7f4
 repeat_ir 8,D,EF,4,A,J,2,X,X,1
 db raw(OMMA,G,PT),D,V,A,W,X
 set_ir G,FAST
 db END_IR
 db IF_EQ,H,160,16,IF_EQ,EF,0,12,fast_ir(XORI),208,208,32,fast_ir(XORI),209,209,32
 db END_IR
 db IF_EQ,H,160,.advance_end-($+4)
 repeat_ir 3,G,216,8
 repeat_ir 4,D,G,2,A,2,1
 db quick_ir(ICC),D,A,D,4,ZR,END_IR,PLUS,B,G,1
 repeat_ir 4,D,B,2,A,2,1
 db fast_ir(ADDX),D,ZR,D,ZR,A,END_IR,END_IR
.advance_end:
 imm32_ir -1
 db ADDI,213,213,IMM,ZR,raw(CMPSI,PRED,PT),6,213,0,3,BRA,2,P6,END_IR

mx8_step:
 db raw(DEPBAR,DEPCTL,PT),1,2,mx_sync
 %assign half 0
 %rep 2
  repeat_ir 2,G,128+32*half,16,H,208,1,J,stage_rd,8,EF,read_ir(2+2*half),1
  repeat_ir 4,D,G,4,A,J,1
  db raw(LDSM4,EF,PT),D,H,A,0,END_IR,END_IR
  %if !half
   invoke_ir mx_copy
   invoke_ir mx8_scales
   db wait_nop(12),fast_ir(XORI),208,208,32,XORI,209,209,32
  %endif
  %assign half half+1
 %endrep
 set_ir H,128
 set_ir J,144
 set_ir G,wait_ir(2)
 invoke_ir mx8_mma
 repeat_ir 12,D,240,1
 db raw(SHR,FAST,PT),D,D,8,ZR,END_IR
 set_ir H,160
 set_ir J,176
 set_ir G,wait_ir(48)
 invoke_ir mx8_mma
 db END_IR
mx8_scales:
 imm32_ir 256
 db ANDI,tmp8,214,IMM,raw(CMPUI,PRED,PT),2,tmp8,0,5,BRA,Y,2
 repeat_ir 12,D,240,1,A,216,2,B,0,1,EF,0,0
 db IF_EQ,B,4,4,PLUS,EF,0,1,raw(LD16,read_ir(1),EF),D,A,4,0,END_IR
 db BRA,Z,PT,MARK,Y
 repeat_ir 12,D,240,1,A,216,2,B,0,1,EF,0,0
 db IF_EQ,B,4,4,PLUS,EF,0,1,raw(LD8,read_ir(1),EF),D,A,4,0,END_IR
 db raw(CMPSI,PRED,PT),2,213,1,3,BRA,Z,2
 db wait_nop(2),RESET_SB
 repeat_ir 12,D,240,1,A,216,2,B,0,1,EF,0,0
 db IF_EQ,B,4,4,PLUS,EF,0,1,MOV,tmp8,ZR,raw(LD8,read_ir(1),EF),tmp8,A,4,1
 db wait_nop(2),RESET_SB,SHL,tmp8,tmp8,8,ORR,D,D,tmp8,END_IR
 db MARK,Z,END_IR
mx8_mma:
 repeat_ir 4,EF,0,32,V,H,4,W,240,1
 set_ir X,0x7f4
 repeat_ir 8,D,EF,4,A,J,2,X,X,1
 db raw(QMMA,G,PT),D,V,A,W,X
 set_ir G,FAST
 db END_IR
 db IF_EQ,H,160,16,IF_EQ,EF,0,12,fast_ir(XORI),208,208,32,fast_ir(XORI),209,209,32
 db END_IR
 db IF_EQ,H,160,.advance8_end-($+4)
 repeat_ir 3,G,216,8
 repeat_ir 4,D,G,2,A,2,1
 db quick_ir(ICC),D,A,D,2,ZR,END_IR,PLUS,B,G,1
 repeat_ir 4,D,B,2,A,2,1
 db fast_ir(ADDX),D,ZR,D,ZR,A,END_IR,END_IR
.advance8_end:
 imm32_ir -1
 db ADDI,213,213,IMM,ZR,raw(CMPSI,PRED,PT),6,213,0,3,BRA,2,P6,END_IR
