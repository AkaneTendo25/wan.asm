; GEMM generator program for the x86 compile120 engine. Repeat parameters
; are evaluated at JIT time. D/A/B/C and 246..249 are local induction
; operands, 250..254 are scratch across pointer expansion.
section .rodata
%define shr_ir(d,a,n) SHR,d,a,n,ZR
%define nop_ir(s) raw(NOP120,s,PT)
%define wait_nop(m) nop_ir(wait_ir(m))
%define V 250
%define W 251
%define X 252
%define Y 253
%define Z 254
%define H2 177
%define L1 178
%define L2 179
%define EF 246
%define G 247
%define H 248
%define J 249
%macro set_ir 2
 db SET_IR,%1
 dd %2
%endmacro
%macro operand 0
 ; Both operands use the same generator, with distinct lane permutations.
 %define side 180
 %define addr 181
 %define bounds 182
 %define frag 183
 %define dim 184
 %define origin 185
 %define stride 186
 %define upper 187
 %define offset_reg 188
 %define transpose 189
 %define ready 190
 repeat_ir 2,side,0,1,addr,192,8,bounds,231,4,frag,208,8,dim,20,1,origin,228,1,stride,226,1,upper,239,1,offset_reg,224,1,transpose,1,2,ready,2,2
 db IF_EQ,side,1,%%a-($+4)
 db ANDI,30,17,7,shr_ir(31,17,1),ANDI,31,31,8,ADD3,30,30,31,ZR
 db shr_ir(31,17,3),ANDI,31,31,1,ANDI,32,18,1
%%a:
 db IF_EQ,side,0,%%common-($+4)
 db ANDI,30,17,15,shr_ir(31,17,4),shr_ir(32,18,1)
%%common:
 db MADI,30,32,64,30,shr_ir(32,30,1),ANDI,32,32,3,XORR,32,32,31
 db MADI,32,30,4,32,SHL,32,32,4,BRA,transpose,side
 db shr_ir(23,16,2),ADD3,23,23,origin,ZR,ANDI,24,16,3,SHL,24,24,3
 db MAD,25,23,22,24,ptr_ir(addr,side,25,1),MOVI,stride,64,MOVI,upper,0
 db shr_ir(26,16,3),ANDI,26,26,3,XORR,26,26,16,SHL,offset_reg,26,4,XORI,33,32,32
 %assign trans 0
 %rep 2
  %if trans
   db BRA,ready,PT,MARK,transpose
   db ANDI,23,16,15,MADI,23,23,8,origin,shr_ir(24,16,4),MAD,25,24,dim,23
   db ptr_ir(addr,side,25,1),SHL,stride,dim,6,shr_ir(upper,dim,26)
   db XORR,26,16,24,SHL,offset_reg,26,4,CMPU,P2,23,dim,1
   db ANDI,33,30,7,shr_ir(34,30,3),SHL,35,31,7,MADI,35,33,16,35
   db XORR,35,35,34,XORR,35,35,33,SHL,35,35,4
   imm32_ir 4096
  %endif
  db PLUS,J,frag,4
  repeat_ir 4,D,addr,2,A,bounds,1,B,frag,1,C,J,1,EF,0,1,G,0,32,H,0,64
  %if trans
   db IF_EQ,EF,255,10,WIDE16,D,dim,EF,addr,ADDI,24,24,8,ZR
  %else
   db IF_EQ,EF,255,10,WIDE,D,22,H,addr,ADDI,23,23,32,ZR
  %endif
  %if !trans
   db CMPU,P2,23,dim,1
  %endif
  db SUBMAD,27,22,1,24,SEL,A,27,ZR,P2
  %if trans
   db XORI,B,35,G,ADDI,C,B,IMM,ZR
  %else
   db OFFSET_K,B,32,EF,ZR,OFFSET_K,C,33,EF,ZR
  %endif
  db END_IR
  %assign trans 1
 %endrep
 db MARK,ready,END_IR
%endmacro

tile_origin_ir:
 db ldcu_ur4_ir,S2R,0,SR_CTAID_Y,S2R,12,SR_CTAID_X,S2R,16,SR_TID_X
 db LDC4,2,ZR,220,LDC4,3,ZR,221,arg_lo_ir(20,3),arg_lo_ir(21,4),arg_lo_ir(22,5)
 db ANDI,4,0,7,SUBMAD,5,0,1,4,MAD,6,4,2,12,SUBMAD,7,3,1,5,MINU,7,7,8
 db ANDI,17,16,31,shr_ir(18,16,5),I2F,8,7,RCP,8,8
 imm32_ir 0xffffffe
 db ADDI,8,8,IMM,ZR,F2I,11,8,SUBMAD,9,ZR,1,7,MAD,9,9,11,ZR,MOVI,10,0
 db HI,11,11,9,10,HI,11,11,6,ZR,SUBMAD,9,ZR,1,11,MAD,6,7,9,6
 repeat_ir 2
 db raw(CMPU,PRED,PT),0,6,7,6,raw(SUBMAD,ALU,0),6,6,1,7,raw(ADDI,ALU,0),11,11,1,ZR,END_IR
 db ADD3,6,6,5,ZR,END_IR
gen_gemm_fp16:
 invoke_ir tile_origin_ir
 db SHL,228,6,7,SHL,229,11,7
 db arg_lo_ir(23,6),CMPUI,0,23,2,2,CMPUI,1,23,1,5,MOV,230,22
 operand
 %assign stage 0
 %rep 2
  set_ir J,8*stage
  invoke_ir general_copy
  %assign stage stage+1
 %endrep
 repeat_ir 64,D,0,2
 db fast_ir(CLEAR),D,END_IR,MARK,5
 %assign stage 0
 %rep 3
  db raw(DEPBAR,DEPCTL,PT),1,2,raw(SYNC,ALU,PT)
  set_ir H,stage*2
  invoke_ir load_first
  set_ir J,8*((stage+2) % 3)
  invoke_ir general_copy
  invoke_ir load_second
  invoke_ir stripes
  db BRA,6,P6
  %assign stage stage+1
 %endrep
 db BRA,5,PT,MARK,6,raw(DEPBAR,DEPCTL,PT),0,2,RESET_SB
 db S2R,128,SR_TID_X,shr_ir(129,128,6),MADI,130,129,64,228
 db ANDI,129,128,32,MADI,131,129,2,229,ANDI,132,128,31
 db shr_ir(133,132,2),ANDI,134,132,3,ADD3,130,130,133,ZR,MADI,131,134,2,131
 db arg_lo_ir(136,4),arg_lo_ir(137,7),LDCU,8,ZR,115,DRAIN
 db raw(CMPUI,PRED,PT),0,137,0,5,BRA,7,0,ADDI,138,131,56,ZR
 db raw(CMPU,PRED,PT),0,138,136,6,BRA,7,0
 invoke_ir gemm_output_ir
 db END_IR

; Both GEMMs use identical plain and fused paths, including label IDs 7..35.
gemm_output_ir:
 repeat_ir 4,H,0,32
 repeat_ir 2,J,H,2
 db raw(CMPUR,PRED,PT),0,130,8,6,quick_ir(MAD),135,130,136,131,quit_ir(0)
 invoke_ir pack_row
 db ptr_ir(138,2,135,1),fast_ir(ADDI),130,130,8,ZR
 repeat_ir 8,D,J,4,A,0,16
 db raw(ST32,store_ir(1),PT),138,D,A,END_IR,wait_nop(2),END_IR,END_IR,quit_ir(PT)

 db MARK,7,raw(CMPU,PRED,PT),0,131,136,6,quit_ir(0)
 repeat_ir 8,D,144,1,A,0,8
 db fast_ir(ADDI),D,131,A,ZR,END_IR
 %assign flag 1
 %assign target 8
 %rep 4
  db ANDI,139,137,flag,raw(CMPUI,PRED,PT),0,139,0,2,BRA,target,0
  %if flag=1 || flag=8
   db ptr_ir(140,8+(flag=8),131,2)
   invoke_ir broadcast
   repeat_ir 4,H,0,32
   repeat_ir 8,J,H,4,G,152,2
   repeat_ir 2,EF,J,2
   repeat_ir 2,D,EF,1,A,G,1
   %if flag=1
    db fast_ir(FADD),D,D,A
   %else
    db fast_ir(FMUL),D,D,A
   %endif
   db END_IR,END_IR,END_IR,END_IR
  %else
   repeat_ir 8,H,0,16
   %if flag=2
    repeat_ir 16,D,152,1,A,H,1
    db fast_ir(FMUL),D,A,A,END_IR
    repeat_ir 16,D,152,1,A,H,1
    db fast_ir(FMUL),D,D,A,END_IR
    imm32_ir 0x3d372713
    repeat_ir 16,D,152,1,A,H,1
    db fast_ir(FMAI),D,D,IMM,A,END_IR
    imm32_ir 0x3f4c422a
    repeat_ir 16,D,152,1
    db fast_ir(FMULI),D,D,IMM,END_IR
    imm32_ir 0xc038aa3b
    repeat_ir 16,D,152,1
    db fast_ir(FMULI),D,D,IMM,END_IR
   %else
    imm32_ir 0xbfb8aa3b
    repeat_ir 16,D,152,1,A,H,1
    db fast_ir(FMULI),D,A,IMM,END_IR
   %endif
   invoke_ir sigmoid
   db END_IR
  %endif
  db MARK,target
  %assign flag flag*2
  %assign target target+1
 %endrep
 db ANDI,139,137,24,CMPUI,4,139,0,2,ANDI,139,137,32,CMPUI,5,139,0,5
 repeat_ir 4,H,0,32,G,12,6,L1,13,6,L2,14,6
 ; Labels advance independently of the non-linear accumulator index.

 repeat_ir 2,J,H,2,EF,G,3,B,L1,3,C,L2,3
 db raw(CMPUR,PRED,PT),0,130,8,6,quit_ir(0),MAD,135,130,136,131,ADDI,130,130,8,ZR
 db BRA,EF,4,ptr_ir(140,10,135,1)
 %assign group 0
 %rep 2
  invoke_ir columns%[group]
  repeat_ir 4,D,152+4*group,1,A,64*group,16,V,0,1
  db raw(LD32,read_ir(1+group),V),D,140,4,A,END_IR
  %assign group group+1
 %endrep
 db wait_nop(6)
 repeat_ir 8,D,160,2,A,152,1,V,161,2
 db quick_ir(HALF),D,A,2,ZR,quick_ir(HALF),V,A,3,ZR,END_IR
 repeat_ir 8,D,J,4,A,160,2
 repeat_ir 2,V,D,1,W,A,1
 db fast_ir(FADD),V,V,W,END_IR,END_IR,MARK,EF
 db BRA,B,5
 invoke_ir pack_row
 %assign width 1
 %rep 2
  %if width=2
   db MARK,B
  %endif
  db ptr_ir(140,2,135,width)
  repeat_ir 2,V,J,16,W,0,64*width,X,store_ir(1),1,Y,144,4
  invoke_ir columns
  repeat_ir 4,D,V,4,A,W,16*width,Z,0,1
  %if width=1
   db raw(ST32,X,Z),140,D,A
  %else
   db raw(ST64,X,Z),140,D,A
  %endif
  db END_IR,END_IR
  %if width=1
   db BRA,C,PT
  %endif
  %assign width width+1
 %endrep
 db MARK,C,wait_nop(6),END_IR,END_IR,quit_ir(PT),END_IR

pack_row:
 repeat_ir 8,D,J,4
 db PLUS,A,D,1
 db quick_ir(PACK),D,A,D,END_IR,END_IR

columns0:
 set_ir Y,144
 invoke_ir columns
 db END_IR
columns1:
 set_ir Y,148
columns:
 repeat_ir 4,D,Y,1,A,0,1
 db quick_ir(CMPU),A,D,136,1,END_IR,nop_ir(PRED),END_IR
broadcast:
 repeat_ir 2,V,152,8,W,0,128,X,read_ir(1),1,Y,144,4
 invoke_ir columns
 repeat_ir 4,D,V,2,A,W,32,Z,0,1
 db raw(LD64,X,Z),D,140,4,A,END_IR,END_IR,wait_nop(6),END_IR

sigmoid:
 imm32_ir 0x3f800000
 %assign pass 0
 %rep 2
  repeat_ir 4,D,152,4,A,read_ir(1),1
  repeat_ir 4,B,D,1
  %if pass
   db raw(RCP,A,PT),B,B
  %else
   db raw(EX2,A,PT),B,B
  %endif
  db END_IR,END_IR
  repeat_ir 4,V,152,4,W,H,4,X,GROUP_WAIT,1
  repeat_ir 4,D,V,1,J,W,1,A,X,0
  %if pass
   db raw(FMUL,A,PT),J,J,D
  %else
   db raw(FADDI,A,PT),D,D,IMM
  %endif
  set_ir A,FAST
  db END_IR,END_IR
  %assign pass pass+1
 %endrep
 db END_IR

general_copy:
 db fast_ir(CMPSI),6,230,0,4
 imm32_ir -32
 repeat_ir 2,G,231,4,EF,192,8,H2,224,1,V,J,4,W,226,1,X,239,1
 repeat_ir 4,D,G,1,A,2,1
 db fast_ir(CMPSI),A,D,0,4,END_IR
 repeat_ir 4,D,G,1
 db fast_ir(ADDI),D,D,IMM,ZR,END_IR
 db raw(LDS,QUICK,NPT),ZR,ZR,raw(LDS,QUICK,NPT),ZR,ZR,raw(LDS,FLOW,NPT),ZR,ZR
 repeat_ir 4,D,EF,2,A,V,1,B,2,1
 db raw(LDGSTS,COPYCTL,P6),H2,D,A,B,END_IR
 repeat_ir 4,D,EF,2,A,2,1,B,wait_ir(2),0
 db raw(CC,B,PT),D,A,D,W,ZR
 set_ir B,FAST
 db END_IR
 db PLUS,D,EF,1
 repeat_ir 4,A,D,2,B,2,1
 db fast_ir(ADDX),A,X,A,ZR,B,END_IR,END_IR
 db LDGBAR,RESET_SB,ADDI,230,230,IMM,ZR,END_IR

%assign half 0
%rep 2
 %if half
load_second:
 %else
load_first:
 %endif
 repeat_ir 2,V,128+32*half,16,W,208+4*half,8,X,H,1,Y,read_ir(2+2*half),1,G,8,1,J,0,1
 repeat_ir 4,D,V,4,A,W,1
 db raw(LDSM,Y,G),D,A,X,0,raw(LDSM,Y,J),D,A,X,1,END_IR,END_IR,END_IR
 %assign half half+1
%endrep
stripes:
 %assign half 0
 %rep 2
  set_ir G,wait_ir(12<<(half*2))
  repeat_ir 4,V,0,32,W,128+32*half,4
  repeat_ir 8,D,V,4,A,144+32*half,2
  db raw(HMMA,G,PT),D,W,A,D
  set_ir G,FAST
  db END_IR,END_IR
  %if !half
   imm32_ir -64
   db fast_ir(CMPSI),6,230,IMM,3
  %endif
  %assign half half+1
 %endrep
 db END_IR
