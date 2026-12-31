; Trusted IR. RDI = running PC, RSI = bytecode, RBP = operand table.
; One emitter per process. Reserve 16 bytes per expanded instruction plus
; 128 for the trailer. Labels are byte IDs, up to 256 fixups per kernel.
default rel
%include "gpu/sass_sm120.inc"
%unmacro emit120 2-4
%unmacro emit120_raw 3-4
section .bss
alignb 8
buf_ptr: resq 1
pc_cur: resd 1
sb_pending: resb 1
alignb 4
labels120: resd 256
patches: resd 256
values: resd 256

section .rodata
; IR opcode, optional manual schedule/predicate, then one byte per field.
; Operand slots default to identity. Loops may also rebind literal slots
; (e.g. 200..203 in implicit). Named operands start at 241.

%define IMM 241
%define D 242
%define A 243
%define B 244
%define C 245
%define END_IR 0
%define FOR_IR 1
%define SET_IR 2
%define MARK 3
%define BRA 4
%define DRAIN 5
%define PTR 6
%define CALL_IR 7
%define RESET_SB 8

%macro imm32_ir 1
 db SET_IR,IMM
 dd %1
%endmacro
; Count followed by (variable, starting operand, unsigned stride) triples.
%macro repeat_ir 1-*
 db FOR_IR,%1
 %rotate 1
 %rep %0-1
  db %1
  %rotate 1
 %endrep
 db 0
%endmacro
%macro invoke_ir 1
 db CALL_IR
 dw %1-($+2)
%endmacro
%define raw(op,s,p) (128+op),s,p
%define fast_ir(op) raw(op,FAST,PT)
%define quick_ir(op) raw(op,QUICK,PT)
%define wait_ir(m) (WAIT0+(m))
%define read_ir(b) (READ0+b)
%define store_ir(b) (STORE0+b)
%define IF_EQ 126
%define PLUS 127
controls:
%macro schedule 2
 %assign %1 ($-controls)/4
 dd (%2)>>32
%endmacro
schedule ALU,ctl_alu
schedule SLOW,ctl_slow
schedule STORE,ctl_store
schedule FLOW,ctl_flow
schedule PRED,ctl_pred
schedule FAST,ctl_fast
schedule QUICK,ctrl(2,1,7,7,0,0)
schedule NOPCTL,ctl_nop
schedule COPYCTL,ctrl(4,1,7,1,0,0)
schedule DEPCTL,ctrl(4,0,7,7,0,0)
schedule LDDEP,ctrl(1,1,0,7,0,0)
%assign READ0 ($-controls)/4
%assign k 0
%rep 6
 dd ctrl(2,1,k,7,0,0)>>32
 %assign k k+1
%endrep
%assign STORE0 ($-controls)/4
%assign k 0
%rep 3
 dd ctrl(2,1,7,k,0,0)>>32
 %assign k k+1
%endrep
%assign WAIT0 ($-controls)/4
%assign k 0
%rep 49
 dd ctrl(1,1,7,7,k,0)>>32
 %assign k k+1
%endrep

%assign GROUP_WAIT ($-controls)/4
%assign k 0
%rep 4
 dd ctrl(1,1,7,7,2<<k,0)>>32
 %assign k k+1
%endrep

; Each encoder specifies the machine opcode, default schedule, high
; modifiers and bit positions of independent unsigned fields.
%ifdef WAN_ALL
schedule STALL4,ctrl(4,1,7,7,0,0)
schedule WAIT50,ctrl(1,1,7,7,50,0)
schedule STALL15,ctrl(15,0,7,7,0,0)
schedule MMA_STEP,ctrl(1,0,7,7,0,0)
schedule MMA_WAIT_SB2,ctrl(1,0,7,7,4,0)
schedule MMA_WAIT_SB3,ctrl(1,0,7,7,8,0)
%endif
formats:
%macro form 4-9
 %assign %1 9+($-formats)/12
 dw %2
 dd %3
 db %4
 %rotate 4
 %rep %0-4
  db %1
  %rotate 1
 %endrep
 times 9-%0 db 0
%endmacro
form S2R,0x919,0,SLOW,16,72
form LDC,0xb82,0x800,SLOW,16,24,41
form LDCU,0x7ac,0x8000800,SLOW,16,24,40
form LDCU64,0x7ac,0x8000a00,SLOW,16,24,40
form MOV,0x202,0xf00,ALU,16,32
form MOVI,0x802,0xf00,ALU,16,32
form CLEAR,0x805,0x1ff00,ALU,16
form MAD,0x224,0x78e0200,ALU,16,24,32,64
form MADI,0x824,0x78e0200,ALU,16,24,32,64
form MULSH,0x824,0x78e0000,ALU,16,24,32,64
form SUBMAD,0x824,0x78e0a00,ALU,16,24,32,64
form WIDE16,0x825,0x78e0000,ALU,16,24,36,64
form WIDE,0x825,0x78e0000,ALU,16,24,32,64
form HI,0x227,0x78e0000,ALU,16,24,32,64
form HII,0x827,0x78e0000,ALU,16,24,32,64
form ADD3,0x210,0x7ffe000,ALU,16,24,32,64
form ADDI,0x810,0x7ffe000,ALU,16,24,32,64
form CC,0x210,0x7f0e000,ALU,16,81,24,32,64
form ADDX,0x210,0x7fe400,ALU,16,24,32,64,87
form ADD64,0xc35,0xf8e0200,ALU,16,24,32
form SHL,0x819,0x6ff,ALU,16,24,32
form SHR,0x819,0x11600,ALU,16,64,32,24
form MINU,0x848,0x3fe0000,ALU,16,24,32
form ANDI,0x812,0x78ec0ff,ALU,16,24,32
form XORI,0x812,0x78e3cff,ALU,16,24,32
form XORR,0x212,0x78e3cff,ALU,16,24,32
form CMPU,0x20c,0x3f00070,PRED,81,24,32,76
form CMPUR,0xc0c,0xbf00070,PRED,81,24,32,76
form CMPUI,0x80c,0x3f00070,PRED,81,24,32,76
form CMPSI,0x80c,0x3f00270,PRED,81,24,32,76
form SEL,0x207,0,ALU,16,24,32,87
form LD16,0x981,0xc1e1500,SLOW,16,24,32,40
form LD32,0x981,0xc1e1900,SLOW,16,24,32,40
form LD64,0x981,0xc1e1b00,SLOW,16,24,32,40
form ST32,0x986,0xc101904,STORE,24,32,40
form ST64,0x986,0xc101b04,STORE,24,32,40
form HALF,0x230,0x4100,ALU,16,32,60,24
form PACK,0x23e,255,ALU,16,24,32
form I2F,0x306,0x209000,SLOW,16,32
form F2I,0x305,0x20f000,SLOW,16,32
form RCP,0x308,0x1000,SLOW,16,32
form EX2,0x308,0x800,SLOW,16,32
form FADD,0x221,0,ALU,16,24,32
form FADDI,0x421,0,ALU,16,24,32
form FMUL,0x220,0x400000,ALU,16,24,32
form FMULI,0x820,0x400000,ALU,16,24,32
form FMAI,0x823,0,ALU,16,24,32,64
form LDS,0x984,0x800,SLOW,16,24
form LDGSTS,0xfae,0x8181804,COPYCTL,16,24,55,87
form LDSM,0x83b,0x200,SLOW,16,24,53,78
form HMMA,0x23c,0x1800,FAST,16,24,32,64
form LDGBAR,0x9af,0,LDDEP
form DEPBAR,0x91a,0,DEPCTL,38,46
form OFFSET_K,0x810,0x7ffe000,ALU,16,24,42,64
form LDC4,0xb82,0x800,SLOW,16,24,40
form SYNC,0xb1d,0x10000,ALU
form EXIT120,0x94d,0x3800000,FLOW,12
form BRANCH,0x947,0x3800000,FLOW,12
form NOP120,0x918,0,NOPCTL
%ifdef WAN_ALL
form FMAX,0x209,0x7800000,ALU,16,24,32
form FCMP,0x20b,0x3f00000,PRED,81,24,32,76
form ANDR,0x212,0x78ec0ff,ALU,16,24,32
form ORR,0x212,0x78efcff,ALU,16,24,32
form FSAT,0x221,0x2000,ALU,16,24,32
form FSUB,0x221,0,ALU,16,24,32,63
form FFMA,0x223,0,ALU,16,24,32,64
form DMUL,0x228,0,SLOW,16,24,32
form DSUB,0x229,0x800,SLOW,16,24,64
form DFMA,0x22b,0,SLOW,16,24,32,64
form HMAX,0x240,0x7800000,ALU,16,24,32,61
form F2U8,0x243,0x4ff,ALU,16,24,32
form I2FP,0x245,0x201000,ALU,16,32
form SI2FP,0x245,0x201400,ALU,16,32
form LG2,0x308,0xc00,SLOW,16,32
form RSQ,0x308,0x1400,SLOW,16,32
form TANH,0x308,0x2400,SLOW,16,32
form F2D,0x310,0x201800,SLOW,16,32
form D2F,0x310,0x301000,SLOW,16,32
form D2I,0x311,0x301100,SLOW,16,32
form U2D,0x312,0x201800,SLOW,16,32
form I2D,0x312,0x201c00,SLOW,16,32
form DRND,0x313,0x301800,SLOW,16,32
form ICC,0x810,0x7f0e000,ALU,16,81,24,32,64
form PAND,0x81c,0x701070,PRED,81,87,77
form HIIS,0x827,0x78e0200,ALU,16,24,32,64
form LD8,0x981,0xc1e1100,SLOW,16,24,32,40
form LDS8,0x981,0xc1e1300,SLOW,16,24,32,40
form LD128,0x981,0xc1e1d00,SLOW,16,24,32,40
form ST8,0x986,0xc101104,STORE,24,32,40
form ST16,0x986,0xc101504,STORE,24,32,40
form ST128,0x986,0xc101d04,STORE,24,32,40
form LDC64,0xb82,0xa00,SLOW,16,24,41
form SHFL,0xf89,0xe0000,SLOW,16,24,53,40,58
form LDSM4,0x83b,0x200,SLOW,16,24,50,78
form ABSF,0x221,0x200,ALU,16,24,32,63
form SELI,0x807,0,ALU,16,24,32,87
form PACK4,0x23e,0x42070ff,ALU,16,24,32
form ORI,0x812,0x78efcff,ALU,16,24,32
form MINUR,0x248,0x3fe0000,ALU,16,24,32
form STS64,0x388,0xa00,STORE,24,32,45
form OMMA,0x47f,0x83e00,FAST,16,24,32,40,52
form PACK8,0x23e,0x48070ff,ALU,16,24,32
form QMMA,0x47a,0x3e00,FAST,16,24,32,40,52
%define BIND7 125
%if QMMA >= BIND7
 %error IR opcode overflow
%endif
%endif
%define arg_lo_ir(d,i) LDC,d,ZR,112+i
%define ldcu_ur4_ir LDCU64,4,ZR,107
%define quit_ir(p) EXIT120,p
%define ptr_ir(d,i,a,s) PTR,d,i,a,s
ptr_body:
 db LDCU64,6,ZR,250, MULSH,251,252,253,ZR
 db HII,254,252,253,ZR, ADD64,251,251,6,END_IR
f16_ir:
 db ldcu_ur4_ir,S2R,0,SR_TID_X,S2R,1,SR_CTAID_X
 imm32_ir 256
 db MADI,2,1,IMM,0,arg_lo_ir(3,2),CMPU,P0,2,3,6,quit_ir(P0)
 db ptr_ir(4,0,2,1),LD16,6,4,4,0,HALF,6,6,2,ZR
 db ptr_ir(4,1,2,2),ST32,4,6,0,DRAIN,quit_ir(PT),END_IR

section .text
; SysV compile120(dst, program) -> padded byte length.
compile120:
 push rbp
 push rbx
 lea rbp,[values]
sass_begin:
 mov [buf_ptr],rdi
 xor ebx,ebx
 mov [sb_pending],bl
 xor eax,eax
.init:
 mov [rbp+rax*4],eax
 inc al
 jnz .init
 call interpret
sass_end:
 mov rax,0xfffffffc00fc7947
 stosq
 mov rax,ctl_nop|0x383ffff
 stosq
.pad:
 test dil,127
 jz .patch
 mov edx,ctl_nop>>32
 call nop_raw
 jmp .pad
.patch:
 test ebx,ebx
 jz .done
 dec ebx
 mov eax,[abs patches+rbx*4]
 movzx ecx,al
 shr eax,8
 mov edx,[abs labels120+rcx*4]
 sub edx,eax
 sub edx,16
 add rax,[buf_ptr]
 sar edx,2
 mov [rax+2],dl
 sar edx,6
 and dl,-4
 mov [rax+4],edx
 sar edx,31
 and edx,0x3ffff
 or [rax+8],edx
 jmp .patch
.done:
 mov rax,rdi
 sub rax,[buf_ptr]
 mov [pc_cur],eax
 pop rbx
 pop rbp
 ret

operand_ir:
 movzx eax,byte [rsi]
 inc rsi
 mov eax,[rbp+rax*4]
 ret
interpret:
 xor eax,eax
 lodsb
 test al,al
 jz .ret
%ifdef WAN_ALL
 cmp al,BIND7
 je .bind
%endif
 cmp al,IF_EQ
 je .if
 cmp al,PLUS
 je .plus
 cmp al,9
 jae encode_ir
 cmp al,FOR_IR
 je loop_ir
 cmp al,SET_IR
 je .set
 cmp al,MARK
 je .label
 cmp al,BRA
 je .branch
 cmp al,DRAIN
 je drain_sb0
 cmp al,PTR
 je .ptr
 cmp al,CALL_IR
 je .call
 mov byte [sb_pending],0
 jmp interpret
.ret:
 ret
%ifdef WAN_ALL
.bind:
 ; Bind seven literal register numbers to D..H for the next IR call.
 mov ecx,D
.next_arg:
 lodsb
 mov [rbp+rcx*4],eax
 inc ecx
 cmp ecx,D+7
 jb .next_arg
 jmp interpret
%endif
.if:
 call operand_ir
 cmp byte [rsi],255
 jne .equal
 test al,al
 setnz al
 cmp al,1
 jmp .skip
.equal:
 cmp al,[rsi]
.skip:
 movzx eax,byte [rsi+1]
 lea rsi,[rsi+2]
 je interpret
 add rsi,rax
 jmp interpret
.plus:
 movzx edx,byte [rsi]
 inc rsi
 call operand_ir
 movzx ecx,byte [rsi]
 inc rsi
 add eax,ecx
 mov [rbp+rdx*4],eax
 jmp interpret
.set:
 lodsb
 mov ecx,eax
 lodsd
 mov [rbp+rcx*4],eax
 jmp interpret
.label:
 call operand_ir
 mov edx,edi
 sub edx,[buf_ptr]
 mov [abs labels120+rax*4],edx
 jmp interpret
.branch:
 call operand_ir
 mov edx,edi
 sub edx,[buf_ptr]
 shl edx,8
 or edx,eax
 mov [abs patches+rbx*4],edx
 inc ebx
 mov eax,BRANCH
 jmp encode_ir
.ptr:
 call operand_ir
 mov [rbp+251*4],eax
 inc eax
 mov [rbp+254*4],eax
 call operand_ir
 add eax,112
 mov [rbp+250*4],eax
 call operand_ir
 mov [rbp+252*4],eax
 call operand_ir
 mov ecx,eax
 mov eax,1
 shl eax,cl
 mov [rbp+253*4],eax
 push rsi
 lea rsi,[ptr_body]
 jmp .sub
.call:
 movsx rax,word [rsi]
 add rsi,2
 push rsi
 add rsi,rax
.sub:
 call interpret
 pop rsi
 jmp interpret

loop_ir:
 call operand_ir
 push rax
 push rsi
.init:
 movzx edx,byte [rsi]
 inc rsi
 test dl,dl
 jz .run
 call operand_ir
 mov [rbp+rdx*4],eax
 inc rsi
 jmp .init
.run:
 call interpret
 dec dword [rsp+8]
 jz .end
 mov rsi,[rsp]
.next:
 movzx edx,byte [rsi]
 inc rsi
 test dl,dl
 jz .run
 movzx eax,byte [rsi+1]
 add [rbp+rdx*4],eax
 add rsi,2
 jmp .next
.end:
 add rsp,16
 jmp interpret

drain_sb0:
 cmp byte [sb_pending],0
 je interpret
 mov byte [sb_pending],0
 mov edx,[controls+wait_ir(1)*4]
 call nop_raw
 jmp interpret
nop_raw:
 mov eax,0x7918
 stosq
 shl rdx,32
 mov rax,rdx
 stosq
 ret

encode_ir:
 mov r8d,eax
 and eax,127
 imul eax,eax,12
 lea r9,[abs formats-9*12+rax]
 movzx eax,word [r9]
 movzx edx,byte [r9+6]
 test r8b,128
 jz .default
 call operand_ir
 mov edx,eax
 call operand_ir
 shl eax,12
 or ax,[r9]
 jmp .fields
.default:
 cmp r8b,EXIT120
 je .fields
 cmp r8b,BRANCH
 je .fields
 or eax,0x7000
.fields:
 mov [rdi],rax
 mov eax,[r9+2]
 mov [rdi+8],rax
 mov edx,[abs controls+rdx*4]
 lea r10,[r9+12]
 add r9,7
.field:
 movzx ecx,byte [r9]
 test ecx,ecx
 jz .issue
 call operand_ir
 mov r11d,ecx
 shr r11d,3
 and ecx,7
 shl eax,cl
 or [rdi+r11],eax
 inc r9
 cmp r9,r10
 jb .field
.issue:
%ifdef WAN_ALL
 ; OMMA.SF and QMMA.SF always accumulate in place. Their sixth field is C = D.
 cmp r8b,128+OMMA
 je .mma_c
 cmp r8b,128+QMMA
 jne .scheduled
.mma_c:
 mov al,[rdi+2]
 mov [rdi+8],al
.scheduled:
%endif
 test r8b,128
 jnz emit120_raw
emit120:
 test edx,0x3f00000
 jnz .check
 cmp byte [sb_pending],0
 je .check
 or edx,1<<20
 mov byte [sb_pending],0
.check:
 test edx,7<<14
 jz .pending
 test edx,7<<17
 jnz emit120_raw
.pending:
 mov byte [sb_pending],1
emit120_raw:
 mov [rdi+12],edx
 add rdi,16
 jmp interpret
