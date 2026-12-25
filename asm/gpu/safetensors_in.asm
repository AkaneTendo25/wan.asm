; Read-only checkpoint mappings. The first 52 bytes of each descriptor
; describe the equivalent WBIN layout. Reserved bytes hold the actual
; source pointer (+52) and lora_types format (+60), only for st_header.
section .bss
alignb 64
st_header: resb 128+64*(15+27*64)
st_ids: resq 1000+64*64
st_paths: resb 4096*32
st_count: resd 1
st_path: resb 4096
st_string: resb 4096
st_payload: resq 1
st_bytes: resq 1
st_start: resq 1
st_end: resq 1
st_fields: resd 1
st_head_dim: resd 1

section .rodata
st_candidates:
 db "model.safetensors.index.json",0,"diffusion_pytorch_model.safetensors.index.json",0
 db "model.safetensors",0,"diffusion_pytorch_model.safetensors",0,0
st_prefixes:
 db "base_model.model.",0,1,"model.diffusion_model.",0,1
 db "diffusion_model.",0,1,"transformer.",0,1,0
st_global:
 db "patch_embedding",0,0,"text_embedding.0",0,2,"text_embedding.2",0,4
 db "time_embedding.0",0,6,"time_embedding.2",0,8,"time_projection.1",0,10
 db "head.modulation",0,12,"head.head",0,13
 db "condition_embedder.text_embedder.linear_1",0,2
 db "condition_embedder.text_embedder.linear_2",0,4
 db "condition_embedder.time_embedder.linear_1",0,6
 db "condition_embedder.time_embedder.linear_2",0,8
 db "condition_embedder.time_proj",0,10,"scale_shift_table",0,12,"proj_out",0,13,0
st_block:
 db "modulation",0,0,"scale_shift_table",0,0,"norm3",0,11,"norm2",0,11
 db "self_attn.norm_q",0,9,"self_attn.norm_k",0,10
 db "cross_attn.norm_q",0,21,"cross_attn.norm_k",0,22
 db "attn1.norm_q",0,9,"attn1.norm_k",0,10
 db "attn2.norm_q",0,21,"attn2.norm_k",0,22,0
st_bias: db ".bias",0
st_map: db "weight_map",0
st_suffix: db ".index.json",0
st_meta:
 db "num_heads",0,24,"num_attention_heads",0,24,"attention_head_dim",0,0
 db "text_len",0,48,"max_text_seq_length",0,48,0
; Four bytes per tensor: WBIN type, then shape encoded as header byte
; offsets. Negative values denote constants, 1 denotes six times dim.
%define D 16
%define F 20
st_shapes:
 db 2,D,-64,0, 0,D,0,0, 2,D,44,0, 0,D,0,0, 2,D,D,0, 0,D,0,0
 db 0,D,40,0, 0,D,0,0, 0,D,D,0, 0,D,0,0, 0,1,D,0, 0,1,0,0
 db 0,-1,-2,D, 2,-64,D,0, 0,-64,0,0
st_layer_shapes:
 db 0,-1,-6,D
%rep 4
 db 2,D,D,0, 0,D,0,0
%endrep
 times 4 db 0,D,0,0
%rep 4
 db 2,D,D,0, 0,D,0,0
%endrep
 db 0,D,0,0, 0,D,0,0, 2,F,D,0, 0,F,0,0, 2,D,F,0, 0,D,0,0
%undef D
%undef F

section .text
; Append NUL-terminated rsi to rdi within a PATH_MAX buffer at rbx.
st_copy:
 lea rcx,[rbx+4096]
.loop:
 cmp rdi,rcx
 jae fatal
 lodsb
 stosb
 test al,al
 jnz .loop
 dec rdi
 ret

; Queue unique index paths. Explicit lists reject duplicates.
st_queue:
 cmp byte [rbx],0
 je fatal
 address edi,st_paths
 mov edx,[st_count]
.next:
 test edx,edx
 jz .new
 mov rsi,rbx
 mov rcx,rdi
.compare:
 lodsb
 cmp al,[rcx]
 jne .advance
 inc rcx
 test al,al
 jnz .compare
 ret
.advance:
 add rdi,4096
 dec edx
 jmp .next
.new:
 cmp dword [st_count],32
 jae fatal
 inc dword [st_count]
 mov rsi,rbx
 mov rbx,rdi
 jmp st_copy

map_dit:
 save
 test rsi,rsi
 jz fatal
 address rbx,st_path
 mov rdi,rbx
 call st_copy
 mov rsi,rbx
.scan:
 lodsb
 cmp al,','
 je .list
 test al,al
 jnz .scan
 mov rdi,rbx
%ifdef WIN64
 mov rcx,rdi
 win GetFileAttributesA
 cmp eax,-1
 je fatal
 test eax,16
 jz .open
%else
 sub rsp,144
 mov rsi,rsp
 sys 4
 mov eax,[rsp+24]
 add rsp,144
 and eax,0xf000
 cmp eax,0x4000
 jne .open
%endif
 mov rdi,rbx
 call .end
 lea rcx,[rbx+4095]
 cmp rdi,rcx
 jae fatal
 mov al,'/'
 stosb
 mov rbp,rdi
 address rsi,st_candidates
.probe:
 mov rdi,rbp
 call st_copy
 push rsi
 mov rdi,rbx
 xor esi,esi
%ifdef WIN64
 call file_exists
%else
 mov eax,21
 syscall
%endif
 pop rsi
 test eax,eax
 jz .open
 cmp byte [rsi],0
 je fatal
 jmp .probe
.end:
 cmp byte [rdi],0
 je .ret
 inc rdi
 jmp .end
.ret:
 ret
.open:
 mov rdi,rbx
 call .end
 lea rbp,[rdi-11]
 mov rsi,rbx
 call map_file
 cmp rdx,8
 jb fatal
 mov rcx,'WANASM01'
 cmp [rax],rcx
 je .return
 mov rsi,rax
 lea rdi,[rax+rdx]
 cmp rbp,rbx
 jb .binary
 push rdx
 mov rdx,rbp
 address ecx,st_suffix
 call st_match
 pop rdx
 je .index
.binary:
 ; A binary header length may itself begin with '{'.
 mov rax,rsi
 lea rcx,[rdx-8]
 cmp [rax],rcx
 jb .single
.index:
 call st_peek
 cmp al,'{'
 jne fatal
 call st_index
 jmp .shards
.single:
 call st_shard
 jmp .finish
.list:
 address rsi,st_path
.item:
 mov rbx,rsi
.split:
 lodsb
 test al,al
 jz .last
 cmp al,','
 jne .split
 mov byte [rsi-1],0
 push rsi
 call .unique
 pop rsi
 jmp .item
.last:
 call .unique
 jmp .shards
.unique:
 mov ebp,[st_count]
 call st_queue
 cmp ebp,[st_count]
 je fatal
 ret
.shards:
 xor ebp,ebp
.next:
 mov esi,ebp
 shl esi,12
 address_op add,rsi,st_paths
 call map_file
 push rbp
 call st_shard
 pop rbp
 inc ebp
 cmp ebp,[st_count]
 jb .next
.finish:
 call st_finish
.return:
 restore

; JSON cursor [rsi,rdi). Only JSON whitespace is legal.
st_space:
 cmp rsi,rdi
 jae .done
 mov al,[rsi]
 cmp al,32
 je .skip
 cmp al,9
 je .skip
 cmp al,10
 je .skip
 cmp al,13
 jne .done
.skip:
 inc rsi
 jmp st_space
.done:
 ret
st_peek:
 call st_space
 cmp rsi,rdi
 jae fatal
 mov al,[rsi]
 ret
st_expect:
 mov ah,al
 call st_peek
 cmp al,ah
 jne fatal
 inc rsi
 ret
%macro st_take 1
 mov al,%1
 call st_expect
%endmacro
st_done:
 call st_space
 cmp rsi,rdi
 jne fatal
 ret

; Parse a nonnegative JSON integer, bounded to signed 63 bits.
st_uint:
 call st_peek
 xor edx,edx
 cmp al,'0'
 jne .first
 inc rsi
 ret
.first:
 sub al,'1'
 cmp al,8
 ja fatal
.loop:
 movzx eax,byte [rsi]
 sub eax,'0'
 cmp eax,9
 ja .end
 imul rdx,10
 jo fatal
 add rdx,rax
 jo fatal
 inc rsi
 cmp rsi,rdi
 jb .loop
.end:
 ret

; Compare rdx with NUL-terminated rcx. On success advance rdx.
st_match:
 xor eax,eax
.next:
 mov r8b,[rcx+rax]
 test r8b,r8b
 jz .yes
 cmp r8b,[rdx+rax]
 jne .no
 inc eax
 jmp .next
.yes:
 lea rdx,[rdx+rax]
.no:
 ret
; Search string/byte pairs with the same format as lora_modules.
st_lookup:
 cmp byte [rcx],0
 je .miss
 call st_match
 je .hit
.skip:
 inc rcx
 cmp byte [rcx-1],0
 jne .skip
 inc rcx
 jmp st_lookup
.hit:
 movzx eax,byte [rcx+rax+1]
 ret
.miss:
 mov eax,-1
 ret
st_exact:
 address edx,st_string
 call st_lookup
 cmp byte [rdx],0
 jne fatal
 ret


; Decode strings into a bounded UTF-8 buffer. Reject overlong encodings,
; invalid surrogate pairs and embedded NULs before path/key matching.
st_read:
 st_take '"'
 address edx,st_string
.next:
 cmp rsi,rdi
 jae fatal
 lodsb
 cmp al,'"'
 je .end
 cmp al,32
 jb fatal
 address_op cmp,edx,st_string+4092
 jae fatal
 cmp al,92
 je .escape
 test al,al
 jns .byte
 movzx ecx,al
 mov r8d,1
 mov r9d,128
 cmp al,0xe0
 jb .two
 inc r8d
 mov r9d,2048
 cmp al,0xf0
 jb .three
 cmp al,0xf4
 ja fatal
 inc r8d
 mov r9d,65536
 and ecx,7
 jmp .cont
.three:
 and ecx,15
 jmp .cont
.two:
 cmp al,0xc2
 jb fatal
 and ecx,31
.cont:
 cmp rsi,rdi
 jae fatal
 movzx eax,byte [rsi]
 inc rsi
 sub eax,128
 cmp eax,63
 ja fatal
 shl ecx,6
 or ecx,eax
 dec r8d
 jnz .cont
 cmp ecx,r9d
 jb fatal
 jmp .encode
.escape:
 cmp rsi,rdi
 jae fatal
 lodsb
 cmp al,'u'
 je .unicode
 xor ecx,ecx
.find:
 with_table .esc, cmp al,[tbl+rcx]
 je .found
 inc ecx
 cmp ecx,8
 jb .find
 jmp fatal
.esc: db '"',92,'/bfnrt'
.val: db '"',92,'/',8,12,10,13,9
.found:
 with_table .val, mov al,[tbl+rcx]
 jmp .byte
.unicode:
 call .hex
 lea eax,[rcx-0xd800]
 cmp eax,1023
 ja .encode
 mov r9d,eax
 lea rax,[rsi+2]
 cmp rax,rdi
 ja fatal
 cmp word [rsi],0x755c
 jne fatal
 add rsi,2
 call .hex
 sub ecx,0xdc00
 cmp ecx,1023
 ja fatal
 shl r9d,10
 lea ecx,[rcx+r9+65536]
.encode:
 lea eax,[rcx-0xd800]
 cmp eax,2047
 jbe fatal
 cmp ecx,0x10ffff
 ja fatal
 mov eax,ecx
 test eax,eax
 jz fatal
 cmp eax,128
 jb .byte
 mov r8d,6
 mov r9b,0xc0
 cmp eax,2048
 jb .lead
 mov r8d,12
 mov r9b,0xe0
 cmp eax,65536
 jb .lead
 mov r8d,18
 mov r9b,0xf0
.lead:
 mov ecx,r8d
 mov r10d,eax
 shr eax,cl
 or al,r9b
.more:
 mov [rdx],al
 inc rdx
 sub ecx,6
 mov eax,r10d
 shr eax,cl
 and al,63
 or al,128
 test ecx,ecx
 jnz .more
.byte:
 mov [rdx],al
 inc rdx
 jmp .next
.end:
 mov byte [rdx],0
 address edx,st_string
 ret
.hex:
 lea rax,[rsi+4]
 cmp rax,rdi
 ja fatal
 xor ecx,ecx
 mov r8d,4
.digit:
 movzx eax,byte [rsi]
 inc rsi
 sub eax,'0'
 cmp eax,9
 jbe .add
 or al,32
 sub eax,'a'-'0'
 cmp eax,5
 ja fatal
 add eax,10
.add:
 shl ecx,4
 add ecx,eax
 dec r8d
 jnz .digit
 ret

; Shared object iterator. Carry indicates end of object.
st_begin:
 st_take '{'
 call st_peek
 cmp al,'}'
 je st_close
 jmp st_key
st_next:
 call st_peek
 cmp al,'}'
 je st_close
 st_take ','
st_key:
 call st_read
 st_take ':'
 clc
 ret
st_close:
 inc rsi
 stc
 ret

st_index:
 xor r12d,r12d
 address r13,st_path
.dir:
 mov al,[r13]
 test al,al
 jz .back
 inc r13
 jmp .dir
.back:
 address_op cmp,r13,st_path
 je .begin
%ifdef WIN64
 cmp byte [r13-1],92
 je .begin
%endif
 cmp byte [r13-1],'/'
 je .begin
 dec r13
 jmp .back
.begin:
 call st_begin
 jc fatal
.field:
 address ecx,st_map
 call st_match
 jne .other
 cmp byte [rdx],0
 jne .other
 inc r12d
 cmp r12d,1
 jne fatal
 call st_begin
 jc fatal
.shard:
 call st_read
 cmp byte [rdx],0
 je fatal
 cmp byte [rdx],'/'
 je fatal
 push rsi
 push rdi
 mov rsi,rdx
 mov rdi,r13
 address rbx,st_path
 call st_copy
 call st_queue
 pop rdi
 pop rsi
 call st_next
 jnc .shard
 jmp .next
.other:
 mov ebx,64
 call st_skip
.next:
 call st_next
 jnc .field
 test r12d,r12d
 jz fatal
 jmp st_done

; Skip unrelated index metadata, still enforcing JSON grammar.
st_skip:
 dec ebx
 jz fatal
 call st_peek
 cmp al,'{'
 je .object
 cmp al,'['
 je .array
 cmp al,'"'
 je .string
 cmp al,'t'
 je .true
 cmp al,'f'
 je .false
 cmp al,'n'
 je .null
 cmp al,'-'
 jne .integer
 inc rsi
 call .digit
.integer:
 cmp byte [rsi],'0'
 jne .whole
 inc rsi
 jmp .fraction
.whole:
 call .digits
.fraction:
 call st_peek_raw
 cmp al,'.'
 jne .exp
 inc rsi
 call .digits
.exp:
 call st_peek_raw
 or al,32
 cmp al,'e'
 jne .done
 inc rsi
 call st_peek_raw
 cmp al,'+'
 je .sign
 cmp al,'-'
 jne .power
.sign:
 inc rsi
.power:
 call .digits
 jmp .done
.digits:
 call .digit
.loop:
 inc rsi
 call st_peek_raw
 sub al,'0'
 cmp al,9
 jbe .loop
 ret
.digit:
 call st_peek_raw
 sub al,'0'
 cmp al,9
 ja fatal
 ret
.true:
 mov ecx,4
 address edx,.yes
 jmp .literal
.false:
 mov ecx,5
 address edx,.no
 jmp .literal
.null:
 mov ecx,4
 address edx,.nil
.literal:
 call st_peek_raw
 cmp al,[rdx]
 jne fatal
 inc rdx
 inc rsi
 loop .literal
 jmp .done
.yes: db "true"
.no: db "false"
.nil: db "null"
.string:
 call st_read
 jmp .done
.object:
 call st_begin
 jc .done
.member:
 call st_skip
 call st_next
 jnc .member
 jmp .done
.array:
 inc rsi
 call st_peek
 cmp al,']'
 je .close
.value:
 call st_skip
 call st_peek
 cmp al,']'
 je .close
 st_take ','
 jmp .value
.close:
 inc rsi
.done:
 inc ebx
 ret
st_peek_raw:
 cmp rsi,rdi
 jae fatal
 mov al,[rsi]
 ret

; Strip wrappers and resolve modules with the same offsets as GPU LoRA.
st_id:
 address ecx,st_prefixes
 call st_lookup
 cmp eax,-1
 jne st_id
 address ecx,lora_blocks
 call st_match
 je .block
 address ecx,st_global
 call st_lookup
 cmp eax,-1
 je fatal
 mov ebp,eax
 cmp eax,12
 je .end
 jmp .suffix
.block:
 xor ebp,ebp
 cmp byte [rdx],'.'
 je fatal
.number:
 movzx eax,byte [rdx]
 inc rdx
 cmp al,'.'
 je .module
 sub eax,'0'
 cmp eax,9
 ja fatal
 imul ebp,10
 add ebp,eax
 cmp ebp,64
 jae fatal
 jmp .number
.module:
 lea eax,[rbp+1]
 cmp eax,[st_header+28]
 jbe .known
 mov [st_header+28],eax
.known:
 shl ebp,6
 add ebp,1000
 address ecx,lora_modules
 call st_lookup
 cmp eax,-1
 jne .pair
 address ecx,st_block
 call st_lookup
 cmp eax,-1
 je fatal
 add ebp,eax
 test eax,eax
 jz .end
 cmp eax,11
 jne .weight
 jmp .suffix
.pair:
 add ebp,eax
.suffix:
 address ecx,st_bias
 call st_match
 jne .weight
 inc ebp
 jmp .end
.weight:
 address ecx,lora_weight
 call st_match
 jne fatal
.end:
 cmp byte [rdx],0
 jne fatal
 ret


st_shard:
 cmp rdx,8
 jbe fatal
 mov rcx,[rax]
 sub rdx,8
 sub rdx,rcx
 jbe fatal
 lea rsi,[rax+8]
 lea rdi,[rsi+rcx]
 mov [st_payload],rdi
 mov [st_bytes],rdx
 mov r15,rdx
 xor r14d,r14d
 call st_begin
 jc fatal
.entry:
 address ecx,lora_meta
 call st_match
 jne .tensor
 cmp byte [rdx],0
 jne fatal
 inc r14d
 cmp r14d,1
 jne fatal
 call st_metadata
 jmp .next
.tensor:
 address edx,st_string
 call st_id
 with_table st_ids, cmp qword [tbl+rbp*8],0
 jne fatal
 mov ebx,[st_header+64]
 shl ebx,6
 address_op add,ebx,st_header+128
 with_table st_ids, mov [tbl+rbp*8],rbx
 inc dword [st_header+64]
 mov [rbx],ebp
 mov dword [st_fields],0
 call st_begin
 jc fatal
.field:
 address ecx,lora_fields
 call st_exact
 test [st_fields],eax
 jnz fatal
 or [st_fields],eax
 cmp eax,1
 je .dtype
 cmp eax,2
 je .shape
 cmp eax,4
 jne fatal
 st_take '['
 call st_uint
 mov [st_start],rdx
 st_take ','
 call st_uint
 mov [st_end],rdx
 st_take ']'
 jmp .more
.dtype:
 call st_read
 address ecx,lora_types
 call st_exact
 cmp eax,2
 ja fatal
 mov [rbx+60],eax
 jmp .more
.shape:
 st_take '['
 mov r12d,1
 xor r13d,r13d
.axis:
 call st_uint
 lea rax,[rdx-1]
 cmp rax,65535
 ja fatal
 imul r12,rdx
 jo fatal
 mov [rbx+28+r13*4],edx
 inc r13d
 call st_peek
 cmp al,']'
 je .rank
 cmp r13d,5
 jae fatal
 st_take ','
 jmp .axis
.rank:
 inc rsi
 mov [rbx+24],r13d
.more:
 call st_next
 jnc .field
 cmp dword [st_fields],7
 jne fatal
 add r12,r12
 jo fatal
 cmp dword [rbx+60],2
 jne .span
 add r12,r12
 jo fatal
.span:
 mov rax,[st_end]
 cmp rax,[st_bytes]
 ja fatal
 sub rax,[st_start]
 jc fatal
 cmp rax,r12
 jne fatal
 sub r15,rax
 jc fatal
 mov [rbx+16],rax
 mov rax,[st_payload]
 add rax,[st_start]
 mov [rbx+52],rax
 lea rdx,[rax+r12]
 address ecx,st_header+128
.overlap:
 cmp rcx,rbx
 je .next
 mov r8,[rcx+52]
 cmp r8,rdx
 jae .advance
 add r8,[rcx+16]
 cmp rax,r8
 jb fatal
.advance:
 add rcx,64
 jmp .overlap
.next:
 call st_next
 jnc .entry
 test r15,r15
 jnz fatal
 jmp st_done

; Optional numeric hints in the safetensors string dictionary.
st_metadata:
 call st_begin
 jc .done
.key:
 address ecx,st_meta
 call st_lookup
 mov ebp,eax
 cmp byte [rdx],0
 je .value
 mov ebp,-1
.value:
 call st_read
 cmp ebp,-1
 je .next
 push rsi
 push rdi
 address esi,st_string
%ifdef WIN64
 mov rdi,rsi
%else
 mov edi,esi
%endif
.find:
 cmp byte [rdi],0
 je .parse
 inc rdi
 jmp .find
.parse:
 call st_uint
 call st_done
 pop rdi
 pop rsi
 lea rax,[rdx-1]
 cmp rax,65535
 ja fatal
 test ebp,ebp
 jz .hd
 address_op add,ebp,st_header
 jmp .store
.hd:
 address ebp,st_head_dim
.store:
 cmp dword [rbp],0
 je .new
 cmp [rbp],edx
 jne fatal
.new:
 mov [rbp],edx
.next:
 call st_next
 jnc .key
.done:
 ret

; Infer geometry, then check every axis against the schema, including
; biases and modulation. Count + unique IDs + maximum layer imply coverage.
st_finish:
 address ebx,st_header
 mov rax,'WANASM01'
 mov [rbx],rax
 mov dword [rbx+8],1
 mov eax,[rbx+28]
 test eax,eax
 jz fatal
 imul eax,27
 add eax,15
 cmp eax,[rbx+64]
 jne fatal
 mov rsi,[st_ids]
 cmp dword [rsi+24],5
 jne fatal
 mov eax,[rsi+28]
 mov [rbx+16],eax
 mov eax,[rsi+32]
 mov [rbx+32],eax
 mov rax,[rsi+36]
 mov [rbx+52],rax
 mov eax,[rsi+44]
 mov [rbx+60],eax
 mov dword [rsi+24],2
 mov dword [rsi+32],64
 mov qword [rsi+36],0
 mov rsi,[st_ids+13*8]
 mov eax,[rsi+28]
 shr eax,2
 mov [rbx+36],eax
 mov rsi,[st_ids+1023*8]
 mov eax,[rsi+28]
 mov [rbx+20],eax
 mov rsi,[st_ids+6*8]
 mov eax,[rsi+32]
 mov [rbx+40],eax
 mov rsi,[st_ids+2*8]
 mov eax,[rsi+32]
 mov [rbx+44],eax
 mov eax,[rbx+16]
 mov ecx,64
 mov edx,16
 cmp eax,768
 jb .tiny
 mov edx,512
 test al,127
 jnz .tiny
 mov ecx,128
.tiny:
 cmp dword [rbx+48],0
 jne .heads
 mov [rbx+48],edx
.heads:
 cmp dword [st_head_dim],0
 je .default
 mov ecx,[st_head_dim]
 cmp ecx,64
 je .divide
 cmp ecx,128
 jne fatal
 jmp .divide
.default:
 cmp dword [rbx+24],0
 jne .table
.divide:
 xor edx,edx
 div ecx
 test edx,edx
 jnz fatal
 cmp dword [rbx+24],0
 je .set
 cmp [rbx+24],eax
 jne fatal
.set:
 mov [rbx+24],eax
.table:
 mov ebp,[rbx+64]
 mov edx,ebp
 shl edx,6
 add edx,128
 lea rsi,[rbx+128]
.desc:
 mov eax,[rsi]
 with_table st_shapes, lea shape_ptr,[tbl+rax*4]
 cmp eax,1000
 jb .type
 sub eax,1000
 and eax,63
 with_table st_layer_shapes, lea shape_ptr,[tbl+rax*4]
.type:
 movzx eax,byte [rdi]
 mov [rsi+4],eax
 xor ecx,ecx
.axis:
 movsx eax,byte [rdi+rcx+1]
 test eax,eax
 jz .rank
 js .constant
 cmp eax,1
 jne .param
 imul eax,[rbx+16],6
 jmp .check
.param:
 mov eax,[rbx+rax]
 jmp .check
.constant:
 neg eax
.check:
 cmp [rsi+28+rcx*4],eax
 jne fatal
 inc ecx
 cmp ecx,3
 jb .axis
.rank:
 cmp ecx,[rsi+24]
 jne fatal
 mov rax,[rsi+28]
 mov [rsi+44],rax
 mov [rsi+8],rdx
 ; Virtual packed extents for validate. The mapped spans were independently
 ; checked above and are never addressed through these virtual offsets.
 mov rax,[rsi+16]
 cmp dword [rsi+4],0
 jne .packed
 cmp dword [rsi+60],2
 je .extent
 add rax,rax
 jmp .extent
.packed:
 mov eax,[rsi+28]
 add eax,15
 and eax,-16
 mov ecx,[rsi+32]
 inc ecx
 and ecx,-2
 imul rax,rcx
 add rax,rax
.extent:
 mov [rsi+16],rax
 lea rdx,[rdx+rax+63]
 and rdx,-64
 add rsi,64
 dec ebp
 jnz .desc
 mov rax,rbx
 ret

