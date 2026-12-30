; Single-threaded inference. Parse the entire adapter before touching weights.
; The caller supplies a validated WBIN table and dense FP16 device pointers.
default rel
%ifndef GPU_EXE
extern wan_gpu_alloc, wan_gpu_free, wan_gpu_htod, wan_gpu_sync
extern wan_gpu_gemm_fp16, wan_gpu_lora_pack
extern wan_gpu_lora_hot_merge_fp16
%endif

section .rodata
; Strings followed by their WBIN block offsets.
lora_modules:
    db "self_attn.q",0,1,"self_attn.k",0,3,"self_attn.v",0,5,"self_attn.o",0,7
    db "cross_attn.q",0,13,"cross_attn.k",0,15,"cross_attn.v",0,17,"cross_attn.o",0,19
    db "ffn.0",0,23,"ffn.2",0,25
    db "attn1.to_q",0,1,"attn1.to_k",0,3,"attn1.to_v",0,5,"attn1.to_out.0",0,7
    db "attn2.to_q",0,13,"attn2.to_k",0,15,"attn2.to_v",0,17,"attn2.to_out.0",0,19
    db "ffn.net.0.proj",0,23,"ffn.net.2",0,25,0
lora_types: db "F16",0,0,"BF16",0,1,"F32",0,2,0
lora_fields: db "dtype",0,1,"shape",0,2,"data_offsets",0,4,0
lora_parts: db ".lora_down",0,0,".lora_up",0,32,".lora_A",0,0,".lora_B",0,32,".alpha",0,64,0
lora_meta: db "__metadata__",0
lora_base: db "base_model.model.",0
lora_transformer: db "transformer.",0
lora_diffusion: db "diffusion_model.",0
lora_unet: db "lora_unet_",0
lora_blocks: db "blocks.",0
lora_default: db ".default",0
lora_weight: db ".weight",0

section .bss
alignb 8
; Each group holds three descriptors (down, up, alpha).
; Descriptor: start offset, end offset, rows, columns, format, dimension count.
; Group tail: WBIN entry, device weight, padded rank, multiplier, presence bits.
lora_groups: resb 128*64*256
lora_ranges: resq 10*3*256
lora_args: resq 11
lora_raw: resq 1
lora_space: resq 1
lora_size: resq 1
lora_stack: resq 1
lora_scale: resd 1
lora_name: resb 512
; Collect identical grid shapes for the attention and two FFN projections.
alignb 32
lora_queues: resb 3*2560*64
lora_counts: resd 3

section .text
global gpu_lora:function
; rdi=file, rsi=bytes, rdx=WBIN, rcx=device table, xmm0=scale
gpu_lora:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r12,rdx
    mov [lora_stack],rsp
    call .finite
%ifdef GPU_EXE
    cmp qword [arg_synth],0
    je .scale
    movss xmm0,[unit]
    mov qword [morph_bytes],2560*64
.scale:
%endif
    movss [lora_scale],xmm0
    cmp rsi,8
    jb .bad
    sub rsi,8
    mov rax,[rdi]
    cmp rax,rsi
    jae .bad
    sub rsi,rax
    mov [lora_size],rsi
    lea rsi,[rdi+8]
    lea r15,[rsi+rax]
    mov r13,rcx
    lea rdi,[lora_groups]
    mov ecx,128*64*256/8
    xor eax,eax
    rep stosq
    mov ecx,[r12+64]
    dec ecx
    cmp ecx,17383
    ja .bad
    inc ecx
    lea rdx,[r12+128]
.index:
    mov eax,[rdx]
    sub eax,1000
    cmp eax,64*256
    jae .next
    mov edi,eax
    shl edi,7
    lea rbx,[lora_groups]
    add rbx,rdi
    mov [rbx+96],rdx
    mov rax,[r13+rax*8+8000]
    mov [rbx+104],rax
.next:
    add rdx,64
    dec ecx
    jnz .index
    mov al,'{'
    call .expect
    xor r14d,r14d
.tensor:
    call .string
    lea rdi,[lora_meta]
    call .prefix
    jnc .name
    cmp byte [r8],0
    jne .bad
    mov al,':'
    call .expect
    mov al,'{'
    call .expect
    call .peek
    cmp al,'}'
    je .end_object
.metadata:
    call .skip_string
    mov al,':'
    call .expect
    call .skip_string
    call .peek
    cmp al,','
    jne .end_object
    inc rsi
    jmp .metadata
.name:
    lea rdi,[lora_base]
    call .prefix
    lea rdi,[lora_transformer]
    call .prefix
    lea rdi,[lora_diffusion]
    call .prefix
    lea rdi,[lora_unet]
    call .prefix
    lea rdi,[lora_blocks]
    call .prefix
    jnc .bad
    xor ebx,ebx
    xor ecx,ecx
.layer:
    movzx eax,byte [r8]
    sub eax,'0'
    cmp eax,9
    ja .layer_end
    imul ebx,10
    add ebx,eax
    cmp ebx,256
    jae .bad
    inc r8
    inc ecx
    jmp .layer
.layer_end:
    test ecx,ecx
    jz .bad
    cmp byte [r8],'.'
    je .module
    cmp byte [r8],'_'
    jne .bad
.module:
    inc r8
    lea rdi,[lora_modules]
    call .lookup
    shl ebx,6
    add ebx,eax
    shl ebx,7
    lea rax,[lora_groups]
    add rbx,rax
    cmp qword [rbx+104],0
    je .bad
    lea rdi,[lora_parts]
    call .lookup
    lea rbp,[rbx+rax]
    shr eax,5
    bts [rbx+120],eax
    jc .bad
    cmp eax,2
    je .suffix
    lea rdi,[lora_default]
    call .prefix
    lea rdi,[lora_weight]
    call .prefix
    jnc .bad
.suffix:
    cmp byte [r8],0
    jne .bad
    mov al,':'
    call .expect
    mov al,'{'
    call .expect
    xor r12d,r12d
.field:
    call .string
    lea rdi,[lora_fields]
    call .lookup
    cmp byte [r8],0
    jne .bad
    test r12d,eax
    jnz .bad
    or r12d,eax
    mov r13d,eax
    mov al,':'
    call .expect
    cmp r13d,2
    je .shape
    ja .offsets
    call .string
    lea rdi,[lora_types]
    call .lookup
    cmp byte [r8],0
    jne .bad
    mov [rbp+24],eax
    jmp .delimiter
.shape:
    mov al,'['
    call .expect
    mov dword [rbp+16],1
    mov dword [rbp+20],1
    call .peek
    cmp al,']'
    je .close_array
    call .dimension
    mov [rbp+16],eax
    mov dword [rbp+28],1
    call .peek
    cmp al,']'
    je .close_array
    mov al,','
    call .expect
    call .dimension
    mov [rbp+20],eax
    mov dword [rbp+28],2
    jmp .close_array
.offsets:
    mov al,'['
    call .expect
    call .number
    mov [rbp],rax
    mov al,','
    call .expect
    call .number
    cmp rax,[lora_size]
    ja .bad
    mov [rbp+8],rax
.close_array:
    mov al,']'
    call .expect
.delimiter:
    call .peek
    cmp al,','
    jne .validate
    inc rsi
    jmp .field
.validate:
    cmp r12d,7
    jne .bad
    mov eax,[rbp+16]
    mov edx,[rbp+20]
    imul rax,rdx
    test rax,rax
    jz .bad
    cmp rbp,rbx
    je .matrix
    lea rcx,[rbx+64]
    cmp rbp,rcx
    jne .matrix
    cmp rax,1
    jne .bad
    jmp .bytes
.matrix:
    cmp dword [rbp+28],2
    jne .bad
.bytes:
    add rax,rax
    cmp dword [rbp+24],2
    jne .span
    add rax,rax
.span:
    add rax,[rbp]
    jc .bad
    cmp rax,[rbp+8]
    jne .bad
    ; Sort descriptor pointers by start, retaining both 64-bit offsets.
    cmp r14d,10*3*256
    jae .bad
    mov rax,[rbp]
    lea rdi,[lora_ranges]
    mov ecx,r14d
.insert:
    test ecx,ecx
    jz .store_range
    mov rdx,[rdi+rcx*8-8]
    cmp [rdx],rax
    jb .store_range
    mov [rdi+rcx*8],rdx
    dec ecx
    jmp .insert
.store_range:
    mov [rdi+rcx*8],rbp
    inc r14d
.end_object:
    mov al,'}'
    call .expect
    call .peek
    inc rsi
    cmp al,','
    je .tensor
    cmp al,'}'
    jne .bad
.pad:
    cmp rsi,r15
    je .parsed
    lodsb
    cmp al,' '
    jne .bad
    jmp .pad
.parsed:
    test r14d,r14d
    jz .bad
    ; The data section must be fully indexed without overlaps or holes.
    lea rdi,[lora_ranges]
    xor eax,eax
.range:
    mov rdx,[rdi]
    cmp rax,[rdx]
    jne .bad
    mov rax,[rdx+8]
    add rdi,8
    dec r14d
    jnz .range
    cmp rax,[lora_size]
    jne .bad
    xor r12d,r12d
    lea rbx,[lora_groups]
    lea r13,[rbx+128*64*256]
.check:
    mov eax,[rbx+120]
    test eax,eax
    jz .advance
    and eax,3
    cmp eax,3
    jne .bad
    mov rdx,[rbx+96]
    cmp dword [rdx+4],2
    je .dense_matrix
    cmp dword [rdx+4],3
    jne .bad
.dense_matrix:
    mov eax,[rbx+48]             ; M
    cmp eax,[rdx+28]
    jne .bad
    mov ecx,[rbx+20]             ; N
    cmp ecx,[rdx+32]
    jne .bad
    or eax,ecx
    test eax,7
    jnz .bad
    cmp eax,65536
    jae .bad
    mov eax,[rbx+16]             ; rank
    cmp eax,[rbx+52]
    jne .bad
    cmp eax,65536
    jae .bad
    movss xmm0,[lora_scale]
    test byte [rbx+120],4
    jz .factor
    mov rdi,[rbx+64]
    add rdi,r15
    cmp dword [rbx+88],2
    je .float
    movzx edx,word [rdi]
    cmp dword [rbx+88],1
    je .bf16
    movd xmm1,edx
    vcvtph2ps xmm1,xmm1
    jmp .alpha
.bf16:
    shl edx,16
    movd xmm1,edx
    jmp .alpha
.float:
    movss xmm1,[rdi]
.alpha:
    mulss xmm0,xmm1
    cvtsi2ss xmm1,eax
    divss xmm0,xmm1
    call .finite
.factor:
    movss [rbx+116],xmm0
%ifdef GPU_EXE
    cmp qword [arg_synth],0
    je .ordinary
    ; A multiple of 16 with bit 4 set keeps lora_pack in NN layout.
    add eax,15
    and eax,-16
    or eax,16
    jmp .padded
.ordinary:
%endif
    add eax,7
    and eax,-8
.padded:
    mov [rbx+112],eax
    mov edx,[rbx+48]
    add edx,ecx
    imul rdx,rax
    cmp rdx,0x7fffffff
    ja .bad
    lea rax,[rdx*2]
    lea rax,[rax+rcx*4]
%ifdef GPU_EXE
    cmp qword [arg_synth],0
    je .peak
    add [morph_bytes],rax
.peak:
%endif
    cmp r12,rax
    cmovb r12,rax
.advance:
    add rbx,128
    cmp rbx,r13
    jb .check
    lea rdi,[lora_raw]
    mov rsi,[lora_size]
    call wan_gpu_alloc
    test eax,eax
    jnz .done
    lea rdi,[lora_space]
    mov esi,3*2560*64
    cmp rsi,r12
    cmovb rsi,r12
%ifdef GPU_EXE
    cmp qword [arg_synth],0
    cmovne rsi,[morph_bytes]
%endif
    call wan_gpu_alloc
    test eax,eax
    jnz .free_raw
    mov rdi,[lora_raw]
    mov rsi,r15
    mov rdx,[lora_size]
    call wan_gpu_htod
    test eax,eax
    jnz .cleanup
    lea rbx,[lora_groups]
    lea rbp,[lora_args]
%ifdef GPU_EXE
    cmp qword [arg_synth],0
    je .normal
    call morph_pack
    xor eax,eax
    jmp .done
.normal:
%endif
    mov qword [lora_counts],0
    mov dword [lora_counts+8],0
%ifdef GPU_EXE
    call now
    mov [rsp],rax
%endif
.merge:
    cmp byte [rbx+120],0
    je .skip
    mov rax,[lora_raw]
    mov rdx,rax
    add rax,[rbx+32]
    add rdx,[rbx]
    mov [rbp],rax
    mov [rbp+8],rdx
    mov rax,[lora_space]
    mov [rbp+16],rax
    mov eax,[rbx+48]
    mov [rbp+24],rax
    mov ecx,[rbx+20]
    mov [rbp+32],rcx
    mov edx,[rbx+16]
    mov [rbp+40],rdx
    mov edx,[rbx+112]
    mov [rbp+48],rdx
    add eax,ecx
    imul eax,edx
    mov r12d,eax
    mov edx,[rbx+56]
    mov [rbp+56],rdx
    mov edx,[rbx+24]
    mov [rbp+64],rdx
    mov edx,[rbx+116]
    mov [rbp+72],rdx
    mov edx,[rbp+24]
    or edx,[rbp+32]
    test edx,63
    jnz .pack
    test dword [rbp+40],15
    jnz .pack
    mov rdx,[rbp]
    or rdx,[rbp+8]
    test edx,15
    jnz .pack
    mov edx,[rbp+56]
    cmp edx,[rbp+64]
    jne .pack
    test edx,edx
    jz .hot
    cmp edx,1
    jne .pack
.hot:
    mov rax,[rbx+104]
    mov [rbp+16],rax
    mov rax,[rbp+72]
    mov [rbp+48],rax
    lea rdi,[lora_queues]
    lea rdx,[lora_counts]
    mov ecx,3
.find:
    cmp dword [rdx],0
    je .enqueue
    mov eax,[rbp+24]
    cmp eax,[rdi+24]
    jne .next_shape
    mov eax,[rbp+32]
    cmp eax,[rdi+32]
    je .enqueue
.next_shape:
    add rdi,2560*64
    add rdx,4
    dec ecx
    jnz .find
    ; Additional shapes are still valid for a single matrix.
    mov rdi,rbp
    mov esi,[rbp+32]
    shr esi,6
    mov edx,[rbp+24]
    shr edx,6
    mov ecx,1
    call wan_gpu_lora_hot_merge_fp16
    test eax,eax
    jnz .cleanup
    jmp .skip
.enqueue:
    mov eax,[rdx]
    cmp eax,2560
    jae .cleanup_error
    inc dword [rdx]
    shl eax,6
    add rdi,rax
    mov rsi,rbp
    mov ecx,8
    rep movsq
    jmp .skip
.cleanup_error:
    mov eax,1
    jmp .cleanup
.pack:
    mov rdi,rbp
    lea esi,[rax+255]
    shr esi,8
    mov edx,1
    mov ecx,1
    call wan_gpu_lora_pack
    test eax,eax
    jnz .cleanup
    mov rax,[rbp+16]
    mov [rbp],rax
    lea rcx,[rax+r12*2]
    mov [rbp+72],rcx
    mov rcx,[rbp+48]
    mov [rbp+40],rcx
    imul rcx,[rbp+24]
    lea rcx,[rax+rcx*2]
    mov [rbp+8],rcx
    mov rax,[rbx+104]
    mov [rbp+16],rax
    mov [rbp+80],rax
    mov qword [rbp+48],0         ; NN
    mov qword [rbp+56],8         ; multiply by gate and add residual
    mov eax,[rbp+24]
    or eax,[rbp+32]
    test eax,127
    jnz .general
    test dword [rbp+40],31
    jnz .general
    mov qword [rbp+48],1
    mov qword [rbp+56],128
    mov eax,[rbx+116]
    mov [rbp+72],rax
.general:
    mov qword [rbp+64],0
    mov rdi,rbp
    mov esi,[rbp+32]
    add esi,127
    shr esi,7
    mov edx,[rbp+24]
    add edx,127
    shr edx,7
    mov ecx,1
    call wan_gpu_gemm_fp16
    test eax,eax
    jnz .cleanup
.skip:
    add rbx,128
    cmp rbx,r13
    jb .merge
    lea r14,[lora_counts]
    lea r15,[lora_queues]
    xor ebx,ebx
.group:
    mov edx,[r14]
    test edx,edx
    jz .merged
    shl edx,6
    mov rdi,[lora_space]
    add rdi,rbx
    mov rsi,r15
    call wan_gpu_htod
    test eax,eax
    jnz .cleanup
    mov rax,[lora_space]
    add rax,rbx
    mov [rbp],rax
    mov qword [rbp+16],0
    mov rdi,rbp
    mov esi,[r15+32]
    shr esi,6
    mov edx,[r15+24]
    shr edx,6
    mov ecx,[r14]
    call wan_gpu_lora_hot_merge_fp16
    test eax,eax
    jnz .cleanup
    add r15,2560*64
    add r14,4
    add ebx,2560*64
    cmp ebx,3*2560*64
    jb .group
.merged:
    call wan_gpu_sync
%ifdef GPU_EXE
    test eax,eax
    jnz .cleanup
    call now
    sub rax,[rsp]
    address rsi,t_apply
    call report
    xor eax,eax
%endif
.cleanup:
    mov ebx,eax
    mov rdi,[lora_space]
    call wan_gpu_free
    or eax,ebx
.free_raw:
    mov ebx,eax
    mov rdi,[lora_raw]
    call wan_gpu_free
    or eax,ebx
.done:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
.bad:
    mov rsp,[lora_stack]
    mov eax,-1
    jmp .done

.finite:
    movd edx,xmm0
    and edx,0x7f800000
    cmp edx,0x7f800000
    je .bad
    ret

; Bounded JSON lexer. Metadata values may contain escaped quotes.
.peek:
    cmp rsi,r15
    jae .bad
    mov al,[rsi]
    cmp al,' '
    je .space
    cmp al,9
    je .space
    cmp al,10
    je .space
    cmp al,13
    jne .return
.space:
    inc rsi
    jmp .peek
.expect:
    mov dl,al
    call .peek
    cmp al,dl
    jne .bad
    inc rsi
    ret
.skip_string:
    mov al,'"'
    call .expect
.skip_byte:
    cmp rsi,r15
    jae .bad
    lodsb
    cmp al,'"'
    je .return
    cmp al,92
    jne .skip_byte
    inc rsi
    jmp .skip_byte
.string:
    mov al,'"'
    call .expect
    lea r8,[lora_name]
    xor ecx,ecx
.char:
    cmp rsi,r15
    jae .bad
    lodsb
    cmp al,'"'
    je .terminate
    cmp al,32
    jb .bad
    cmp ecx,511
    jae .bad
    mov [r8+rcx],al
    inc ecx
    jmp .char
.terminate:
    mov byte [r8+rcx],0
    ret
.dimension:
    call .number
    cmp rax,0x7fffffff
    ja .bad
    ret
.number:
    call .peek
    xor eax,eax
    xor ecx,ecx
.digit:
    cmp rsi,r15
    jae .bad
    movzx edx,byte [rsi]
    sub edx,'0'
    cmp edx,9
    ja .number_end
    imul rax,10
    jo .bad
    add rax,rdx
    jo .bad
    inc rsi
    inc ecx
    jmp .digit
.number_end:
    test ecx,ecx
    jz .bad
.return:
    ret

; Match a prefix of r8, accepting flattened ComfyUI separators.
.prefix:
    xor ecx,ecx
.compare:
    mov al,[rdi+rcx]
    test al,al
    jz .matched
    cmp al,[r8+rcx]
    je .equal
    cmp al,'.'
    jne .miss
    cmp byte [r8+rcx],'_'
    jne .miss
.equal:
    inc ecx
    jmp .compare
.matched:
    add r8,rcx
    stc
    ret
.miss:
    clc
    ret
.lookup:
    cmp byte [rdi],0
    je .bad
    call .prefix
    jc .found
.scan:
    inc rdi
    cmp byte [rdi-1],0
    jne .scan
    inc rdi
    jmp .lookup
.found:
    movzx eax,byte [rdi+rcx+1]
    ret
%ifdef GPU_EXE
section .bss
morph_bytes: resq 1
morph_count: resd 1
morph_delta: resd 1
lora_cur_scale: resd 1
morph_gate: resd 65536
section .rodata
morph_steps: dd 20.0
morph_eps: dd 0.01
section .text

; Reserve the descriptor prefix once. Each tail holds its own packed B,A,gate.
morph_pack:
 save
 mov r14,[lora_space]
 add r14,2560*64
 lea r15,[lora_queues]
.next:
 cmp byte [rbx+120],0
 je .skip
 mov rax,[lora_raw]
 mov rdx,rax
 add rax,[rbx+32]
 add rdx,[rbx]
 mov [rbp],rax
 mov [rbp+8],rdx
 mov [rbp+16],r14
 mov eax,[rbx+48]
 mov [rbp+24],rax
 mov ecx,[rbx+20]
 mov [rbp+32],rcx
 add eax,ecx
 imul eax,[rbx+112]
 mov r12d,eax
 lea esi,[rax+255]
 shr esi,8
 mov eax,[rbx+16]
 mov [rbp+40],rax
 mov eax,[rbx+112]
 mov [rbp+48],rax
 mov eax,[rbx+56]
 mov [rbp+56],rax
 mov eax,[rbx+24]
 mov [rbp+64],rax
 mov eax,[rbx+116]
 mov [rbp+72],rax
 mov rdi,rbp
 mov edx,1
 mov ecx,1
 checked wan_gpu_lora_pack
 mov [r15],r14
 mov eax,[rbx+112]
 mov [r15+40],rax
 imul eax,[rbx+48]
 lea rax,[r14+rax*2]
 mov [r15+8],rax
 mov rax,[rbx+104]
 mov [r15+16],rax
 mov rax,[rbp+24]
 mov [r15+24],rax
 mov rcx,[rbp+32]
 mov [r15+32],rcx
 mov eax,[rbx+116]
 mov [r15+52],eax
 mov rax,[rbx+96]
 mov eax,[rax]
 mov [r15+60],eax
 lea r14,[r14+r12*2]
 lea r14,[r14+rcx*4]
 add r15,64
 inc dword [morph_count]
.skip:
 add rbx,128
 cmp rbx,r13
 jb .next
 mov rdi,[lora_space]
 lea rsi,[lora_queues]
 mov edx,[morph_count]
 shl edx,6
 checked wan_gpu_htod
 restore

gpu_lora_morph:
 save
 mulss xmm0,[morph_steps]
 roundss xmm0,xmm0,0
 divss xmm0,[morph_steps]
 movd r15d,xmm0
 subss xmm0,[lora_cur_scale]
 movss [morph_delta],xmm0
 movd eax,xmm0
 and eax,0x7fffffff
 cmp eax,[morph_eps]
 jb .done
 lea rbx,[lora_queues]
 mov ecx,[morph_count]
.scale:
 movss xmm0,[rbx+52]
 mulss xmm0,[morph_delta]
 movss [rbx+48],xmm0
 add rbx,64
 dec ecx
 jnz .scale
 mov rdi,[lora_space]
 lea rsi,[lora_queues]
 mov edx,[morph_count]
 shl edx,6
 checked wan_gpu_htod
 xor r12d,r12d
 lea rbx,[lora_queues]
 lea rbp,[lora_args]
.next:
 mov esi,[rbx+32]
 mov edx,[rbx+24]
 mov eax,esi
 or eax,edx
 test eax,63
 jnz .small
 mov eax,r12d
 shl eax,6
 add rax,[lora_space]
 mov [rbp],rax
 mov qword [rbp+16],0
 mov rdi,rbp
 shr esi,6
 shr edx,6
 mov ecx,1
 checked wan_gpu_lora_hot_merge_fp16
 jmp .advance
.small:
 ; The hot kernel has no boundary predicates. Reuse the NN gate for tails.
 mov rsi,rbx
 mov rdi,rbp
 mov ecx,6
 rep movsq
 mov qword [rbp+48],0
 mov qword [rbp+56],8
 mov qword [rbp+64],0
 mov rax,[rbx+16]
 mov [rbp+80],rax
 mov eax,[rbx+40]
 imul eax,[rbx+32]
 add rax,rax
 add rax,[rbx+8]
 mov [rbp+72],rax
 lea rdi,[morph_gate]
 mov ecx,[rbx+32]
 mov eax,[rbx+48]
 rep stosd
 mov rdi,[rbp+72]
 lea rsi,[morph_gate]
 imul edx,[rbx+32],4
 checked wan_gpu_htod
 mov rdi,rbp
 mov esi,[rbx+32]
 add esi,127
 shr esi,7
 mov edx,[rbx+24]
 add edx,127
 shr edx,7
 mov ecx,1
 checked wan_gpu_gemm_fp16
.advance:
 ; Keep an optional W8A8 projection coherent with the FP16 master.
 mov ebp,[rbx+60]
 with_table quant_w, cmp qword [tbl+rbp*8],0
 je .next_weight
 gpu quant_act_per_row_s8,[rbx+24],1,1,[rbx+16],slot_at(quant_w,rbp*8),slot_at(scale_w,rbp*8),[rbx+32]
.next_weight:
 lea rbp,[lora_args]
 add rbx,64
 inc r12d
 cmp r12d,[morph_count]
 jb .next
 mov [lora_cur_scale],r15d
.done:
 restore
%endif
