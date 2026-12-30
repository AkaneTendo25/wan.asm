; Slot arrays are consumed at
; launch, so the host can reuse them without synchronizing each layer.
section .bss
alignb 8
slots: resq 16
dit_stream: resq 1
dit_graph: resq 1
dit_graph_exec: resq 4             ; [CFG branch][X-Ray off/on]
dit_key: resd 6
xray_map_dev: resq 1
xray_hist_dev: resq 1
xray_tok_dev: resq 1
g_weights: resq 17400
quant_w: resq 17400
amax_w: resq 17400
upload_amax: resq 1
upload_pass: resq 1
scale_w: resq 17400
dit_arenas: resq 3
staging_device: resq 1
scratch_device: resq 1
upload_bytes: resq 1
stage_bytes: resq 1
scratch_bytes: resq 1
int_dst: resq 1
scale_dst: resq 1
scale_src: resq 1
chunk_scale: resq 1
mat_size: resq 1
panel_stride: resd 1
chunk_rows: resd 1
upload_int: resd 1
dit_loaded: resd 1
dz: resq 1
dx0: resq 1
dnoise: resq 1
dtext: resq 1
dctx: resq 1
kv_cache: resq 1
ck: resq 1
cv: resq 1
g_dx: resq 1
initial: resq 1
normed: resq 1
g_dq: resq 1
dk: resq 1
dv: resq 1
ffn: resq 1
att_lse: resq 1
work: resq 1
dtimes: resq 1
de: resq 1
proj: resq 1
modulation: resq 1
rope_cos: resq 1
rope_sin: resq 1
aq: resq 1
ascale: resq 1
smooth: resq 1
sq: resq 1
sk: resq 1
scaleq: resq 1
scalek: resq 1
saved: resq 1
next_noise: resq 1
modptr: resq 6
time_table: resq 1024
g_mode: resd 1
sigma: resd 1
dt_step: resd 1
pairs: resd 1
halfhd: resd 1
halffreq: resd 1
att_scale: resd 1
context_count: resd 1
smooth_grid: resd 1
skip_now: resd 1
skipped: resd 1
cache_ratio: resd 2
cache_error: resd 1
section .rodata
t_resident: db "dit_upload_resident_kib=",0
t_peak: db "dit_upload_peak_kib=",0
section .text

%macro device_buf 2-3 1
 mov esi,%2
 mov eax,%3
 imul rsi,rax
 jo fatal
 address rdi,%1
 checked wan_gpu_alloc
%endmacro

; Launch kernel, x extent, x divisor, y grid, then the PTX slots.
%macro gpu 5-*
 mov esi,%2
%if %3 > 1
 add esi,%3-1
 shr esi,__?ilog2e?__(%3)
%endif
 mov edx,%4
 mov ecx,1
%ifdef WIN64
 lea r11,[slots]
%endif
 %xdefine %%name wan_gpu_%1
 %rotate 4
 %assign %%offset 0
 %rep %0-4
 mov rax,%1
 mov [slots+%%offset],rax
 %assign %%offset %%offset+8
 %rotate 1
 %endrep
 address rdi,slots
 checked %%name
%endmacro

; r15 validated WBIN, r13 tensor directory, r12 persistent arena bases
; (vectors, dense, quantized). Plan offsets in the directory, then relocate once.
%define STAGE_LIMIT (64 << 20)
%macro append_tensor 3
 mov rax,[%1]
 mov [%2],rax
 add rax,%3
 jc fatal
 add rax,255
 jc fatal
 and rax,-256
 mov [%1],rax
%endmacro

upload_model:
 save
 mov qword [stage_bytes],0
 mov qword [scratch_bytes],0
 mov dword [upload_int],0
 address_op cmp,r13,g_weights
 jne .plan
 mov rax,[arg_mxfp4]
 or rax,[arg_qlora_nvfp4]
 jz .w8
 mov dword [upload_int],2
 jmp .plan
.w8:
 cmp qword [arg_w8a8],0
 je .plan
 inc dword [upload_int]
 cmp qword [arg_lora],0
 jne .plan
 cmp qword [arg_train],0
 jne .plan
 inc dword [upload_int]          ; 2 = no dense block weights
.plan:
 lea r14,[r15+128]
 mov ebx,[r15+64]
.size:
 mov ebp,[r14]
 cmp ebp,17399
 ja fatal
 mov rdx,[r14+16]
 address_op cmp,r15,st_header
 jne .layout
 ; Raw matrices and non-float vectors share one staging allocation.
 mov rax,rdx
 cmp dword [r14+4],0
 jne .raw_matrix
 cmp dword [r14+60],2
 je .layout
 shr rax,1
 jmp .raw_size
.raw_matrix:
 mov eax,[r14+28]
 mov ecx,[r14+32]
 imul rax,rcx
 add rax,rax
 cmp dword [r14+60],2
 jne .raw_size
 add rax,rax
.raw_size:
 mov ecx,STAGE_LIMIT
 cmp rax,rcx
 cmova rax,rcx
 cmp rax,[stage_bytes]
 jbe .layout
 mov [stage_bytes],rax
.layout:
 cmp dword [r14+4],0
 jne .matrix
 append_tensor r12,r13+rbp*8,rdx
 jmp .advance
.matrix:
 address_op cmp,r15,st_header
 je .elements
 cmp dword [r14+4],4
 jae .elements
 cmp dword [r14+4],1
 je fatal
 mov eax,STAGE_LIMIT
 cmp rdx,rax
 cmova rdx,rax
 cmp rdx,[stage_bytes]
 jbe .elements
 mov [stage_bytes],rdx
.elements:
 mov edx,[r14+28]
 mov ecx,[r14+32]
 imul rdx,rcx
 cmp rdx,0x3fffffff
 ja fatal
 cmp ebp,1000
 jb .dense
 cmp dword [upload_int],0
 je .dense
 cmp qword [arg_qlora_nvfp4],0
 je .check_mx
 cmp dword [r14+4],3
 je nv_incompatible
 jmp .fp4_layout
.check_mx:
 cmp qword [arg_mxfp4],0
 je .int8
 cmp dword [r14+4],3
 je mx_incompatible
.fp4_layout:
 ; One contiguous allocation per matrix, matching the WBIN payload.
 add ecx,63
 shr ecx,6
 mov eax,[r14+28]
 imul rcx,rax
 imul rsi,rcx,34
 cmp qword [arg_qlora_nvfp4],0
 je .fp4
 lea rsi,[rsi+rcx*2+4]
 lea rax,[rsi-4]
 add rax,[r12+16]
 with_table amax_w, mov [tbl+rbp*8],rax
.fp4:
 with_table quant_w, append_tensor r12+16,tbl+rbp*8,rsi
 shl rcx,5
 with_table quant_w, add rcx,[tbl+rbp*8]
 with_table scale_w, mov [tbl+rbp*8],rcx
 cmp dword [r14+4],4
 jae .advance
 jmp .scratch
.int8:
 with_table quant_w, append_tensor r12+16,tbl+rbp*8,rdx
 mov ecx,[r14+28]
 shl rcx,2
 with_table scale_w, append_tensor r12+16,tbl+rbp*8,rcx
 cmp dword [upload_int],2
 jne .dense
 cmp dword [r14+4],3
 je .advance
.scratch:
 add rdx,rdx
 mov eax,STAGE_LIMIT
 cmp rdx,rax
 cmova rdx,rax
 cmp rdx,[scratch_bytes]
 jbe .advance
 mov [scratch_bytes],rdx
 jmp .advance
.dense:
 add rdx,rdx
 append_tensor r12+8,r13+rbp*8,rdx
.advance:
 add r14,64
 dec ebx
 jnz .size

%macro alloc_arena 2
 mov rsi,[%2]
 test rsi,rsi
 jz %%empty
 lea rdi,[%1]
 checked wan_gpu_alloc
%%empty:
%endmacro
 ; Capture requested bytes before replacing arena sizes with device bases.
 mov rbp,[r12]
 add rbp,[r12+8]
 add rbp,[r12+16]
 mov [upload_bytes],rbp
 alloc_arena r12,r12
 alloc_arena r12+8,r12+8
 alloc_arena r12+16,r12+16
 alloc_arena staging_device,stage_bytes
 alloc_arena scratch_device,scratch_bytes
 lea r14,[r15+128]
 mov ebx,[r15+64]
.next:
 mov ebp,[r14]
 cmp dword [r14+4],0
 jne .packed
 mov rdi,[r12]
 add rdi,[r13+rbp*8]
 mov [r13+rbp*8],rdi
 mov rsi,[r14+8]
 add rsi,r15
 mov rdx,[r14+16]
 address_op cmp,r15,st_header
 jne .copy
 mov rsi,[r14+52]
 cmp dword [r14+60],2
 je .copy
 mov rax,rdi
 xor r8d,r8d
 xor r9d,r9d
 jmp .stream
.copy:
 checked wan_gpu_htod
 jmp .done
.packed:
 xor r8d,r8d
 xor r9d,r9d
 cmp ebp,1000
 jb .half
 cmp dword [upload_int],0
 je .half
 mov r8,[r12+16]
 mov r9,r8
 with_table quant_w, add r8,[tbl+rbp*8]
 with_table scale_w, add r9,[tbl+rbp*8]
 with_table quant_w, mov [tbl+rbp*8],r8
 with_table scale_w, mov [tbl+rbp*8],r9
 cmp dword [upload_int],2
 jne .half
 cmp qword [arg_qlora_nvfp4],0
 je .packed_base
 mov rax,[r12+16]
 with_table amax_w, add [tbl+rbp*8],rax
.packed_base:
 xor eax,eax
 cmp dword [r14+4],4
 jb .stream
 mov [r13+rbp*8],rax
 mov rdi,r8
 mov rsi,[r14+8]
 add rsi,r15
 mov rdx,[r14+16]
 jmp .copy
.half:
 mov rax,[r12+8]
 add rax,[r13+rbp*8]
.stream:
 mov [r13+rbp*8],rax
 test rax,rax
 jnz .single
 cmp qword [arg_qlora_nvfp4],0
 je .single
 ; Replay the mapped source after reducing amax over every chunk.
 with_table amax_w, mov rdi,[tbl+rbp*8]
 mov [upload_amax],rdi
 xor esi,esi
 mov edx,1
 checked wan_gpu_memset32
 mov qword [upload_pass],2
.pass:
 xor eax,eax
 with_table quant_w, mov r8,[tbl+rbp*8]
 with_table scale_w, mov r9,[tbl+rbp*8]
 call stream_matrix
 cmp qword [upload_pass],0
 je .done
 mov qword [upload_pass],0
 jmp .pass
.single:
 call stream_matrix
.done:
 add r14,64
 dec ebx
 jnz .next
%macro release_buffer 1
 mov rdi,[%1]
 test rdi,rdi
 jz %%done
 checked wan_gpu_free
 mov qword [%1],0
%%done:
%endmacro
 release_buffer scratch_device
 release_buffer staging_device
 address_op cmp,r13,g_weights
 jne .return
 mov rax,[upload_bytes]
 shr rax,10
 address rsi,t_resident
 call report
 mov rax,[upload_bytes]
 add rax,[stage_bytes]
 add rax,[scratch_bytes]
 shr rax,10
 address rsi,t_peak
 call report
.return:
 restore

; rax dense target (optional), r8/r9 INT8 and scale targets (optional).
; Panels are contiguous groups of 16 rows. Only the last group can be
; partial. INT8 scales follow all panels, then unused CPU corrections.
stream_matrix:
 save
 mov r13,rax
 mov [int_dst],r8
 mov [scale_dst],r9
 address_op cmp,r15,st_header
 jne .panels
 mov r12,[r14+52]
 mov ebx,[r14+28]
 mov ecx,[r14+32]
 cmp dword [r14+4],0
 jne .raw
 ; Treat FP32 vector destinations as a flat sequence of single elements.
 mov rbx,[r14+16]
 shr rbx,2
 cmp rbx,0x7fffffff
 ja fatal
 mov ecx,1
.raw:
 add ecx,ecx
 cmp dword [r14+60],2
 jne .stride
 add ecx,ecx
.stride:
 mov [panel_stride],ecx
 mov eax,STAGE_LIMIT
 xor edx,edx
 div ecx
 mov [chunk_rows],eax
 jmp .chunk
.panels:
 mov r12,[r14+8]
 add r12,r15
 mov ecx,[r14+32]
 cmp dword [r14+4],3
 je .int8
 inc ecx
 and ecx,-2
 add ecx,ecx
 mov [panel_stride],ecx
 jmp .limit
.int8:
 add ecx,3
 and ecx,-4
 mov [panel_stride],ecx
 mov eax,[r14+28]
 add rax,15
 and rax,-16
 imul rax,rcx
 add rax,r12
 mov [scale_src],rax
 add ecx,4                     ; room for scales when dequantizing
.limit:
 mov eax,STAGE_LIMIT
 xor edx,edx
 div ecx
 and eax,-16
 jz fatal
 mov [chunk_rows],eax
 mov ebx,[r14+28]
.chunk:
 mov ebp,[chunk_rows]
 cmp ebp,ebx
 cmova ebp,ebx
 lea edx,[rbp+15]
 and edx,-16
 address_op cmp,r15,st_header
 cmove edx,ebp
 imul edx,[panel_stride]
 mov rdi,[staging_device]
 lea rax,[rdi+rdx]
 mov [chunk_scale],rax
 mov rsi,r12
 add r12,rdx
 checked wan_gpu_htod
 address_op cmp,r15,st_header
 jne .panel
 mov eax,[r14+32]
 cmp dword [r14+4],0
 jne .rows
 mov eax,1
.rows:
 imul eax,ebp
 mov [mat_size],rax
 mov r8,r13
 test r8,r8
 cmovz r8,[scratch_device]
 gpu cast_weights,[mat_size],256,1,[staging_device],r8,[mat_size],[r14+60],[r14+4]
 cmp dword [r14+4],0
 jne .quant
 lea r13,[r13+rbp*4]
 jmp .next
.panel:
 cmp dword [r14+4],3
 jne .unpack
 mov rdi,[scale_dst]
 test rdi,rdi
 cmovz rdi,[chunk_scale]
 mov [chunk_scale],rdi
 mov rsi,[scale_src]
 lea rdx,[rbp*4]
 add [scale_src],rdx
 checked wan_gpu_htod
.unpack:
 mov eax,[r14+32]
 imul eax,ebp
 mov [mat_size],rax
 mov r8,r13
 test r8,r8
 jnz .launch
 cmp dword [r14+4],2
 jne .launch
 mov r8,[scratch_device]
.launch:
 gpu unpack_weights,[mat_size],256,1,[staging_device],r8,[mat_size],[r14+32],[r14+4],[chunk_scale],[int_dst]
.quant:
 test r13,r13
 jnz .dense
 cmp dword [r14+4],3
 je .advance
 cmp qword [arg_qlora_nvfp4],0
 jne .fp4
 cmp qword [arg_mxfp4],0
 je .s8
.fp4:
 mov r9d,[r14+32]
 add r9d,63
 shr r9d,6
 add r9d,r9d
 cmp qword [arg_qlora_nvfp4],0
 je .mx
 gpu quant_act_nvfp4,ebp,1,r9d,[scratch_device],[int_dst],[scale_dst],[r14+32],[upload_amax],[upload_pass]
 jmp .offset
.mx:
 gpu quant_act_mxfp4,ebp,1,r9d,[scratch_device],[int_dst],[scale_dst],[r14+32]
.offset:
 mov eax,[r14+32]
 add eax,63
 shr eax,6
 imul eax,ebp
 lea rcx,[rax*2]
 cmp qword [arg_qlora_nvfp4],0
 je .scales
 add rcx,rcx
.scales:
 add [scale_dst],rcx
 shl rax,5
 add [int_dst],rax
 jmp .next
.s8:
 gpu quant_act_per_row_s8,ebp,1,1,[scratch_device],[int_dst],[scale_dst],[r14+32]
 jmp .advance
.dense:
 mov rax,[mat_size]
 lea r13,[r13+rax*2]
.advance:
 cmp qword [int_dst],0
 je .next
 mov rax,[mat_size]
 add [int_dst],rax
 lea rax,[rbp*4]
 add [scale_dst],rax
.next:
 sub ebx,ebp
 jnz .chunk
 restore

prepare_gpu:
 save
 device_buf dz,[latent_count],4
 mov rdi,[dz]
 mov rsi,[latent]
 mov edx,[latent_count]
 shl rdx,2
 checked wan_gpu_htod
 restore

prepare_dit:
 save
 ; A new arena changes captured addresses even for identical dimensions.
 call dit_cleanup
 ; Clamp to the last layer for small models.
 mov ecx,[layers]
 dec ecx
 cmp [xray_block],ecx
 jbe .block_ok
 mov [xray_block],ecx
.block_ok:
 cmp qword [arg_cuda_graph],0
 je .stream_ready
 lea rdi,[dit_stream]
 mov esi,1
 checked wan_gpu_stream_create
.stream_ready:
 cmp dword [dit_loaded],0
 jne .buffers
 mov r15,[weight_map]
 address r12,dit_arenas
 address r13,g_weights
 call upload_model
 ; The exporter stores time weights as plain FP32 matrices.
%macro time_weight 3
 mov ebx,[%2]
 imul ebx,[%3]
 jo fatal
 mov r14,[g_weights+8*%1]
 device_buf g_weights+8*%1,ebx,2
 gpu f32_to_f16,ebx,256,1,r14,[g_weights+8*%1],rbx
%endmacro
 time_weight 6,dim,freq
 time_weight 8,dim,dim
 time_weight 10,sixdim,dim
 mov rsi,[arg_lora]
 test rsi,rsi
 jz .quant
 call map_file
 mov r14,rax
 mov rbx,rdx
 checked wan_gpu_sync
 measure begin
 mov rdi,r14
 mov rsi,rbx
 mov rdx,r15
 address rcx,g_weights
 movss xmm0,[adapter_scale]
 checked gpu_lora
 checked wan_gpu_sync
 measure t_merge
.quant:
 mov dword [dit_loaded],1
 cmp dword [upload_int],1
 jne .buffers
 lea r14,[r15+128]
 mov ebx,[r15+64]
.quantize:
 mov ebp,[r14]
 with_table quant_w, cmp qword [tbl+rbp*8],0
 je .advance
 cmp dword [r14+4],3
 jne .pack
 cmp qword [arg_lora],0
 je .advance
.pack:
 gpu quant_act_per_row_s8,[r14+28],1,1,slot_at(g_weights,rbp*8),slot_at(quant_w,rbp*8),slot_at(scale_w,rbp*8),[r14+32]
.advance:
 add r14,64
 dec ebx
 jnz .quantize
.buffers:
 mov eax,[hd]
 cvtsi2ss xmm0,eax
 sqrtss xmm0,xmm0
 movss xmm1,[unit]
 divss xmm1,xmm0
 movss [att_scale],xmm1
 shr eax,1
 mov [halfhd],eax
 mov eax,[elements]
 shr eax,1
 mov [pairs],eax
 mov eax,[freq]
 shr eax,1
 mov [halffreq],eax
 mov eax,[dim]
 shr eax,4
 mov [smooth_grid],eax
 mov eax,[length]
 imul eax,[dim]
 mov [context_count],eax
 mov ebx,[latent_count]
 cmp ebx,[freq]
 cmovb ebx,[freq]
 device_buf dx0,ebx,4
 device_buf g_dx,[elements],2
 device_buf initial,[elements],2
 device_buf saved,[elements],8
 device_buf normed,[elements],2
 device_buf g_dq,[elements],2
 device_buf dk,[elements],2
 device_buf dv,[elements],2
 device_buf att_lse,[elements],1
 device_buf de,[dim],4
 device_buf proj,[sixdim],4
 device_buf modulation,[sixdim],4
 device_buf dctx,[context_count],2
 imul ebx,[layers],2
 device_buf kv_cache,[stride_kv],ebx
 mov ebx,[seq]
 cmp ebx,[length]
 cmovb ebx,[length]
 mov ebp,[hidden]
 cmp ebp,[dim]
 cmovb ebp,[dim]
 cmp qword [arg_mxfp4],0
 je .size_ready
 add ebp,63
 and ebp,-64
.size_ready:
 imul ebp,ebx
 jo fatal
 device_buf ffn,ebp,2
 cmp qword [arg_mxfp4],0
 je .s8_buffers
 shr ebp,1
 device_buf aq,ebp
 shr ebp,4
 device_buf ascale,ebp
 jmp .att_buffers
.s8_buffers:
 device_buf aq,ebp
 device_buf ascale,ebx,4
.att_buffers:
 device_buf smooth,[elements],2
 device_buf sq,[elements]
 device_buf sk,[elements]
 device_buf scaleq,[elements]
 device_buf scalek,[elements]
 mov ebx,[textdim]
 imul ebx,[length]
 jo fatal
 mov [text_count],ebx
 device_buf dtext,ebx,4
 cmp ebx,[latent_count]
 cmovb ebx,[latent_count]
 cmp ebx,[freq]
 cmovb ebx,[freq]
 cmp ebx,[dim]
 cmovb ebx,[dim]
 device_buf work,ebx,4
 xor ebx,ebx
.ptrs:
 mov eax,[dim]
 imul eax,ebx
 shl eax,2
 add rax,[modulation]
 with_table modptr, mov [tbl+rbx*8],rax
 inc ebx
 cmp ebx,6
 jb .ptrs
 ; All scalar times and optional DMD noise are staged before sampling.
 xor ebx,ebx
.times:
 with_table step_times, cvtss2sd xmm0,[tbl+rbx*4]
 with_table time_table, movsd [tbl+rbx*8],xmm0
 inc ebx
 cmp ebx,[steps]
 jb .times
 device_buf dtimes,[steps],8
 mov rdi,[dtimes]
 address rsi,time_table
 imul edx,[steps],8
 checked wan_gpu_htod
 cmp qword [arg_dmd],0
 je .tables
 mov dword [g_mode],2
 mov ebp,[steps]
 dec ebp
 jz .tables
 imul ebp,[latent_count]
 jo fatal
 device_buf dnoise,ebp,4
 mov esi,ebp
 call reserve
 mov r14,rax
 mov rdi,rax
 mov ecx,ebp
 call fill_normal
 mov rdi,[dnoise]
 mov rsi,r14
 lea rdx,[rbp*4]
 checked wan_gpu_htod
.tables:
 call prepare_rope
 device_buf velocity_gpu,[latent_count],4
 cmp qword [arg_cfg],0
 je .ready
 device_buf velocity_gpu+8,[latent_count],4
.ready:
 cmp qword [arg_train],0
 jne .training
 cmp qword [arg_synth],0
 jne .training
 call prepare_preview
 call prepare_context
.training:
 restore

; Shared [sequence, head_dim/2] FP64 RoPE tables, axes in T,H,W order.
prepare_rope:
 save
 mov ebp,[seq]
 imul ebp,[halfhd]
 device_buf rope_cos,ebp,8
 device_buf rope_sin,ebp,8
 lea rsi,[rbp*4]
 call reserve
 mov r12,rax
 lea r13,[rax+rbp*8]
 mov rdi,r12
 mov rsi,r13
 mov r8d,[hd]
 xor edx,edx
 mov eax,r8d
 mov ecx,6
 div ecx
 mov r8d,eax
 mov r9d,[halfhd]
 sub r9d,eax
 sub r9d,eax
 xor ebx,ebx
.row:
 mov eax,ebx
 xor edx,edx
 div dword [grid_w]
 mov r14d,edx
 xor edx,edx
 div dword [grid_h]
 mov r15d,edx
 mov edx,eax
 mov ecx,r9d
 call .axis
 mov edx,r15d
 mov ecx,r8d
 call .axis
 mov edx,r14d
 call .axis
 inc ebx
 cmp ebx,[seq]
 jb .row
 mov rdi,[rope_cos]
 mov rsi,r12
 lea rdx,[rbp*8]
 checked wan_gpu_htod
 mov rdi,[rope_sin]
 mov rsi,r13
 lea rdx,[rbp*8]
 checked wan_gpu_htod
 restore
.axis:
 xor r10d,r10d
.pair:
 angle edx,r10d,ecx
 fstp qword [rdi]
 fstp qword [rsi]
 add rdi,8
 add rsi,8
 inc r10d
 cmp r10d,ecx
 jb .pair
 ret

; r14 indexes the block directory. Flag 8 fuses gated residual, 16 plain
; residual and 32 requests FP32 output for the time pathway.
%macro project 6-7 0
 mov r9d,%4
 add r9d,127
 shr r9d,7
%if %6 & 24
 %define %%res [g_dx]
%else
 %define %%res 0
%endif
%if %6 & 8
 %define %%gate [modptr+8*%7]
%else
 %define %%gate 0
%endif
 with_table quant_w, cmp qword [tbl+rbp*8],0
 je %%half
 cmp qword [arg_mxfp4],0
 je %%s8
 mov r9d,%2
 add r9d,63
 shr r9d,6
 add r9d,r9d
 gpu quant_act_mxfp4,%4,1,r9d,[%1],[aq],[ascale],%2
 mov r9d,%4
 add r9d,15
 shr r9d,4
 gpu gemm_mxfp4_nt,%5,8,r9d,[aq],slot_at(quant_w,rbp*8),[dest],%4,%5,%2,1,%6,slot_at(g_weights,rbp*8+8),%%gate,%%res,[ascale],slot_at(scale_w,rbp*8)
 jmp %%done
%%s8:
 gpu quant_act_per_row_s8,%4,1,1,[%1],[aq],[ascale],%2
 mov r9d,%4
 add r9d,127
 shr r9d,7
 gpu gemm_w8a8_nt,%5,128,r9d,[aq],slot_at(quant_w,rbp*8),[dest],%4,%5,%2,1,%6,slot_at(g_weights,rbp*8+8),%%gate,%%res,[ascale],slot_at(scale_w,rbp*8)
 jmp %%done
%%half:
 gpu gemm_fp16,%5,128,r9d,[%1],slot_at(g_weights,rbp*8),[dest],%4,%5,%2,1,%6,slot_at(g_weights,rbp*8+8),%%gate,%%res
%%done:
%endmacro
%macro linear_gpu 7-8 0
 %define dest %2
 lea ebp,[abs %3]
 project %1,%5,ebp,%4,%6,%7,%8
 %undef dest
%endmacro
%macro rms_gpu 3
 gpu wan_rmsnorm_fwd,%3,1,1,[%1],[%1],[dim],[eps],slot_at(g_weights,r14*8+%2*8)
%endmacro
%macro norm_gpu 1
 gpu layernorm_adaln_fwd,[seq],1,1,[g_dx],[normed],[dim],[eps],0,0,[modptr+8*(%1+1)],[modptr+8*%1]
%endmacro
%macro rotate_gpu 1
 gpu rope_3d_fwd,[pairs],256,1,[%1],[%1],[rope_cos],[rope_sin],[pairs],[heads],[halfhd]
%endmacro

; r13 = branch, rbx = layer.
select_kv:
 mov eax,[layers]
 imul eax,r13d
 add eax,ebx
 mov ecx,[stride_kv]
 imul rax,rcx
 add rax,[kv_cache]
 mov [ck],rax
 shr ecx,1
 add rax,rcx
 mov [cv],rax
 ret

prepare_context:
 save
 xor r13d,r13d
.branch:
 mov rdi,[dtext]
 with_table prompt, mov rsi,[tbl+r13*8]
 mov edx,[length]
 imul edx,[textdim]
 shl rdx,2
 checked wan_gpu_htod
 call prepare_context_fast
 inc r13d
 cmp r13d,2
 je .done
 cmp qword [arg_cfg],0
 jne .branch
.done:
 restore

; r13 selects the KV slice. dtext is already populated on device.
prepare_context_fast:
 save
 gpu f32_to_f16,[text_count],256,1,[dtext],[work],[text_count]
 linear_gpu work,ffn,2,[length],[textdim],[dim],3
 linear_gpu ffn,dctx,4,[length],[dim],[dim],1
 xor ebx,ebx
 mov r14d,1000
.layer:
 call select_kv
 linear_gpu dctx,ck,r14+15,[length],[dim],[dim],1
 rms_gpu ck,22,[length]
 linear_gpu dctx,cv,r14+17,[length],[dim],[dim],1
 add r14d,64
 inc ebx
 cmp ebx,[layers]
 jb .layer
 restore

; Only graph launches use the nonblocking stream. All replay work has
; completed by the time the caller advances to the head or delta cache.
dit_invalidate:
 push rbx
 lea rbx,[dit_graph_exec]
.loop:
 mov rdi,[rbx]
 test rdi,rdi
 jz .next
 checked wan_gpu_graph_exec_destroy
 mov qword [rbx],0
.next:
 add rbx,8
 lea rax,[dit_graph_exec+32]
 cmp rbx,rax
 jb .loop
 pop rbx
 ret

dit_cleanup:
 sub rsp,8
 call dit_invalidate
 release_buffer xray_tok_dev
 release_buffer xray_hist_dev
 release_buffer xray_map_dev
 mov rdi,[dit_stream]
 test rdi,rdi
 jz .done
 checked wan_gpu_stream_destroy
 mov qword [dit_stream],0
.done:
 add rsp,8
 ret

; Geometry/backend changes invalidate both branches. A block change
; clears only the X-Ray slots. Token bounds are device data.
dit_check_key:
 sub rsp,8
 xor edx,edx
%macro key_part 2
 mov eax,[%1]
 mov ecx,eax
 xchg eax,[dit_key+%2*4]
 xor eax,ecx
 or edx,eax
%endmacro
 key_part frames,0
 key_part height,1
 key_part pixels_w,2
 key_part arg_sage_attn,3
 key_part arg_mxfp4,4
 test edx,edx
 jz .block
 call dit_invalidate
 release_buffer xray_map_dev
 mov eax,[xray_block]
 mov [dit_key+20],eax
 jmp .done
.block:
 mov eax,[xray_block]
 cmp eax,[dit_key+20]
 je .done
 mov [dit_key+20],eax
%assign branch_idx 0
%rep 2
 mov rdi,[dit_graph_exec+branch_idx*16+8]
 test rdi,rdi
 jz .next%[branch_idx]
 checked wan_gpu_graph_exec_destroy
 mov qword [dit_graph_exec+branch_idx*16+8],0
.next%[branch_idx]:
%assign branch_idx branch_idx+1
%endrep
.done:
 add rsp,8
 ret

run_transformer:
 save
 cmp qword [dit_stream],0
 je .prepare
 checked wan_gpu_sync
.prepare:
 call dit_check_key
 cmp qword [xray_enabled],0
 je .input
 test r13d,r13d
 jnz .input
 ; Module JIT and allocations must happen outside stream capture.
 cmp qword [xray_tok_dev],0
 jne .map
 checked wan_gpu_load_xray
 device_buf xray_tok_dev,16
 device_buf xray_hist_dev,80
.map:
 cmp qword [xray_map_dev],0
 jne .tokens
 device_buf xray_map_dev,[seq],4
.tokens:
 mov rdi,[xray_tok_dev]
 lea rsi,[xray_tok0]
 mov edx,8
 mov rcx,[dit_stream]
 checked wan_gpu_htod_async
.input:
 mov rdi,[g_dx]
 mov rsi,[initial]
 mov edx,[elements]
 add rdx,rdx
 mov rcx,[dit_stream]
 test rcx,rcx
 jnz .graph
 checked wan_gpu_dtod
 call transformer
 jmp .done
.graph:
 checked wan_gpu_dtod_async
 lea rbx,[dit_graph_exec]
 lea rax,[r13*2]
 test r13d,r13d
 jnz .slot
 add rax,[xray_enabled]
.slot:
 lea rbx,[rbx+rax*8]
 cmp qword [rbx],0
 jne .replay
 mov rdi,[dit_stream]
 checked wan_gpu_set_stream
 mov rdi,[dit_stream]
 mov esi,2
 checked wan_gpu_stream_begin_capture
 call transformer
 mov rdi,[dit_stream]
 lea rsi,[dit_graph]
 checked wan_gpu_stream_end_capture
 xor edi,edi
 checked wan_gpu_set_stream
 mov rdi,rbx
 mov rsi,[dit_graph]
 checked wan_gpu_graph_instantiate
 mov rdi,[dit_graph]
 checked wan_gpu_graph_destroy
 mov qword [dit_graph],0
.replay:
 mov rdi,[rbx]
 mov rsi,[dit_stream]
 checked wan_gpu_graph_launch
 mov rdi,[dit_stream]
 checked wan_gpu_stream_sync
.done:
 restore

xray_probe:
 sub rsp,8
 gpu xray_xattn_token,[seq],256,1,[g_dq],[ck],[att_lse],[xray_map_dev],[seq],[length],[heads],[hd],[att_scale],[xray_tok_dev],0,0
 mov rdi,[xray_hist_dev]
 xor esi,esi
 mov edx,20
 mov rcx,[cu_stream]
 checked wan_gpu_memset32_async
 mov r8d,[elements]
 mov r9d,65536
 cmp r8d,r9d
 cmovb r9d,r8d
 cmp qword [arg_mxfp4],0
 je .half
 add r8d,31
 shr r8d,5
 gpu xray_act_hist,r9d,256,1,[aq],[ascale],[xray_hist_dev],[elements],1,r8
 jmp .done
.half:
 gpu xray_act_hist,r9d,256,1,[normed],0,[xray_hist_dev],[elements],0,0
.done:
 add rsp,8
 ret

transformer:
 save
 xor ebx,ebx
 mov r14d,1000
.layer:
 call select_kv
 gpu modulate_add,[sixdim],256,1,[proj],[modulation],[sixdim],slot_at(g_weights,r14*8)
 norm_gpu 0
 linear_gpu normed,g_dq,r14+1,[seq],[dim],[dim],1
 linear_gpu normed,dk,r14+3,[seq],[dim],[dim],1
 linear_gpu normed,dv,r14+5,[seq],[dim],[dim],1
 rms_gpu g_dq,9,[seq]
 rms_gpu dk,10,[seq]
 rotate_gpu g_dq
 rotate_gpu dk
 cmp qword [arg_sage_attn],0
 jne .sage
 gpu flash_attn_fwd,[seq],64,[heads],[g_dq],[dk],[dv],[normed],[att_lse],[seq],[seq],[heads],[hd],[att_scale]
 jmp .out
.sage:
 gpu smooth_k,[smooth_grid],1,1,[dk],[smooth],[seq],[dim]
 gpu sage_quant,[seq],64,[heads],[g_dq],[sq],[scaleq],[seq],[heads],[hd]
 gpu sage_quant,[seq],64,[heads],[smooth],[sk],[scalek],[seq],[heads],[hd]
 gpu sage_attn_fwd,[seq],64,[heads],[sq],[sk],[dv],[normed],[att_lse],[seq],[seq],[heads],[hd],[att_scale],[scaleq],[scalek],0,0
.out:
 linear_gpu normed,g_dx,r14+7,[seq],[dim],[dim],9,2
 gpu layernorm_adaln_fwd,[seq],1,1,[g_dx],[normed],[dim],[eps],slot_at(g_weights,r14*8+88),slot_at(g_weights,r14*8+96),0,0
 linear_gpu normed,g_dq,r14+13,[seq],[dim],[dim],1
 rms_gpu g_dq,21,[seq]
 gpu flash_attn_fwd,[seq],64,[heads],[g_dq],[ck],[cv],[normed],[att_lse],[seq],[length],[heads],[hd],[att_scale]
 cmp qword [xray_enabled],0
 je .project
 test r13d,r13d
 jnz .project
 cmp ebx,[xray_block]
 jne .project
 call xray_probe
.project:
 linear_gpu normed,g_dx,r14+19,[seq],[dim],[dim],17
 norm_gpu 3
 linear_gpu normed,ffn,r14+23,[seq],[dim],[hidden],3
 linear_gpu ffn,g_dx,r14+25,[seq],[hidden],[dim],9,5
 add r14d,64
 inc ebx
 cmp ebx,[layers]
 jb .layer
 restore

section .bss
text_count: resd 1
velocity_gpu: resq 2
branch_delta: resq 1
step_stamp: resq 1
section .rodata
t_step_pfx: db "step ",0
t_step_mid: db "/",0
t_step_us: db " dit_step_us=",0
; Relative residual magnitude and L1 error in the middle of the schedule.
ratios: dd 0.974943,0.973293,0.970766,0.967515,0.963678,0.958222,0.951414
negative_ratios: dd 0.975111,0.973311,0.970704,0.967423,0.963529,0.958132,0.951312
errors: dd 0.098421,0.104685,0.108593,0.100368,0.102866,0.099274,0.099926
section .text
cache_policy:
 cmp dword [skip_now],2
 jae .full
 test r12d,r12d
 jz .full
 lea eax,[r12+1]
 cmp eax,[steps]
 jae .full
 imul eax,r12d,20
 xor edx,edx
 div dword [steps]
 sub eax,7
 cmp eax,6
 ja .full
 movss xmm0,[threshold]
 movss xmm1,[cache_error]
 with_table errors, addss xmm1,[tbl+rax*4]
 comiss xmm0,xmm1
 jbe .full
 movss [cache_error],xmm1
 with_table ratios, movss xmm0,[tbl+rax*4]
 with_table negative_ratios, movss xmm1,[tbl+rax*4]
 cmp dword [skip_now],0
 je .first
 mulss xmm0,[cache_ratio]
 mulss xmm1,[cache_ratio+4]
.first:
 movss [cache_ratio],xmm0
 movss [cache_ratio+4],xmm1
 inc dword [skipped]
 inc dword [skip_now]
 ret
.full:
 mov dword [skip_now],0
 mov dword [cache_error],0
 ret

report_dit_step:
 call now
 sub rax,[step_stamp]
 push rax
 address rsi,t_step_pfx
 call print
 lea eax,[r12+1]
 address rdi,digits+62
 mov byte [rdi],0
 call decimal
 mov rsi,rdi
 call print
 address rsi,t_step_mid
 call print
 mov eax,[steps]
 address rdi,digits+62
 mov byte [rdi],0
 call decimal
 mov rsi,rdi
 call print
 pop rax
 address rsi,t_step_us
 jmp report

sample_gpu:
 save
 xor r12d,r12d
.step:
%ifdef WIN64
 call ui_on_dit_step_begin
%endif
 call now
 mov [step_stamp],rax
 call cache_policy
 gpu f32_to_f16,[latent_count],256,1,[dz],[work],[latent_count]
 gpu patchify_conv3d,[latent_count],256,1,[work],[dx0],[latent_count],[frames],[height],[pixels_w]
 linear_gpu dx0,initial,0,[seq],64,[dim],1
 mov r8,[dtimes]
 lea r8,[r8+r12*8]
 gpu sinusoidal_1d,[halffreq],256,1,r8,[work],[halffreq],[halffreq]
 gpu f32_to_f16,[freq],256,1,[work],[dx0],[freq]
 linear_gpu dx0,work,6,1,[freq],[dim],5
 linear_gpu work,de,8,1,[dim],[dim],33
 gpu silu_half,[dim],256,1,[de],[work],[dim]
 linear_gpu work,proj,10,1,[dim],[sixdim],33
 xor r13d,r13d
.branch:
 mov eax,[elements]
 imul eax,r13d
 shl rax,2
 add rax,[saved]
 mov [branch_delta],rax
 cmp dword [skip_now],0
 jne .reuse
 call run_transformer
 cmp qword [arg_magcache],0
 je .head
.reuse:
 gpu delta_cache,[elements],256,1,[g_dx],[initial],[elements],[branch_delta],slot_at(cache_ratio,r13*4),[skip_now]
.head:
 gpu modulate_add,[dim],256,1,[de],[modulation],[dim],[g_weights+96]
 mov r8,[g_weights+96]
 imul eax,[dim],4
 add r8,rax
 gpu modulate_add,[dim],256,1,[de],[modptr+8],[dim],r8
 norm_gpu 0
 linear_gpu normed,work,13,[seq],[dim],64,1
 gpu unpatchify_head,[latent_count],256,1,[work],[dx0],[latent_count],[frames],[height],[pixels_w]
 gpu f16_to_f32,[latent_count],256,1,[dx0],slot_at(velocity_gpu,r13*8),[latent_count]
 inc r13d
 cmp r13d,2
 je .update
 cmp qword [arg_cfg],0
 jne .branch
.update:
 with_table step_times, cvtss2sd xmm0,[tbl+r12*4]
 divsd xmm0,[thousand]
 cvtsd2ss xmm0,xmm0
 movss [sigma],xmm0
 with_table deltas, mov eax,[tbl+r12*4]
 mov [dt_step],eax
 mov qword [next_noise],0
 cmp qword [arg_one_step],0
 je .flow
 mov dword [g_mode],1
 jmp .denoise
.flow:
 cmp dword [g_mode],2
 jne .denoise
 lea eax,[r12+1]
 cmp eax,[steps]
 jae .denoise
 with_table step_times, cvtss2sd xmm0,[tbl+r12*4+4]
 divsd xmm0,[thousand]
 cvtsd2ss xmm0,xmm0
 movss [dt_step],xmm0
 mov eax,[latent_count]
 imul rax,r12
 shl rax,2
 add rax,[dnoise]
 mov [next_noise],rax
.denoise:
 gpu denoise,[latent_count],256,1,[dz],[velocity_gpu],[latent_count],[velocity_gpu+8],[dx0],[next_noise],[cfg],[dt_step],[sigma],[g_mode]
 checked wan_gpu_sync
 call report_dit_step
 cmp qword [arg_live_preview],0
 je .no_ppm_preview
 call preview
.no_ppm_preview:
%ifdef WIN64
 call ui_on_dit_step_end
%endif
.next:
 inc r12d
 cmp r12d,[steps]
 jb .step
 restore
