"""Trace the actual x86 host loops and kernel ABI without a GPU."""
import re
from collections import defaultdict
import zlib

import numpy as np
import pytest

from test_uefi_gp104_probe import ROOT, local_tool, relative
from tools import run_sm61_train_remote as cuda
from tools.run_gp104_uefi_remote import preview_metadata


def source(name):
    return (ROOT / f"asm/uefi/gp104_{name}.inc").read_text(encoding="utf-8")


train, dit, compute, pascal = map(source, ("train", "dit", "compute", "pascal"))
kernels = sorted(set(re.findall(r"gp_launch(?:_3d)?64 (\w+),", train)))
buffers = re.findall(r"^(gt_va_\w+):", train, re.M)


def harness():
    symbols = "".join(f"{name}_sm61 equ {i}\n{name}_sm61_regs equ 0\n{name}_sm61_shared equ 0\n"
                      for i, name in enumerate(kernels))
    return r"""
bits 64
default rel
global _start
%define GP104_LAYOUT_ONLY
%include "uefi/gp104_train.inc"
section .bss
grid_h: resd 1
grid_w: resd 1
pixels_w: resd 1
seq: resd 1
volume: resd 1
latent_count: resd 1
auto_mode: resb 1
prompt: resq 1
crc_table: resd 256
scratch: resb 66*1024*1024
cbuf: resb 512
trace: resb 4096*1024
dispatch_rsp: resq 1
guards: resd 1
target: resd 1
section .data
tsc_ms: dq 1
cfg: db 'preview_every=2',10,'preview_seed=4294967295',10
len equ $-cfg
section .text
%macro say 1
%endmacro
%define line say
%macro show 2
%endmacro
%macro gt_b0_check 4-5
%endmacro
vec_add_sm61 equ 0
""" + symbols + compute[compute.index("%macro gp_launch_3d64"):compute.index("%ifndef GP104_LAYOUT_ONLY", compute.index("%macro gp_launch64"))] + (
        dit[:dit.index("d_upload_weights:")] +
        dit[dit.index("d_tables:"):dit.index("%macro dit_launch")] +
        train[train.index("gt_upload_tables:"):train.index("gt_init_lora_gpu:")] +
        train[train.index("gt_encode_context:"):train.index("gt_verify_layer_weights:")] +
        train[train.index("gt_lora_fwd:"):train.index("gt_session_init:")] +
        train[train.index("gt_set_target_latent_f32:"):train.index("gt_export_lora_mem:")] +
        """
%define gt_train_one_step count_update
%define gt_preview_4step count_preview
""" + train[train.index("gp104_train_run:"):train.index(".dump_stats:", train.index("gp104_train_run:"))] +
        train[train.index(".patch_embed:"):train.index(".check_half:")] +
        pascal[pascal.index("crc32_bytes:"):pascal.index("prepare_dma:")]
    ) + r"""
%undef gt_train_one_step
%undef gt_preview_4step
gt_session_init:
    mov dword [gt_step_idx],0
    xor ebx,ebx
    ret
count_update:
    inc dword [gt_step_idx]
    ret
count_preview:
    mov eax,[gt_step_idx]
    bts ebx,eax
    jc fail
    ret
gt_export_lora_mem:
    cmp dword [gt_step_idx],5
    jne fail
    ret
gp104_train_run.nonfinite:
gp104_sensor_invalid:
gp104_abort_run:
fail:
    mov edi,1
    mov eax,60
    syscall
ticks:
decimal:
newline:
hex8:
gp104_check_temp:
gp104_read_temp_c:
gp104_sync:
    xor eax,eax
    ret
gp104_therm_guard:
    inc dword [guards]
    clc
    ret
gp104_launch_qmd:
    mov [r15],eax
    lea rdi,[r15+4]
    lea rsi,[cbuf+20]
    movsd
    movsd
    lea rsi,[cbuf+0x140]
    mov ecx,8
    rep movsq
    mov r15,rdi
    ret
gp104_ce_h2d:
    cmp rdi,[gt_va_x0]
    jne .tables
    cmp ecx,COUNT*4
    jne fail
    cmp dword [rsi],12345
    jne fail
    inc dword [target]
    ret
.tables:
    cmp edi,D_GATHER
    je write
    cmp edi,D_SCATTER
    je write
    cmp edi,D_TRIG
    je write
    cmp rdi,[gt_va_gather]
    je write
    cmp rdi,[gt_va_scatter]
    je write
    cmp rdi,[gt_va_trig]
    je write
    cmp rdi,[gt_va_eps]
    je write
    cmp rdi,[gt_va_xt]
    je write
    cmp rdi,[gt_va_d_vel]
    je write
    cmp rdi,[gt_va_x0_f16]
    je .done
    cmp rdi,[gt_va_ones]
    je .done
    cmp rdi,[gt_va_zeros]
    je .done
    cmp rdi,[gt_va_freq]
    je .done
    cmp edi,D_WEIGHTS
    jae fail
.done:
    ret
gp104_ce_d2h:
    cmp rsi,[gt_va_scalar]
    je .done
    cmp rsi,[gt_va_xt]
    jne fail
    cmp ecx,COUNT*4
    jne fail
    mov eax,0x3f800000
    shr ecx,2
    rep stosd
.done:
    ret
write:
    mov edx,ecx
    mov edi,1
    mov eax,1
    syscall
    cmp eax,edx
    jne fail
    ret
_start:
    lea rdi,[crc_table]
""" + pascal[pascal.index("    xor edx,edx", pascal.index("prepare_dma:")):pascal.index("    lea rdi,[rbx+SRC]", pascal.index("prepare_dma:"))] + r"""
    call gt_cfg_defaults
    cmp dword [gt_preview_every],0
    jne fail
    cmp dword [gt_preview_seed],123
    jne fail
    lea rsi,[cfg]
    mov ecx,len
    call gt_parse_cfg
    jc fail
    cmp dword [gt_preview_every],2
    jne fail
    cmp dword [gt_preview_seed],-1
    jne fail
    mov dword [gt_steps],5
    call gp104_train_run
    cmp ebx,0b10101             ; steps 0, 2, 4
    jne fail
    call gt_cfg_defaults
    mov dword [gt_steps],5
    call gp104_train_run
    test ebx,ebx
    jnz fail
    mov dword [gt_step_idx],0
%macro reject 3
    mov eax,%1
    mov edx,%2
    mov ecx,%3
    call d_set_geometry
    jnc fail
%endmacro
    reject 0,24,40
    reject 1,23,40
    reject 1,24,41
    reject 6,60,104
    reject 1,0xfffffffe,0xfffffffe
    mov eax,F
    mov edx,H
    mov ecx,W
    call d_set_geometry
    jc fail
    cmp dword [seq],COUNT/64
    jne fail
    cmp dword [d_rows],(COUNT/64+63)/64
    jne fail
    cmp dword [latent_count],COUNT
    jne fail
    mov eax,0x79926900
    call gt_init_arena
    jc fail
    lea rsi,[gt_va_master]
    mov ecx,gt_va_scalar+8-gt_va_master
    call write
    lea rax,[scratch]
    mov [d_scratch],rax
    mov byte [auto_mode],1
    call d_tables
    call gt_upload_tables
    mov qword [gt_rng_state],2336
    mov dword [gt_dat_count],1
    lea r15,[trace]
    call gt_train_one_step
    cmp dword [gt_step_idx],1
    jne fail
    lea rsi,[gt_rng_state]
    mov ecx,8
    call write
    mov r14,[gt_rng_state]
    call gt_preview_4step
    cmp dword [guards],6
    jne fail
    cmp [gt_rng_state],r14
    jne fail
    cmp dword [gt_step_idx],1
    jne fail
    lea rsi,[gt_preview_crc]
    mov ecx,4
    call write
    mov rsi,[d_scratch]
    mov dword [rsi],12345
    call gt_set_target_latent_f32
    cmp dword [target],1
    jne fail
    mov dword [gt_fixed_t_e6],500000
    call gt_train_one_step
    cmp [gt_rng_state],r14
    jne fail
    lea rsi,[trace]
    mov rcx,r15
    sub rcx,rsi
    call write
    xor edi,edi
    mov eax,60
    syscall
"""


def test_train_timestep_rounding():
    from unittest.mock import Mock

    tr = Mock(d=1, seq=1, latent_count=1)
    tr._velocity.side_effect = StopIteration
    with pytest.raises(StopIteration):
        cuda.Sm61Trainer.train_step(tr, None, None, 0.127)
    tr._run1d.assert_called_with("flow_xt", 1, tr.x0, tr.eps_buf, tr.xt, 1, cuda.fbits(0.127))
    # Scaling the original double would give exactly 127.
    tr._velocity.assert_called_once_with(127.00000762939453, checkpoint=True)


@pytest.mark.parametrize("f,h,w", [(1, 24, 40), (1, 60, 104), (5, 60, 104), (6, 2, 2)])
def test_resident_preview(tmp_path, monkeypatch, f, h, w):
    count = f*h*w*16
    seq = count//64
    src = tmp_path / "trace.asm"
    obj, exe = (relative(tmp_path / name) for name in ("trace.o", "trace"))
    src.write_text(harness())
    local_tool("nasm", "-f", "elf64", "-Iasm/", "-Werror", f"-DF={f}", f"-DH={h}",
               f"-DW={w}", f"-DCOUNT={count}", relative(src), "-o", obj)
    local_tool("ld", "-o", exe, obj)
    raw = local_tool(exe if "/" in exe else "./"+exe)
    drv = Recorder()
    monkeypatch.setattr(cuda, "init_lora_params", lambda entries, n, *a, **kw: np.empty(n, "f4"))
    dims = {0: (1536, 64), 2: (1536, 4096), 6: (1536, 256), 8: (1536, 1536),
            10: (9216, 1536), 13: (64, 1536)}
    tr = cuda.Sm61Trainer(drv, {}, {}, dims, (f, h, w, 512, 4096))
    tr.w, tr.sw = defaultdict(int), defaultdict(int)
    offset = 0

    def take(dtype, n):
        nonlocal offset
        arr = np.frombuffer(raw, dtype, n, offset)
        offset += arr.nbytes
        return arr

    va = dict(zip((b[6:] for b in buffers), map(int, take("<u8", len(buffers)))))
    aliases = dict(m="m_buf", v="v_buf", eps="eps_buf", scalar="scalar_out", v_act="v")
    spans = sorted((p, p + drv.sizes[getattr(tr, aliases.get(name, name))]) for name, p in va.items())
    assert all(end <= nxt for (_, end), (nxt, _) in zip(spans, spans[1:]))
    for dtype in ("<f8", "<f4"):
        np.testing.assert_allclose(take(dtype, count*2), drv.tables[tr.trig], atol=1e-6)
        for table in (tr.gather, tr.scatter):
            np.testing.assert_array_equal(take("<i4", count), drv.tables[table])
    rng = cuda.UefiXorshift64Star(2336)
    rng.normal(1)
    eps = rng.normal(count)
    np.testing.assert_array_equal(take("<f4", count), eps)
    assert take("<u8", 1)[0] == rng.state
    tr.train_step(None, eps, 0.5)
    drv.noise.clear()
    split = len(drv.calls)
    result = tr.preview_4step(123)
    end = len(drv.calls)
    for noise in drv.noise:
        np.testing.assert_array_equal(take("<f4", count), noise)
    assert len(drv.noise) == 4
    assert take("<u4", 1)[0] == zlib.crc32(result)
    trace = np.frombuffer(raw, [("id", "<u4"), ("x", "<u4"), ("y", "<u4"),
                                ("args", "<u8", 8)], offset=offset)
    expected = drv.calls + drv.calls[1:split]
    assert len(trace) == len(expected)
    assert va["master"] >= 0x79926900
    assert sum(name == "euler_step" for name, _, _ in drv.calls) == 4
    outputs = dict(gate_add=3, patchify=1, linear=3, time_embed=1, silu_mul=1,
                   gemm_fp32_nt=2, gemm_w8a32_fwd=4, flash_attn_fwd_lse=3,
                   rmsnorm_mod=1, rope_3d=1, euler_step=3)
    adapters = []
    for i, ((idx, x, y, args), (name, grid, ref)) in enumerate(zip(trace, expected)):
        assert (kernels[idx], x, y) == (name, *grid[:2]), i
        if split <= i < end:
            assert args[outputs[name]] >= va["xt"] and args[outputs[name]] != va["ctx"]
            if name == "flash_attn_fwd_lse":
                assert args[4] in (va["lse0"], va["lse1"])
            if name == "gemm_fp32_nt":
                adapters.append(int(args[1]))
            if name == "time_embed":
                assert int(args[2]) & 0xffffffff == ref[2]
            if name == "euler_step":
                assert [int(a) & 0xffffffff for a in args[4:7]] == list(ref[4:7])
    assert adapters == [va["master"] + 4*off for entry in tr.entries for off in entry[-2:]] * 4


class Recorder:
    def __init__(self):
        self.sizes, self.tables = {}, {}
        self.calls, self.noise = [], []

    def alloc(self, size):
        addr = len(self.sizes)+1
        self.sizes[addr] = size
        return addr

    def upload(self, arr):
        addr = self.alloc(arr.nbytes)
        if addr <= 3:
            self.tables[addr] = arr.ravel()
        return addr

    def zero(self, *args):
        pass

    def sync(self):
        pass

    def dtoh(self, out, addr):
        out.fill(1)

    def htod(self, addr, data):
        self.noise.append(data)

    def launch(self, name, grid, block, *args):
        self.calls.append((name, grid, args))


def test_preview_metadata():
    log = ("PREVIEW_STEP=0 PREVIEW_MS=10 PREVIEW_CRC32=11223344\n"
           "PREVIEW_STEP=2 PREVIEW_MS=11 PREVIEW_CRC32=ABCDEF01\n"
           "PREVIEW_BYTES=61440 PREVIEW_CRC32_DISK=ABCDEF01\nPREVIEW.F32_OK\n")
    assert preview_metadata(log) == (61440, 0xabcdef01)
    with pytest.raises(ValueError):
        preview_metadata(log.replace("DISK=ABCDEF01", "DISK=11223344"))
