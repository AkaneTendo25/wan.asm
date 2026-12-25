"""Exercise decoder packing and mixed-precision dispatch on rectangular clips."""
import ctypes as C
import struct
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import export_wbin as ex
from test_wan_vae import ROOT, make_tiny_wan_vae


def entries(blob):
    assert struct.unpack_from("<I", blob, 60)[0] == 1
    count = struct.unpack_from("<I", blob, 64)[0]
    return {i: (dtype, off, n, k) for i, dtype, off, _, _, n, k in
            (struct.unpack_from("<IIQQIII", blob, 128+64*j) for j in range(count))}


@torch.no_grad()
def test_decoder_nhwc(tmp_path):
    torch.manual_seed(17)
    x = torch.randn(1, 16, 3, 4, 6)
    lib = C.CDLL(str(ROOT / "build/libwan_kernels.so"))
    for wan in (True, False):
        model = make_tiny_wan_vae() if wan else ex.decoder().eval()
        path = tmp_path / ("wan.wbin" if wan else "tae.wbin")
        if wan:
            ex.export_wan_vae_state(path, model.state_dict(), kind=4, quant="int8")
            ref = model.decode(x, [torch.tensor(ex.WAN_VAE_MEAN), 1/torch.tensor(ex.WAN_VAE_STD)])
            ref = (ref[0].transpose(0, 1).clamp(-1, 1)+1)/2
            weight = model.decoder.conv1.weight.permute(0, 2, 3, 4, 1)
        else:
            ex.export_decoder(path, model, quant="int8")
            ref = ex.decode_ref(model, x.transpose(1, 2))[0]
            weight = model[1].weight.permute(0, 2, 3, 1)
        blob = path.read_bytes()
        table = entries(blob)
        assert table[3001 if wan else 2000][0] == 3
        assert table[9 if wan else 2][0] == 2
        dtype, off, n, k = table[4 if wan else 0]
        assert dtype == 2
        packed = torch.frombuffer(bytearray(blob), dtype=torch.float16, count=n*k, offset=off)
        unpacked = packed.view(-1, k, 16).transpose(1, 2).reshape(n, k)
        assert torch.equal(unpacked, weight.flatten(1).half())
        outputs = []
        for threads in (1, 4):
            y = torch.empty(9, 3, 32, 48)
            lib.pool_start(threads)
            try:
                lib.decode_rect(blob, len(blob), C.c_void_p(x.data_ptr()), 4,
                                C.c_void_p(y.data_ptr()), 6, 3)
            finally:
                lib.pool_stop()
            outputs.append(y)
        assert torch.equal(*outputs)
        psnr = -10 * (y - ref).square().mean().log10().item()
        print(path.name, psnr)
        assert psnr > 40


def test_winograd_panel(tmp_path):
    """The first scale in a compressed panel aliases source row K/4."""
    from bench_gemm import pack_i8

    # Exercise the internal dispatcher without adding a public test ABI.
    src = tmp_path / "panel.asm"
    obj = tmp_path / "panel.o"
    so = tmp_path / "panel.so"
    src.write_text("""%include "core.asm"
section .text
global panel_test
panel_test:
 mov [nh_frames],rdi
 mov [wg_weights],rcx
 mov [wv_scratch],r8
 mov [wv_h],r9d
 mov dword [wv_w],58
 mov dword [wv_k],3
 mov dword [nh_dt],1
 mov dword [nh_type],3
 xchg rsi,rdx
 xor ecx,ecx
 mov r8d,96
 mov r9d,96
 jmp nh_conv
""")
    subprocess.run(["nasm", "-f", "elf64", "-Iasm/", "-Werror", src, "-o", obj],
                   cwd=ROOT, check=True)
    subprocess.run(["ld", "-shared", "-z", "text", "-z", "noexecstack", obj,
                    "-o", so], check=True)
    lib = C.CDLL(str(so))
    w = torch.zeros(96, 3, 3, 96)
    w[:, 1, 1, 24] = 1
    packed = pack_i8(w.flatten(1))
    weights = torch.empty(36, 96, 96)
    scratch = torch.empty(32 * 1024**2)
    lib.pool_start(4)
    try:
        # Split and fused tickets, partial tiles on both axes, zero rows.
        for h in (6, 50):
            x = torch.zeros(h, 58, 96)
            x[1::5, 2::7, 24] = -1
            y = torch.empty_like(x)
            lib.panel_test(C.c_void_p(x.data_ptr()), packed, C.c_void_p(y.data_ptr()),
                           C.c_void_p(weights.data_ptr()), C.c_void_p(scratch.data_ptr()), h)
            torch.testing.assert_close(y, x[:, :, 24:25].expand_as(y), atol=2e-5, rtol=0)
    finally:
        lib.pool_stop()
