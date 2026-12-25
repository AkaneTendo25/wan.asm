"""MXFP4 wire format, architecture gate and native NT projection checks."""
import copy
import ctypes as C
from pathlib import Path
import shutil
import struct
import subprocess as sp
import sys

import pytest
import torch

import export_wbin as ex
from test_gpu_e2e import BIN, ROOT, sample, velocity
from test_gpu_primitives import SO, slot


def cosine(a, b):
    return torch.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def test_codes():
    row = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    x = torch.cat((row, -row)).repeat(2)
    x = torch.stack((x, x / 8, x * 4, torch.zeros_like(x)))
    raw = ex.pack_mxfp4(x)
    assert raw[:8] == bytes.fromhex("10 32 54 76 98 ba dc fe")
    assert raw[-8:] == bytes([127, 127, 124, 127, 129, 127, 127, 127])
    assert torch.equal(ex.dequant_mxfp4(raw, *x.shape), x)
    ties = torch.tensor([[.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 7.]])
    assert ex.pack_mxfp4(ties)[:4] == bytes.fromhex("20 42 64 76")


@pytest.mark.parametrize("cols", [17, 32, 63, 64, 129, 512])
def test_gaussian(cols):
    x = torch.randn(256, cols, generator=torch.Generator().manual_seed(7))
    raw = ex.pack_mxfp4(x)
    assert len(raw) == len(x) * ((cols + 63) // 64) * 34
    score = cosine(x, ex.dequant_mxfp4(raw, *x.shape))
    print(f"Gaussian K={cols} cos={score:.8f}")
    assert score > .985


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    sp.run([sys.executable, ROOT / "tools/export_wbin.py", "--quant", "mxfp4",
            "--out", path], check=True, timeout=120)
    (path / "WanTiny.wbin").rename(path / "mx.wbin")
    return path, *ex.fixtures(path)


@torch.no_grad()
def test_export(tiny):
    path, model, _, noise, prompt = tiny
    model = copy.deepcopy(model)
    ref = velocity(model, noise, prompt, 500.)
    raw = (path / "mx.wbin").read_bytes()
    assert struct.unpack_from("<8sII", raw) == (b"WANASM01", 1, 0)
    state = model.state_dict()
    assert struct.unpack_from("<I", raw, 64)[0] == len(state)
    scores = []
    packed = dense = 0
    for i, (name, tensor) in enumerate(state.items()):
        idx, dtype, off, size, rank, n, k = struct.unpack_from("<IIQQIII", raw, 128 + i * 64)
        if not (name.startswith("blocks.") and name.endswith(".weight") and tensor.ndim == 2):
            assert dtype in (0, 2)
            continue
        assert idx >= 1000 and dtype == 4 and rank == 2 and (n, k) == tensor.shape
        assert off % 64 == 0 and size == n * ((k + 63) // 64) * 34
        w = ex.dequant_mxfp4(raw[off:off+size], n, k)
        scores.append(cosine(w, tensor))
        tensor.copy_(w)
        packed += size
        dense += tensor.numel() * 2
    assert len(scores) == 20 and min(scores) > .985
    assert 3.5 < dense / packed < 4
    score = cosine(velocity(model, noise, prompt, 500.), ref)
    print(f"WanTiny min={min(scores):.8f} compression={dense/packed:.5f} forward={score:.8f}")
    assert score > .97

    def quant_input(module, args):
        x = args[0].half()
        rows = x.reshape(-1, x.shape[-1])
        return (ex.dequant_mxfp4(ex.pack_mxfp4(rows), *rows.shape).view_as(x),)

    for layer in model.blocks.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.register_forward_pre_hook(quant_input)
    both = cosine(velocity(model, noise, prompt, 500.), ref)
    print(f"WanTiny with quantized activations={both:.8f}")
    assert both > .97


def test_ptxas(tmp_path):
    candidates = [shutil.which("ptxas"), *Path("/usr/local").glob("cuda*/bin/ptxas")]
    for directory in sys.path:
        candidates.extend(Path(directory).glob("triton/backends/nvidia/bin/ptxas*"))
        candidates.extend(Path(directory).glob("nvidia/cuda_nvcc/bin/ptxas"))
    for compiler in candidates:
        if compiler and "sm_120a" in sp.check_output([compiler, "--help"], text=True):
            sp.run([compiler, "-arch=sm_120a", "--verbose",
                    ROOT / "asm/gpu/ptx/gemm_mxfp4_sm120.ptx",
                    "-o", tmp_path / "gemm.cubin"], check=True)
            return
    pytest.skip("no sm_120a-capable ptxas installed")


def test_device(tiny):
    path, _, _, noise, _ = tiny
    lib = C.CDLL(str(SO))
    torch.empty(1, device="cuda")
    assert lib.wan_gpu_init() == 0
    try:
        major, minor = torch.cuda.get_device_capability()
        sm = lib.wan_gpu_sm_version()
        assert sm == 10 * major + minor
        name = torch.cuda.get_device_name()
        assert name in sp.check_output([BIN, "--gpu-info"], text=True)
        if "RTX 3090" in name:
            assert sm == 86
        if sm < 120:
            assert lib.wan_gpu_load_mxfp4() == -2
            for file, flags in [("WanTiny.wbin", ["--mxfp4"]), ("mx.wbin", [])]:
                proc = sp.run([BIN, "--weights", file, *flags], cwd=path,
                              capture_output=True, text=True, timeout=60)
                print(file, proc.returncode, proc.stderr.strip())
                assert proc.returncode == 2 and "sm_120" in proc.stderr
                assert f"detected sm_{sm}" in proc.stderr
        for flag in ("--train", "--w8a8", "--lora"):
            proc = sp.run([BIN, "--mxfp4", flag, "x"] if flag == "--lora"
                          else [BIN, "--mxfp4", flag], capture_output=True, text=True)
            assert proc.returncode == 2 and "incompatible" in proc.stderr
        fp = sample(path, "--one-step")
        score = cosine(fp, sample(path, "--one-step", "--w8a8"))
        print(f"{name} sm_{sm} FP16 vs W8A8 cos={score:.8f}")
        assert fp.shape == noise.shape and score > .99
    finally:
        assert lib.wan_gpu_shutdown() == 0


def test_native(tiny):
    if torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("requires a local SM120 GPU")
    path = tiny[0]
    lib = C.CDLL(str(SO))
    torch.empty(1, device="cuda")
    assert lib.wan_gpu_init() == 0

    def launch(name, gx, gy, *args):
        slots = (C.c_uint64 * len(args))(*map(slot, args))
        assert getattr(lib, "wan_gpu_" + name)(slots, gx, gy, 1) == 0
        assert lib.wan_gpu_sync() == 0

    def quant(x):
        rows, k = x.shape
        blocks = 2 * ((k + 63) // 64)
        q = torch.empty((rows, blocks * 16), dtype=torch.uint8, device="cuda")
        scales = q.new_empty((rows, blocks))
        launch("quant_act_mxfp4", rows, blocks, x, q, scales, k)
        raw = ex.pack_mxfp4(x)
        assert q.cpu().numpy().tobytes() + scales.cpu().numpy().tobytes() == raw
        return q, scales, ex.dequant_mxfp4(raw, rows, k)

    try:
        assert lib.wan_gpu_load_mxfp4() == lib.wan_gpu_load_mxfp4() == 0
        m, n, k = 19, 13, 97
        a, sa, x = quant(torch.randn(m, k, device="cuda").half())
        b, sb, w = quant(torch.randn(n, k, device="cuda").half())
        bias, gate = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
        res = torch.randn(m, n, device="cuda").half()
        for flags in (0, 1, 3, 5, 9, 17, 33):
            out = torch.empty_like(res, dtype=torch.float32 if flags & 32 else torch.float16)
            launch("gemm_mxfp4_nt", 2, 2, a, b, out, m, n, k, 1, flags, bias, gate, res, sa, sb)
            ref = x @ w.T
            if flags & 1:
                ref += bias.cpu()
            if flags & 2:
                ref = torch.nn.functional.gelu(ref, approximate="tanh")
            if flags & 4:
                ref = torch.nn.functional.silu(ref)
            if flags & 8:
                ref *= gate.cpu()
            if flags & 24:
                ref += res.cpu()
            torch.testing.assert_close(out.cpu().float(), ref, atol=.001, rtol=.001)
        online = sample(path, "--one-step", "--mxfp4")
        direct = sample(path, "--one-step", "--weights", "mx.wbin")
        torch.testing.assert_close(online, direct)
        assert cosine(online, sample(path, "--one-step")) > .97
    finally:
        assert lib.wan_gpu_shutdown() == 0


def test_invalid_extent(tiny, tmp_path):
    raw = bytearray((tiny[0] / "mx.wbin").read_bytes())
    count = struct.unpack_from("<I", raw, 64)[0]
    entry = next(i for i in range(128, 128 + 64 * count, 64)
                 if struct.unpack_from("<I", raw, i + 4)[0] == 4)
    size = struct.unpack_from("<Q", raw, entry + 16)[0]
    struct.pack_into("<Q", raw, entry + 16, size - 1)
    bad = tmp_path / "short.wbin"
    bad.write_bytes(raw)
    proc = sp.run([BIN, "--weights", bad], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2 and "detected sm_" not in proc.stderr
    assert "dit_upload" not in proc.stdout
