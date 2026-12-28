"""NVFP4 WBIN, trainer CLI and native Blackwell training checks."""
import ctypes as C
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

import export_wbin as ex
from test_sm120_nvfp4 import dequant, quant_ref
from test_wan_large_offsets import PROBE
from verify_lora_comfy import verify

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/wan_gpu.asm.bin"


def test_export(tmp_path):
    subprocess.run([sys.executable, ROOT / "tools/export_wbin.py", "--mode", "tiny",
                    "--quant", "nvfp4", "--out", tmp_path], check=True)
    data = (tmp_path / "WanTiny.wbin").read_bytes()
    torch.manual_seed(42)
    model = ex.wan_tiny()
    state = model.state_dict()
    assert struct.unpack_from("<I", data, 64)[0] == len(state)
    count = 0
    for i, (idx, t) in enumerate(zip(ex.wan_ids(2), state.values(), strict=True)):
        key, kind, pos, size = struct.unpack_from("<IIQQ", data, 128 + 64*i)
        assert idx == key and pos % 64 == 0
        if idx < 1000 or (idx-1000) % 64 not in (1, 3, 5, 7, 13, 15, 17, 19, 23, 25):
            assert kind in (0, 2)
            continue
        count += 1
        rows, cols = t.shape
        tiles = (cols+63)//64
        assert kind == 5 and size == rows*tiles*36 + 4
        buf = torch.frombuffer(bytearray(data[pos:pos+size]), dtype=torch.uint8)
        q, s, a = buf.split((rows*tiles*32, rows*tiles*4, 4))
        actual = q.view(rows, -1), s.view(rows, -1), a.view(torch.float32).reshape(())
        expected = quant_ref(t.half())
        assert all(torch.equal(x, y) for x, y in zip(actual, expected))
        assert torch.equal(dequant(actual, cols), dequant(expected, cols))
    assert count == 20
    for x in (torch.zeros(3, 72), torch.randn(4, 72).half()):
        q, s, a = quant_ref(x)
        assert ex.pack_nvfp4(x) == q.numpy().tobytes() + s.numpy().tobytes() + a.numpy().tobytes()


def test_shards(tmp_path):
    state = {k: v.bfloat16() for k, v in ex.wan_tiny().state_dict().items()}
    cfg = dict(dim=128, ffn_dim=256, num_heads=2, num_layers=2,
               freq_dim=64, text_dim=64, text_len=16)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    files = {}
    for i in range(2):
        part = dict(list(state.items())[i::2])
        name = f"part-{i}.safetensors"
        save_file(part, tmp_path / name)
        files.update(dict.fromkeys(part, name))
    ex.convert_wan(tmp_path, tmp_path / "plain.wbin", quant="nvfp4")
    index = tmp_path / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": files}))
    for src in (tmp_path, index):
        ex.convert_wan(src, tmp_path / "indexed.wbin", quant="nvfp4")
        assert (tmp_path / "plain.wbin").read_bytes() == (tmp_path / "indexed.wbin").read_bytes()


def test_large_layout(tmp_path, monkeypatch):
    # Build the actual 40-layer schema without allocating its parameters.
    d, f, layers, seq, length, rank = 5120, 13824, 40, 1560, 512, 16
    with torch.device("meta"):
        state = ex.wan.WanModel(model_type="t2v", patch_size=(1, 2, 2), text_len=length,
                                in_dim=16, dim=d, ffn_dim=f, freq_dim=256, text_dim=4096,
                                out_dim=16, num_heads=40, num_layers=layers, qk_norm=True,
                                cross_attn_norm=True, eps=1e-6).state_dict()
    monkeypatch.setattr(ex, "checkpoint", lambda _: state)
    captured = []
    monkeypatch.setattr(ex, "write_state", lambda *args, **kw: captured.append(args))
    ex.convert_wan(tmp_path, tmp_path / "wan.wbin", quant="nvfp4")
    _, weights, kind, config, ids = captured[0]
    assert config == [d, f, 40, layers, 16, 16, 256, 4096, length, 1, 2, 2]
    table = bytearray(struct.pack("<8sII13I60x", b"WANASM01", 1, kind, *config, len(ids)))
    pos = 128 + 64*len(ids)
    arenas = {0: 0, 2: 0, 5: 0}
    matrices = 0
    for idx, (name, tensor) in zip(ids, weights.items(), strict=True):
        shape, size, dtype = tensor.shape, tensor.numel()*4, 0
        if name.endswith("weight") and tensor.ndim >= 2 and not name.startswith("time_"):
            shape = tensor.flatten(1).shape
            dtype, size = 2, tensor.numel()*2
            if idx >= 1000:
                dtype, size = 5, tensor.numel()//16*9 + 4
                matrices += 1
        table.extend(ex.tensor_entry(idx, dtype, pos, size, shape))
        pos = (pos + size + 63) & -64
        arenas[dtype] += (size + 255) & -256
    assert matrices == 400 and pos > 2**32
    # Exercise the GPU validator against the directory alone, including truncation.
    src = "%define GPU_EXE\n%define nv_requires_train fatal\n%define nv_incompatible fatal\n"
    src += "default rel\nsection .data\narg_mxfp4: dq 0\narg_qlora_nvfp4: dq 1\n" + PROBE
    (tmp_path / "probe.asm").write_text(src)
    subprocess.run(["nasm", "-f", "elf64", f"-I{ROOT}/asm/", "probe.asm"], cwd=tmp_path, check=True)
    subprocess.run(["ld", "-shared", "-Bsymbolic", "-z", "noexecstack", "probe.o",
                    "-o", "probe.so"], cwd=tmp_path, check=True)
    check = C.CDLL(str(tmp_path / "probe.so")).check_wbin
    check.argtypes = [C.c_void_p, C.c_size_t]
    check.restype = C.c_int64
    directory = C.create_string_buffer(bytes(table))
    assert check(directory, pos) == C.addressof(directory)
    assert check(directory, pos % 2**32) == -1
    entry = 128 + ids.index(1001)*64
    size = struct.unpack_from("<Q", table, entry+16)[0]
    struct.pack_into("<Q", directory, entry+16, size-4)
    assert check(directory, pos) == -1  # missing amax
    struct.pack_into("<I", directory, entry+4, 3)
    assert check(directory, pos) == -1

    # Requested allocation bytes for F=1, no CFG, default four time slots.
    e, ff, latent = seq*d, seq*f, seq*64
    budget = dict(weights=sum(arenas.values()), time_half=2*d*(256+7*d),
                  kv=8*length*d*layers, dit=27*e + 3*ff + 4*seq + 52*d +
                  2*length*d + 8*4096*length + 12*latent + 16*seq*64 + 32,
                  adapters=18*(18*d+2*f)*rank*layers, checkpoints=2*layers*e,
                  training=16*ff + 66*e + 4*seq*rank + 6*latent + 8,
                  activation=ff//16*9+4, transpose=d*f//16*9)
    print("WBIN", pos, "arenas", arenas, "budget", budget, "total", sum(budget.values()))
    assert sum(budget.values()) < 26 * 2**30
    assert budget["transpose"] < 40 * 2**20


def test_reject_int8_weights(tmp_path):
    subprocess.run([sys.executable, ROOT / "tools/export_wbin.py", "--mode", "tiny",
                    "--quant", "int8", "--out", tmp_path], check=True)
    weights = tmp_path / "WanTiny.wbin"
    data = weights.read_bytes()
    count = struct.unpack_from("<I", data, 64)[0]
    assert any(struct.unpack_from("<I", data, 132 + 64*i)[0] == 3 for i in range(count))
    p = subprocess.run([BIN, "--train", "--qlora-nvfp4", "--weights", weights],
                       capture_output=True, text=True, timeout=30)
    assert p.returncode > 0, p
    assert "--qlora-nvfp4 is incompatible with" in p.stderr and "INT8 weights" in p.stderr, p


def test_cli(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA driver required")

    def reject(args, message):
        p = subprocess.run([BIN, "--qlora-nvfp4", *args], capture_output=True, text=True)
        assert p.returncode > 0 and message in p.stderr, p
    ex.fixtures(tmp_path, "nvfp4")
    p = subprocess.run([BIN, "--weights", tmp_path / "WanTiny.wbin", "--train"],
                       capture_output=True, text=True)
    assert p.returncode > 0 and "--qlora-nvfp4" in p.stderr
    reject([], "--train")
    for option in ("--mxfp4", "--w8a8", "--lora a", "--dmd", "--decode-only",
                   "--preview-after a"):
        reject(["--train", *option.split()], "incompatible")
    if torch.cuda.get_device_capability() < (12, 0):
        reject(["--train"], "qlora-nvfp4 requires sm_120+")


@pytest.mark.parametrize("source", ["fp16", "nvfp4", "safetensors", "wide"])
def test_train(tmp_path, source):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires native sm_120")
    model, _, x, prompt = ex.fixtures(tmp_path, "nvfp4" if source == "nvfp4" else "fp16")
    weights = "WanTiny.wbin"
    hidden = 256
    if source == "wide":
        hidden = 320
        model.blocks = torch.nn.ModuleList(
            type(block)(128, hidden, 2, cross_attn_norm=True) for block in model.blocks)
        ex.export(tmp_path / weights, model, 0,
                  [128, hidden, 2, 2, 16, 16, 64, 64, 16, 1, 2, 2], ex.wan_ids(2))
    if source == "safetensors":
        weights = "model.safetensors"
        save_file(model.half().state_dict(), tmp_path / weights)
    data = struct.pack("<8s7I28x", b"WANDAT01", 1, 1, 3, 8, 8, 16, 64)
    data += x.half().numpy().tobytes()
    data += torch.nn.functional.pad(prompt, (0, 0, 0, 5)).half().numpy().tobytes()
    (tmp_path / "tiny.wds").write_bytes(data)
    args = [BIN, "--weights", weights, "--seed", "1337", "--frames", "3", "--height", "8",
            "--width", "8", "--train", "--qlora-nvfp4", "--train-data", "tiny.wds",
            "--train-steps", "12", "--fixed-sample", "--lr", "1e-3", "--save-lora", "lora.safetensors"]
    runs = []
    for _ in range(2):
        out = subprocess.check_output(args, cwd=tmp_path, text=True, timeout=120)
        assert "ptx_modules_loaded=0\n" in out
        losses = list(map(int, re.findall(r"loss_e6=(\d+)", out)))
        assert len(losses) == 12 and losses[-1] < losses[0]
        verify(load_file(tmp_path / "lora.safetensors"), 2, 128, hidden, 16)
        runs.append((tmp_path / "lora.safetensors").read_bytes())
    assert runs[0] == runs[1]
