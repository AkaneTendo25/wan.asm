"""Streaming upload parity and allocation budgets for deep and wide DiTs."""
import math
import re
import struct
import subprocess as sp

import pytest
import torch
from safetensors.torch import save_file

import export_wbin as ex
from test_gpu_e2e import check_tensor, read, run_gpu, velocity


def upload_budget(path, w8, lora):
    """Compute arena sizes independently from WBIN descriptors."""
    resident = stage = scratch = 0

    def aligned(size):
        return (size + 255) & -256

    with path.open("rb") as stream:
        header = stream.read(128)
        for _ in range(struct.unpack_from("<I", header, 64)[0]):
            idx, dtype, _, size, _, rows, cols = struct.unpack_from(
                "<IIQQIII", stream.read(64))
            if dtype == 0:
                resident += aligned(size)
                continue
            stage = max(stage, size)
            quantized = w8 and idx >= 1000
            if quantized:
                resident += aligned(rows * cols) + aligned(4 * rows)
            if not quantized or lora:
                resident += aligned(2 * rows * cols)
            elif dtype == 2:
                scratch = max(scratch, 2 * rows * cols)
    peak = resident + min(stage, 64 << 20) + min(scratch, 64 << 20)
    return resident >> 10, peak >> 10


def forward(directory, expected, threshold, w8=False, lora=False):
    flags = ["--w8a8"] if w8 else []
    if lora:
        flags += ["--lora", "adapter.safetensors"]
    log = run_gpu(directory, "--weights", "model.wbin", "--noise", "noise.bin",
                  "--prompt", "prompt.bin", "--frames", "3", "--height", "8",
                  "--width", "8", "--one-step", "--dump-latent", "result", *flags)
    sizes = tuple(int(re.search(rf"dit_upload_{key}_kib=(\d+)", log)[1])
                  for key in ("resident", "peak"))
    print(f"{flags} upload KiB {sizes}")
    assert sizes == upload_budget(directory / "model.wbin", w8, lora)
    check_tensor(read(directory / "result"), expected, threshold)


@pytest.mark.parametrize("layers", [40, 64, 1], ids=["40", "64", "14b-width"])
@torch.no_grad()
def test_streaming(tmp_path, layers):
    torch.manual_seed(42)
    wide = layers == 1
    dim, hidden, heads, freq, text = ((5120, 13824, 40, 256, 4096) if wide
                                      else (128, 256, 2, 64, 64))
    model = ex.wan.WanModel(model_type="t2v", patch_size=(1, 2, 2), text_len=16,
                            in_dim=16, dim=dim, ffn_dim=hidden, freq_dim=freq,
                            text_dim=text, out_dim=16, num_heads=heads,
                            num_layers=layers, cross_attn_norm=True, qk_norm=True)
    torch.nn.init.xavier_uniform_(model.head.head.weight)
    # Keep residual variance comparable across depths.
    for block in model.blocks:
        for out in (block.self_attn.o, block.cross_attn.o, block.ffn[2]):
            out.weight.div_(math.sqrt(layers))
    x, prompt = torch.randn(16, 3, 8, 8), torch.randn(11, text)
    x.numpy().tofile(tmp_path / "noise.bin")
    prompt.numpy().tofile(tmp_path / "prompt.bin")
    config = [dim, hidden, heads, layers, 16, 16, freq, text, 16, 1, 2, 2]
    path = tmp_path / "model.wbin"
    for quant in ("fp16", "int8"):
        ex.export(path, model, 0, config, ex.wan_ids(layers), quant=quant)
        expected = velocity(model, x, prompt, 500.)
        forward(tmp_path, expected, .999 if wide else .9999)
        forward(tmp_path, expected, .99 if wide else .9999, w8=True)
        if wide:
            continue
        # Exercise the last block and ensure an ignored adapter cannot pass.
        target = model.blocks[-1].cross_attn.v.weight
        original = target.clone()
        if quant == "int8":
            scale = original.abs().amax(1, keepdim=True) / 127
            target.copy_(((original / scale).round() * scale).half())
        a, b = torch.randn(4, dim), torch.randn(dim, 4) * 5
        stem = f"blocks.{layers - 1}.cross_attn.v."
        save_file({stem + "lora_A.weight": a, stem + "lora_B.weight": b,
                   stem + "alpha": torch.tensor(4.)}, tmp_path / "adapter.safetensors")
        target.addmm_(b, a)
        merged = velocity(model, x, prompt, 500.)
        target.copy_(original)
        assert torch.cosine_similarity(merged.flatten(), expected.flatten(), 0) < .999
        forward(tmp_path, merged, .9999, w8=True, lora=True)
    if wide:
        # Keep the payload intact and invalidate only the head geometry.
        with path.open("r+b") as stream:
            stream.seek(24)
            stream.write(struct.pack("<I", heads - 1))
        with pytest.raises(sp.CalledProcessError) as error:
            forward(tmp_path, expected, .99, w8=True)
        assert error.value.returncode == 2
        assert "dit_upload" not in error.value.output
