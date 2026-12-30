"""CUDA executable checks against the independent PyTorch model and decoders."""
import ctypes as C
import os
from pathlib import Path
import re
import subprocess as sp

import pytest
import torch
from safetensors.torch import save_file

import export_wbin as ex
from test_e2e_synthetic import read
from test_wan_vae import make_tiny_wan_vae


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/wan_gpu.asm.bin"
REF_DIR = Path(os.getenv("WAN_REF_DIR", ROOT / "build/v3_ref")).resolve()
REAL_TAE = REF_DIR / "taew2_1.wbin"
REAL_VAE = REF_DIR / "wan_2.1_vae.wbin"


def run_gpu(directory, *args):
    return sp.check_output([BIN, *args], cwd=directory, text=True, timeout=120)


def test_gpu_elf():
    assert BIN.stat().st_size < 384 * 1024
    dynamic = sp.check_output(["readelf", "-Wd", BIN], text=True)
    assert "TEXTREL" not in dynamic
    assert re.findall(r"\(NEEDED\).*?\[(.*?)\]", dynamic) == ["libcuda.so.1"]
    symbols = sp.check_output(["readelf", "-W", "--dyn-syms", BIN], text=True)
    imports = re.findall(r"\bUND[ \t]+(\S+)", symbols)
    assert imports and all(name.startswith("cu") for name in imports), imports


def test_gpu_info(tmp_path):
    assert torch.cuda.get_device_name(0) in run_gpu(tmp_path, "--gpu-info")


def check_tensor(actual, expected, threshold=.999, max_relative=None):
    assert actual.numel() == expected.numel()
    a, b = actual.flatten().double(), expected.flatten().double()
    cos = torch.cosine_similarity(a, b, dim=0).item()
    relative = ((a - b).norm() / b.norm()).item()
    print(f"cos={cos:.9f} rel_l2={relative:.6g}")
    assert cos > threshold
    if max_relative is not None:
        assert relative < max_relative


def sample(directory, *args, output="latent.bin"):
    run_gpu(directory, "--weights", "WanTiny.wbin", "--noise", "noise.bin",
            "--prompt", "prompt.bin", "--frames", "3", "--height", "8",
            "--width", "8", "--dump-latent", output, *args)
    return read(directory / output).view(16, 3, 8, 8)


def velocity(model, x, prompt, time):
    return model([x], torch.tensor([time]), [prompt], 48)[0]


@pytest.mark.parametrize("lora", [0, 4, 64])
@torch.no_grad()
def test_gpu_one_step(tmp_path, lora):
    model, _, noise, prompt = ex.fixtures(tmp_path)
    args = ["--one-step"]
    if lora:
        base = velocity(model, noise, prompt, 500.)
        a = torch.randn(lora, 128) * .4
        b = torch.randn(128, lora) * .4
        stem = "blocks.0.self_attn.v."
        save_file({stem + "lora_A.weight": a, stem + "lora_B.weight": b,
                   stem + "alpha": torch.tensor(lora / 2.)},
                  tmp_path / "adapter.safetensors")
        model.blocks[0].self_attn.v.weight.addmm_(b, a, alpha=.75)
        args.extend(["--lora", "adapter.safetensors", "--lora-scale", "1.5"])
    expected = velocity(model, noise, prompt, 500.)
    if lora:
        # A silently ignored adapter must fail the cosine check.
        assert torch.cosine_similarity(base.flatten(), expected.flatten(), dim=0) < .999
    check_tensor(sample(tmp_path, *args), expected, max_relative=None if lora else .005)


EULER = ["--steps", "4", "--shift", "1.0"]


@pytest.mark.parametrize("cfg", [False, True])
@torch.no_grad()
def test_gpu_euler(tmp_path, cfg):
    model, _, x, prompt = ex.fixtures(tmp_path)
    args = EULER.copy()
    if cfg:
        negative = torch.randn_like(prompt)
        negative.numpy().tofile(tmp_path / "negative.bin")
        args.extend(["--cfg", "5.0", "--neg-prompt-file", "negative.bin"])
    for time in (1000., 750., 500., 250.):
        v = velocity(model, x, prompt, time)
        if cfg:
            uncond = velocity(model, x, negative, time)
            v = uncond + 5 * (v - uncond)
        x = x - .25 * v
    check_tensor(sample(tmp_path, *args), x)


@pytest.mark.parametrize("quant", ["fp16", "int8"])
def test_gpu_dmd(tmp_path, quant):
    model, _, _, _ = ex.fixtures(tmp_path)
    ex.export(tmp_path / "weights", model, 1,
              [128, 256, 2, 2, 16, 16, 64, 64, 16, 1, 2, 2],
              ex.wan_ids(2), quant=quant)
    args = ["--weights", "weights", "--prompt", "prompt.bin", "--seed", "77",
            "--frames", "3", "--height", "8", "--width", "8", "--dmd",
            "--timesteps", "1000,757,522,250", "--dump-latent", "result"]
    sp.run([ROOT / "build/wan.asm.bin", *args], cwd=tmp_path, check=True, timeout=60)
    expected = read(tmp_path / "result")
    run_gpu(tmp_path, *args, *(["--w8a8"] if quant == "int8" else []))
    check_tensor(read(tmp_path / "result"), expected, .995 if quant == "int8" else .999)


def test_gpu_text_cfg(tmp_path):
    import export_umt5

    ex.fixtures(tmp_path)
    export_umt5.export(tmp_path / "encoder")
    args = ["--weights", "WanTiny.wbin", "--noise", "noise.bin", "--one-step",
            "--t5", "encoder", "--threads", "3"]
    for text, path in [("fox", "pos"), ("fog", "neg")]:
        run_gpu(tmp_path, *args, "--prompt-text", text, "--dump-prompt", path,
                "--dump-latent", "one")
    run_gpu(tmp_path, *args, "--prompt-text", "fox", "--cfg", "5",
            "--neg-prompt", "fog", "--dump-latent", "text")
    run_gpu(tmp_path, *args, "--prompt", "pos", "--cfg", "5",
            "--neg-prompt-file", "neg", "--dump-latent", "raw")
    assert (tmp_path / "raw").read_bytes() == (tmp_path / "text").read_bytes()
    assert (tmp_path / "raw").read_bytes() != (tmp_path / "one").read_bytes()


def test_gpu_cache_budget(tmp_path):
    ex.fixtures(tmp_path)
    args = ["--weights", "WanTiny.wbin", "--prompt", "prompt.bin", "--seed", "77",
            "--frames", "3", "--height", "8", "--width", "8", "--steps", "20",
            "--cfg", "5", "--neg-prompt-file", "prompt.bin", "--dump-latent", "cached"]
    for threshold, skips in [("0.01", 0), ("0.12", 4), ("0.3", 5)]:
        log = run_gpu(tmp_path, *args, "--magcache", threshold)
        assert f"skipped={skips}" in log.splitlines()
        assert read(tmp_path / "cached").isfinite().all()


def check_video(path):
    header, data = path.read_bytes().split(b"\n", 1)
    assert header == b"YUV4MPEG2 W64 H64 F16:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL"
    stride = 6 + 64 * 64 * 3 // 2
    assert len(data) == 9 * stride
    for offset in range(0, len(data), stride):
        assert data[offset:offset + 6] == b"FRAME\n"
        assert len(set(data[offset + 6:offset + stride])) > 1


@pytest.mark.parametrize("flags", [
    ["--sage-attn"], ["--w8a8"], ["--magcache", "0.12"],
    ["--sage-attn", "--w8a8", "--magcache", "0.12"],
])
def test_gpu_acceleration(tmp_path, flags):
    ex.fixtures(tmp_path)
    args = [*EULER, "--taehv", "TAEHVTiny.wbin", *flags]
    first = sample(tmp_path, *args, "--out", "a.y4m")
    assert first.isfinite().all() and first.std() > 0
    check_video(tmp_path / "a.y4m")
    second = sample(tmp_path, *args, "--out", "b.y4m", output="second.bin")
    torch.testing.assert_close(first, second)
    assert (tmp_path / "a.y4m").read_bytes() == (tmp_path / "b.y4m").read_bytes()


def test_gpu_live_preview(tmp_path):
    ex.fixtures(tmp_path)
    preview = tmp_path / "preview"
    preview.mkdir()
    sample(tmp_path, *EULER, "--taehv", "TAEHVTiny.wbin", "--out", "out.y4m",
           "--live-preview", preview)
    check_video(tmp_path / "out.y4m")
    files = sorted(preview.glob("*.ppm"))
    assert [p.name for p in files] == [f"step_{i:02d}.ppm" for i in range(1, 5)]
    for path in files:
        header = re.fullmatch(rb"P6\s+64\s+64\s+255\s(.+)", path.read_bytes(), re.S)
        assert header and len(header[1]) == 64 * 64 * 3
    assert files[0].read_bytes() != files[-1].read_bytes()


def decode(directory, flag, weights, latent):
    _, t, h, w = latent.shape
    latent.numpy().tofile(directory / "latent.bin")
    log = run_gpu(directory, "--decode-only", flag, weights, "--noise", "latent.bin",
                  "--frames", str(t), "--height", str(h), "--width", str(w),
                  "--dump-rgb", "rgb.bin")
    rgb = read(directory / "rgb.bin").view(4 * t - 3, 3, 8 * h, 8 * w)
    assert 0 <= rgb.min() <= rgb.max() <= 1
    return rgb, log


@torch.no_grad()
@pytest.mark.parametrize("quant", ["fp16", "int8"])
def test_gpu_taehv(tmp_path, quant):
    _, decoder, x, _ = ex.fixtures(tmp_path)
    if quant == "int8":
        ex.export_decoder(tmp_path / "TAEHVTiny.wbin", decoder, quant=quant)
    expected = ex.decode_ref(decoder, x.transpose(0, 1)[None])[0]
    actual, _ = decode(tmp_path, "--taehv", "TAEHVTiny.wbin", x)
    check_tensor(actual, expected, .9995)


@torch.no_grad()
@pytest.mark.parametrize("frames,quant", [(1, "fp16"), (3, "fp16"), (6, "fp16"), (6, "int8")])
def test_gpu_wan_vae(tmp_path, frames, quant):
    model = make_tiny_wan_vae()
    weights = tmp_path / "WanVAETiny.wbin"
    ex.export_wan_vae_state(weights, model.state_dict(), kind=4, quant=quant)
    x = torch.randn(16, frames, 4, 6)
    scale = [torch.tensor(ex.WAN_VAE_MEAN), 1 / torch.tensor(ex.WAN_VAE_STD)]
    ref = model.decode(x[None], scale)[0].clamp(-1, 1)
    expected = (ref.transpose(0, 1) + 1) * .5
    actual, _ = decode(tmp_path, "--vae", weights, x)
    check_tensor(actual, expected, .9995)


@pytest.mark.parametrize("weights,flag,budget", [
    (REAL_TAE, "--taehv", 200_000), (REAL_VAE, "--vae", 2_000_000),
])
def test_gpu_real_decode(tmp_path, weights, flag, budget):
    if not weights.is_file():
        pytest.skip(f"{weights.name} unavailable")
    z = torch.randn(16, 2, 2, 4, generator=torch.Generator().manual_seed(17))
    actual, _ = decode(tmp_path, flag, weights, z)
    expected = torch.empty_like(actual)
    lib = C.CDLL(str(ROOT / "build/libwan_kernels.so"))
    lib.pool_start(1)
    try:
        blob = weights.read_bytes()
        lib.decode_rect(blob, len(blob), C.c_void_p(z.data_ptr()), 2,
                        C.c_void_p(expected.data_ptr()), 4, 2)
    finally:
        lib.pool_stop()
    check_tensor(actual, expected, .9995)

    x = torch.randn(16, 5, 60, 104, generator=torch.Generator().manual_seed(7))
    rgb, log = decode(tmp_path, flag, weights, x)
    assert rgb.shape == (17, 3, 480, 832) and rgb.std() > 0
    timing = re.search(r"\bdecode_us=(\d+)\b", log)
    assert timing, log
    print(timing[0])
    assert 0 < int(timing[1]) < budget
