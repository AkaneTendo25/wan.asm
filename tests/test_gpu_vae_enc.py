"""Wan2.1 causal encoder and native dataset preparation."""
import ctypes as C
import re
import struct
import subprocess

import pytest
import torch
from safetensors.torch import load_file

import export_umt5
import export_wbin as ex
from test_gpu_e2e import BIN, REF_DIR, check_tensor, run_gpu
from test_gpu_primitives import context
from test_wan_vae import make_tiny_wan_vae


def tiny():
    model = make_tiny_wan_vae()
    torch.nn.init.normal_(model.encoder.middle[1].proj.weight, std=.05)
    return model


def reference(model, rgb):
    scale = [torch.tensor(ex.WAN_VAE_MEAN), torch.tensor(ex.WAN_VAE_STD).reciprocal()]
    return model.encode((2 * rgb - 1).transpose(0, 1)[None], scale)[0]


@torch.no_grad()
def parity(model, rgb):
    import test_gpu_primitives as drv

    params, ids, config = ex._pack_wan_vae_state(model.state_dict(), encoder=True)
    header = struct.pack("<8sII12I", b"WANASM01", 1, 7, *config, 0, 0, 0, 1)
    weights = [(v.half() if v.ndim == 2 else v).contiguous().cuda() for v in params.values()]
    table = (C.c_uint64 * (max(ids) + 1))()
    for i, tensor in zip(ids, weights):
        table[i] = tensor.data_ptr()
    t, _, h, w = rgb.shape
    x = rgb.contiguous().cuda()
    z = torch.empty(16, 1 + t // 4, h // 8, w // 8, device="cuda")
    torch.cuda.synchronize()
    encode = drv.lib.wan_gpu_encode
    encode.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p]
    assert encode(header, table, x.data_ptr(), t, h, w, z.data_ptr()) == 0
    assert drv.lib.wan_gpu_sync() == 0
    check_tensor(z.cpu(), reference(model, rgb), .9995, .005)


@pytest.mark.parametrize("frames", [1, 5, 17])
def test_encoder(context, frames):
    model = tiny()
    parity(model, torch.rand(frames, 3, 32, 48))


def test_real_encoder(context):
    path = next((p for p in REF_DIR.glob("*") if p.name.lower() in
                 ("wan2.1_vae.pth", "wan2.1_vae.safetensors", "wan_2.1_vae.pth")), None)
    if path is None:
        pytest.skip("No raw Wan2.1 VAE in WAN_REF_DIR")
    model = make_tiny_wan_vae(dim=96)
    model.load_state_dict(ex.checkpoint(path))
    parity(model, torch.rand(5, 3, 32, 48))

def y4m(path, frames, h=64, w=64):
    rgb = []
    with path.open("wb") as file:
        file.write(f"YUV4MPEG2 W{w} H{h} F16:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n".encode())
        for _ in range(frames):
            file.write(b"FRAME\n")
            y = torch.randint(256, (h, w), dtype=torch.uint8)
            uv = torch.randint(256, (2, h // 2, w // 2), dtype=torch.uint8)
            file.write(y.numpy().tobytes())
            file.write(uv.numpy().tobytes())
            u, v = (uv.float() - 128).repeat_interleave(2, 1).repeat_interleave(2, 2)
            rgb.append(torch.stack([y + 1.402*v, y - .344136*u - .714136*v, y + 1.772*u]))
    return torch.stack(rgb).div(255).clamp(0, 1)


PACK = ["--pack-wds", "--input-dir", "clips", "--vae-enc", "enc.wbin", "--out", "set.wds"]


def records(path, count, frames):
    data = (path / "set.wds").read_bytes()
    assert struct.unpack_from("<8s7I28x", data) == (b"WANDAT01", 1, count, frames, 8, 8, 16, 64)
    rows = torch.frombuffer(bytearray(data[64:]), dtype=torch.float16).float().view(count, -1)
    assert rows.isfinite().all()
    return rows.split([16 * frames * 64, 16 * 64], dim=1)


@torch.no_grad()
def test_pack_video_train(tmp_path):
    ex.fixtures(tmp_path)
    export_umt5.export(tmp_path / "t5")
    model = tiny()
    ex.export_wan_vae_enc_state(tmp_path / "enc.wbin", model.state_dict())
    clips = tmp_path / "clips"
    clips.mkdir()
    expected = {}
    for stem in ("fox", "bird"):
        rgb = y4m(clips / f"{stem}.y4m", 6)
        (clips / f"{stem}.txt").write_text(stem + "\n")
        run_gpu(tmp_path, "--weights", "WanTiny.wbin", "--noise", "noise.bin", "--one-step",
                "--t5", "t5", "--prompt-text", stem, "--dump-prompt", stem, "--dump-latent", "one")
        expected[stem] = reference(model, rgb[:5])
    run_gpu(tmp_path, *PACK, "--threads", "2", "--t5", "t5", "--frames", "5")
    z, prompts = records(tmp_path, 2, 2)
    for i, stem in enumerate(sorted(expected)):
        check_tensor(z[i], expected[stem], .999, .005)
        p = torch.frombuffer(bytearray((tmp_path / stem).read_bytes()), dtype=torch.float32)
        assert torch.equal(prompts[i, :p.numel()], p.half().float())
        assert not prompts[i, p.numel():].count_nonzero()
    out = run_gpu(tmp_path, "--weights", "WanTiny.wbin", "--train", "--train-data", "set.wds",
                  "--train-steps", "6", "--fixed-sample", "--lr", "1e-3", "--save-lora", "tuned.safetensors")
    losses = list(map(int, re.findall(r"loss_e6=(\d+)", out)))
    print("loss_e6", losses)
    assert len(losses) == 6 and all(a > b > 0 for a, b in zip(losses, losses[1:]))
    weights = load_file(tmp_path / "tuned.safetensors")
    assert weights and all(v.isfinite().all() for v in weights.values())


@torch.no_grad()
def test_pack_ppm(tmp_path):
    model = tiny()
    state = {k.replace("conv1.", "quant_conv.") if k.startswith("conv1.") else k: v
             for k, v in model.state_dict().items()}
    ex.export_wan_vae_enc_state(tmp_path / "enc.wbin", state)
    clips = tmp_path / "clips"
    clips.mkdir()
    pixels = torch.randint(256, (64, 64, 3), dtype=torch.uint8)
    (clips / "a.ppm").write_bytes(b"P6\n# test\n64 64\n255\n" + pixels.numpy().tobytes())
    p = torch.randn(4, 64)
    p.numpy().tofile(clips / "a.bin")
    (clips / "a.txt").write_text("ignored")
    run_gpu(tmp_path, *PACK, "--prompt-dim", "64")
    z, prompts = records(tmp_path, 1, 1)
    check_tensor(z, reference(model, pixels.permute(2, 0, 1)[None] / 255), .999, .005)
    assert torch.equal(prompts[0, :256], p.half().float().flatten())
    assert not prompts[0, 256:].count_nonzero()
    for i, bad in enumerate((b"P6 64 64 255\nshort", b"P6 63 64 255\n" + bytes(63 * 64 * 3))):
        (clips / "a.ppm").write_bytes(bad)
        with pytest.raises(subprocess.CalledProcessError) as err:
            run_gpu(tmp_path, *PACK[:-1], f"bad{i}.wds", "--prompt-dim", "64")
        assert err.value.returncode == 2

@pytest.mark.parametrize("error", ["mixed", "frames", "chroma", "limited", "prompt", "tensor"])
def test_pack_rejects(tmp_path, error):
    clips = tmp_path / "clips"
    clips.mkdir()
    path = tmp_path / "enc.wbin"
    ex.export_wan_vae_enc_state(path, tiny().state_dict())
    y4m(clips / "a.y4m", 2 if error == "frames" else 1)
    (clips / "a.bin").write_bytes(bytes(255 if error == "prompt" else 256))
    if error == "mixed":
        y4m(clips / "b.y4m", 1, w=48)
        (clips / "b.bin").write_bytes(bytes(256))
    if error == "chroma":
        video = clips / "a.y4m"
        video.write_bytes(video.read_bytes().replace(b"C420jpeg", b"C420p10"))
    if error == "limited":
        video = clips / "a.y4m"
        video.write_bytes(video.read_bytes().replace(b"XCOLORRANGE=FULL", b"XCOLORRANGE=LIMITED", 1))
    if error == "tensor":
        with path.open("r+b") as f:
            f.seek(128)
            f.write(struct.pack("<I", 999))
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_gpu(tmp_path, *PACK, "--prompt-dim", "64")
    assert err.value.returncode == 2
    output = tmp_path / "set.wds"
    assert not output.exists()


def test_pack_retry(tmp_path):
    ex.export_wan_vae_enc_state(tmp_path / "enc.wbin", tiny().state_dict())
    clips = tmp_path / "clips"
    clips.mkdir()
    for name in ("a", "b"):
        y4m(clips / f"{name}.y4m", 1)
    (clips / "a.bin").write_bytes(bytes(256))
    args = [*PACK, "--prompt-dim", "64", "--prompt-length", "16"]
    output = tmp_path / "set.wds"
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_gpu(tmp_path, *args)
    assert err.value.returncode == 2 and not output.exists()
    (clips / "b.bin").write_bytes(bytes(256))
    run_gpu(tmp_path, *args)
    records(tmp_path, 2, 1)
    data = output.read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        run_gpu(tmp_path, *args)
    assert output.read_bytes() == data


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_invalid_latent_scaling(tmp_path, value):
    with pytest.raises(ValueError, match="Invalid latent scaling"):
        ex.export_wan_vae_enc_state(tmp_path / "enc.wbin", tiny().state_dict(), std=[value] * 16)
