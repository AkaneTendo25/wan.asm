"""Run with native Windows Python. Only the parity oracle executes under WSL."""
import json
import os
import re
import struct
import subprocess as sp
import sys
from pathlib import Path

import pytest

if sys.platform != "win32":
    pytest.skip("native Windows CUDA executable", allow_module_level=True)

import torch
from safetensors.torch import load_file, save_file

import export_umt5
import export_wbin as ex
from test_wan_vae import make_tiny_wan_vae
from verify_lora_comfy import verify

BUILD = Path(__file__).resolve().parents[1] / "build"
EXE = BUILD / "wan_gpu.exe"
ELF = BUILD / "wan_gpu.asm.bin"
SHAPE = ["--frames", "3", "--height", "8", "--width", "8"]
INPUT = ["--noise", "noise.bin", "--prompt", "prompt.bin", *SHAPE]
EULER = ["--steps", "4", "--shift", "1.0"]


def test_pe():
    data = EXE.read_bytes()
    assert data[:2] == b"MZ" and len(data) < 409600

    def unpack(fmt, offset):
        return struct.unpack_from("<" + fmt, data, offset)

    def string(offset):
        return data[offset:data.index(0, offset)].decode("ascii")

    pe, = unpack("I", 60)
    assert unpack("4sHH", pe) == (b"PE\0\0", 0x8664, 5)
    opt = pe + 24
    assert unpack("H", opt) == (0x20B,)
    assert unpack("II", opt + 32) == (4096, 4096)
    assert unpack("HHQQ", opt + 68) == (3, 0x140, 0x400000, 0x100000)
    sections = {}
    for i in range(5):
        row = opt + 240 + 40 * i
        name, size, rva, raw, start = unpack("8sIIII", row)
        assert not raw or start == rva
        sections[name.rstrip(b"\0")] = (rva, size, unpack("I", row + 36)[0])
    assert sections[b".text"][2] == 0x60000020
    assert all(not flags & 0x20000000 for name, (_, _, flags) in sections.items()
               if name != b".text")
    reloc, size = unpack("II", opt + 112 + 5 * 8)
    assert size == 12 and unpack("IIHH", reloc) == (4096, 12, 0, 0)
    desc, size = unpack("II", opt + 120)
    assert size == 40 and data[desc + 20:desc + 40] == bytes(20)
    ilt, _, _, dll, iat = unpack("5I", desc)
    assert string(dll).lower() == "kernel32.dll"
    assert unpack("II", opt + 112 + 13 * 8) == (0, 0)  # No delay imports
    base, length, flags = sections[b".data"]
    assert flags & 0x80000000 and base <= iat < base + length
    names = []
    while True:
        offset = 8 * len(names)
        hint, = unpack("Q", ilt + offset)
        assert unpack("Q", iat + offset) == (hint,)
        if not hint:
            break
        names.append(string(hint + 2))
    assert {"GetProcAddress", "LoadLibraryA", "CreateThread", "DeleteFileA"} <= set(names)
    assert not any(name.startswith("cu") for name in names)
    print(len(data), string(dll), names)


def run(path, *args):
    return sp.check_output([EXE, *args], cwd=path, text=True, timeout=120)


def read(path):
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.float32)


def compare(label, actual, expected):
    score = torch.cosine_similarity(actual.flatten().double(), expected.flatten().double(), 0)
    print(f"{label} cos={score:.10f}")
    assert score > .9999


def test_info(tmp_path):
    assert torch.cuda.get_device_name() in run(tmp_path, "--gpu-info")


@pytest.mark.parametrize("one", [True, False], ids=["one-step", "euler"])
@torch.no_grad()
def test_parity(tmp_path, one):
    model, _, x, prompt = ex.fixtures(tmp_path)
    for time in ([500.] if one else [1000., 750., 500., 250.]):
        velocity = model([x], torch.tensor([time]), [prompt], 48)[0]
        x = velocity if one else x - .25 * velocity
    args = ["--weights", "WanTiny.wbin", *INPUT, *(["--one-step"] if one else EULER)]
    decoder = ["--taehv", "TAEHVTiny.wbin"]
    targets = [("win", [EXE])]
    if ELF.is_file():
        distro = os.environ.get("WAN_WSL_DISTRO")
        wsl = ["wsl.exe", *(["-d", distro] if distro else []), "--exec"]
        try:
            binary = sp.check_output([*wsl, "wslpath", "-u", str(ELF)], timeout=30)
        except (FileNotFoundError, sp.CalledProcessError, sp.TimeoutExpired):
            print("WSL unavailable, comparing Windows with PyTorch only")
        else:
            targets.append(("linux", [*wsl, binary.decode().strip()]))
    for target, command in targets:
        latent = f"{target}.bin"
        video = ["--out", f"{target}.y4m", *decoder]
        # --one-step returns velocity before the decoder in the shared CLI.
        sp.run([*command, *args, "--dump-latent", latent, *([] if one else video)],
               cwd=tmp_path, timeout=120, check=True)
        if one:
            sp.run([*command, "--decode-only", "--noise", latent, *SHAPE, *video],
                   cwd=tmp_path, timeout=120, check=True)
    windows = read(tmp_path / "win.bin")
    compare("win", windows, x)
    video = (tmp_path / "win.y4m").read_bytes()
    assert video.startswith(b"YUV4MPEG2 W64 H64 ") and video.count(b"FRAME\n") == 9
    if len(targets) == 1:
        return
    compare("WSL", windows, read(tmp_path / "linux.bin"))
    assert video == (tmp_path / "linux.y4m").read_bytes()
    print(f"identical Y4M ({len(video)} bytes)")


def test_acceleration_preview(tmp_path):
    ex.fixtures(tmp_path)
    folder = tmp_path / "live preview"
    folder.mkdir()
    args = ["--weights", "WanTiny.wbin", *INPUT, "--taehv", "TAEHVTiny.wbin",
            "--dump-latent", "result", "--out", "out.y4m"]
    run(tmp_path, *args, *EULER)
    baseline = read(tmp_path / "result")
    for flag in ("--w8a8", "--sage-attn"):
        run(tmp_path, *args, *EULER, flag, "--live-preview", folder)
        result = read(tmp_path / "result")
        assert result.isfinite().all() and not torch.equal(result, baseline)
        assert torch.cosine_similarity(result, baseline, 0) > .99
        assert len(list(folder.glob("step_*.ppm"))) == 4
    log = run(tmp_path, *args, "--steps", "20", "--magcache", "0.12",
              "--cfg", "5", "--neg-prompt-file", "prompt.bin")
    assert "skipped=4" in log.splitlines()


def test_checkpoint(tmp_path):
    model, _, _, _ = ex.fixtures(tmp_path)
    folder = tmp_path / "model files"
    folder.mkdir()
    state = model.state_dict()
    file = folder / "model.safetensors"
    save_file(state, file)
    manifest = {"weight_map": dict.fromkeys(state, file.name)}
    (folder / "model.safetensors.index.json").write_text(json.dumps(manifest))
    for weights in ("WanTiny.wbin", file.as_posix(), folder, str(folder) + "\\"):
        run(tmp_path, "--weights", weights, *INPUT, "--one-step", "--dump-latent", "out")
        result = read(tmp_path / "out")
        if weights == "WanTiny.wbin":
            reference = result
        else:
            compare("checkpoint", result, reference)


def test_text(tmp_path):
    ex.fixtures(tmp_path)
    export_umt5.export(tmp_path / "encoder")
    args = ["--weights", "WanTiny.wbin", "--noise", "noise.bin", "--one-step",
            "--t5", "encoder", "--prompt-text", 'a "red" fox', "--cfg", "5",
            "--neg-prompt", "fog"]
    for threads in ("1", "4"):
        run(tmp_path, *args, "--threads", threads, "--dump-latent", threads)
    assert (tmp_path / "1").read_bytes() == (tmp_path / "4").read_bytes()


def test_train(tmp_path):
    _, _, x, prompt = ex.fixtures(tmp_path)
    header = struct.pack("<8s7I28x", b"WANDAT01", 1, 1, 3, 8, 8, 16, 64)
    padded = torch.nn.functional.pad(prompt, (0, 0, 0, 5))
    (tmp_path / "tiny.wds").write_bytes(
        header + x.half().numpy().tobytes() + padded.half().numpy().tobytes())
    args = ["--weights", "WanTiny.wbin", "--prompt", "prompt.bin", *SHAPE,
            "--taehv", "TAEHVTiny.wbin", "--seed", "1337"]
    log = run(tmp_path, *args, "--train", "--train-data", "tiny.wds",
              "--train-steps", "12", "--fixed-sample", "--lr", "1e-3",
              "--save-lora", "tiny.safetensors", "--preview-after", "a.y4m",
              "--dump-latent", "a.bin")
    losses = list(map(int, re.findall(r"loss_e6=(\d+)", log)))
    print("loss_e6", losses)
    assert len(losses) == 12 and all(a > b for a, b in zip(losses, losses[1:]))
    state = load_file(tmp_path / "tiny.safetensors")
    save_file(state, tmp_path / "roundtrip.safetensors")
    verify(state, 2, 128, 256, 16, load_file(tmp_path / "roundtrip.safetensors"))
    run(tmp_path, *args, "--lora", "tiny.safetensors", "--lora-scale", "1",
        "--out", "b.y4m", "--dump-latent", "b.bin")
    compare("LoRA reload", read(tmp_path / "a.bin"), read(tmp_path / "b.bin"))
    assert (tmp_path / "a.y4m").read_bytes() == (tmp_path / "b.y4m").read_bytes()
    run(tmp_path, *args, "--lora", "tiny.safetensors", "--lora-scale", "0.5",
        "--out", "scaled.y4m", "--dump-latent", "scaled.bin")
    assert not torch.equal(read(tmp_path / "a.bin"), read(tmp_path / "scaled.bin"))


def test_pack_wds(tmp_path):
    model = make_tiny_wan_vae()
    ex.export_wan_vae_enc_state(tmp_path / "enc.wbin", model.state_dict())
    ex.export_wan_vae_state(tmp_path / "dec.wbin", model.state_dict(), kind=4)
    clips = tmp_path / "video clips"
    clips.mkdir()
    for name in ("z", "a"):
        (clips / f"{name}.ppm").write_bytes(b"P6\n64 64\n255\n" + bytes([90]) * 12288)
    torch.ones(4, 64).numpy().tofile(clips / "a.bin")
    args = ["--pack-wds", "--input-dir", clips, "--vae-enc", "enc.wbin",
            "--out", "set.wds", "--prompt-dim", "64", "--prompt-length", "16"]
    output = tmp_path / "set.wds"
    with pytest.raises(sp.CalledProcessError) as err:
        run(tmp_path, *args)
    assert err.value.returncode == 2 and not output.exists()
    torch.full((4, 64), 2.).numpy().tofile(clips / "z.bin")
    run(tmp_path, *args)
    data = output.read_bytes()
    with pytest.raises(sp.CalledProcessError):
        run(tmp_path, *args)
    assert output.read_bytes() == data
    assert struct.unpack_from("<8s7I", data) == (b"WANDAT01", 1, 2, 1, 8, 8, 16, 64)
    rows = torch.frombuffer(bytearray(data[64:]), dtype=torch.float16).reshape(2, 2048)
    assert rows.isfinite().all() and rows[:, 1024].tolist() == [1, 2]
    rows[0, :1024].float().numpy().tofile(tmp_path / "clip.bin")
    run(tmp_path, "--decode-only", "--vae", "dec.wbin", "--noise", "clip.bin",
        "--frames", "1", "--height", "8", "--width", "8", "--out", "clip.y4m")
    assert (tmp_path / "clip.y4m").read_bytes().startswith(b"YUV4MPEG2 W64 H64 ")


def test_mxfp4(tmp_path):
    ex.fixtures(tmp_path)
    major, minor = torch.cuda.get_device_capability()
    sm = 10 * major + minor
    result = sp.run([EXE, "--weights", "WanTiny.wbin", *INPUT, "--one-step", "--mxfp4",
                     "--dump-latent", "mx.bin"], cwd=tmp_path, capture_output=True,
                    text=True, timeout=120)
    if sm < 120:
        assert result.returncode == 2 and "sm_120+" in result.stderr
        assert f"detected sm_{sm}" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert read(tmp_path / "mx.bin").isfinite().all()


def test_synth_graph_text_lora(tmp_path):
    ex.fixtures(tmp_path)
    export_umt5.export(tmp_path / "encoder")
    generator = torch.Generator().manual_seed(7)
    key = "blocks.0.self_attn.q"
    save_file({key + ".lora_A.weight": torch.randn(8, 128, generator=generator),
               key + ".lora_B.weight": torch.randn(128, 8, generator=generator),
               key + ".alpha": torch.tensor([2.])}, tmp_path / "adapter.safetensors")
    args = ["--weights", "WanTiny.wbin", "--taehv", "TAEHVTiny.wbin",
            "--t5", "encoder", "--prompt-text", "a red fox", "--prompt-b", "fog",
            "--synth", "--synth-mode", "live", "--synth-frames", "3", "--steps", "2",
            "--music", BUILD.parent / "examples" / "neon_highway.mod", "--cuda-graph"]
    run(tmp_path, *args, "--ui-record", "base")
    run(tmp_path, *args, "--ui-record", "morph", "--lora", "adapter.safetensors")
    base, morph = [(tmp_path / (name + ".bgra")).read_bytes() for name in ("base", "morph")]
    assert len(base) == len(morph) == 3 * 1280 * 720 * 4
    # Compare only the generated image, excluding the scale readout.
    assert base[:676 * 1280 * 4] != morph[:676 * 1280 * 4]
