"""Training CLI, optimizer and in-place adapter checks on the CUDA driver."""
import os
import re
import struct
import subprocess
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

import export_wbin as ex
from test_gpu_e2e import BIN, REF_DIR, check_tensor, read
from test_gpu_primitives import ceil, context, gpu, launch
from verify_lora_comfy import verify


def required_file(path, source):
    if not path or not Path(path).is_file():
        pytest.skip(f"Missing external fixture for {source}")
    return Path(path).resolve()


def reference(name):
    return required_file(REF_DIR / name, f"WAN_REF_DIR/{name}")


@pytest.mark.parametrize("rank", [16, 64])
def test_hot_merge(context, rank):
    a = torch.randn(rank, 320, **gpu) * .1
    b = torch.randn(192, rank, **gpu) * .1
    w = torch.randn(192, 320, **gpu) * .03
    expected = w.float() + .75 * (b.float() @ a.float())
    launch("lora_hot_merge_fp16", (5, 3), b, a, w, 192, 320, rank, .75, 0)
    check_tensor(w, expected, .9999, .001)


def test_optimizer(context):
    w = torch.randn(16739, device="cuda")
    mirror = w.half()
    ref = w.clone().requires_grad_()
    m, v = torch.zeros_like(w), torch.zeros_like(w)
    opt = torch.optim.AdamW([ref], lr=.002, weight_decay=.03, foreach=False)
    for step in range(1, 5):
        g = torch.randn_like(w)
        ss = torch.zeros((), device="cuda")
        launch("grad_l2_norm_reduce", (ceil(g.numel()),), g, ss, g.numel())
        torch.testing.assert_close(ss.sqrt(), g.norm(), rtol=2e-6, atol=1e-6)
        clip = min(1., 1 / ss.sqrt().item())
        launch("adamw_step_fp32", (ceil(g.numel()),), w, g, m, v, mirror, g.numel(),
               .002, .03, clip, .9, .999, 1 / (1 - .9**step), 1 / (1 - .999**step), 1e-8)
        ref.grad = g * clip
        opt.step()
        for result, target in [(w, ref), (m, opt.state[ref]["exp_avg"]),
                               (v, opt.state[ref]["exp_avg_sq"])]:
            check_tensor(result, target, .9999, .001)
        assert torch.equal(mirror, w.half())


def test_train_preview(tmp_path):
    model, _, x, prompt = ex.fixtures(tmp_path)
    data = struct.pack("<8s7I28x", b"WANDAT01", 1, 1, 3, 8, 8, 16, 64)
    data += x.half().numpy().tobytes()
    data += torch.nn.functional.pad(prompt, (0, 0, 0, 5)).half().numpy().tobytes()
    (tmp_path / "tiny.wds").write_bytes(data)
    common = [BIN, "--weights", "WanTiny.wbin", "--prompt", "prompt.bin",
              "--taehv", "TAEHVTiny.wbin", "--seed", "1337", "--frames", "3",
              "--height", "8", "--width", "8"]
    out = subprocess.check_output(common + [
        "--train", "--train-data", "tiny.wds", "--train-steps", "12", "--fixed-sample",
        "--lr", "1e-3", "--save-lora", "tiny.safetensors", "--preview-after", "a.y4m",
        "--dump-latent", "a.bin"], text=True, cwd=tmp_path)
    losses = list(map(int, re.findall(r"loss_e6=(\d+)", out)))
    print(losses)
    assert len(losses) == 12 and all(a > b for a, b in zip(losses, losses[1:]))
    trajectory = torch_losses(model, x, prompt)
    print(trajectory.tolist())
    check_tensor(torch.tensor(losses) / 1e6, trajectory, .9999, .001)
    state = load_file(tmp_path / "tiny.safetensors")
    save_file(state, tmp_path / "roundtrip.safetensors")
    verify(state, 2, 128, 256, 16, load_file(tmp_path / "roundtrip.safetensors"))
    subprocess.check_call(common + ["--lora", "tiny.safetensors", "--out", "b.y4m",
                                    "--dump-latent", "b.bin"], cwd=tmp_path)
    check_tensor(read(tmp_path / "a.bin"), read(tmp_path / "b.bin"), .9999, .001)
    assert (tmp_path / "a.y4m").read_bytes() == (tmp_path / "b.y4m").read_bytes()


def test_train_shuffle_warmup_checkpoints(tmp_path):
    """Verify --train-shuffle, --warmup, --save-every checkpoints, and grad_norm_e6 logging."""
    _, _, x, prompt = ex.fixtures(tmp_path)
    n_clips = 4
    p_pad = torch.nn.functional.pad(prompt, (0, 0, 0, 5)).half().numpy().tobytes()
    header = struct.pack("<8s7I28x", b"WANDAT01", 1, n_clips, 3, 8, 8, 16, 64)
    chunks = [header]
    for i in range(n_clips):
        chunks.append((x * (0.8 + 0.1 * i)).half().numpy().tobytes())
        chunks.append(p_pad)
    (tmp_path / "tiny4.wds").write_bytes(b"".join(chunks))
    out = subprocess.check_output([
        BIN, "--weights", "WanTiny.wbin", "--train", "--train-data", "tiny4.wds",
        "--train-steps", "6", "--lr", "1e-3", "--seed", "1337", "--shift", "3",
        "--train-shuffle", "--warmup", "3", "--save-every", "2",
        "--save-lora", "tiny_shuf.safetensors",
    ], text=True, cwd=tmp_path)
    losses = list(map(int, re.findall(r"loss_e6=(\d+)", out)))
    gnorms = list(map(int, re.findall(r"grad_norm_e6=(\d+)", out)))
    assert len(losses) == 6 and len(gnorms) == 6
    assert all(g > 0 for g in gnorms)
    assert (tmp_path / "tiny_shuf_step2.safetensors").is_file()
    assert (tmp_path / "tiny_shuf_step4.safetensors").is_file()
    assert (tmp_path / "tiny_shuf.safetensors").is_file()
    assert not (tmp_path / "tiny_shuf_step6.safetensors").exists()
    b2 = (tmp_path / "tiny_shuf_step2.safetensors").read_bytes()
    b4 = (tmp_path / "tiny_shuf_step4.safetensors").read_bytes()
    bf = (tmp_path / "tiny_shuf.safetensors").read_bytes()
    assert len(b2) == len(b4) == len(bf) and b2 != b4 and b4 != bf
    verify(load_file(tmp_path / "tiny_shuf_step4.safetensors"), 2, 128, 256, 16,
           load_file(tmp_path / "tiny_shuf_step4.safetensors"))

def torch_losses(model, x, prompt):
    # Reproduce the CLI's xorshift64* stream and paired Box-Muller draws.
    import math
    from bench_v3_roofline import adapt, flow, sdpa_kernel, SDPBackend

    state = 1338
    mask = (1 << 64) - 1

    def uniform():
        nonlocal state
        state ^= state >> 12
        state ^= (state << 25) & mask
        state ^= state >> 27
        return (((state * 2685821657736338717 & mask) >> 32) + 1) / 2**32

    def normal():
        rho, theta = math.sqrt(-2 * math.log(uniform())), 2 * math.pi * uniform()
        return rho * math.cos(theta), rho * math.sin(theta)

    params = adapt(model.cuda())
    with torch.no_grad():
        for name, p in params.items():
            if name.endswith(".A"):
                a = torch.tensor([uniform() for _ in range(p.numel())]).view_as(p)
                p.copy_((2 * a - 1) / math.sqrt(p.size(1)))
            else:
                p.zero_()
    t = torch.tensor(3 / (3 + math.exp(-normal()[0])), device="cuda")
    eps = torch.tensor([u for _ in range(x.numel() // 2) for u in normal()],
                       device="cuda").view_as(x)
    opt = torch.optim.AdamW(params.values(), lr=.001, foreach=False)
    losses = []
    with sdpa_kernel(SDPBackend.MATH):
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            loss = flow(model, x.half().float().cuda(), eps, t, prompt.half().float().cuda())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1.)
            opt.step()
            losses.append(loss.item())
    return torch.tensor(losses)


@pytest.mark.parametrize("name", ["wantiny_lora_ref", "wan13b_block0_grad_ref"])
def test_projection_gradients(context, name):
    """Isolate all adapter Jacobians using the FP32 graph's inputs and adjoints."""
    from bench_v3_roofline import adapt, flow, sdpa_kernel, SDPBackend, LoRA
    from test_gpu_primitives import gemm
    from safetensors import safe_open

    f = torch.load(reference(name + ".pt"), weights_only=True, map_location="cpu")
    if "base" in f:
        model = ex.wan_tiny()
        model.load_state_dict(f["base"])
    else:
        with torch.device("meta"):
            model = ex.wan.WanModel(dim=1536, ffn_dim=8960, num_heads=12, num_layers=1)
        block = model.blocks[0]
        base = required_file(os.getenv("WAN_BASE_MODEL"), "WAN_BASE_MODEL")
        with safe_open(base, framework="pt") as src:
            block.load_state_dict({k: src.get_tensor("blocks.0." + k).float()
                                   for k in block.state_dict()}, assign=True)
        model = torch.nn.Module()
        model.blocks = torch.nn.ModuleList([block])
    params = adapt(model.cuda())
    with torch.no_grad():
        for key, p in params.items():
            p.copy_(f["initial"][key])

    actual = {}

    def capture(key, layer, inputs, output):
        x = inputs[0].detach().flatten(0, -2).half().contiguous()
        a, b = layer.A.detach().half(), layer.B.detach().half()

        def backward(grad):
            dy = (grad.flatten(0, -2) * 256).half().contiguous()
            low = torch.empty((x.size(0), a.size(0)), **gpu)
            da, db = torch.empty_like(layer.A), torch.empty_like(layer.B)
            gemm(x, a, low)
            gemm(dy, low, db, layout=2, flags=32)
            gemm(dy, b, low, layout=0)
            gemm(low, x, da, layout=2, flags=32)
            actual[key + ".A"], actual[key + ".B"] = da / 256, db / 256

        output.register_hook(backward)

    from functools import partial
    for key, layer in model.named_modules():
        if isinstance(layer, LoRA):
            layer.register_forward_hook(partial(capture, key))
    with sdpa_kernel(SDPBackend.MATH):
        if "base" in f:
            loss = flow(model, *(f[k].cuda() for k in ("x0", "eps", "t", "context")))
            loss.backward()
        else:
            y = block(f["x"].cuda(), f["e"].cuda(), f["seq_lens"], f["grid_sizes"],
                      f["freqs"].cuda(), f["context"].cuda(), None)
            y.backward(f["dy"].cuda())
    assert actual.keys() == f["gradients"].keys()
    for key, ref in f["gradients"].items():
        print(name, key, end=" ")
        check_tensor(actual[key], ref.cuda(), .9999, .001)


@pytest.mark.parametrize("name", ["wantiny_lora_ref", "wan13b_block0_grad_ref"])
def test_train_gradients(tmp_path, name):
    """Run the entire mixed-precision backward and compare the flat optimizer buffer."""

    f = torch.load(reference(name + ".pt"), map_location="cpu", weights_only=True)
    master = torch.cat([p.flatten() for p in f["initial"].values()])
    data = tmp_path / "input.wds"
    if "base" in f:
        model = ex.wan_tiny()
        model.load_state_dict(f["base"])
        ids = list(range(12)) + [1000 + 64*l + i for l in range(2) for i in range(27)]
        weights = tmp_path / "model.wbin"
        ex.export(weights, model, 0, [128, 256, 2, 2, 16, 16, 64, 64, 16, 1, 2, 2],
                  ids + [12, 13, 14])
        data.write_bytes(struct.pack("<8s7I28x", b"WANDAT01", 1, 1, 2, 8, 8, 16, 64)
                         + f["x0"].half().numpy().tobytes() + f["context"].half().numpy().tobytes())
        option, inputs = "--replay-flow", (master, f["t"], f["eps"])
    else:
        weights = reference("wan_base_fp16.wbin")
        # Block replay bypasses the encoder. Only the dataset geometry is consumed.
        data.write_bytes(struct.pack("<8s7I28x", b"WANDAT01", 1, 1, 1, 60, 104, 512, 4096)
                         + bytes((16*60*104 + 512*4096)*2))
        option = "--replay-block"
        inputs = master, f["x"].half(), f["context"].half(), f["e"], f["dy"] * 256
    with (tmp_path / "inputs").open("wb") as stream:
        for tensor in inputs:
            tensor.numpy().tofile(stream)
    subprocess.run([BIN, "--weights", weights, "--train", "--train-data", data, option,
                    "inputs", "--dump-grads", "grads"], cwd=tmp_path, check=True, timeout=180)
    grad = read(tmp_path / "grads")
    ref = torch.cat([f["gradients"][k].flatten() for k in f["initial"]])
    print(name, end=" ")
    check_tensor(grad, ref, .9999, .001)


@pytest.mark.parametrize("rank", [16, 64])
def test_full_merge(tmp_path, rank):
    """Time the real CLI on matched base and premerged checkpoints."""

    key = "WAN_STYLE_LORA" if rank == 16 else "WAN_PERFLOW_LORA"
    adapter = required_file(os.getenv(key), key)
    state = load_file(str(adapter))
    assert sum(k.endswith(".lora_A.weight") and v.shape[0] == rank
               for k, v in state.items()) == 300
    common = [BIN, "--prompt", reference("neg_ab/pos_prompt.bin"), "--seed", "1337",
              "--frames", "1", "--height", "60", "--width", "104", "--one-step"]
    log = subprocess.check_output(common + ["--weights", reference("wan_base_fp16.wbin"),
                                  "--lora", adapter, "--dump-latent", "merged.bin"],
                                  cwd=tmp_path, text=True, timeout=180)
    elapsed = int(re.search(r"lora_device_us=(\d+)", log)[1])
    print(f"rank={rank} lora_device_us={elapsed}")
    result = read(tmp_path / "merged.bin")
    assert result.isfinite().all()
    if rank == 64:
        subprocess.run(common + ["--weights", reference("wan_perflow_fp16.wbin"),
                       "--dump-latent", "reference.bin"], cwd=tmp_path, check=True, timeout=180)
        check_tensor(result, read(tmp_path / "reference.bin"), .9999)
    assert 0 < elapsed < 10000
