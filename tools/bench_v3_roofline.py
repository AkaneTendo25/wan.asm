"""Offline Wan2.1 CUDA benchmarks. Pass original DiT/VAE safetensors and
--text-root pointing to a local directory containing tokenizer/ and text_encoder/.
Requires the sibling Wan2.2 source used by reference.py. Example from repo root:

    CUBLAS_WORKSPACE_CONFIG=:4096:8 python tools/bench_v3_roofline.py \
        --dit "$DIT" --vae "$VAE" --text-root "$UMT5_DIR" --out-dir "$OUT"

LoRA uses fixed synthetic flow pairs, rank = alpha = 16, AdamW lr 1e-4.
The full model keeps time projection and normalization in FP32. Memory is
reported in bytes for one warmed-up training process without a VAE or encoder.
In both fixtures initial and gradients share keys ending in .A and .B.
For block 0, backpropagate dy through output with context_lens=None.
MagCache comparisons are null on step zero because no predecessor exists.
"""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import time

os.environ.update(HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", TRANSFORMERS_OFFLINE="1")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file

from reference import ROOT, wan, wan_module

POS = "A red fox running through a snowy pine forest, cinematic sunlight, sharp details"
NEG = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
MODES = ("fp16_f32acc", "fp16_f16acc")
GPU = dict(device="cuda", dtype=torch.float16)


def clear():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def measure(fn, flops, repeats):
    for _ in range(5):
        fn()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(repeats)]
    for start, end in pairs:
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    ms = median(a.elapsed_time(b) for a, b in pairs)
    return dict(ms=ms, tflops=flops / (ms * 1e9))


def roofline(repeats):
    rows = {}
    backend = torch.backends.cuda.matmul
    for s in (1560, 7800, 20280, 32760):
        q, k, v = torch.randn(3, 1, 12, s, 128, **GPU)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            attn = measure(lambda: F.scaled_dot_product_attention(q, k, v),
                           4 * s * s * 1536, repeats)
            cross = measure(lambda: F.scaled_dot_product_attention(q, k[:, :, :512], v[:, :, :512]),
                            4 * s * 512 * 1536, repeats)
        row = rows[s] = dict(sdpa=attn, cross_sdpa=cross)
        for mode in MODES:
            backend.allow_fp16_reduced_precision_reduction = mode == MODES[1]
            gemm = {}
            for m, dim, n in [(s, 1536, 1536), (s, 1536, 4608), (s, 1536, 8960),
                              (s, 8960, 1536), (512, 1536, 1536)]:
                x = torch.randn(m, dim, **GPU)
                w = torch.randn(n, dim, **GPU)
                gemm[f"{m}x{dim}x{n}"] = measure(lambda: x @ w.T, 2*m*dim*n, repeats)
            square, qkv, up, down, kv = [r["ms"] for r in gemm.values()]
            step = 30 * (qkv + 3*square + up + down + 2*kv + attn["ms"] + cross["ms"])
            row[mode] = dict(gemm=gemm, estimated_ms={i: i*step for i in (1, 4, 20)})
        print("P1", s, flush=True)
    backend.allow_fp16_reduced_precision_reduction = False
    return dict(shapes=rows, warmup=5, repeats=repeats,
                modes="allow_fp16_reduced_precision_reduction False/True, not forced FP16 accumulation",
                estimate="Single branch, 30 blocks, fused self QKV, uncached cross KV, "
                         "GEMM and attention only. Excludes embeddings, head and elementwise ops.")


class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(16, base.in_features, device="cuda") * .01)
        # Nonzero B exercises both Jacobians even on the first update.
        self.B = nn.Parameter(torch.randn(base.out_features, 16, device="cuda") * .001)

    def forward(self, x):
        y = self.base(x)
        with torch.autocast("cuda", enabled=False):
            delta = F.linear(F.linear(x.float(), self.A), self.B)
        return y + delta.to(y.dtype)


def adapt(model):
    model.requires_grad_(False)
    for block in model.blocks:
        for module in (block.self_attn, block.cross_attn):
            for name in "qkvo":
                setattr(module, name, LoRA(getattr(module, name)))
        for i in (0, 2):
            block.ffn[i] = LoRA(block.ffn[i])
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def snapshot(params, grad=False):
    return {k: (p.grad if grad else p).detach().cpu() for k, p in params.items()}


def save_ref(path, data):
    for value in data.values():
        for tensor in value.values() if isinstance(value, dict) else [value]:
            if isinstance(tensor, torch.Tensor) and not torch.isfinite(tensor).all():
                raise ValueError(f"Nonfinite tensor in {path}")
    torch.save(data, path)


def flow(model, x0, eps, t, context):
    z = x0.lerp(eps, t)
    pred = model([z], t.reshape(1)*1000, [context], z[0].numel()//4)[0]
    return F.mse_loss(pred, eps - x0)


def tiny(out):
    torch.manual_seed(42)
    model = wan.WanModel(text_len=16, dim=128, ffn_dim=256, freq_dim=64, text_dim=64,
                         num_heads=2, num_layers=2)
    nn.init.xavier_uniform_(model.head.head.weight)
    nn.init.normal_(model.head.head.bias, std=.02)
    data = dict(seed=42, base=model.state_dict(), rank=16, alpha=16, lr=1e-4)
    params = adapt(model.cuda())
    opt = torch.optim.AdamW(params.values(), lr=data["lr"], foreach=False)
    x0 = torch.randn(16, 2, 8, 8, device="cuda")
    inputs = dict(x0=x0, eps=torch.randn_like(x0), t=torch.rand((), device="cuda"),
                  context=torch.randn(16, 64, device="cuda"))
    data.update({k: v.cpu() for k, v in inputs.items()}, initial=snapshot(params))
    losses = []
    with sdpa_kernel(SDPBackend.MATH):
        for step in range(10):
            opt.zero_grad(set_to_none=True)
            loss = flow(model, **inputs)
            loss.backward()
            if step == 0:
                data["gradients"] = snapshot(params, True)
            opt.step()
            losses.append(loss.item())
    save_ref(out / "wantiny_lora_ref.pt", dict(data, loss=losses))
    return losses


def fast_attention(q, k, v, **kwargs):
    tensors = [x.transpose(1, 2).to(v.dtype) for x in (q, k, v)]
    return F.scaled_dot_product_attention(*tensors).transpose(1, 2).contiguous()


def base_model(path, dtype):
    # Keep reference.py's FP32 attention intact for the reference fixtures.
    module = wan_module()
    if dtype != torch.float32:
        module.WanSelfAttention.forward.__globals__["flash_attention"] = fast_attention
    with torch.device("meta"):
        model = module.WanModel(dim=1536, ffn_dim=8960, num_heads=12, num_layers=30)
    model.freqs = torch.cat([module.rope_params(1024, d) for d in (44, 42, 42)], 1).cuda()
    model.load_state_dict(load_file(str(path)), assign=True)
    for name, layer in model.named_modules():
        if isinstance(layer, nn.LayerNorm) or name in ("time_embedding", "time_projection"):
            layer.float()
        elif isinstance(layer, (nn.Linear, nn.Conv3d)) and not name.startswith("time_"):
            layer.to(dtype)
    return model.eval().requires_grad_(False).cuda()


def block_ref(model, out):
    torch.manual_seed(42)
    block = model.blocks[0]
    container = nn.Module()
    container.blocks = nn.ModuleList([block])
    params = adapt(container)
    x = torch.randn(1, 1560, 1536, device="cuda")
    kwargs = dict(e=torch.randn(1, 1, 6, 1536, device="cuda") * .1,
                  seq_lens=torch.tensor([1560]), grid_sizes=torch.tensor([[1, 30, 52]]),
                  freqs=model.freqs, context=torch.randn(1, 512, 1536, device="cuda"),
                  context_lens=None)
    dy = torch.randn_like(x) / x.numel()**.5
    with sdpa_kernel(SDPBackend.MATH):
        y = block(x, **kwargs)
        y.backward(dy)
    data = dict(x=x.cpu(), dy=dy.cpu(), output=y.detach().cpu(), rank=16, alpha=16,
                initial=snapshot(params), gradients=snapshot(params, True))
    data.update({k: v.cpu() for k, v in kwargs.items() if v is not None})
    save_ref(out / "wan13b_block0_grad_ref.pt", data)
    return dict(S=1560, grad_norm=sum(g.square().sum().item() for g in data["gradients"].values())**.5)


def train(model, frames, repeats):
    torch.manual_seed(42)
    params = adapt(model)
    for block in model.blocks:
        forward = block.forward
        block.forward = lambda x, _fn=forward, **kw: checkpoint(_fn, x, use_reentrant=False, **kw)
    opt = torch.optim.AdamW(params.values(), lr=1e-4, foreach=False)
    x0 = torch.randn(16, frames, 60, 104, device="cuda")
    inputs = (x0, torch.randn_like(x0), torch.tensor(.5, device="cuda"),
              torch.randn(512, 4096, device="cuda"))

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = flow(model, *inputs)
        loss.backward()
        opt.step()
        return loss

    step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        loss = step()
        torch.cuda.synchronize()
        times.append(time.perf_counter()-start)
        losses.append(loss.item())
    result = dict(s_per_step=median(times), times=times, loss=losses,
                  max_memory_allocated=torch.cuda.max_memory_allocated(),
                  max_memory_reserved=torch.cuda.max_memory_reserved())
    if not all(torch.isfinite(p).all().item() for p in params.values()):
        raise ValueError("Nonfinite adapter")
    return result

def encode(root, folder):
    from tokenizers import Tokenizer
    from transformers import UMT5EncoderModel

    tokenizer = Tokenizer.from_file(str(root / "tokenizer/tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(length=512, pad_id=0)
    tokens = tokenizer.encode_batch([POS, "", NEG])
    ids = torch.tensor([t.ids for t in tokens], device="cuda")
    mask = torch.tensor([t.attention_mask for t in tokens], device="cuda")
    encoder = UMT5EncoderModel.from_pretrained(
        root / "text_encoder", local_files_only=True, torch_dtype=torch.bfloat16
    ).eval().cuda()
    features = encoder(input_ids=ids, attention_mask=mask).last_hidden_state.float()
    features.masked_fill_(~mask.bool().unsqueeze(-1), 0)
    if features.shape != (3, 512, 4096) or not features.isfinite().all():
        raise ValueError("Invalid UMT5 output")
    pos, empty, official = features.unbind()
    for name, embedding in (("pos_prompt", pos), ("official_neg_prompt", official)):
        array = embedding.cpu().numpy()
        np.save(folder / (name + ".npy"), array)
        array.tofile(folder / (name + ".bin"))
    return pos, dict(zeros=torch.zeros_like(pos), empty=empty, official=official), mask.sum(1).tolist()


def load_vae(path):
    spec = importlib.util.spec_from_file_location("wan_vae", ROOT / "Wan2.2/wan/modules/vae2_1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Use the official wrapper's latent normalization with safetensors weights.
    def from_safe(pretrained_path, z_dim):
        with torch.device("meta"):
            net = module.WanVAE_(dim=96, z_dim=z_dim, temperal_downsample=[False, True, True])
        net.load_state_dict(load_file(str(pretrained_path)), assign=True)
        return net.float()

    module._video_vae = from_safe
    return module.Wan2_1_VAE(vae_pth=path, dtype=torch.bfloat16)


def summary(x):
    if not x.isfinite().all():
        raise ValueError("Nonfinite sample")
    return dict(min=x.min().item(), max=x.max().item(), mean=x.mean().item(),
                std=x.std(correction=0).item())


def residual_metrics(r, prev, step, sigma):
    norm = r.norm()
    row = dict(step=step, sigma=sigma, norm=norm, ratio=None, cosine=None, relative_l1=None)
    if prev is not None:
        row.update(ratio=norm / prev.norm(),
                   cosine=torch.dot(r, prev) / (norm * prev.norm()),
                   relative_l1=(r - prev).abs().sum() / prev.abs().sum())
    return row


def sample(model, noise, pos, neg):
    # Shifted flow Euler, identical starting latent and instrumentation for each pair.
    u = torch.linspace(1., 0., 21, dtype=torch.float64)
    sigmas = (3*u / (1 + 2*u)).tolist()
    ts = torch.tensor(sigmas, device="cuda", dtype=torch.float32) * 1000
    curves = dict(cond=[], uncond=[])
    previous = {}
    capture = {}

    def before(_, args):
        capture["x"] = args[0].float()

    def after(_, args, output):
        capture["r"] = (output.float() - capture.pop("x")).flatten()

    first = model.blocks[0].register_forward_pre_hook(before)
    last = model.blocks[-1].register_forward_hook(after)
    z = noise.clone()
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        for i, (sigma, nxt) in enumerate(zip(sigmas, sigmas[1:])):
            predictions = []
            for name, ctx in (("cond", pos), ("uncond", neg)):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predictions.append(model([z], ts[i].view(1), [ctx], 7800)[0])
                r = capture.pop("r")
                curves[name].append(residual_metrics(r, previous.get(name), i, sigma))
                previous[name] = r
            cond, uncond = predictions
            z = z + (nxt-sigma) * (uncond + 5*(cond-uncond))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    finally:
        first.remove()
        last.remove()
    for branch in curves.values():
        for row in branch:
            for key, value in row.items():
                if isinstance(value, torch.Tensor):
                    row[key] = value.item()
    return z, dict(seconds=elapsed, latent=dict(summary(z), abs_gt_5_frac=(z.abs()>5).float().mean().item()),
                   magcache=curves)


@torch.inference_mode()
def compare(args, folder):
    from PIL import Image

    folder.mkdir(exist_ok=True)
    pos, negatives, lengths = encode(args.text_root, folder)
    clear()
    print("UMT5", lengths, flush=True)
    model = base_model(args.dit, torch.bfloat16)
    noise = torch.randn(16, 5, 60, 104, generator=torch.Generator(device="cuda").manual_seed(1337),
                        device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model([noise], torch.full((1,), 1000., device="cuda"), [pos], 7800)
    results, latents = {}, {}
    for mode, neg in negatives.items():
        latents[mode], results[mode] = sample(model, noise, pos, neg)
        print(mode, results[mode]["seconds"], flush=True)
    del model
    clear()
    vae = load_vae(args.vae)
    for mode, z in latents.items():
        video = vae.decode([z])[0]
        if video.shape != (3, 17, 480, 832) or not video.isfinite().all():
            raise ValueError("Invalid VAE video")
        rgb = ((video + 1)*127.5).round()
        sat = ((rgb == 0) | (rgb == 255)).float().mean()
        results[mode]["rgb"] = dict(summary(rgb), saturated_0_or_255_frac=sat.item())
        Image.fromarray(rgb[:, 8].permute(1, 2, 0).byte().cpu().numpy()).save(folder / f"{mode}.png")
    return dict(seed=1337, steps=20, cfg=5., shift=3., solver="flow Euler",
                text_snapshot=args.text_root.name, token_counts=lengths, positive=POS, official=NEG,
                dtype="bf16 autocast; FP32 state", timing="CFG including residual metrics, excluding UMT5/VAE",
                modes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(os.getenv("WAN_REF_DIR", "build/v3_ref")))
    parser.add_argument("--dit", type=Path, required=True)
    parser.add_argument("--vae", type=Path)
    parser.add_argument("--text-root", type=Path)
    parser.add_argument("--skip-ab", action="store_true")
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--train-steps", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 20 or args.train_steps < 1:
        parser.error("Need >=20 kernel repeats and >=1 training step")
    if not args.skip_ab and not (args.vae and args.text_root):
        parser.error("Supply --vae and --text-root or use --skip-ab")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    stats = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                 source="MEASURED_TARGET", dit_snapshot=args.dit.parent.name)

    def record(key, value):
        stats[key] = value
        (out / "roofline.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
        print(key, "done", flush=True)
        clear()

    record("roofline", roofline(args.repeats))
    record("tiny_loss", tiny(out))
    record("block0", block_ref(base_model(args.dit, torch.float32), out))
    for frames in (1, 5):
        record(f"lora_{4*frames-3}f", train(base_model(args.dit, torch.float16),
                                          frames, args.train_steps))
    if not args.skip_ab:
        record("negative_ab", compare(args, out / "neg_ab"))


if __name__ == "__main__":
    main()
