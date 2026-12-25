"""Bit-accuracy and auto-detect tests for pure NASM 3D Causal Wan2.1_VAE decoder."""
import ctypes as C
import importlib.util
import subprocess as sp
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import export_wbin as ex


def load_vae2_1():
    if "einops" not in sys.modules:
        ein = types.ModuleType("einops")
        def rearrange(x, pattern, **kw):
            if pattern == "b c t h w -> (b t) c h w":
                b, c, t, h, w = x.shape
                return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            if pattern in ("(b t) c h w -> b c t h w", "(b t) c h w-> b c t h w"):
                t = kw["t"]
                bt, c, h, w = x.shape
                return x.reshape(bt // t, t, c, h, w).permute(0, 2, 1, 3, 4)
            raise ValueError(pattern)
        ein.rearrange = rearrange
        sys.modules["einops"] = ein
    vae_path = ex.ROOT / "Wan2.2/wan/modules/vae2_1.py"
    spec = importlib.util.spec_from_file_location("vae2_1_ref", vae_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_tiny_wan_vae(seed=123, dim=16):
    vae_mod = load_vae2_1()
    torch.manual_seed(seed)
    model = vae_mod.WanVAE_(
        dim=dim,
        z_dim=16,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0,
    ).eval()
    # Non-zero proj weight (AttentionBlock zeroes proj.weight in __init__)
    with torch.no_grad():
        torch.nn.init.normal_(model.decoder.middle[1].proj.weight, std=0.05)
        torch.nn.init.normal_(model.decoder.middle[1].proj.bias, std=0.02)
        for p in model.parameters():
            if p.ndim >= 2:
                p.copy_(p.half().float())
    return model


@torch.no_grad()
def test_wan_vae_tiny_bit_accuracy(tmp_path):
    model = make_tiny_wan_vae(seed=123, dim=16)
    mean = torch.tensor(ex.WAN_VAE_MEAN, dtype=torch.float32)
    std = torch.tensor(ex.WAN_VAE_STD, dtype=torch.float32)
    scale = [mean, 1.0 / std]

    wbin = tmp_path / "WanVAETiny.wbin"
    ex.export_wan_vae_state(wbin, model.state_dict(), kind=4, mean=mean, std=std)
    blob = wbin.read_bytes()

    lib = C.CDLL(str(ROOT / "build/libwan_kernels.so"))
    lib.pool_start(4)
    try:
        for F, H, W in ((1, 4, 6), (2, 4, 6), (3, 4, 6)):
            torch.manual_seed(100 + F)
            z = torch.randn(1, 16, F, H, W, dtype=torch.float32)
            ref = model.decode(z, scale).clamp(-1.0, 1.0).squeeze(0)  # [3, T_out, 8H, 8W]
            ref_tchw = ((ref * 0.5 + 0.5).permute(1, 0, 2, 3).contiguous())
            t_out = 4 * F - 3
            assert ref_tchw.shape == (t_out, 3, 8 * H, 8 * W)

            x_cthw = z[0].contiguous()
            rgb = torch.empty(t_out, 3, 8 * H, 8 * W, dtype=torch.float32)
            lib.decode_rect(
                blob, len(blob),
                C.c_void_p(x_cthw.data_ptr()), H,
                C.c_void_p(rgb.data_ptr()), W, F,
            )
            diff = (rgb - ref_tchw).abs()
            max_err = diff.max().item()
            cos = torch.cosine_similarity(rgb.flatten().double(), ref_tchw.flatten().double(), dim=0).item()
            print(f"WanVAETiny F={F} ({H}x{W} -> {t_out}x{8*H}x{8*W}): cos={cos:.9f} max_err={max_err:.3e}")
            assert cos > 0.99999 and max_err < 1e-4
    finally:
        lib.pool_stop()


@torch.no_grad()
def test_wan_vae_cli_autodetect(tmp_path):
    wan_model, _, noise, prompt = ex.fixtures(tmp_path)
    vae_model = make_tiny_wan_vae(seed=77, dim=16)
    wbin = tmp_path / "WanVAETiny.wbin"
    ex.export_wan_vae_state(wbin, vae_model.state_dict(), kind=4)

    bin_path = (ROOT / "build/wan.asm.bin").resolve()
    assert bin_path.stat().st_size < 131072
    for flag in ("--vae", "--taehv"):
        out = tmp_path / f"out_{flag[2:]}.y4m"
        sp.run(
            [str(bin_path), "--weights", "WanTiny.wbin", flag, "WanVAETiny.wbin",
             "--prompt", "prompt.bin", "--noise", "noise.bin",
             "--threads", "4", "--out", str(out)],
            cwd=tmp_path, check=True, timeout=60,
        )
        assert out.exists() and out.stat().st_size > 1000
    assert (tmp_path / "out_vae.y4m").read_bytes() == (tmp_path / "out_taehv.y4m").read_bytes()


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        test_wan_vae_tiny_bit_accuracy(p)
        test_wan_vae_cli_autodetect(p)
    print("ALL WAN_VAE TESTS PASSED!")
