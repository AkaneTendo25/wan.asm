"""Offline MOD, X-Ray, prompt interpolation and synthesizer acceptance tests."""
import ctypes as C
from pathlib import Path
import struct
import subprocess as sp
import sys

import numpy as np
import pytest
import torch

import export_wbin as ex

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
EXE = BUILD / ("wan_gpu.exe" if sys.platform == "win32" else "wan_gpu.asm.bin")
EXAMPLES = ROOT / "examples"
FRAME = np.dtype([
    ("level", "u1", 5), ("trig", "u1", 5), ("order", "u1"), ("row", "u1"),
    ("bpm", "<u2"), ("phase", "<u2"), ("pos", "<u4"), ("channels", "u1"),
    ("speed", "u1"), ("changed", "u1"), ("flags", "u1"), ("reserved", "u1", 8),
])


@pytest.fixture(scope="module")
def lib():
    if sys.platform != "linux":
        pytest.skip("Linux libwan_gpu.so exports")
    return C.CDLL(str(BUILD / "libwan_gpu.so"))


@pytest.fixture(scope="module")
def gpu(lib):
    torch.empty(1, device="cuda")
    assert lib.wan_gpu_init() == 0
    yield lib
    assert lib.wan_gpu_shutdown() == 0


def launch(gpu, name, grid, *args):
    def slot(x):
        if isinstance(x, torch.Tensor):
            assert x.is_cuda and x.is_contiguous()
            return x.data_ptr()
        if isinstance(x, float):
            return struct.unpack("<I", struct.pack("<f", x))[0]
        return x

    slots = (C.c_uint64 * len(args))(*map(slot, args))
    torch.cuda.synchronize()
    assert getattr(gpu, "wan_gpu_" + name)(slots, grid, 1, 1) == 0
    assert gpu.wan_gpu_sync() == 0


@pytest.mark.parametrize("name,bpm,speed", [("neon_highway", 130, 6), ("hypernova", 133, 4)])
def test_mod_telemetry(lib, name, bpm, speed):
    fn = lib.wan_gpu_mod_telemetry
    ptr, u32 = C.c_void_p, C.c_uint32
    fn.argtypes = [ptr, u32, ptr, u32, ptr, u32, C.POINTER(u32), C.POINTER(u32)]
    data = (EXAMPLES / (name + ".mod")).read_bytes()
    assert FRAME.itemsize == 32
    frames = np.zeros(1801, dtype=FRAME)
    pcm = np.zeros(44100 * 30 * 4 + 16, dtype=np.uint8)
    cap = pcm.size - 16
    size, count = u32(), u32()

    def render(raw, audio=True, limit=1800):
        frames.view("u1").fill(255)
        pcm[cap:] = 255
        rc = fn(raw, len(raw), pcm.ctypes.data if audio else None, cap if audio else 0,
                frames.ctypes.data, limit, C.byref(size), C.byref(count))
        assert (frames[limit:].view("u1") == 255).all() and (pcm[cap:] == 255).all()
        return rc

    assert render(data) == 0
    assert 0 < size.value <= cap and size.value % 4 == 0 and pcm[:size.value].any()
    assert 1200 < count.value <= 1800
    assert abs(count.value * 735 - size.value // 4) < 735
    f = frames[:count.value]
    np.testing.assert_array_equal(f["pos"], np.arange(len(f)) * 735)
    assert (f["channels"] == 5).all() and (f["speed"] == speed).all()
    assert (f["bpm"][6:] == bpm).all()
    assert (f["order"] < data[950]).all() and (f["row"] < 64).all()
    assert f["order"].max() > 0 and f["row"].max() == 63
    assert f["changed"][0] == 1
    np.testing.assert_array_equal(f["changed"][1:], np.diff(f["order"]) != 0)
    assert not f["flags"].any() and not f["reserved"].any()
    phase = (f["row"] % 4).astype(int) * 16384
    assert np.isin(f["phase"].astype(int) - phase, np.arange(speed) * 16384 // speed).all()
    assert (f["trig"] <= 1).all() and f["level"][:, 0].any()
    # Channel 0 retriggers every row in Neon and every other row in Hypernova.
    # Hypernova's F85 is on row 1, so row 0 still plays at 125 BPM.
    rows = np.arange(16)
    times = rows * speed * (110250 // bpm)
    if name == "hypernova":
        times[1:] += speed * (110250 // 125 - 110250 // bpm)
        times = times[::2]
    np.testing.assert_array_equal(np.flatnonzero(f["trig"][:, 0])[:len(times)], times // 735)
    assert render(data, audio=False, limit=8) == 0 and count.value == 8
    if name == "hypernova":
        # Also exercise 130 BPM without modifying the example on disk.
        tempo = 1084 + 20 + 3 * 4 + 3
        assert data[tempo] == 133
        at130 = data[:tempo] + bytes([130]) + data[tempo + 1:]
        assert render(at130, audio=False, limit=80) == 0 and count.value == 80
        assert (frames["bpm"][6:80] == 130).all()
        starts = speed * (110250 // 125 + np.arange(1, 16, 2) * (110250 // 130))
        np.testing.assert_array_equal(np.flatnonzero(frames["trig"][:80, 0])[1:9], starts // 735)
    for bad in (data[:1083], data[:-1], data[:1080] + b"BAD!" + data[1084:]):
        assert render(bad) != 0


def check_close(actual, expected, error, cosine):
    actual = actual.cpu().double()
    expected = expected.double()
    assert actual.isfinite().all()
    assert (actual - expected).abs().max() < error
    if expected.any():
        assert torch.cosine_similarity(actual.flatten(), expected.flatten(), 0) > cosine
    else:
        assert not actual.any()


@pytest.mark.parametrize("h,d", [(0, 64), (3, 0)])
def test_xray_xattn_token_empty(gpu, h, d):
    out = torch.full((259,), float("nan"), device="cuda")
    launch(gpu, "xray_xattn_token", 2,
           0, 0, 0, out, out.numel(), 37, h, d, 1.0, 0, 0, 0)
    assert torch.count_nonzero(out).item() == 0


@pytest.mark.parametrize("sq,sk,h,d", [(259, 37, 3, 64), (73, 65, 2, 128)])
def test_xray_xattn_token(gpu, sq, sk, h, d):
    rng = torch.Generator().manual_seed(7)
    q = torch.randn(sq, h, d, generator=rng).half()
    k = torch.randn(sk, h, d, generator=rng).half()
    scale = d ** -.5
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    lse = scores.logsumexp(-1).contiguous().cuda()
    probs = scores.softmax(-1).mean(0)
    q, k = q.cuda(), k.cuda()
    for lo, hi in [(0, 0), (3, 9), (sk - 2, sk + 5), (7, 4), (sk, sk)]:
        ref = probs[:, lo:hi + 1].sum(-1)
        for indirect in (False, True):
            out = torch.full((sq,), float("nan"), device="cuda")
            bounds = torch.tensor([lo, hi, 0, 0], dtype=torch.int32, device="cuda")
            args = (bounds, 0, sk - 1) if indirect else (0, lo, hi)
            launch(gpu, "xray_xattn_token", (sq + 255) // 256,
                   q, k, lse, out, sq, sk, h, d, scale, *args)
            check_close(out, ref, 1e-3, .9999)


@pytest.mark.parametrize("mode", [0, 1])
def test_xray_act_hist(gpu, mode):
    rng = np.random.default_rng(42)
    if mode == 0:
        edges = np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5], dtype=np.float16)
        values = np.r_[0., edges, 6., 7.5].astype(np.float16)
        x = np.r_[values, -values, rng.normal(0, 3, 1025).astype(np.float16)]
        bins = np.searchsorted(edges, abs(x), side="right") + 8 * np.signbit(x)
        clip = (abs(x) >= 6).sum()
        peak = np.float32(abs(x).max()).view(np.uint32)
        src, scales, nscale = torch.from_numpy(x).cuda(), 0, 0
    else:
        bins = rng.integers(0, 16, 65539, dtype=np.uint8)
        packed = bins[::2].copy()
        packed[:-1] |= bins[1::2] << 4
        packed[-1] |= 0xf0  # Last high nibble is padding.
        nscale = (len(bins) + 31) // 32
        raw = rng.integers(90, 140, nscale, dtype=np.uint8)
        raw[-1] = 170
        src, scales = torch.from_numpy(packed).cuda(), torch.from_numpy(raw).cuda()
        clip, peak = ((bins & 7) == 7).sum(), raw.max()
    n = len(bins)
    expected = np.array([*np.bincount(bins, minlength=16), clip, n, peak, mode], dtype="<u4")
    hist = torch.zeros(20, device="cuda", dtype=torch.int32)
    launch(gpu, "xray_act_hist", min(256, (n + 255) // 256), src, scales, hist, n, mode, nscale)
    np.testing.assert_array_equal(hist.cpu().numpy().view("<u4"), expected)


def slerp(a, b, alpha):
    alpha = min(1., max(0., alpha))
    na, nb = a.norm(), b.norm()
    if min(na, nb) < 1e-6:
        return (1 - alpha) * a + alpha * b
    u, v = a / na, b / nb
    cos = u.dot(v).clamp(-1, 1)
    if cos < -.9995:
        return (1 - alpha) * a + alpha * b
    length = (1 - alpha) * na + alpha * nb
    if cos > .9995:
        direction = (1 - alpha) * u + alpha * v
        return length * direction / direction.norm()
    theta = cos.acos()
    return length * (((1 - alpha) * theta).sin() * u + (alpha * theta).sin() * v) / theta.sin()


@pytest.mark.parametrize("alpha", [0., .25, .5, 1., -.25, 1.25])
def test_prompt_slerp_f32(gpu, alpha):
    a, b = torch.randn(2, 7, 513, generator=torch.Generator().manual_seed(42))
    a[0].zero_()
    b[1].zero_()
    b[2] = a[2]
    b[3] = -a[3]
    b[4] *= 3
    b[5] = 2 * a[5] + .001 * b[5]
    ref = torch.stack([slerp(x, y, alpha) for x, y in zip(a.double(), b.double())])
    out = torch.full_like(a, float("nan"), device="cuda")
    launch(gpu, "prompt_slerp_f32", len(a), a.cuda(), b.cuda(), out, *a.shape, alpha)
    for actual, expected in zip(out.cpu(), ref):
        check_close(actual, expected, 1e-4, .99999)


class HudState(C.Structure):
    """HudState C-ABI struct (64 bytes). Map and histogram are host pointers."""
    _fields_ = [("xray_enabled", C.c_uint32), ("grid_w", C.c_uint32),
                ("grid_h", C.c_uint32), ("block", C.c_uint32),
                ("xattn_map", C.c_void_p), ("hist", C.c_void_p),
                ("telemetry", C.c_ubyte * 32)]


def test_synth_hud_render(lib):
    render = lib.wan_gpu_synth_hud_render
    render.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_uint32, C.POINTER(HudState)]
    render.restype = None
    # Square video leaves a right margin where only the panel can change pixels.
    rgb = np.full((90, 90, 3), [210, 115, 32], dtype=np.uint8)
    heat = np.linspace(0, 1, 16 * 9, dtype=np.float32)
    hist = np.array([*range(1, 17), 3, 136, 0x40e00000, 0], dtype="<u4")
    state = HudState(0, 16, 9, 0, heat.ctypes.data, hist.ctypes.data)
    telemetry = np.frombuffer(state.telemetry, dtype=FRAME)
    telemetry["level"] = [250, 50, 180, 90, 120]
    telemetry["channels"], telemetry["speed"], telemetry["bpm"] = 5, 6, 130

    def draw(enabled):
        state.xray_enabled = enabled
        storage = np.zeros((722, 1280, 4), dtype=np.uint8)
        storage[[0, -1]] = 0xa5
        fb = storage[1:-1]
        render(fb.ctypes.data, rgb.ctypes.data, 90, 90, C.byref(state))
        assert (storage[[0, -1]] == 0xa5).all()
        assert fb[676:, :, :3].any()
        return fb[:, :, :3]

    plain, overlay = draw(0), draw(1)
    np.testing.assert_array_equal(plain[338, 640], [32, 115, 210])
    changed = (plain != overlay).any(axis=2)
    assert changed[40:640, 340:900].mean() > .1
    assert changed[12:664, 990:1268].mean() > .5

    # Both ratios must render 100.00 even when clip_count * 10000 exceeds u32.
    digits = np.s_[487:501, 1004:1100]
    hist[16:18] = 136
    full = draw(1)[digits]
    assert (full != overlay[digits]).any()
    hist[16:18] = 500_000
    np.testing.assert_array_equal(draw(1)[digits], full)


def record(tmp_path, mode):
    _, _, _, prompt = ex.fixtures(tmp_path)
    prompt.flip(0).numpy().tofile(tmp_path / "prompt_b.bin")
    args = [EXE, "--weights", "WanTiny.wbin", "--taehv", "TAEHVTiny.wbin",
            "--seed", "42", "--height", "8", "--width", "8", "--steps", "4",
            "--synth", "--synth-mode", mode, "--music", EXAMPLES / "neon_highway.mod",
            "--prompt", "prompt.bin", "--prompt-b-file", "prompt_b.bin",
            "--xray", "--xray-block", "0", "--xray-token", "0", "--cuda-graph",
            "--synth-frames", "6", "--ui-record", mode]
    sp.run(args, cwd=tmp_path, check=True, timeout=120)
    video = tmp_path / (mode + ".bgra")
    assert video.stat().st_size == 6 * 1280 * 720 * 4
    frames = np.fromfile(video, dtype=np.uint8).reshape(6, 720, 1280, 4)
    for frame in frames:
        assert frame[:676, :, :3].any()
        assert frame[676:, :, :3].any()
    size = (tmp_path / (mode + ".pcm")).stat().st_size
    assert size > 0 and size % 4 == 0


def test_synth_cli_record_clip(tmp_path):
    record(tmp_path, "clip")


def test_synth_cli_record_live(tmp_path):
    record(tmp_path, "live")
