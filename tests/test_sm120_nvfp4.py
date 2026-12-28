"""NVFP4 ABI, independent CPU oracle and Blackwell native/PTX parity."""
import ctypes as C
import re
import struct
from unittest import SkipTest

import torch
import torch.nn.functional as F

if __package__:
    from .test_sm120_sass import BUILD, ROOT, pk, sections
else:
    from test_sm120_sass import BUILD, ROOT, pk, sections

GPU = ROOT / "asm/gpu"
NAMES = {"quant_act_nvfp4": 6, "quant_grad_nvfp4_sr": 8,
         "gemm_nvfp4_nt": 15, "repack_nvfp4_t": 6}
LEVELS = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
PROBES = torch.tensor([[.0625, -.375, .75, 1.125, -1.75, 2.25, -3.5, 4.5, -5.75, 6.]])
MASK = 0xffffffff


def test_nvfp4_layout():
    from pack_ptx import encode
    ptx = (GPU / "ptx/gemm_nvfp4_sm120.ptx").read_bytes()
    assert encode(ptx) == (BUILD / "gemm_nvfp4_sm120.ptz").read_bytes()
    table = dict(sections(BUILD / "sm120_kernels.cubin"))
    assert sum(k.startswith(".text.") for k in table) == 55
    specs = pk.collect_specs(GPU / "sm120_nvfp4_kernels.asm")
    assert {s[0]: s[1] for s in specs} == NAMES
    for name, argc, regs, shared, bars in specs:
        assert re.search(r"\.entry " + name + r"\(\.param \.align 8 \.b8 args\[" +
                         str(8 * argc) + r"\]", ptx.decode())
        code = table[".text." + name][0]
        exits, shfl, barrier, used = pk._scan_sm120_instructions(code)
        assert exits and used <= regs - 2
        assert (shared, bars, barrier) == {
            "gemm_nvfp4_nt": (49152, 1, True),
            "repack_nvfp4_t": (4224, 1, True),
        }.get(name, (0, 0, False))
        words = list(struct.iter_unpack("<QQ", code))
        if name.startswith("quant"):
            assert [(words[o // 16][0] >> 53) & 31 for o in shfl] == [8, 4, 2, 1, 16, 1]
            assert sum(lo & 4095 == 0x98e for lo, _ in words) == 1
        if name == "gemm_nvfp4_nt":
            mma = [hi & 0xffffff00 for lo, hi in words if lo & 4095 == 0x47f]
            assert mma == [0x43e00] * (3 * 2 * 4 * 8)
            scales = [(lo, hi) for lo, hi in words if lo & 4095 == 0x981
                      and 240 <= (lo >> 16 & 255) <= 251]
            assert len(scales) == 72 and all(hi >> 9 & 7 == 4 for _, hi in scales)
        if name == "repack_nvfp4_t":
            assert len(shfl) == 20
            assert {0x20402ff, 0x20006ff} <= {hi & MASK for lo, hi in words if lo & 4095 == 0x23e}


def philox(index, row, lo, hi):
    # Signed int64 multiplication wraps. Mask the shifted high half as well.
    a, b, c, d = index, row, 0, 0
    for _ in range(7):
        x, y = a * 0xd2511f53, c * 0xcd9e8d57
        a, b = ((y >> 32) ^ b ^ lo) & MASK, y & MASK
        c, d = ((x >> 32) ^ d ^ hi) & MASK, x & MASK
        lo, hi = (lo + 0x9e3779b9) & MASK, (hi + 0xbb67ae85) & MASK
    return a


def alpha(amax):
    return torch.where(amax > 0, amax * (1 / 2688.), 1.)


def quant_ref(x, seed=None, amax=None):
    rows, cols = x.shape
    x = F.pad(x.cpu().float(), (0, -cols % 64))
    if amax is None:
        amax = x.abs().max()
    blocks = x.view(rows, -1, 16)
    raw = blocks.abs().amax(-1) / (6 * alpha(amax))
    s = raw.clamp(max=448).to(torch.float8_e4m3fn)
    denom = alpha(amax) * s.float().repeat_interleave(16, 1)
    v = torch.where(denom > 0, x / denom, 0.)
    mag = v.abs().clamp(max=6)
    upper = torch.searchsorted(LEVELS, mag).clamp(min=1)
    lower = upper - 1
    fraction = (mag - LEVELS[lower]) / (LEVELS[upper] - LEVELS[lower])
    if seed is None:
        up = (fraction > .5) | ((fraction == .5) & (upper % 2 == 0))
        negative = v.signbit()
    else:
        row = torch.arange(rows)[:, None]
        index = row * cols + torch.arange(x.size(1))
        u = (philox(index, row, *seed) >> 8).float() * 2**-24
        up = u < fraction
        negative = (v < 0) & ((lower > 0) | up)
    codes = (lower + up + 8 * negative).byte()
    return codes[:, ::2] | (codes[:, 1::2] << 4), s.view(torch.uint8), amax


def dequant(data, cols):
    q, s, amax = (t.cpu() for t in data)
    codes = torch.stack((q & 15, q >> 4), -1).flatten(1)
    assert not codes[:, cols:].any() and not s[:, (cols+15)//16:].any()
    assert (s <= 126).all()
    v = LEVELS[(codes & 7).long()] * torch.where(codes >= 8, -1., 1.)
    return (v * s.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1) * alpha(amax))[:, :cols]


def check_means(samples):
    x = PROBES.abs()
    upper = torch.searchsorted(LEVELS, x)
    sigma = ((LEVELS[upper] - x) * (x - LEVELS[upper - 1])).sqrt()
    error = (torch.stack(samples).mean(0) - PROBES).abs()
    assert torch.where(sigma == 0, error == 0, error < 3 * sigma / 16).all(), (error, sigma)


def cosine(a, b):
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def test_nvfp4_reference():
    assert philox(0, 0, 0, 0) == 0x5f6fb709
    q, s, amax = quant_ref(LEVELS[None])
    assert q[0, :4].tolist() == [0x10, 0x32, 0x54, 0x76]
    assert s[0].tolist() == [126, 0, 0, 0]
    torch.testing.assert_close(dequant((q, s, amax), 8), LEVELS[None])
    for n in (1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 70, 1536, 5120, 8960, 13824):
        x = torch.sin(torch.arange(3*n).float()).view(3, n)
        x[0].zero_()
        data = quant_ref(x)
        assert not data[0][0].any() and not data[1][0].any()
        assert cosine(dequant(data, n), x) > .99
    assert alpha(torch.tensor(0.)) == 1
    check_means([dequant(quant_ref(PROBES * 448, (i, 42)), PROBES.size(1)) / 448 for i in range(256)])


def test_nvfp4_backward_reference():
    rng = torch.Generator().manual_seed(120)
    w = torch.randn(23, 70, generator=rng)
    dy = torch.randn(17, 23, generator=rng)
    weights = quant_ref(w)
    normalized = dequant(weights, 70).T / alpha(weights[2])
    # Repack uses the original alpha, including when a new block spans rows.
    qt, st, _ = quant_ref(normalized, amax=torch.tensor(2688.))
    wt = dequant((qt, st, weights[2]), 23)
    assert cosine(wt, dequant(weights, 70).T) > .99
    grad = dequant(quant_ref(dy, (123, 456)), 23)
    assert cosine(grad @ wt.T, dy @ w) > .96


def launch(lib, name, grid, *args):
    assert len(args) == NAMES[name]
    slots = (C.c_uint64 * len(args))(*(x.data_ptr() if torch.is_tensor(x) else x for x in args))
    rc = getattr(lib, "wan_gpu_" + name)(slots, *grid, 1)
    assert rc == 0, (name, rc)


def storage(rows, cols):
    size = (cols+63)//64
    return tuple(torch.full((rows, size*w), 255, dtype=torch.uint8, device="cuda") for w in (32, 4))


def quant(lib, x, seed=None, check=False):
    r, k = x.shape
    q, s = storage(r, k)
    am = torch.zeros((), device="cuda")
    grid = (r, s.size(1)//2)
    name = "quant_act_nvfp4" if seed is None else "quant_grad_nvfp4_sr"
    flag = int(x.dtype == torch.float32)
    for mode in (2, 0):
        launch(lib, name, grid, x, q, s, k, am, flag | mode, *(seed or ()))
        if check and mode:
            assert (q == 255).all() and (s == 255).all()
            assert am == x.abs().max()
    return q, s, am


def gemm(lib, a, b, k, flags, old, bias=0, gate=0, res=0):
    m, n = old.shape
    out = old.clone()
    launch(lib, "gemm_nvfp4_nt", ((n+7)//8, (m+15)//16), a[0], b[0], out, m, n, k,
           1, flags, bias, gate, res, a[1], b[1], a[2], b[2])
    return out.cpu()


def repack(lib, w, k):
    n = w[0].size(0)
    q, s = storage(k, n)
    launch(lib, "repack_nvfp4_t", ((k+31)//32, s.size(1)//2), w[0], w[1], q, s, n, k)
    return q, s, w[2]


def run_backend(lib):
    rng = torch.Generator().manual_seed(120)
    results = []

    def rand(*shape):
        return torch.randn(*shape, generator=rng).cuda()

    for dtype in (torch.float16, torch.float32):
        for x in (rand(17, 70).to(dtype), torch.zeros(1, 1, device="cuda", dtype=dtype)):
            for seed in (None, (12345, 6789)):
                data = quant(lib, x, seed, True)
                expected = quant_ref(x, seed)
                for actual, ref in zip(data, expected):
                    assert torch.equal(actual.cpu(), ref)
                if seed is None and x.any():
                    assert cosine(dequant(data, x.size(1)), x.cpu()) > .99
    # Exactly representable scales and all RTNE ties, including zero.
    ties = torch.tensor([[.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6.]])
    tiny = torch.full_like(ties, -2**-10)
    mixed = torch.cat((ties, tiny, ties * 0, torch.full_like(ties, 2688.)), 0).cuda()
    for actual, ref in zip(quant(lib, mixed), quant_ref(mixed)):
        assert torch.equal(actual.cpu(), ref)
    g = PROBES.cuda() * 448
    draws = [quant(lib, g, (i, 42)) for i in range(256)]
    assert torch.equal(draws[0][0], quant(lib, g, (0, 42))[0])
    assert any(not torch.equal(d[0], draws[0][0]) for d in draws[1:])
    check_means([dequant(d, g.size(1)) / 448 for d in draws])
    packed = torch.cat([d[0] for d in draws]).cpu()
    expected = torch.cat([quant_ref(PROBES * 448, (i, 42))[0] for i in range(256)])
    assert torch.equal(packed, expected)
    results.append(packed)

    matrix_state = rng.get_state()
    for width in (1536, 5120, 8960, 13824):
        w = quant(lib, rand(17, width))
        wt = repack(lib, w, width)
        assert cosine(dequant(wt, 17), dequant(w, width).T) > .99

    rng.set_state(matrix_state)
    for m, n, k in ((1, 1, 1), (17, 23, 70), (33, 98, 65), (128, 256, 192), (256, 512, 1536)):
        x, w = rand(m, k) * .25, rand(n, k) * .25
        a, b = quant(lib, x), quant(lib, w)
        base = dequant(a, k) @ dequant(b, k).T
        if m > 1:
            assert cosine(base, x.cpu() @ w.cpu().T) > .98
        bias, gate, res = rand(n), rand(n), rand(m, n).half()
        for flags in (0, 1, 2, 4, 8, 16, 32, 33, 59, 61, 64, 96, 125):
            old = rand(m, n).to(torch.float32 if flags & 32 else torch.float16)
            out = gemm(lib, a, b, k, flags, old, bias, gate, res)
            ref = base
            if flags & 1:
                ref = ref + bias.cpu()
            if flags & 2:
                ref = F.gelu(ref, approximate="tanh")
            if flags & 4:
                ref = F.silu(ref)
            if flags & 8:
                ref = ref * gate.cpu()
            if flags & 24:
                ref = ref + res.cpu()
            if flags & 64:
                ref = ref + old.cpu()
            torch.testing.assert_close(out.float(), ref, atol=3e-4, rtol=1e-3)
            results.append(out)
        bt = repack(lib, b, k)
        wt = dequant(bt, n)
        original = dequant(b, k).T
        assert cosine(wt, original) > .99
        results.extend([bt[0].cpu(), bt[1].cpu()])
        dy = rand(m, n)
        grad = quant(lib, dy, (123, 456))
        dx = gemm(lib, grad, bt, n, 32, torch.zeros(m, k, device="cuda"))
        torch.testing.assert_close(dx, dequant(grad, n) @ wt.T, atol=5e-4, rtol=2e-4)
        if m > 1:
            assert cosine(dx, dy.cpu() @ w.cpu()) > .96
        results.append(dx)
    return results


def test_nvfp4_gpu():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise SkipTest("requires sm_120")
    torch.cuda.init()
    torch.empty(1, device="cuda")
    lib = C.CDLL(str(BUILD / "libwan_gpu.so"))
    runs = []
    for force in (0, 1):
        lib.wan_gpu_set_force_ptx(force)
        try:
            assert lib.wan_gpu_init() == 0
            assert lib.wan_gpu_load_nvfp4() == 0
            assert lib.wan_gpu_ptx_modules_loaded() == (13 if force else 0)
            runs.append(run_backend(lib))
            torch.cuda.synchronize()
        finally:
            lib.wan_gpu_set_force_ptx(0)
            assert lib.wan_gpu_shutdown() == 0
    for native, reference in zip(*runs, strict=True):
        torch.testing.assert_close(native, reference, rtol=1e-3, atol=2e-5)


if __name__ == "__main__":
    test_nvfp4_layout()
    test_nvfp4_reference()
    try:
        test_nvfp4_gpu()
    except SkipTest as exc:
        print("SKIP", exc)
