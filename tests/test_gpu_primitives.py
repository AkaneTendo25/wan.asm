"""Driver ABI and numerical checks. All device tensors are contiguous [S,H,D]."""
import ctypes as C
from pathlib import Path
import re
from statistics import median
import struct
import subprocess

import pytest
import torch
import torch.nn.functional as F

SO = Path(__file__).resolve().parents[1] / "build/libwan_gpu.so"
gpu = dict(device="cuda", dtype=torch.float16)


@pytest.fixture(scope="module", autouse=True)
def context():
    global lib
    torch.cuda.init()
    torch.empty(1, **gpu)
    state = torch.random.get_rng_state()
    device_state = torch.cuda.get_rng_state()
    torch.manual_seed(42)
    backend = torch.backends.cuda.matmul
    old = backend.allow_fp16_reduced_precision_reduction
    backend.allow_fp16_reduced_precision_reduction = False
    lib = C.CDLL(str(SO))
    lib.wan_gpu_last_jit_info.restype = lib.wan_gpu_device_name.restype = C.c_char_p
    assert lib.wan_gpu_init() == 0
    print(lib.wan_gpu_device_name(), lib.wan_gpu_last_jit_info().decode())
    yield
    torch.random.set_rng_state(state)
    torch.cuda.set_rng_state(device_state)
    backend.allow_fp16_reduced_precision_reduction = old
    assert lib.wan_gpu_shutdown() == 0


def slot(x):
    if isinstance(x, torch.Tensor):
        assert x.is_contiguous()
        return x.data_ptr()
    if isinstance(x, float):
        return struct.unpack("I", struct.pack("f", x))[0]
    return x


def launch(name, grid, *args):
    params = (C.c_uint64 * len(args))(*map(slot, args))
    xyz = (*grid, 1, 1)[:3]
    rc = getattr(lib, "wan_gpu_" + name)(params, *xyz)
    assert rc == 0, (name, rc)


def ceil(n, d=256):
    return (n + d - 1) // d


def bench(fn):
    for _ in range(5):
        fn()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(21)]
    for a, b in pairs:
        a.record()
        fn()
        b.record()
    torch.cuda.synchronize()
    return median(a.elapsed_time(b) for a, b in pairs)


def measure(x, ref):
    a, b = x.float().flatten(), ref.float().flatten()
    cos = F.cosine_similarity(a, b, dim=0).item()
    err = (a - b).abs().max().item()
    print(f"cos={cos:.8f} max={err:.8g}")
    return cos, err


def gemm(a, b, out, layout=1, flags=0, bias=0, gate=0, residual=0, scales=()):
    m, n = out.shape
    k = a.shape[0 if layout == 2 else 1]
    launch("gemm_w8a8_nt" if scales else "gemm_fp16", (ceil(n, 128), ceil(m, 128)),
           a, b, out, m, n, k, layout, flags, bias, gate, residual, *scales)


@pytest.mark.parametrize("layout", [0, 1, 2])
@pytest.mark.parametrize("shape", [(48, 64, 128), (1560, 128, 64), (128, 7800, 128)])
def test_gemm(shape, layout):
    m, k, n = shape
    x = torch.randn(m, k, **gpu) * 0.1
    w = torch.randn(k, n, **gpu) * 0.1
    a = x.T.contiguous() if layout == 2 else x
    b = w.T.contiguous() if layout == 1 else w
    ref = x.float() @ w.float()
    out = torch.empty_like(ref)
    gemm(a, b, out, layout, 32)
    measure(out, ref)
    torch.testing.assert_close(out, ref, rtol=2e-4, atol=3e-5)


def test_speed():
    m, k, n = 7800, 1536, 8960
    a = torch.randn(m, k, **gpu)
    b = torch.randn(n, k, **gpu)
    out = torch.empty(m, n, **gpu)
    qa, qb = a.to(torch.int8), b.to(torch.int8)
    sa, sb = [torch.empty(i, device="cuda") for i in (m, n)]
    launch("quant_act_per_row_s8", (n,), b, qb, sb, k)

    def w8():
        launch("quant_act_per_row_s8", (m,), a, qa, sa, k)
        gemm(qa, qb, out, scales=(sa, sb))

    ref = a @ b.T
    blas = bench(lambda: a @ b.T)
    half = bench(lambda: gemm(a, b, out))
    c1, _ = measure(out, ref)
    quant = bench(w8)
    c2, _ = measure(out, ref)
    print("cuBLAS, FP16, W8A8 ms", blas, half, quant)
    assert c1 > .9999 and c2 > .99
    assert half <= blas / .8
    assert quant < half


@pytest.mark.parametrize("k,n", [(1536, 1536), (1536, 4608), (8960, 1536)])
def test_linear(k, n):
    a = torch.randn(7800, k, **gpu) * .1
    b = torch.randn(n, k, **gpu) * .1
    ref = a @ b.T
    out = torch.empty_like(ref)
    gemm(a, b, out)
    cs, err = measure(out, ref)
    assert cs > .9999 and err <= .004
    print("linear", k, n, bench(lambda: gemm(a, b, out)), bench(lambda: a @ b.T))


def attention(q, k, v, sage=False, mask=0, mode=1):
    s, h, d = q.shape
    sk = k.shape[0]
    out = torch.empty_like(q)
    lse = torch.empty(h, s, device="cuda")
    grid = (ceil(s, 64), h)
    common = (v, out, lse, s, sk, h, d, d ** -.5)
    if sage:
        smooth = torch.empty_like(k)
        qa, ka = [torch.empty_like(t, dtype=torch.int8) for t in (q, k)]
        sq, sw = [torch.empty(h, ceil(t.shape[0], 64), device="cuda") for t in (q, k)]

        def run():
            launch("smooth_k", (ceil(h*d, 16),), k, smooth, sk, h*d)
            launch("sage_quant", grid, q, qa, sq, s, h, d)
            launch("sage_quant", (ceil(sk, 64), h), smooth, ka, sw, sk, h, d)
            launch("sage_attn_fwd", grid, qa, ka, *common, sq, sw, mask, mode)
    else:
        def run():
            launch("flash_attn_fwd", grid, q, k, *common)
    run()
    return out, lse, run


@pytest.mark.parametrize("s,sk,h,d", [(48, 16, 2, 64), (48, 48, 2, 64),
                                      (157, 131, 3, 128), (1560, 512, 12, 128),
                                      (1560, 1560, 12, 128), (7800, 7800, 12, 128)])
def test_attention(s, sk, h, d):
    q, k, v = [torch.randn(n, h, d, **gpu) for n in (s, sk, sk)]
    ref = torch.empty_like(q, dtype=torch.float32)
    logs = torch.empty(h, s, device="cuda")
    mask = None
    if sk == 131:
        mask = torch.tensor([[1, 0, 1], [0, 1, 1], [1, 1, 0]], device="cuda", dtype=torch.uint8)

    def reference(blocks=None):
        for head in range(h):
            scores = q[:, head].float() @ k[:, head].float().T * (d ** -.5)
            if blocks is not None:
                scores.masked_fill_(blocks.repeat_interleave(64, 0).repeat_interleave(64, 1)[:s, :sk] == 0, -torch.inf)
            logs[head] = scores.logsumexp(1)
            ref[:, head] = scores.softmax(1) @ v[:, head].float()

    reference()
    out, lse, run = attention(q, k, v)
    cs, err = measure(out, ref)
    _, le = measure(lse, logs)
    if s >= 1560:
        print("Flash ms", s, sk, bench(run))
    if s == 7800:
        inputs = [t.transpose(0, 1).unsqueeze(0).contiguous() for t in (q, k, v)]
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            print("SDPA ms", bench(lambda: F.scaled_dot_product_attention(*inputs)))
    assert cs > .9999 and err < .002 and le < .001
    if mask is not None:
        reference(mask)
    for mode in (1, 0):
        out, _, run = attention(q, k, v, True, 0 if mask is None else mask, mode)
        assert out.isfinite().all()
        cs, err = measure(out, ref)
        if s >= 1560:
            print("Sage ms", s, sk, mode, bench(run))
        assert cs > .99


def test_driver():
    dynamic = subprocess.check_output(["readelf", "-d", SO], text=True)
    symbols = subprocess.check_output(["nm", "-Du", SO], text=True)
    assert re.findall(r"NEEDED.*?\[(.*?)\]", dynamic) == ["libcuda.so.1"]
    assert "TEXTREL" not in dynamic
    assert all(line.split()[-1].startswith("cu") for line in symbols.splitlines())
    source = (SO.parents[1] / "asm/gpu_core.asm").read_text()
    eager, lazy = source.split("%assign eager_functions nf")
    kernels = re.findall(r"^kernel (\w+),", eager, re.M)
    optional = re.findall(r"^kernel (\w+),", lazy, re.M)
    assert optional == ["quant_act_mxfp4", "gemm_mxfp4_nt",
                        "quant_act_nvfp4", "quant_grad_nvfp4_sr", "gemm_nvfp4_nt", "repack_nvfp4_t"]
    startup = lib.wan_gpu_last_jit_info().decode()
    assert all(f"{name} shared_bytes=" not in startup for name in optional)
    if lib.wan_gpu_sm_version() >= 120:
        assert lib.wan_gpu_load_mxfp4() == 0
        assert lib.wan_gpu_load_nvfp4() == 0
        kernels.extend(optional)
    else:
        assert lib.wan_gpu_load_mxfp4() == -2
        assert lib.wan_gpu_load_nvfp4() == -2
    for i, name in enumerate(kernels):
        stats = []
        for attr in (1, 4, 3):
            val = C.c_int()
            assert lib.wan_gpu_kernel_attribute(i, attr, C.byref(val)) == 0
            stats.append(val.value)
        shared, regs, local = stats
        if name not in optional:
            assert f"{name} shared_bytes={shared} registers={regs} local_bytes={local}" in startup
        assert stats[2] == 0

    a, b, start, end = [C.c_void_p() for _ in range(4)]
    ms = C.c_float()
    data = (C.c_uint32 * 4)(1, 2, 3, 4)
    for ptr in (a, b):
        assert lib.wan_gpu_alloc(C.byref(ptr), 16) == 0
    for event in (start, end):
        assert lib.wan_gpu_event_create(C.byref(event), 0) == 0
    try:
        assert lib.wan_gpu_event_record(start, None) == 0
        assert lib.wan_gpu_htod(a, data, 16) == 0
        assert lib.wan_gpu_dtod(b, a, 16) == 0
        assert lib.wan_gpu_memset32(b, 5, 2) == 0
        assert lib.wan_gpu_dtoh(data, b, 16) == 0
        assert list(data) == [5, 5, 3, 4]
        assert lib.wan_gpu_event_record(end, None) == 0
        assert lib.wan_gpu_event_sync(end) == 0
        assert lib.wan_gpu_event_elapsed_ms(C.byref(ms), start, end) == 0
        assert ms.value >= 0
        assert lib.wan_gpu_sync() == 0
    finally:
        for ptr in (a, b):
            assert lib.wan_gpu_free(ptr) == 0
        for event in (start, end):
            assert lib.wan_gpu_event_destroy(event) == 0


@pytest.mark.parametrize("int8", [False, True])
def test_epilogue(int8):
    m, n, k = 48, 64, 128
    a, b = [torch.randn(i, k, **gpu) * .125 for i in (m, n)]
    a[0].zero_()
    scales = ()
    if int8:
        scales = [torch.empty(i, device="cuda") for i in (m, n)]
        qa, qb = a.char(), b.char()
        for src, dst, scale in zip((a, b), (qa, qb), scales):
            launch("quant_act_per_row_s8", (len(src),), src, dst, scale, k)
            expected = src.float().abs().amax(1) / 127
            expected[expected == 0] = 1
            torch.testing.assert_close(scale, expected)
            torch.testing.assert_close(dst, (src.float() / expected[:, None]).round().char(), atol=1, rtol=0)
        a, b = qa, qb
    base = a.float() @ b.float().T
    if int8:
        base = base * scales[0][:, None] * scales[1]
    bias, gate = torch.randn(2, n, device="cuda")
    residual = torch.randn(m, n, **gpu)
    for flags in (0, 1, 2, 4, 8, 16, 32, 35, 45, 49):
        ref = base + bias if flags & 1 else base
        if flags & 2:
            ref = F.gelu(ref, approximate="tanh")
        if flags & 4:
            ref = F.silu(ref)
        if flags & 8:
            ref = ref * gate + residual
        if flags & 16:
            ref = ref + residual
        out = torch.empty_like(ref if flags & 32 else residual)
        gemm(a, b, out, 1, flags, bias, gate, residual, scales)
        torch.testing.assert_close(out.float(), ref, atol=2e-6 if flags & 32 else .002,
                                   rtol=2e-6 if flags & 32 else .0005)


@pytest.mark.parametrize("m,d", [(48, 128), (7800, 1536)])
def test_norm(m, d):
    x = torch.randn(m, d, **gpu)
    out = torch.empty_like(x)
    w, b, scale, shift = torch.randn(4, d, device="cuda") * .25
    eps = 1e-6
    for affine, ada in [(False, False), (False, True), (True, False), (True, True)]:
        args = (w, b) if affine else (0, 0)
        launch("layernorm_adaln_fwd", (m,), x, out, d, eps, *args, *((scale, shift) if ada else (0, 0)))
        ref = F.layer_norm(x.float(), (d,), *(args if affine else (None, None)), eps)
        if ada:
            ref = ref * (1 + scale) + shift
        torch.testing.assert_close(out.float(), ref, atol=.0005, rtol=.0005)

    def rms():
        launch("wan_rmsnorm_fwd", (m,), x, out, d, eps, w)
    rms()
    ref = F.rms_norm(x.float(), (d,), w, eps)
    measure(out, ref)
    torch.testing.assert_close(out.float(), ref, atol=.0005, rtol=.0005)
    print("RMS ms", m, d, bench(rms))


@pytest.mark.parametrize("d", [64, 128])
def test_position(d):
    s, h = 1560, 12
    x = torch.randn(s, h, d, **gpu)
    out = torch.empty_like(x)
    c = d // 2
    coords = torch.cartesian_prod(*(torch.arange(i, device="cuda") for i in (3, 20, 26)))
    theta = torch.cat([coord[:, None] * 10000. ** (-torch.arange(n, device="cuda").double() / n)
                       for coord, n in zip(coords.T, (c-2*(c//3), c//3, c//3))], 1)
    cos, sin = theta.cos(), theta.sin()
    launch("rope_3d_fwd", (ceil(x.numel()//2),), x, out, cos, sin, x.numel()//2, h, c)
    ref = torch.view_as_real(torch.view_as_complex(x.double().view(s, h, c, 2))
                             * torch.complex(cos, sin)[:, None]).reshape_as(x)
    assert (out - ref.half()).abs().max() < .002
    time = torch.tensor([0., .125, 1., 999., 1000.], dtype=torch.float64, device="cuda")
    n = 32 if d == 64 else 128
    result = torch.empty(len(time), n*2, device="cuda")
    launch("sinusoidal_1d", (ceil(n*len(time)),), time, result, n, n*len(time))
    phase = time[:, None] * 10000. ** (-torch.arange(n, device="cuda").double()/n)
    torch.testing.assert_close(result, torch.cat([phase.cos(), phase.sin()], 1).float(), atol=3e-7, rtol=0)


def test_patches():
    x = torch.randn(16, 3, 8, 8, **gpu)
    p = torch.empty(48, 64, **gpu)
    launch("patchify_conv3d", (ceil(x.numel()),), x, p, x.numel(), 3, 8, 8)
    ref = x.view(16, 3, 4, 2, 4, 2).permute(1, 2, 4, 0, 3, 5)
    assert torch.equal(p, ref.reshape_as(p))
    out = torch.empty_like(x)
    head = ref.permute(0, 1, 2, 4, 5, 3).contiguous()
    launch("unpatchify_head", (ceil(x.numel()),), head, out, x.numel(), 3, 8, 8)
    assert torch.equal(out, x)


def test_elementwise():
    x, y = torch.randn(2, 17, 128, **gpu)
    w = torch.randn(128, device="cuda")
    f = torch.empty_like(x, dtype=torch.float32)
    out = torch.empty_like(x)
    n = x.numel()
    launch("f16_to_f32", (ceil(n),), x, f, n)
    assert torch.equal(f, x.float())
    launch("f32_to_f16", (ceil(n),), f, out, n)
    assert torch.equal(out, x)
    launch("add_gated_residual", (ceil(n),), x, out, n, y, w, 128)
    torch.testing.assert_close(out, (x.float() * w + y).half())
    launch("add_residual", (ceil(n),), x, out, n, y)
    assert torch.equal(out, x + y)
    launch("modulate_add", (ceil(n),), f, f, n, y.float())
    assert torch.equal(f, x.float() + y.float())


def test_masked_rows():
    q, k, v = torch.randn(3, 73, 2, 64, **gpu)
    mask = torch.tensor([[0, 0], [1, 0]], dtype=torch.uint8, device="cuda")
    for mode in (0, 1):
        out, lse, _ = attention(q, k, v, True, mask, mode)
        assert out.isfinite().all() and not out[:64].count_nonzero()
        assert lse[:, :64].isneginf().all() and lse[:, 64:].isfinite().all()


def test_integer_accumulation():
    m, n, k = 136, 192, 1536
    a = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
    b = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scales = [torch.ones(i, device="cuda") for i in (m, n)]
    out = torch.empty(m, n, dtype=torch.float32, device="cuda")
    gemm(a, b, out, flags=32, scales=scales)
    expected = a.cpu().int() @ b.cpu().int().T
    assert torch.equal(out.cpu(), expected.float())
