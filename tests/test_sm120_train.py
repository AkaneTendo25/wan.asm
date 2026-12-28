"""Direct SM120 training kernels against separately loaded PTX and PyTorch."""
import ctypes as C
from itertools import product
import os
import re
import struct
import subprocess
import tempfile
from unittest import SkipTest

try:
    import torch
except ImportError:
    torch = None

if __package__:
    from .test_sm120_sass import BUILD, ROOT, find_nvdisasm, pk, sections
else:
    from test_sm120_sass import BUILD, ROOT, find_nvdisasm, pk, sections

MODULES = {
    "adamw_lora": ("lora_hot_merge_fp16", "grad_l2_norm_reduce", "train_mix", "train_small", "adamw_step_fp32"),
    "norms_bwd": ("flow_matching_loss_bwd", "wan_rmsnorm_bwd", "layernorm_adaln_bwd", "gelu_tanh_bwd",
                  "silu_bwd", "rope_3d_bwd", "unpatchify_head_bwd"),
    "flash_attn_bwd": ("flash_delta", "flash_dq", "flash_dkv"),
}
NAMES = set().union(*MODULES.values())
CUBIN = BUILD / "sm120_kernels.cubin"
GPU = ROOT / "asm/gpu"
FLASH_OPS = ("LDGSTS.E.BYPASS.128 LDGDEPBAR DEPBAR.LE BAR.SYNC LDSM.16.M88.4 "
             "LDSM.16.MT88.4 HMMA.16816.F32 MUFU.EX2 F2FP.F16.F32.PACK_AB STG.E.64")
OPS = {
    "lora_hot_merge_fp16": ("HMMA.16816.F32.BF16 LDGSTS.E.BYPASS.128 LDGDEPBAR DEPBAR.LE "
                            "BAR.SYNC LDSM.16.MT88.4 STS.64 STG.E.128"),
    "grad_l2_norm_reduce": "SHFL.BFLY REDG.E.ADD.F32",
    "flow_matching_loss_bwd": "FFMA SHFL.BFLY REDG.E.ADD.F32 STG.E",
    "train_mix": "IMAD.HI MUFU.RCP MUFU.EX2 FFMA STG.E.U16 F2FP.F16.F32.PACK_AB",
    "train_small": "IMAD.HI IADD.64 LDG.E.U16 HADD2.F32 FFMA",
    "adamw_step_fp32": "FFMA MUFU.SQRT MUFU.RCP STG.E.U16 F2FP.F16.F32.PACK_AB",
    "wan_rmsnorm_bwd": "SHFL.BFLY MUFU.RCP MUFU.RSQ FFMA",
    "layernorm_adaln_bwd": "SHFL.BFLY MUFU.RCP MUFU.RSQ FFMA",
    "gelu_tanh_bwd": "MUFU.TANH FFMA HADD2.F32",
    "silu_bwd": "MUFU.EX2 MUFU.RCP FFMA HADD2.F32",
    "rope_3d_bwd": "LDG.E.64 STG.E.64 F2F.F64.F32 F2F.F32.F64 DMUL DFMA IMAD.HI",
    "unpatchify_head_bwd": "IMAD.HI I2F.U32.RP MUFU.RCP F2I",
    "flash_delta": "HADD2.F32 SHFL.BFLY FFMA",
    "flash_dq": FLASH_OPS,
    "flash_dkv": FLASH_OPS,
}


def test_train_layout():
    specs = pk.collect_specs(GPU / "sm120_train_kernels.asm")
    assert {s[0] for s in specs} == NAMES == OPS.keys()
    assert CUBIN.stat().st_size <= 1048576
    table = dict(sections(CUBIN))
    for name, argc, regs, shared, bars in specs:
        module = next(m for m, names in MODULES.items() if name in names)
        ptx = (GPU / "ptx" / (module + ".ptx")).read_text()
        size = re.search(r"\.entry\s+" + name + r"\s*\([^)]*args\[(\d+)\]", ptx)
        assert size and int(size[1]) == argc * 8, name
        tiled = name in ("flash_dq", "flash_dkv", "lora_hot_merge_fp16")
        tile_bytes = 18432 if name == "lora_hot_merge_fp16" else 40960
        assert (shared, bars) == ((tile_bytes, 1) if tiled else (0, 0))
        assert regs <= (248 if name == "flash_dq" else 255)
        code = table[".text." + name][0]
        exits, shuffles, barrier, used = pk._scan_sm120_instructions(code)
        assert exits and barrier == tiled and used <= regs - 2, name
        assert len(shuffles) == {"wan_rmsnorm_bwd": 10, "layernorm_adaln_bwd": 20,
                                 "flash_delta": 5, "grad_l2_norm_reduce": 5,
                                 "flow_matching_loss_bwd": 5}.get(name, 0), name
        if name in ("grad_l2_norm_reduce", "flow_matching_loss_bwd"):
            masks = [(struct.unpack_from("<Q", code, pc)[0] >> 53) & 31 for pc in shuffles]
            assert masks == [16, 8, 4, 2, 1]
            # Compare ordered leaves of the actual butterfly to SHFL.DOWN.
            lanes = [(i,) for i in range(32)]
            down = lanes.copy()
            for mask in masks:
                lanes = [x + lanes[i ^ mask] for i, x in enumerate(lanes)]
                down = [x + down[i+mask] for i, x in enumerate(down[:mask])]
            assert lanes[0] == down[0] and sorted(lanes[0]) == list(range(32))


def test_train_disassembly():
    tool = find_nvdisasm()
    if not tool:
        raise SkipTest("SM120 nvdisasm unavailable")

    def disassemble(*args):
        p = subprocess.run([tool, *args], text=True, capture_output=True, check=True)
        bad = re.search(r".*(?:INVALID|UNKNOWN|\?).*", p.stdout + p.stderr, re.I)
        assert not bad, bad[0]
        return p.stdout

    listing = disassemble("-hex", "-c", str(CUBIN))
    kernels = pk.entries((BUILD / "sm120_kernels.bin").read_bytes(),
                         (BUILD / "sm120_kernels.map").read_text(),
                         GPU / "sm120_kernels.asm")
    seen = set()
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        for name, _, _, _, _, code, *_ in kernels:
            if name not in NAMES:
                continue
            seen.add(name)
            raw = os.path.join(folder, name + ".bin")
            with open(raw, "wb") as stream:
                stream.write(code)
            flat = disassemble("-b", "SM120", raw)
            section = re.search(r"\.section\s+\.text\." + name +
                                r"\b.*?(?=\n\s*\.section\s|\Z)", listing, re.S)
            assert section, name
            store = "REDG.E" if name == "grad_l2_norm_reduce" else "STG.E"
            for op in ("EXIT", "S2R", store, *OPS[name].split()):
                assert op in flat and op in section[0], (name, op)
    assert seen == NAMES


def check(status):
    if status:
        raise RuntimeError(f"CUDA driver error {status}")


def slot(x):
    if x is None:
        return 0
    if isinstance(x, float):
        return struct.unpack("<I", struct.pack("<f", x))[0]
    if isinstance(x, int):
        return x
    assert x.is_cuda and x.is_contiguous()
    return x.data_ptr()


class Kernels:
    def __init__(self, torch, sass):
        self.cu = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")
        self.modules = []
        self.functions = {}
        self.stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        for module, names in ([(None, NAMES)] if sass else MODULES.items()):
            path = CUBIN if sass else GPU / "ptx" / (module + ".ptx")
            mod = C.c_void_p()
            check(self.cu.cuModuleLoadData(C.byref(mod), path.read_bytes()))
            self.modules.append(mod)
            for name in names:
                fn = C.c_void_p()
                check(self.cu.cuModuleGetFunction(C.byref(fn), mod, name.encode()))
                self.functions[name] = fn
                if sass:
                    local = C.c_int()
                    check(self.cu.cuFuncGetAttribute(C.byref(local), 3, fn))
                    assert local.value == 0, (name, local.value)

    def __call__(self, name, grid, *args):
        block = 256
        if name.startswith("flash_") or name in ("train_small", "lora_hot_merge_fp16"):
            block = 128
        elif name in ("wan_rmsnorm_bwd", "layernorm_adaln_bwd"):
            block = 32
        slots = (C.c_uint64 * len(args))(*(slot(x) for x in args))
        params = (C.c_void_p * 1)(C.addressof(slots))
        if len(grid) == 2:
            grid = (*grid, 1)
        check(self.cu.cuLaunchKernel(self.functions[name], *grid, block, 1, 1,
                                     0, self.stream, params, None))

    def close(self):
        for mod in self.modules:
            check(self.cu.cuModuleUnload(mod))


def grid(n):
    return ((n + 255) // 256, 1)


def rand(*shape, dtype=None):
    return torch.randn(*shape, device="cuda", dtype=dtype)


def compare(backends, name, dims, args, index, ref, atol=1e-5, rtol=1e-5):
    first = None
    for launch in backends:
        out = torch.full_like(ref, float("nan"), memory_format=torch.contiguous_format)
        launch(name, dims, *args[:index], out, *args[index:])
        if name == "gelu_tanh_bwd":
            # tanh.approx error is amplified by x*z' and upstream dY.
            # Bound the slope error separately from direct SASS/PTX parity.
            assert torch.all((out - ref).abs() <= 2e-5 * args[1].abs() + 1e-7)
        else:
            torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
        if first is not None:
            torch.testing.assert_close(out, first, atol=atol, rtol=rtol)
        first = out


def projections(backends):
    for n in (17, 4099):
        a, b, r = rand(n), rand(n), rand(n).half()
        for flags, other, d in product(range(8), (None, b), (0, 1, 17, 127, 128, 1536, 5120)):
            gate = rand(d) if d else None
            x = a * .375 if other is None else torch.add(a, other, alpha=.375)
            if d:
                x = x * gate[torch.arange(n, device="cuda") % d]
            if flags & 2:
                x = torch.nn.functional.gelu(x, approximate="tanh")
            residual = r if flags & 4 else None
            if residual is not None:
                x = x + residual
            fp32 = flags & 1
            compare(backends, "train_mix", grid(n),
                    (a, other, n, .375, flags, gate, d, residual), 2,
                    x if fp32 else x.half(), 9.9e-6 if fp32 else 2e-6, 0 if fp32 else .001)
    for m, n, d in ((1, 1, 1), (7, 129, 17), (13, 253, 128)):
        for f in range(16):
            a, b = rand(m, d), rand(d, n)
            if f & 1:
                a = a.half()
            if f & 2:
                b = b.half()
            ref = a.float() @ b.float()
            compare(backends, "train_small", ((n + 127) // 128, m),
                    (a.T.contiguous() if f & 4 else a, b.T.contiguous() if f & 8 else b,
                     m, n, d, f), 2, ref, 3e-5)


def optimizer(backends):
    ref = rand(16739).requires_grad_()
    opt = torch.optim.AdamW([ref], lr=.002, weight_decay=.03, foreach=False)
    states = [(ref.detach().clone(), torch.zeros_like(ref), torch.zeros_like(ref),
               torch.empty_like(ref, dtype=torch.half)) for _ in backends]
    for step in range(1, 5):
        g = torch.randn_like(ref)
        g[0] = 0
        clip = min(1., 1 / g.norm().item())
        ref.grad = g * clip
        opt.step()
        for launch, (w, m, v, mirror) in zip(backends, states):
            launch("adamw_step_fp32", grid(g.numel()), w, g, m, v, mirror, g.numel(),
                   .002, .03, clip, .9, .999, 1 / (1 - .9**step), 1 / (1 - .999**step), 1e-8)
            assert torch.equal(mirror.view(torch.int16), w.half().view(torch.int16))
            # PyTorch applies decay separately, which can cross a half midpoint.
            target = ref.detach().half()
            assert torch.equal(torch.nextafter(target, mirror), mirror)
            print(f"AdamW step {step}: {(target != mirror).sum().item()} half differences vs torch")
            for actual, expected, atol in ((w, ref, 1e-6), (m, opt.state[ref]["exp_avg"], 3e-9),
                                           (v, opt.state[ref]["exp_avg_sq"], 1e-12)):
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=atol)
        for state in states[1:]:
            for actual, expected in zip(state[:3], states[0][:3]):
                torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-8)


def norms(backends):
    for d in (17, 127, 1536, 5120):
        x, dy = rand(5, d).half(), rand(5, d)
        z = x.float().requires_grad_()
        for layer in (False, True):
            name = "layernorm_adaln_bwd" if layer else "wan_rmsnorm_bwd"
            for flags in range(16 if layer else 2):
                opts = [v if flags & (1 << i) else None
                        for i, v in enumerate((rand(d), rand(d), rand(d), rand(5, d)))]
                eps = 1e-6
                if layer:
                    y = torch.nn.functional.layer_norm(z, (d,), eps=eps)
                else:
                    y = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
                for i, v in enumerate(opts[:3]):
                    if v is not None:
                        y = y * (v + 1 if i == 1 else v)
                ref, = torch.autograd.grad(y, z, dy)
                if opts[3] is not None:
                    ref += opts[3]
                compare(backends, name, (5, 1), (x, dy, d, eps, *opts[:4 if layer else 1]),
                        2, ref, 6e-6)


def elementwise(backends):
    x, dy = rand(4099).half(), rand(4099)
    z = x.float().requires_grad_()
    for name, y in (("gelu_tanh_bwd", torch.nn.functional.gelu(z, approximate="tanh")),
                    ("silu_bwd", torch.nn.functional.silu(z))):
        ref, = torch.autograd.grad(y, z, dy)
        compare(backends, name, grid(x.numel()), (x, dy, x.numel()), 2, ref, 2e-6)
    for heads, half in ((3, 64), (12, 64), (40, 64), (7, 17), (1, 1)):
        dy = rand(19, heads, half, 2)
        theta = rand(19, half, dtype=torch.double)
        c, s = theta.cos(), theta.sin()
        re, im = dy.double().unbind(-1)
        ref = torch.stack((re*c[:, None] + im*s[:, None],
                           im*c[:, None] - re*s[:, None]), -1).float()
        pairs = dy.numel() // 2
        compare(backends, "rope_3d_bwd", grid(pairs),
                (dy, c, s, pairs, heads, half), 1, ref, 0, 0)
    for f, h, w in product((3, 5), (6, 12), (10, 16)):
        dy = rand(16, f, h, w)
        ref = dy.view(16, f, h//2, 2, w//2, 2).permute(1, 2, 4, 3, 5, 0).contiguous()
        compare(backends, "unpatchify_head_bwd", grid(dy.numel()),
                (dy, dy.numel(), f, h, w), 1, ref, 0, 0)


def attention_close(actual, expected):
    for a, b in zip(actual, expected):
        a, b = a.flatten(), b.flatten()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        rel = ((a - b).norm() / b.norm()).item()
        assert cos > .9999 and rel < .001, (a.shape, cos, rel)


def attention(backends):
    sizes = ((64, 64), (131, 131), (157, 41), (7, 133),
             (1560, 1560), (1560, 512), (7800, 512))
    heads = 2
    for d, (sq, sk) in product((64, 128), sizes):
        scale = d ** -.5
        q, k, v = [rand(n, heads, d).half() for n in (sq, sk, sk)]
        a, b, c = [x.float().transpose(0, 1).requires_grad_() for x in (q, k, v)]
        scores = (a @ b.transpose(1, 2)) * scale
        lse = scores.detach().logsumexp(-1).contiguous()
        y = scores.softmax(-1) @ c
        out = y.detach().transpose(0, 1).half().contiguous()
        for magnitude in (1., 1e-3):
            do = (rand(sq, heads, d) * magnitude).half()
            delta = (out.float() * do.float()).sum(-1).T.contiguous()
            grads = torch.autograd.grad(y, (a, b, c), do.float().transpose(0, 1),
                                        retain_graph=magnitude == 1.)
            ref = [g.transpose(0, 1) for g in grads]
            previous = None
            for launch in backends:
                results = [torch.empty_like(delta), *(torch.empty_like(x, dtype=torch.float)
                                                       for x in (q, k, v))]
                args = (q, k, v, out, do, lse, *results, sq, sk, heads, d, scale)
                for repeat in range(2):
                    for tensor in results:
                        tensor.fill_(float("nan"))
                    launch("flash_delta", ((sq + 3)//4, heads), *args)
                    launch("flash_dq", ((sq + 63)//64, heads), *args)
                    launch("flash_dkv", ((sk + 63)//64, heads), *args)
                    if repeat:
                        assert all(torch.equal(x, z) for x, z in zip(results, saved))
                    else:
                        saved = [x.clone() for x in results]
                torch.testing.assert_close(results[0], delta, atol=4e-6*magnitude, rtol=2e-6)
                attention_close(results[1:], ref)
                if previous is not None:
                    torch.testing.assert_close(results[0], previous[0], atol=0, rtol=0)
                    attention_close(results[1:], previous[1:])
                previous = results


def hot_merge(backends):
    m, n = 128, 192
    for rank in (16, 64, 80, 144):
        cases = []
        for kind, dtype in enumerate((torch.half, torch.bfloat16)):
            # Dyadic inputs keep both the MMA sums and FP32 reference exact.
            b = (rand(m, rank) * 4).round().to(dtype) / 16
            a = (rand(rank, n) * 4).round().to(dtype) / 16
            w = rand(m, n, dtype=torch.half)
            scale = (-0.25, 0.125)[kind]
            ref = (w.float() + scale * (b.float() @ a.float())).half()
            cases.append(((b, a, w, m, n, rank, scale, kind), w.clone(), ref))
        for launch, indirect in product(backends, (False, True)):
            for args, original, _ in cases:
                args[2].copy_(original)
            if indirect:
                blocks = torch.tensor([[slot(x) for x in args] for args, _, _ in cases],
                                      dtype=torch.int64, device="cuda")
                launch("lora_hot_merge_fp16", (n//64, m//64, len(cases)), blocks, *([0]*7))
            else:
                for args, _, _ in cases:
                    launch("lora_hot_merge_fp16", (n//64, m//64), *args)
            for args, _, ref in cases:
                torch.testing.assert_close(args[2], ref, atol=0, rtol=0)


def reductions(backends):
    for n in (1, 31, 32, 33, 513, 777):
        noise, pred = rand(n+1), rand(n+1)
        x = rand(n+1, dtype=torch.half)
        velocity = noise[:n] - x[:n].float()
        err = pred[:n] - velocity
        for launch in backends:
            total = noise.new_tensor(2.)
            launch("grad_l2_norm_reduce", grid(n), noise, total, n)
            torch.testing.assert_close(total, 2 + noise[:n].square().sum(), rtol=1e-6, atol=1e-6)
            # A null loss pointer also detects an accidental REDG of zero.
            xt = torch.empty_like(noise)
            launch("flow_matching_loss_bwd", grid(n), x, noise, None, xt, None, None, n, 0.375)
            torch.testing.assert_close(xt[:n], x[:n].float() + 0.375 * velocity)
            for y in (None, pred):
                xt, grad = (torch.full_like(noise, 17) for _ in range(2))
                loss = noise.new_tensor(3.)
                launch("flow_matching_loss_bwd", grid(n), x, noise, y, xt, grad, loss, n, 0.375)
                torch.testing.assert_close(xt[:n], x[:n].float() + 0.375 * velocity)
                assert xt[n] == grad[n] == 17
                if y is None:
                    assert loss == 3 and (grad == 17).all()
                else:
                    torch.testing.assert_close(grad[:n], (err + err) * (1/n), rtol=1e-6, atol=0)
                    torch.testing.assert_close(loss, 3 + err.square().mean(), rtol=1e-6, atol=1e-6)


def run_training(*modes):
    torch.cuda.init()
    torch.empty(1, device="cuda")
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    backends = []
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.manual_seed(120)
            for sass in modes:
                backends.append(Kernels(torch, sass))
            for suite in (hot_merge, reductions, projections, optimizer, norms, elementwise, attention):
                suite(backends)
                torch.cuda.synchronize()
                print(f"{suite.__name__} OK")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        for backend in backends:
            backend.close()


def test_training():
    if torch is None:
        raise SkipTest("PyTorch unavailable")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        raise SkipTest("requires Ampere or newer for PTX")
    if torch.cuda.get_device_capability() == (12, 0):
        run_training(True, False)
    else:
        print("PTX vs PyTorch only on", torch.cuda.get_device_name())
        run_training(False)


if __name__ == "__main__":
    for test in (test_train_layout, test_train_disassembly, test_training):
        try:
            test()
            print(test.__name__, "OK")
        except SkipTest as exc:
            print("SKIP", exc)
