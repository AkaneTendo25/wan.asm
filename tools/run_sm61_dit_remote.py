"""Check Pascal kernels locally or use --remote to stage them on Windows.

With --dit, specify the WBIN and prompt files on the target.
Write raw little-endian FP32 gpu.f32 (CTHW) and gpu_tchw.f32 (TCHW).
The default follows AVX2 reduction order. --fast uses warp reductions
and approximate transcendental functions and can change INT8 rounding.
"""

import argparse
import base64
import ctypes as c
import os
import re
import subprocess
from pathlib import Path


def run_remote(parser, args):
    for name in ("remote_host", "ssh_key", "remote_dir", "remote_python"):
        if not getattr(args, name):
            parser.error(f"provide --{name.replace('_', '-')} or WAN_{name.upper()}")
    host = args.remote_host
    if host.startswith("-") or any(c.isspace() for c in host):
        parser.error("invalid remote host")
    directory = args.remote_dir.replace("\\", "/").rstrip("/")
    if not re.fullmatch(r"[A-Za-z]:/[\w ./-]+", directory):
        parser.error("expected an absolute Windows --remote-dir")
    opts = ["-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-i", args.ssh_key]
    subprocess.run(["scp", *opts, __file__, args.cubin, f"{host}:{directory}/"], check=True)
    command = [args.remote_python, Path(__file__).name, "--cubin", args.cubin.name]
    if args.dit:
        command += ["--dit", "--wbin-name", args.wbin_name, "--prompt-name", args.prompt_name]
        if args.fast:
            command.append("--fast")
        if args.reference:
            command += ["--reference", str(args.reference)]
    quoted = " ".join("'" + part.replace("'", "''") + "'" for part in command)
    script = (f"$ErrorActionPreference='Stop'\nSet-Location -LiteralPath '{directory}'\n"
              f"& {quoted}\nexit $LASTEXITCODE")
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    subprocess.run(["ssh", *opts, host, "powershell.exe -NoProfile -NonInteractive -EncodedCommand " + encoded],
                   check=True)


def load(cubin, dit=False):
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    if gpu.strip() != b"NVIDIA GeForce GTX 1070":
        raise RuntimeError("expected GTX 1070")
    cuda = c.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    mod = c.c_void_p()

    def check(rc):
        if rc:
            raise RuntimeError(f"CUDA error {rc}")

    if dit:
        ctx = c.c_void_p()
        check(cuda.cuInit(0))
        check(cuda.cuDevicePrimaryCtxRetain(c.byref(ctx), 0))
        check(cuda.cuCtxSetCurrent(ctx))
    else:
        import torch

        torch.cuda.init()
        torch.cuda.current_stream()
    check(cuda.cuModuleLoadData(c.byref(mod), cubin.read_bytes()))
    funcs = {}

    def launch(name, grid, block, *args):
        if name not in funcs:
            fn = funcs[name] = c.c_void_p()
            check(cuda.cuModuleGetFunction(c.byref(fn), mod, (name + "_sm61").encode()))
        vals = [c.c_uint64(v.data_ptr() if hasattr(v, "data_ptr") else v) for v in args]
        params = (c.c_void_p * len(args))(*(c.addressof(v) for v in vals))
        check(cuda.cuLaunchKernel(funcs[name], *grid, *block, 0, None, params, None))

    return (cuda, check, launch) if dit else (torch, launch)


def polynomial():
    import math

    return [1 / math.factorial(i) for i in range(14)]


def verify(t, launch):
    t.manual_seed(123)
    rand = lambda *s: t.randn(*s, device="cuda")

    def test(name, grid, block, args, y, ref, ops=0):
        def go():
            launch(name, grid, (block, 1, 1) if isinstance(block, int) else block, *args)

        go()
        a, b = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(5):
            go()
        b.record()
        b.synchronize()
        ms = a.elapsed_time(b) / 5
        u, v = y.float().flatten().double(), ref.float().flatten().double()
        cos = t.nn.functional.cosine_similarity(u, v, dim=0).item()
        err = (u - v).abs().max().item()
        print(name, cos, err, ms, ops / ms / 1e9, flush=True)
        if not (cos > 0.9999 and err < 0.001):
            print(y.flatten()[:8], ref.flatten()[:8])
            raise AssertionError(name)

    out = t.empty(8, device="cuda", dtype=t.int32)
    test("abi", (3, 5, 7), (8, 4, 2), (out,), out[2:], t.tensor([8, 4, 2, 3, 5, 7], device="cuda"))
    m, n, k = 1536, 1536, 1536
    x, w = [t.randint(-127, 128, (m, k), dtype=t.int8, device="cuda") for _ in range(2)]
    sa, sw, bias = rand(m).abs() * 0.003, rand(n).abs() * 0.003, rand(n)
    y = rand(m, n)
    test(
        "gemm_w8a8",
        (n // 64, m // 64, 1),
        256,
        (x, w, sa, sw, bias, y, k, n),
        y,
        (x.float() @ w.float().T) * sa[:, None] * sw + bias,
        2 * m * n * k,
    )
    x, w = rand(12, 256), rand(128, 256)
    y, bias = rand(12, 128), rand(128)
    test("linear", (128, 12, 1), 32, (x, w, bias, y, 256, 128), y, x @ w.T + bias)

    for sq, sk in [(2, 2), (257, 257), (67, 512)]:
        q, k, v = rand(sq, 3, 128), rand(sk, 3, 128), rand(sk, 3, 128)
        y = t.empty_like(q)
        scores = q.transpose(0, 1) @ k.permute(1, 2, 0) / 128**0.5
        ref = (scores.softmax(-1) @ v.transpose(0, 1)).transpose(0, 1)
        test("flash_attn_fwd", ((sq + 3) // 4, 3, 1), (32, 4, 1), (q, k, v, y, sq, sk, 3), y, ref)
    x = rand(19, 1536)
    y = t.empty_like(x)
    w = rand(1536)
    for rms, ada in [(0, 1), (1, 0), (0, 0)]:
        b = rand(1536) * (1 - rms)
        z = x if rms else x - x.mean(1, keepdim=True)
        ref = z * (z.square().mean(1, keepdim=True) + 1e-6).rsqrt() * (w + ada) + b
        test("rmsnorm_mod", (19, 1, 1), 256, (x, y, w, b, rms, ada), y, ref)
    q = t.empty_like(x, dtype=t.int8)
    s = rand(19)
    scale = x.abs().amax(1) / 127
    test("quant_act_s8", (19, 1, 1), 256, (x, q, s, 1536), q, (x / scale[:, None]).round())
    t.testing.assert_close(s, scale)

    import struct

    bits = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
    x, b, g = rand(11, 1536), rand(11, 1536), rand(1536)
    y = t.empty_like(x)
    for gelu in [0, 1]:
        ref = t.nn.functional.gelu(x, approximate="tanh") if gelu else t.nn.functional.silu(x)
        test("silu_mul", (6, 11, 1), 256, (x, y, gelu), y, ref)
    test("gate_add", (6, 11, 1), 256, (x, b, g, y), y, x * g + b)
    angles = rand(11, 64)
    cs = t.stack([angles.cos(), angles.sin()], -1)
    ref = t.view_as_complex(x.view(11, 12, 64, 2)) * t.view_as_complex(cs)[:, None]
    test("rope_3d", (12, 11, 1), 64, (x, y, cs), y, t.view_as_real(ref).reshape_as(y))
    idx = t.randperm(x.numel(), device="cuda")
    for inv in [0, 1]:
        ref = x.flatten()[idx.argsort() if inv else idx]
        test("patchify", (66, 1, 1), 256, (x, y, (idx * 4).int(), inv), y, ref)
    f = 10000.0 ** (-t.arange(128, device="cuda") / 128)
    z = rand(256)
    test(
        "time_embed",
        (1, 1, 1),
        128,
        (f, z, bits(757)),
        z,
        t.cat([(f * 757).cos(), (f * 757).sin()]),
    )
    noise = rand(*x.shape)
    test(
        "euler_step",
        (66, 1, 1),
        256,
        (x, b, noise, y, bits(0.757), bits(0.522), bits(0.478)),
        y,
        (x - 0.757 * b) * 0.478 + 0.522 * noise,
    )

    x, b = rand(2, 1027)
    y = t.empty_like(x)
    test("vec_add", (5, 1, 1), 256, (x, b, y, 1027), y, x + b)
    x, w, b = rand(64, 256), rand(256, 128), rand(128)
    y = rand(64, 128)
    test("ordered_linear", (2, 64, 1), 64, (x, w, b, y, 256, 128), y, x @ w + b)
    x = rand(19, 1536)
    y = t.empty_like(x)
    w, b = rand(1536), rand(1536)
    z = x - x.mean(1, keepdim=True)
    ref = z * (z.square().mean(1, keepdim=True) + 1e-6).rsqrt() * (w + 1) + b
    test("ordered_norm", (19, 1, 1), 32, (x, y, w, b, 0, 1), y, ref)
    cs = t.randn(19, 64, 2, dtype=t.float64, device="cuda")
    ref = t.view_as_complex(x.double().view(19, 12, 64, 2)) * t.view_as_complex(cs)[:, None]
    test("ordered_rope", (12, 19, 1), 64, (x, y, cs), y, t.view_as_real(ref).reshape_as(y))
    poly = t.tensor(polynomial(), dtype=t.float64, device="cuda")
    for mode in [0, 1]:
        ref = (
            t.nn.functional.gelu(x.double(), approximate="tanh")
            if mode
            else t.nn.functional.silu(x.double())
        )
        test("ordered_act", (6, 19, 1), 256, (x, y, mode, poly), y, ref)
    q, k, v = rand(257, 12, 128), rand(320, 12, 128), rand(320, 12, 128)
    y = t.empty_like(q)
    scores = q.transpose(0, 1) @ k[:257].permute(1, 2, 0) / 128**0.5
    ref = (scores.softmax(-1) @ v[:257].transpose(0, 1)).transpose(0, 1)
    test("ordered_attn", (257, 12, 1), 64, (q, k, v, y, 257, 257, 12, 0), y, ref)

    # Bound reference memory while checking every row at production sizes.
    sq = 7800
    q = rand(sq, 12, 128)
    for sk in (7800, 512):
        k, v = rand(sk, 12, 128), rand(sk, 12, 128)
        y, ref = t.empty_like(q), t.empty_like(q)
        for start in range(0, sq, 256):
            rows = slice(start, start + 256)
            scores = q[rows].transpose(0, 1) @ k.permute(1, 2, 0) / 128**0.5
            ref[rows] = (scores.softmax(-1) @ v.transpose(0, 1)).transpose(0, 1)
        test("flash_attn_fwd", (sq // 4, 12, 1), (32, 4, 1), (q, k, v, y, sq, sk, 12), y, ref)


def generate(cuda, check, launch, wbin_name, prompt_name, ordered=True):
    import numpy as np
    import struct
    import time

    allocated = 0

    def alloc(size):
        nonlocal allocated
        p = c.c_uint64()
        check(cuda.cuMemAlloc_v2(c.byref(p), c.c_size_t(size)))
        allocated += size
        return p.value

    def upload(a):
        a = np.ascontiguousarray(a)
        p = alloc(a.nbytes)
        check(cuda.cuMemcpyHtoD_v2(c.c_uint64(p), c.c_void_p(a.ctypes.data), c.c_size_t(a.nbytes)))
        return p

    def bits(v):
        return struct.unpack("<I", struct.pack("<f", v))[0]

    # Repack the WBIN panels once before starting the device pipeline.
    weights, scales, dims = {}, {}, {}
    with open(wbin_name, "rb") as f:
        header = struct.unpack("<8s15I", f.read(68))
        if header != (b"WANASM01", 1, 1, 1536, 8960, 12, 30, 16, 16, 256, 4096, 512, 1, 2, 2, 825):
            raise ValueError("expected Wan2.1 T2V 1.3B")
        f.seek(128)
        table = [struct.unpack("<IIQQI4I20x", f.read(64)) for _ in range(header[-1])]
        for idx, kind, offset, size, rank, n, k, _, _ in table:
            f.seek(offset)
            data = f.read(size)
            if kind == 3:
                q = np.frombuffer(data, "i1", n * k).reshape(n // 16, k // 4, 16, 4)
                a = q.transpose(0, 2, 1, 3).reshape(n, k)
                scales[idx] = upload(np.frombuffer(data, "<f4", n, n * k))
            elif kind == 2:
                a = np.frombuffer(data, "<f2").reshape(n // 16, k, 16)
                a = a.transpose(0, 2, 1).reshape(n, k).astype("f4")
            elif kind == 0:
                a = np.frombuffer(data, "<f4")
                if rank == 2:
                    a = a.reshape(n, k)
            else:
                raise ValueError(kind)
            weights[idx] = upload(a.T if ordered and rank == 2 and kind != 3 else a)
            dims[idx] = (n, k)

    prompt = np.zeros(512 * 4096, "f4")
    raw = np.fromfile(prompt_name, "<f4")
    prompt[: len(raw)] = raw
    text = upload(prompt)
    ones, zeros = upload(np.ones(9216, "f4")), upload(np.zeros(1536, "f4"))
    seq, padded, d, h = 7800, 7808, 1536, 8960
    count = seq * 64

    # Channel-major CPU latent. The two patch orders differ in Wan.
    index = np.arange(count, dtype="i4").reshape(16, 5, 30, 2, 52, 2) * 4
    gather = upload(index.transpose(1, 2, 4, 0, 3, 5))
    scatter = upload(index.transpose(1, 2, 4, 3, 5, 0))
    coord = np.indices((5, 30, 52)).reshape(3, -1)
    theta = np.concatenate(
        [axis[:, None] * 10000.0 ** (-np.arange(w) / w) for axis, w in zip(coord, (22, 21, 21))],
        axis=1,
    )
    trig = upload(np.stack([np.cos(theta), np.sin(theta)], -1).astype("f8" if ordered else "f4"))
    poly = upload(np.array(polynomial(), "f8"))
    omega = 10000.0 ** (-np.arange(128) / 128)
    table_t = {
        t: upload(np.r_[np.cos(t * omega), np.sin(t * omega)].astype("f4"))
        for t in (1000.0, 937.5, 833.33331298828125, 625.0)
    }
    freq = upload((10000.0 ** (-np.arange(128) / 128)).astype("f4"))

    # Seeded input and independent DMD noise, same 12-uniform LCG as fill_normal.
    state = 123

    def normal():
        nonlocal state
        data = np.empty(count, "f4")
        for i in range(count):
            total = 0
            for _ in range(12):
                state = (1664525 * state + 1013904223) & 0xFFFFFFFF
                total += state >> 8
            data[i] = total
        return upload(data * (2.0**-24) - 6.0)

    latent, *noise = [normal() for _ in range(4)]
    velocity, patches = alloc(count * 4), alloc(count * 4)
    x, normalized, q, k, v, tmp = [alloc(padded * d * 4) for _ in range(6)]
    ffn, aq, sa = alloc(padded * h * 4), alloc(padded * h), upload(np.zeros(padded, "f4"))
    cache = [(alloc(512 * d * 4), alloc(512 * d * 4)) for _ in range(30)]
    embed, proj, mod = alloc(d * 4), alloc(6 * d * 4), alloc(6 * d * 4)
    ctx = alloc(512 * d * 4)

    def run(name, gx, gy, block, *args):
        launch(name, (gx, gy, 1), (block, 1, 1), *args)

    def linear(src, dst, i, m, quant=True):
        n, width = dims[i]
        if i in scales:
            if quant:
                run("quant_act_s8", m, 1, 256, src, aq, sa, width)
            run(
                "gemm_w8a8",
                n // 64,
                (m + 63) // 64,
                256,
                aq,
                weights[i],
                sa,
                scales[i],
                weights[i + 1],
                dst,
                width,
                n,
            )
        else:
            if ordered:
                run(
                    "ordered_linear", n // 64, m, 64, src, weights[i], weights[i + 1], dst, width, n
                )
            else:
                run("linear", n, m, 32, src, weights[i], weights[i + 1], dst, width, n)

    def act(src, dst, m, width, mode):
        if ordered:
            run("ordered_act", width // 256, m, 256, src, dst, mode, poly)
        else:
            run("silu_mul", width // 256, m, 256, src, dst, mode)

    def normalize(m, *args):
        if ordered:
            run("ordered_norm", m, 1, 32, *args)
        else:
            run("rmsnorm_mod", m, 1, 256, *args)

    def rms(buf, i, m):
        normalize(m, buf, buf, weights[i], zeros, 1, 0)

    def norm(offset):
        normalize(seq, x, normalized, mod + (offset + 1) * d * 4, mod + offset * d * 4, 0, 1)

    def gate(src, add, scale, dst, m=seq, width=d):
        run("gate_add", width // 256, m, 256, src, add, scale, dst)

    def attention(key, value, sk):
        if ordered:
            for start_q in range(0, seq, 1024):
                run(
                    "ordered_attn",
                    min(1024, seq - start_q),
                    12,
                    64,
                    q,
                    key,
                    value,
                    normalized,
                    seq,
                    sk,
                    12,
                    start_q,
                )
            return
        launch(
            "flash_attn_fwd", (seq // 4, 12, 1), (32, 4, 1), q, key, value, normalized, seq, sk, 12
        )

    peak = 0

    def sync():
        nonlocal peak
        check(cuda.cuCtxSynchronize())
        free, total = c.c_size_t(), c.c_size_t()
        check(cuda.cuMemGetInfo_v2(c.byref(free), c.byref(total)))
        peak = max(peak, total.value - free.value)

    print("Device allocations MiB", allocated / 2**20, flush=True)
    sync()
    start = time.perf_counter()
    linear(text, tmp, 2, 512)
    act(tmp, tmp, 512, d, 1)
    linear(tmp, ctx, 4, 512)
    for layer, (ck, cv) in enumerate(cache):
        i = 1000 + layer * 64
        linear(ctx, ck, i + 15, 512, layer == 0)
        rms(ck, i + 22, 512)
        linear(ctx, cv, i + 17, 512, False)
    sync()
    print("Context seconds", time.perf_counter() - start, flush=True)
    times = (1000.0, 937.5, 833.33331298828125, 625.0, 0.0)
    for step, (t, next_t) in enumerate(zip(times, times[1:])):
        run("patchify", seq, 1, 64, latent, patches, gather, 0)
        linear(patches, x, 0, seq)
        if not ordered:
            run("time_embed", 1, 1, 128, freq, tmp, bits(t))
        linear(table_t[t] if ordered else tmp, q, 6, 1)
        act(q, q, 1, d, 0)
        linear(q, embed, 8, 1)
        act(embed, q, 1, d, 0)
        linear(q, proj, 10, 1)
        for layer, (ck, cv) in enumerate(cache):
            i = 1000 + layer * 64
            gate(proj, weights[i], ones, mod, 1, 6 * d)
            norm(0)
            linear(normalized, q, i + 1, seq)
            linear(normalized, k, i + 3, seq, False)
            linear(normalized, v, i + 5, seq, False)
            rms(q, i + 9, seq)
            rms(k, i + 10, seq)
            for buf in (q, k):
                run("ordered_rope" if ordered else "rope_3d", 12, seq, 64, buf, buf, trig)
            attention(k, v, seq)
            linear(normalized, tmp, i + 7, seq)
            gate(tmp, x, mod + 2 * d * 4, x)
            normalize(seq, x, normalized, weights[i + 11], weights[i + 12], 0, 0)
            linear(normalized, q, i + 13, seq)
            rms(q, i + 21, seq)
            attention(ck, cv, 512)
            linear(normalized, tmp, i + 19, seq)
            gate(tmp, x, ones, x)
            norm(3)
            linear(normalized, ffn, i + 23, seq)
            act(ffn, ffn, seq, h, 1)
            linear(ffn, tmp, i + 25, seq)
            gate(tmp, x, mod + 5 * d * 4, x)
            if layer in (0, 9, 19, 29):
                sync()
                print(
                    "step",
                    step + 1,
                    "layer",
                    layer + 1,
                    "seconds",
                    time.perf_counter() - start,
                    flush=True,
                )
        for j in (0, d * 4):
            gate(embed, weights[12] + j, ones, mod + j, 1)
        norm(0)
        linear(normalized, patches, 13, seq)
        run("patchify", seq, 1, 64, patches, velocity, scatter, 1)
        run(
            "euler_step",
            seq,
            1,
            64,
            latent,
            velocity,
            noise[step % 3],
            latent,
            bits(t / 1000),
            bits(next_t / 1000),
            bits(1 - next_t / 1000),
        )
    sync()
    print("Total seconds", time.perf_counter() - start, flush=True)
    print("Sampled device usage MiB", peak / 2**20, flush=True)
    result = np.empty((16, 5, 60, 104), "f4")
    check(cuda.cuMemcpyDtoH_v2(c.c_void_p(result.ctypes.data), c.c_uint64(latent), result.nbytes))
    if not np.isfinite(result).all():
        raise ValueError("nonfinite latent")
    result.tofile("gpu.f32")
    result.transpose(1, 0, 2, 3).tofile("gpu_tchw.f32")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", action="store_true", help="copy script and cubin to an existing directory")
    parser.add_argument("--cubin", type=Path, default=Path("sm61.cubin"))
    parser.add_argument("--remote-host", default=os.getenv("WAN_REMOTE_HOST"))
    parser.add_argument("--ssh-key", default=os.getenv("WAN_SSH_KEY"))
    parser.add_argument("--remote-dir", default=os.getenv("WAN_REMOTE_DIR"))
    parser.add_argument("--remote-python", default=os.getenv("WAN_REMOTE_PYTHON"))
    parser.add_argument("--wbin-name", default=os.getenv("WAN_WBIN_NAME"))
    parser.add_argument("--prompt-name", default=os.getenv("WAN_PROMPT_NAME"))
    parser.add_argument("--dit", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--reference", type=Path, help="CPU latent, raw CTHW FP32")
    args = parser.parse_args()
    if not args.dit and (args.reference or args.fast):
        parser.error("--fast and --reference require --dit")
    if args.dit and not (args.wbin_name and args.prompt_name):
        parser.error("--dit requires --wbin-name (WAN_WBIN_NAME) and --prompt-name (WAN_PROMPT_NAME)")
    if args.remote:
        run_remote(parser, args)
    elif args.dit:
        generate(*load(args.cubin, True), args.wbin_name, args.prompt_name, ordered=not args.fast)
        if args.reference:
            import numpy as np

            a, b = [np.fromfile(p, "<f4").astype("f8") for p in ("gpu.f32", args.reference)]
            cosine = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
            print("latent cosine", cosine, "max_abs_err", np.abs(a - b).max())
            if not cosine > 0.999:
                raise AssertionError("latent cosine")
    else:
        verify(*load(args.cubin))
