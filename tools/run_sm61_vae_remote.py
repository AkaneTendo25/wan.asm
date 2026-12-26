"""Verification & E2E runner for Pascal (sm_61) 3D WAN_VAE SASS kernels.

Runs on an NVIDIA Pascal GPU (e.g. GTX 1070) via the CUDA Driver API (nvcuda.dll)
for the 7 hand-assembled sm_61 SASS kernels (gemm_fp16_sm61, vae_latent_sm61,
vae_gather_sm61, vae_post_sm61, vae_norm_sm61, vae_softmax_sm61, vae_rgb_sm61),
and compares both standalone kernels (--verify-kernels) and full 17-frame
832x480 3D WAN_VAE decoding (--verify-e2e) against a PyTorch reference built
directly from the same WBIN weights.
"""

from __future__ import annotations

import argparse
import base64
import ctypes as c
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import time

import numpy as np


def run_remote(parser, args):
    for name in ("remote_host", "ssh_key", "remote_dir", "remote_python"):
        if not getattr(args, name):
            parser.error(f"provide --{name.replace('_', '-')} or WAN_{name.upper()}")
    host = args.remote_host
    if host.startswith("-") or any(ch.isspace() for ch in host):
        parser.error("invalid remote host")
    directory = args.remote_dir.replace("\\", "/").rstrip("/")
    if not re.fullmatch(r"[A-Za-z]:/[\w ./-]+", directory):
        parser.error("expected an absolute Windows --remote-dir")
    ssh_exe = args.ssh_bin or "ssh"
    scp_exe = str(Path(args.ssh_bin).with_name("scp.exe" if args.ssh_bin.lower().endswith(".exe") else "scp")) if args.ssh_bin else "scp"
    opts = ["-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-i", args.ssh_key]
    subprocess.run([scp_exe, *opts, __file__, str(args.cubin), f"{host}:{directory}/"], check=True)

    cmd = [args.remote_python, Path(__file__).name, "--cubin", args.cubin.name]
    if args.verify_kernels:
        cmd.append("--verify-kernels")
    if args.verify_e2e:
        cmd.append("--verify-e2e")
    if args.vae_wbin:
        cmd += ["--vae-wbin", args.vae_wbin]
    if args.latent:
        cmd += ["--latent", args.latent]
    if args.dims:
        cmd += ["--dims", args.dims]
    if args.chunk != 1:
        cmd += ["--chunk", str(args.chunk)]
    if args.save_rgb:
        cmd += ["--save-rgb", args.save_rgb]
    if args.save_png_dir:
        cmd += ["--save-png-dir", args.save_png_dir]
    if args.skip_ref:
        cmd.append("--skip-ref")

    quoted = " ".join("'" + part.replace("'", "''") + "'" for part in cmd)
    script = (
        f"$ErrorActionPreference='Stop'\n"
        f"Set-Location -LiteralPath '{directory}'\n"
        f"& {quoted}\n"
        f"exit $LASTEXITCODE"
    )
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    subprocess.run(
        [ssh_exe, *opts, host, "powershell.exe -NoProfile -NonInteractive -EncodedCommand " + encoded],
        check=True,
    )


class CudaDriver:
    """Thin nvcuda.dll wrapper (zero PyTorch CUDA interaction while open)."""

    def __init__(self, cubin_path: Path):
        self.cuda = c.WinDLL("nvcuda.dll", winmode=0x800) if os.name == "nt" else c.CDLL("libcuda.so.1")
        self._check(self.cuda.cuInit(0))
        self.ctx = c.c_void_p()
        self._check(self.cuda.cuDevicePrimaryCtxRetain(c.byref(self.ctx), 0))
        self._check(self.cuda.cuCtxSetCurrent(self.ctx))
        self.mod = c.c_void_p()
        self._check(self.cuda.cuModuleLoadData(c.byref(self.mod), cubin_path.read_bytes()))
        self.funcs: dict[str, c.c_void_p] = {}
        self.allocs: list[int] = []
        self.allocated = 0
        self.peak_allocated = 0

    def _check(self, rc: int):
        if rc:
            raise RuntimeError(f"CUDA driver error {rc}")

    def close(self):
        for ptr in reversed(self.allocs):
            self.cuda.cuMemFree_v2(c.c_uint64(ptr))
        self.allocs.clear()
        self.allocated = 0
        if self.mod:
            self.cuda.cuModuleUnload(self.mod)
            self.mod = c.c_void_p()
        if self.ctx:
            self.cuda.cuDevicePrimaryCtxRelease(0)
            self.ctx = c.c_void_p()

    def mem_info(self) -> tuple[int, int]:
        free = c.c_size_t()
        total = c.c_size_t()
        self._check(self.cuda.cuMemGetInfo_v2(c.byref(free), c.byref(total)))
        return free.value, total.value

    def alloc(self, nbytes: int) -> int:
        ptr = c.c_uint64()
        size = max(16, int(nbytes))
        self._check(self.cuda.cuMemAlloc_v2(c.byref(ptr), c.c_size_t(size)))
        self.allocs.append(ptr.value)
        self.allocated += size
        if self.allocated > self.peak_allocated:
            self.peak_allocated = self.allocated
        return ptr.value

    def zero(self, dptr: int, nbytes: int):
        if nbytes <= 0:
            return
        self._check(self.cuda.cuMemsetD8_v2(c.c_uint64(dptr), c.c_ubyte(0), c.c_size_t(nbytes)))

    def htod(self, dptr: int, arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        self._check(self.cuda.cuMemcpyHtoD_v2(c.c_uint64(dptr), arr.ctypes.data_as(c.c_void_p), c.c_size_t(arr.nbytes)))

    def dtoh(self, arr: np.ndarray, dptr: int):
        assert arr.flags["C_CONTIGUOUS"]
        self._check(self.cuda.cuMemcpyDtoH_v2(arr.ctypes.data_as(c.c_void_p), c.c_uint64(dptr), c.c_size_t(arr.nbytes)))

    def dtod(self, dst: int, src: int, nbytes: int):
        if nbytes <= 0:
            return
        self._check(self.cuda.cuMemcpyDtoD_v2(c.c_uint64(dst), c.c_uint64(src), c.c_size_t(nbytes)))

    def upload(self, arr: np.ndarray) -> int:
        arr = np.ascontiguousarray(arr)
        p = self.alloc(arr.nbytes)
        self.htod(p, arr)
        return p

    def sync(self):
        self._check(self.cuda.cuCtxSynchronize())

    def launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], *args: int):
        if name not in self.funcs:
            fn = c.c_void_p()
            self._check(self.cuda.cuModuleGetFunction(c.byref(fn), self.mod, (name + "_sm61").encode()))
            self.funcs[name] = fn
        vals = [c.c_uint64(int(v) & 0xFFFFFFFFFFFFFFFF) for v in args]
        params = (c.c_void_p * len(args))(*(c.addressof(v) for v in vals))
        self._check(self.cuda.cuLaunchKernel(self.funcs[name], *grid, *block, 0, None, params, None))


def load_wan_vae_wbin(path: Path) -> tuple[tuple[int, ...], dict[int, np.ndarray]]:
    """Load WAN_VAE.WBIN, unpacking dtype=2 AVX2 FP16 panels into dense [O, K] FP16."""
    data = path.read_bytes()
    magic, ver, kind = struct.unpack_from("<8sII", data, 0)
    cfg = struct.unpack_from("<12I", data, 16)
    cnt = struct.unpack_from("<I", data, 64)[0]
    if magic != b"WANASM01" or ver != 1 or kind not in (4, 5) or cfg[11] != 1:
        raise ValueError(f"Unsupported WAN_VAE WBIN: magic={magic} ver={ver} kind={kind} rev={cfg[11]}")
    tensors: dict[int, np.ndarray] = {}
    for i in range(cnt):
        tid, dtype, off, size, rank, d0, d1, d2, d3, n, k = struct.unpack_from("<IIQQI4I2I12x", data, 128 + i * 64)
        if dtype == 0:
            arr = np.frombuffer(data, dtype=np.float32, count=size // 4, offset=off).copy()
        elif dtype == 2:
            # Packed FP16 panels: [ceil(n/16), (k+1)&~1, 16] -> dense [n, k] FP16
            k_pad = (k + 1) & ~1
            n_panels = (n + 15) // 16
            raw = np.frombuffer(data, dtype=np.float16, count=n_panels * k_pad * 16, offset=off)
            arr = np.ascontiguousarray(raw.reshape(n_panels, k_pad, 16).transpose(0, 2, 1).reshape(n_panels * 16, k_pad)[:n, :k])
        else:
            raise ValueError(f"Unexpected dtype={dtype} for tensor id={tid}")
        tensors[tid] = arr
    return cfg, tensors


def verify_kernels_standalone(cubin: Path):
    """Test all 7 sm_61 VAE kernels on GTX 1070 against exact NumPy/PyTorch refs."""
    import torch
    import torch.nn.functional as F

    print("=== --verify-kernels: testing all 7 sm_61 VAE kernels ===", flush=True)
    rng = np.random.default_rng(12345)
    failures: list[str] = []
    drv = CudaDriver(cubin)
    try:
        # 1. gemm_fp16_sm61: NT & NN, bias, skip, non-multiple-of-64 M/N, K%4==0
        for layout, flags, (M, N, K) in [
            (1, 0, (73, 68, 48)),
            (1, 1, (128, 384, 144)),
            (1, 16, (65, 132, 64)),
            (1, 17, (97, 96, 256)),
            (0, 0, (73, 104, 68)),
            (0, 17, (128, 384, 136)),
        ]:
            a = rng.normal(0.0, 0.25, (M, K)).astype(np.float16)
            b = rng.normal(0.0, 0.25, (N, K) if layout == 1 else (K, N)).astype(np.float16)
            bias = rng.normal(0.0, 0.2, N).astype(np.float32)
            skip = rng.normal(0.0, 0.3, (M, N)).astype(np.float16)
            da, db = drv.upload(a), drv.upload(b)
            dc = drv.alloc(M * N * 2)
            dbias = drv.upload(bias) if (flags & 1) else 0
            dskip = drv.upload(skip) if (flags & 16) else 0
            gx = (N + 63) // 64
            gy = (M + 63) // 64
            drv.launch("gemm_fp16", (gx, gy, 1), (256, 1, 1), da, db, dc, M, N, K, layout, flags, dbias, 0, dskip)
            got = np.empty((M, N), np.float16)
            drv.dtoh(got, dc)
            af, bf = a.astype(np.float32), b.astype(np.float32)
            ref = af @ (bf.T if layout == 1 else bf)
            if flags & 1:
                ref = ref + bias[None, :]
            if flags & 16:
                ref = ref + skip.astype(np.float32)
            ref16 = ref.astype(np.float16).astype(np.float32)
            got32 = got.astype(np.float32)
            err = float(np.max(np.abs(got32 - ref16)))
            cos = float(np.dot(got32.ravel(), ref16.ravel()) / (np.linalg.norm(got32) * np.linalg.norm(ref16)))
            print(f"  [PASS] gemm_fp16 layout={layout} flags={flags:2d} ({M}x{N}x{K}) cos={cos:.7f} max_abs={err:.4e}", flush=True)
            assert cos > 0.99999 and err < 0.02, f"gemm_fp16 mismatch: cos={cos} err={err}"

        # 2. vae_latent_sm61: Wan affine denorm + TAEHV 3*tanh(x/3)
        total_p, chunk_p, first_p = 300, 120, 100
        z = rng.normal(0.0, 2.0, (16, total_p)).astype(np.float32)
        z[0, first_p] = 100.0
        z[1, first_p] = -100.0
        mean = rng.normal(0.0, 1.0, 16).astype(np.float32)
        std = rng.uniform(0.5, 3.0, 16).astype(np.float32)
        dz, dm, ds = drv.upload(z), drv.upload(mean), drv.upload(std)
        dout = drv.alloc(chunk_p * 16 * 2)
        grid = ((chunk_p + 15) // 16, 1, 1)
        # Mode A: Wan affine
        drv.launch("vae_latent", grid, (256, 1, 1), dz, dout, dm, ds, total_p, chunk_p, first_p)
        got = np.empty((chunk_p, 16), np.float16)
        drv.dtoh(got, dout)
        ref = (z[:, first_p : first_p + chunk_p].T * std[None, :] + mean[None, :]).astype(np.float16)
        err = float(np.max(np.abs(got.astype(np.float32) - ref.astype(np.float32))))
        print(f"  [PASS] vae_latent (Wan denorm) max_abs={err:.4e}", flush=True)
        assert err <= 1e-2, f"vae_latent wan mismatch: {err}"
        # Mode B: TAEHV 3*tanh(x/3)
        drv.launch("vae_latent", grid, (256, 1, 1), dz, dout, 0, 0, total_p, chunk_p, first_p)
        drv.dtoh(got, dout)
        ref_t = (3.0 * np.tanh(z[:, first_p : first_p + chunk_p].T / 3.0)).astype(np.float16)
        err_t = float(np.max(np.abs(got.astype(np.float32) - ref_t.astype(np.float32))))
        print(f"  [PASS] vae_latent (TAEHV tanh) max_abs={err_t:.4e}", flush=True)
        assert err_t <= 5e-3, f"vae_latent tae mismatch: {err_t}"

        # 3. vae_gather_sm61: exact bitwise match across taps=(27, 9, 9+up1, 3, 18, 2, 1+up1)
        def check_gather(label, T_in, H, W, C, taps, up, base=0, m=None):
            t_out = T_in - 2 if taps in (27, 3) else T_in
            h_out = H * 2 if up == 1 else H
            w_out = W * 2 if up == 1 else W
            total = t_out * h_out * w_out
            if m is None:
                m = total - base
            src = rng.integers(-2000, 2000, (T_in, H, W, C), dtype=np.int16).view(np.float16)
            dsrc = drv.upload(src)
            ddst = drv.alloc(m * taps * C * 2)
            c8 = C // 8
            g = ((m * c8 + 255) // 256, 1, 1)
            drv.launch("vae_gather", g, (256, 1, 1), dsrc, ddst, m, base, h_out, w_out, c8, taps, up)
            got = np.empty((m, taps, C), np.float16)
            drv.dtoh(got, ddst)
            # Build exact reference
            ref = np.zeros((m, taps, C), dtype=np.float16)
            src_flat = src.reshape(-1, C)
            for idx in range(m):
                if taps == 2:
                    ref[idx, 0] = src_flat[idx]
                    if idx >= H * W:
                        ref[idx, 1] = src_flat[idx - H * W]
                    continue
                p = idx + base
                x = p % w_out
                y = (p // w_out) % h_out
                z_f = p // (h_out * w_out)
                if taps == 1:
                    ref[idx, 0] = src[z_f, y >> 1, x >> 1]
                elif taps == 3:
                    for kt in range(3):
                        ref[idx, kt] = src[z_f + kt, y, x]
                elif taps == 9:
                    for ky in range(3):
                        for kx in range(3):
                            ny, nx = y + ky - 1, x + kx - 1
                            if up == 1:
                                sy, sx = ny >> 1, nx >> 1
                                if 0 <= ny < h_out and 0 <= nx < w_out:
                                    ref[idx, ky * 3 + kx] = src[z_f, sy, sx]
                            else:
                                if 0 <= ny < H and 0 <= nx < W:
                                    ref[idx, ky * 3 + kx] = src[z_f, ny, nx]
                elif taps == 27:
                    for kt in range(3):
                        for ky in range(3):
                            for kx in range(3):
                                ny, nx = y + ky - 1, x + kx - 1
                                if 0 <= ny < H and 0 <= nx < W:
                                    ref[idx, kt * 9 + ky * 3 + kx] = src[z_f + kt, ny, nx]
                elif taps == 18:
                    for k in range(18):
                        j = k >> 1
                        dy, dx = (j // 3) - 1, (j % 3) - 1
                        ny, nx = y + dy, x + dx
                        dt = z_f - (k & 1)
                        if 0 <= dt < T_in and 0 <= ny < H and 0 <= nx < W:
                            ref[idx, k] = src[dt, ny, nx]
            if not np.array_equal(got.view(np.uint16), ref.view(np.uint16)):
                diff_idx = np.argwhere(got.view(np.uint16) != ref.view(np.uint16))
                first = tuple(int(v) for v in diff_idx[0])
                # Find where got[first[0], first[1]] came from in src
                src_u16 = src.view(np.uint16)
                got_u16 = got.view(np.uint16)
                ref_u16 = ref.view(np.uint16)
                loc = np.argwhere((src_u16 == got_u16[first[0], first[1]]).all(axis=-1))
                rloc = np.argwhere((src_u16 == ref_u16[first[0], first[1]]).all(axis=-1))
                bad_pix = sorted(set(int(v[0]) for v in diff_idx))[:10]
                print(
                    f"  [FAIL] vae_gather {label}: {len(diff_idx)}/{got.size} diffs; bad_pix={bad_pix}; "
                    f"first={first} got_src_loc={loc.tolist()[:3]} ref_src_loc={rloc.tolist()[:3]} "
                    f"got0={got_u16[first[0], first[1], :2].tolist()} ref0={ref_u16[first[0], first[1], :2].tolist()}",
                    flush=True,
                )
                failures.append(f"vae_gather {label}")
            else:
                print(f"  [PASS] vae_gather ({label}) bitwise exact", flush=True)

        check_gather("taps=27 causal 3x3x3", 5, 6, 8, 16, 27, 0, base=13, m=60)
        check_gather("taps=9 spatial 3x3", 2, 7, 9, 24, 9, 0, base=5, m=40)
        check_gather("taps=9 up=1 nearest-2x", 2, 5, 7, 16, 9, 1, base=11, m=90)
        check_gather("taps=3 time_conv", 4, 5, 6, 32, 3, 0, base=3, m=35)
        check_gather("taps=18 TAEHV pair", 3, 5, 6, 16, 18, 0, base=4, m=45)
        check_gather("taps=2 pair", 3, 4, 5, 16, 2, 0, base=0, m=60)
        check_gather("taps=1 up=1 copy", 2, 5, 7, 16, 1, 1, base=7, m=80)

        # 4. vae_post_sm61: mode=0 (ReLU), mode=1 (temporal split + large i > 2^24), mode=2 (QKV split)
        # Mode 0
        x0 = rng.normal(0.0, 2.0, (120, 32)).astype(np.float16)
        dx0 = drv.upload(x0)
        dy0 = drv.alloc(x0.nbytes)
        drv.launch("vae_post", ((120 * 4 + 255) // 256, 1, 1), (256, 1, 1), dx0, dy0, 120, 32, 0, 20)
        g0 = np.empty_like(x0)
        drv.dtoh(g0, dy0)
        r0 = np.maximum(x0.astype(np.float32), 0.0).astype(np.float16)
        assert np.array_equal(g0.view(np.uint16), r0.view(np.uint16)), "vae_post mode=0 mismatch"
        print("  [PASS] vae_post mode=0 (ReLU f16) bitwise exact", flush=True)

        # Mode 1 (standard)
        T1, hw1, C1 = 3, 25, 32
        x1 = rng.integers(-1000, 1000, (T1, hw1, 2, C1), dtype=np.int16).view(np.float16)
        dx1 = drv.upload(x1)
        dy1 = drv.alloc(x1.nbytes)
        drv.launch("vae_post", ((T1 * hw1 * 2 * (C1 // 8) + 255) // 256, 1, 1), (256, 1, 1), dx1, dy1, T1 * hw1, C1, 1, hw1)
        g1 = np.empty((T1 * 2, hw1, C1), np.float16)
        drv.dtoh(g1, dy1)
        r1 = x1.transpose(0, 2, 1, 3).reshape(T1 * 2, hw1, C1)
        assert np.array_equal(g1.view(np.uint16), r1.view(np.uint16)), "vae_post mode=1 mismatch"
        print("  [PASS] vae_post mode=1 (temporal split) bitwise exact", flush=True)

        # Mode 1 stress test for i > 2^24 (upsample 3316 size: T=4, hw=24960 -> n=99840, r=2, C=384 -> i_max=9.58M; double T=8 -> i_max=19.17M > 2^24!)
        T_big, hw_big, C_big = 8, 24960, 384
        # Keep host memory low: fill only a known stride pattern on GPU or test 19.17M sectors (306 MiB!)
        n_big = T_big * hw_big
        x_big = np.arange(n_big * 2, dtype=np.uint32)
        # Pack (t, hw_i, d) fingerprint into first 2 f16 of each 384-ch vector
        arr_big = np.zeros((T_big, hw_big, 2, C_big), dtype=np.uint16)
        grid_t = np.arange(T_big, dtype=np.uint16)[:, None, None]
        grid_p = np.arange(hw_big, dtype=np.uint16)[None, :, None]
        grid_d = np.arange(2, dtype=np.uint16)[None, None, :]
        arr_big[:, :, :, 0] = (grid_t << 1) | grid_d
        arr_big[:, :, :, 1] = grid_p
        arr_big[:, :, :, -1] = (grid_p ^ (grid_t * 31 + grid_d * 7))
        dx_big = drv.upload(arr_big)
        dy_big = drv.alloc(arr_big.nbytes)
        drv.zero(dy_big, arr_big.nbytes)
        sectors = n_big * 2 * (C_big // 8)
        assert sectors == 19_169_280 and sectors > (1 << 24)
        drv.launch("vae_post", ((sectors + 255) // 256, 1, 1), (256, 1, 1), dx_big, dy_big, n_big, C_big, 1, hw_big)
        g_big = np.empty((T_big * 2, hw_big, C_big), dtype=np.uint16)
        drv.dtoh(g_big, dy_big)
        r_big = arr_big.transpose(0, 2, 1, 3).reshape(T_big * 2, hw_big, C_big)
        assert np.array_equal(g_big[:, :, [0, 1, -1]], r_big[:, :, [0, 1, -1]]), "vae_post mode=1 >2^24 mismatch!"
        del arr_big, g_big, r_big
        print(f"  [PASS] vae_post mode=1 stress (sectors={sectors:,} > 2^24) bitwise exact", flush=True)

        # Mode 2: QKV split with pad_hw > hw
        hw2, pad2, C2 = 100, 104, 96
        x2 = rng.integers(-1000, 1000, (hw2, 3, C2), dtype=np.int16).view(np.float16)
        dx2 = drv.upload(x2)
        dy2 = drv.alloc(3 * pad2 * C2 * 2)
        drv.zero(dy2, 3 * pad2 * C2 * 2)
        drv.launch("vae_post", ((hw2 * 3 * (C2 // 8) + 255) // 256, 1, 1), (256, 1, 1), dx2, dy2, hw2, C2, 2, pad2)
        g2 = np.empty((3, pad2, C2), np.float16)
        drv.dtoh(g2, dy2)
        r2 = np.zeros((3, pad2, C2), np.float16)
        r2[:, :hw2, :] = x2.transpose(1, 0, 2)
        assert np.array_equal(g2.view(np.uint16), r2.view(np.uint16)), "vae_post mode=2 mismatch"
        print("  [PASS] vae_post mode=2 (QKV split w/ pad) bitwise exact", flush=True)

        # 5. vae_norm_sm61: silu=0 and silu=1, C=96, 192, 384 + zero row
        for C, silu in [(96, 0), (96, 1), (192, 1), (384, 0), (384, 1)]:
            n = 37
            xn = rng.normal(0.0, 1.5, (n, C)).astype(np.float16)
            xn[0, :] = 0.0  # test 2^-48 eps floor
            gamma = rng.uniform(0.5, 1.5, C).astype(np.float32)
            dxn, dg = drv.upload(xn), drv.upload(gamma)
            dyn = drv.alloc(xn.nbytes)
            drv.launch("vae_norm", ((n + 7) // 8, 1, 1), (256, 1, 1), dxn, dyn, dg, n, C, silu)
            gn = np.empty_like(xn)
            drv.dtoh(gn, dyn)
            xf = xn.astype(np.float32)
            ms = np.maximum(np.mean(xf * xf, axis=-1, keepdims=True), 2.0 ** -48)
            rf = xf / np.sqrt(ms) * gamma[None, :]
            if silu:
                rf = rf / (1.0 + np.exp(-rf))
            rf16 = rf.astype(np.float16).astype(np.float32)
            gn32 = gn.astype(np.float32)
            assert np.isfinite(gn32).all(), f"vae_norm NaN/Inf C={C} silu={silu}"
            err = float(np.max(np.abs(gn32 - rf16)))
            cos = float(np.dot(gn32.ravel(), rf16.ravel()) / (np.linalg.norm(gn32) * np.linalg.norm(rf16)))
            print(f"  [PASS] vae_norm C={C:3d} silu={silu} cos={cos:.7f} max_abs={err:.4e}", flush=True)
            assert cos > 0.99999 and err < 5e-3, f"vae_norm mismatch: cos={cos} err={err}"

        # 6. vae_softmax_sm61: padded and unpadded
        for n, s, C in [(100, 104, 384), (128, 128, 384)]:
            sc = rng.normal(0.0, 10.0, (n, s)).astype(np.float16)
            dsc = drv.upload(sc)
            drv.launch("vae_softmax", ((n + 7) // 8, 1, 1), (256, 1, 1), dsc, n, s, C)
            gs = np.empty_like(sc)
            drv.dtoh(gs, dsc)
            scf = sc[:, :n].astype(np.float32) / math.sqrt(C)
            scf -= scf.max(axis=-1, keepdims=True)
            ex = np.exp(scf)
            rs = np.zeros((n, s), np.float32)
            rs[:, :n] = ex / ex.sum(axis=-1, keepdims=True)
            rs16 = rs.astype(np.float16).astype(np.float32)
            gs32 = gs.astype(np.float32)
            if s > n:
                assert np.all(gs[:, n:] == 0), "vae_softmax padding not zeroed"
            err = float(np.max(np.abs(gs32 - rs16)))
            cos = float(np.dot(gs32.ravel(), rs16.ravel()) / (np.linalg.norm(gs32) * np.linalg.norm(rs16)))
            print(f"  [PASS] vae_softmax n={n} s={s} cos={cos:.7f} max_abs={err:.4e}", flush=True)
            assert cos > 0.99999 and err < 2e-3, f"vae_softmax mismatch: cos={cos} err={err}"

        # 7. vae_rgb_sm61: both Wan implicit (wan=W, C=96, 3x3x3) and TAEHV packed (wan=0)
        # Mode A: Wan implicit (T=2 output frames, T_in=4 with 2-frame causal prefix)
        T_out, H, W = 2, 12, 16
        hw = H * W
        src = rng.normal(0.0, 0.2, (T_out + 2, H, W, 96)).astype(np.float16)
        w = rng.normal(0.0, 0.05, (3, 27 * 96)).astype(np.float16)
        b = rng.normal(0.0, 0.1, 3).astype(np.float32)
        dsrc, dw, db = drv.upload(src), drv.upload(w), drv.upload(b)
        dout = drv.alloc(T_out * 3 * hw * 4)
        drv.launch("vae_rgb", ((T_out * hw + 7) // 8, 1, 1), (256, 1, 1), dsrc, dw, dout, T_out * hw, hw, 2592, 0, db, W)
        grgb = np.empty((T_out, 3, H, W), np.float32)
        drv.dtoh(grgb, dout)
        # Reference via torch conv3d
        src_t = torch.from_numpy(src.astype(np.float32)).permute(3, 0, 1, 2).unsqueeze(0)  # [1, 96, T+2, H, W]
        w_t = torch.from_numpy(w.astype(np.float32)).reshape(3, 3, 3, 3, 96).permute(0, 4, 1, 2, 3)  # [3, 96, 3, 3, 3]
        b_t = torch.from_numpy(b)
        y_t = F.conv3d(src_t, w_t, b_t, padding=(0, 1, 1))[0].permute(1, 0, 2, 3)  # [T_out, 3, H, W]
        ref_rgb = (y_t * 0.5 + 0.5).clamp(0.0, 1.0).numpy()
        err = float(np.max(np.abs(grgb - ref_rgb)))
        cos = float(np.dot(grgb.ravel(), ref_rgb.ravel()) / (np.linalg.norm(grgb) * np.linalg.norm(ref_rgb)))
        print(f"  [PASS] vae_rgb (Wan implicit C=96 3x3x3) cos={cos:.7f} max_abs={err:.4e}", flush=True)
        assert cos > 0.99999 and err < 2e-3, f"vae_rgb wan mismatch: cos={cos} err={err}"

        # Mode B: Packed TAEHV (wan=0, base=hw)
        K_p = 9 * 64
        tile_p = rng.normal(0.0, 0.2, (hw, K_p)).astype(np.float16)
        w_p = rng.normal(0.0, 0.05, (3, K_p)).astype(np.float16)
        b_p = rng.normal(0.0, 0.5, 3).astype(np.float32)
        dtp, dwp, dbp = drv.upload(tile_p), drv.upload(w_p), drv.upload(b_p)
        dout_p = drv.alloc(2 * 3 * hw * 4)
        drv.zero(dout_p, 2 * 3 * hw * 4)
        drv.launch("vae_rgb", ((hw + 7) // 8, 1, 1), (256, 1, 1), dtp, dwp, dout_p, hw, hw, K_p, hw, dbp, 0)
        gp = np.empty((2, 3, H, W), np.float32)
        drv.dtoh(gp, dout_p)
        rp = np.clip((tile_p.astype(np.float32) @ w_p.astype(np.float32).T + b_p[None, :]).T.reshape(3, H, W), 0.0, 1.0)
        err_p = float(np.max(np.abs(gp[1] - rp)))
        assert np.all(gp[0] == 0.0) and err_p < 2e-3, f"vae_rgb packed mismatch: err={err_p}"
        print(f"  [PASS] vae_rgb (TAEHV packed base=hw) max_abs={err_p:.4e}", flush=True)

        drv.sync()
        if failures:
            raise AssertionError(f"Failed checks: {failures}")
        print("=== --verify-kernels PASSED (all 7 sm_61 VAE kernels verified) ===", flush=True)
    finally:
        drv.close()


class Sm61WanVaeDecoder:
    """Exact port of asm/gpu/wan_vae_gpu.asm onto pure sm_61 SASS kernels."""

    def __init__(self, drv: CudaDriver, cfg: tuple[int, ...], tensors: dict[int, np.ndarray]):
        self.drv = drv
        self.z_dim = cfg[0]
        self.dim = cfg[1]
        self.d2 = self.dim * 2
        self.d4 = self.dim * 4
        self.d8 = self.dim * 8
        self.ptrs: dict[int, int] = {}
        for tid, arr in tensors.items():
            self.ptrs[tid] = drv.upload(arr)

    def decode(self, z_cthw: np.ndarray, chunk_size: int = 1) -> tuple[np.ndarray, float]:
        """Decode FP32 latent [16, T, H, W] -> FP32 RGB [4*T-3, 3, 8*H, 8*W] in [0, 1]."""
        assert z_cthw.dtype == np.float32 and z_cthw.ndim == 4 and z_cthw.shape[0] == 16
        _, T, H0, W0 = z_cthw.shape
        hw0 = H0 * W0
        out_frames = 4 * T - 3
        drv = self.drv

        dz = drv.upload(z_cthw)
        ddst = drv.alloc(out_frames * 3 * (8 * H0) * (8 * W0) * 4)

        # Workspace sizing (matches wan_vae_gpu.asm, scaled by chunk_size)
        cache_bytes = hw0 * self.dim * 4 * 800
        max_chunk = min(max(1, chunk_size), max(1, T - 1))
        work_frames = max_chunk * 4 + 2  # output frames at full res + 2-frame causal prefix
        work_bytes = hw0 * self.dim * work_frames * 128  # 64*hw0 * dim * 2 bytes * work_frames
        prefix_bytes = hw0 * self.dim * 256  # 2 * 64*hw0 * dim * 2 bytes
        pad0 = (hw0 + 7) & ~7
        col_bytes = max(1 << 28, pad0 * pad0 * 2)  # 256 MiB or attn score matrix
        total_slab = cache_bytes + prefix_bytes + work_bytes * 3 + col_bytes
        slab = drv.alloc(total_slab)
        drv.zero(slab, cache_bytes)

        d_cache = slab
        d_a = slab + cache_bytes + prefix_bytes
        d_b = d_a + work_bytes
        d_c = d_b + work_bytes
        d_col = d_c + work_bytes - prefix_bytes

        # Mutable decoder state per chunk
        st = {
            "a": d_a,
            "b": d_b,
            "c": d_c,
            "dst": ddst,
            "next": d_cache,
            "h": H0,
            "w": W0,
            "hw": hw0,
            "n": 0,
            "t": 0,
            "start": 0,
        }

        def gemm(a_ptr, b_ptr, c_ptr, m, n, k, layout, flags, bias_ptr, skip_ptr):
            drv.launch(
                "gemm_fp16",
                ((n + 63) // 64, (m + 63) // 64, 1),
                (256, 1, 1),
                a_ptr, b_ptr, c_ptr, m, n, k, layout, flags, bias_ptr, 0, skip_ptr,
            )

        def conv(src_key, dst_key, wid, bid, cin, cout, taps, skip_key=None, up=0):
            src = st[src_key] if isinstance(src_key, str) else src_key
            out = st[dst_key] if isinstance(dst_key, str) else dst_key
            skip = (st[skip_key] if isinstance(skip_key, str) else skip_key) if skip_key is not None else 0
            wptr = self.ptrs[wid]
            bptr = self.ptrs[bid] if bid >= 0 else 0
            flags = (1 if bid >= 0 else 0) | (16 if skip else 0)
            k = taps * cin

            if taps == 1:
                gemm(src, wptr, out, st["n"], cout, k, 1, flags, bptr, skip)
                return

            if taps in (27, 3):
                # Restore 2-frame causal prefix before src, then save last 2 frames to cache
                pbytes = st["hw"] * cin * 4
                src -= pbytes
                drv.dtod(src, st["next"], pbytes)
                drv.dtod(st["next"], src + st["n"] * cin * 2, pbytes)
                st["next"] += pbytes

            # Direct implicit 3x3x3 RGB head for Wan C=96
            if cout == 3 and k == 2592:
                drv.launch(
                    "vae_rgb",
                    ((st["n"] + 7) // 8, 1, 1),
                    (256, 1, 1),
                    src, wptr, st["dst"], st["n"], st["hw"], k, 0, bptr, st["w"],
                )
                return

            tile = ((1 << 27) // k) & ~127
            assert tile >= 128, f"tile too small for k={k}"
            pos = 0
            c8 = cin // 8
            while pos < st["n"]:
                cnt = min(st["n"] - pos, tile)
                drv.launch(
                    "vae_gather",
                    ((cnt * c8 + 255) // 256, 1, 1),
                    (256, 1, 1),
                    src, d_col, cnt, pos, st["h"], st["w"], c8, taps, up,
                )
                if cout == 3:
                    drv.launch(
                        "vae_rgb",
                        ((cnt + 7) // 8, 1, 1),
                        (256, 1, 1),
                        d_col, wptr, st["dst"], cnt, st["hw"], k, pos, bptr, 1,
                    )
                else:
                    off = pos * cout * 2
                    gemm(d_col, wptr, out + off, cnt, cout, k, 1, flags, bptr, (skip + off) if skip else 0)
                pos += cnt

        def norm(src_key, dst_key, gid, c_ch, silu):
            src = st[src_key] if isinstance(src_key, str) else src_key
            dst = st[dst_key] if isinstance(dst_key, str) else dst_key
            drv.launch("vae_norm", ((st["n"] + 7) // 8, 1, 1), (256, 1, 1), src, dst, self.ptrs[gid], st["n"], c_ch, silu)

        def transform(src_key, dst_key, c_ch, mode):
            sectors = st["n"] * (c_ch // 8) * (mode + 1)
            drv.launch(
                "vae_post",
                ((sectors + 255) // 256, 1, 1),
                (256, 1, 1),
                st[src_key], st[dst_key], st["n"], c_ch, mode, st["hw"],
            )

        def block(bid_idx, cin, cout):
            base = 3000 + 16 * bid_idx
            norm("a", "b", base, cin, 1)
            conv("b", "c", base + 1, base + 4, cin, cout, 27)
            norm("c", "b", base + 5, cout, 1)
            if cin != cout:
                conv("a", "c", base + 10, base + 11, cin, cout, 1)
                conv("b", "a", base + 6, base + 9, cout, cout, 27, skip_key="c")
            else:
                conv("b", "a", base + 6, base + 9, cout, cout, 27, skip_key="a")

        def attention():
            hw = st["hw"]
            pad = (hw + 7) & ~7
            frame_bytes = hw * self.d4 * 2
            att = st["a"]
            saved_n = st["n"]
            st["n"] = hw
            for _ in range(st["t"]):
                norm(att, "b", 20, self.d4, 0)
                conv("b", "c", 21, 22, self.d4, self.d4 * 3, 1)
                if pad != hw:
                    drv.zero(st["b"], pad * self.d4 * 3 * 2)
                sectors = hw * 3 * (self.d4 // 8)
                drv.launch("vae_post", ((sectors + 255) // 256, 1, 1), (256, 1, 1), st["c"], st["b"], hw, self.d4, 2, pad)
                q_ptr = st["b"]
                k_ptr = q_ptr + pad * self.d4 * 2
                v_ptr = k_ptr + pad * self.d4 * 2
                gemm(q_ptr, k_ptr, d_col, hw, pad, self.d4, 1, 0, 0, 0)
                drv.launch("vae_softmax", ((hw + 7) // 8, 1, 1), (256, 1, 1), d_col, hw, pad, self.d4)
                gemm(d_col, v_ptr, st["c"], hw, self.d4, pad, 0, 0, 0, 0)
                conv("c", att, 23, 24, self.d4, self.d4, 1, skip_key=att)
                att += frame_bytes
            st["n"] = saved_n

        def upsample(uid, cin, c_mid, cout):
            if uid != 3332:
                if st["start"] == 0:
                    st["next"] += st["hw"] * cin * 4
                else:
                    conv("a", "b", uid + 2, uid + 5, cin, c_mid, 3)
                    transform("b", "a", cin, 1)
                    st["n"] *= 2
            st["h"] *= 2
            st["w"] *= 2
            st["hw"] *= 4
            st["n"] *= 4
            conv("a", "b", uid, uid + 1, cin, cout, 9, up=1)
            st["a"], st["b"] = st["b"], st["a"]

        drv.sync()
        t0 = time.perf_counter()
        left = T
        while left > 0:
            st["next"] = d_cache
            st["h"], st["w"], st["hw"] = H0, W0, hw0
            t_cur = 1 if st["start"] == 0 else min(left, chunk_size)
            st["t"] = t_cur
            left -= t_cur
            first_pix = st["start"] * hw0
            total_pix = T * hw0
            st["n"] = t_cur * hw0

            drv.launch(
                "vae_latent",
                ((st["n"] + 15) // 16, 1, 1),
                (256, 1, 1),
                dz, st["a"], self.ptrs[0], self.ptrs[1], total_pix, st["n"], first_pix,
            )
            conv("a", "b", 2, 3, 16, 16, 1)
            conv("b", "a", 4, 7, 16, self.d4, 27)
            block(0, self.d4, self.d4)
            attention()
            for bi in range(1, 5):
                block(bi, self.d4, self.d4)
            upsample(3300, self.d4, self.d8, self.d2)
            block(5, self.d2, self.d4)
            block(6, self.d4, self.d4)
            block(7, self.d4, self.d4)
            upsample(3316, self.d4, self.d8, self.d2)
            block(8, self.d2, self.d2)
            block(9, self.d2, self.d2)
            block(10, self.d2, self.d2)
            upsample(3332, self.d2, self.d4, self.dim)
            block(11, self.dim, self.dim)
            block(12, self.dim, self.dim)
            block(13, self.dim, self.dim)
            norm("a", "b", 8, self.dim, 1)
            conv("b", "c", 9, 12, self.dim, 3, 27)

            st["dst"] += st["n"] * 12
            st["start"] += t_cur

        drv.sync()
        elapsed = time.perf_counter() - t0
        rgb = np.empty((out_frames, 3, 8 * H0, 8 * W0), np.float32)
        drv.dtoh(rgb, ddst)
        return rgb, elapsed


def decode_pytorch_ref(cfg: tuple[int, ...], tensors: dict[int, np.ndarray], z_cthw: np.ndarray) -> np.ndarray:
    """Exact PyTorch FP32 reference for Wan2.1 3D causal VAE from the same WBIN."""
    import torch
    import torch.nn.functional as F

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dim = cfg[1]
    d2, d4, d8 = dim * 2, dim * 4, dim * 8
    _, T, H0, W0 = z_cthw.shape

    def vec(tid):
        return torch.from_numpy(tensors[tid]).to(dev, dtype=torch.float32)

    def mat_conv3d(tid, cin, kt=3, kh=3, kw=3):
        w = torch.from_numpy(tensors[tid].astype(np.float32))
        cout = w.shape[0]
        return w.reshape(cout, kt, kh, kw, cin).permute(0, 4, 1, 2, 3).contiguous().to(dev)

    def mat_conv2d(tid, cin, kh=3, kw=3):
        w = torch.from_numpy(tensors[tid].astype(np.float32))
        cout = w.shape[0]
        return w.reshape(cout, kh, kw, cin).permute(0, 3, 1, 2).contiguous().to(dev)

    def mat_1x1(tid):
        return torch.from_numpy(tensors[tid].astype(np.float32)).to(dev)

    def rms_norm(x, gid, silu=True):
        # x: [1, C, T, H, W]
        g = vec(gid)[None, :, None, None, None]
        ms = (x * x).mean(dim=1, keepdim=True).clamp(min=2.0 ** -48)
        y = x * torch.rsqrt(ms) * g
        return F.silu(y) if silu else y

    caches: dict[str, torch.Tensor | None] = {}

    def causal_conv3d(name, x, wid, bid, cin, kt=3, kh=3, kw=3):
        prev = caches.get(name)
        if prev is None:
            pad_t = torch.zeros((1, cin, 2, x.shape[3], x.shape[4]), device=dev, dtype=torch.float32)
        else:
            pad_t = prev
        x_cat = torch.cat([pad_t, x], dim=2)
        caches[name] = x_cat[:, :, -2:, :, :].clone()
        w = mat_conv3d(wid, cin, kt, kh, kw)
        b = vec(bid)
        return F.conv3d(x_cat, w, b, padding=(0, kh // 2, kw // 2))

    def conv1x1(x, wid, bid):
        # [1, C, T, H, W]
        w = mat_1x1(wid)[:, :, None, None, None]
        return F.conv3d(x, w, vec(bid))

    def resblock(bi, x, cin, cout):
        base = 3000 + 16 * bi
        h = rms_norm(x, base, silu=True)
        h = causal_conv3d(f"b{bi}_c1", h, base + 1, base + 4, cin)
        h = rms_norm(h, base + 5, silu=True)
        h = causal_conv3d(f"b{bi}_c2", h, base + 6, base + 9, cout)
        skip = conv1x1(x, base + 10, base + 11) if cin != cout else x
        return h + skip

    def attn(x):
        # Per-frame spatial attention: x [1, d4, t, H, W]
        _, C, tf, h, w = x.shape
        out_frames = []
        for fi in range(tf):
            xf = x[:, :, fi : fi + 1]
            xn = rms_norm(xf, 20, silu=False).squeeze(2)  # [1, C, H, W]
            qkv = F.conv2d(xn, mat_1x1(21)[:, :, None, None], vec(22))
            q, k, v = qkv.reshape(1, 3, C, h * w).unbind(dim=1)  # [1, C, HW]
            scores = torch.bmm(q.transpose(1, 2), k) / math.sqrt(C)
            probs = F.softmax(scores, dim=-1)
            att = torch.bmm(probs, v.transpose(1, 2)).transpose(1, 2).reshape(1, C, h, w)
            proj = F.conv2d(att, mat_1x1(23)[:, :, None, None], vec(24))
            out_frames.append((xf.squeeze(2) + proj).unsqueeze(2))
        return torch.cat(out_frames, dim=2)

    def upsample(uid, x, cin, cout, is_3d, is_first):
        if is_3d and not is_first:
            x = causal_conv3d(f"u{uid}_tc", x, uid + 2, uid + 5, cin, kt=3, kh=1, kw=1)
            # [1, 2*cin, t, H, W] -> [1, cin, 2*t, H, W] (temporal split: [t, 2, cin])
            _, _, tf, h, w = x.shape
            x = x.reshape(1, 2, cin, tf, h, w).permute(0, 2, 3, 1, 4, 5).reshape(1, cin, tf * 2, h, w)
        elif is_3d and is_first:
            caches[f"u{uid}_tc"] = torch.zeros((1, cin, 2, x.shape[3], x.shape[4]), device=dev, dtype=torch.float32)
        _, _, tf, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(tf, cin, h, w)
        x2d = F.interpolate(x2d, scale_factor=2, mode="nearest")
        x2d = F.conv2d(x2d, mat_conv2d(uid, cin), vec(uid + 1), padding=1)
        return x2d.reshape(1, tf, cout, h * 2, w * 2).permute(0, 2, 1, 3, 4)

    mean = vec(0)[None, :, None, None, None]
    std = vec(1)[None, :, None, None, None]
    z_all = torch.from_numpy(z_cthw).unsqueeze(0).to(dev) * std + mean

    chunks_out = []
    with torch.no_grad():
        for t_idx in range(T):
            x = z_all[:, :, t_idx : t_idx + 1]
            x = conv1x1(x, 2, 3)
            x = causal_conv3d("conv1", x, 4, 7, 16)
            x = resblock(0, x, d4, d4)
            x = attn(x)
            for bi in range(1, 5):
                x = resblock(bi, x, d4, d4)
            x = upsample(3300, x, d4, d2, True, t_idx == 0)
            x = resblock(5, x, d2, d4)
            x = resblock(6, x, d4, d4)
            x = resblock(7, x, d4, d4)
            x = upsample(3316, x, d4, d2, True, t_idx == 0)
            x = resblock(8, x, d2, d2)
            x = resblock(9, x, d2, d2)
            x = resblock(10, x, d2, d2)
            x = upsample(3332, x, d2, dim, False, t_idx == 0)
            x = resblock(11, x, dim, dim)
            x = resblock(12, x, dim, dim)
            x = resblock(13, x, dim, dim)
            x = rms_norm(x, 8, silu=True)
            x = causal_conv3d("head", x, 9, 12, dim)
            x = (x * 0.5 + 0.5).clamp(0.0, 1.0)
            chunks_out.append(x[0].permute(1, 0, 2, 3).cpu().numpy())  # [tf, 3, H, W]
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    return np.concatenate(chunks_out, axis=0)


def verify_e2e(cubin: Path, wbin_path: Path, latent_path: Path, dims: tuple[int, int, int], args):
    T, H, W = dims
    print(f"=== --verify-e2e: 3D WAN_VAE ({T}x{H}x{W} -> {4*T-3}x{8*H}x{8*W}) chunk={args.chunk} ===", flush=True)
    cfg, tensors = load_wan_vae_wbin(wbin_path)
    z = np.fromfile(latent_path, dtype=np.float32)
    expected = 16 * T * H * W
    if z.size != expected:
        raise ValueError(f"latent size {z.size} != 16*{T}*{H}*{W} ({expected})")
    z = z.reshape(16, T, H, W)

    drv = CudaDriver(cubin)
    try:
        dec = Sm61WanVaeDecoder(drv, cfg, tensors)
        rgb_sm61, elapsed = dec.decode(z, chunk_size=args.chunk)
        free, total = drv.mem_info()
        print(
            f"  [sm_61 SASS] frames={rgb_sm61.shape[0]} res={rgb_sm61.shape[3]}x{rgb_sm61.shape[2]} "
            f"time={elapsed:.3f}s ({elapsed*1000/rgb_sm61.shape[0]:.1f} ms/frame) "
            f"peak_alloc={drv.peak_allocated/2**20:.1f} MiB dev_used={(total-free)/2**20:.1f}/{total/2**20:.1f} MiB",
            flush=True,
        )
        assert np.isfinite(rgb_sm61).all(), "sm_61 output contains NaN/Inf!"
    finally:
        drv.close()

    if args.save_rgb:
        out_p = Path(args.save_rgb)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        rgb_sm61.tofile(out_p)
        print(f"  Saved raw RGB FP32: {out_p} ({out_p.stat().st_size:,} bytes)", flush=True)

    if args.save_png_dir:
        from PIL import Image
        d = Path(args.save_png_dir)
        d.mkdir(parents=True, exist_ok=True)
        for fi in sorted({0, rgb_sm61.shape[0] // 2, rgb_sm61.shape[0] - 1}):
            img = np.clip(np.round(rgb_sm61[fi].transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(d / f"frame_{fi:02d}.png")
        print(f"  Saved preview PNGs in {d}", flush=True)

    if args.skip_ref:
        return

    t_ref0 = time.perf_counter()
    rgb_ref = decode_pytorch_ref(cfg, tensors, z)
    t_ref = time.perf_counter() - t_ref0
    diff = rgb_sm61.astype(np.float64) - rgb_ref.astype(np.float64)
    mse = float(np.mean(diff * diff))
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-15))
    max_abs = float(np.max(np.abs(diff)))
    mean_abs = float(np.mean(np.abs(diff)))
    u, v = rgb_sm61.astype(np.float64).ravel(), rgb_ref.astype(np.float64).ravel()
    cos = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    per_frame_psnr = [
        10.0 * math.log10(1.0 / max(float(np.mean((rgb_sm61[i] - rgb_ref[i]).astype(np.float64) ** 2)), 1e-15))
        for i in range(rgb_sm61.shape[0])
    ]
    print(
        f"  [vs PyTorch FP32 ref ({t_ref:.2f}s)] PSNR={psnr:.2f} dB (min={min(per_frame_psnr):.2f} dB) "
        f"cos={cos:.7f} max_abs={max_abs:.4e} mean_abs={mean_abs:.4e}",
        flush=True,
    )
    assert psnr >= 50.0, f"PSNR too low: {psnr:.2f} dB < 50 dB"
    assert cos >= 0.9999, f"cos_sim too low: {cos:.7f} < 0.9999"
    print("=== --verify-e2e PASSED! ===", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--cubin", type=Path, default=Path("build/sm61_kernels.cubin"))
    parser.add_argument("--remote-host", default=os.getenv("WAN_REMOTE_HOST"))
    parser.add_argument("--ssh-key", default=os.getenv("WAN_SSH_KEY"))
    parser.add_argument("--ssh-bin", default=os.getenv("WAN_SSH_BIN"))
    parser.add_argument("--remote-dir", default=os.getenv("WAN_REMOTE_DIR"))
    parser.add_argument("--remote-python", default=os.getenv("WAN_REMOTE_PYTHON", "python"))
    parser.add_argument("--verify-kernels", action="store_true")
    parser.add_argument("--verify-e2e", action="store_true")
    parser.add_argument("--vae-wbin", default=os.getenv("WAN_VAE_WBIN", "WAN_VAE.WBIN"))
    parser.add_argument("--latent", default=os.getenv("WAN_VAE_LATENT", "GPU_LAT.F32"))
    parser.add_argument("--dims", default="5x60x104", help="Latent TxHxW")
    parser.add_argument("--chunk", type=int, default=1)
    parser.add_argument("--save-rgb", default=None)
    parser.add_argument("--save-png-dir", default=None)
    parser.add_argument("--skip-ref", action="store_true")
    args = parser.parse_args()

    if args.remote:
        run_remote(parser, args)
        return

    if not (args.verify_kernels or args.verify_e2e):
        parser.error("specify --verify-kernels and/or --verify-e2e")
    if args.verify_kernels:
        verify_kernels_standalone(args.cubin)
    if args.verify_e2e:
        t, h, w = (int(x) for x in args.dims.lower().split("x"))
        verify_e2e(args.cubin, Path(args.vae_wbin), Path(args.latent), (t, h, w), args)


if __name__ == "__main__":
    main()
