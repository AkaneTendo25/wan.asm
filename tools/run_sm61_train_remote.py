"""End-to-end 30-layer W8A32 QLoRA training on Pascal (sm_61) CUBIN kernels.

Pure CUDA driver (nvcuda.dll) + NumPy training loop using only hand-assembled
sm_61 SASS kernels (zero atomics, zero PyTorch inside the training loop).
Optionally cross-checks block-0 (nonzero B) and full 30-layer step 1 & step 2
gradients/loss/updates against PyTorch exact FP32 W8A32 autograd, and exports
a ComfyUI-compatible 900-key .safetensors LoRA verified by verify_lora_comfy.py.
"""

from __future__ import annotations

import argparse
import ctypes as c
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import time
import zlib

import numpy as np

LORA_MODULES = (
    ("self_attn.q", 1, 1536, 1536),
    ("self_attn.k", 3, 1536, 1536),
    ("self_attn.v", 5, 1536, 1536),
    ("self_attn.o", 7, 1536, 1536),
    ("cross_attn.q", 13, 1536, 1536),
    ("cross_attn.k", 15, 1536, 1536),
    ("cross_attn.v", 17, 1536, 1536),
    ("cross_attn.o", 19, 1536, 1536),
    ("ffn.0", 23, 1536, 8960),
    ("ffn.2", 25, 8960, 1536),
)

WANDAT_HEADER = struct.Struct("<8s7I28x")


def fbits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def run_remote(parser, args):
    if __package__:
        from .remote_ssh import run_cuda
    else:
        from remote_ssh import run_cuda

    verify_script = Path(__file__).with_name("verify_lora_comfy.py")
    files = [__file__, str(args.cubin)]
    if verify_script.is_file():
        files.append(str(verify_script))

    cmd = [args.remote_python, Path(__file__).name, "--cubin", args.cubin.name]
    if args.wbin_name:
        cmd += ["--wbin-name", args.wbin_name]
    if args.data_name:
        cmd += ["--data-name", args.data_name]
    if args.bench_gemm:
        cmd += ["--bench-gemm", str(args.bench_gemm)]
    if args.verify_kernels:
        cmd.append("--verify-kernels")
    if args.verify_block0:
        cmd.append("--verify-block0")
    if args.verify_30layer:
        cmd.append("--verify-30layer")
    if args.steps:
        cmd += ["--steps", str(args.steps)]
    if args.rank != 16:
        cmd += ["--rank", str(args.rank)]
    if args.alpha != 16.0:
        cmd += ["--alpha", str(args.alpha)]
    if args.lr != 2e-4:
        cmd += ["--lr", str(args.lr)]
    if args.wd != 0.01:
        cmd += ["--wd", str(args.wd)]
    if args.clip != 1.0:
        cmd += ["--clip", str(args.clip)]
    if args.shift != 3.0:
        cmd += ["--shift", str(args.shift)]
    if args.fixed_t is not None:
        cmd += ["--fixed-t", str(args.fixed_t)]
    if args.save:
        cmd += ["--save", args.save]
    if args.seed != 1337:
        cmd += ["--seed", str(args.seed)]
    if args.uefi_rng:
        cmd.append("--uefi-rng")
    if args.preview_every:
        cmd += ["--preview-every", str(args.preview_every), "--preview-seed", str(args.preview_seed)]
    if args.preview_out:
        cmd += ["--preview-out", "PREVIEW.F32"]
    run_cuda(parser, args, files, cmd)
    if args.preview_out:
        args.preview_out.parent.mkdir(parents=True, exist_ok=True)
        directory = args.remote_dir.replace("\\", "/").rstrip("/")
        subprocess.run([args.scp, "-S", args.ssh_bin, *args.options,
                        f"{args.remote_host}:{directory}/PREVIEW.F32", str(args.preview_out)],
                       check=True, timeout=60)


class CudaDriver:
    """Minimal standalone CUDA Driver API wrapper (nvcuda.dll, zero PyTorch)."""

    def __init__(self, cubin_path: Path):
        cubin_bytes = cubin_path.read_bytes()
        self.cuda = c.WinDLL("nvcuda.dll", winmode=0x800)
        self.ctx = c.c_void_p()
        self.mod = c.c_void_p()
        self.funcs: dict[str, c.c_void_p] = {}
        self.allocs: list[int] = []
        self.allocated = 0
        self.check(self.cuda.cuInit(0))
        self.check(self.cuda.cuDevicePrimaryCtxRetain(c.byref(self.ctx), 0))
        try:
            self.check(self.cuda.cuCtxSetCurrent(self.ctx))
            self.check(self.cuda.cuModuleLoadData(c.byref(self.mod), cubin_bytes))
        except Exception:
            self.close()
            raise

    @staticmethod
    def check(rc: int):
        if rc:
            raise RuntimeError(f"CUDA driver error {rc}")

    def alloc(self, nbytes: int) -> int:
        p = c.c_uint64()
        self.check(self.cuda.cuMemAlloc_v2(c.byref(p), c.c_size_t(max(4, nbytes))))
        self.allocs.append(p.value)
        self.allocated += nbytes
        return p.value

    def upload(self, arr: np.ndarray) -> int:
        arr = np.ascontiguousarray(arr)
        p = self.alloc(arr.nbytes)
        self.htod(p, arr)
        return p

    def htod(self, ptr: int, arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        self.check(self.cuda.cuMemcpyHtoD_v2(c.c_uint64(ptr), c.c_void_p(arr.ctypes.data), c.c_size_t(arr.nbytes)))

    def dtoh(self, arr: np.ndarray, ptr: int):
        assert arr.flags["C_CONTIGUOUS"]
        self.check(self.cuda.cuMemcpyDtoH_v2(c.c_void_p(arr.ctypes.data), c.c_uint64(ptr), c.c_size_t(arr.nbytes)))

    def zero(self, ptr: int, nbytes: int):
        self.check(self.cuda.cuMemsetD8_v2(c.c_uint64(ptr), c.c_ubyte(0), c.c_size_t(nbytes)))

    def sync(self):
        self.check(self.cuda.cuCtxSynchronize())

    def mem_info(self) -> tuple[int, int]:
        free, total = c.c_size_t(), c.c_size_t()
        self.check(self.cuda.cuMemGetInfo_v2(c.byref(free), c.byref(total)))
        return free.value, total.value

    def launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], *args):
        if name not in self.funcs:
            fn = self.funcs[name] = c.c_void_p()
            self.check(self.cuda.cuModuleGetFunction(c.byref(fn), self.mod, (name + "_sm61").encode()))
        vals = [c.c_uint64(int(v)) for v in args]
        params = (c.c_void_p * len(args))(*(c.addressof(v) for v in vals))
        self.check(self.cuda.cuLaunchKernel(self.funcs[name], *grid, *block, 0, None, params, None))

    def close(self):
        for p in reversed(self.allocs):
            self.cuda.cuMemFree_v2(c.c_uint64(p))
        self.allocs.clear()
        if self.mod.value:
            self.cuda.cuModuleUnload(self.mod)
            self.mod = c.c_void_p()
        self.cuda.cuDevicePrimaryCtxRelease_v2(0)


def load_wbin_host(wbin_path: Path):
    """Parse WANASM01 WBIN into row-major host numpy arrays (int8+scales or fp32)."""
    weights, scales, dims = {}, {}, {}
    with wbin_path.open("rb") as f:
        header = struct.unpack("<8s15I", f.read(68))
        if header != (b"WANASM01", 1, 1, 1536, 8960, 12, 30, 16, 16, 256, 4096, 512, 1, 2, 2, 825):
            raise ValueError(f"unexpected WBIN header: {header}")
        f.seek(128)
        table = [struct.unpack("<IIQQI4I20x", f.read(64)) for _ in range(header[-1])]
        for idx, kind, offset, size, rank, n, k, _, _ in table:
            f.seek(offset)
            data = f.read(size)
            if kind == 3:
                q = np.frombuffer(data, "i1", n * k).reshape(n // 16, k // 4, 16, 4)
                weights[idx] = np.ascontiguousarray(q.transpose(0, 2, 1, 3).reshape(n, k))
                scales[idx] = np.ascontiguousarray(np.frombuffer(data, "<f4", n, n * k))
            elif kind == 2:
                a = np.frombuffer(data, "<f2").reshape(n // 16, k, 16)
                weights[idx] = np.ascontiguousarray(a.transpose(0, 2, 1).reshape(n, k).astype("f4"))
            elif kind == 0:
                a = np.frombuffer(data, "<f4").copy()
                if rank == 2:
                    a = a.reshape(n, k)
                weights[idx] = a
            else:
                raise ValueError(f"unsupported WBIN kind {kind} at idx {idx}")
            dims[idx] = (n, k)
    return weights, scales, dims


def load_wandat(data_path: Path):
    raw = data_path.read_bytes()
    magic, ver, count, f_lat, h_lat, w_lat, text_len, text_dim = WANDAT_HEADER.unpack_from(raw, 0)
    if magic != b"WANDAT01" or ver != 1 or count < 1:
        raise ValueError(f"invalid WANDAT01 header: {magic!r} ver={ver} count={count}")
    lat_elems = 16 * f_lat * h_lat * w_lat
    txt_elems = text_len * text_dim
    stride = (lat_elems + txt_elems) * 2
    assert len(raw) == WANDAT_HEADER.size + count * stride
    samples = []
    for i in range(count):
        base = WANDAT_HEADER.size + i * stride
        x0 = np.frombuffer(raw, "<f2", lat_elems, base).copy()
        txt = np.frombuffer(raw, "<f2", txt_elems, base + lat_elems * 2).copy()
        samples.append((x0, txt))
    return (f_lat, h_lat, w_lat, text_len, text_dim), samples


def build_lora_layout(layers: int, rank: int):
    entries = []
    off = 0
    for layer in range(layers):
        for mod_name, wbin_off, in_dim, out_dim in LORA_MODULES:
            a_elems = rank * in_dim
            b_elems = out_dim * rank
            entries.append((layer, mod_name, 1000 + layer * 64 + wbin_off, in_dim, out_dim, off, off + a_elems))
            off += a_elems + b_elems
    return entries, off


class UefiXorshift64Star:
    """Exact match for gt_uniform / gt_normal_pair in asm/uefi/gp104_train.inc."""

    def __init__(self, seed: int):
        self.state = (int(seed) & 0xFFFFFFFFFFFFFFFF) or 1337

    def uniform(self, n: int) -> np.ndarray:
        s = self.state
        out = np.empty(n, dtype=np.float64)
        mask = 0xFFFFFFFFFFFFFFFF
        mult = 2685821657736338717
        scale = 2.0 ** -32
        for i in range(n):
            s ^= (s >> 12)
            s ^= (s << 25) & mask
            s ^= (s >> 27)
            u = (((s * mult) & mask) >> 32) + 1
            out[i] = u * scale
        self.state = s
        return out

    def normal(self, n: int) -> np.ndarray:
        pairs = (n + 1) // 2
        u = self.uniform(pairs * 2).reshape(pairs, 2)
        r = np.sqrt(-2.0 * np.log(u[:, 0]))
        th = 2.0 * math.pi * u[:, 1]
        out = np.empty((pairs, 2), dtype=np.float32)
        out[:, 0] = (np.cos(th) * r).astype(np.float32)
        out[:, 1] = (np.sin(th) * r).astype(np.float32)
        return out.reshape(-1)[:n]


def init_lora_params(
    entries, total_elems: int, rank: int, seed: int, nonzero_b: bool = False, uefi_rng: bool = False
) -> np.ndarray:
    master = np.zeros(total_elems, dtype=np.float32)
    if uefi_rng:
        ur = UefiXorshift64Star(seed)
        for _, _, _, in_dim, out_dim, a_off, b_off in entries:
            lim = 1.0 / math.sqrt(in_dim)
            u = ur.uniform(rank * in_dim)
            master[a_off : a_off + rank * in_dim] = ((2.0 * u - 1.0) * lim).astype(np.float32)
        return master
    rng = np.random.default_rng(seed)
    for _, _, _, in_dim, out_dim, a_off, b_off in entries:
        lim = 1.0 / math.sqrt(in_dim)
        master[a_off : a_off + rank * in_dim] = rng.uniform(-lim, lim, size=rank * in_dim).astype(np.float32)
        if nonzero_b:
            master[b_off : b_off + out_dim * rank] = rng.normal(0.0, 0.02, size=out_dim * rank).astype(np.float32)
    return master


def export_safetensors(path: Path, master_f32: np.ndarray, entries, rank: int, alpha: float):
    """Write ComfyUI-compatible .safetensors matching safetensors_out.asm & verify_lora_comfy.py."""
    header = {}
    half_chunks = []
    alphas = []
    byte_off = 0
    for layer, mod_name, _, in_dim, out_dim, a_off, b_off in entries:
        prefix = f"diffusion_model.blocks.{layer}.{mod_name}"
        a_f16 = master_f32[a_off : a_off + rank * in_dim].astype("<f2")
        b_f16 = master_f32[b_off : b_off + out_dim * rank].astype("<f2")
        header[prefix + ".lora_A.weight"] = {
            "dtype": "F16",
            "shape": [rank, in_dim],
            "data_offsets": [byte_off, byte_off + a_f16.nbytes],
        }
        byte_off += a_f16.nbytes
        half_chunks.append(a_f16.tobytes())
        header[prefix + ".lora_B.weight"] = {
            "dtype": "F16",
            "shape": [out_dim, rank],
            "data_offsets": [byte_off, byte_off + b_f16.nbytes],
        }
        byte_off += b_f16.nbytes
        half_chunks.append(b_f16.tobytes())
        alphas.append(prefix + ".alpha")
    for key in alphas:
        header[key] = {"dtype": "F32", "shape": [], "data_offsets": [byte_off, byte_off + 4]}
        byte_off += 4
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 16
    header_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in half_chunks:
            f.write(chunk)
        f.write(struct.pack(f"<{len(alphas)}f", *([float(alpha)] * len(alphas))))


class Sm61Trainer:
    """Pure sm_61 SASS 30-layer W8A32 QLoRA trainer."""

    def __init__(
        self,
        drv: CudaDriver,
        w_host,
        s_host,
        dims,
        shape_info,
        layers: int = 30,
        rank: int = 16,
        alpha: float = 16.0,
        lr: float = 2e-4,
        wd: float = 0.01,
        clip: float = 1.0,
        seed: int = 1337,
        nonzero_b: bool = False,
        uefi_rng: bool = False,
    ):
        self.drv = drv
        self.dims = dims
        self.layers = layers
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.lr = lr
        self.wd = wd
        self.clip = clip
        self.b1 = 0.9
        self.b2 = 0.999
        self.eps = 1e-8
        self.step_idx = 0

        f_lat, h_lat, w_lat, text_len, text_dim = shape_info
        self.f_lat, self.h_lat, self.w_lat = f_lat, h_lat, w_lat
        self.text_len, self.text_dim = text_len, text_dim
        self.d = 1536
        self.h = 8960
        self.seq = f_lat * (h_lat // 2) * (w_lat // 2)
        self.latent_count = 16 * f_lat * h_lat * w_lat
        assert self.seq * 64 == self.latent_count

        # Upload frozen WBIN weights (only needed layers + global projections)
        self.w = {}
        self.sw = {}
        for idx, arr in w_host.items():
            if idx >= 1000 and (idx - 1000) // 64 >= layers:
                continue
            self.w[idx] = drv.upload(arr)
            if idx in s_host:
                self.sw[idx] = drv.upload(s_host[idx])

        # Precompute patchify/unpatchify tables, 3D RoPE, sinusoidal freqs, ones/zeros
        index = np.arange(self.latent_count, dtype="i4").reshape(16, f_lat, h_lat // 2, 2, w_lat // 2, 2) * 4
        self.gather = drv.upload(index.transpose(1, 2, 4, 0, 3, 5))
        self.scatter = drv.upload(index.transpose(1, 2, 4, 3, 5, 0))
        coord = np.indices((f_lat, h_lat // 2, w_lat // 2)).reshape(3, -1)
        theta = np.concatenate(
            [axis[:, None] * 10000.0 ** (-np.arange(w) / w) for axis, w in zip(coord, (22, 21, 21))],
            axis=1,
        )
        self.trig = drv.upload(np.stack([np.cos(theta), np.sin(theta)], -1).astype("f4"))
        self.freq = drv.upload((10000.0 ** (-np.arange(128) / 128)).astype("f4"))
        self.ones = drv.upload(np.ones(6 * self.d, "f4"))
        self.zeros = drv.upload(np.zeros(self.d, "f4"))

        # LoRA layout & parameter buffers
        self.entries, self.n_params = build_lora_layout(layers, rank)
        self.entry_map = {(e[0], e[1]): e for e in self.entries}
        master_init = init_lora_params(self.entries, self.n_params, rank, seed, nonzero_b=nonzero_b, uefi_rng=uefi_rng)
        self.master = drv.upload(master_init)
        self.grad = drv.alloc(self.n_params * 4)
        self.m_buf = drv.alloc(self.n_params * 4)
        self.v_buf = drv.alloc(self.n_params * 4)
        drv.zero(self.m_buf, self.n_params * 4)
        drv.zero(self.v_buf, self.n_params * 4)

        # Training arena buffers
        seq_d = self.seq * self.d
        ctx_d = self.text_len * self.d
        seq_h = self.seq * self.h
        if self.text_len < 1 or self.text_dim != self.dims[2][1]:
            raise ValueError(
                f"WANDAT01 text shape ({self.text_len}, {self.text_dim}) incompatible with WBIN text_in={self.dims[2][1]}"
            )
        self.ckpt = drv.alloc(layers * seq_d * 2)  # FP16 block input checkpoints
        self.x0_f16 = drv.alloc(self.latent_count * 2)
        self.x0 = drv.alloc(self.latent_count * 4)
        self.eps_buf = drv.alloc(self.latent_count * 4)
        self.xt = drv.alloc(self.latent_count * 4)
        self.patches = drv.alloc(self.latent_count * 4)
        self.vel = drv.alloc(self.latent_count * 4)
        self.d_vel = drv.alloc(self.latent_count * 4)
        self.txt_f16 = drv.alloc(self.text_len * self.text_dim * 2)
        self.txt_f32 = drv.alloc(self.text_len * self.text_dim * 4)
        self.txt_tmp = drv.alloc(ctx_d * 4)
        self.ctx = drv.alloc(ctx_d * 4)

        self.embed = drv.alloc(self.d * 4)
        self.t_tmp = drv.alloc(self.d * 4)
        self.proj = drv.alloc(6 * self.d * 4)
        self.mod = drv.alloc(6 * self.d * 4)
        self.head_mod = drv.alloc(2 * self.d * 4)

        # Intra-block forward activations (FP32)
        self.x = drv.alloc(seq_d * 4)
        self.normed0 = drv.alloc(seq_d * 4)
        self.q_raw = drv.alloc(seq_d * 4)
        self.k_raw = drv.alloc(seq_d * 4)
        self.q = drv.alloc(seq_d * 4)
        self.k = drv.alloc(seq_d * 4)
        self.v = drv.alloc(seq_d * 4)
        self.attn_o = drv.alloc(seq_d * 4)
        self.mid0 = drv.alloc(seq_d * 4)
        self.normed1 = drv.alloc(seq_d * 4)
        self.cq_raw = drv.alloc(seq_d * 4)
        self.cq = drv.alloc(seq_d * 4)
        self.ck_raw = drv.alloc(ctx_d * 4)
        self.ck = drv.alloc(ctx_d * 4)
        self.cv = drv.alloc(ctx_d * 4)
        self.c_o = drv.alloc(seq_d * 4)
        self.mid1 = drv.alloc(seq_d * 4)
        self.normed2 = drv.alloc(seq_d * 4)
        self.ffn_pre = drv.alloc(seq_h * 4)
        self.ffn_act = drv.alloc(seq_h * 4)

        # Backward buffers
        self.d_x = drv.alloc(seq_d * 4)
        self.d_tmp = drv.alloc(seq_d * 4)
        self.d_normed = drv.alloc(seq_d * 4)
        self.d_q = drv.alloc(seq_d * 4)
        self.d_k = drv.alloc(max(seq_d, ctx_d) * 4)
        self.d_v = drv.alloc(max(seq_d, ctx_d) * 4)
        self.d_o = drv.alloc(seq_d * 4)
        self.d_ffn = drv.alloc(seq_h * 4)
        self.lse0 = drv.alloc(self.seq * 12 * 4)
        self.lse1 = drv.alloc(self.seq * 12 * 4)
        self.delta = drv.alloc(self.seq * 12 * 4)
        self.low = drv.alloc(max(self.seq, self.text_len) * rank * 4)
        self.low_g = drv.alloc(max(self.seq, self.text_len) * rank * 4)

        self.loss_blocks = (self.latent_count + 255) // 256
        self.partials = drv.alloc(max(256, self.loss_blocks) * 4)
        self.scalar_out = drv.alloc(8)  # [loss, grad_norm]

    def _run1d(self, name, n, *args):
        self.drv.launch(name, ((n + 255) // 256, 1, 1), (256, 1, 1), *args)

    def _frozen_linear(self, src, dst, w_idx, m):
        n, k = self.dims[w_idx]
        if w_idx in self.sw:
            self.drv.launch(
                "gemm_w8a32_fwd",
                (n // 64, (m + 63) // 64, 1),
                (256, 1, 1),
                src, self.w[w_idx], self.sw[w_idx], self.w[w_idx + 1], dst, m, n, k,
            )
        else:
            self.drv.launch("linear", (n, m, 1), (32, 1, 1), src, self.w[w_idx], self.w[w_idx + 1], dst, k, n)

    def _lora_fwd(self, src, dst, layer, mod_name, m):
        _, _, w_idx, in_dim, out_dim, a_off, b_off = self.entry_map[(layer, mod_name)]
        self.drv.launch(
            "gemm_w8a32_fwd",
            (out_dim // 64, (m + 63) // 64, 1),
            (256, 1, 1),
            src, self.w[w_idx], self.sw[w_idx], self.w[w_idx + 1], dst, m, out_dim, in_dim,
        )
        a_ptr = self.master + a_off * 4
        b_ptr = self.master + b_off * 4
        r = self.rank
        self.drv.launch(
            "gemm_fp32_nt",
            ((r + 15) // 16, (m + 15) // 16, 1),
            (256, 1, 1),
            src, a_ptr, self.low, m, r, in_dim, fbits(1.0), fbits(0.0),
        )
        self.drv.launch(
            "gemm_fp32_nt",
            ((out_dim + 15) // 16, (m + 15) // 16, 1),
            (256, 1, 1),
            self.low, b_ptr, dst, m, out_dim, r, fbits(self.scale), fbits(1.0),
        )

    def _lora_bwd(self, src, dy, dx, layer, mod_name, m, accum_dx=0):
        _, _, w_idx, in_dim, out_dim, a_off, b_off = self.entry_map[(layer, mod_name)]
        a_ptr = self.master + a_off * 4
        b_ptr = self.master + b_off * 4
        da_ptr = self.grad + a_off * 4
        db_ptr = self.grad + b_off * 4
        r = self.rank
        # low = src @ A^T  [m, r]
        self.drv.launch(
            "gemm_fp32_nt",
            ((r + 15) // 16, (m + 15) // 16, 1),
            (256, 1, 1),
            src, a_ptr, self.low, m, r, in_dim, fbits(1.0), fbits(0.0),
        )
        # dB = scale * dY^T @ low  [out_dim, r]
        self.drv.launch(
            "gemm_fp32_tn",
            ((r + 15) // 16, (out_dim + 15) // 16, 1),
            (256, 1, 1),
            dy, self.low, db_ptr, out_dim, r, m, fbits(self.scale), fbits(0.0),
        )
        # low_g = scale * dY @ B  [m, r]
        self.drv.launch(
            "gemm_fp32_nn",
            ((r + 15) // 16, (m + 15) // 16, 1),
            (256, 1, 1),
            dy, b_ptr, self.low_g, m, r, out_dim, fbits(self.scale), fbits(0.0),
        )
        # dA = low_g^T @ src  [r, in_dim]
        self.drv.launch(
            "gemm_fp32_tn",
            ((in_dim + 15) // 16, (r + 15) // 16, 1),
            (256, 1, 1),
            self.low_g, src, da_ptr, r, in_dim, m, fbits(1.0), fbits(0.0),
        )
        if dx:
            self.drv.launch(
                "gemm_w8_bwd",
                (in_dim // 64, (m + 63) // 64, 1),
                (256, 1, 1),
                dy, self.w[w_idx], self.sw[w_idx], dx, m, out_dim, in_dim, accum_dx,
            )
            self.drv.launch(
                "gemm_fp32_nn",
                ((in_dim + 15) // 16, (m + 15) // 16, 1),
                (256, 1, 1),
                self.low_g, a_ptr, dx, m, in_dim, r, fbits(1.0), fbits(1.0),
            )

    def encode_context(self, txt_f16_host: np.ndarray):
        self.drv.htod(self.txt_f16, txt_f16_host)
        self._run1d("f16_to_f32", self.text_len * self.text_dim, self.txt_f16, self.txt_f32, self.text_len * self.text_dim)
        self._frozen_linear(self.txt_f32, self.txt_tmp, 2, self.text_len)
        self.drv.launch("silu_mul", (self.d // 256, self.text_len, 1), (256, 1, 1), self.txt_tmp, self.txt_tmp, 1)
        self._frozen_linear(self.txt_tmp, self.ctx, 4, self.text_len)

    def block_forward(self, layer: int, x_in_ptr: int, x_out_ptr: int):
        base = 1000 + layer * 64
        d = self.d
        seq = self.seq
        # mod = proj + W[base]
        self.drv.launch("gate_add", (6 * d // 256, 1, 1), (256, 1, 1), self.proj, self.w[base], self.ones, self.mod)
        # Self-attention
        self.drv.launch("rmsnorm_mod", (seq, 1, 1), (256, 1, 1), x_in_ptr, self.normed0, self.mod + d * 4, self.mod, 0, 1)
        self._lora_fwd(self.normed0, self.q_raw, layer, "self_attn.q", seq)
        self._lora_fwd(self.normed0, self.k_raw, layer, "self_attn.k", seq)
        self._lora_fwd(self.normed0, self.v, layer, "self_attn.v", seq)
        self.drv.launch("rmsnorm_mod", (seq, 1, 1), (256, 1, 1), self.q_raw, self.q, self.w[base + 9], self.zeros, 1, 0)
        self.drv.launch("rmsnorm_mod", (seq, 1, 1), (256, 1, 1), self.k_raw, self.k, self.w[base + 10], self.zeros, 1, 0)
        self.drv.launch("rope_3d", (12, seq, 1), (64, 1, 1), self.q, self.q, self.trig)
        self.drv.launch("rope_3d", (12, seq, 1), (64, 1, 1), self.k, self.k, self.trig)
        self.drv.launch(
            "flash_attn_fwd_lse",
            ((seq + 3) // 4, 12, 1),
            (32, 4, 1),
            self.q, self.k, self.v, self.attn_o, self.lse0, seq, seq, 12,
        )
        self._lora_fwd(self.attn_o, self.d_tmp, layer, "self_attn.o", seq)
        self.drv.launch("gate_add", (d // 256, seq, 1), (256, 1, 1), self.d_tmp, x_in_ptr, self.mod + 2 * d * 4, self.mid0)
        # Cross-attention
        self.drv.launch("rmsnorm_mod", (seq, 1, 1), (256, 1, 1), self.mid0, self.normed1, self.w[base + 11], self.w[base + 12], 0, 0)
        self._lora_fwd(self.normed1, self.cq_raw, layer, "cross_attn.q", seq)
        self._lora_fwd(self.ctx, self.ck_raw, layer, "cross_attn.k", self.text_len)
        self._lora_fwd(self.ctx, self.cv, layer, "cross_attn.v", self.text_len)
        self.drv.launch("rmsnorm_mod", (seq, 1, 1), (256, 1, 1), self.cq_raw, self.cq, self.w[base + 21], self.zeros, 1, 0)
        self.drv.launch("rmsnorm_mod", (self.text_len, 1, 1), (256, 1, 1), self.ck_raw, self.ck, self.w[base + 22], self.zeros, 1, 0)
        self.drv.launch(
            "flash_attn_fwd_lse",
            ((seq + 3) // 4, 12, 1),
            (32, 4, 1),
            self.cq, self.ck, self.cv, self.c_o, self.lse1, seq, self.text_len, 12,
        )
        self._lora_fwd(self.c_o, self.d_tmp, layer, "cross_attn.o", seq)
        self.drv.launch("gate_add", (d // 256, seq, 1), (256, 1, 1), self.d_tmp, self.mid0, self.ones, self.mid1)
        # FFN
        self.drv.launch("rmsnorm_mod", (seq, 1, 1), (256, 1, 1), self.mid1, self.normed2, self.mod + 4 * d * 4, self.mod + 3 * d * 4, 0, 1)
        self._lora_fwd(self.normed2, self.ffn_pre, layer, "ffn.0", seq)
        self.drv.launch("silu_mul", (self.h // 256, seq, 1), (256, 1, 1), self.ffn_pre, self.ffn_act, 1)
        self._lora_fwd(self.ffn_act, self.d_tmp, layer, "ffn.2", seq)
        self.drv.launch("gate_add", (d // 256, seq, 1), (256, 1, 1), self.d_tmp, self.mid1, self.mod + 5 * d * 4, x_out_ptr)

    def block_backward(self, layer: int, x_in_ptr: int, need_dx: bool = True):
        base = 1000 + layer * 64
        d = self.d
        seq = self.seq
        # Rematerialize forward activations for this block (mod, normed*, q/k/v, lse*, ffn_pre/act)
        self.block_forward(layer, x_in_ptr, self.d_normed)  # dummy output, we only need intermediates
        # FFN backward
        self.drv.launch("gate_bwd", (d // 256, seq, 1), (256, 1, 1), self.d_x, self.mod + 5 * d * 4, self.d_tmp)
        self._lora_bwd(self.ffn_act, self.d_tmp, self.d_ffn, layer, "ffn.2", seq, accum_dx=0)
        self.drv.launch("gelu_tanh_bwd", (self.h // 256, seq, 1), (256, 1, 1), self.ffn_pre, self.d_ffn, self.d_ffn)
        self._lora_bwd(self.normed2, self.d_ffn, self.d_normed, layer, "ffn.0", seq, accum_dx=0)
        self.drv.launch("layernorm_adaln_bwd", (seq, 1, 1), (256, 1, 1), self.mid1, self.d_normed, self.mod + 4 * d * 4, self.d_x, self.d_x, 1, 1)
        # Cross-attention backward
        self._lora_bwd(self.c_o, self.d_x, self.d_o, layer, "cross_attn.o", seq, accum_dx=0)
        gq = ((seq + 3) // 4, 12, 1)
        gk_c = ((self.text_len + 3) // 4, 12, 1)
        self.drv.launch("flash_delta", gq, (32, 4, 1), self.c_o, self.d_o, self.delta, seq, 12)
        self.drv.launch("flash_dq", gq, (32, 4, 1), self.cq, self.ck, self.cv, self.d_o, self.lse1, self.delta, self.d_q, seq, self.text_len, 12)
        self.drv.launch("flash_dkv", gk_c, (32, 4, 1), self.cq, self.ck, self.cv, self.d_o, self.lse1, self.delta, self.d_k, self.d_v, seq, self.text_len, 12)
        self.drv.launch("rmsnorm_bwd", (seq, 1, 1), (256, 1, 1), self.cq_raw, self.d_q, self.w[base + 21], self.d_q)
        self.drv.launch("rmsnorm_bwd", (self.text_len, 1, 1), (256, 1, 1), self.ck_raw, self.d_k, self.w[base + 22], self.d_k)
        self._lora_bwd(self.normed1, self.d_q, self.d_normed, layer, "cross_attn.q", seq, accum_dx=0)
        self._lora_bwd(self.ctx, self.d_k, 0, layer, "cross_attn.k", self.text_len)
        self._lora_bwd(self.ctx, self.d_v, 0, layer, "cross_attn.v", self.text_len)
        self.drv.launch("layernorm_adaln_bwd", (seq, 1, 1), (256, 1, 1), self.mid0, self.d_normed, self.w[base + 11], self.d_x, self.d_x, 0, 1)
        # Self-attention backward
        self.drv.launch("gate_bwd", (d // 256, seq, 1), (256, 1, 1), self.d_x, self.mod + 2 * d * 4, self.d_tmp)
        self._lora_bwd(self.attn_o, self.d_tmp, self.d_o, layer, "self_attn.o", seq, accum_dx=0)
        self.drv.launch("flash_delta", gq, (32, 4, 1), self.attn_o, self.d_o, self.delta, seq, 12)
        self.drv.launch("flash_dq", gq, (32, 4, 1), self.q, self.k, self.v, self.d_o, self.lse0, self.delta, self.d_q, seq, seq, 12)
        self.drv.launch("flash_dkv", gq, (32, 4, 1), self.q, self.k, self.v, self.d_o, self.lse0, self.delta, self.d_k, self.d_v, seq, seq, 12)
        self.drv.launch("rope_3d_bwd", (12, seq, 1), (64, 1, 1), self.d_q, self.d_q, self.trig)
        self.drv.launch("rope_3d_bwd", (12, seq, 1), (64, 1, 1), self.d_k, self.d_k, self.trig)
        self.drv.launch("rmsnorm_bwd", (seq, 1, 1), (256, 1, 1), self.q_raw, self.d_q, self.w[base + 9], self.d_q)
        self.drv.launch("rmsnorm_bwd", (seq, 1, 1), (256, 1, 1), self.k_raw, self.d_k, self.w[base + 10], self.d_k)
        self._lora_bwd(self.normed0, self.d_q, self.d_normed, layer, "self_attn.q", seq, accum_dx=0)
        self._lora_bwd(self.normed0, self.d_k, self.d_normed, layer, "self_attn.k", seq, accum_dx=1)
        self._lora_bwd(self.normed0, self.d_v, self.d_normed, layer, "self_attn.v", seq, accum_dx=1)
        if need_dx:
            self.drv.launch("layernorm_adaln_bwd", (seq, 1, 1), (256, 1, 1), x_in_ptr, self.d_normed, self.mod + d * 4, self.d_x, self.d_x, 1, 1)

    def _velocity(self, time_value: float, checkpoint: bool):
        d, seq = self.d, self.seq
        seq_d = seq * d
        # Patchify + patch_embed + time_embed
        self.drv.launch("patchify", (seq, 1, 1), (64, 1, 1), self.xt, self.patches, self.gather, 0)
        self._frozen_linear(self.patches, self.x, 0, seq)
        self.drv.launch("time_embed", (1, 1, 1), (128, 1, 1), self.freq, self.t_tmp, fbits(time_value))
        self._frozen_linear(self.t_tmp, self.q, 6, 1)
        self.drv.launch("silu_mul", (d // 256, 1, 1), (256, 1, 1), self.q, self.q, 0)
        self._frozen_linear(self.q, self.embed, 8, 1)
        self.drv.launch("silu_mul", (d // 256, 1, 1), (256, 1, 1), self.embed, self.q, 0)
        self._frozen_linear(self.q, self.proj, 10, 1)

        # Forward through all layers, saving FP16 block input checkpoints
        for layer in range(self.layers):
            if checkpoint:
                ckpt_ptr = self.ckpt + layer * seq_d * 2
                self._run1d("f32_to_f16", seq_d, self.x, ckpt_ptr, seq_d)
            self.block_forward(layer, self.x, self.x)

        # Head forward
        for j in (0, d * 4):
            self.drv.launch("gate_add", (d // 256, 1, 1), (256, 1, 1), self.embed, self.w[12] + j, self.ones, self.head_mod + j)
        self.drv.launch("rmsnorm_mod", (seq, 1, 1), (256, 1, 1), self.x, self.normed0, self.head_mod + d * 4, self.head_mod, 0, 1)
        self._frozen_linear(self.normed0, self.patches, 13, seq)
        self.drv.launch("patchify", (seq, 1, 1), (64, 1, 1), self.patches, self.vel, self.scatter, 1)

    def preview_4step(self, seed: int) -> np.ndarray:
        """Use resident adapters and the current context. Only overwrite step temporaries."""
        rng = UefiXorshift64Star(seed)
        self.drv.htod(self.xt, rng.normal(self.latent_count))
        times = (1000.0, 937.5, 833.33331298828125, 625.0, 0.0)
        for t, following in zip(times, times[1:]):
            self._velocity(t, checkpoint=False)
            if following:
                self.drv.htod(self.d_vel, rng.normal(self.latent_count))
            sigma_next = float(np.float32(following / 1000.0))
            self.drv.launch("euler_step", (self.seq, 1, 1), (64, 1, 1),
                            self.xt, self.vel, self.d_vel, self.xt,
                            fbits(t / 1000.0), fbits(sigma_next), fbits(1.0 - sigma_next))
        result = np.empty(self.latent_count, dtype="<f4")
        self.drv.dtoh(result, self.xt)
        if not np.isfinite(result).all():
            raise FloatingPointError("PREVIEW_NONFINITE")
        return result

    def train_step(self, x0_f16: np.ndarray, eps_f32: np.ndarray, t_val: float, do_update: bool = True):
        d = self.d
        seq = self.seq
        seq_d = seq * d
        # Prepare x0, eps, x_t
        self.drv.htod(self.x0_f16, x0_f16)
        self._run1d("f16_to_f32", self.latent_count, self.x0_f16, self.x0, self.latent_count)
        self.drv.htod(self.eps_buf, eps_f32)
        t_f32 = float(np.float32(t_val))
        self._run1d("flow_xt", self.latent_count, self.x0, self.eps_buf, self.xt, self.latent_count, fbits(t_f32))

        self._velocity(float(np.float32(t_f32 * 1000.0)), checkpoint=True)

        # Flow matching loss + d_vel + head backward
        self._run1d("flow_loss_bwd", self.latent_count, self.x0, self.eps_buf, self.vel, self.d_vel, self.partials, self.latent_count)
        self.drv.launch("grad_norm_final", (1, 1, 1), (256, 1, 1), self.partials, self.scalar_out, self.loss_blocks, 0)
        self.drv.launch("patchify", (seq, 1, 1), (64, 1, 1), self.d_vel, self.patches, self.scatter, 0)
        self.drv.launch(
            "gemm_fp32_nn",
            ((d + 15) // 16, (seq + 15) // 16, 1),
            (256, 1, 1),
            self.patches, self.w[13], self.d_normed, seq, d, 64, fbits(1.0), fbits(0.0),
        )
        self.drv.launch("layernorm_adaln_bwd", (seq, 1, 1), (256, 1, 1), self.x, self.d_normed, self.head_mod + d * 4, self.d_x, 0, 1, 0)

        # Backward through all layers (rematerializing from FP16 checkpoints)
        for layer in range(self.layers - 1, -1, -1):
            ckpt_ptr = self.ckpt + layer * seq_d * 2
            self._run1d("f16_to_f32", seq_d, ckpt_ptr, self.x, seq_d)
            self.block_backward(layer, self.x, need_dx=(layer > 0))

        # Zero-atomic grad L2 norm
        self.drv.launch("grad_norm_part", (256, 1, 1), (256, 1, 1), self.grad, self.partials, self.n_params)
        self.drv.launch("grad_norm_final", (1, 1, 1), (256, 1, 1), self.partials, self.scalar_out + 4, 256, 1)
        stats = np.empty(2, dtype=np.float32)
        self.drv.sync()
        self.drv.dtoh(stats, self.scalar_out)
        loss_val, gnorm_val = float(stats[0]), float(stats[1])
        if not (math.isfinite(loss_val) and math.isfinite(gnorm_val)):
            raise RuntimeError(f"non-finite training stats: loss={loss_val} gnorm={gnorm_val}")

        if do_update:
            self.step_idx += 1
            clip_scale = 1.0
            if self.clip > 0.0 and gnorm_val > self.clip:
                clip_scale = self.clip / gnorm_val
            c1 = 1.0 / (1.0 - self.b1**self.step_idx)
            c2 = 1.0 / (1.0 - self.b2**self.step_idx)
            self.drv.launch(
                "adamw",
                (min(1024, (self.n_params + 255) // 256), 1, 1),
                (256, 1, 1),
                self.master, self.grad, self.m_buf, self.v_buf, 0, self.n_params,
                fbits(self.lr), fbits(self.wd), fbits(clip_scale),
                fbits(self.b1), fbits(self.b2), fbits(c1), fbits(c2), fbits(self.eps),
            )
            self.drv.sync()
        return loss_val, gnorm_val

    def read_master(self) -> np.ndarray:
        out = np.empty(self.n_params, dtype=np.float32)
        self.drv.dtoh(out, self.master)
        return out

    def read_grad(self) -> np.ndarray:
        out = np.empty(self.n_params, dtype=np.float32)
        self.drv.dtoh(out, self.grad)
        return out


def _torch_rmsnorm(x, w):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w


def _torch_layernorm(x, scale, shift, adaln: bool):
    z = x - x.mean(-1, keepdim=True)
    return z * (z.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (scale + (1.0 if adaln else 0.0)) + shift


def _torch_rope(x, cs):
    seq = x.shape[0]
    xc = torch_mod.view_as_complex(x.reshape(seq, 12, 64, 2))
    cc = torch_mod.view_as_complex(cs)[:, None]
    return torch_mod.view_as_real(xc * cc).reshape(seq, 1536)


def _torch_attn(q, k, v):
    sq, sk = q.shape[0], k.shape[0]
    qh = q.reshape(sq, 12, 128).transpose(0, 1).unsqueeze(0)
    kh = k.reshape(sk, 12, 128).transpose(0, 1).unsqueeze(0)
    vh = v.reshape(sk, 12, 128).transpose(0, 1).unsqueeze(0)
    o = torch_mod.nn.functional.scaled_dot_product_attention(qh, kh, vh)
    return o.squeeze(0).transpose(0, 1).reshape(sq, 1536)


def _torch_w8_lora(x, w_i8, sw, bias, a, b, scale):
    w = w_i8.float() * sw[:, None]
    return torch_mod.nn.functional.linear(x, w, bias) + scale * ((x @ a.t()) @ b.t())


def _torch_block(x, ctx, proj, trig, layer, w_host, s_host, a_list, b_list, scale):
    base = 1000 + layer * 64
    dev = x.device
    w_t = lambda idx: torch_mod.from_numpy(w_host[idx]).to(dev)
    sw_t = lambda idx: torch_mod.from_numpy(s_host[idx]).to(dev)
    mod = (proj + w_t(base).reshape(-1)).reshape(6, 1536)
    normed0 = _torch_layernorm(x, mod[1], mod[0], adaln=True)
    q_raw = _torch_w8_lora(normed0, w_t(base + 1), sw_t(base + 1), w_t(base + 2), a_list[0], b_list[0], scale)
    k_raw = _torch_w8_lora(normed0, w_t(base + 3), sw_t(base + 3), w_t(base + 4), a_list[1], b_list[1], scale)
    v = _torch_w8_lora(normed0, w_t(base + 5), sw_t(base + 5), w_t(base + 6), a_list[2], b_list[2], scale)
    q = _torch_rope(_torch_rmsnorm(q_raw, w_t(base + 9)), trig)
    k = _torch_rope(_torch_rmsnorm(k_raw, w_t(base + 10)), trig)
    ao = _torch_attn(q, k, v)
    o_out = _torch_w8_lora(ao, w_t(base + 7), sw_t(base + 7), w_t(base + 8), a_list[3], b_list[3], scale)
    mid0 = x + o_out * mod[2]
    normed1 = _torch_layernorm(mid0, w_t(base + 11), w_t(base + 12), adaln=False)
    cq_raw = _torch_w8_lora(normed1, w_t(base + 13), sw_t(base + 13), w_t(base + 14), a_list[4], b_list[4], scale)
    ck_raw = _torch_w8_lora(ctx, w_t(base + 15), sw_t(base + 15), w_t(base + 16), a_list[5], b_list[5], scale)
    cv = _torch_w8_lora(ctx, w_t(base + 17), sw_t(base + 17), w_t(base + 18), a_list[6], b_list[6], scale)
    cq = _torch_rmsnorm(cq_raw, w_t(base + 21))
    ck = _torch_rmsnorm(ck_raw, w_t(base + 22))
    co = _torch_attn(cq, ck, cv)
    co_out = _torch_w8_lora(co, w_t(base + 19), sw_t(base + 19), w_t(base + 20), a_list[7], b_list[7], scale)
    mid1 = mid0 + co_out
    normed2 = _torch_layernorm(mid1, mod[4], mod[3], adaln=True)
    ffn_pre = _torch_w8_lora(normed2, w_t(base + 23), sw_t(base + 23), w_t(base + 24), a_list[8], b_list[8], scale)
    ffn_act = torch_mod.nn.functional.gelu(ffn_pre, approximate="tanh")
    ffn_out = _torch_w8_lora(ffn_act, w_t(base + 25), sw_t(base + 25), w_t(base + 26), a_list[9], b_list[9], scale)
    return mid1 + ffn_out * mod[5]


def verify_block0_vs_pytorch(cubin: Path, wbin: Path, data: Path, rank: int, alpha: float, seed: int):
    global torch_mod
    import torch as torch_mod

    print("=== Check 1: Block-0 nonzero-B exact PyTorch autograd equivalence ===", flush=True)
    w_host, s_host, dims = load_wbin_host(wbin)
    shape_info, samples = load_wandat(data)
    rng = np.random.default_rng(seed + 7)
    f_lat, h_lat, w_lat, text_len, _ = shape_info
    seq = f_lat * (h_lat // 2) * (w_lat // 2)

    x_in_np = rng.normal(0.0, 0.2, size=(seq, 1536)).astype(np.float32)
    ctx_np = rng.normal(0.0, 0.2, size=(text_len, 1536)).astype(np.float32)
    proj_np = rng.normal(0.0, 0.1, size=(6 * 1536,)).astype(np.float32)
    dy_np = rng.normal(0.0, 0.2, size=(seq, 1536)).astype(np.float32)

    # 1. Run sm_61 CUBIN block 0 fwd + bwd
    drv = CudaDriver(cubin)
    try:
        tr = Sm61Trainer(drv, w_host, s_host, dims, shape_info, layers=1, rank=rank, alpha=alpha, seed=seed, nonzero_b=True)
        master_np = tr.read_master()
        drv.htod(tr.x, x_in_np)
        drv.htod(tr.ctx, ctx_np)
        drv.htod(tr.proj, proj_np)
        drv.htod(tr.d_x, dy_np)
        tr.block_forward(0, tr.x, tr.mid1)  # verify forward output too
        y_gpu = np.empty_like(x_in_np)
        drv.sync()
        drv.dtoh(y_gpu, tr.mid1)
        tr.block_backward(0, tr.x, need_dx=True)
        dx_gpu = np.empty_like(x_in_np)
        drv.sync()
        drv.dtoh(dx_gpu, tr.d_x)
        grad_gpu = tr.read_grad()
        entries = tr.entries
    finally:
        drv.close()

    # 2. Run PyTorch FP32 exact autograd reference
    dev = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
    x_t = torch_mod.from_numpy(x_in_np).to(dev).requires_grad_(True)
    ctx_t = torch_mod.from_numpy(ctx_np).to(dev)
    proj_t = torch_mod.from_numpy(proj_np).to(dev)
    dy_t = torch_mod.from_numpy(dy_np).to(dev)
    coord = np.indices((f_lat, h_lat // 2, w_lat // 2)).reshape(3, -1)
    theta = np.concatenate([ax[:, None] * 10000.0 ** (-np.arange(w) / w) for ax, w in zip(coord, (22, 21, 21))], axis=1)
    trig_t = torch_mod.from_numpy(np.stack([np.cos(theta), np.sin(theta)], -1).astype("f4")).to(dev)

    a_params, b_params = [], []
    for _, _, _, in_dim, out_dim, a_off, b_off in entries:
        a_p = torch_mod.from_numpy(master_np[a_off : a_off + rank * in_dim].reshape(rank, in_dim).copy()).to(dev).requires_grad_(True)
        b_p = torch_mod.from_numpy(master_np[b_off : b_off + out_dim * rank].reshape(out_dim, rank).copy()).to(dev).requires_grad_(True)
        a_params.append(a_p)
        b_params.append(b_p)

    y_ref = _torch_block(x_t, ctx_t, proj_t, trig_t, 0, w_host, s_host, a_params, b_params, alpha / rank)
    y_ref.backward(dy_t)

    def cos_err(label, got_np, ref_t, cos_min=0.9999):
        u = torch_mod.from_numpy(got_np.ravel()).double()
        v = ref_t.detach().cpu().ravel().double()
        cos = torch_mod.nn.functional.cosine_similarity(u, v, dim=0).item()
        rel = (u - v).norm().item() / max(v.norm().item(), 1e-12)
        print(f"  {label:30s} cos={cos:.7f} rel_err={rel:.3e}", flush=True)
        assert cos >= cos_min, f"FAILED {label}: cos={cos}"

    cos_err("block0 fwd Y", y_gpu, y_ref)
    cos_err("block0 bwd dX", dx_gpu, x_t.grad)
    for idx, (_, mod_name, _, in_dim, out_dim, a_off, b_off) in enumerate(entries):
        da_gpu = grad_gpu[a_off : a_off + rank * in_dim]
        db_gpu = grad_gpu[b_off : b_off + out_dim * rank]
        cos_err(f"{mod_name}.dA", da_gpu, a_params[idx].grad)
        cos_err(f"{mod_name}.dB", db_gpu, b_params[idx].grad)
    if dev.type == "cuda":
        torch_mod.cuda.empty_cache()
    print("=== Block-0 nonzero-B PASSED! ===", flush=True)


def verify_30layer_vs_pytorch(cubin: Path, wbin: Path, data: Path, rank: int, alpha: float, lr: float, wd: float, clip: float, seed: int):
    global torch_mod
    import torch as torch_mod
    from torch.utils.checkpoint import checkpoint

    print("=== Check 2: Full 30-layer step 1 & step 2 vs PyTorch autograd ===", flush=True)
    w_host, s_host, dims = load_wbin_host(wbin)
    shape_info, samples = load_wandat(data)
    x0_f16, txt_f16 = samples[0]
    f_lat, h_lat, w_lat, _, _ = shape_info
    seq = f_lat * (h_lat // 2) * (w_lat // 2)
    latent_count = 16 * f_lat * h_lat * w_lat
    rng = np.random.default_rng(seed + 101)
    eps_steps = [rng.normal(0.0, 1.0, size=latent_count).astype(np.float32) for _ in range(2)]
    t_steps = [0.5, 0.35]

    # 1. Run 2 full steps on pure sm_61 CUBIN
    drv = CudaDriver(cubin)
    try:
        tr = Sm61Trainer(drv, w_host, s_host, dims, shape_info, layers=30, rank=rank, alpha=alpha, lr=lr, wd=wd, clip=clip, seed=seed)
        tr.encode_context(txt_f16)
        master_init = tr.read_master()
        entries = tr.entries
        cubin_steps = []
        for s in range(2):
            t0 = time.perf_counter()
            loss_g, gnorm_g = tr.train_step(x0_f16, eps_steps[s], t_steps[s], do_update=True)
            dt = time.perf_counter() - t0
            grad_g = tr.read_grad()
            master_g = tr.read_master()
            cubin_steps.append((loss_g, gnorm_g, grad_g, master_g))
            print(f"  [CUBIN] step {s+1}: loss={loss_g:.6f} gnorm={gnorm_g:.6f} time={dt:.2f}s", flush=True)
    finally:
        drv.close()

    # 2. Run exact 2 steps in PyTorch FP32 W8A32 (with activation checkpointing)
    dev = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
    w_t = lambda idx: torch_mod.from_numpy(w_host[idx]).to(dev)
    sw_t = lambda idx: torch_mod.from_numpy(s_host[idx]).to(dev)

    def frozen_lin(x, idx):
        if idx in s_host:
            return torch_mod.nn.functional.linear(x, w_t(idx).float() * sw_t(idx)[:, None], w_t(idx + 1))
        return torch_mod.nn.functional.linear(x, w_t(idx), w_t(idx + 1))

    with torch_mod.no_grad():
        txt = torch_mod.from_numpy(txt_f16.astype(np.float32).reshape(512, 4096)).to(dev)
        ctx_t = frozen_lin(torch_mod.nn.functional.gelu(frozen_lin(txt, 2), approximate="tanh"), 4)

    index = np.arange(latent_count, dtype="i4").reshape(16, f_lat, h_lat // 2, 2, w_lat // 2, 2)
    gather_t = torch_mod.from_numpy(index.transpose(1, 2, 4, 0, 3, 5).reshape(-1).astype(np.int64)).to(dev)
    scatter_t = torch_mod.from_numpy(index.transpose(1, 2, 4, 3, 5, 0).reshape(-1).astype(np.int64)).to(dev)
    coord = np.indices((f_lat, h_lat // 2, w_lat // 2)).reshape(3, -1)
    theta = np.concatenate([ax[:, None] * 10000.0 ** (-np.arange(w) / w) for ax, w in zip(coord, (22, 21, 21))], axis=1)
    trig_t = torch_mod.from_numpy(np.stack([np.cos(theta), np.sin(theta)], -1).astype("f4")).to(dev)
    omega = torch_mod.from_numpy((10000.0 ** (-np.arange(128) / 128)).astype("f4")).to(dev)
    x0_t = torch_mod.from_numpy(x0_f16.astype(np.float32)).to(dev)

    params = []
    layer_ab = [[] for _ in range(30)]
    for layer, _, _, in_dim, out_dim, a_off, b_off in entries:
        a_p = torch_mod.nn.Parameter(torch_mod.from_numpy(master_init[a_off : a_off + rank * in_dim].reshape(rank, in_dim).copy()).to(dev))
        b_p = torch_mod.nn.Parameter(torch_mod.from_numpy(master_init[b_off : b_off + out_dim * rank].reshape(out_dim, rank).copy()).to(dev))
        layer_ab[layer].append((a_p, b_p))
        params.extend([a_p, b_p])

    opt = torch_mod.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)

    for s in range(2):
        opt.zero_grad()
        eps_t = torch_mod.from_numpy(eps_steps[s]).to(dev)
        t_val = t_steps[s]
        xt = x0_t + t_val * (eps_t - x0_t)
        patches = xt[gather_t].reshape(seq, 64)
        x = frozen_lin(patches, 0)
        t_emb = torch_mod.cat([(omega * (t_val * 1000.0)).cos(), (omega * (t_val * 1000.0)).sin()])[None, :]
        e = frozen_lin(torch_mod.nn.functional.silu(frozen_lin(t_emb, 6)), 8)
        proj = frozen_lin(torch_mod.nn.functional.silu(e), 10).squeeze(0)
        for layer in range(30):
            al = [p[0] for p in layer_ab[layer]]
            bl = [p[1] for p in layer_ab[layer]]
            x = checkpoint(
                lambda inp, *ab, _l=layer: _torch_block(inp, ctx_t, proj, trig_t, _l, w_host, s_host, ab[:10], ab[10:], alpha / rank),
                x, *al, *bl, use_reentrant=False,
            )
        hmod = (e.squeeze(0).repeat(2) + w_t(12).reshape(-1)).reshape(2, 1536)
        normed = _torch_layernorm(x, hmod[1], hmod[0], adaln=True)
        head_out = frozen_lin(normed, 13).reshape(-1)
        vel = torch_mod.empty_like(x0_t)
        vel[scatter_t] = head_out
        loss_ref = (vel - (eps_t - x0_t)).square().mean()
        loss_ref.backward()

        grad_ref = np.concatenate([p.grad.detach().cpu().numpy().ravel() for p in params])
        gnorm_ref = float(np.linalg.norm(grad_ref.astype(np.float64)))
        if clip > 0.0 and gnorm_ref > clip:
            torch_mod.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        master_ref = np.concatenate([p.detach().cpu().numpy().ravel() for p in params])

        loss_g, gnorm_g, grad_g, master_g = cubin_steps[s]
        g_cos = float(np.dot(grad_g.astype(np.float64), grad_ref.astype(np.float64)) / (
            np.linalg.norm(grad_g.astype(np.float64)) * np.linalg.norm(grad_ref.astype(np.float64))
        ))
        w_cos = float(np.dot(master_g.astype(np.float64), master_ref.astype(np.float64)) / (
            np.linalg.norm(master_g.astype(np.float64)) * np.linalg.norm(master_ref.astype(np.float64))
        ))
        loss_diff = abs(loss_g - loss_ref.item())
        gnorm_rel = abs(gnorm_g - gnorm_ref) / max(gnorm_ref, 1e-12)
        print(
            f"  [MATCH step {s+1}] loss_diff={loss_diff:.3e} gnorm_rel={gnorm_rel:.3e} "
            f"grad_cos={g_cos:.7f} weights_cos={w_cos:.7f}",
            flush=True,
        )
        assert loss_diff < 1e-4, f"step {s+1} loss_diff={loss_diff}"
        assert gnorm_rel < 2e-3, f"step {s+1} gnorm_rel={gnorm_rel}"
        assert g_cos > 0.9999, f"step {s+1} grad_cos={g_cos}"
        assert w_cos > 0.99999, f"step {s+1} weights_cos={w_cos}"
        if s == 1:
            # Specifically check dA across all 30 layers on step 2 (when B != 0)!
            da_g = np.concatenate([grad_g[e[5] : e[5] + rank * e[3]] for e in entries])
            da_r = np.concatenate([grad_ref[e[5] : e[5] + rank * e[3]] for e in entries])
            da_cos = float(np.dot(da_g.astype(np.float64), da_r.astype(np.float64)) / (
                np.linalg.norm(da_g.astype(np.float64)) * np.linalg.norm(da_r.astype(np.float64))
            ))
            print(f"  [MATCH step 2 dA only (300 mats)] cos={da_cos:.7f}", flush=True)
            assert da_cos > 0.9999, f"step 2 dA cos={da_cos}"

    if dev.type == "cuda":
        torch_mod.cuda.empty_cache()
    print("=== Full 30-layer step 1 & step 2 PASSED! ===", flush=True)


def run_training(cubin: Path, wbin: Path, data: Path, args):
    print(f"=== Training: {args.steps} steps on {data.name} (pure CUBIN) ===", flush=True)
    if args.shift <= 0.0:
        raise ValueError(f"Expected --shift > 0, got {args.shift}")
    w_host, s_host, dims = load_wbin_host(wbin)
    shape_info, samples = load_wandat(data)
    drv = CudaDriver(cubin)
    try:
        tr = Sm61Trainer(
            drv, w_host, s_host, dims, shape_info,
            layers=30, rank=args.rank, alpha=args.alpha, lr=args.lr, wd=args.wd, clip=args.clip,
            seed=args.seed, uefi_rng=args.uefi_rng,
        )
        free, total = drv.mem_info()
        print(
            f"  Allocated={drv.allocated / 2**20:.1f} MiB | Device used={(total - free) / 2**20:.1f} / {total / 2**20:.1f} MiB | Params={tr.n_params}",
            flush=True,
        )
        def preview(step):
            start = time.perf_counter()
            result = tr.preview_4step(args.preview_seed)
            ms = round((time.perf_counter() - start) * 1000)
            print(f"PREVIEW_STEP={step} PREVIEW_MS={ms} PREVIEW_CRC32={zlib.crc32(result):08X}", flush=True)
            if args.preview_out:
                args.preview_out.parent.mkdir(parents=True, exist_ok=True)
                result.tofile(args.preview_out)

        tr.encode_context(samples[0][1])
        if args.preview_every:
            preview(0)
        if args.uefi_rng:
            ur = UefiXorshift64Star(args.seed + 999)
            val_eps = ur.normal(tr.latent_count) if args.fixed_t is not None else None
            rng = None
        else:
            rng = np.random.default_rng(args.seed + 999)
            # Fixed validation probe (same noise + t=0.5) to measure true loss progress
            val_eps = rng.normal(0.0, 1.0, size=tr.latent_count).astype(np.float32)
        val_t = args.fixed_t if args.fixed_t is not None else 0.5

        losses = []
        t_all = time.perf_counter()
        for step in range(1, args.steps + 1):
            x0_f16, txt_f16 = samples[(step - 1) % len(samples)]
            if len(samples) > 1 and step > 1:
                tr.encode_context(txt_f16)
            if args.fixed_t is not None:
                eps_step, t_step = val_eps, val_t
            elif args.uefi_rng:
                # Keep the Box-Muller draw in double precision until t is rounded.
                u, v = ur.uniform(2)
                z = math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * v)
                shift = float(np.float32(args.shift))
                t_step = float(np.float32(shift / (shift + math.exp(-z))))
                eps_step = ur.normal(tr.latent_count)
            else:
                z = float(rng.normal(0.0, 1.0))
                t_step = args.shift / (args.shift + math.exp(-z))
                eps_step = rng.normal(0.0, 1.0, size=tr.latent_count).astype(np.float32)
            t0 = time.perf_counter()
            loss_v, gnorm_v = tr.train_step(x0_f16, eps_step, t_step, do_update=True)
            dt = time.perf_counter() - t0
            losses.append(loss_v)
            print(f"  step {step:2d}/{args.steps}: t={t_step:.4f} loss={loss_v:.6f} gnorm={gnorm_v:.6f} ({dt:.2f}s)", flush=True)
            if args.uefi_rng:
                print(f"LOSS_HEX={fbits(loss_v):08X}\nGNORM_HEX={fbits(gnorm_v):08X}", flush=True)

            if args.preview_every and step % args.preview_every == 0:
                preview(step)

        total_s = time.perf_counter() - t_all
        print(f"  Total {args.steps} steps: {total_s:.2f}s ({total_s / args.steps:.2f}s/step)", flush=True)
        if args.fixed_t is not None:
            if len(samples) > 1:
                tr.encode_context(samples[0][1])
            loss_after, _ = tr.train_step(samples[0][0], val_eps, val_t, do_update=False)
            drop_pct = (loss_after - losses[0]) / max(losses[0], 1e-12) * 100.0
            print(f"  Fixed-probe loss: {losses[0]:.6f} -> {loss_after:.6f} ({drop_pct:+.2f}%)", flush=True)
            assert loss_after < losses[0], f"loss did not decrease: {losses[0]} -> {loss_after}"

        if args.save:
            out_path = Path(args.save)
            master_f32 = tr.read_master()
            export_safetensors(out_path, master_f32, tr.entries, args.rank, args.alpha)
            print(f"  Saved ComfyUI LoRA: {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)
            verify_script = Path(__file__).with_name("verify_lora_comfy.py")
            if verify_script.is_file():
                import sys as _sys
                subprocess.run([_sys.executable, str(verify_script), str(out_path), "--rank", str(args.rank)], check=True)
    finally:
        drv.close()


def gemm_cases(rows):
    for width in (1536, 8960):
        for op in ("nt", "nn"):
            yield op, rows, 16, width
            yield op, rows, width, 16
        yield "tn", width, 16, rows
        yield "tn", 16, width, rows


def bench_gemm(cubin: Path, rows: int, seed: int):
    """Check all six LoRA products, then time synchronized batches of launches."""
    rng = np.random.default_rng(seed)
    drv = CudaDriver(cubin)
    try:
        # Reuse allocations. Dyadic inputs keep every partial sum exactly
        # representable for these shapes, independent of BLAS reduction order.
        capacity = max(rows, 16) * 8960 * 4
        da, db, dc = (drv.alloc(capacity) for _ in range(3))
        for op, m, n, k in gemm_cases(rows):
            a = rng.integers(-8, 9, (m, k), dtype=np.int16).astype(np.float32) / 16
            b = rng.integers(-8, 9, (k, n), dtype=np.int16).astype(np.float32) / 16
            drv.htod(da, a.T if op == "tn" else a)
            drv.htod(db, b.T if op == "nt" else b)
            ref = a @ b
            out = np.full_like(ref, np.nan)
            drv.htod(dc, out)
            args = ("gemm_fp32_" + op, ((n+15)//16, (m+15)//16, 1),
                    (256, 1, 1), da, db, dc, m, n, k, fbits(1.0), 0)
            drv.launch(*args)
            drv.dtoh(out, dc)
            np.testing.assert_array_equal(out, ref)
            times = []
            for _ in range(5):
                drv.sync()
                start = time.perf_counter_ns()
                for _ in range(10):
                    drv.launch(*args)
                drv.sync()
                times.append((time.perf_counter_ns() - start) / 10000)
            print(f"{op} M={m} N={n} K={k} max_abs=0 median_us={np.median(times):.2f}", flush=True)
    finally:
        drv.close()


def verify_kernels_standalone(cubin: Path, seed: int = 1337):
    """Autonomous smoke + exactness check of all 21 sm_61 training kernels vs PyTorch."""
    import torch

    print("=== --verify-kernels: all 21 sm_61 training kernels vs PyTorch ===", flush=True)
    rng = np.random.default_rng(seed)
    drv = CudaDriver(cubin)
    try:
        # 1. f32_to_f16 & f16_to_f32
        x = rng.normal(0.0, 1.0, 4096).astype(np.float32)
        dx = drv.upload(x)
        dh = drv.alloc(4096 * 2)
        dy = drv.alloc(4096 * 4)
        drv.launch("f32_to_f16", (16, 1, 1), (256, 1, 1), dx, dh, 4096)
        drv.launch("f16_to_f32", (16, 1, 1), (256, 1, 1), dh, dy, 4096)
        out = np.empty_like(x)
        drv.dtoh(out, dy)
        ref = x.astype(np.float16).astype(np.float32)
        assert np.max(np.abs(out - ref)) == 0.0, "f32<->f16 mismatch"

        # 2. W8A32 fwd/bwd & FP32 GEMMs (nt, nn, tn)
        m, n, k, r = 64, 64, 64, 16
        a = rng.normal(0.0, 0.5, (m, k)).astype(np.float32)
        w8 = rng.integers(-120, 121, (n, k), dtype=np.int8)
        sc = rng.uniform(0.01, 0.05, n).astype(np.float32)
        bias = rng.normal(0.0, 0.1, n).astype(np.float32)
        da, dw8, dsc, db, dout = drv.upload(a), drv.upload(w8), drv.upload(sc), drv.upload(bias), drv.alloc(m * n * 4)
        drv.launch("gemm_w8a32_fwd", (1, 1, 1), (256, 1, 1), da, dw8, dsc, db, dout, m, n, k)
        y_gpu = np.empty((m, n), np.float32)
        drv.dtoh(y_gpu, dout)
        y_ref = a @ (w8.astype(np.float32) * sc[:, None]).T + bias
        assert np.max(np.abs(y_gpu - y_ref)) < 1e-4

        dy_in = rng.normal(0.0, 0.5, (m, n)).astype(np.float32)
        ddy, ddx = drv.upload(dy_in), drv.alloc(m * k * 4)
        drv.launch("gemm_w8_bwd", (1, 1, 1), (256, 1, 1), ddy, dw8, dsc, ddx, m, n, k, 0)
        dx_gpu = np.empty((m, k), np.float32)
        drv.dtoh(dx_gpu, ddx)
        dx_ref = dy_in @ (w8.astype(np.float32) * sc[:, None])
        assert np.max(np.abs(dx_gpu - dx_ref)) < 1e-4

        # Non-multiple-of-64 M=65 with accum=1 (checks OOB row threads do not race on row 0)
        m65 = 65
        dy65 = rng.normal(0.0, 0.5, (m65, n)).astype(np.float32)
        dx65_init = rng.normal(0.0, 0.5, (m65, k)).astype(np.float32)
        ddy65, ddx65 = drv.upload(dy65), drv.upload(dx65_init)
        drv.launch("gemm_w8_bwd", (1, 2, 1), (256, 1, 1), ddy65, dw8, dsc, ddx65, m65, n, k, 1)
        dx65_gpu = np.empty((m65, k), np.float32)
        drv.dtoh(dx65_gpu, ddx65)
        dx65_ref = dx65_init + dy65 @ (w8.astype(np.float32) * sc[:, None])
        assert np.max(np.abs(dx65_gpu - dx65_ref)) < 1e-4, "gemm_w8_bwd M=65 accum=1 mismatch"

        la = rng.normal(0.0, 0.5, (r, k)).astype(np.float32)
        dla, dlow = drv.upload(la), drv.alloc(m * r * 4)
        drv.launch("gemm_fp32_nt", (1, 4, 1), (256, 1, 1), da, dla, dlow, m, r, k, fbits(1.0), fbits(0.0))
        low_gpu = np.empty((m, r), np.float32)
        drv.dtoh(low_gpu, dlow)
        assert np.max(np.abs(low_gpu - (a @ la.T))) < 1e-4
        ddx2 = drv.alloc(m * k * 4)
        drv.launch("gemm_fp32_nn", (4, 4, 1), (256, 1, 1), dlow, dla, ddx2, m, k, r, fbits(1.0), fbits(0.0))
        dx2_gpu = np.empty((m, k), np.float32)
        drv.dtoh(dx2_gpu, ddx2)
        assert np.max(np.abs(dx2_gpu - (low_gpu @ la))) < 1e-4
        dg = drv.alloc(r * k * 4)
        drv.launch("gemm_fp32_tn", (4, 1, 1), (256, 1, 1), dlow, da, dg, r, k, m, fbits(1.0), fbits(0.0))
        g_gpu = np.empty((r, k), np.float32)
        drv.dtoh(g_gpu, dg)
        assert np.max(np.abs(g_gpu - (low_gpu.T @ a))) < 1e-4

        # 3. FlashAttention-2 fwd_lse + delta + dq + dkv
        sq, sk, nh, hd = 32, 32, 2, 128
        q = rng.normal(0.0, 0.2, (sq, nh * hd)).astype(np.float32)
        kv_k = rng.normal(0.0, 0.2, (sk, nh * hd)).astype(np.float32)
        kv_v = rng.normal(0.0, 0.2, (sk, nh * hd)).astype(np.float32)
        do = rng.normal(0.0, 0.2, (sq, nh * hd)).astype(np.float32)
        dq_in, dk_in, dv_in, ddo = drv.upload(q), drv.upload(kv_k), drv.upload(kv_v), drv.upload(do)
        do_out, dlse, ddel = drv.alloc(q.nbytes), drv.alloc(sq * nh * 4), drv.alloc(sq * nh * 4)
        ddq, ddk, ddv = drv.alloc(q.nbytes), drv.alloc(kv_k.nbytes), drv.alloc(kv_v.nbytes)
        gq = ((sq + 3) // 4, nh, 1)
        gk = ((sk + 3) // 4, nh, 1)
        drv.launch("flash_attn_fwd_lse", gq, (32, 4, 1), dq_in, dk_in, dv_in, do_out, dlse, sq, sk, nh)
        drv.launch("flash_delta", gq, (32, 4, 1), do_out, ddo, ddel, sq, nh)
        drv.launch("flash_dq", gq, (32, 4, 1), dq_in, dk_in, dv_in, ddo, dlse, ddel, ddq, sq, sk, nh)
        drv.launch("flash_dkv", gk, (32, 4, 1), dq_in, dk_in, dv_in, ddo, dlse, ddel, ddk, ddv, sq, sk, nh)
        o_g, dq_g, dk_g, dv_g = (np.empty_like(q), np.empty_like(q), np.empty_like(kv_k), np.empty_like(kv_v))
        drv.dtoh(o_g, do_out); drv.dtoh(dq_g, ddq); drv.dtoh(dk_g, ddk); drv.dtoh(dv_g, ddv)
        tq = torch.tensor(q.reshape(sq, nh, hd).transpose(1, 0, 2), requires_grad=True)
        tk = torch.tensor(kv_k.reshape(sk, nh, hd).transpose(1, 0, 2), requires_grad=True)
        tv = torch.tensor(kv_v.reshape(sk, nh, hd).transpose(1, 0, 2), requires_grad=True)
        to = torch.nn.functional.scaled_dot_product_attention(tq, tk, tv)
        to.backward(torch.tensor(do.reshape(sq, nh, hd).transpose(1, 0, 2)))
        assert np.max(np.abs(o_g - to.detach().numpy().transpose(1, 0, 2).reshape(sq, -1))) < 1e-4
        assert np.max(np.abs(dq_g - tq.grad.numpy().transpose(1, 0, 2).reshape(sq, -1))) < 1e-4
        assert np.max(np.abs(dk_g - tk.grad.numpy().transpose(1, 0, 2).reshape(sk, -1))) < 1e-4
        assert np.max(np.abs(dv_g - tv.grad.numpy().transpose(1, 0, 2).reshape(sk, -1))) < 1e-4

        # 4. Elementwise backward kernels + flow + grad_norm + adamw (exact vs PyTorch/NumPy)
        trig = np.tile(np.array([math.cos(0.3), math.sin(0.3)], np.float32), (sq, 64))
        dtrig = drv.upload(trig)
        drope = drv.alloc(q.nbytes)
        drv.launch("rope_3d_bwd", (nh, sq, 1), (64, 1, 1), dq_in, drope, dtrig)
        rope_g = np.empty_like(q)
        drv.dtoh(rope_g, drope)
        qr = q.reshape(sq, nh, 64, 2)
        c0, s0 = math.cos(0.3), math.sin(0.3)
        rope_ref = np.stack([qr[..., 0] * c0 + qr[..., 1] * s0, -qr[..., 0] * s0 + qr[..., 1] * c0], -1).reshape(sq, -1)
        assert np.max(np.abs(rope_g - rope_ref)) < 1e-5, "rope_3d_bwd mismatch"

        rn = rng.normal(0.0, 1.0, (4, 1536)).astype(np.float32)
        rdy = rng.normal(0.0, 1.0, (4, 1536)).astype(np.float32)
        rw = rng.uniform(0.5, 1.5, 1536).astype(np.float32)
        drn, drdy, drw, dro = drv.upload(rn), drv.upload(rdy), drv.upload(rw), drv.alloc(rn.nbytes)

        drv.launch("rmsnorm_bwd", (4, 1, 1), (256, 1, 1), drn, drdy, drw, dro)
        out_rn = np.empty_like(rn)
        drv.dtoh(out_rn, dro)
        t_x = torch.tensor(rn, requires_grad=True)
        t_w = torch.tensor(rw)
        t_y = t_x * torch.rsqrt(t_x.square().mean(-1, keepdim=True) + 1e-6) * t_w
        t_y.backward(torch.tensor(rdy))
        assert np.max(np.abs(out_rn - t_x.grad.numpy())) < 1e-4, "rmsnorm_bwd mismatch"

        drv.launch("layernorm_adaln_bwd", (4, 1, 1), (256, 1, 1), drn, drdy, drw, dro, 0, 1, 0)
        drv.dtoh(out_rn, dro)
        t_x2 = torch.tensor(rn, requires_grad=True)
        mean = t_x2.mean(-1, keepdim=True)
        var = ((t_x2 - mean) ** 2).mean(-1, keepdim=True)
        t_y2 = (t_x2 - mean) * torch.rsqrt(var + 1e-6) * (1.0 + t_w)
        t_y2.backward(torch.tensor(rdy))
        assert np.max(np.abs(out_rn - t_x2.grad.numpy())) < 1e-4, "layernorm_adaln_bwd mismatch"

        drv.launch("gate_bwd", (6, 4, 1), (256, 1, 1), drdy, drw, dro)
        drv.dtoh(out_rn, dro)
        assert np.max(np.abs(out_rn - (rdy * rw[None, :]))) < 1e-5, "gate_bwd mismatch"

        rn_gelu = rn.copy()
        rdy_gelu = rdy.copy()
        rn_gelu[0, 0], rdy_gelu[0, 0] = -12.0, 1e20
        drn_g, drdy_g = drv.upload(rn_gelu), drv.upload(rdy_gelu)
        drv.launch("gelu_tanh_bwd", (6, 4, 1), (256, 1, 1), drn_g, drdy_g, dro)
        drv.dtoh(out_rn, dro)
        t_xg = torch.tensor(rn_gelu, requires_grad=True)
        torch.nn.functional.gelu(t_xg, approximate="tanh").backward(torch.tensor(rdy_gelu))
        assert np.isfinite(out_rn).all() and abs(out_rn[0, 0]) < 1e-12, f"gelu_tanh_bwd tail={out_rn[0, 0]}"
        assert np.max(np.abs(out_rn[1:] - t_xg.grad.numpy()[1:])) < 1e-4, "gelu_tanh_bwd mismatch"

        n_el = 1024
        fx0, feps = rng.normal(0.0, 1.0, n_el).astype(np.float32), rng.normal(0.0, 1.0, n_el).astype(np.float32)
        fvel = rng.normal(0.0, 1.0, n_el).astype(np.float32)
        dfx0, dfeps, dfvel = drv.upload(fx0), drv.upload(feps), drv.upload(fvel)
        dfxt, dfdv = drv.alloc(n_el * 4), drv.alloc(n_el * 4)
        dpart, dsc_out = drv.alloc(64 * 4), drv.alloc(8)
        drv.launch("flow_xt", (4, 1, 1), (256, 1, 1), dfx0, dfeps, dfxt, n_el, fbits(0.5))
        fxt_g = np.empty(n_el, np.float32)
        drv.dtoh(fxt_g, dfxt)
        assert np.max(np.abs(fxt_g - (fx0 + 0.5 * (feps - fx0)))) < 1e-5, "flow_xt mismatch"

        drv.launch("flow_loss_bwd", (4, 1, 1), (256, 1, 1), dfx0, dfeps, dfvel, dfdv, dpart, n_el)
        fdv_g, fpart_g = np.empty(n_el, np.float32), np.empty(4, np.float32)
        drv.dtoh(fdv_g, dfdv); drv.dtoh(fpart_g, dpart)
        diff_ref = fvel - (feps - fx0)
        assert np.max(np.abs(fdv_g - (2.0 / n_el) * diff_ref)) < 1e-6, "flow_loss_bwd d_vel mismatch"
        assert abs(float(fpart_g.sum()) - float(np.mean(diff_ref ** 2))) < 1e-5, "flow_loss_bwd loss mismatch"

        drv.launch("grad_norm_part", (4, 1, 1), (256, 1, 1), dfdv, dpart, n_el)
        drv.launch("grad_norm_final", (1, 1, 1), (256, 1, 1), dpart, dsc_out, 4, 1)
        sc_g = np.empty(1, np.float32)
        drv.dtoh(sc_g, dsc_out)
        assert abs(float(sc_g[0]) - float(np.linalg.norm(fdv_g))) < 1e-5, "grad_norm mismatch"

        dm, dv = drv.alloc(n_el * 4), drv.alloc(n_el * 4)
        drv.zero(dm, n_el * 4); drv.zero(dv, n_el * 4)
        drv.launch(
            "adamw", (4, 1, 1), (256, 1, 1),
            dfx0, dfdv, dm, dv, 0, n_el,
            fbits(1e-3), fbits(0.01), fbits(1.0),
            fbits(0.9), fbits(0.999), fbits(1.0 / 0.1), fbits(1.0 / 0.001), fbits(1e-8),
        )
        w_after = np.empty(n_el, np.float32)
        drv.dtoh(w_after, dfx0)
        tp = torch.nn.Parameter(torch.tensor(fx0.copy()))
        tp.grad = torch.tensor(fdv_g.copy())
        torch.optim.AdamW([tp], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01).step()
        assert np.max(np.abs(w_after - tp.detach().numpy())) < 1e-5, "adamw mismatch"
        drv.sync()
        print("=== --verify-kernels PASSED (all 21 kernels verified) ===", flush=True)
    finally:
        drv.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--cubin", type=Path, default=Path("sm61.cubin"))
    parser.add_argument("--remote-host", default=os.getenv("WAN_REMOTE_HOST"))
    parser.add_argument("--ssh-key", default=os.getenv("WAN_SSH_KEY"))
    parser.add_argument("--ssh-timeout", type=int, default=600, help="remote CUDA command timeout in seconds")
    parser.add_argument("--ssh-bin", default=os.getenv("WAN_SSH_BIN"))
    parser.add_argument("--remote-dir", default=os.getenv("WAN_REMOTE_DIR"))
    parser.add_argument("--remote-python", default=os.getenv("WAN_REMOTE_PYTHON"))
    parser.add_argument("--wbin-name", default=os.getenv("WAN_WBIN_NAME", "wan.wbin"))
    parser.add_argument("--data-name", default=os.getenv("WAN_DATA_NAME", "train_f1.dat"))
    parser.add_argument("--bench-gemm", type=int, choices=(1, 15, 16, 17, 240, 512, 1560),
                        help="verify and benchmark rank-16 LoRA GEMMs for this sequence length")
    parser.add_argument("--verify-kernels", action="store_true")
    parser.add_argument("--verify-block0", action="store_true")
    parser.add_argument("--verify-30layer", action="store_true")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--preview-every", type=int, default=0)
    parser.add_argument("--preview-seed", type=int, default=123)
    parser.add_argument("--preview-out", type=Path, help="Last preview as raw FP32 [16,F,H,W]")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--fixed-t", type=float, default=None)
    parser.add_argument("--save", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--uefi-rng", action="store_true")
    args = parser.parse_args()

    if not (0 <= args.preview_seed <= 0xffffffff and 0 <= args.preview_every <= 0xffffffff):
        parser.error("preview seed and interval must be unsigned 32-bit integers")
    if args.preview_out and not args.preview_every:
        parser.error("--preview-out requires --preview-every N")
    if args.preview_every and args.steps <= 0:
        parser.error("--preview-every requires --steps N")
    if args.remote:
        run_remote(parser, args)
        return

    if args.bench_gemm:
        bench_gemm(args.cubin, args.bench_gemm, args.seed)
    if args.verify_kernels:
        verify_kernels_standalone(args.cubin, args.seed)
    wbin = Path(args.wbin_name)
    data = Path(args.data_name)
    if args.verify_block0:
        verify_block0_vs_pytorch(args.cubin, wbin, data, args.rank, args.alpha, args.seed)
    if args.verify_30layer:
        verify_30layer_vs_pytorch(args.cubin, wbin, data, args.rank, args.alpha, args.lr, args.wd, args.clip, args.seed)
    if args.steps > 0:
        run_training(args.cubin, wbin, data, args)
    if not (args.bench_gemm or args.verify_kernels or args.verify_block0 or args.verify_30layer or args.steps > 0):
        parser.error("specify at least one of --bench-gemm, --verify-kernels, --verify-block0, --verify-30layer, --steps N")


if __name__ == "__main__":
    main()
