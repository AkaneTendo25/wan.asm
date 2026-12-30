"""Blackwell (sm_120) cubin structure, dispatch, nvdisasm and runtime parity."""
import ctypes as C
import importlib.util
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess as sp
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
SOURCE = Path("asm/gpu/sm120_kernels.asm")
sys.path.insert(0, str(ROOT / "tools"))
import pack_cubin_sm120 as pk

ACTIVE = "sm120_sass=active"
FALLBACK = "sm120_sass=ptx_fallback"

EXPECTED_KERNELS = {
    # GEMM FP32 / FP16 / W8A8
    "gemm_fp16", "gemm_nt", "quant_act_per_row_s8", "gemm_w8a8_nt",
    # Blackwell MXFP4
    "quant_act_mxfp4", "gemm_mxfp4_nt",
    "quant_act_nvfp4", "quant_grad_nvfp4_sr", "gemm_nvfp4_nt", "repack_nvfp4_t",
    # Flash & SageAttention
    "flash_attn_fwd", "smooth_k", "sage_quant", "sage_attn_fwd",
    # Norms, RoPE, implicit, LoRA pack
    "layernorm_adaln_fwd", "wan_rmsnorm_fwd", "rope_3d_fwd", "sinusoidal_1d",
    "patchify_conv3d", "unpatchify_head", "f16_to_f32", "f32_to_f16",
    "add_gated_residual", "add_residual", "modulate_add", "implicit", "lora_pack",
    # Training
    "lora_hot_merge_fp16", "grad_l2_norm_reduce", "flow_matching_loss_bwd",
    "train_mix", "train_small", "adamw_step_fp32", "wan_rmsnorm_bwd",
    "layernorm_adaln_bwd", "gelu_tanh_bwd", "silu_bwd", "rope_3d_bwd",
    "unpatchify_head_bwd", "flash_delta", "flash_dq", "flash_dkv",
    # Sampling & 3D VAE
    "cast_weights", "unpack_weights", "denoise", "delta_cache", "silu_half",
    "vae_latent", "vae_gather", "vae_post", "vae_norm", "vae_softmax",
    "vae_rgb", "vae_clamp_rgb_y4m", "vae_encode",
}


def find_nvdisasm():
    candidates = [
        os.environ.get("NVDISASM"),
        shutil.which("nvdisasm"),
        shutil.which("nvdisasm.exe"),
    ]
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(str(Path(cuda_path) / "bin" / ("nvdisasm.exe" if os.name == "nt" else "nvdisasm")))
    candidates.extend([
        "/usr/local/cuda/bin/nvdisasm",
        "/opt/cuda-13.0/bin/nvdisasm",
    ])
    spec = importlib.util.find_spec("triton")
    if spec and spec.origin:
        candidates.append(str(Path(spec.origin).parent / "backends/nvidia/bin/nvdisasm"))
    seen = set()
    for cand in candidates:
        if not cand or cand in seen or not Path(cand).is_file():
            continue
        seen.add(cand)
        try:
            hlp = sp.run([str(cand), "--help"], capture_output=True, text=True, timeout=10)
            if "SM120" in (hlp.stdout + hlp.stderr):
                return str(cand)
        except OSError:
            continue
    return None


def sections(elf: Path):
    blob = elf.read_bytes()
    assert blob[:6] == b"\x7fELF\x02\x01"
    assert struct.unpack_from("<H", blob, 18)[0] == 190
    assert blob[48] == blob[50] == 120
    offset, = struct.unpack_from("<Q", blob, 40)
    headers = list(struct.iter_unpack("<IIQQQQIIQQ", blob[offset:]))
    start = headers[1][4]
    for idx, _, flags, _, pos, size, _, _, align, _ in headers:
        name = blob[start + idx:].split(b"\0", 1)[0].decode()
        yield name, (blob[pos:pos + size], pos, align, flags)


def test_elf_and_ptz():
    cubin = BUILD / "sm120_kernels.cubin"
    ptz = BUILD / "sm120_kernels.ptz"
    assert cubin.is_file(), f"missing {cubin}"
    assert ptz.is_file(), f"missing {ptz}"
    nasm = shutil.which("nasm")
    if nasm:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            raw, sym, elf = d / "sm120.bin", d / "sm120.map", d / "sm120.cubin"
            sp.run(
                [nasm, "-f", "bin", f"-I{ROOT / 'asm'}/", "-Werror",
                 f"-DMAPFILE={sym}", str(ROOT / SOURCE), "-o", str(raw)],
                check=True,
            )
            kernels = list(pk.entries(raw.read_bytes(), sym.read_text(encoding="utf-8"), ROOT / SOURCE))
            elf.write_bytes(pk.cubin(kernels))
            assert elf.read_bytes() == cubin.read_bytes(), "build/sm120_kernels.cubin out of date"

    table = dict(sections(cubin))
    found = {s[6:] for s in table if s.startswith(".text.")}
    source = (ROOT / "asm/gpu_core.asm").read_text()
    eager, optional = source.split("%assign eager_modules nm")
    modules = re.findall(r"^module (\w+),[01],1$", source, re.M)
    assert len(modules) == len(set(modules)) == 14
    assert source.count("\nmodule ") == 15
    assert eager.count("\nmodule ") == 12 and modules[-2:] == ["gemm_mxfp4_sm120", "gemm_nvfp4_sm120"]
    assert "module gemm_mxfp4_sm120,0,1" in optional
    assert "module gemm_nvfp4_sm120,0,1" in optional
    assert "module xray" in optional and "module xray" not in eager
    names = re.findall(r"^kernel (\w+),\d+,[01],1$", source, re.M)
    assert len(names) == len(found) == 55
    assert source.count("\nkernel ") == 58
    assert set(names) == found
    assert found == EXPECTED_KERNELS, f"diff={found ^ EXPECTED_KERNELS}"
    for name in EXPECTED_KERNELS:
        code, pos, align, _ = table[".text." + name]
        assert align == 128 and pos % 128 == 0 and len(code) % 16 == 0
        exits = [i for i in range(0, len(code), 16)
                 if struct.unpack_from("<H", code, i)[0] & 0xfff == 0x94d]
        assert exits, f"no EXIT in {name}"
        record = struct.pack("<HH" + "I" * len(exits), 0x1c04, 4 * len(exits), *exits)
        assert record in table[".nv.info." + name][0], f"missing EIATTR_EXIT_INSTR_OFFSETS in {name}"

    if ptz.is_file():
        data = iter(ptz.read_bytes())
        planes = bytearray()
        while n := next(data):
            if n < 128:
                planes.extend(next(data) for _ in range(n))
            else:
                distance = next(data) + 256 * next(data)
                assert 0 < distance <= len(planes)
                for _ in range(n - 124):
                    planes.append(planes[-distance])
        image = bytearray(len(planes))
        stride = len(image) // 16
        for i in range(16):
            image[i::16] = planes[i * stride:(i + 1) * stride]
        assert image == cubin.read_bytes(), "sm120_kernels.ptz mismatch"
    print(f"ELF_PTZ_OK: {len(found)} kernels verified")


def test_disassembly():
    tool = find_nvdisasm()
    if not tool:
        print("SKIP nvdisasm: unavailable")
        return
    cubin = BUILD / "sm120_kernels.cubin"
    proc = sp.run([tool, "-hex", "-c", str(cubin)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    bad = [ln for ln in proc.stdout.splitlines() if re.search(r"INVALID|UNKNOWN|\?|\b(?:LDL|STL)\b", ln, re.I)]
    assert not bad, f"nvdisasm bad instructions:\n" + "\n".join(bad[:20])
    for op in ("LDCU.64", "HMMA.16816.F32", "IMMA.16832.S8.S8", "OMMA.SF.16864.F32.E2M1.E2M1.E8",
               "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X", "REDG.E.MAX.STRONG.GPU",
               "F2FP.F16.E4M3.UNPACK_B", "F2FP.F16.E2M1.UNPACK_B",
               "F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C", "LDSM.16.M88.4", "LDSM.16.MT88.4",
               "LDGSTS.E.BYPASS.128", "DEPBAR.LE", "MUFU.EX2", "MUFU.RCP", "SHFL.BFLY",
               "F2IP.U8.F32.NTZ", "HMNMX2", "DFMA"):
        assert op in proc.stdout, f"missing opcode {op}"
    print("NVDISASM_SM120_OK: 0 bad instructions, all required opcodes present")


def test_sm120_runtime_dispatch():
    so = BUILD / "libwan_gpu.so"
    exe = BUILD / "wan_gpu.asm.bin"
    if os.name == "nt" or not so.is_file() or not exe.is_file():
        print("SKIP runtime dispatch: requires Linux build")
        return
    try:
        cu = C.CDLL("libcuda.so.1")
    except OSError:
        print("SKIP runtime dispatch: no libcuda")
        return
    if cu.cuInit(0) != 0:
        return
    dev = C.c_int()
    if cu.cuDeviceGet(C.byref(dev), 0) != 0:
        return
    maj, mn = C.c_int(), C.c_int()
    cu.cuDeviceGetAttribute(C.byref(maj), 75, dev)
    cu.cuDeviceGetAttribute(C.byref(mn), 76, dev)
    if maj.value * 10 + mn.value != 120:
        print(f"SKIP runtime dispatch on sm_{maj.value}{mn.value}")
        return

    env = dict(os.environ)
    env.pop("WAN_GPU_PTX", None)
    out_def = sp.check_output([str(exe), "--gpu-info"], env=env, text=True)
    assert ACTIVE in out_def, out_def
    out_flag = sp.check_output([str(exe), "--ptx", "--gpu-info"], env=env, text=True)
    assert FALLBACK in out_flag, out_flag
    out_env = sp.check_output([str(exe), "--gpu-info"], env={**env, "WAN_GPU_PTX": "1"}, text=True)
    assert FALLBACK in out_env, out_env

    lib = C.CDLL(str(so))
    lib.wan_gpu_last_jit_info.restype = C.c_char_p
    assert lib.wan_gpu_init() == 0
    try:
        assert lib.wan_gpu_sm_version() == 120
        info = lib.wan_gpu_last_jit_info().decode()
        assert ACTIVE in info, info
        assert lib.wan_gpu_ptx_modules_loaded() == 0
        # Verify zero PTX JIT logs for the optional MXFP4 module
        assert "quant_act_mxfp4 shared_bytes=" not in info
        assert lib.wan_gpu_load_mxfp4() == 0
        assert lib.wan_gpu_load_mxfp4() == 0  # idempotent
        assert lib.wan_gpu_ptx_modules_loaded() == 0
        assert lib.wan_gpu_load_nvfp4() == lib.wan_gpu_load_nvfp4() == 0
        assert lib.wan_gpu_ptx_modules_loaded() == 0
        # Check all 55 kernels (49 eager + 6 optional) have local_bytes == 0
        for idx in range(55):
            local = C.c_int(-1)
            assert lib.wan_gpu_kernel_attribute(idx, 3, C.byref(local)) == 0
            assert local.value == 0, f"kernel {idx} local_bytes={local.value}"
    finally:
        assert lib.wan_gpu_shutdown() == 0
    print("RUNTIME_DISPATCH_SM120_OK: active/ptx/env + 55/55 kernels local_bytes=0")


if __name__ == "__main__":
    test_elf_and_ptz()
    test_disassembly()
    test_sm120_runtime_dispatch()
    print("TEST_SM120_SASS_ALL_PASS")
