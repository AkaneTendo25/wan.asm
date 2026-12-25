"""Ampere cubin structure, dispatch and numerical parity."""
import ctypes as C
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess as sp
import sys

import pytest

from test_sm61_sass import ROOT, assemble, run, _find_nvdisasm

BUILD = ROOT / "build"
SOURCE = Path("asm/gpu/sm86_kernels.asm")
KERNELS = {"gemm_nt": (1, 128), "gemm_fp16": (0, 248),
           "gemm_w8a8_nt": (3, 248), "flash_attn_fwd": (15, 226)}
ACTIVE = "sm86_sass=active"
FALLBACK = "sm86_sass=ptx_fallback"


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ampere")
    raw, symbols, elf = [folder / f"sm86.{ext}" for ext in ("bin", "map", "cubin")]
    assemble(SOURCE, raw, symbols)
    run(sys.executable, "-B", "tools/pack_cubin_sm86.py", raw, symbols, SOURCE, elf)
    assert elf.read_bytes() == (BUILD / "sm86_kernels.cubin").read_bytes()
    return raw, elf


def sections(elf):
    blob = elf.read_bytes()
    assert blob[:6] == b"\x7fELF\x02\x01"
    assert struct.unpack_from("<H", blob, 18)[0] == 190
    assert blob[48] == blob[50] == 86
    offset, = struct.unpack_from("<Q", blob, 40)
    headers = list(struct.iter_unpack("<IIQQQQIIQQ", blob[offset:]))
    start = headers[1][4]
    for idx, _, flags, _, pos, size, _, _, align, _ in headers:
        name = blob[start + idx:].split(b"\0", 1)[0].decode()
        yield name, (blob[pos:pos + size], pos, align, flags)


def test_elf(images):
    raw, elf = images
    table = dict(sections(elf))
    assert {s[6:] for s in table if s.startswith(".text.")} == KERNELS.keys()
    bodies = []
    for name in KERNELS:
        code, pos, align, flags = table[".text." + name]
        assert align == 128 and pos % 128 == 0 and len(code) % 16 == 0
        assert (flags >> 20) & 31 == 1  # SHF_BARRIERS
        exits = [i for i in range(0, len(code), 16)
                 if struct.unpack_from("<H", code, i)[0] & 0xfff == 0x94d]
        assert exits
        record = struct.pack("<HH" + "I" * len(exits), 0x1c04, 4 * len(exits), *exits)
        assert record in table[".nv.info." + name][0]  # EIATTR_EXIT_INSTR_OFFSETS
        bodies.append(code)
    assert b"".join(bodies) == raw.read_bytes()


def test_cubin_from_iterator(images):
    import pack_cubin_sm86

    binary, _ = images
    raw = binary.read_bytes()
    symbols = binary.with_suffix(".map").read_text(encoding="utf-8")
    image = pack_cubin_sm86.cubin(pack_cubin_sm86.entries(raw, symbols, SOURCE))
    assert image == (BUILD / "sm86_kernels.cubin").read_bytes()


def test_executable_image(images):
    # Decode literal runs and overlapping backreferences independently.
    data = iter((BUILD / "sm86_kernels.ptz").read_bytes())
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
    assert image == images[1].read_bytes()


def test_disassembly(images):
    tool = shutil.which(_find_nvdisasm()) or shutil.which("nvdisasm.exe")
    if not tool:
        pytest.skip("nvdisasm unavailable")

    def path(p):
        if os.name != "nt" and tool.lower().endswith(".exe"):
            return run("wslpath", "-w", p).strip()
        return p

    raw, elf = images
    flat = run(tool, "-b", "SM86", path(raw))
    listing = run(tool, "-hex", "-c", path(elf))
    for text in (flat, listing):
        assert not re.search(r"INVALID|UNKNOWN|\?", text, re.I)
        for op in ("ULDC.64", "HMMA.16816.F32", "IMMA.16832.S8.S8", "LDSM.16.M88.4",
                   "LDSM.16.MT88.4", "LDGSTS.E.BYPASS.128", "DEPBAR.LE", "MUFU.EX2",
                   "MUFU.LG2", "MUFU.RCP", "SHFL.BFLY"):
            assert op in text
    lines = {int(pc, 16): ins for pc, ins in
             re.findall(r"/\*([0-9a-f]+)\*/\s+([^;]+);", flat)}
    assert list(lines) == list(range(0, raw.stat().st_size, 16))
    pc = 0
    for name, (code, *_) in sections(elf):
        if not name.startswith(".text."):
            continue
        end = pc + len(code)
        body = listing.split(name + ":")[1].split(".section")[0]
        for high, dim in ((239, 20), (240, 21)):
            if name == ".text.gemm_fp16":
                assert f"SHF.R.U32.HI R{high}, RZ, 0x1a, R{dim}" in body
            if name in (".text.gemm_fp16", ".text.gemm_w8a8_nt"):
                assert f"IMAD.MOV.U32 R{high}, RZ, RZ, 0x0" in body
                assert re.search(rf"IADD3\.X R\d+, R{high},", body)
        labels = set(re.findall(r"^(\.\w+):", body, re.M))
        branches = 0
        for offset in range(pc, end, 16):
            if "BRA " in lines[offset]:
                target = int(lines[offset].split("BRA ")[1], 16)
                assert pc <= target < end and target % 16 == 0
                branches += 1
        targets = re.findall(r"BRA\s+.\((\.\w+)\)", body)
        assert len(targets) == branches > 0 and set(targets) <= labels
        pc = end


@pytest.fixture(scope="module")
def ampere():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 6):
        pytest.skip("requires sm_86")
    return torch


def environment(value=None):
    env = dict(os.environ)
    env.pop("WAN_GPU_PTX", None)
    if value is not None:
        env["WAN_GPU_PTX"] = value
    return env


@pytest.mark.parametrize("binary", ["wan_gpu.asm.bin", "wan_gpu.exe"])
def test_cli(ampere, binary):
    if binary.endswith(".exe") and os.name != "nt" and not shutil.which("wslpath"):
        pytest.skip("requires Windows interoperability")
    if os.name == "nt" and not binary.endswith(".exe"):
        pytest.skip("requires Linux")
    for args, value, mode in [([], None, ACTIVE), (["--ptx"], None, FALLBACK),
                              ([], "1", FALLBACK), ([], "10", ACTIVE)]:
        env = environment(value)
        if os.name != "nt" and binary.endswith(".exe"):
            env["WSLENV"] = "WAN_GPU_PTX"
        out = sp.check_output([BUILD / binary, *args, "--gpu-info"], env=env,
                              text=True, timeout=120)
        assert mode in out.splitlines(), out


def library():
    lib = C.CDLL(str(BUILD / "libwan_gpu.so"))
    lib.wan_gpu_last_jit_info.restype = C.c_char_p
    lib.wan_gpu_set_force_ptx.argtypes = [C.c_int]
    lib.wan_gpu_set_force_ptx.restype = None
    return lib


def initialize(lib, mode):
    assert lib.wan_gpu_init() == 0
    assert lib.wan_gpu_sm_version() == 86
    log = lib.wan_gpu_last_jit_info().decode()
    assert log.splitlines()[0] == mode
    for name, (idx, regs) in KERNELS.items():
        stats = []
        for attr in (1, 4, 3):
            val = C.c_int()
            assert lib.wan_gpu_kernel_attribute(idx, attr, C.byref(val)) == 0
            stats.append(val.value)
        shared, actual, local = stats
        assert local == 0
        assert f"{name} shared_bytes={shared} registers={actual} local_bytes=0" in log
        if mode == ACTIVE:
            assert actual == regs and shared == (32768 if idx == 15 else 49152)


def outputs(lib, torch):
    from test_gpu_primitives import slot

    rng = torch.Generator(device="cuda").manual_seed(813)
    result = {}

    def rand(*shape, dtype=torch.float16):
        return torch.randn(*shape, generator=rng, device="cuda", dtype=dtype)

    def launch(name, x, y, *args):
        params = (C.c_uint64 * len(args))(*map(slot, args))
        assert getattr(lib, "wan_gpu_" + name)(params, x, y, 1) == 0
        assert lib.wan_gpu_sync() == 0

    m = 136
    for kind in KERNELS:
        if kind == "flash_attn_fwd":
            for d in (64, 128):
                q, k, v = [rand(n, 3, d) for n in (71, 133, 133)]
                out, lse = torch.full_like(q, torch.nan), rand(3, 71, dtype=torch.float32)
                launch(kind, 2, 3, q, k, v, out, lse, 71, 133, 3, d, d ** -.5)
                result[kind, d, "O"] = out
                result[kind, d, "LSE"] = lse
            continue
        n, k = (256, 96) if kind == "gemm_nt" else (152, 80)
        layouts = (0, 1, 2) if kind == "gemm_fp16" else (1,)
        flags = (0, 128) if kind == "gemm_nt" else (0, 1, 2, 4, 8, 16, 32, 35, 45, 49)
        for layout in layouts:
            a = rand(m, k) * .125
            b = rand(n, k) * .125
            scales = ()
            if kind == "gemm_w8a8_nt":
                a, b = (a * 128).char(), (b * 128).char()
                scales = tuple(rand(i, dtype=torch.float32).abs() * .007 for i in (m, n))
            if layout == 0:
                b = b.T.contiguous()
            if layout == 2:
                a = a.T.contiguous()
            bias, gate = rand(2, n, dtype=torch.float32)
            residual = rand(m, n)
            for flag in flags:
                # The PTX adapter accumulates in a padded destination.
                out = rand(256 if flag == 128 else m, n,
                           dtype=torch.float32 if flag & 32 else torch.float16)
                if flag != 128:
                    out.fill_(torch.nan)
                launch("gemm_w8a8_nt" if scales else "gemm_fp16", 2, 2,
                       a, b, out, m, n, k, layout, flag, bias,
                       -.375 if flag == 128 else gate, residual, *scales)
                result[kind, layout, flag] = out[:m]
    return result


def compare_modes():
    import torch

    torch.empty(1, device="cuda")
    lib = library()
    results = {}
    for force, mode in [(0, ACTIVE), (1, FALLBACK), (0, ACTIVE)]:
        lib.wan_gpu_set_force_ptx(force)
        initialize(lib, mode)
        try:
            if mode not in results:
                results[mode] = outputs(lib, torch)
        finally:
            assert lib.wan_gpu_shutdown() == 0
    for case, actual in results[ACTIVE].items():
        tol = .0005 if actual.dtype == torch.float16 else 2e-6
        torch.testing.assert_close(actual, results[FALLBACK][case], rtol=2e-6, atol=tol,
                                   msg=lambda msg: f"{case} {msg}")


@pytest.mark.skipif(os.name == "nt", reason="Linux shared library")
def test_library(ampere):
    # /proc/self/environ reflects the initial process environment.
    sp.run([sys.executable, __file__, "compare"], env=environment(), check=True, timeout=120)
    for value, expected in [("1", FALLBACK), ("0", ACTIVE), ("", ACTIVE), ("11", ACTIVE)]:
        env = environment()
        env["OTHER_WAN_GPU_PTX"] = "1"
        # Split the target across a read boundary after a long environment.
        env["PADDING"] = ""
        size = sum(len(os.fsencode(k + "=" + v)) + 1 for k, v in env.items())
        env["PADDING"] = "x" * (32768 + (-size - 5) % 4096)
        env["WAN_GPU_PTX"] = value
        sp.run([sys.executable, __file__, expected], env=env, check=True, timeout=120)


@pytest.mark.skipif(os.name == "nt", reason="Linux executable")
def test_tiny(ampere, tmp_path):
    import export_wbin as ex
    from test_gpu_e2e import sample, EULER, check_tensor

    ex.fixtures(tmp_path)
    with pytest.MonkeyPatch.context() as env:
        env.delenv("WAN_GPU_PTX", raising=False)
        sass = sample(tmp_path, *EULER, output="sass.bin")
        env.setenv("WAN_GPU_PTX", "1")
        ptx = sample(tmp_path, *EULER, output="ptx.bin")
    # FP16 attention rounding can propagate through all four Euler steps.
    check_tensor(sass, ptx, threshold=.99999999, max_relative=1e-4)
    ampere.testing.assert_close(sass, ptx, rtol=0, atol=5e-4)


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare_modes()
    else:
        lib = library()
        initialize(lib, sys.argv[1])
        assert lib.wan_gpu_shutdown() == 0
