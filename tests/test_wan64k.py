"""Full in-memory SM120 inference bundle tests. Set WAN64K_REQUIRE_GPU=1 on an sm_120 host."""
from array import array
import wave
import ctypes as C
import math
import os
from pathlib import Path
import random
import re
import runpy
import struct
import subprocess as sp
import time

import pytest

from test_wan64k_probe import ROOT, REFERENCE, checked, compare, disassemble, nvdisasm, sections

EXE = ROOT / "build/wan64k_jit_test"
NAMES = """
gemm_fp16 flash_attn_fwd implicit layernorm_adaln_fwd wan_rmsnorm_fwd
rope_3d_fwd sinusoidal_1d patchify_conv3d unpatchify_head f16_to_f32
f32_to_f16 add_gated_residual add_residual modulate_add denoise silu_half
unpack_weights vae_latent vae_gather vae_post vae_rgb vae_clamp_rgb_y4m
quant_act_mxfp4 gemm_mxfp4_nt quant_act_mxfp8 gemm_mxfp8_nt
""".split()
SASS_BYTES = 297856
CUBIN_BYTES = 339072
MXFP8_SPECS = {
    "quant_act_mxfp8": (4, 24, 0, 0),
    "gemm_mxfp8_nt": (13, 255, 49152, 1),
}
MODULES = """
sm120_jit_core gen_gemm_fp16 cubin_elf64 ir_dit_kernels ir_taehv_kernels
gen_flash_attn gen_implicit gen_mxfp4_omma jit_bundle jit_end
""".split()


def test_hygiene():
    blob = EXE.read_bytes()
    assert blob.startswith(b"\x7fELF\x02") and blob.count(b"\x7fELF") == 1
    assert len(blob) <= 65536
    assert not any(m in blob for m in (b".version", b".target", b".entry", b"// PTX", b"UPX!"))
    dynamic = sp.check_output(["readelf", "-d", EXE], text=True)
    assert re.findall(r"NEEDED.*?\[(.*?)\]", dynamic) == ["libcuda.so.1"]
    nm = sp.check_output(["nm", "-n", str(EXE)+".o"], text=True)
    offsets = {key: int(value, 16) for value, key in
               re.findall(r"^([0-9a-f]+) [a-zA-Z] (\w+)$", nm, re.M)}
    total = 0
    for start, end in zip(MODULES, MODULES[1:]):
        sizes = [offsets[end+s]-offsets[start+s] for s in ("_text", "_rodata", "_data", "_bss")]
        assert min(sizes) >= 0
        print(start, *sizes, sum(sizes[:3]))
        total += sum(sizes[:3])
    print("jit_bytes", total)
    assert 0 < total <= 26*1024


def dump(path, gpu=False, exe=EXE):
    args = [exe, "--dump-jit-cubin", path]
    if not gpu:
        args.append("--no-gpu")
    out = sp.check_output(args, text=True, timeout=30).strip()
    print(out)
    metrics = dict(pair.split("=") for pair in out.split())
    assert int(metrics["elf_bytes"]) == exe.stat().st_size
    assert int(metrics["cubin_bytes"]) == path.stat().st_size == CUBIN_BYTES
    assert 0 < float(metrics["jit_ms"]) < 2
    assert metrics.get("cuModuleLoadData") == ("0" if gpu else None)
    image = path.read_bytes()
    code = {k[6:]: v for k, v in sections(image).items() if k.startswith(".text.")}
    assert list(code) == NAMES
    assert sum(map(len, code.values())) == int(metrics["sass_bytes"]) == SASS_BYTES
    return image


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    path = tmp_path_factory.mktemp("bundle") / "all.cubin"
    return path, dump(path)


def test_disassembly(generated):
    check_disassembly(*generated)


def check_disassembly(path, blob):
    tool = nvdisasm()

    listing = disassemble(tool, "-c", path)
    actual, expected = sections(blob), sections(REFERENCE.read_bytes())
    packer = runpy.run_path(str(ROOT / "tools/pack_cubin_sm120.py"))
    specs = {n: spec for n, *spec in packer["collect_specs"](ROOT / "asm/gpu/sm120_kernels.asm")}
    specs.update(MXFP8_SPECS)
    kernels = []
    for name in NAMES:
        key = ".text." + name
        assert key in listing
        code = actual[key]
        if key in expected and name != "quant_act_mxfp4":
            assert code == expected[key], name
        raw = path.with_name(name + ".bin")
        raw.write_bytes(code)
        decoded = disassemble(tool, "-b", "SM120", raw)
        assert "EXIT" in decoded
        if name == "quant_act_mxfp4":
            assert "F2FP.SATFINITE.E2M1" in decoded
        elif name == "gemm_mxfp4_nt":
            raw.write_bytes(expected[key])
            count = decoded.count("OMMA.SF")
            assert count == disassemble(tool, "-b", "SM120", raw).count("OMMA.SF") > 0
            print(name, "OMMA.SF", count)
        elif name == "quant_act_mxfp8":
            assert "F2FP.SATFINITE.E4M3" in decoded
        elif name == "gemm_mxfp8_nt":
            count = decoded.count("QMMA.SF.16832.F32.E4M3.E4M3.E8")
            assert count == 192, count
            print(name, "QMMA.SF", count)
        exits, shfl, bar, _ = packer["_scan_sm120_instructions"](code)
        assert bool(bar) == bool(specs[name][-1])
        kernels.append((name, *specs[name], code, exits, shfl))
        print(name, len(code), "exact SM120 OK" if key in expected else "JIT SM120 OK")
    # Also compare symbols, parameter ABI, shared sections and warp/exit records.
    assert blob == packer["cubin"](kernels)


def require_5090():
    cuda = C.CDLL("libcuda.so.1")
    dev = C.c_int()
    name = C.create_string_buffer(128)
    if cuda.cuInit(0) == 0 and cuda.cuDeviceGet(C.byref(dev), 0) == 0:
        checked(cuda.cuDeviceGetName, name, len(name), dev)
    if b"RTX 5090" not in name.value:
        if os.getenv("WAN64K_REQUIRE_GPU") == "1":
            pytest.fail(f"RTX 5090 required, got {name.value!r}")
        pytest.skip("RTX 5090 unavailable")
    print(name.value.decode())
    return cuda, dev


def test_gpu_parity(generated, tmp_path):
    cuda, dev = require_5090()
    image = dump(tmp_path / "gpu.cubin", True)
    assert image == generated[1]
    ctx = C.c_void_p()
    checked(cuda.cuCtxCreate_v2, C.byref(ctx), 0, dev)
    try:
        run_cases(cuda, image)
    finally:
        checked(cuda.cuCtxDestroy_v2, ctx)


def run_cases(cuda, image):
    modules = []
    for blob in (REFERENCE.read_bytes(), image):
        module = C.c_void_p()
        checked(cuda.cuModuleLoadData, C.byref(module), blob)
        modules.append(module)

    rng = random.Random(120)
    results = {name: [] for name in NAMES}

    def tensor(n, fmt="e"):
        return struct.pack(f"<{n}{fmt}", *(rng.uniform(-.2, .2) for _ in range(n)))

    def allocate(data):
        ptr = C.c_uint64()
        checked(cuda.cuMemAlloc_v2, C.byref(ptr), C.c_size_t(len(data)))
        checked(cuda.cuMemcpyHtoD_v2, ptr, data, C.c_size_t(len(data)))
        return ptr

    def case(name, args, outputs, threads, block=256, gy=1, jit_only=False):
        # Bytes are copied afresh for each launch, including in-place latent.
        # Distinct output poisons expose missing stores even with identical code.
        print("launch", name, flush=True)
        pairs = {i: [] for i in outputs}
        targets = [(1, modules[1])] if jit_only else list(enumerate(modules))
        for idx, module in targets:
            func = C.c_void_p()
            checked(cuda.cuModuleGetFunction, C.byref(func), module, name.encode())
            params = (C.c_uint64 * len(args))()
            buffers = {}
            for i, value in enumerate(args):
                if value is None:
                    count, fmt = outputs[i]
                    value = bytes([0x55 if idx else 0xaa]) * (count * struct.calcsize(fmt))
                if isinstance(value, tuple):
                    raw_bytes, pad = value
                    buffers[i] = allocate(bytes(pad) + raw_bytes)
                    value = buffers[i].value + pad
                elif isinstance(value, bytes):
                    buffers[i] = allocate(value)
                    value = buffers[i].value
                elif isinstance(value, float):
                    value, = struct.unpack("<I", struct.pack("<f", value))
                params[i] = value
            argv = (C.c_void_p * 1)(C.addressof(params))
            gx = (threads+block-1)//block
            checked(cuda.cuLaunchKernel, func, gx, gy, 1, block, 1, 1, 0, None, argv, None)
            for i, (count, fmt) in outputs.items():
                host = C.create_string_buffer(count*struct.calcsize(fmt))
                checked(cuda.cuMemcpyDtoH_v2, host, buffers[i], C.c_size_t(len(host)))
                assert host.raw != args[i], (name, i, "unchanged")
                pairs[i].append(host.raw)
            for ptr in buffers.values():
                checked(cuda.cuMemFree_v2, ptr)
        if jit_only:
            results[name].append((0, 1.0))
            return {i: pair[0] for i, pair in pairs.items()}
        for i, pair in pairs.items():
            results[name].append(compare(pair, outputs[i][1]))

        return {i: pair[1] for i, pair in pairs.items()}

    m, n, k = 72, 88, 64
    case("gemm_fp16", [tensor(m*k), tensor(n*k), None, m, n, k, 1, 17,
                       tensor(n, "f"), 0, tensor(m*n)], {2: (m*n, "e")}, 128, 128)
    for s, sk, h, d in [(80, 80, 2, 128), (48, 23, 2, 64)]:
        case("flash_attn_fwd", [tensor(s*h*d), tensor(sk*h*d), tensor(sk*h*d),
                                None, None, s, sk, h, d, d**-.5],
             {3: (s*h*d, "e"), 4: (s*h, "f")}, 128*math.ceil(s/64), 128, h)
    # This ABI fixes stride and spatial padding at one. Exercise borders,
    # partial tiles, different row pitches and both epilogue flags.
    for h, w, c, n, flags in [(8, 8, 32, 32, 0), (12, 14, 64, 64, 17)]:
        m, k = h*w, c*9
        case("implicit", [tensor(m*c), tensor(n*k), None, m, n, k, 1, flags,
                          tensor(n, "f"), 0, tensor(m*n), h, w, c],
             {2: (m*n, "e")}, 256, 256, math.ceil(m/128))

    m, d = 13, 128
    n = m*d
    x, y, f = tensor(n), tensor(n), tensor(n, "f")
    weight = tensor(d, "f")
    for affine, ada in [(False, False), (False, True), (True, False), (True, True)]:
        case("layernorm_adaln_fwd", [x, None, d, 1e-6,
             *([weight, tensor(d, "f")] if affine else [0, 0]),
             *([tensor(d, "f"), tensor(d, "f")] if ada else [0, 0])],
             {1: (n, "e")}, m*32, 32)
    case("wan_rmsnorm_fwd", [x, None, d, 1e-6, weight], {1: (n, "e")}, m*32, 32)
    case("rope_3d_fwd", [x, None, tensor(m*32, "d"), tensor(m*32, "d"), n//2, 2, 32],
         {1: (n, "e")}, n//2)
    case("sinusoidal_1d", [struct.pack("<3d", .125, 10., 999.), None, 128, 384],
         {1: (768, "f")}, 384)
    for name in ("patchify_conv3d", "unpatchify_head"):
        case(name, [tensor(3072), None, 3072, 3, 8, 8], {1: (3072, "e")}, 3072)
    for name, src, fmt, extra in [
        ("f16_to_f32", x, "f", []), ("f32_to_f16", f, "e", []),
        ("add_gated_residual", x, "e", [y, weight, d]), ("add_residual", x, "e", [y]),
        ("modulate_add", f, "f", [tensor(n, "f")]), ("silu_half", f, "e", []),
    ]:
        case(name, [src, None, n, *extra], {1: (n, fmt)}, n)
    for mode, noise in [(0, 0), (1, 0), (2, 0), (2, tensor(n, "f"))]:
        case("denoise", [f, tensor(n, "f"), n, tensor(n, "f") if mode else 0, None,
                         noise, 3.5, -.125, .8, mode], {0: (n, "f"), 4: (n, "f")}, n)
    case("unpack_weights", [tensor(32*64), None, 32*64, 64, 2, 0, 0],
         {1: (32*64, "e")}, 32*64)

    h, w, c = 8, 10, 32
    hw = h*w
    m = hw*2
    case("vae_latent", [tensor(m*16, "f"), None, 0, 0, m, hw, hw], {1: (hw*16, "e")}, hw*16)
    for taps, up in [(9, 0), (2, 0), (1, 1)]:
        case("vae_gather", [tensor(m*c), None, m, 0, h, w, c//8, taps, up],
             {1: (m*taps*c, "e")}, m*c//8)
    for mode in (0, 1):
        count = m*c*(mode+1)
        case("vae_post", [tensor(count), None, m, c, mode, hw], {1: (count, "e")}, count//8)
    k = c*9
    case("vae_rgb", [tensor(m*k), tensor(3*k), None, m, hw, k, 0, tensor(3, "f"), 0],
         {2: (3*m, "f")}, m*32)
    case("vae_clamp_rgb_y4m", [struct.pack(f"<{3*m}f", *(rng.random() for _ in range(3*m))),
                               None, hw//4, w, hw], {1: (m*3//2, "B")}, hw//4, gy=2)
    check_mxfp4(case, tensor)
    check_mxfp8(case, tensor)
    for name, metrics in results.items():
        assert metrics, name
        print(f"{name} max_abs_err={max(x for x, _ in metrics)} "
              f"cos_sim={min(y for _, y in metrics):.6f}")

def check_mxfp4(case, tensor):
    levels = (0., .5, 1., 1.5, 2., 3., 4., 6.)

    def quant(rows, k, src_pad=0):
        blocks = 2 * math.ceil(k / 64)
        src = tensor(rows*k)
        arg0 = (src, src_pad) if src_pad else src
        out = case("quant_act_mxfp4", [arg0, None, None, k],
                   {1: (rows*blocks*16, "B"), 2: (rows*blocks, "B")},
                   rows*256, 256, math.ceil(k/1024), jit_only=True)
        q, scales = out[1], out[2]
        # Independent CPU rounding, including negative zero and ties to even.
        values = struct.unpack(f"<{rows*k}e", src)
        matrix = []
        for r in range(rows):
            row = values[r*k:(r+1)*k] + (0.,) * (blocks*32-k)
            decoded = []
            for j in range(blocks):
                block = row[32*j:32*j+32]
                peak = max(map(abs, block))
                idx = r*blocks+j
                assert scales[idx] == 127 + (math.frexp(peak)[1]-3 if peak else 0)
                scale = math.ldexp(1., scales[idx]-127)
                for i, x in enumerate(block):
                    code = (q[16*idx+i//2] >> (4*(i % 2))) & 15
                    nearest = min(range(8), key=lambda t: (abs(abs(x)/scale-levels[t]), t % 2))
                    assert code == nearest + (8 if math.copysign(1., x) < 0 else 0)
                    decoded.append(levels[code & 7] * (-scale if code & 8 else scale))
            matrix.append(decoded[:k])
        print("CPU quant exact", rows, k)
        return q, scales, matrix

    quant(3, 32, src_pad=2)
    for m, n, k in [(19, 13, 97), (128, 128, 128), (136, 152, 192), (9, 8, 449)]:
        a, sa, x = quant(m, k)
        b, sb, w = quant(n, k)
        product = [sum(u*v for u, v in zip(row, col)) for row in x for col in w]
        bias, gate, res = tensor(n, "f"), tensor(n, "f"), tensor(m*n)
        biases = struct.unpack(f"<{n}f", bias)
        gates = struct.unpack(f"<{n}f", gate)
        residual = struct.unpack(f"<{m*n}e", res)
        cosines = []
        for flags in (0, 1, 3, 5, 9, 17, 33):
            fmt = "f" if flags & 32 else "e"
            out = case("gemm_mxfp4_nt", [a, b, None, m, n, k, 1, flags, bias, gate, res, sa, sb],
                       {2: (m*n, fmt)}, 128*math.ceil(n/128), 128, math.ceil(m/128))
            actual = struct.unpack(f"<{m*n}{fmt}", out[2])
            ref = []
            for i, value in enumerate(product):
                if flags & 1:
                    value += biases[i % n]
                if flags & 2:
                    value *= .5*(1+math.tanh(math.sqrt(2/math.pi)*(value+.044715*value**3)))
                if flags & 4:
                    value /= 1+math.exp(-value)
                if flags & 8:
                    value *= gates[i % n]
                if flags & 24:
                    value += residual[i]
                ref.append(value)
            dot = sum(u*v for u, v in zip(actual, ref))
            cos = dot / math.sqrt(sum(u*u for u in actual)*sum(v*v for v in ref))
            assert cos > .99999, (m, n, k, flags, cos)
            assert all(math.isclose(u, v, abs_tol=.001, rel_tol=.001) for u, v in zip(actual, ref))
            cosines.append(cos)
        print(f"CPU MXFP4 {m}x{n}x{k} min_cos_sim={min(cosines):.10f}")


def check_mxfp8(case, tensor):
    levels = tuple(
        (c & 7) * 2**-9 if (c >> 3) == 0 else (1 + (c & 7) / 8) * 2**((c >> 3) - 7)
        for c in range(127)
    )

    def quant(rows, k, src_pad=0):
        blocks = math.ceil(k / 32)
        src = tensor(rows * k)
        arg0 = (src, src_pad) if src_pad else src
        out = case("quant_act_mxfp8", [arg0, None, None, k],
                   {1: (rows * blocks * 32, "B"), 2: (rows * blocks, "B")},
                   rows * 256, 256, math.ceil(blocks / 32), jit_only=True)
        q, scales = out[1], out[2]
        values = struct.unpack(f"<{rows * k}e", src)
        matrix = []
        for r in range(rows):
            row = values[r * k:(r + 1) * k] + (0.,) * (blocks * 32 - k)
            decoded = []
            for j in range(blocks):
                block = row[32 * j:32 * j + 32]
                peak = max(map(abs, block))
                idx = r * blocks + j
                expected_scale = 127 + (math.ceil(math.log2(peak / 448.0)) if peak else 0)
                assert scales[idx] == expected_scale, (r, j, peak, scales[idx], expected_scale)
                scale = math.ldexp(1., scales[idx] - 127)
                for i, x in enumerate(block):
                    code = q[32 * idx + i]
                    scaled = abs(x) / scale
                    nearest = min(range(127), key=lambda t: (abs(scaled - levels[t]), t % 2))
                    expected_code = nearest + (128 if math.copysign(1., x) < 0 else 0)
                    assert code == expected_code, (r, j, i, x, scale, code, expected_code)
                    decoded.append(levels[code & 127] * (-scale if code & 128 else scale))
            matrix.append(decoded[:k])
        print("CPU MXFP8 quant exact", rows, k)
        return q, scales, matrix

    quant(3, 32, src_pad=2)
    for m, n, k, spa, spb in [(7, 9, 32, 0, 0), (17, 15, 64, 1, 0), (17, 15, 64, 0, 1), (17, 15, 96, 0, 0), (19, 13, 97, 0, 0), (128, 128, 128, 0, 0), (136, 152, 192, 0, 0), (9, 8, 449, 0, 0)]:
        a, sa, x = quant(m, k)
        b, sb, w = quant(n, k)
        product = [sum(u * v for u, v in zip(row, col)) for row in x for col in w]
        bias, gate, res = tensor(n, "f"), tensor(n, "f"), tensor(m * n)
        biases = struct.unpack(f"<{n}f", bias)
        gates = struct.unpack(f"<{n}f", gate)
        residual = struct.unpack(f"<{m * n}e", res)
        cosines = []
        sa_arg = (sa, spa) if spa else sa
        sb_arg = (sb, spb) if spb else sb
        for flags in (0, 1, 3, 5, 9, 17, 33):
            fmt = "f" if flags & 32 else "e"
            out = case("gemm_mxfp8_nt", [a, b, None, m, n, k, 1, flags, bias, gate, res, sa_arg, sb_arg],
                       {2: (m * n, fmt)}, 128 * math.ceil(n / 128), 128, math.ceil(m / 128), jit_only=True)
            actual = struct.unpack(f"<{m * n}{fmt}", out[2])
            ref = []
            for i, value in enumerate(product):
                if flags & 1:
                    value += biases[i % n]
                if flags & 2:
                    value *= .5 * (1 + math.tanh(math.sqrt(2 / math.pi) * (value + .044715 * value**3)))
                if flags & 4:
                    value /= 1 + math.exp(-value)
                if flags & 8:
                    value *= gates[i % n]
                if flags & 24:
                    value += residual[i]
                ref.append(value)
            dot = sum(u * v for u, v in zip(actual, ref))
            cos = dot / math.sqrt(sum(u * u for u in actual) * sum(v * v for v in ref))
            assert cos > .99999, (m, n, k, flags, cos)
            assert all(math.isclose(u, v, abs_tol=.001, rel_tol=.001) for u, v in zip(actual, ref))
            cosines.append(cos)
        print(f"CPU MXFP8 {m}x{n}x{k} min_cos_sim={min(cosines):.10f}")


RUNTIME = ROOT / "build/wan64k"
BASELINE = ROOT / "build/wan_gpu.asm.bin"
WEIGHTS = Path(os.getenv("WAN_WEIGHTS_DIR", ROOT / "build")).resolve()
FOX = WEIGHTS / "wan_fox_prompt.bin"
DIT = WEIGHTS / "wan_perflow_fp16.wbin"
TAE = WEIGHTS / "taew2_1.wbin"
SHAPE = ["--frames", "2", "--height", "32", "--width", "48"]
COUNT = 16 * 2 * 32 * 48
FLOW = ["--steps", "4", "--shift", "5.0"]


@pytest.mark.parametrize("option", ["--weights", "--taehv", "--dump-latent", "--dmd", "--one-step",
                                    "--mxfp4", "--mxfp8", "--probe-14b"])
def test_no_gpu_rejects_inference(option, tmp_path):
    args = [tmp_path / "latent.bin"] if option in ("--weights", "--taehv", "--dump-latent") else []
    result = sp.run([RUNTIME, "--no-gpu", option, *args], capture_output=True, timeout=5)
    assert result.returncode == 2


@pytest.mark.parametrize("args", [
    ["--weights", "unused"], ["--taehv", "unused"], ["--dump-latent", "unused"],
    ["--hud"], ["--demo"], ["--dmd"], ["--one-step"], ["--mxfp4"], ["--mxfp8"],
    ["--frames", "0"], ["--height", "3"], ["--width", "105"], ["--seed", "4294967296"],
    ["--frames", "8192", "--height", "8192", "--width", "8192"],
])
def test_probe_invalid(args):
    result = sp.run([RUNTIME, "--probe-14b", *args], capture_output=True, timeout=5)
    assert result.returncode == 2 and b"cuda_error" not in result.stdout


@pytest.mark.parametrize("args", [
    ["--no-gpu", "--mxfp4", "--dump-jit-cubin", None],
    ["--no-gpu", "--mxfp8", "--dump-jit-cubin", None],
    ["--no-gpu", "--mxfp4", "--audio-out", None],
    ["--no-gpu", "--mxfp8", "--audio-out", None],
    ["--audio-out", None, "--mxfp4"],
    ["--audio-out", None, "--mxfp8"],
    ["--hud", "--audio-out", None],
    ["--dump-jit-cubin", None, "--mxfp4"],
    ["--dump-jit-cubin", None, "--mxfp8"],
    ["--mxfp4", "--mxfp8", "--out", None],
    ["--mxfp8", "--mxfp4", "--out", None],
])
def test_invalid_args_preserve_output(tmp_path, args):
    path = tmp_path / "existing"
    sentinel = b"keep this output"
    path.write_bytes(sentinel)
    result = sp.run([RUNTIME, *(path if arg is None else arg for arg in args)],
                    capture_output=True, timeout=5)
    assert result.returncode == 2
    assert path.read_bytes() == sentinel


def test_runtime_hygiene(tmp_path):
    blob = RUNTIME.read_bytes()
    assert len(blob) <= 65536
    assert blob.startswith(b"\x7fELF\x02") and blob.count(b"\x7fELF") == 1
    assert not any(m in blob for m in (b".version", b".target", b".entry", b"// PTX", b"UPX!"))
    assert all(m not in blob for m in (b"M.K.", b"4CHN", b"5CHN"))
    dynamic = sp.check_output(["readelf", "-d", RUNTIME], text=True)
    assert re.findall(r"NEEDED.*?\[(.*?)\]", dynamic) == ["libcuda.so.1"]
    nm = sp.check_output(["nm", "-n", str(RUNTIME)+".o"], text=True)
    offsets = {key: int(value, 16) for value, key in
               re.findall(r"^([0-9a-f]+) [a-zA-Z] (\w+)$", nm, re.M)}
    modules = MODULES[:-1] + ["wan64k_main", "wan64k_dit_taehv", "wan64k_synth",
                              "wan64k_hud", "wan64k_end"]
    print("wc -c", len(blob), "module text rodata data bss")
    for start, end in zip(modules, modules[1:]):
        sizes = [offsets[end+s]-offsets[start+s] for s in ("_text", "_rodata", "_data", "_bss")]
        assert min(sizes) >= 0
        print(start, *sizes)
        if start == 'wan64k_synth':
            assert 0 < sum(sizes[:3]) <= 4608
        if start == 'wan64k_hud':
            assert all(sizes[i] > 0 for i in (0, 1, 3))
    dump(tmp_path / "runtime.cubin", exe=RUNTIME)


def test_runtime_disassembly(tmp_path):
    path = tmp_path / "runtime.cubin"
    check_disassembly(path, dump(path, exe=RUNTIME))


@pytest.fixture(scope="module")
def models():
    missing = [p.name for p in (DIT, TAE, FOX, BASELINE) if not p.is_file()]
    if missing or os.getenv("WAN64K_REQUIRE_GPU") != "1":
        if os.getenv("WAN64K_REQUIRE_GPU") == "1":
            pytest.fail(f"missing {missing}")
        pytest.skip("set WAN64K_REQUIRE_GPU=1 and WAN_WEIGHTS_DIR on an sm_120 host")


def render(folder, tag, exe, options, prompt=FOX, video=False, metrics=None):
    latent = folder / (tag + ".bin")
    movie = folder / (tag + ".y4m")
    args = [exe, "--weights", DIT, "--prompt", prompt, "--seed", "42",
            *SHAPE, *options, "--dump-latent", latent]
    if video:
        args += ["--taehv", TAE, "--out", movie]
    out = sp.check_output(args, timeout=120, text=True)
    if exe == RUNTIME:
        print(tag, out.strip())
        fields = dict(pair.split("=") for pair in out.split())
        if metrics is not None:
            metrics.update(fields)
        assert fields["cuModuleLoadData"] == "0"
        assert int(fields["elf_bytes"]) == exe.stat().st_size
        assert int(fields["sass_bytes"]) == SASS_BYTES and int(fields["cubin_bytes"]) == CUBIN_BYTES
        assert float(fields["dit_ms"]) > 0
        if video:
            assert float(fields["tae_ms"]) > 0
    data = struct.unpack(f"<{COUNT}f", latent.read_bytes())
    assert all(map(math.isfinite, data))
    return data, movie


def yuv(path):
    frame = 384 * 256 * 3 // 2
    with path.open("rb") as f:
        assert f.readline() == b"YUV4MPEG2 W384 H256 F16:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n"
        pixels = bytearray()
        for _ in range(5):
            assert f.read(6) == b"FRAME\n"
            pixels.extend(f.read(frame))
        assert not f.read(1) and len(pixels) == frame * 5
    return pixels


@pytest.mark.parametrize("mode", ["perflow", "dmd", "one-step"])
def test_runtime_parity(models, tmp_path, mode):
    options = FLOW
    if mode == "dmd":
        rng = random.Random(120)
        noise = tmp_path / "noise.bin"
        noise.write_bytes(struct.pack(f"<{COUNT}f", *(rng.gauss(0, 1) for _ in range(COUNT))))
        options = ["--noise", noise, "--timesteps", "1000,938,833,625", "--dmd"]
    elif mode == "one-step":
        options = ["--one-step"]
    video = mode != "one-step"
    a, ref = render(tmp_path, "baseline", BASELINE, options, video=video)
    if mode == "perflow":
        audio = tmp_path / "combined.wav"
        options = [*options, "--audio-out", audio, "--audio-seconds", "1"]
    b, actual = render(tmp_path, mode, RUNTIME, options, video=video)
    if mode == "perflow":
        assert rms(wav_samples(audio, 1)) > .05
    aa = sum(x*x for x in a)
    bb = sum(y*y for y in b)
    cos = sum(x*y for x, y in zip(a, b)) / math.sqrt(aa*bb)
    err = [abs(x-y) for x, y in zip(a, b)]
    rel = math.sqrt(sum(x*x for x in err)/aa)
    print(f"{mode} cos_sim={cos:.10f} rel_l2={rel:.9g} max_abs_err={max(err):.9g}")
    assert cos >= .9999
    if video:
        diff = [abs(x-y) for x, y in zip(yuv(ref), yuv(actual))]
        mse = sum(d*d for d in diff)/len(diff)
        psnr = 10*math.log10(255**2/mse) if mse else math.inf
        print(f"PSNR={psnr} max_abs_diff={max(diff)} mean_abs_diff={sum(diff)/len(diff)}")
        assert psnr >= 45


def test_runtime_mxfp4_parity(models, tmp_path):
    def cosine(a, b):
        return sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))

    outputs, mb = {}, {}
    for mode, extra, expected in (("fp16", [], 2840.506624), ("mxfp4", ["--mxfp4"], 796.029184)):
        options = FLOW + extra
        ref, movie = render(tmp_path, mode+"_base", BASELINE, options, video=True)
        fields = {}
        data, video = render(tmp_path, mode, RUNTIME, options, video=True, metrics=fields)
        assert fields["mode"] == mode
        mb[mode] = float(fields["weight_vram_mb"])
        assert mb[mode] == pytest.approx(expected, abs=.001)
        for key in ("dit_ms", "tae_ms"):
            assert 0 < float(fields[key]) < math.inf
        assert (tmp_path/f"{mode}_base.bin").read_bytes() == (tmp_path/f"{mode}.bin").read_bytes()
        assert movie.read_bytes() == video.read_bytes()
        if mode == "fp16":
            assert cosine(ref, data) == 1
        else:
            assert cosine(ref, data) >= .99999
            assert cosine(yuv(movie), yuv(video)) >= .99999
        outputs[mode] = data, yuv(video)
    assert mb["fp16"]/mb["mxfp4"] > 3.5
    (a, v), (b, w) = outputs.values()
    mse = sum((x-y)**2 for x, y in zip(v, w))/len(v)
    psnr = 10*math.log10(255**2/mse) if mse else math.inf
    cos = cosine(a, b)
    print(f"Perflow MXFP4 vs FP16 cos_sim={cos:.10f} PSNR={psnr:.4f} dB")
    # 0.997 / 40 dB compares MXFP4 SASS with MXFP4 PTX. Four RTNE steps
    # vs FP16 give ~0.844 / 20.1 dB on both runtimes at 2x32x48, seed 42.
    assert cos >= .80 and psnr >= 18.0

    options = ["--one-step", "--mxfp4"]
    ref, _ = render(tmp_path, "one_base_mx", BASELINE, options)
    mx, _ = render(tmp_path, "one_mx", RUNTIME, options)
    fp, _ = render(tmp_path, "one_fp", RUNTIME, ["--one-step"])
    parity, accuracy = cosine(ref, mx), cosine(fp, mx)
    print(f"one-step MXFP4 vs baseline MXFP4 cos_sim={parity:.10f}, vs FP16 cos_sim={accuracy:.10f}")
    assert parity >= .99999
    assert accuracy >= .90


def test_runtime_mxfp8_parity(models, tmp_path):
    def cosine(a, b):
        return sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))

    outputs, mb = {}, {}
    for mode, extra, expected in (("fp16", [], 2840.506624), ("mxfp8", ["--mxfp8"], 1492.021504)):
        fields = {}
        data, video = render(tmp_path, mode, RUNTIME, FLOW + extra, video=True, metrics=fields)
        assert fields["mode"] == mode
        mb[mode] = float(fields["weight_vram_mb"])
        assert mb[mode] == pytest.approx(expected, abs=.001)
        for key in ("dit_ms", "tae_ms"):
            assert 0 < float(fields[key]) < math.inf
        outputs[mode] = data, yuv(video)
    assert mb["fp16"] / mb["mxfp8"] > 1.9
    (a, v), (b, w) = outputs.values()
    mse = sum((x - y) ** 2 for x, y in zip(v, w)) / len(v)
    psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
    cos = cosine(a, b)
    print(f"Perflow MXFP8 vs FP16 cos_sim={cos:.10f} PSNR={psnr:.4f} dB")
    assert cos >= .95 and psnr >= 22.5

    mx8, _ = render(tmp_path, "one_mx8", RUNTIME, ["--one-step", "--mxfp8"])
    fp, _ = render(tmp_path, "one_fp", RUNTIME, ["--one-step"])
    accuracy = cosine(fp, mx8)
    print(f"one-step MXFP8 vs FP16 cos_sim={accuracy:.10f}")
    assert accuracy >= .97


def probe_vram(seq):
    # Decimal MB, packed payload plus one E8M0 byte per 32 weights.
    d, f = 5120, 13824
    matrices = 40*(8*d*d+2*d*f)
    global_matrices = d*(64+4096+d+256+d+6*d+64)
    vectors = 13*d+64+40*(6*d+4*d+2*d+9*d+f)
    common = 2*global_matrices+4*vectors
    fp, mx4, mx8 = common+2*matrices, common+matrices//32*17, common+matrices//32*33
    # Common workspace budget includes MXFP8 scratch in all totals.
    latent = 64*seq
    work = (seq*(10*d+40*4+64*16) + max(seq, 512)*(2*f+f//32*33)
            + (2*40+1)*512*d*2 + 512*4096*4 + 13*d*4 + 4*8
            + 4*(2*latent+max(128, latent)+max(512*4096, latent)))
    return dict(weights_fp16_mb=fp, weights_mxfp4_mb=mx4, weights_mxfp8_mb=mx8,
                kv_act_scratch_mb=work,
                total_fp16_mb=fp+work, total_mxfp4_mb=mx4+work, total_mxfp8_mb=mx8+work,
                headroom_32gib_mxfp4_mb=32*2**30-mx4-work,
                headroom_32gib_mxfp8_mb=32*2**30-mx8-work)


@pytest.mark.parametrize("shape", [None, (1, 32, 48)])
def test_probe_14b(shape, tmp_path):
    require_5090()
    frames, h, w = shape or (5, 60, 104)
    seq = frames*(h//2)*(w//2)
    args = [] if not shape else ["--frames", str(frames), "--height", str(h), "--width", str(w),
                                 "--seed", "42"]
    out = sp.check_output([RUNTIME, "--probe-14b", *args], cwd=tmp_path, timeout=120, text=True)
    print(out)
    header, *rows, forecast, vram, final = out.splitlines()
    assert header == (f"probe_14b frames={frames} height={h} width={w} seq={seq} "
                      "dim=5120 ffn=13824 heads=40 head_dim=128 txt_len=512")

    def numbers(line, prefix):
        assert line.startswith(prefix)
        fields = dict(item.split("=") for item in line[len(prefix):].split())
        values = {k: float(v) for k, v in fields.items()}
        assert all(map(math.isfinite, values.values()))
        return values

    stages = {}
    for row in rows:
        stage, values = row.split(" ", 1)
        assert stage.startswith("stage=")
        name = stage[6:]
        assert name not in stages
        r = stages[name] = numbers(values, "")
        assert r["fp16_ms"] > 0 and r["mxfp4_ms"] > 0 and r["speedup"] > 0
        assert r["mxfp8_ms"] > 0 and r["mxfp8_speedup"] > 0
        assert r["speedup"] == pytest.approx(r["fp16_ms"]/r["mxfp4_ms"], abs=1e-6)
        assert r["mxfp8_speedup"] == pytest.approx(r["fp16_ms"]/r["mxfp8_ms"], abs=1e-6)
        assert -1 <= r["cos_sim"] <= 1 and r["max_abs_err"] >= 0
        assert -1 <= r["mxfp8_cos_sim"] <= 1 and r["mxfp8_max_abs_err"] >= 0
        if name == "norm_rope_attn":
            assert r["quant_ms"] == 0 and 0.85 <= r["speedup"] <= 1.15 and r["cos_sim"] >= 0.99
            assert r["mxfp8_quant_ms"] == 0 and 0.85 <= r["mxfp8_speedup"] <= 1.15 and r["mxfp8_cos_sim"] >= 0.99
        elif name in ("self_k", "self_v"):
            assert r["cos_sim"] >= .99
            assert r["mxfp8_cos_sim"] >= .995
            assert r["quant_ms"] == 0 and r["mxfp8_quant_ms"] == 0
        else:
            assert r["cos_sim"] >= .99
            assert r["mxfp8_cos_sim"] >= .995
            assert 0 < r["quant_ms"] < r["mxfp4_ms"]
            assert 0 < r["mxfp8_quant_ms"] < r["mxfp8_ms"]
    assert set(stages) == set("self_q self_k self_v self_o cross_q cross_kv cross_o "
                              "ffn_up ffn_down norm_rope_attn block_total".split())
    total = stages["block_total"]
    assert total["quant_ms"] == pytest.approx(sum(r["quant_ms"] for n, r in stages.items()
                                                 if n != "block_total"))
    assert total["mxfp8_quant_ms"] == pytest.approx(sum(r["mxfp8_quant_ms"] for n, r in stages.items()
                                                        if n != "block_total"))
    fc = numbers(forecast, "forecast_14b ")
    assert (fc["layers"], fc["steps"], fc["cross_kv_per_step"]) == (40, 4, 1)
    assert fc["speedup"] == total["speedup"]
    assert fc["mxfp8_speedup"] == total["mxfp8_speedup"]
    for key in ("fp16_ms", "mxfp4_ms", "mxfp8_ms"):
        assert fc["step_"+key] == pytest.approx(40*total[key])
        assert fc["dit4_"+key] == pytest.approx(160*total[key])
    memory = numbers(vram, "vram_14b ")
    for key, size in probe_vram(seq).items():
        assert round(memory[key]*1_000_000) == size
    assert memory["headroom_32gib_mxfp4_mb"] > 20_000
    assert memory["headroom_32gib_mxfp8_mb"] > 14_000
    assert final.endswith(" mode=probe14b")
    jit = numbers(final.removesuffix(" mode=probe14b"), "")
    assert jit["elf_bytes"] == RUNTIME.stat().st_size and jit["cuModuleLoadData"] == 0
    assert jit["sass_bytes"] == SASS_BYTES and jit["cubin_bytes"] == CUBIN_BYTES and jit["jit_ms"] > 0


def test_runtime_slerp(models, tmp_path):
    other = tmp_path / "other.bin"
    raw = FOX.read_bytes()
    other.write_bytes(raw[16384:] + raw[:16384])

    def sample(tag, prompt=FOX, *extra):
        return render(tmp_path, tag, RUNTIME, [*FLOW, *extra], prompt)[0]

    a, b = sample("A"), sample("B", other)
    assert a != b
    start, mid, end = [sample(t, FOX, "--prompt2", other, "--morph", t)
                       for t in ("0.0", "0.5", "1.0")]
    assert start == a and end == b
    assert mid != a and mid != b
    print("SLERP endpoints exact, midpoint finite and distinct")


def wav_samples(path, seconds):
    with wave.open(str(path)) as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()) == (
            2, 2, 44100, seconds * 44100)
        data = array("h", f.readframes(f.getnframes()))
    assert len(data) == 88200 * seconds
    assert path.stat().st_size == 44 + 2 * len(data)
    return data


def check_hud(folder, *args, offline=False):
    movie, audio = folder / "hud.y4m", folder / "hud.wav"
    start = time.perf_counter()
    metrics = sp.check_output([RUNTIME, *args, "--audio-seconds", "2",
                               "--out", movie, "--audio-out", audio], timeout=120, text=True)
    print(args[0], "32 frames %.6fs" % (time.perf_counter() - start), metrics.strip())
    assert rms(wav_samples(audio, 2)) > .05
    left, right = [], []
    with movie.open("rb") as f:
        assert f.readline() == b"YUV4MPEG2 W1280 H720 F16:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n"
        for i in range(32):
            assert f.read(6) == b"FRAME\n"
            for pitch, rows, blank in [(1280, 720, 16), (640, 360, 128), (640, 360, 128)]:
                plane = f.read(pitch * rows)
                assert len(plane) == pitch * rows
                edge = pitch * 3 // 4
                if offline:
                    expected = bytes([blank]) * edge
                    assert all(plane[j:j+edge] == expected for j in range(0, len(plane), pitch))
                if pitch == 1280 and i in (0, 15, 31):
                    left.append(b"".join(plane[j:j+edge:4] for j in range(0, len(plane), 4*pitch)))
                    right.append(b"".join(plane[j+edge:j+pitch] for j in range(0, len(plane), pitch)))
        assert not f.read(1)
    # Check each widget separately so a moving frame number cannot pass alone.
    for top, bottom in [(180, 398), (426, 532), (544, 710)]:
        regions = [p[top*320:bottom*320] for p in right]
        assert all(max(p) - min(p) > 100 for p in regions)
        assert all(sum(x != y for x, y in zip(a, b)) > 250
                   for a, b in zip(regions, regions[1:]))
    if not offline:
        for p in left:
            mean = sum(p) / len(p)
            assert sum((v-mean)**2 for v in p) / len(p) > 15**2
        assert all(sum(abs(x-y) for x, y in zip(a, b)) > 5 * len(a)
                   for a, b in zip(left, left[1:]))


def test_hud_offline_y4m(tmp_path):
    check_hud(tmp_path, "--no-gpu", "--hud", offline=True)


@pytest.mark.parametrize("extra", [[], ["--mxfp8"]])
def test_demo_hud_gpu(models, tmp_path, extra):
    other = tmp_path / "shifted_prompt.bin"
    raw = FOX.read_bytes()
    other.write_bytes(raw[16384:] + raw[:16384])
    check_hud(tmp_path, "--demo", "--weights", DIT, "--taehv", TAE, "--prompt", FOX,
              "--prompt2", other, "--frames", "2", "--height", "36", "--width", "48",
              *FLOW, "--seed", "42", *extra)


def rms(data):
    return math.sqrt(sum(x*x for x in data) / len(data)) / 32768


def synth(path, *args, exe=RUNTIME):
    return sp.run([exe, "--no-gpu", "--audio-out", path, *args],
                  capture_output=True, timeout=15)


def test_synth_procedural_wav(tmp_path):
    path = tmp_path / "proc.wav"
    synth(path).check_returncode()
    x = wav_samples(path, 20)
    level = rms(x)
    peak = max(map(abs, x)) / 32768
    clip = sum(abs(v) >= 32767 for v in x) / len(x)
    stereo = rms([a-b for a, b in zip(x[::2], x[1::2])])
    acts = [rms(x[i:i+441000]) for i in range(0, len(x), 441000)]
    print(f"20s rms={level:.6f} peak={peak:.6f} clip={clip:.6%} L-R={stereo:.6f}",
          "acts", *(round(v, 6) for v in acts))
    assert 0.05 <= level <= 0.65 and peak < 1 and clip < .001 and stereo > .02
    assert acts[2] > acts[0] * 1.1

    # 10 ms stereo RMS envelope, normalized autocorrelation at 90..180 BPM.
    env = [rms(x[i:i+882]) for i in range(0, len(x), 882)]
    mean = sum(env) / len(env)
    env = [v-mean for v in env]

    def corr(k):
        a, b = env[:-k], env[k:]
        return sum(u*v for u, v in zip(a, b)) / math.sqrt(
            sum(u*u for u in a) * sum(v*v for v in b))

    strength, lag = max((corr(k), k) for k in range(34, 67))
    print(f"BPM={6000/lag:.4f} lag={lag*10}ms corr={strength:.6f}")
    assert abs(6000/lag-128) <= 2.5 and strength > .5
    synth(path, "--audio-seconds", "4").check_returncode()
    assert wav_samples(path, 4)[:88200] == x[:88200]
    sp.run([RUNTIME, "--audio-out", path, "--audio-seconds", "1"], check=True,
           capture_output=True, timeout=15)
    assert wav_samples(path, 1)[:44100] == x[:44100]
    for bad in ("0", "121", "-1", "1.5", "4294967296"):
        assert synth(path, "--audio-seconds", bad).returncode > 0


def tracker_song():
    data = bytearray(1084 + 1024)
    struct.pack_into(">HBBHH", data, 42, 32, 0, 48, 0, 32)
    data[950] = 1
    data[1080:] = b"M.K." + bytes(1024)
    for row in range(0, 64, 4):
        for ch, period in enumerate((428, 339, 285, 214)):
            struct.pack_into(">HH", data, 1084+row*16+4*ch, period, 0x1000)
    data.extend(round(110*math.sin(math.tau*i/64)) & 255 for i in range(64))
    return data


def test_synth_music_mod_override(tmp_path):
    path, mod = tmp_path / "music.wav", tmp_path / "song.mod"
    song = tracker_song()
    mod.write_bytes(song)
    args = ["--audio-seconds", "2"]
    synth(path, *args).check_returncode()
    proc = wav_samples(path, 2)
    synth(path, *args, "--music", mod).check_returncode()
    x = wav_samples(path, 2)
    print(f"MOD rms={rms(x):.6f} peak={max(map(abs, x))/32768:.6f}")
    assert x != proc and rms(x) > .05 and max(map(abs, x)) < 32767
    cut = song.copy()
    for ch in range(4):
        struct.pack_into(">H", cut, 1084 + 4*ch + 2, 0x1EC0)
    mod.write_bytes(cut)
    synth(path, *args, "--music", mod).check_returncode()
    y = wav_samples(path, 2)
    tick = 2 * 882  # Stereo samples in 20 ms at 125 BPM.
    assert not any(y[:tick])
    assert any(y[tick:])  # Later notes still play.
    invalid = [song[:500], song[:-1], song[:1800]]
    for offset, value in [(1080, 0), (950, 0), (950, 129), (952, 1),
                          (952, 255), (49, 33), (45, 65), (1084, 32)]:
        bad = song.copy()
        bad[offset] = value
        invalid.append(bad)
    for bad in invalid:
        mod.write_bytes(bad)
        assert synth(path, *args, "--music", mod).returncode == 2
    print(len(invalid), "invalid MOD inputs exited via fatal")


def test_synth_telemetry(tmp_path):
    # Instrument a private build at the WAV call site. No release dump switch.
    src = (ROOT / "asm/gpu/jit/wan64k_main.asm").read_text()
    hook = """
 call wan64k_write_wav
 mov edi,2
 mov esi,synth_telem
 mov edx,[synth_telem_count]
 shl edx,5
 call write_all
"""
    main = tmp_path / "inspect.asm"
    main.write_text(src.replace(" call wan64k_write_wav", hook))
    obj, exe = tmp_path / "inspect.o", tmp_path / "inspect"
    sp.run(["nasm", "-f", "elf64", "-Iasm/", main, "-o", obj], cwd=ROOT, check=True)
    wsl = "/usr/lib/wsl/lib"
    libs = ["-L" + wsl, "-rpath", wsl] if Path(wsl).exists() else []
    sp.run(["ld", "-dynamic-linker", "/lib64/ld-linux-x86-64.so.2", "-o", exe,
            obj, *libs, "--no-as-needed", "-lcuda"], check=True)
    path, mod = tmp_path / "inspect.wav", tmp_path / "inspect.mod"
    song = tracker_song()
    # F96 changes the tracker clock to 150 BPM (735 samples per tick).
    song[1086:1088] = bytes((0x1f, 150))
    mod.write_bytes(song)
    for seconds, args in [(20, []), (2, ["--music", mod]), (120, [])]:
        p = synth(path, "--audio-seconds", str(seconds), *args, exe=exe)
        p.check_returncode()
        rows = list(struct.iter_unpack("<8f", p.stderr))
        assert len(rows) == 16*seconds
        x = wav_samples(path, seconds)
        for i, row in enumerate(rows):
            assert all(0 <= v <= 1 for v in (*row[:6], row[7]))
            assert row[6] == min(i//80, 3)
            a, b = ((j*44100+15)//16 for j in (i, i+1))
            assert row[7] == pytest.approx(rms(x[2*a:2*b]), abs=2e-6)
            assert row[5] < 1
            if args:
                assert row[5] == pytest.approx((b % 17640)/17640, abs=1e-6)
            else:
                assert row[5] == pytest.approx((b*32 % 661500)/661500, abs=1e-6)
        assert all(max(col) > .05 for col in list(zip(*rows))[:4])
        if seconds == 20:
            for k in (0, 4):
                hits = [i for i, row in enumerate(rows) if row[k] > .75
                        and (not i or rows[i-1][k] <= .75)]
                assert hits == [int(7.5*j) for j in range(41)]
            print("HUD 320 frames, 41 kick attacks on grid")
        print("HUD", len(rows), "frames, ranges and PCM RMS OK")
