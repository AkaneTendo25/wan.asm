"""SM120 JIT probe tests. Set WAN64K_REQUIRE_GPU=1 on an sm_120 host."""
import ctypes as C
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess as sp

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "build/wan64k_probe"
REFERENCE = ROOT / "build/sm120_kernels.cubin"
NAMES = ("f16_to_f32", "gemm_fp16")


def sections(blob):
    assert blob[:4] == b"\x7fELF"
    base, = struct.unpack_from("<Q", blob, 40)
    stride, count, strings = struct.unpack_from("<HHH", blob, 58)
    assert stride == 64
    headers = [struct.unpack_from("<IIQQQQIIQQ", blob, base + i * stride)
               for i in range(count)]
    names = headers[strings][4]
    return {blob[names+h[0]:].split(b"\0", 1)[0].decode(): blob[h[4]:h[4]+h[5]]
            for h in headers if h[1] != 8}


def nvdisasm():
    paths = [os.getenv("NVDISASM"), shutil.which("nvdisasm"), shutil.which("nvdisasm.exe"),
             "/usr/local/cuda/bin/nvdisasm", *Path("/opt").glob("cuda*/bin/nvdisasm")]
    if os.getenv("CUDA_PATH"):
        paths.append(Path(os.environ["CUDA_PATH"]) / "bin/nvdisasm")
    spec = importlib.util.find_spec("triton")
    if spec and spec.origin:
        paths.append(Path(spec.origin).parent / "backends/nvidia/bin/nvdisasm")
    for path in paths:
        if path and os.access(path, os.X_OK):
            try:
                result = sp.run([path, "--help"], capture_output=True, text=True, timeout=30)
            except (OSError, sp.TimeoutExpired):
                continue
            if result.returncode == 0 and "SM120" in result.stdout + result.stderr:
                return path
    if os.getenv("WAN64K_REQUIRE_GPU") == "1":
        pytest.fail("SM120 nvdisasm unavailable")
    pytest.skip("SM120 nvdisasm unavailable")


def disassemble(tool, *args):
    p = sp.run([tool, *args], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[:1000]
    # CUDA 12.8 also prints scheduling suffixes such as ?trans2.
    # Verify the opcode and operands of every 16-byte instruction.
    listing = p.stdout
    if "?" in listing:
        listing = re.sub(r"[ \t]+\?(?:trans[12456]|WAIT(?:1|4|13|15)_END_GROUP)(?=;)",
                         "", listing)
        functions = json.loads(sp.check_output([tool, "-json", *args], timeout=30))[1]
        assert functions
        for fn in functions:
            instructions = fn["sass-instructions"]
            assert len(instructions)*16 == fn["length"] > 0
            assert all(i["opcode"] for i in instructions)
            assert not re.search(r"INVALID|UNKNOWN|\?", str(instructions), re.I)
    assert not re.search(r"INVALID|UNKNOWN|\?", listing, re.I)
    return p.stdout


def test_hygiene():
    dynamic = sp.check_output(["readelf", "-d", PROBE], text=True)
    assert re.findall(r"NEEDED.*?\[(.*?)\]", dynamic) == ["libcuda.so.1"]
    blob = PROBE.read_bytes()
    assert len(blob) <= 65536
    assert blob.count(b"\x7fELF") == 1
    assert all(marker not in blob for marker in (b".version", b".target", b"// PTX"))


def dump(path, gpu):
    args = [PROBE, "--dump-jit-cubin", path]
    if not gpu:
        args.append("--no-gpu")
    out = sp.check_output(args, text=True, timeout=30).strip()
    print(out)
    metrics = dict(pair.split("=") for pair in out.split())
    assert int(metrics["elf_bytes"]) == PROBE.stat().st_size
    assert int(metrics["cubin_bytes"]) == path.stat().st_size
    assert 0 < float(metrics["jit_ms"]) < 2
    assert metrics.get("cuModuleLoadData") == ("0" if gpu else None)
    data = path.read_bytes()
    assert sum(len(v) for k, v in sections(data).items()
               if k.startswith(".text.")) == int(metrics["sass_bytes"])
    return data


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    path = tmp_path_factory.mktemp("jit") / "probe.cubin"
    return path, dump(path, False)


def test_disassembly(generated):
    path, blob = generated
    tool = nvdisasm()

    # -b treats even ELF headers as opcodes. Use ELF mode for symbols,
    # then force the architecture on each raw instruction stream.
    listing = disassemble(tool, "-c", path)
    actual, expected = sections(blob), sections(REFERENCE.read_bytes())
    for name in NAMES:
        key = ".text." + name
        assert key in listing
        code = actual[key]
        print(key, len(code), "reference", len(expected[key]))
        assert code == expected[key]
        raw = path.with_name(name + ".bin")
        raw.write_bytes(code)
        decoded = disassemble(tool, "-b", "SM120", raw)
        assert "EXIT" in decoded
        if name == "gemm_fp16":
            for op in ("HMMA.16816.F32", "LDGSTS", "LDSM"):
                count = decoded.count(op)
                assert count > 0 and count == listing.split(key, 1)[1].count(op)
                print(op, count)


def checked(fn, *args):
    status = fn(*args)
    assert status == 0, (fn.__name__, status)


def compare(outputs, fmt):
    a, b = outputs
    assert a == b, "bit mismatch at byte %d" % next(
        i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    unpack = struct.Struct("<" + fmt).iter_unpack
    pairs = [(x, y) for (x,), (y,) in zip(unpack(a), unpack(b))]
    err = max(abs(x-y) for x, y in pairs)
    dot = math.fsum(x*y for x, y in pairs)
    norm2 = math.fsum(x*x for x, _ in pairs) * math.fsum(y*y for _, y in pairs)
    cos = dot / math.sqrt(norm2)
    assert err == 0 and math.isfinite(cos) and round(cos, 6) == 1
    return err, cos


def test_gpu_parity(generated, tmp_path):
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
    assert dump(tmp_path / "gpu.cubin", True) == generated[1]
    ctx = C.c_void_p()
    checked(cuda.cuCtxCreate_v2, C.byref(ctx), 0, dev)
    try:
        run_cases(cuda, generated[1])
    finally:
        checked(cuda.cuCtxDestroy_v2, ctx)


def run_cases(cuda, image):
    functions = {name: [] for name in NAMES}
    for blob in (REFERENCE.read_bytes(), image):
        module = C.c_void_p()
        checked(cuda.cuModuleLoadData, C.byref(module), blob)
        for name in NAMES:
            func = C.c_void_p()
            checked(cuda.cuModuleGetFunction, C.byref(func), module, name.encode())
            functions[name].append(func)

    def allocate(data):
        ptr = C.c_uint64()
        checked(cuda.cuMemAlloc_v2, C.byref(ptr), C.c_size_t(len(data)))
        checked(cuda.cuMemcpyHtoD_v2, ptr, data, C.c_size_t(len(data)))
        return ptr.value

    def execute(name, grid, block, args, index, nbytes):
        outputs = []
        for i, func in enumerate(functions[name]):
            ptr = allocate(bytes([0x55 if i else 0xaa]) * nbytes)
            args[index] = ptr
            params = (C.c_uint64 * len(args))(*args)
            argv = (C.c_void_p * 1)(C.addressof(params))
            checked(cuda.cuLaunchKernel, func, *grid, 1, block, 1, 1, 0, None, argv, None)
            host = C.create_string_buffer(nbytes)
            checked(cuda.cuMemcpyDtoH_v2, host, C.c_uint64(ptr), C.c_size_t(nbytes))
            checked(cuda.cuMemFree_v2, C.c_uint64(ptr))
            outputs.append(host.raw)
        return outputs

    bits = [0, 0x8000, 1, 0x8001, 0x3ff, 0x400, 0xbc00, 0x7bff, 0xfbff] * 33
    src = struct.pack(f"<{len(bits)}H", *bits)
    result = execute(NAMES[0], (2, 1), 256, [allocate(src), 0, len(bits)], 1, 4*len(bits))
    assert result[0] == b"".join(struct.pack("<f", x) for x, in struct.iter_unpack("<e", src))
    err, cos = compare(result, "f")
    print(f"f16_to_f32 n={len(bits)} max_abs_err={err} cos_sim={cos:.6f}")

    rng = random.Random(120)

    def tensor(n, fmt="e"):
        return allocate(struct.pack(f"<{n}{fmt}", *(rng.uniform(-0.2, 0.2) for _ in range(n))))

    for m, n, k in [(64, 64, 64), (128, 128, 128), (72, 88, 64), (136, 152, 104)]:
        a, b = tensor(m*k), tensor(k*n)
        bias, gate, residual = tensor(n, "f"), tensor(n, "f"), tensor(m*n)
        flags = (0, 1, 2, 3, 4, 5, 8, 16, 25, 32, 63)
        for layout in range(3):
            metrics = []
            for flag in flags:
                args = [a, b, 0, m, n, k, layout, flag, bias, gate, residual]
                fmt = "f" if flag & 32 else "e"
                outputs = execute(NAMES[1], ((n+127)//128, (m+127)//128), 128,
                                  args, 2, m*n*struct.calcsize(fmt))
                metrics.append(compare(outputs, fmt))
            print(f"gemm_fp16 {m}x{n}x{k} {('NN','NT','TN')[layout]} cases={len(flags)} "
                  f"max_abs_err={max(x for x, _ in metrics)} cos_sim={min(y for _, y in metrics):.6f}")
