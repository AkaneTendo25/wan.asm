"""Offline contract tests for Pascal (sm_61) 3D WAN_VAE / TAEHV kernels.

Verifies assembly, CUBIN packing, register/SMEM/arg limits, branch targets,
zero-atomic guarantee, and key SASS encodings across all 7 sm_61 VAE kernels.
Set WAN_SM61_REMOTE=1 (with WAN_REMOTE_* env vars) to run the physical GTX 1070
numerical verification gate.
"""

import os
import re
import subprocess
import sys

import pytest

from test_sm61_sass import ROOT, SOURCE, assemble, disassemble, run

VAE_KERNELS = (
    "gemm_fp16_sm61",
    "vae_latent_sm61",
    "vae_gather_sm61",
    "vae_post_sm61",
    "vae_norm_sm61",
    "vae_softmax_sm61",
    "vae_rgb_sm61",
)


@pytest.fixture(scope="module")
def vae_cubin(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pascal_vae")
    raw, symbols, elf = [folder / ("sm61." + ext) for ext in ("bin", "map", "cubin")]
    assemble(SOURCE, raw, symbols)
    run(sys.executable, "-B", "tools/pack_cubin_sm61.py", raw, symbols, SOURCE, elf)
    return raw, symbols, elf


def test_vae_kernels_present_and_valid(vae_cubin):
    raw, symbols, _ = vae_cubin
    sys.path.insert(0, str(ROOT / "tools"))
    import pack_cubin_sm61

    specs = {name: (argc, regs, smem) for name, argc, regs, smem in pack_cubin_sm61.collect_specs(ROOT / SOURCE)}
    for name in VAE_KERNELS:
        assert name in specs, f"missing VAE kernel: {name}"
        argc, regs, smem = specs[name]
        assert 1 <= argc <= 24, f"{name}: argc={argc} exceeds QMD 24-arg limit"
        assert 1 <= regs <= 96, f"{name}: regs={regs} unexpected"
        assert 0 <= smem <= 49152, f"{name}: smem={smem} exceeds 48 KiB"

    offsets = {}
    for line in symbols.read_text().splitlines():
        m = re.match(r"^\s*([0-9A-Fa-f]+)\s+[0-9A-Fa-f]+\s+(\w+)\s*$", line)
        if m and m.group(2) in specs:
            offsets[m.group(2)] = int(m.group(1), 16)

    ordered = sorted(offsets.items(), key=lambda kv: kv[1])
    total = raw.stat().st_size
    lines = disassemble(raw)
    atomic_re = re.compile(r"\b(ATOM|RED|ATOMS)\b")

    bodies = {}
    for idx, (name, start) in enumerate(ordered):
        if name not in VAE_KERNELS:
            continue
        end = ordered[idx + 1][1] if idx + 1 < len(ordered) else total
        body = "\n".join(lines[pc] for pc in range(start, end, 8) if pc % 32)
        bodies[name] = body
        assert not atomic_re.search(body), f"{name} contains forbidden atomic instruction"
        assert "EXIT" in body, f"{name} missing EXIT"
        for branch in re.findall(r"BRA (0x\w+)", body):
            target = int(branch, 16)
            assert start <= target < end and not target % 32, f"{name}: bad branch {branch}"

    assert set(bodies) == set(VAE_KERNELS)
    # Verify key encodings: FP16<->FP32 conversions, warp shuffle, unsigned comparisons,
    # 128-bit sector loads/stores, and signed -32 LOP.AND padding mask.
    assert "F2F.F32.F16" in bodies["gemm_fp16_sm61"]
    assert "F2F.F16.F32" in bodies["gemm_fp16_sm61"]
    assert "LDG.E.128" in bodies["vae_gather_sm61"]
    assert "STG.E.128" in bodies["vae_gather_sm61"]
    assert "SHFL.BFLY" in bodies["vae_norm_sm61"]
    assert "SHFL.BFLY" in bodies["vae_softmax_sm61"]
    assert "SHFL.BFLY" in bodies["vae_rgb_sm61"]
    assert "MUFU.EX2" in bodies["vae_softmax_sm61"]
    assert "MUFU.RSQ" in bodies["vae_norm_sm61"]
    for name in ("vae_norm_sm61", "vae_softmax_sm61", "vae_rgb_sm61"):
        assert re.search(r"LOP\.AND\s+(?:P\d+,\s*)?R\d+,\s*R\d+,\s*(-0x20|0xffffffe0)", bodies[name], re.I), (
            f"{name}: missing signed -32 LOP.AND mask"
        )


def test_vae_kernels_remote(vae_cubin):
    if os.getenv("WAN_SM61_REMOTE") != "1":
        pytest.skip("set WAN_SM61_REMOTE=1 to run physical GTX 1070 VAE kernel tests")
    _, _, elf = vae_cubin
    script = ROOT / "tools" / "run_sm61_vae_remote.py"
    if not script.is_file():
        pytest.skip("tools/run_sm61_vae_remote.py not present")
    subprocess.run(
        [sys.executable, "-B", str(script), "--remote", "--cubin", str(elf), "--verify-kernels"],
        check=True,
        cwd=ROOT,
    )
