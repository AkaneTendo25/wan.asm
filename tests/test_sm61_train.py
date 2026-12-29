"""Offline contract tests for Pascal (sm_61) LoRA training kernels.

Verifies assembly, CUBIN packing, register/SMEM/arg limits, and strict
zero-atomic guarantee across all sm61 training kernels. Set WAN_SM61_REMOTE=1
(with WAN_REMOTE_* env vars) to run the physical GTX 1070 numerical gate.
"""

import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from test_sm61_sass import ROOT, SOURCE, assemble, disassemble, run

TRAIN_KERNELS = (
    "f32_to_f16_sm61",
    "f16_to_f32_sm61",
    "gemm_w8a32_fwd_sm61",
    "gemm_w8_bwd_sm61",
    "gemm_fp32_nt_sm61",
    "gemm_fp32_nn_sm61",
    "gemm_fp32_tn_sm61",
    "flash_attn_fwd_lse_sm61",
    "flash_delta_sm61",
    "flash_dq_sm61",
    "flash_dkv_sm61",
    "rope_3d_bwd_sm61",
    "rmsnorm_bwd_sm61",
    "layernorm_adaln_bwd_sm61",
    "gate_bwd_sm61",
    "gelu_tanh_bwd_sm61",
    "flow_xt_sm61",
    "flow_loss_bwd_sm61",
    "grad_norm_part_sm61",
    "grad_norm_final_sm61",
    "adamw_sm61",
)


@pytest.fixture(scope="module")
def train_cubin(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pascal_train")
    raw, symbols, elf = [folder / ("sm61." + ext) for ext in ("bin", "map", "cubin")]
    assemble(SOURCE, raw, symbols)
    run(sys.executable, "-B", "tools/pack_cubin_sm61.py", raw, symbols, SOURCE, elf)
    return raw, symbols, elf


def test_train_kernels_present_and_zero_atomics(train_cubin):
    raw, symbols, _ = train_cubin
    sys.path.insert(0, str(ROOT / "tools"))
    import pack_cubin_sm61

    specs = {name: (argc, regs, smem) for name, argc, regs, smem in pack_cubin_sm61.collect_specs(ROOT / SOURCE)}
    for name in TRAIN_KERNELS:
        assert name in specs, f"missing training kernel: {name}"
        argc, regs, smem = specs[name]
        assert 1 <= argc <= 24, f"{name}: argc={argc} exceeds QMD 24-arg limit"
        assert 1 <= regs <= 96, f"{name}: regs={regs} unexpected"
        assert 0 <= smem <= 49152, f"{name}: smem={smem} exceeds 48 KiB"

    # Disassemble the whole binary and assert zero global/shared atomic instructions
    # in any training kernel (required for bare-metal GP104 execution).
    offsets = {}
    for line in symbols.read_text().splitlines():
        m = re.match(r"^\s*([0-9A-Fa-f]+)\s+[0-9A-Fa-f]+\s+(\w+)\s*$", line)
        if m and m.group(2) in specs:
            offsets[m.group(2)] = int(m.group(1), 16)

    ordered = sorted(offsets.items(), key=lambda kv: kv[1])
    total = raw.stat().st_size
    lines = disassemble(raw)
    atomic_re = re.compile(r"\b(ATOM|RED|ATOMS)\b")

    for idx, (name, start) in enumerate(ordered):
        if name not in TRAIN_KERNELS:
            continue
        end = ordered[idx + 1][1] if idx + 1 < len(ordered) else total
        body = "\n".join(lines[pc] for pc in range(start, end, 8) if pc % 32)
        assert not atomic_re.search(body), f"{name} contains forbidden atomic instruction"
        assert "EXIT" in body, f"{name} missing EXIT"

    # Verify key encodings in elemental backward & AdamW kernels specifically.
    full_listing = "\n".join(lines.values())
    assert "FMNMX" in full_listing
    assert "ISETP.NE" in full_listing


def test_train_kernels_remote(train_cubin):
    if os.getenv("WAN_SM61_REMOTE") != "1":
        pytest.skip("set WAN_SM61_REMOTE=1 to run physical GTX 1070 training kernel tests")
    _, _, elf = train_cubin
    script = ROOT / "tools" / "run_sm61_train_remote.py"
    if not script.is_file():
        pytest.skip("tools/run_sm61_train_remote.py not present")
    subprocess.run(
        [sys.executable, "-B", str(script), "--remote", "--cubin", str(elf), "--verify-kernels"],
        check=True,
        cwd=ROOT,
    )


@pytest.mark.parametrize("op", ["nt", "nn", "tn"])
def test_fp32_dot_schedule(train_cubin, op):
    """Decode the assembled shared loads, dependencies and ordered reduction."""
    import struct

    raw, symbols, _ = train_cubin
    code = raw.read_bytes()
    label = f"gemm_fp32_{op}_sm61.L_g{op}_loop"
    start = next(int(line.split()[0], 16) for line in symbols.read_text().splitlines()
                 if line.endswith(" " + label))
    pairs = []
    regs = {}
    waits = 0
    shared = []
    for pc in range(start, start + 1024, 32):
        ctrl, *words = struct.unpack_from("<4Q", code, pc)
        for word in words:
            wait = (ctrl >> 11) & 63
            if word >> 48 == 0xf0a8:
                assert ctrl & 31 == 15
                shared.append(("bar", wait))
            elif word >> 48 == 0xef5c:
                assert ctrl & 15 == 4 and (ctrl >> 8) & 7 == 0
                shared.append(("sts", wait))
            elif word >> 48 == 0xef4c:
                # The leading barrier protects the previous iteration's reads.
                assert shared == [("bar", 0), ("sts", 0), ("sts", 1), ("bar", 1)]
                base = (word >> 8) & 255
                assert base in (17, 18)
                assert ((ctrl >> 5) & 7) == base - 16
                regs[word & 255] = (base, (word >> 20) & 0xffffff)
            elif word >> 48 == 0x5980:
                assert word & 255 == (word >> 39) & 255 == 19
                assert (ctrl & 15) >= 6
                assert wait == (6 if len(pairs) % 4 == 0 else 0)
                waits += bool(wait)
                pairs.append((regs[(word >> 8) & 255], regs[(word >> 20) & 255]))
            ctrl >>= 21
        if len(pairs) >= 16:
            break
    assert pairs == [((17, k * 4), (18, k * 68)) for k in range(16)]
    assert waits == 4


@pytest.mark.parametrize("rows", [1, 15, 16, 17, 240, 512, 1560])
def test_gemm_bench_shapes(rows):
    from tools.run_sm61_train_remote import gemm_cases

    cases = list(gemm_cases(rows))
    assert len(cases) == 12
    for op, m, n, k in cases:
        assert max(m*n, m*k, k*n) <= max(rows, 16)*8960
        assert sorted((m, n, k)) in (sorted((rows, 16, 1536)), sorted((rows, 16, 8960)))
        assert (k if op == "tn" else m) == rows
