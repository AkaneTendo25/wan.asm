"""Offline encoder checks. Set WAN_SM61_REMOTE=1 for the physical GPU gate."""

import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("asm/gpu/sm61_kernels.asm")
NV = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\nvdisasm.exe")


def run(*cmd):
    return subprocess.run(
        cmd, check=True, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ).stdout


def assemble(src, dst, symbols=None):
    cmd = ["nasm"]
    wsl = os.name == "nt" and not shutil.which("nasm")
    if wsl:
        cmd = ["wsl", "-e", "nasm"]

    def path(p):
        if not wsl or not p.is_absolute():
            return p.as_posix()
        if p.is_relative_to(ROOT):
            return p.relative_to(ROOT).as_posix()
        return run("wsl", "-e", "wslpath", "-u", str(p)).strip()

    if symbols:
        cmd.append("-DMAPFILE=" + path(symbols))
    run(*cmd, "-f", "bin", "-Iasm/", "-Werror", path(src), "-o", path(dst))


def disassemble(raw):
    listing = run(os.getenv("NVDISASM", str(NV) if NV.exists() else "nvdisasm"), "-b", "SM61", raw)
    assert not re.search(r"INVALID|UNKNOWN|\?", listing, re.I)
    lines = {
        int(pc, 16): ins for pc, ins in re.findall(r"/\*([0-9a-fA-F]+)\*/\s+(.+?)\s*;", listing)
    }
    assert list(lines) == [pc for pc in range(0, raw.stat().st_size, 8) if pc % 32]
    return lines


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pascal")
    raw, symbols, elf = [folder / ("sm61." + ext) for ext in ("bin", "map", "cubin")]
    assemble(SOURCE, raw, symbols)
    run(sys.executable, "-B", "tools/pack_cubin_sm61.py", raw, symbols, SOURCE, elf)
    return raw, elf


def test_sm61_text(binary):
    raw, elf = binary
    lines = disassemble(raw)
    code = raw.read_bytes()
    blob = elf.read_bytes()
    assert blob[:6] == b"\x7fELF\x02\x01"
    assert struct.unpack_from("<H", blob, 18)[0] == 190
    assert blob[48] == 61
    (offset,) = struct.unpack_from("<Q", blob, 40)
    sections = list(struct.iter_unpack("<IIQQQQIIQQ", blob[offset:]))
    start = sections[1][4]
    names = re.findall(r"^kernel (\w+),", (ROOT / SOURCE).read_text(), re.M)
    required = {
        "gemm_w8a8_sm61": "IDP.4A.S8.S8",
        "flash_attn_fwd_sm61": "MUFU.EX2",
        "rmsnorm_mod_sm61": "SHFL.BFLY",
    }
    assert required.keys() <= set(names)
    pc = 0
    for idx, _, _, _, pos, size, _, _, align, _ in sections:
        name = blob[start + idx :].split(b"\0", 1)[0].decode()
        if not name.startswith(".text."):
            continue
        kernel = names.pop(0)
        assert name == ".text." + kernel
        assert align == 32 and not pos % 32 and size and not size % 32
        assert blob[pos : pos + size] == code[pc : pc + size]
        body = "\n".join(lines[i] for i in range(pc, pc + size, 8) if i % 32)
        assert "EXIT" in body
        assert required.get(kernel, "") in body.replace("IDP4A", "IDP.4A")
        for branch in re.findall(r"BRA (0x\w+)", body):
            target = int(branch, 16)
            assert pc <= target < pc + size and not target % 32
        for off in range(pc, pc + size, 32):
            (word,) = struct.unpack_from("<Q", code, off)
            assert word < 2**63
            for shift in (0, 21, 42):
                field = word >> shift
                assert field & 15
                assert (field >> 5) & 7 != 6 and (field >> 8) & 7 != 6
        pc += size
    assert not names and pc == len(code)


def test_other_encodings(tmp_path):
    src, dst = tmp_path / "ops.asm", tmp_path / "ops.bin"
    src.write_text("""%include "gpu/sass_sm61.inc"
SASS_BEGIN
movi(0,-13)
lop3(1,2,3,4,0x96)
iadd3(1,2,3,4)
mad32 1,2,3,4,5,6
imnmx(1,2,3,7)
h2f(4,5)
f2h(4,5)
sr(6,TID_Z)
sr(7,CTA_Z)
sr(8,LANEID)
ldg(4,2,0,0)
ldg(4,2,1,0)
ldg(4,2,2,0)
ldg(4,2,4,0)
ldg(4,2,5,0)
ldg(4,2,6,0)
fset(0,1,2,1)
quit
SASS_END
""")
    assemble(src, dst)
    body = "\n".join(disassemble(dst).values())
    for op in (
        "FSETP.LT.AND",
        "LOP3.LUT",
        "IADD3",
        "R2.H1",
        "R3.H1",
        "ISCADD",
        "IMNMX",
        "F2F.F16.F32",
        "F2F.F32.F16",
        "SR_LANEID",
        "LDG.E.U8",
        "LDG.E.S8",
        "LDG.E.U16",
        "LDG.E.64",
        "LDG.E.128",
    ):
        assert op in body


@pytest.mark.skipif(os.getenv("WAN_SM61_REMOTE") != "1", reason="remote GPU opt-in")
def test_remote(binary):
    print(run(sys.executable, "tools/run_sm61_dit_remote.py", "--remote", "--cubin",
              Path(os.path.relpath(binary[1], ROOT)).as_posix()))


@pytest.mark.parametrize("script, flag, expected", [
    ("run_gp104_uefi_remote.py", "--fetch-log", "WAN_REMOTE_HOST"),
    ("run_sm61_dit_remote.py", "--remote", "WAN_REMOTE_HOST"),
    ("run_sm61_dit_remote.py", "--dit", "WAN_WBIN_NAME"),
])
def test_missing_configuration(script, flag, expected):
    env = {k: v for k, v in os.environ.items() if not k.startswith("WAN_")}
    result = subprocess.run([sys.executable, ROOT / "tools" / script, flag],
                            env=env, text=True, capture_output=True)
    assert result.returncode == 2 and expected in result.stderr
