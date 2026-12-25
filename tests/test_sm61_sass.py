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


def _find_nvdisasm():
    env = os.getenv("NVDISASM")
    if env:
        return env
    found = shutil.which("nvdisasm")
    if found:
        return found
    cuda_path = os.getenv("CUDA_PATH")
    if cuda_path:
        cand = Path(cuda_path) / "bin" / ("nvdisasm.exe" if os.name == "nt" else "nvdisasm")
        if cand.is_file():
            return str(cand)
    return "nvdisasm"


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
    if src.is_absolute():
        cmd.append("-I" + path(src.parent) + "/")
    run(*cmd, "-f", "bin", "-Iasm/", "-Werror", path(src), "-o", path(dst))


def disassemble(raw):
    listing = run(_find_nvdisasm(), "-b", "SM61", raw)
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
    sys.path.insert(0, str(ROOT / "tools"))
    import pack_cubin_sm61

    names = [spec[0] for spec in pack_cubin_sm61.collect_specs(ROOT / SOURCE)]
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


def test_pack_cubin_include_and_validation(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    import pack_cubin_sm61

    inc = tmp_path / "extra_kernels.asm"
    inc.write_text(
        """kernel extra_k_sm61,2,12,1024
 movr(0,ZR)
 stg(0,2,4,0)
 finish
""",
        encoding="utf-8",
    )
    main = tmp_path / "main_kernels.asm"
    main.write_text(
        """%include "gpu/sass_sm61.inc"
%ifdef MAPFILE
[map symbols MAPFILE]
%endif
%macro kernel 4
 %1:
 SASS_BEGIN
%endmacro
%macro finish 0
 quit
 SASS_END
%endmacro
kernel base_k_sm61,1,8,0
 movr(0,ZR)
 finish
%include "extra_kernels.asm"
""",
        encoding="utf-8",
    )
    raw, symbols = tmp_path / "m.bin", tmp_path / "m.map"
    assemble(main, raw, symbols)
    specs = pack_cubin_sm61.collect_specs(main, include_dirs=(ROOT / "asm", tmp_path))
    assert [s[0] for s in specs] == ["base_k_sm61", "extra_k_sm61"]
    ks = list(pack_cubin_sm61.entries(raw.read_bytes(), symbols.read_text(), specs))
    assert len(ks) == 2
    assert pack_cubin_sm61.cubin(ks)[:4] == b"\x7fELF"

    # Reject SMEM > 48 KiB
    bad_smem = [(specs[0][0], 1, 8, 49153), specs[1]]
    with pytest.raises(ValueError, match="shared"):
        list(pack_cubin_sm61.entries(raw.read_bytes(), symbols.read_text(), bad_smem))

    # Reject argc > 24
    bad_argc = [(specs[0][0], 25, 8, 0), specs[1]]
    with pytest.raises(ValueError, match="argc"):
        list(pack_cubin_sm61.entries(raw.read_bytes(), symbols.read_text(), bad_argc))

    # Reject under-declared register count (extra_k_sm61 uses R2..R3 for 64-bit STG addr)
    bad_regs = [specs[0], (specs[1][0], 2, 2, 1024)]
    with pytest.raises(ValueError, match="regs"):
        list(pack_cubin_sm61.entries(raw.read_bytes(), symbols.read_text(), bad_regs))

    # Hex shared memory literal, %if 0 skipped %include, and ISETP/FSETP cmp-masked reg check
    hex_src = tmp_path / "hex_and_if0.asm"
    hex_src.write_text(
        """%include "gpu/sass_sm61.inc"
%ifdef MAPFILE
[map symbols MAPFILE]
%endif
%macro kernel 4
 %1:
 SASS_BEGIN
%endmacro
%macro finish 0
 quit
 SASS_END
%endmacro
%if 0
%include "does_not_exist_disabled.asm"
kernel skipped_k_sm61,1,8,0
 finish
%endif
kernel hex_k_sm61,1,8,0xC000 ; 48 KiB hex literal
 iset(0,20,1,1)
 fset(1,19,2,3)
 finish
""",
        encoding="utf-8",
    )
    hex_raw, hex_sym = tmp_path / "hex.bin", tmp_path / "hex.map"
    assemble(hex_src, hex_raw, hex_sym)
    hex_specs = pack_cubin_sm61.collect_specs(hex_src, include_dirs=(ROOT / "asm", tmp_path))
    assert hex_specs == [("hex_k_sm61", 1, 8, 0xC000)]
    with pytest.raises(ValueError, match="uses at least 21 regs"):
        list(pack_cubin_sm61.entries(hex_raw.read_bytes(), hex_sym.read_text(), hex_specs))
    ok_hex = list(
        pack_cubin_sm61.entries(hex_raw.read_bytes(), hex_sym.read_text(), [("hex_k_sm61", 1, 21, 0xC000)])
    )
    assert ok_hex[0][3] == 49152

    # %if 1 / %elif 0 / %else / %endif and negative-immediate addi(0, 20, -1) reg tracking
    branch_src = tmp_path / "branch_addi.asm"
    branch_src.write_text(
        """%include "gpu/sass_sm61.inc"
%ifdef MAPFILE
[map symbols MAPFILE]
%endif
%macro kernel 4
 %1:
 SASS_BEGIN
%endmacro
%macro finish 0
 quit
 SASS_END
%endmacro
%if 1
kernel taken_k_sm61,1,8,0
 addi(0,20,-1)
 finish
%elif 0
kernel elif_k_sm61,1,8,0
 finish
%else
kernel else_k_sm61,1,8,0
 finish
%endif
""",
        encoding="utf-8",
    )
    br_raw, br_sym = tmp_path / "br.bin", tmp_path / "br.map"
    assemble(branch_src, br_raw, br_sym)
    br_specs = pack_cubin_sm61.collect_specs(branch_src, include_dirs=(ROOT / "asm", tmp_path))
    assert br_specs == [("taken_k_sm61", 1, 8, 0)]
    with pytest.raises(ValueError, match="uses at least 21 regs"):
        list(pack_cubin_sm61.entries(br_raw.read_bytes(), br_sym.read_text(), br_specs))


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
