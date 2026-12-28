"""Wrap unmodified NASM text in a 128-bit Blackwell (sm_120) CUDA ELF executable.

Mirrors tools/pack_cubin_sm86.py with Blackwell sm_120 ELF metadata, PARAM_BASE=0x380,
kernel120 declarations, and 128-bit SM120 instruction scanning (including OMMA.SF,
HMMA, IMMA, LDC/LDCU, IADD.64, FP64, LDSM, LDGSTS, SHFL, BAR.SYNC, and EXIT).
"""

import re
import sys
from pathlib import Path
from struct import pack, unpack_from

MAX_ARGC = 24
MAX_REGS = 255
MAX_SHARED = 49152
MAX_BARRIERS = 16

ARCH_DEFAULT = 120
PARAM_BASE_DEFAULT = 0x380
CUDA_API_VER = 126

_INCLUDE_RE = re.compile(r'^\s*%include\s+"([^"]+)"')
_INT_LIT = r"(?:0[xX][0-9a-fA-F]+|\d+)"
_KERNEL_RE = re.compile(
    rf"^\s*kernel120\s+(\w+)\s*,\s*({_INT_LIT})\s*,\s*({_INT_LIT})\s*,\s*({_INT_LIT})\s*,\s*({_INT_LIT})(?:\s*(?:;.*)?$)"
)
_PREPROC_RE = re.compile(r"^\s*%(if\w*|elif\w*|else|endif)\b(.*)$")


def _strip_asm_comment(text: str) -> str:
    return text.split(";", 1)[0].strip()


def _eval_static_if(expr: str):
    cleaned = _strip_asm_comment(expr).strip("() \t")
    if not cleaned:
        return None
    try:
        return bool(int(cleaned, 0))
    except ValueError:
        return None


def _iter_active_lines(text: str):
    cond_stack = []
    for line in text.splitlines():
        pm = _PREPROC_RE.match(line)
        if pm:
            directive, rest = pm.group(1).lower(), pm.group(2)
            if directive == "if":
                val = _eval_static_if(rest)
                cond_stack.append([val, val is True])
            elif directive.startswith("if"):
                cond_stack.append([None, False])
            elif directive.startswith("elif"):
                if cond_stack:
                    active, seen_true = cond_stack[-1]
                    if seen_true:
                        cond_stack[-1] = [False, True]
                    elif active is False:
                        val = _eval_static_if(rest) if directive == "elif" else None
                        cond_stack[-1] = [val, val is True]
                    else:
                        cond_stack[-1] = [None, False]
            elif directive == "else":
                if cond_stack:
                    active, seen_true = cond_stack[-1]
                    if seen_true:
                        cond_stack[-1] = [False, True]
                    elif active is False:
                        cond_stack[-1] = [True, True]
                    else:
                        cond_stack[-1] = [None, False]
            elif directive == "endif":
                if cond_stack:
                    cond_stack.pop()
            continue
        if any(state[0] is False for state in cond_stack):
            continue
        yield line


def _resolve_include(target: str, current: Path, include_dirs) -> Path:
    for base in (current.parent, *include_dirs):
        candidate = base / target
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot resolve %include {target!r} from {current}")


def collect_specs(source_path: Path, include_dirs=None, _seen=None):
    """Recursively collect `kernel120 name,argc,regs,shared,bars` specs in include order."""
    source_path = source_path.resolve()
    if include_dirs is None:
        include_dirs = [source_path.parent, source_path.parent.parent]
    if _seen is None:
        _seen = set()
    if source_path in _seen:
        return []
    _seen.add(source_path)

    specs = []
    for line in _iter_active_lines(source_path.read_text(encoding="utf-8")):
        inc = _INCLUDE_RE.match(line)
        if inc:
            target = inc.group(1)
            if target.endswith(".asm"):
                specs.extend(
                    collect_specs(_resolve_include(target, source_path, include_dirs), include_dirs, _seen)
                )
            continue
        m = _KERNEL_RE.match(line)
        if m:
            specs.append(
                (
                    m.group(1),
                    int(m.group(2), 0),
                    int(m.group(3), 0),
                    int(m.group(4), 0),
                    int(m.group(5), 0),
                )
            )
    return specs


def _scan_sm120_instructions(code: bytes):
    """Scan 128-bit sm_120 instructions for EXIT, SHFL (warp-wide), BAR, and max GPR."""
    if len(code) == 0 or len(code) % 16 != 0:
        raise ValueError(f"sm_120 code length {len(code)} must be a non-zero multiple of 16")
    exits = []
    warp_wide = []
    uses_bar = False
    max_reg = 0
    for off in range(0, len(code), 16):
        lo, hi = unpack_from("<QQ", code, off)
        op = lo & 0xFFF
        rd = (lo >> 16) & 0xFF
        ra = (lo >> 24) & 0xFF
        rb = (lo >> 32) & 0xFF
        rc = hi & 0xFF

        if op == 0x94D:  # EXIT
            exits.append(off)
            continue
        if op in (0xF89, 0x389):  # SHFL.BFLY / SHFL.IDX
            warp_wide.append(off)
        if op == 0xB1D:  # BAR.SYNC
            uses_bar = True
            continue
        if op in (0x918, 0x947, 0x9AF, 0x91A, 0x81C, 0x91B, 0x7AC, 0x9C3, 0x890, 0x290, 0x899):
            continue  # no GPR operands (NOP, BRA, DEPBAR, PLOP3, ENDCOLLECTIVE, uniform ops)

        def track(reg, count=1):
            nonlocal max_reg
            if reg != 255:
                if reg % count:
                    raise ValueError(f"unaligned R{reg} group of {count} at {off:#x} (op={op:#x})")
                max_reg = max(max_reg, reg + count)

        if op == 0xF89:  # SHFL.BFLY imm
            track(rd)
            track(ra)
        elif op == 0x389:  # SHFL.IDX reg
            track(rd)
            track(ra)
            track(rb)
            track(rc)
        elif op in (0x20B, 0x80B):  # FSETP
            track(ra)
            if op == 0x20B:
                track(rb)
        elif op in (0x20C, 0x80C, 0xC0C):  # ISETP
            track(ra)
            if op == 0x20C:
                track(rb)
        elif op in (0x308, 0x245, 0x305, 0x306):  # MUFU, I2FP, F2I, I2F
            track(rd)
            track(rb)
        elif op == 0x312:  # I2F.F64
            track(rd, 2)
            track(rb)
        elif op == 0x311:  # F2I.S32.F64
            track(rd)
            track(rb, 2)
        elif op == 0x313:  # FRND.F64
            track(rd, 2)
            track(rb, 2)
        elif op == 0x310:  # F2F (F64<->F32)
            if (hi >> 20) & 1:  # F32.F64
                track(rd)
                track(rb, 2)
            else:  # F64.F32
                track(rd, 2)
                track(rb)
        elif op == 0x229:  # DADD
            track(rd, 2)
            track(ra, 2)
            track(rc, 2)
        elif op == 0x228:  # DMUL
            track(rd, 2)
            track(ra, 2)
            track(rb, 2)
        elif op == 0x22B:  # DFMA
            track(rd, 2)
            track(ra, 2)
            track(rb, 2)
            track(rc, 2)
        elif op == 0x47F:  # OMMA.SF.16864.F32.E2M1.E2M1 (E8 or UE4M3)
            track(rd, 4)
            track(ra, 4)
            track(rb, 2)
            track(rc, 4)
            track((lo >> 40) & 0xFF)
            track((lo >> 52) & 0xFF)
        elif op == 0x23C:  # HMMA.16816 (F32 or F16 accum)
            acc = 4 if ((hi >> 12) & 1) else 2
            track(rd, acc)
            track(ra, 4)
            track(rb, 2)
            track(rc, acc)
        elif op == 0x237:  # IMMA.16832
            track(rd, 4)
            track(ra, 4)
            track(rb, 2)
            track(rc, 4)
        elif op == 0x83B:  # LDSM
            track(rd, 1 << ((hi >> 8) & 3))
            track(ra)
        elif op == 0xB82:  # LDC
            width = (hi >> 9) & 7
            track(rd, {5: 2, 6: 4}.get(width, 1))
            track(ra)
        elif op in (0x981, 0x984, 0x986, 0x388):  # LDG, LDS, STG, STS
            width = (hi >> 9) & 7
            track(rd if op in (0x981, 0x984) else rb, {5: 2, 6: 4}.get(width, 1))
            track(ra, 2 if op in (0x981, 0x986) else 1)
        elif op in (0x9A6, 0x98E):  # REDG.E.ADD.F32 / MAX.U32, UR4 descriptor
            track(ra, 2)
            track(rb)
        elif op == 0xFAE:  # LDGSTS
            track(rd)
            track(ra, 2)
        elif op == 0xC35:  # IADD.64 Rd, Ra, URb
            track(rd, 2)
            track(ra, 2)
        elif op in (0x235, 0x835):  # IADD
            track(rd)
            track(ra)
            if op == 0x235:
                track(rb)
        elif op == 0x2CA:  # R2UR
            track(ra)
        elif op == 0x348:  # WARPSYNC
            track(rb)
        elif op == 0x805:  # CS2R SRZ
            track(rd, 2)
        elif op == 0x202:  # MOV reg (or MOV.64)
            track(rd, 2 if ((hi >> 16) & 1) else 1)
            track(rb, 2 if ((hi >> 16) & 1) else 1)
        elif op == 0x802:  # MOV imm
            track(rd)
        elif op in (0x224, 0x824, 0xC24, 0x225, 0x825, 0x227, 0x827, 0xC27):  # IMAD*
            track(rd, 2 if (op & 15) == 5 else 1)
            track(ra)
            if (op & 0xF00) == 0x200:
                track(rb)
            track(rc, 2 if (op & 15) in (5, 7) else 1)
        elif op in (0x23E,):  # F2FP pack/unpack (UNPACK_B uses RZ for A and C)
            track(rd)
            track(ra)
            track(rb)
            track(rc)
        elif op in (0x230,):  # HADD2.F32
            track(rd)
            track(ra)
            track(rb)
        elif op in (0x216, 0x816):  # PRMT
            track(rd)
            track(ra)
            if op == 0x216:
                track(rb)
            track(rc)
        elif op in (0x248, 0x848):  # VIMNMX
            track(rd)
            track(ra)
            if op == 0x248:
                track(rb)
        elif op in (0x207, 0x807, 0x208, 0x808):  # SEL / FSEL
            track(rd)
            track(ra)
            if (op & 0xF00) == 0x200:
                track(rb)
        elif op == 0x919:  # S2R
            track(rd)
        else:
            track(rd)
            if op not in (0x424,):
                track(ra)
            if (op & 0xF00) == 0x200:
                track(rb)
            if op in (0x210, 0x810, 0xC10, 0x212, 0x812, 0x223, 0x823, 0x819, 0x211):
                track(rc)

    return exits, warp_wide, uses_bar, max_reg


def entries(raw: bytes, symbols: str, source: Path):
    offsets = {}
    for line in symbols.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == parts[1]:
            try:
                offsets[parts[2]] = int(parts[0], 16)
            except ValueError:
                pass

    specs = collect_specs(source)
    if not specs:
        raise ValueError(f"No kernel120 declarations found in {source}")

    missing = [name for name, *_ in specs if name not in offsets]
    if missing:
        raise ValueError(f"Kernel symbols missing from map file: {', '.join(missing)}")

    ordered = sorted(specs, key=lambda spec: offsets[spec[0]])
    for i, (name, argc, regs, shared, bars) in enumerate(ordered):
        if argc < 0 or argc > MAX_ARGC:
            raise ValueError(f"{name}: argc={argc} out of range 0..{MAX_ARGC}")
        if regs <= 0 or regs > MAX_REGS:
            raise ValueError(f"{name}: regs={regs} out of range 1..{MAX_REGS}")
        if shared < 0 or shared > MAX_SHARED:
            raise ValueError(f"{name}: shared={shared} exceeds {MAX_SHARED} B")
        if bars < 0 or bars > MAX_BARRIERS:
            raise ValueError(f"{name}: bars={bars} out of range 0..{MAX_BARRIERS}")
        start = offsets[name]
        end = offsets[ordered[i + 1][0]] if i + 1 < len(ordered) else len(raw)
        code = raw[start:end]
        exits, warp_wide, uses_bar, max_reg = _scan_sm120_instructions(code)
        if not exits:
            raise ValueError(f"{name}: missing EXIT instruction")
        if uses_bar and bars == 0:
            raise ValueError(f"{name}: uses BAR.SYNC but declared barriers=0")
        if max_reg > regs - 2:
            raise ValueError(
                f"{name}: instruction uses up to R{max_reg - 1} exceeding sm_120 usable regs={regs - 2} (declared regs={regs}, top 2 reserved)"
            )
        yield name, argc, regs, shared, bars, code, exits, warp_wide


def cubin(kernels, arch: int = ARCH_DEFAULT, param_base: int = PARAM_BASE_DEFAULT, single_struct_abi: bool = True):
    kernels = list(kernels)
    sections = []
    strings = bytearray(b"\0")
    symbols = bytearray(24)
    info = bytearray()

    def string(s: str) -> int:
        pos = len(strings)
        strings.extend(s.encode() + b"\0")
        return pos

    def section(name, kind, data, flags=0, link=0, aux=0, align=4, stride=0):
        sections.append((string(name) if name else 0, kind, flags, data, link, aux, align, stride))
        return len(sections) - 1

    section("", 0, b"", align=0)
    section(".shstrtab", 3, strings, align=1)
    section(".strtab", 3, strings, align=1)
    n_local = 1 + sum(3 if shared else 2 for _, _, _, shared, *_ in kernels)
    section(".symtab", 2, symbols, link=2, aux=n_local, align=8, stride=24)
    section(".nv.info", 0x70000000, info, link=3)

    functions = bytearray()
    sym_cursor = 1
    for i, (name, argc, regs, shared, bars, code, exits, warp_wide) in enumerate(kernels):
        func_sym = n_local + i
        param_bytes = argc * 8
        const0_sym = sym_cursor + (2 if shared else 1)

        meta = bytearray()
        meta.extend(pack("<HHI", 0x3704, 4, CUDA_API_VER))
        meta.extend(pack("<HHIHHHH", 0x0A04, 8, const0_sym, param_base, param_bytes, 0x1903, param_bytes))
        if single_struct_abi:
            size_field = ((param_bytes >> 2) << 20) | 0x1F000
            meta.extend(pack("<HHIHHI", 0x1704, 12, 0, 0, 0, size_field))
        else:
            for j in reversed(range(argc)):
                meta.extend(pack("<HHIHHI", 0x1704, 12, 0, j, j * 8, 0x21F000))
        meta.extend(pack("<HH", 0x1B03, 0x00FF))
        if warp_wide:
            meta.extend(pack("<HH", 0x2904, 4 * len(warp_wide)) + b"\xff" * (4 * len(warp_wide)))
            meta.extend(pack("<HH", 0x2804, 4 * len(warp_wide)) + pack(f"<{len(warp_wide)}I", *warp_wide))
        meta.extend(pack("<HH", 0x1C04, 4 * len(exits)) + pack(f"<{len(exits)}I", *exits))

        text_idx = len(sections) + 2
        section(".nv.info." + name, 0x70000000, meta, flags=0x40, link=3, aux=text_idx)
        section(".nv.constant0." + name, 1, bytes(param_base + param_bytes), flags=0x42, aux=text_idx)
        text_flags = 0x6 | (bars << 20)
        section(".text." + name, 1, code, flags=text_flags, link=3, aux=(regs << 24) | func_sym, align=128)
        shared_idx = None
        if shared:
            shared_idx = section(".nv.shared." + name, 8, bytes(shared), flags=0x43, aux=text_idx, align=16)

        symbols.extend(pack("<IBBHQQ", sections[text_idx][0], 3, 0, text_idx, 0, 0))
        sym_cursor += 1
        if shared_idx is not None:
            symbols.extend(pack("<IBBHQQ", sections[shared_idx][0], 3, 0, shared_idx, 0, 0))
            sym_cursor += 1
        symbols.extend(pack("<IBBHQQ", sections[text_idx - 1][0], 3, 0, text_idx - 1, 0, 0))
        sym_cursor += 1

        functions.extend(pack("<IBBHQQ", string(name), 0x12, 0x10, text_idx, 0, len(code)))
        for tag, value in [(0x2F04, regs), (0x1104, 0), (0x1204, 0)]:
            info.extend(pack("<HHII", tag, 8, func_sym, value))

    symbols.extend(functions)
    data = bytearray(64)
    headers = bytearray()
    for idx, (name, kind, flags, blob, link, aux, align, stride) in enumerate(sections):
        data.extend(bytes(-len(data) % (align or 1)))
        headers.extend(
            pack(
                "<IIQQQQIIQQ",
                name,
                kind,
                flags,
                0,
                len(data) if idx else 0,
                len(blob),
                link,
                aux,
                align,
                stride,
            )
        )
        if kind != 8:
            data.extend(blob)
    data.extend(bytes(-len(data) % 8))
    e_flags = (arch << 16) | 0x0500 | arch
    data[:64] = pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01\x33\x07",
        2,
        190,
        CUDA_API_VER,
        0,
        0,
        len(data),
        e_flags,
        64,
        56,
        0,
        64,
        len(sections),
        1,
    )
    return bytes(data + headers)


if __name__ == "__main__":
    raw, symbols, source, output = map(Path, sys.argv[1:5])
    kernels = list(entries(raw.read_bytes(), symbols.read_text(encoding="utf-8"), source))
    output.write_bytes(cubin(kernels))
