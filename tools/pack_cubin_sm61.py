"""Wrap unmodified NASM text in a little-endian Pascal CUDA executable."""

import re
import sys
from pathlib import Path
from struct import pack, unpack_from

MAX_ARGC = 24
MAX_REGS = 255
MAX_SHARED = 49152

_INCLUDE_RE = re.compile(r'^\s*%include\s+"([^"]+)"')
_INT_LIT = r"(?:0[xX][0-9a-fA-F]+|\d+)"
_KERNEL_RE = re.compile(
    rf"^\s*kernel\s+(\w+)\s*,\s*({_INT_LIT})\s*,\s*({_INT_LIT})\s*,\s*({_INT_LIT})(?:\s*(?:;.*)?$)"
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
    """Yield lines outside statically disabled `%if 0` ... `%endif` blocks."""
    cond_stack = []  # list of [active: bool|None, seen_true: bool]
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


def _parse_kernel_line(line: str):
    m = _KERNEL_RE.match(line)
    if not m:
        return None
    return (m.group(1), int(m.group(2), 0), int(m.group(3), 0), int(m.group(4), 0))


def _resolve_include(target: str, current: Path, include_dirs) -> Path:
    for base in (current.parent, *include_dirs):
        candidate = base / target
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot resolve %include {target!r} from {current}")


def collect_specs(source_path: Path, include_dirs=None, _seen=None):
    """Recursively collect `kernel name,argc,regs,shared` specs in include order."""
    source_path = Path(source_path).resolve()
    if include_dirs is None:
        repo_asm = Path(__file__).resolve().parents[1] / "asm"
        include_dirs = (source_path.parent, source_path.parent.parent, repo_asm)
    if _seen is None:
        _seen = set()
    if source_path in _seen:
        return []
    _seen.add(source_path)
    specs = []
    for line in _iter_active_lines(source_path.read_text(encoding="utf-8")):
        inc = _INCLUDE_RE.match(line)
        if inc:
            inc_path = _resolve_include(inc.group(1), source_path, include_dirs)
            specs.extend(collect_specs(inc_path, include_dirs, _seen))
            continue
        spec = _parse_kernel_line(line)
        if spec:
            specs.append(spec)
    return specs


def _reg_span(reg, width=1):
    if reg == 255:
        return 0
    return reg + width


def max_register_used(code: bytes) -> int:
    """Return the minimum register count (max reg index + 1) referenced by SM61 SASS."""
    used = 0

    def touch(reg, width=1):
        nonlocal used
        span = _reg_span(reg, width)
        if span > used:
            used = span

    for off in range(0, len(code), 8):
        if off % 32 == 0:
            continue
        w = unpack_from("<Q", code, off)[0]
        top16 = w >> 48
        top12 = w >> 52
        d = w & 0xFF
        a = (w >> 8) & 0xFF
        b = (w >> 20) & 0xFF
        c = (w >> 39) & 0xFF

        if top16 in (0x50B0, 0xF0A8) or top12 in (0xE24, 0xE30):
            continue
        if (top16 & 0xFFF8) in (0xEED0, 0xEED8):  # LDG.E / STG.E
            t = top16 & 7
            width = 4 if t == 6 else (2 if t == 5 else 1)
            touch(d, width)
            touch(a, 2)
        elif (top16 & 0xFFF8) in (0xEF48, 0xEF58):  # LDS / STS
            t = top16 & 7
            width = 4 if t == 6 else (2 if t == 5 else 1)
            touch(d, width)
            touch(a, 1)
        elif top16 == 0xF0C8:  # S2R
            touch(d)
        elif top16 in (0x4C98, 0x3898, 0x3998) or top12 == 0x010:  # MOV cbuf/imm, MOV32I
            touch(d)
        elif top16 in (0x5C98, 0x5C90):  # MOV reg, RRO
            touch(d)
            touch(b)
        elif top16 in (0x3848, 0x3828, 0x3829, 0x3840, 0x3940, 0x4C10, 0x5080, 0xEF17) or top12 in (0x1C0, 0x1C1):
            touch(d)
            touch(a)
        elif (top16 & 0xFFF0) == 0x5B60 or (top16 & 0xFFF0) == 0x5BB0:  # ISETP / FSETP (d holds predicate)
            touch(a)
            touch(b)
        elif top16 in (0x5C40, 0x5C10, 0x5C11, 0x5C18, 0x5C21, 0x5CA0, 0x5C68, 0x5C58, 0x5C60):
            touch(d)
            touch(a)
            touch(b)
        elif top16 in (0x5BE7, 0x5CC0, 0x5B00, 0x5B20, 0x53FA, 0x5980, 0x5981):
            touch(d)
            touch(a)
            touch(b)
            touch(c)
        elif top16 == 0x5CB8:  # I2F / I2D
            dst_w = 2 if (w & 0x300) == 0x300 else 1
            touch(d, dst_w)
            touch(b)
        elif top16 == 0x5CB0:  # F2I / D2I
            src_w = 2 if (w & 0xC00) == 0xC00 else 1
            touch(d)
            touch(b, src_w)
        elif top16 == 0x5CA8:  # F2F (h2f/f2h/f2d/d2f)
            dst_w = 2 if (w & 0x300) == 0x300 else 1
            src_w = 2 if (w & 0xC00) == 0xC00 else 1
            touch(d, dst_w)
            touch(b, src_w)
        elif top16 in (0x5C80, 0x5C70, 0x5C50):  # DMUL / DADD / DMNMX
            touch(d, 2)
            touch(a, 2)
            touch(b, 2)
        elif top16 in (0x5B70, 0x5B71):  # DFMA
            touch(d, 2)
            touch(a, 2)
            touch(b, 2)
            touch(c, 2)
        else:
            # Conservative fallback for any newly added instruction encoding
            touch(d)
    return used


def entries(raw, symbols, source_or_specs):
    pairs = re.findall(r"^\s*[\dA-F]+\s+([\dA-F]+)\s+(\w+_sm61)\s*$", symbols, re.M)
    offsets = {name: int(offset, 16) for offset, name in pairs}
    if isinstance(source_or_specs, Path):
        specs = collect_specs(source_or_specs)
    elif isinstance(source_or_specs, str):
        specs = [
            spec
            for line in _iter_active_lines(source_or_specs)
            if (spec := _parse_kernel_line(line)) is not None
        ]
    else:
        specs = list(source_or_specs)

    if not specs or list(offsets) != [s[0] for s in specs] or next(iter(offsets.values())) != 0:
        raise ValueError("NASM map does not match entry declarations")
    vals = list(offsets.values())
    if any(b <= a or a % 32 for a, b in zip(vals, vals[1:])):
        raise ValueError("NASM kernel offsets are not strictly increasing 32-byte aligned")
    ends = vals[1:] + [len(raw)]
    for (name, argc, regs, shared), end in zip(specs, ends):
        if not 0 <= argc <= MAX_ARGC:
            raise ValueError(f"{name}: argc={argc} exceeds limit {MAX_ARGC}")
        if not 1 <= regs <= MAX_REGS:
            raise ValueError(f"{name}: regs={regs} outside 1..{MAX_REGS}")
        if not 0 <= shared <= MAX_SHARED:
            raise ValueError(f"{name}: shared={shared} exceeds {MAX_SHARED} bytes")
        code = raw[offsets[name] : end]
        if not code or len(code) % 32:
            raise ValueError(f"{name}: invalid code length {len(code)}")
        min_regs = max_register_used(code)
        if min_regs > regs:
            raise ValueError(f"{name}: uses at least {min_regs} regs, declared {regs}")
        exits = [
            j
            for j in range(0, len(code), 8)
            if j % 32 and unpack_from("<Q", code, j)[0] >> 52 == 0xE30
        ]
        if not exits:
            raise ValueError(f"{name}: missing EXIT instruction")
        yield name, argc, regs, shared, code


def cubin(kernels):
    sections = []
    strings = bytearray(b"\0")
    symbols = bytearray(24)
    info = bytearray()

    def string(s):
        pos = len(strings)
        strings.extend(s.encode() + b"\0")
        return pos

    def section(name, kind, data, flags=0, link=0, aux=0, align=4, stride=0):
        sections.append((string(name) if name else 0, kind, flags, data, link, aux, align, stride))
        return len(sections) - 1

    section("", 0, b"", align=0)
    section(".shstrtab", 3, strings, align=1)
    section(".strtab", 3, strings, align=1)
    first = 1 + 2 * len(kernels)
    section(".symtab", 2, symbols, link=2, aux=first, align=8, stride=24)
    section(".nv.info", 0x70000000, info, link=3)
    functions = bytearray()
    for i, (name, argc, regs, shared, code) in enumerate(kernels):
        func = first + i
        size = argc * 8
        meta = bytearray(pack("<HHIHHHH", 0x0A04, 8, 2 * i + 2, 0x140, size, 0x1903, size))
        for j in reversed(range(argc)):
            meta.extend(pack("<HHIHHI", 0x1704, 12, 0, j, j * 8, 0x21F000))
        exits = [
            j
            for j in range(0, len(code), 8)
            if j % 32 and unpack_from("<Q", code, j)[0] >> 52 == 0xE30
        ]
        meta.extend(pack("<HH", 0x1C04, 4 * len(exits)) + pack(f"<{len(exits)}I", *exits))
        text = len(sections) + 2
        section(".nv.info." + name, 0x70000000, meta, link=3, aux=text)
        section(".nv.constant0." + name, 1, bytes(320 + size), 2, aux=text)
        section(".text." + name, 1, code, 6 | (int(bool(shared)) << 20), 3, regs << 24 | func, 32)
        if shared:
            section(".nv.shared." + name, 8, bytes(shared), 3, aux=text, align=16)
        for idx in (text, text - 1):
            symbols.extend(pack("<IBBHQQ", sections[idx][0], 3, 0, idx, 0, 0))
        functions.extend(pack("<IBBHQQ", string(name), 0x12, 0x10, text, 0, len(code)))
        for tag, value in [(0x2F04, regs), (0x1104, 0), (0x1204, 0)]:
            info.extend(pack("<HHII", tag, 8, func, value))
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
    data[:64] = pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01\x33\x07",
        2,
        190,
        101,
        0,
        0,
        len(data),
        0x3D053D,
        64,
        56,
        0,
        64,
        len(sections),
        1,
    )
    return data + headers


if __name__ == "__main__":
    raw, symbols, source, output = map(Path, sys.argv[1:])
    kernels = list(entries(raw.read_bytes(), symbols.read_text(), source))
    output.write_bytes(cubin(kernels))
