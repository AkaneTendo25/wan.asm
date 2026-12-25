"""Wrap unmodified NASM text in a little-endian Pascal CUDA executable."""

import re
import sys
from pathlib import Path
from struct import pack, unpack_from


def entries(raw, symbols, source):
    offsets = {
        name: int(offset, 16)
        for offset, name in re.findall(r"^\s*[\dA-F]+\s+([\dA-F]+)\s+(\w+_sm61)\s*$", symbols, re.M)
    }
    specs = re.findall(r"^kernel (\w+),(\d+),(\d+),(\d+)", source, re.M)
    if not specs or list(offsets) != [s[0] for s in specs] or next(iter(offsets.values())):
        raise ValueError("NASM map does not match entry declarations")
    ends = list(offsets.values())[1:] + [len(raw)]
    for (name, argc, regs, shared), end in zip(specs, ends):
        code = raw[offsets[name] : end]
        if not code or len(code) % 32:
            raise ValueError(name)
        yield name, int(argc), int(regs), int(shared), code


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
    kernels = list(entries(raw.read_bytes(), symbols.read_text(), source.read_text()))
    output.write_bytes(cubin(kernels))
