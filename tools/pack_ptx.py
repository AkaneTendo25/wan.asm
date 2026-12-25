"""Encode PTX as literal runs and overlapping 16-bit backreferences."""
import sys
from pathlib import Path


def encode(data):
    if len(data) >= 1048576:
        raise ValueError("PTX exceeds the unpack buffer")
    last = {}
    out = bytearray()
    start = i = 0

    def flush():
        for j in range(start, i, 127):
            n = min(i-j, 127)
            out.append(n)
            out.extend(data[j:j+n])

    while i < len(data):
        key = data[i:i+4]
        j = last.get(key, -65536)
        last[key] = i
        if i-j > 65535 or len(key) < 4:
            i += 1
            continue
        flush()
        n = 4
        while n < 131 and i+n < len(data) and data[i+n] == data[j+n]:
            n += 1
        out.append(128+n-4)
        out.extend((i-j).to_bytes(2, 'little'))
        i += n
        start = i
    flush()
    out.append(0)
    return out


if __name__ == "__main__":
    Path(sys.argv[2]).write_bytes(encode(Path(sys.argv[1]).read_bytes()))

