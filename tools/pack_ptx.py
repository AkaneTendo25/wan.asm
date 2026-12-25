"""Encode PTX as literal runs and overlapping 16-bit backreferences."""
from collections import deque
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
        # Repeated instructions often share a longer suffix with an older match.
        candidates = last.setdefault(key, deque(maxlen=32))
        n = 0
        for pos in reversed(candidates):
            if i-pos > 65535 or len(key) < 4:
                break
            length = 4
            while length < 131 and i+length < len(data) and data[pos+length] == data[i+length]:
                length += 1
            if length > n:
                n, j = length, pos
                if n == 131:
                    break
        candidates.append(i)
        if not n:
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
    source = Path(sys.argv[1])
    data = source.read_bytes()
    if source.suffix == ".cubin":
        # Group like bytes of 16-byte instructions for the executable decoder.
        if len(data) % 16:
            raise ValueError("Expected a 16-byte aligned cubin")
        data = b"".join(data[i::16] for i in range(16))
    Path(sys.argv[2]).write_bytes(encode(data))

