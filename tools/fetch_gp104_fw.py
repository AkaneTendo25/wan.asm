"""Fetch the GP104 linux-firmware set and verify each SHA256 digest."""
import argparse
import hashlib
import json
from pathlib import Path
import posixpath
from urllib.request import Request, urlopen

BASE = "https://gitlab.com/kernel-firmware/linux-firmware/-/raw/main/"
CACHE = Path(__file__).resolve().parents[1] / "FW/GP104"
FILES = json.loads(Path(__file__).with_name("gp104_fw.json").read_text())


def read_remote(name):
    with urlopen(Request(BASE + name, headers={"User-Agent": "curl/8.0"}), timeout=30) as f:
        return f.read()


def verify(data, row):
    name, _, size, digest = row
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unrecognized firmware {name}")


def fetch(out=CACHE):
    paths = {}
    for line in read_remote("WHENCE").decode().splitlines():
        if line.startswith(("File: nvidia/gp104/", "Link: nvidia/gp104/")):
            name, *link = line.split()[1::2]
            paths[name[13:]] = (posixpath.normpath(posixpath.join(posixpath.dirname(name), link[0]))
                                if link else name)
    for row in FILES:
        name, source, size, digest = row
        if paths.get(name) != source:
            raise ValueError(f"WHENCE changed for {name}")
        path = out / name
        if not path.exists():
            data = read_remote(source)
            verify(data, row)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        verify(path.read_bytes(), row)
        print(name, size, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=CACHE, help="firmware directory (default FW/GP104)")
    fetch(parser.parse_args().out)
