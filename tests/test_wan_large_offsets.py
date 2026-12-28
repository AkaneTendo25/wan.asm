"""Exercise the actual WBIN validator and LoRA parser without CUDA allocations."""
import ctypes as C
import json
import mmap
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from unittest import SkipTest

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
           "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
           "ffn.0", "ffn.2")
OFFSETS = (1, 3, 5, 7, 13, 15, 17, 19, 23, 25)

# Stop at the first device allocation and return its full byte count.
PROBE = """
%define UEFI
%include "sys/memory.asm"
section .text
global check_wbin
check_wbin:
 mov rax,rdi
 mov rdx,rsi
 xor edi,edi
 jmp validate
fatal:
 mov rax,-1
 ret
allocate:
deallocate:
 ret
global wan_gpu_alloc, wan_gpu_free, wan_gpu_htod, wan_gpu_sync
global wan_gpu_gemm_fp16, wan_gpu_lora_pack, wan_gpu_lora_hot_merge_fp16
wan_gpu_alloc:
 mov [requested],rsi
 mov eax,1
 ret
global allocation_size
allocation_size:
 mov rax,[requested]
 ret
section .bss
requested: resq 1
section .text
wan_gpu_free:
wan_gpu_htod:
wan_gpu_sync:
wan_gpu_gemm_fp16:
wan_gpu_lora_pack:
wan_gpu_lora_hot_merge_fp16:
 ud2
"""


def check_model(lib, layers, dim, hidden, rank):
    count = 15 + 27 * layers
    table = C.create_string_buffer(128 + 64 * count)
    struct.pack_into("<8sII13I", table, 0, b"WANASM01", 1, 0, dim, hidden, dim//128,
                     layers, 16, 16, 256, 4096, 512, 1, 2, 2, count)
    weights = (C.c_uint64 * 17400)()
    tensors = {}
    payload = 0
    pos = len(table)
    ids = list(range(15)) + [1000+64*l+i for l in range(layers) for i in range(27)]
    for index, key in enumerate(ids):
        layer, field = divmod(key - 1000, 64)
        if layer >= 0 and field in OFFSETS:
            m, n = hidden if field == 23 else dim, hidden if field == 25 else dim
            weights[key] = 1
            base = f"blocks.{layer}.{MODULES[OFFSETS.index(field)]}"
            for suffix, shape in ((".lora_A.weight", [rank, n]),
                                  (".lora_B.weight", [m, rank]), (".alpha", [])):
                end = payload + (2*shape[0]*shape[1] if shape else 2)
                tensors[base+suffix] = dict(dtype="F16", shape=shape, data_offsets=[payload, end])
                payload = end
        else:
            m, n = 16, 32  # unused entries only need valid, disjoint spans
        size = m*n*2
        struct.pack_into("<IIQQI4I2I", table, 128+64*index, key, 2, pos, size, 2, m, n, 0, 0, m, n)
        pos += size
    assert len(tensors) == 30*layers
    assert lib.check_wbin(table, pos) == C.addressof(table)
    assert lib.check_wbin(table, pos-1) == -1
    if layers == 40:
        assert pos > 2**32 and payload > 2**32
        assert lib.check_wbin(table, pos % 2**32) == -1

    def parse():
        header = json.dumps(dict(reversed(list(tensors.items())))).encode()
        # Anonymous pages stay uncommitted except for the header and scalar reads.
        with mmap.mmap(-1, 8+len(header)+payload, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as data:
            data.write(struct.pack("<Q", len(header)) + header)
            ptr = C.addressof(C.c_char.from_buffer(data))
            return lib.gpu_lora(ptr, len(data), table, weights, 1.)

    assert parse() == 1 and lib.allocation_size() == payload
    last = tensors[base+".alpha"]["data_offsets"]
    last[:] = [v-2 for v in last]  # overlap with preceding matrix
    assert parse() == -1
    last[:] = [2**64, 2**64+2]
    assert parse() == -1


def test_large_offsets():
    if sys.platform != "linux" or C.sizeof(C.c_void_p) != 8:
        raise SkipTest("requires Linux x86-64 NASM")
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
        path = Path(tmp)
        (path/"probe.asm").write_text(PROBE)
        for src, obj in ((path/"probe.asm", "probe.o"), (ROOT/"asm/gpu/lora.asm", "lora.o")):
            subprocess.run(["nasm", "-f", "elf64", f"-I{ROOT}/asm/", src, "-o", path/obj], check=True)
        subprocess.run(["ld", "-shared", "-Bsymbolic", "-z", "noexecstack", "probe.o", "lora.o",
                        "-o", "probe.so"], cwd=path, check=True)
        lib = C.CDLL(str(path/"probe.so"))
        lib.check_wbin.restype = C.c_int64
        lib.check_wbin.argtypes = [C.c_void_p, C.c_size_t]
        lib.gpu_lora.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p, C.c_float]
        lib.allocation_size.restype = C.c_uint64
        check_model(lib, 30, 1536, 8960, 16)
        check_model(lib, 40, 5120, 13824, 512)


if __name__ == "__main__":
    test_large_offsets()
    print("WBIN and LoRA offsets OK (30L, 40L, 1200 tensors)")
