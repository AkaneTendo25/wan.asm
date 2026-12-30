"""CUDA graph driver lifecycle and four-step WanTiny parity."""
import ctypes as C
from pathlib import Path
import subprocess as sp
import sys

import pytest
import torch

import export_wbin as ex

BUILD = Path(__file__).resolve().parents[1] / "build"
EXE = BUILD / ("wan_gpu.exe" if sys.platform == "win32" else "wan_gpu.asm.bin")


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CUDA driver exports")
def test_stream_graph_lifecycle():
    torch.cuda.init()
    src = torch.arange(513, dtype=torch.float16, device="cuda")
    dst = torch.full_like(src, -1, dtype=torch.float32)
    torch.cuda.synchronize()
    lib = C.CDLL(str(BUILD / "libwan_gpu.so"))
    ptr, u32 = C.c_void_p, C.c_uint32
    out = C.POINTER(ptr)
    signatures = {
        "stream_create": [out, u32], "stream_destroy": [ptr], "stream_sync": [ptr],
        "set_stream": [ptr], "get_stream": [],
        "stream_begin_capture": [ptr, u32], "stream_end_capture": [ptr, out],
        "graph_instantiate": [out, ptr], "graph_launch": [ptr, ptr],
        "graph_exec_destroy": [ptr], "graph_destroy": [ptr],
    }
    for name, args in signatures.items():
        fn = getattr(lib, "wan_gpu_" + name)
        fn.argtypes = args
        fn.restype = ptr if name == "get_stream" else C.c_int

    stream, graph, executable = ptr(), ptr(), ptr()
    slots = (C.c_uint64 * 3)(src.data_ptr(), dst.data_ptr(), src.numel())
    assert lib.wan_gpu_init() == 0
    try:
        assert lib.wan_gpu_get_stream() is None
        assert lib.wan_gpu_stream_create(C.byref(stream), 1) == 0 and stream.value
        assert lib.wan_gpu_set_stream(stream) == 0
        assert lib.wan_gpu_get_stream() == stream.value
        assert lib.wan_gpu_stream_begin_capture(stream, 2) == 0
        try:
            assert lib.wan_gpu_f16_to_f32(slots, 3, 1, 1) == 0
        finally:
            assert lib.wan_gpu_stream_end_capture(stream, C.byref(graph)) == 0
        assert graph.value
        assert lib.wan_gpu_graph_instantiate(C.byref(executable), graph) == 0
        assert executable.value
        torch.cuda.synchronize()
        assert (dst == -1).all()
        for value in (23, 71):
            src.fill_(value)
            torch.cuda.synchronize()
            assert lib.wan_gpu_graph_launch(executable, stream) == 0
            assert lib.wan_gpu_stream_sync(stream) == 0
            assert (dst == value).all()
    finally:
        status = [lib.wan_gpu_set_stream(None)]
        if executable.value:
            status.append(lib.wan_gpu_graph_exec_destroy(executable))
        if graph.value:
            status.append(lib.wan_gpu_graph_destroy(graph))
        if stream.value:
            status.append(lib.wan_gpu_stream_destroy(stream))
        status.append(lib.wan_gpu_shutdown())
        assert not any(status), status


@pytest.mark.parametrize("xray", [False, True], ids=["graph", "graph-xray"])
def test_cuda_graph_parity(tmp_path, xray):
    _, _, noise, _ = ex.fixtures(tmp_path)
    args = [EXE, "--weights", "WanTiny.wbin", "--noise", "noise.bin",
            "--prompt", "prompt.bin", "--frames", "3", "--height", "8",
            "--width", "8", "--steps", "4", "--shift", "1.0"]

    def run(filename, *flags):
        sp.run([*args, "--dump-latent", filename, *flags], cwd=tmp_path,
               check=True, timeout=120)
        raw = (tmp_path / filename).read_bytes()
        assert len(raw) == noise.numel() * 4
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).double()

    backends = {"fp16": []}
    if torch.cuda.get_device_capability() >= (12, 0):
        backends["mxfp4"] = ["--mxfp4"]
    for backend, flags in backends.items():
        eager = run(f"{backend}-eager.bin", *flags)
        actual = run(f"{backend}-graph.bin", *flags, "--cuda-graph", *(["--xray"] if xray else []))
        assert torch.cosine_similarity(actual, eager, 0) >= .999999
        assert (actual - eager).abs().max() <= 1e-4
