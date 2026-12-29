"""Offline TAEHV encoder parity and warm CPU latency."""
import ctypes as C
import os
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys
from time import perf_counter

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import export_wbin as ex


@pytest.fixture(scope="module")
def lib():
    subprocess.run(["make", "build/libwan_kernels.so"], cwd=ROOT, check=True)
    dll = C.CDLL(str(ROOT / "build/libwan_kernels.so"))
    dll.taehv_enc_scratch.argtypes = [C.c_uint] * 3
    dll.taehv_enc_scratch.restype = C.c_size_t
    dll.taehv_enc.argtypes = [C.c_void_p] * 4 + [C.c_uint] * 3
    return dll


@pytest.fixture(scope="module", params=["fixture", "checkpoint"])
def encoder(request, tmp_path_factory):
    src = None
    if request.param == "checkpoint":
        src = Path(os.environ.get("WAN_TAEHV_CHECKPOINT", ROOT / "build" / "taew2_1.pth"))
    if src and not src.exists():
        pytest.skip("optional Wan 2.1 checkpoint absent")
    path = tmp_path_factory.mktemp("encoder") / "TAEHV_ENC.WBIN"
    model = ex.export_taehv_enc(path, src)
    if src:
        # Load the original weights independently of WBIN packing and rounding.
        model = ex.tae["_TAEHVCore"](checkpoint_path=str(src)).eval()
    return request.param, path.read_bytes(), model


def test_export_rng(monkeypatch, tmp_path):
    state = torch.get_rng_state()
    for name in ("manual_seed_all", "get_rng_state", "device_count"):
        monkeypatch.setattr(torch.cuda, name, lambda *args: pytest.fail("unexpected CUDA RNG access"))
    ex.export_taehv_enc(tmp_path / "fixture.wbin")
    assert torch.equal(state, torch.get_rng_state())


def test_table(encoder):
    _, blob, model = encoder
    assert struct.unpack_from("<8sII12II", blob) == (
        b"WANASM01", 1, 8, 3, 64, 16, 2, 2, 1, 8, 0, 0, 0, 0, 1, 64)
    pos = 128 + 64 * 64
    for i, tensor in enumerate(model.encoder.state_dict().values()):
        n = tensor.size(0)
        k = tensor.numel() // n if tensor.ndim == 4 else 0
        size = n * (((k + 1) & ~1) * 2 if k else 4)
        assert struct.unpack_from("<IIQQIII", blob, 128 + 64*i) == (
            i, 2 if k else 0, pos, size, 2 if k else 1, n, k)
        pos += size
    assert pos == len(blob) == 2949824


def test_invalid(lib, encoder):
    _, blob, _ = encoder
    assert not lib.taehv_enc_scratch(7, 8, 1)
    assert not lib.taehv_enc_scratch(8, 8, 0)
    broken = bytearray(blob)
    broken[128 + 8] ^= 1
    assert lib.taehv_enc(bytes(broken), None, None, None, 8, 8, 1) == -1


@pytest.mark.parametrize("t,h,w,threads", [
    (1, 192, 320, 1), (1, 192, 320, 8), (1, 64, 64, 1),
    (2, 8, 8, 1), (5, 40, 56, 4),
])
@torch.inference_mode()
def test_encode(lib, encoder, t, h, w, threads):
    name, blob, model = encoder
    x = torch.rand(t, h, w, 3, generator=torch.Generator().manual_seed(7))
    rgb = x.permute(0, 3, 1, 2).unsqueeze(0).contiguous()
    ref = model.encode_video(rgb, parallel=True, show_progress_bar=False)
    if t > 1:
        seq = model.encode_video(rgb, parallel=False, show_progress_bar=False)
        torch.testing.assert_close(seq, ref, rtol=1e-4, atol=2e-4)
    ref = ref[0].transpose(0, 1).contiguous()
    y = torch.full((16, (t+3)//4, h//8, w//8), float("nan"))
    size = lib.taehv_enc_scratch(h, w, t)
    scratch = torch.empty(size + 64, dtype=torch.uint8)
    scratch[size:].fill_(123)
    args = blob, x.data_ptr(), y.data_ptr(), scratch.data_ptr(), h, w, t
    lib.pool_start(threads)
    try:
        assert lib.taehv_enc(*args) == 0
        times = []
        for _ in range(5 if w == 320 else 1):
            start = perf_counter()
            assert lib.taehv_enc(*args) == 0
            times.append((perf_counter() - start) * 1000)
    finally:
        lib.pool_stop()
    assert scratch[size:].eq(123).all()
    cos = torch.cosine_similarity(y.double().flatten(), ref.double().flatten(), dim=0).item()
    err = (y - ref).abs().max().item()
    print(f"{name} {w}x{h} T={t} cos_sim={cos:.15f} max_abs={err:.8g} "
          f"threads={threads} median={median(times):.3f} ms")
    assert cos > 0.999
    assert err < 2e-3
