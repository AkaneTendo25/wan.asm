import ctypes as C
from time import perf_counter
import numpy as np
import torch


def pack(w):
    n, k = w.shape
    p = torch.nn.functional.pad(w.half(), (0, 0, 0, (-n) % 16))
    return torch.nn.functional.pad(p.view(-1, 16, k).transpose(1, 2),
                                   (0, 0, 0, k % 2)).contiguous()


def pack_i8(w):
    w = w.detach().float()
    n, k = w.shape
    n_pad = (n + 15) & ~15
    k_pad = (k + 3) & ~3
    w_scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    w_q = (w / w_scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    w_zp = (-128 * w_q.to(torch.int32).sum(dim=1)).to(torch.int32)
    wq_pad = torch.nn.functional.pad(w_q, (0, k_pad - k, 0, n_pad - n))
    packed = wq_pad.view(n_pad // 16, 16, k_pad // 4, 4).permute(0, 2, 1, 3).contiguous()
    sc_pad = torch.nn.functional.pad(w_scale.float(), (0, n_pad - n)).contiguous()
    zp_pad = torch.nn.functional.pad(w_zp.to(torch.int32), (0, n_pad - n)).contiguous()
    return packed.numpy().tobytes() + sc_pad.numpy().tobytes() + zp_pad.numpy().tobytes()


def ref_i8(a, w):
    w = w.detach().float()
    a = a.detach().float()
    w_scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    w_q = (w / w_scale[:, None]).round().clamp(-127, 127).to(torch.int32)
    a_max = a.abs().amax(dim=1, keepdim=True)
    a_scale = a_max / 127.0
    inv = torch.where(a_max > 0, 127.0 / a_max.clamp(min=1e-30), torch.zeros_like(a_max))
    a_q = (a * inv).round().clamp(-127, 127).to(torch.int32)
    return (a_q.float() @ w_q.float().T) * a_scale * w_scale[None, :]


if __name__ == "__main__":
    lib = C.CDLL("build/libwan_kernels.so")
    lib.pool_start(16)
    for m, k, n in [(2240, 1536, 8960), (2240, 8960, 1536)]:
        torch.manual_seed(0)
        a = torch.randn(m, k)
        b = torch.randn(n, k)
        w16 = pack(b)
        wi8 = np.frombuffer(pack_i8(b), dtype=np.uint8).copy()
        c16 = torch.empty(m, n)
        ci8 = torch.empty(m, n)
        t16 = []
        for _ in range(5):
            s = perf_counter()
            lib.gemm_avx2(C.c_void_p(a.data_ptr()), C.c_void_p(w16.data_ptr()), C.c_void_p(c16.data_ptr()), m, n, k)
            t16.append(perf_counter() - s)
        ti8 = []
        for _ in range(5):
            s = perf_counter()
            lib.gemm_i8(C.c_void_p(a.data_ptr()), C.c_void_p(wi8.ctypes.data), C.c_void_p(ci8.data_ptr()), m, n, k)
            ti8.append(perf_counter() - s)
        torch.testing.assert_close(c16[::113, ::107], a[::113] @ b[::107].half().float().T, atol=0.002, rtol=0)
        r_i8 = ref_i8(a[::113], b[::107])
        torch.testing.assert_close(ci8[::113, ::107], r_i8, atol=0.01, rtol=1e-3)
        g16 = 2 * m * n * k / 1e9 / sorted(t16)[2]
        gi8 = 2 * m * n * k / 1e9 / sorted(ti8)[2]
        print(f"{m}x{k}x{n} (16t) | FP16: {g16:.1f} GFLOP/s ({sorted(t16)[2]*1e3:.1f}ms) | INT8 VNNI: {gi8:.1f} GOPS ({sorted(ti8)[2]*1e3:.1f}ms) | speedup={gi8/g16:.2f}x")
    lib.pool_stop()
