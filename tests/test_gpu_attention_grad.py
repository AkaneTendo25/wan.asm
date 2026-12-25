"""Numerical and repeatability checks for flash attention backward."""
import pytest
import torch
import torch.nn.functional as F

from test_gpu_primitives import attention, ceil, context, gpu, launch


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("sq,sk", [(64, 64), (131, 131), (157, 41), (7, 133),
                                   (1560, 1560), (1560, 512), (7800, 7800), (7800, 512)])
def test_attention_grad(context, sq, sk, dim):
    heads = 3 if sq < 7800 else 1
    scale = dim ** -0.5
    q, k, v, do = [torch.randn(n, heads, dim, **gpu) for n in (sq, sk, sk, sq)]
    out, lse, _ = attention(q, k, v)
    delta = torch.empty_like(lse)
    grads = [torch.empty_like(x, dtype=torch.float32) for x in (q, k, v)]
    args = (q, k, v, out, do, lse, delta, *grads, sq, sk, heads, dim, scale)

    def backward():
        launch("flash_delta", (ceil(sq, 4), heads), *args)
        launch("flash_dq", (ceil(sq, 64), heads), *args)
        launch("flash_dkv", (ceil(sk, 64), heads), *args)

    backward()
    expected_delta = (out.float() * do.float()).sum(-1).T
    torch.testing.assert_close(delta, expected_delta, rtol=2e-5, atol=3e-6)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        a, b, c = [x.float().transpose(0, 1).requires_grad_() for x in (q, k, v)]
        p = ((a @ b.transpose(-2, -1)) * scale).softmax(-1)
        refs = torch.autograd.grad(p @ c, (a, b, c), do.float().transpose(0, 1))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

    for name, grad, ref in zip(("dQ", "dK", "dV"), grads, refs):
        x = grad.flatten()
        y = ref.transpose(0, 1).flatten()
        cos = F.cosine_similarity(x, y, dim=0).item()
        rel_l2 = ((x - y).norm() / y.norm()).item()
        print(f"{name} cos={cos:.8f} rel_l2={rel_l2:.8g}")
        assert cos > 0.9999 and rel_l2 < 1e-3, (name, cos, rel_l2)

    saved = [x.clone() for x in (delta, *grads)]
    for x in (delta, *grads):
        x.fill_(float("nan"))
    backward()
    for actual, expected in zip((delta, *grads), saved):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("sk,do_scale", [(7800, 1.0), (7800, 1e-3), (512, 1e-3)])
def test_attention_grad_12h_video(context, sk, do_scale):
    """Full 12-head video-length (T_lat=5 -> S=7800, D=128) backward parity including realistic small dO."""
    sq, heads, dim = 7800, 12, 128
    scale = dim ** -0.5
    q = torch.randn(sq, heads, dim, **gpu)
    k = torch.randn(sk, heads, dim, **gpu)
    v = torch.randn(sk, heads, dim, **gpu)
    do = (torch.randn(sq, heads, dim, device="cuda", dtype=torch.float32) * do_scale).to(torch.float16)
    out, lse, _ = attention(q, k, v)
    delta = torch.empty_like(lse)
    grads = [torch.empty_like(x, dtype=torch.float32) for x in (q, k, v)]
    args = (q, k, v, out, do, lse, delta, *grads, sq, sk, heads, dim, scale)
    launch("flash_delta", (ceil(sq, 4), heads), *args)
    launch("flash_dq", (ceil(sq, 64), heads), *args)
    launch("flash_dkv", (ceil(sk, 64), heads), *args)

    expected_delta = (out.float() * do.float()).sum(-1).T
    torch.testing.assert_close(delta, expected_delta, rtol=5e-5, atol=1e-6)

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    ref_dq = torch.empty_like(grads[0])
    ref_dk = torch.empty_like(grads[1])
    ref_dv = torch.empty_like(grads[2])
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        for h in range(heads):
            a = q[:, h, :].float().requires_grad_()
            b = k[:, h, :].float().requires_grad_()
            c = v[:, h, :].float().requires_grad_()
            p = ((a @ b.T) * scale).softmax(-1)
            dq_h, dk_h, dv_h = torch.autograd.grad(p @ c, (a, b, c), do[:, h, :].float())
            ref_dq[:, h, :] = dq_h
            ref_dk[:, h, :] = dk_h
            ref_dv[:, h, :] = dv_h
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

    for name, grad, ref in zip(("dQ", "dK", "dV"), grads, (ref_dq, ref_dk, ref_dv)):
        x = grad.flatten()
        y = ref.flatten()
        cos = F.cosine_similarity(x, y, dim=0).item()
        rel_l2 = ((x - y).norm() / y.norm()).item()
        print(f"12h S={sq}x{sk} do_scale={do_scale} {name} cos={cos:.8f} rel_l2={rel_l2:.8g}")
        assert cos > 0.9999 and rel_l2 < 1.5e-3, (name, cos, rel_l2)
