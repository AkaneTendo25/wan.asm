"""Input gradients against float32 autograd on the exact stored activations."""
import pytest
import torch
import torch.nn.functional as F

from test_gpu_primitives import ceil, context, gpu, launch


def check(actual, expected):
    a, b = actual.flatten(), expected.flatten()
    cos = F.cosine_similarity(a, b, dim=0).item()
    rel = ((a - b).norm() / b.norm()).item()
    print(f"cos={cos:.9f} rel_l2={rel:.7g}")
    assert cos > 0.9999 and rel < 1e-3, (cos, rel)


@pytest.mark.parametrize("width", [17, 127, 1536])
def test_norm_grads(width):
    rows, eps = 13, 1e-6
    x = torch.randn(rows, width, **gpu)
    xf = x.float().requires_grad_()
    dy, residual = torch.randn(2, rows, width, device="cuda")
    gamma, scale, gate = torch.randn(3, width, device="cuda")
    dx = torch.empty_like(dy)
    for weight in (None, gamma):
        args = (x, dy, dx, width, eps, 0 if weight is None else weight)
        launch("wan_rmsnorm_bwd", (rows,), *args)
        y = F.rms_norm(xf, (width,), weight, eps)
        check(dx, torch.autograd.grad(y, xf, dy)[0])

        for s, g, r in [(0, 0, 0), (scale, 0, residual), (scale, gate, residual)]:
            launch("layernorm_adaln_bwd", (rows,), *args, s, g, r)
            y = F.layer_norm(xf, (width,), weight, eps=eps) * (1 + s)
            if g is gate:
                y = y * gate
            check(dx, torch.autograd.grad(y, xf, dy)[0] + r)


@pytest.mark.parametrize("name", ["gelu_tanh", "silu"])
def test_activation_grad(name):
    x = torch.randn(4099, **gpu) * 3
    xf = x.float().requires_grad_()
    dy = torch.randn_like(xf)
    dx = torch.empty_like(dy)
    launch(name + "_bwd", (ceil(x.numel()),), x, dy, dx, x.numel())
    y = F.gelu(xf, approximate="tanh") if name == "gelu_tanh" else F.silu(xf)
    check(dx, torch.autograd.grad(y, xf, dy)[0])


def test_rope_grad():
    rows, heads, half = 13, 3, 64
    angle = torch.randn(rows, half, device="cuda", dtype=torch.double)
    cos, sin = angle.cos(), angle.sin()
    dy = torch.randn(rows, heads, half, 2, device="cuda")
    dx = torch.empty_like(dy)
    pairs = dy.numel() // 2
    launch("rope_3d_bwd", (ceil(pairs),), dy, dx, cos, sin, pairs, heads, half)
    x = torch.zeros_like(dy, requires_grad=True)
    y = torch.view_as_real(torch.view_as_complex(x) * torch.complex(cos.float(), sin.float())[:, None])
    check(dx, torch.autograd.grad(y, x, dy)[0])


def test_unpatchify_grad():
    f, h, w = 3, 6, 10
    dy = torch.randn(16, f, h, w, device="cuda")
    dx = torch.empty(f, h // 2, w // 2, 2, 2, 16, device="cuda")
    launch("unpatchify_head_bwd", (ceil(dy.numel()),), dy, dx, dy.numel(), f, h, w)
    expected = dy.view(16, f, h // 2, 2, w // 2, 2).permute(1, 2, 4, 3, 5, 0)
    assert torch.equal(dx, expected)


@pytest.mark.parametrize("n,t", [(17, 0.), (4099, .375), (1024, 1.)])
def test_flow_matching(n, t):
    x = torch.randn(n, **gpu)
    noise = torch.randn(n, device="cuda")
    pred = torch.randn_like(noise, requires_grad=True)
    xt, grad = torch.empty_like(noise), torch.empty_like(noise)
    loss = torch.zeros((), device="cuda")
    target = noise - x.float()
    ref = F.mse_loss(pred, target)
    for p, g, l in [(0, 0, 0), (pred, grad, loss)]:
        xt.fill_(float("nan"))
        launch("flow_matching_loss_bwd", (ceil(n),), x, noise, p, xt, g, l, n, t)
        check(xt, (1 - t) * x.float() + t * noise)
    check(grad, torch.autograd.grad(ref, pred)[0])
    torch.testing.assert_close(loss, ref, rtol=1e-5, atol=1e-6)
