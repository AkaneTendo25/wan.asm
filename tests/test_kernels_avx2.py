import ctypes as C
import torch
import torch.nn.functional as F

lib = C.CDLL("build/libwan_kernels.so")
def ptr(t):
    assert t.is_contiguous()
    return C.c_void_p(t.data_ptr())

def test_math():
    for op, fn in enumerate([torch.exp,torch.tanh,F.silu,
                             lambda x:F.gelu(x, approximate="tanh"),
                             lambda x:3*(x/3).tanh()]):
        x = torch.linspace(-88,88,100003)
        y = x.clone()
        lib.activation(ptr(y),len(x),op)
        ref = fn(x.double()).float()
        if op == 0:
            assert ((y-ref)/ref).abs().max() < 1e-5
            assert (y-ref)[x.abs()<=10].abs().max() < 1e-5
        else:
            assert (y-ref).abs().max() < 1e-5
    for n in (32,128):
        y = torch.empty(2*n)
        lib.sinusoidal(ptr(y),1000,n)
        a = 1000*10000**(-torch.arange(n,dtype=torch.double)/n)
        assert (y-torch.cat([a.cos(),a.sin()])).abs().max()<1e-5

from tools.bench_gemm import pack

def check(y,ref,tol=1e-4,cos=0.99995):
    assert (y-ref).abs().max()<tol
    assert F.cosine_similarity(y.flatten(),ref.flatten(),dim=0)>cos

def test_gemm():
    for m,n,k in [(1,3,7),(5,17,32),(49,33,65),(120,128,128)]:
        a,b = torch.randn(m,k),torch.randn(n,k)
        y = torch.empty(m,n)
        lib.gemm32(ptr(a),ptr(b),ptr(y),m,n,k)
        check(y,a@b.T)
        w = pack(b)
        lib.gemm_avx2(ptr(a),ptr(w),ptr(y),m,n,k)
        check(y,a@b.half().float().T,1e-3,0.9999)

from tools.reference import wan,sdpa

def test_norm_patch():
    x = torch.randn(48,128)
    for rms in (0,1):
        layer = (wan.WanRMSNorm(128,1e-6) if rms else
                 wan.WanLayerNorm(128,elementwise_affine=True))
        layer.weight.data.normal_()
        if not rms:
            layer.bias.data.normal_()
        y = torch.empty_like(x)
        lib.norm(ptr(x),ptr(y),ptr(layer.weight),
                 None if rms else ptr(layer.bias),48,rms)
        check(y,layer(x))
    x = torch.randn(16,3,8,8)
    y = torch.empty(48,64)
    lib.patch(ptr(x),ptr(y),0)
    check(y,x.view(16,3,4,2,4,2).permute(1,2,4,0,3,5).reshape(48,64))
    lib.patch(ptr(y),ptr(x),1)
    check(x,y.view(3,4,4,2,2,16).permute(5,0,1,3,2,4).reshape_as(x))

def test_rope_attention():
    for d in (64,128):
        q = torch.randn(1,48,2,d)
        p = 2*(d//6)
        freq = torch.cat([wan.rope_params(4,n) for n in (d-2*p,p,p)],1)
        ref = wan.rope_apply(q,torch.tensor([[3,4,4]]),freq)
        lib.rope(ptr(q),d)
        check(q,ref)
        for n in (16,48):
            k,v = [torch.randn(1,n,2,d) for _ in range(2)]
            y = torch.empty_like(q)
            lib.attention(ptr(q),ptr(k),ptr(v),ptr(y),n,d)
            check(y,sdpa(q,k,v))

def test_combine():
    a,b = torch.randn(48,128),torch.randn(48,128)
    p = torch.randn(6,128)
    for i in (0,3):
        lib.combine(ptr(b),ptr(a),ptr(p[i]),0)
        ref = a*(1+p[i+1])+p[i]
        check(b,ref)
        lib.combine(ptr(b),ptr(a),ptr(p[i+2]),1)
        check(b,ref+a*p[i+2])
        lib.combine(ptr(b),ptr(a),None,1)
        check(b,ref+a*p[i+2]+a)

def test_conv_decoder(tmp_path):
    import export_wbin as ex
    torch.manual_seed(42)
    model = ex.decoder()
    path = tmp_path/"tae.wbin"
    ex.export_decoder(path,model)
    raw = path.read_bytes()
    x = torch.randn(1,3,16,4,4)
    layer = model[1]
    y = torch.empty(3,32,4,4)
    w = pack(layer.weight.flatten(1))
    lib.conv(ptr(x),ptr(y),ptr(w),ptr(layer.bias),4,(C.c_int*4)(16,32,3,3))
    check(y,layer(x[0]))
    y = torch.empty(1,9,3,32,32)
    latent = x.transpose(1,2).contiguous()
    lib.decode(raw,len(raw),ptr(latent),4,ptr(y))
    check(y,ex.decode_ref(model,x),2e-3,0.9995)
