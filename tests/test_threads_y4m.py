from test_kernels_avx2 import lib,ptr,torch,pack

def test_threads():
    a = torch.randn(97,33)
    b = torch.randn(71,33).half().float()
    w = pack(b)
    y = torch.empty(97,71)
    lib.pool_start(8)
    try:
        for i in range(1000):
            a[:,0] = i%17
            y.fill_(float("nan"))
            lib.gemm_avx2(ptr(a),ptr(w),ptr(y),97,71,33)
            torch.testing.assert_close(y,a@b.T,atol=1e-4,rtol=0)
    finally:
        lib.pool_stop()

def yuv_ref(rgb):
    rgb = rgb.double()*255
    matrix = rgb.new_tensor([[.299,.587,.114],[-.168736,-.331264,.5],[.5,-.418688,-.081312]])
    y,u,v = torch.einsum("ij,jhw->ihw",matrix,rgb)
    def chroma(x):
        return torch.nn.functional.avg_pool2d(x[None],2)[0]+128
    return b"".join(x.round().clamp(0,255).byte().numpy().tobytes()
                    for x in (y,chroma(u),chroma(v)))

def test_y4m(tmp_path):
    torch.manual_seed(29)
    rgb = torch.rand(9,3,64,64)
    buf = torch.empty(12,dtype=torch.uint8)
    for w,h in [(3,2),(4,1),(0,2)]:
        assert lib.yuv(ptr(rgb),ptr(buf),w,h)==-1
    small = torch.rand(3,2,4)
    small[:, :, :2] = torch.tensor([1.,0.,0.])[:,None,None]
    assert lib.yuv(ptr(small),ptr(buf),4,2)==0
    assert buf.numpy().tobytes()==yuv_ref(small)
    path = tmp_path/"out.y4m"
    with path.open("wb") as f:
        lib.video(f.fileno(),ptr(rgb))
    assert path.read_bytes()==(
        b"YUV4MPEG2 W64 H64 F16:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n"+
        b"".join(b"FRAME\n"+yuv_ref(frame) for frame in rgb))
