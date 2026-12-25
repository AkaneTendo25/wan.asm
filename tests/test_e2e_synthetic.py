from pathlib import Path
import subprocess as sp
import torch
import torch.nn.functional as F
import export_wbin as ex
from test_threads_y4m import yuv_ref

BIN = Path("build/wan.asm.bin").resolve()

def test_elf():
    assert BIN.stat().st_size < 131072
    assert BIN.read_bytes()[:6]==b"\x7fELF\x02\x01"
    assert BIN.read_bytes()[16:18]==b"\x02\x00"
    assert "not a dynamic executable" in sp.run(
        ["ldd",BIN],stdout=sp.PIPE,stderr=sp.STDOUT,text=True).stdout
    dynamic = sp.check_output(["readelf","-d","build/libwan_kernels.so"])
    assert b"TEXTREL" not in dynamic and b"NEEDED" not in dynamic
    assert not [p for p in Path(".").rglob("*") if p.suffix in (".c",".cpp")]

def compare(name,got,ref):
    ref = ref.flatten().double()
    got = got.flatten().double()
    cos = F.cosine_similarity(got,ref,dim=0).item()
    rel = ((got-ref).norm()/ref.norm()).item()
    print(f"{name} cos={cos:.10f} rel_l2={rel:.3g}")
    assert cos>0.999 and rel<5e-3

def read(path):
    return torch.frombuffer(bytearray(path.read_bytes()),dtype=torch.float32)

@torch.no_grad()
def test_forward(tmp_path):
    model,dec,noise,prompt = ex.fixtures(tmp_path)
    assert model.head.head.weight.count_nonzero() and model.head.head.bias.count_nonzero()
    trace = []
    def hook(layer,inputs,out):
        if layer is model.patch_embedding:
            out = out.flatten(2).transpose(1,2)
        trace.append(out.flatten().clone())
    for layer in (model.patch_embedding,*model.blocks,model.head):
        layer.register_forward_hook(hook)
    cmd = [BIN,"--weights","WanTiny.wbin","--noise","noise.bin","--prompt",
           "prompt.bin","--trace","layers","--dump-latent","result","--threads","4"]
    for one in (True,False):
        args = ["--one-step"] if one else ["--taehv","TAEHVTiny.wbin","--out","out.y4m"]
        sp.run(cmd+args,cwd=tmp_path,check=True,timeout=60)
        trace.clear()
        x = noise.clone()
        sigmas = [1.,.75,.5,.25,0.]
        times = [500.] if one else [1000.,750.,500.,250.]
        for i,t in enumerate(times):
            velocity = model([x],torch.tensor([t]),[prompt],48)[0]
            x = velocity if one else x+(sigmas[i+1]-sigmas[i])*velocity
        layers = read(tmp_path/"layers")
        for i,ref in enumerate(trace):
            name = ("patch","block0","block1","head")[i%4]
            compare(f"t={times[i//4]} {name}",layers[:ref.numel()],ref)
            layers = layers[ref.numel():]
        assert layers.numel()==0
        compare(f"{len(times)}-step latent",read(tmp_path/"result"),x)
        video = tmp_path/"out.y4m"
        if one:
            assert not video.exists()
        else:
            rgb = ex.decode_ref(dec,x.transpose(0,1)[None])[0]
            assert rgb.shape==(9,3,64,64)
            header,data = video.read_bytes().split(b"\n",1)
            assert header==b"YUV4MPEG2 W64 H64 F16:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL"
            assert len(data)==9*6150
            for i,frame in enumerate(rgb):
                chunk = data[i*6150:(i+1)*6150]
                assert chunk[:6]==b"FRAME\n"
                assert max(abs(a-b) for a,b in zip(chunk[6:],yuv_ref(frame),strict=True))<=1

def test_invalid_weights(tmp_path):
    ex.fixtures(tmp_path)
    path = tmp_path/"WanTiny.wbin"
    blob = path.read_bytes()
    cmd = [BIN,"--one-step","--weights",path,"--prompt","prompt.bin","--seed","42",
           "--dump-latent","seeded"]
    sp.run(cmd,cwd=tmp_path,check=True,timeout=10)
    assert read(tmp_path/"seeded").isfinite().all()
    for offset in (0,8,12,16,64,128,136,144,152,156,172):
        bad = bytearray(blob)
        bad[offset] ^= 1
        path.write_bytes(bad)
        assert sp.run(cmd,cwd=tmp_path,timeout=10).returncode==2
    path.write_bytes(blob[:200])
    assert sp.run(cmd,cwd=tmp_path,timeout=10).returncode==2
