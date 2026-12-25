import ctypes as C
import json
import subprocess as sp
import sys

import pytest
import torch
from safetensors.torch import save_file

import export_wbin as ex
from test_e2e_synthetic import BIN, compare, read
from test_threads_y4m import yuv_ref


@pytest.mark.parametrize("wide", [False, True])
@torch.no_grad()
def test_rectangular_wan(tmp_path, wide):
    torch.manual_seed(77)
    d, f, n, freq, text, length = ((1536,8960,1,256,4096,512) if wide else
                                    (256,512,3,64,128,24))
    t,h,w = (1,4,6) if wide else (2,6,10)
    model = ex.wan.WanModel(model_type="t2v", patch_size=(1,2,2), text_len=length,
        in_dim=16, dim=d, ffn_dim=f, freq_dim=freq, text_dim=text, out_dim=16,
        num_heads=d//128, num_layers=n, qk_norm=True, cross_attn_norm=True, eps=1e-6)
    torch.nn.init.xavier_uniform_(model.head.head.weight)
    ex.export(tmp_path/"wan",model,1,[d,f,d//128,n,16,16,freq,text,length,1,2,2],ex.wan_ids(n))
    prompt = torch.randn(13,text)
    noise = torch.randn(16,t,h,w)
    prompt.numpy().tofile(tmp_path/"prompt")
    noise.numpy().tofile(tmp_path/"noise")
    cmd = [BIN,"--weights","wan","--prompt","prompt","--noise","noise","--threads","4",
           "--dump-latent","result","--frames",str(t),"--height",str(h),"--width",str(w)]
    for shift,steps in ([(None,1)] if wide else [(None,1),(0,4),(5,4),(2.5,3),("custom",4)]):
        if shift == "custom":
            args = ["--timesteps","1000,800,600,400"]
        else:
            args = ["--one-step"] if shift is None else ["--shift",str(float(shift)),"--steps",str(steps)]
        sp.run(cmd+args,cwd=tmp_path,check=True,timeout=90)
        x = noise.clone()
        sigmas = torch.linspace(1,0,steps+1,dtype=torch.float64)
        if shift == "custom":
            sigmas = torch.tensor([1.,.8,.6,.4,0.],dtype=torch.float64)
        elif shift:
            sigmas = shift*sigmas/(1+(shift-1)*sigmas)
        for a,b in zip(sigmas,sigmas[1:]):
            time = 500. if shift is None else float(a)*1000
            v = model([x],torch.tensor([time]),[prompt],t*h*w//4)[0]
            x = v if shift is None else x+float(b-a)*v
        compare(f"d={d} shift={shift}",read(tmp_path/"result"),x)
    for extra in (["--width","5"],["--frames","3"],["--steps","0"],["--shift","nan"],["--timesteps","500,600"]):
        assert sp.run(cmd+extra,cwd=tmp_path,timeout=10).returncode == 2
    for size in (1, (length+1)*text*4):
        (tmp_path/"prompt").write_bytes(bytes(size))
        assert sp.run(cmd,cwd=tmp_path,timeout=10).returncode == 2


@torch.no_grad()
def test_real_decoder(tmp_path):
    torch.manual_seed(14)
    state = ex.tae["_TAEHVCore"](None,latent_channels=16).state_dict()
    key = "decoder.7.conv.weight"
    original = state[key]
    state[key] = torch.cat([torch.zeros_like(original),original])
    torch.save(state,tmp_path/"taew2_1.pth")
    model = ex.convert_tae(tmp_path/"taew2_1.pth",tmp_path/"dec")
    assert torch.equal(model.state_dict()[key],original.half().float())
    latent = torch.randn(1,2,16,4,6)
    ref = model.decode_video(latent,show_progress_bar=False)[0]
    assert ref.shape == (5,3,32,48)
    x = latent[0].transpose(0,1).contiguous()
    rgb = torch.empty(5,3,32,48)
    lib = C.CDLL("build/libwan_kernels.so")
    blob = (tmp_path/"dec").read_bytes()
    lib.decode_rect(blob,len(blob),C.c_void_p(x.data_ptr()),4,C.c_void_p(rgb.data_ptr()),6,2)
    err = (rgb-ref).abs().max().item()
    cos = torch.cosine_similarity(rgb.flatten(),ref.flatten(),0).item()
    print(f"decoder cos={cos} max_abs={err}")
    assert cos > .9995 and err < .002
    with (tmp_path/"out").open("wb") as stream:
        lib.video_rect(stream.fileno(),C.c_void_p(rgb.data_ptr()),48,32,5)
    assert (tmp_path/"out").read_bytes() == (
        b"YUV4MPEG2 W48 H32 F16:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n"+
        b"".join(b"FRAME\n"+yuv_ref(frame) for frame in rgb))


@torch.no_grad()
def test_conversion(tmp_path):
    from diffusers import WanTransformer3DModel
    torch.manual_seed(10)
    model = ex.wan_tiny()
    state = model.state_dict()
    config = dict(num_attention_heads=2,attention_head_dim=64,ffn_dim=256,
                  num_layers=2,text_dim=64,text_len=16,freq_dim=64)
    # Load strictly into the independent Diffusers implementation. A round
    # trip through the same key map alone would miss swapped projections.
    hf = WanTransformer3DModel(**{k:v for k,v in config.items() if k != "text_len"}).eval()
    hf.load_state_dict({ex.diffusers_name(k):v for k,v in state.items()})
    x, text = torch.randn(1,16,3,8,8), torch.randn(1,16,64)
    time = torch.tensor([500.])
    compare("Diffusers",hf(x,time,text).sample,model([x[0]],time,[text[0]],48)[0])
    folder = tmp_path/"transformer"
    folder.mkdir()
    (folder/"config.json").write_text(json.dumps(config))
    items = list(state.items())[::-1]
    for i in range(2):
        save_file({ex.diffusers_name(k):v for k,v in items[i::2]},
                  folder/f"diffusion_pytorch_model-{i}.safetensors")
    adapter = {}
    for i,stem in enumerate(("transformer.blocks.0.attn1.to_q",
                             "lora_unet_blocks_0_self_attn_k","blocks.0.self_attn.v")):
        a,b = torch.randn(4,128),torch.randn(128,4)
        adapter[stem+(".lora_A.weight" if not i else ".lora_down.weight")] = a
        adapter[stem+(".lora_B.weight" if not i else ".lora_up.weight")] = b
        if i:
            adapter[stem+".alpha"] = torch.tensor(2.)
        state["blocks.0.self_attn."+"qkv"[i]+".weight"].addmm_(b,a,alpha=.25 if i else .5)
    save_file(adapter,tmp_path/"adapter.safetensors")
    ex.convert_wan(tmp_path,tmp_path/"merged",tmp_path/"adapter.safetensors",.5)
    torch.save(state,folder/"native.pth")
    ex.convert_wan(folder/"native.pth",tmp_path/"native")
    assert (tmp_path/"native").read_bytes() == (tmp_path/"merged").read_bytes()
    with pytest.raises(ValueError):
        ex.merge_lora(state,{"unknown":a},1)


def test_zero_prompt(tmp_path):
    sp.run([sys.executable,"tools/dump_prompt.py","--zero-prompt","--pad-to","512",
            "--out",tmp_path/"zeros"],check=True)
    assert (tmp_path/"zeros").read_bytes() == bytes(512*4096*4)

@torch.no_grad()
def test_prompt_sources(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, UMT5Config, UMT5EncoderModel
    import dump_prompt as dp

    vocab = {"<unk>":0,"cat":1,"&":2,"dog":3}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    tok.save_pretrained(tmp_path/"tokenizer")
    ids = torch.tensor([[1,2,3]])
    prompt = " cat  &amp;amp;\n dog "
    cfg = UMT5Config(vocab_size=4,d_model=4096,d_kv=8,d_ff=16,num_layers=1,num_heads=2)
    hf = UMT5EncoderModel(cfg).eval()
    hf.save_pretrained(tmp_path/"text_encoder")
    got = dp.encode(str(tmp_path),None,prompt,"cpu")
    torch.testing.assert_close(got,hf(input_ids=ids).last_hidden_state[0])
    factory = dp.native_factory()
    def small(**kwargs):
        return factory(vocab_size=4,dim=4096,dim_attn=16,dim_ffn=16,num_heads=2,
                       encoder_layers=1,**kwargs)
    native = small(encoder_only=True).eval()
    torch.save(native.state_dict(),tmp_path/"text.pth")
    monkeypatch.setattr(dp,"native_factory",lambda: small)
    got = dp.encode(str(tmp_path/"text.pth"),str(tmp_path/"tokenizer"),prompt,"cpu")
    torch.testing.assert_close(got,native(ids,torch.ones_like(ids))[0])


@torch.no_grad()
def test_thirty_layers(tmp_path):
    torch.manual_seed(31)
    model = ex.wan.WanModel(model_type="t2v", patch_size=(1,2,2), text_len=17,
        in_dim=16, dim=128, ffn_dim=264, freq_dim=64, text_dim=65, out_dim=16,
        num_heads=2, num_layers=30, qk_norm=True, cross_attn_norm=True, eps=1e-6)
    torch.nn.init.xavier_uniform_(model.head.head.weight)
    path = tmp_path/"wan"
    ex.export(path,model,1,[128,264,2,30,16,16,64,65,17,1,2,2],ex.wan_ids(30))
    x, prompt = torch.randn(16,2,4,6), torch.randn(10,65)
    x.numpy().tofile(tmp_path/"noise")
    prompt.numpy().tofile(tmp_path/"prompt")
    cmd = [BIN,"--weights","wan","--prompt","prompt","--noise","noise","--threads","3",
           "--dump-latent","result","--frames","2","--height","4","--width","6"]
    sp.run(cmd,cwd=tmp_path,check=True,timeout=60)
    for t in (1000.,750.,500.,250.):
        x = x - .25*model([x],torch.tensor([t]),[prompt],12)[0]
    compare("30 layers",read(tmp_path/"result"),x)
    # Force the final descriptor to overlap the first payload.
    with path.open("r+b") as stream:
        stream.seek(128+8)
        offset = stream.read(8)
        stream.seek(128+824*64+8)
        stream.write(offset)
    assert sp.run(cmd,cwd=tmp_path,timeout=10).returncode == 2


@torch.no_grad()
def test_dmd_sampler(tmp_path):
    torch.manual_seed(47)
    model = ex.wan.WanModel(model_type="t2v", patch_size=(1,2,2), text_len=16,
        in_dim=16, dim=128, ffn_dim=256, freq_dim=64, text_dim=64, out_dim=16,
        num_heads=2, num_layers=2, qk_norm=True, cross_attn_norm=True, eps=1e-6)
    torch.nn.init.xavier_uniform_(model.head.head.weight)
    path = tmp_path/"wan"
    ex.export(path,model,1,[128,256,2,2,16,16,64,64,16,1,2,2],ex.wan_ids(2))
    prompt = torch.randn(9,64)
    prompt.numpy().tofile(tmp_path/"prompt")
    cmd = [BIN,"--weights","wan","--prompt","prompt","--seed","77","--threads","2",
           "--frames","2","--height","4","--width","6",
           "--timesteps","1000,757,522,250","--dmd","--dump-latent","dmd_out"]
    sp.run(cmd,cwd=tmp_path,check=True,timeout=60)
    state = 77
    def asm_normal(shape):
        nonlocal state
        import math
        vals = []
        scale = 2.0 ** -24
        for _ in range(math.prod(shape)):
            acc = 0
            for _ in range(12):
                state = (state * 1664525 + 1013904223) & 0xffffffff
                acc += state >> 8
            vals.append(acc * scale - 6.0)
        return torch.tensor(vals, dtype=torch.float32).reshape(shape)
    x = asm_normal((16,2,4,6))
    times = (1000., 757., 522., 250.)
    for i, t in enumerate(times):
        v = model([x], torch.tensor([t]), [prompt], 12)[0]
        x0 = x - (t / 1000.0) * v
        if i + 1 < len(times):
            s_nxt = times[i + 1] / 1000.0
            eps = asm_normal((16,2,4,6))
            x = (1.0 - s_nxt) * x0 + s_nxt * eps
        else:
            x = x0
    compare("dmd sampler", read(tmp_path/"dmd_out"), x)


@torch.no_grad()
def test_int8_vnni_e2e(tmp_path):
    import ctypes as C, numpy as np
    from bench_gemm import pack_i8, ref_i8
    # 1. Edge shapes for gemm_i8 (odd M, N, K + zero row)
    lib = C.CDLL(str(ex.ROOT/"wan.asm/build/libwan_kernels.so"))
    lib.pool_start(4)
    try:
        for m, k, n in [(1, 7, 5), (7, 13, 19), (53, 521, 35)]:
            torch.manual_seed(m + k + n)
            a = torch.randn(m, k)
            a[0].zero_()
            b = torch.randn(n, k)
            wi8 = np.frombuffer(pack_i8(b), dtype=np.uint8).copy()
            c = torch.empty(m, n)
            lib.gemm_i8(C.c_void_p(a.data_ptr()), C.c_void_p(wi8.ctypes.data), C.c_void_p(c.data_ptr()), m, n, k)
            torch.testing.assert_close(c, ref_i8(a, b), atol=1e-3, rtol=1e-3)
    finally:
        lib.pool_stop()
    # 2. Full WanModel export with --quant int8 + wan.asm.bin --dmd
    torch.manual_seed(53)
    model = ex.wan.WanModel(model_type="t2v", patch_size=(1,2,2), text_len=16,
        in_dim=16, dim=128, ffn_dim=256, freq_dim=64, text_dim=64, out_dim=16,
        num_heads=2, num_layers=2, qk_norm=True, cross_attn_norm=True, eps=1e-6)
    torch.nn.init.xavier_uniform_(model.head.head.weight)
    path_fp16, path_i8 = tmp_path/"wan_fp16", tmp_path/"wan_i8"
    ex.export(path_fp16, model, 1, [128,256,2,2,16,16,64,64,16,1,2,2], ex.wan_ids(2), quant="fp16")
    ex.export(path_i8, model, 1, [128,256,2,2,16,16,64,64,16,1,2,2], ex.wan_ids(2), quant="int8")
    assert path_i8.stat().st_size < path_fp16.stat().st_size
    prompt = torch.randn(9, 64)
    prompt.numpy().tofile(tmp_path/"prompt")
    for tag, wpath in (("fp16", path_fp16), ("i8", path_i8)):
        sp.run([BIN,"--weights",str(wpath),"--prompt","prompt","--seed","77","--threads","2",
                "--frames","2","--height","4","--width","6",
                "--timesteps","1000,757,522,250","--dmd","--dump-latent",f"out_{tag}"],
               cwd=tmp_path, check=True, timeout=60)
    a_fp16, a_i8 = read(tmp_path/"out_fp16"), read(tmp_path/"out_i8")
    cos = float(torch.nn.functional.cosine_similarity(a_fp16.flatten(), a_i8.flatten(), dim=0))
    assert cos > 0.995, f"INT8 vs FP16 cosine too low: {cos}"


