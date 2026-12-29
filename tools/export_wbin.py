"""Wan and TAEHV checkpoint conversion and deterministic fixtures."""
from collections.abc import Mapping
from contextlib import contextmanager
import json
import math
import os
import re
import struct
import tempfile
from pathlib import Path
import torch
from torch import nn
from bench_gemm import pack, pack_i8
from reference import ROOT, wan

source = ROOT/"Matrix-Game/Matrix-Game-4/matrix_game/inference/taehv.py"
tae = {}
exec(compile(source.read_text(encoding="utf-8").split("class _StreamingTAEHV")[0],str(source),"exec"),tae)

def decoder():
    conv = tae["conv"]
    layers = [tae["Clamp"](),conv(16,32),nn.ReLU()]
    for c,stride in [(32,1),(16,2),(16,2)]:
        layers.extend(tae["MemBlock"](c,c) for _ in range(3))
        layers.extend([nn.Upsample(scale_factor=2),tae["TGrow"](c,stride),
                       conv(c,16,bias=False)])
    return nn.Sequential(*layers,nn.ReLU(),conv(16,3))

def decode_ref(model,x):
    return tae["apply_model_with_memblocks_parallel"](model,x,False)[:,3:].clamp(0,1)

def decoder_ids():
    return [0,1]+[2000+s*64+i for s in range(3) for i in range(20)]+[2,3]

def export(path,model,kind,config,ids,quant="fp16"):
    write_state(path, model.state_dict(), kind, config, ids, round_reference=True, quant=quant)


_E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6.)


def pack_mxfp4(tensor):
    """Row-major [N, ceil(K/64)*32] bytes (even K low), then one
    UE8M0 byte per 32 values in row order. Zero-pad K to 64.
    Align the leading exponent to 4, round ties to even and saturate.
    """
    rows, cols = tensor.shape
    x = torch.nn.functional.pad(tensor.detach().float().cpu(), (0, -cols % 64))
    out = bytearray()
    scales = bytearray()
    mid = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
    for block in x.reshape(-1, 32).split(32768):
        peak = block.abs().amax(1, keepdim=True)
        exp = (torch.frexp(peak).exponent - 3).clamp(-127, 127)
        exp.masked_fill_(peak == 0, 0)
        scales.extend((exp + 127).byte().numpy().tobytes())
        v = block.abs() / torch.exp2(exp.float())
        codes = torch.bucketize(v, mid, out_int32=True)
        for tie in (.75, 1.75, 3.5):
            codes += v == tie
        codes |= torch.signbit(block).int() << 3
        out.extend((codes[:, ::2] | (codes[:, 1::2] << 4)).byte().numpy().tobytes())
    return bytes(out + scales)


def pack_nvfp4(tensor):
    """Dtype 5: padded E2M1 pairs, UE4M3 per 16 values, scalar FP32 amax."""
    rows, cols = tensor.shape
    x = tensor.detach().cpu().half()  # Match the upload cast before reduction.
    amax = x.abs().max().float()
    if not torch.isfinite(amax):
        raise ValueError("Non-finite NVFP4 weight after FP16 conversion")
    alpha = torch.where(amax > 0, amax * (1 / 2688.), 1.)
    mid = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
    q, scales = bytearray(), bytearray()
    for chunk in x.split(max(1, (1 << 20) // cols)):
        block = torch.nn.functional.pad(chunk.float(), (0, -cols % 64)).reshape(-1, 16)
        raw = block.abs().amax(1, keepdim=True) / (6 * alpha)
        s = raw.clamp(max=448).to(torch.float8_e4m3fn)
        scales.extend(s.view(torch.uint8).numpy().tobytes())
        denom = alpha * s.float()
        v = torch.where(denom > 0, block / denom, 0.)
        mag = v.abs()
        codes = torch.bucketize(mag, mid, out_int32=True)
        for tie in (.75, 1.75, 3.5):
            codes += mag == tie
        codes |= v.signbit().int() << 3
        q.extend((codes[:, ::2] | (codes[:, 1::2] << 4)).byte().numpy().tobytes())
    q.extend(scales)
    q.extend(struct.pack("<f", amax.item()))
    return q


def dequant_mxfp4(raw_bytes, rows, cols):
    """Decode dtype 4, removing the K padding."""
    stride = (cols + 63) // 64 * 64
    count = rows * stride // 2
    if len(raw_bytes) != count + count // 16:
        raise ValueError("invalid MXFP4 payload size")
    raw = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
    q = raw[:count]
    codes = torch.stack((q & 15, q >> 4), dim=1).long()
    values = torch.tensor(_E2M1 + tuple(-v for v in _E2M1))[codes]
    scales = torch.exp2(raw[count:].float() - 127)
    return (values.view(-1, 32) * scales[:, None]).view(rows, stride)[:, :cols]


def tensor_entry(idx, dtype_code, offset, size, shape):
    dims = [*shape] + [0] * (4 - len(shape))
    return struct.pack("<IIQQI4I2I12x", idx, dtype_code, offset, size,
                       len(shape), *dims, *dims[:2])


@contextmanager
def _atomic_wbin(path):
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp", delete=False
        ) as stream:
            tmp_name = stream.name
            yield stream
        os.replace(tmp_name, dst)
    except BaseException:
        if tmp_name is not None:
            Path(tmp_name).unlink(missing_ok=True)
        raise


def write_state(path, params, kind, config, ids, round_reference=False, quant="fp16"):
    # VAE layout revision 1 at offset 60: [O,(T),H,W,I].
    if kind in (2, 3, 4, 5, 7, 8):
        config = list(config) + [0]*(11-len(config)) + [1]
    # Stream individual panels to keep peak RAM independent of output size.
    with _atomic_wbin(path) as stream:
        stream.write(struct.pack("<8sII12II60x", b"WANASM01", 1, kind,
                                 *config, *([0]*(12-len(config))), len(params)))
        stream.seek(64*len(params), 1)
        table = bytearray()
        for (name, tensor), idx in zip(params.items(), ids, strict=True):
            packed = (name.endswith("weight") and tensor.ndim >= 2
                      and not name.startswith("time_"))
            use_i8 = packed and quant == "int8" and (
                name.startswith("blocks.") or
                (kind in (2, 3) and idx >= 2000 and tensor.shape[-1] == 3) or
                (kind in (4, 5) and (".residual." in name or ".resample." in name)))
            nv = packed and quant == "nvfp4" and name.startswith("blocks.")
            t = tensor.detach() if nv else tensor.detach().float()
            if packed:
                if round_reference and not use_i8:
                    t.copy_(t.half().float())
                if kind in (2, 3, 8) and t.ndim == 4:
                    t = t.permute(0, 2, 3, 1)
                t = t.flatten(1)
            if nv:
                raw_bytes = pack_nvfp4(t)
                dtype_code = 5
            elif packed and quant == "mxfp4" and name.startswith("blocks."):
                raw_bytes = pack_mxfp4(t)
                dtype_code = 4
            elif use_i8:
                raw_bytes = pack_i8(t)
                dtype_code = 3
            elif packed:
                raw_bytes = memoryview(pack(t).numpy()).cast("B")
                dtype_code = 2
            else:
                raw_bytes = memoryview(t.contiguous().numpy()).cast("B")
                dtype_code = 0
            table.extend(tensor_entry(idx, dtype_code, stream.tell(), len(raw_bytes), t.shape))
            stream.write(raw_bytes)
            stream.write(bytes(-stream.tell()%64))
        stream.seek(128)
        stream.write(table)

def export_decoder(path,model,quant="fp16"):
    export(path,model,2,[16,32,16,16,16,0,1,1,3],decoder_ids(),quant)


def export_taehv_enc(path, src=None):
    """Export Wan 2.1 encoder in execution order. With no source, make a fixture."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        core = tae["_TAEHVCore"](checkpoint_path=None)
    if src is not None:
        state = checkpoint(src)
        core.encoder.load_state_dict({k.removeprefix("encoder."): state[k]
                                      for k in state if k.startswith("encoder.")})
    # RGB, hidden, latent, temporal strides, spatial reduction.
    export(path, core.encoder, 8, [3, 64, 16, 2, 2, 1, 8], range(64))
    return core.eval()


def wan_tiny():
    model = wan.WanModel(model_type="t2v",patch_size=(1,2,2),text_len=16,
        in_dim=16,dim=128,ffn_dim=256,freq_dim=64,text_dim=64,out_dim=16,
        num_heads=2,num_layers=2,window_size=(-1,-1),qk_norm=True,
        cross_attn_norm=True,eps=1e-6)
    nn.init.xavier_uniform_(model.head.head.weight)
    nn.init.normal_(model.head.head.bias,std=.02)
    return model

def fixtures(directory, quant="fp16"):
    directory = Path(directory)
    directory.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(42)
    model = wan_tiny()
    ids = list(range(12))+[1000+64*l+i for l in range(2) for i in range(27)]+[12,13,14]
    export(directory/"WanTiny.wbin",model,0,[128,256,2,2,16,16,64,64,16,1,2,2],ids,quant)
    dec = decoder()
    export_decoder(directory/"TAEHVTiny.wbin",dec)
    noise = torch.randn(16,3,8,8)
    prompt = torch.randn(11,64)
    noise.numpy().tofile(directory/"noise.bin")
    prompt.numpy().tofile(directory/"prompt.bin")
    return model,dec,noise,prompt


def wan_ids(count):
    return [*range(12), *(1000+64*l+i for l in range(count) for i in range(27)), 12,13,14]


def diffusers_name(key):
    for original, converted in (
        ("head.modulation", "scale_shift_table"), ("head.head", "proj_out"),
        ("time_projection.1", "condition_embedder.time_proj"),
        ("time_embedding.0", "condition_embedder.time_embedder.linear_1"),
        ("time_embedding.2", "condition_embedder.time_embedder.linear_2"),
        ("text_embedding.0", "condition_embedder.text_embedder.linear_1"),
        ("text_embedding.2", "condition_embedder.text_embedder.linear_2"),
        (".modulation", ".scale_shift_table"), (".norm3.", ".norm2."),
        (".ffn.0.", ".ffn.net.0.proj."), (".ffn.2.", ".ffn.net.2."),
        (".self_attn.", ".attn1."), (".cross_attn.", ".attn2."),
        (".q.", ".to_q."), (".k.", ".to_k."), (".v.", ".to_v."),
        (".o.", ".to_out.0."),
    ):
        key = key.replace(original, converted)
    return key


class SafeCheckpoint(Mapping):
    """Keep only the directory in memory. A tensor owns its mapping until released."""
    def __init__(self, path):
        from safetensors import safe_open
        if path.is_dir():
            index = path / "diffusion_pytorch_model.safetensors.index.json"
            indices = [index] if index.exists() else sorted(path.glob("*.index.json"))
            if len(indices) > 1:
                raise ValueError("Select an explicit checkpoint index")
            if indices:
                path = indices[0]
        self.files = {}
        if path.name.endswith(".index.json"):
            for name, file in json.loads(path.read_text())["weight_map"].items():
                shard = (path.parent / file).resolve()
                if not shard.is_relative_to(path.parent.resolve()) or shard.suffix != ".safetensors":
                    raise ValueError(f"Invalid shard {file}")
                self.files[name] = shard
            return
        paths = [path]
        if path.is_dir():
            paths = sorted(path.glob("diffusion_pytorch_model*.safetensors"))
            if not paths:
                paths = sorted(path.glob("*.safetensors"))
        for shard in paths:
            with safe_open(shard, framework="pt", device="cpu") as f:
                for name in f.keys():
                    if name in self.files:
                        raise ValueError(f"Duplicate tensor {name}")
                    self.files[name] = shard

    def __getitem__(self, name):
        from safetensors import safe_open
        with safe_open(self.files[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)


def checkpoint(path):
    path = Path(path)
    if path.is_dir() or path.suffix == ".safetensors" or path.name.endswith(".index.json"):
        return SafeCheckpoint(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    return data.get("state_dict", data)


def aliases(schema):
    return {name: key for key in schema for name in (key, diffusers_name(key))}


def merge_lora(state, adapter, scale):
    if not math.isfinite(scale):
        raise ValueError("Invalid scale")
    all_names = aliases(state)
    names = {}
    for name, key in all_names.items():
        if name.endswith(".weight"):
            stem = name[:-7]
            names[stem] = names["lora_unet_"+stem.replace(".", "_")] = key
    groups = {}
    diffs = 0
    for raw, value in adapter.items():
        name = raw.removeprefix("base_model.model.").removeprefix("transformer.").removeprefix("diffusion_model.")
        if name.endswith(".diff_b") or name.endswith(".diff"):
            stem, suffix = name.rsplit(".", 1)
            cand = (stem + ".bias",) if suffix == "diff_b" else (stem, stem + ".weight")
            key = next((all_names[c] for c in cand if c in all_names), None)
            if not key or value.shape != state[key].shape:
                raise ValueError(f"Unknown or mismatched diff tensor {raw} {value.shape}")
            state[key] = (state[key].float() + scale * value.float()).to(state[key].dtype)
            diffs += 1
            continue
        match = re.fullmatch(r"(.+)\.(alpha|lora_(?:A|B|down|up)(?:\.default)?\.weight)", name)
        if not match or match[1] not in names:
            raise ValueError(f"Unknown LoRA tensor {raw}")
        key = names[match[1]]
        part = match[2].split(".")[0].replace("lora_A","lora_down").replace("lora_B","lora_up")
        group = groups.setdefault(key, {})
        if part in group:
            raise ValueError(f"Duplicate LoRA component {raw}")
        group[part] = value.float()
    if not groups and not diffs:
        raise ValueError("Empty adapter")
    for key, group in groups.items():
        if not {"lora_down", "lora_up"} <= group.keys():
            raise ValueError(f"Incomplete LoRA pair {key}")
        down, up = group["lora_down"], group["lora_up"]
        rank = down.shape[0]
        alpha = float(group.get("alpha", rank))
        weight = state[key]
        if (not rank or not math.isfinite(alpha) or up.shape[:2] != (weight.shape[0], rank)
                or up.numel() != weight.shape[0]*rank
                or down.flatten(1).shape[1] != weight[0].numel()):
            raise ValueError(f"LoRA shape or alpha mismatch {key}")
        state[key] = torch.addmm(weight.float().flatten(1), up.reshape(-1,rank),
                                 down.flatten(1), alpha=scale*alpha/rank).view_as(weight)
    print(f"Merged {len(groups)} LoRA projections + {diffs} diff tensors, {len(adapter)} total, 0 skipped")


def convert_wan(src, out, lora=None, scale=1.0, quant="fp16"):
    src = Path(src)
    if (src/"transformer").is_dir():
        src /= "transformer"
    cfg = (src if src.is_dir() else src.parent)/"config.json"
    c = json.loads(cfg.read_text()) if cfg.exists() else {}
    source = checkpoint(src)
    # Official single-file and indexed checkpoints may omit config.json.
    large = any(re.search(r"(?:^|\.)blocks\.39\.", k) for k in source)
    heads = c.get("num_attention_heads", c.get("num_heads", 40 if large else 12))
    d = c.get("dim", heads*c.get("attention_head_dim", 128))
    f, n = c.get("ffn_dim",13824 if large else 8960), c.get("num_layers",40 if large else 30)
    freq, text, length = c.get("freq_dim",256), c.get("text_dim",4096), c.get("text_len",512)
    if (c.get("model_type","t2v") != "t2v" or list(c.get("patch_size",[1,2,2])) != [1,2,2]
            or c.get("eps",1e-6) != 1e-6 or not c.get("cross_attn_norm",True)
            or not heads or d not in (64*heads,128*heads) or f%8 or freq%2):
        raise ValueError("Unsupported Wan configuration")
    with torch.device("meta"):
        schema = wan.WanModel(model_type="t2v", patch_size=(1,2,2), text_len=length,
            in_dim=16, dim=d, ffn_dim=f, freq_dim=freq, text_dim=text, out_dim=16,
            num_heads=heads, num_layers=n, qk_norm=True, cross_attn_norm=True,
            eps=1e-6).state_dict()
    names = aliases(schema)
    keys = {}
    for raw in source:
        key = names.get(raw.removeprefix("transformer.").removeprefix("model.diffusion_model."))
        if not key or key in keys:
            raise ValueError(f"Unexpected or duplicate tensor {raw}")
        keys[key] = raw
    missing = schema.keys()-keys.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} tensors including {sorted(missing)[:3]}")

    class OrderedWeights(Mapping):
        def __len__(self):
            return len(schema)

        def __iter__(self):
            return iter(schema)

        def __getitem__(self, key):
            t = source[keys[key]]
            if t.shape != schema[key].shape or not t.is_floating_point():
                raise ValueError(f"Incompatible tensor {keys[key]} {t.shape}")
            return t

    weights = OrderedWeights()
    if lora:
        weights = dict(weights)
        merge_lora(weights, checkpoint(Path(lora)), scale)
    write_state(out, weights, 1,
                [d,f,heads,n,16,16,freq,text,length,1,2,2], wan_ids(n), quant=quant)


def convert_tae(src, out, quant="fp16"):
    if Path(src).suffix == ".wbin":
        # Import original planar FP16 TAEHV, including bias-free TGrow.
        data = bytearray(Path(src).read_bytes())
        magic, version, kind, *cfg = struct.unpack_from("<8sII12I", data)
        if (magic, version, kind, cfg[-1]) != (b"WANASM01", 1, 3, 0):
            raise ValueError("expected legacy TAEHV FP16 wbin")
        params = {}
        for i, expected in enumerate(decoder_ids()):
            idx, dtype, off, size, rank, n, k = struct.unpack_from("<IIQQIII", data, 128+i*64)
            if idx != expected or dtype not in (0, 2):
                raise ValueError("unexpected TAEHV tensor")
            if dtype == 0:
                params[f"{idx}.bias"] = torch.frombuffer(data, dtype=torch.float32, count=n, offset=off)
            else:
                w = torch.frombuffer(data, dtype=torch.float16, count=size//2, offset=off)
                w = w.view(-1, (k+1)&~1, 16).transpose(1,2).reshape(-1,(k+1)&~1)[:n,:k]
                side = 1 if idx >= 2000 and (idx-2000)%64 == 18 else 3
                params[f"{idx}.weight"] = w.reshape(n,-1,side,side)
        return write_state(out, params, kind, cfg[:9], decoder_ids(), quant=quant)
    core = tae["_TAEHVCore"](checkpoint_path=str(src), latent_channels=16)
    export(out, core.decoder, 3, [16,256,128,64,64,0,1,1,3], decoder_ids(), quant)
    return core


WAN_VAE_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
]
WAN_VAE_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
]

_WAN_VAE_RESBLOCKS = [
    ("decoder.middle.0", False),
    ("decoder.middle.2", False),
    ("decoder.upsamples.0", False),
    ("decoder.upsamples.1", False),
    ("decoder.upsamples.2", False),
    ("decoder.upsamples.4", True),
    ("decoder.upsamples.5", False),
    ("decoder.upsamples.6", False),
    ("decoder.upsamples.8", False),
    ("decoder.upsamples.9", False),
    ("decoder.upsamples.10", False),
    ("decoder.upsamples.12", False),
    ("decoder.upsamples.13", False),
    ("decoder.upsamples.14", False),
]

_WAN_VAE_UPSAMPLES = [
    ("decoder.upsamples.3", True),
    ("decoder.upsamples.7", True),
    ("decoder.upsamples.11", False),
]


def _pack_wan_vae_state(state, mean=None, std=None, *, encoder=False):
    """Both directions share the packed convolution and residual block ABI."""
    if encoder:
        state = {k.removeprefix("model.").replace("quant_conv.", "conv1."): v
                 for k, v in state.items()}
        dim = state["encoder.conv1.weight"].shape[0]
        if dim < 16 or dim > 256 or dim % 8 or state["conv1.weight"].shape != (32, 32, 1, 1, 1):
            raise ValueError("Expected Wan2.1 encoder with 16 latent channels")
        z_dim = 16
        root, quant = "encoder", "conv1"
        blocks = [(f"encoder.downsamples.{i}", i in (3, 6)) for i in (0,1,3,4,6,7,9,10)]
        blocks += [("encoder.middle.0", False), ("encoder.middle.2", False)]
        samples = [(f"encoder.downsamples.{i}", i != 2) for i in (2,5,8)]
    else:
        z_dim = int(state["conv2.weight"].shape[0])
        dim = int(state["decoder.head.0.gamma"].shape[0])
        root, quant = "decoder", "conv2"
        blocks, samples = _WAN_VAE_RESBLOCKS, _WAN_VAE_UPSAMPLES
    if mean is None:
        mean = torch.tensor(WAN_VAE_MEAN[:z_dim], dtype=torch.float32)
    else:
        mean = torch.as_tensor(mean, dtype=torch.float32)
    if std is None:
        std = torch.tensor(WAN_VAE_STD[:z_dim], dtype=torch.float32)
    else:
        std = torch.as_tensor(std, dtype=torch.float32)

    params = {}
    ids = []

    def add_vec(name, tensor, idx):
        params[name] = tensor.detach().float().reshape(-1)
        ids.append(idx)

    def add_mat(name, tensor, idx):
        # Ensure name ends with '.weight' and ndim >= 2 so write_state packs FP16.
        t = tensor.detach().float()
        params[name] = t.reshape(t.shape[0], -1)
        ids.append(idx)

    def add_conv3d(prefix, base_idx):
        w = state[f"{prefix}.weight"]  # [Cout, Cin, 3, Kh, Kw]
        if w.ndim != 5 or w.shape[2] != 3:
            raise ValueError(f"Expected 5D CausalConv3d kt=3 for {prefix}.weight, got {tuple(w.shape)}")
        if prefix == "encoder.conv1":
            # Pad RGB to one 16-byte sector for the shared gather kernel.
            if w.shape != (dim, 3, 3, 3, 3):
                raise ValueError("Expected RGB input")
            w = nn.functional.pad(w, (0,0,0,0,0,0,0,5))
        add_mat(f"{prefix}.weight", w.permute(0,2,3,4,1), base_idx)
        add_vec(f"{prefix}.bias", state[f"{prefix}.bias"], base_idx + 3)

    if (mean.numel() != z_dim or std.numel() != z_dim or not (std > 0).all()
            or not torch.isfinite(mean).all() or not torch.isfinite(std).all()):
        raise ValueError("Invalid latent scaling")
    # Globals (0..12)
    add_vec("scale_mean", mean, 0)
    add_vec("scale_std", std, 1)
    add_mat(f"{quant}.weight", state[f"{quant}.weight"], 2)
    add_vec(f"{quant}.bias", state[f"{quant}.bias"], 3)
    add_conv3d(f"{root}.conv1", 4)
    add_vec(f"{root}.head.0.gamma", state[f"{root}.head.0.gamma"], 8)
    add_conv3d(f"{root}.head.2", 9)

    # Middle attention (20..24)
    add_vec(f"{root}.middle.1.norm.gamma", state[f"{root}.middle.1.norm.gamma"], 20)
    add_mat(f"{root}.middle.1.to_qkv.weight", state[f"{root}.middle.1.to_qkv.weight"], 21)
    add_vec(f"{root}.middle.1.to_qkv.bias", state[f"{root}.middle.1.to_qkv.bias"], 22)
    add_mat(f"{root}.middle.1.proj.weight", state[f"{root}.middle.1.proj.weight"], 23)
    add_vec(f"{root}.middle.1.proj.bias", state[f"{root}.middle.1.proj.bias"], 24)

    # Residual blocks (3000 + b*16 + slot)
    for b, (prefix, has_shortcut) in enumerate(blocks):
        base = 3000 + b * 16
        add_vec(f"{prefix}.residual.0.gamma", state[f"{prefix}.residual.0.gamma"], base + 0)
        add_conv3d(f"{prefix}.residual.2", base + 1)
        add_vec(f"{prefix}.residual.3.gamma", state[f"{prefix}.residual.3.gamma"], base + 5)
        add_conv3d(f"{prefix}.residual.6", base + 6)
        if has_shortcut:
            add_mat(f"{prefix}.shortcut.weight", state[f"{prefix}.shortcut.weight"], base + 10)
            add_vec(f"{prefix}.shortcut.bias", state[f"{prefix}.shortcut.bias"], base + 11)

    # Resamplers (3300 + s*16 + slot)
    for s, (prefix, is_3d) in enumerate(samples):
        base = 3300 + s * 16
        add_mat(f"{prefix}.resample.1.weight", state[f"{prefix}.resample.1.weight"].permute(0,2,3,1), base + 0)
        add_vec(f"{prefix}.resample.1.bias", state[f"{prefix}.resample.1.bias"], base + 1)
        if is_3d:
            add_conv3d(f"{prefix}.time_conv", base + 2)

    assert len(params) == (88 if encoder else 110)
    return params, ids, [z_dim, dim, 1, 2, 4, 4, 2, 3]


def export_wan_vae_state(path, state, kind=5, mean=None, std=None, round_reference=False, quant="fp16"):
    params, ids, cfg = _pack_wan_vae_state(state, mean=mean, std=std)
    write_state(path, params, kind, cfg, ids, round_reference=round_reference, quant=quant)


def export_wan_vae_enc_state(path, state, mean=None, std=None, round_reference=False):
    params, ids, cfg = _pack_wan_vae_state(state, mean, std, encoder=True)
    write_state(path, params, 7, cfg, ids, round_reference=round_reference)


def convert_wan_vae(src, out, quant="fp16"):
    raw = checkpoint(Path(src))
    state = {k.removeprefix("model."): v for k, v in raw.items()
             if k.removeprefix("model.").startswith(("decoder.", "conv2."))}
    export_wan_vae_state(out, state, kind=5, quant=quant)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="build", type=Path)
    parser.add_argument("--mode", choices=["tiny","wan1.3b","taehv","taehv_enc","wan_vae","wan_vae_enc"], default="tiny")
    parser.add_argument("--src", type=Path)
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--lora-scale", type=float, default=1.)
    parser.add_argument("--quant", choices=["fp16","int8","mxfp4","nvfp4"], default="fp16")
    args = parser.parse_args()
    if args.mode != "tiny" and not args.src:
        parser.error("--src is required")
    if args.lora and args.mode != "wan1.3b":
        parser.error("--lora requires --mode wan1.3b")
    if args.quant in ("mxfp4", "nvfp4") and args.mode not in ("tiny", "wan1.3b"):
        parser.error(f"{args.quant} requires a Wan DiT")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode == "tiny":
        fixtures(args.out, args.quant)
    elif args.mode == "taehv":
        convert_tae(args.src, args.out/"taew2_1.wbin", args.quant)
    elif args.mode == "taehv_enc":
        if args.quant != "fp16":
            parser.error("taehv_enc requires fp16")
        export_taehv_enc(args.out/"TAEHV_ENC.WBIN", args.src)
    elif args.mode == "wan_vae_enc":
        if args.quant != "fp16":
            parser.error("wan_vae_enc requires fp16")
        export_wan_vae_enc_state(args.out/"wan_2.1_vae_enc.wbin", checkpoint(args.src))
    elif args.mode == "wan_vae":
        convert_wan_vae(args.src, args.out/"wan_2.1_vae.wbin", args.quant)
    else:
        convert_wan(args.src, args.out/"wan.wbin", args.lora, args.lora_scale, args.quant)
