"""Stream Wan UMT5 into WANASM01 kind 6. No transformers or protobuf runtime."""
import argparse
import json
import struct
from pathlib import Path

import torch
from bench_gemm import pack


def fields(data):
    pos = 0

    def varint():
        nonlocal pos
        v = 0
        for shift in range(0, 70, 7):
            b = data[pos]
            pos += 1
            v |= (b & 127) << shift
            if b < 128:
                return v
        raise ValueError("invalid varint")

    while pos < len(data):
        tag = varint()
        wire = tag & 7
        if wire == 0:
            value = varint()
        else:
            size = varint() if wire == 2 else {1: 8, 5: 4}[wire]
            value = data[pos:pos+size]
            pos += size
        yield tag >> 3, value


def dictionary(path):
    if path is None:
        return [(b'<unk>', 0., 2), (b'</s>', 0., 3)] + [
            (f'<0x{i:02X}>'.encode(), 0., 6) for i in range(256)] + [
            (c.encode(), -1., 1) for c in '▁abcdefghijklmnopqrstuvwxyz']
    pieces = []
    for tag, data in fields(Path(path).read_bytes()):
        if tag == 1:
            p = dict(fields(data))
            pieces.append((p[1], struct.unpack('<f', p[2])[0], p.get(3, 1)))
        elif tag == 3:
            spec = dict(fields(data))
            if spec.get(2) or not spec.get(3, 1) or spec.get(4, 1) or not spec.get(5, 1):
                raise ValueError("expected Wan identity normalizer with preserved spaces")
    return pieces


def lexicon(pieces):
    # Header, byte IDs, open-addressed FNV index, piece records, UTF8 pool.
    size = 1 << (len(pieces)*2-1).bit_length()
    slots = [0]*size
    fallback = [-1]*256
    strings = bytearray()
    records = bytearray()
    longest = 0
    for i, (word, score, kind) in enumerate(pieces):
        if kind == 2:
            unk = i
        elif kind == 6:
            fallback[int(word[3:5], 16)] = i
        elif kind in (1, 4):
            h = 2166136261
            for b in word:
                h = ((h ^ b) * 16777619) & (size-1)
            while slots[h]:
                h = (h+1) & (size-1)
            slots[h] = i+1
            longest = max(longest, len(word))
        records.extend(struct.pack('<IIfI', len(strings), len(word), score, kind))
        strings.extend(word)
    assert min(fallback) >= 0 and pieces[1][0] == b'</s>'
    penalty = min(s for _, s, k in pieces if k == 1)-10
    return (struct.pack('<5If256I', size-1, longest, len(pieces), unk, 1, penalty, *fallback)
            + struct.pack(f'<{size}I', *slots) + records + strings)


def q4(t):
    x = t.float().reshape(-1, 32)
    lo, hi = torch.aminmax(x, dim=1, keepdim=True)
    scale = torch.where(-lo >= hi, lo, hi) / -8
    q = (x / scale).nan_to_num().round().clamp_(-8, 7).byte() + 8
    return torch.cat((scale.half().view(torch.uint8), q[:, :16] | (q[:, 16:] << 4)), 1)


def use_q6(name):
    # Protect both projections into the residual stream and early attention logits.
    return (name.endswith(('attn.o', 'ffn.fc2')) or
            (name.endswith(('attn.q', 'attn.k')) and int(name.split('.')[1]) < 6))


def packed_quant(t, bits):
    """32 weights, fp16 least-squares scale, low nibbles and high bit planes."""
    x = t.float().reshape(-1, 32)
    n = 1 << (bits - 1)
    lo, hi = torch.aminmax(x, dim=1, keepdim=True)
    scale = torch.where(-lo >= hi, lo, hi) / -n
    for _ in range(3):
        q = (x / scale).nan_to_num().round().clamp_(-n, n-1)
        scale = (x*q).sum(1, True) / q.square().sum(1, True).clamp(min=1)
    codes = (q + n).byte()
    low = (codes[:, :16] & 15) | (codes[:, 16:] << 4)
    width = 4 * (bits - 4)
    high = (codes >> 4).view(-1, 32 // width, width)
    shifts = torch.arange(0, 8, bits-4, dtype=torch.uint8, device=t.device)
    planes = (high << shifts[:, None]).sum(1, dtype=torch.uint8)
    return torch.cat((scale.half().view(torch.uint8), low, planes), 1)


def reference(vocab, d, f, layers):
    import os
    root = Path(os.environ.get('WAN_REFERENCE_ROOT', Path(__file__).resolve().parents[2]))
    source = root / 'Wan2.2/wan/modules/t5.py'
    scope = {}
    code = source.read_text(encoding='utf8').split('def _t5(')[0]
    exec(compile(code.replace('from .tokenizers import HuggingfaceTokenizer', ''),
                 str(source), 'exec'), scope)
    return scope['T5Encoder'](vocab, d, d, f, d//64, layers, 32, False).eval()


def weights(root, layers):
    from safetensors import safe_open
    index = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']

    def get(name):
        key = name+'.weight'
        with safe_open(root/index[key], framework='pt') as shard:
            return shard.get_tensor(key)

    yield 'token_embedding', get('shared')
    for i in range(layers):
        prefix = f'encoder.block.{i}.layer.'
        for dest, key in [('norm1', '0.layer_norm'),
                          ('pos_embedding.embedding', '0.SelfAttention.relative_attention_bias'),
                          *((f'attn.{k}', '0.SelfAttention.'+k) for k in 'qkvo'),
                          ('norm2', '1.layer_norm'), ('ffn.gate.0', '1.DenseReluDense.wi_0'),
                          ('ffn.fc1', '1.DenseReluDense.wi_1'), ('ffn.fc2', '1.DenseReluDense.wo')]:
            yield f'blocks.{i}.{dest}', get(prefix+key)
    yield 'norm', get('encoder.final_layer_norm')


def tiny_weights(model):
    yield 'token_embedding', model.token_embedding.weight
    module_names = {m: k for k, m in model.named_modules()}
    for block in model.blocks:
        for module in (block.norm1, block.pos_embedding.embedding, block.attn.q,
                       block.attn.k, block.attn.v, block.attn.o, block.norm2,
                       block.ffn.gate[0], block.ffn.fc1, block.ffn.fc2):
            yield module_names[module], module.weight
    yield 'norm', model.norm.weight


@torch.no_grad()
def export(out, root=None, spiece=None, fp16=False, mixed=None, device="cpu"):
    if mixed is None:
        mixed = root is not None
    if fp16 and mixed:
        raise ValueError("choose either fp16 or mixed")
    pieces = dictionary(spiece)
    if root:
        vocab, d, f, layers = 256384, 4096, 10240, 24
        assert len(pieces) <= vocab and not fp16
        tensors = weights(root, layers)
        model = None
    else:
        vocab, d, f, layers = len(pieces), 64, 128, 2
        torch.manual_seed(73)
        model = reference(vocab, d, f, layers)
        tensors = tiny_weights(model)
    count = 10*layers+3
    table = bytearray()
    with Path(out).open('wb') as stream:
        stream.write(struct.pack('<8sII12II60x', b'WANASM01', 1, 6, d, f, layers, vocab,
                                 2 if fp16 else 6 if mixed else 4, *([0]*7), count))
        stream.seek(64*count, 1)

        def finish(idx, dtype, shape, start):
            dims = list(shape)+[0]*(4-len(shape))
            table.extend(struct.pack('<IIQQI4I2I12x', idx, dtype, start, stream.tell()-start,
                                     len(shape), *dims, *dims[:2]))
            stream.write(bytes(-stream.tell()%64))

        blob = lexicon(pieces)
        start = stream.tell()
        stream.write(blob)
        finish(0, 5, [len(blob)], start)
        for i, (name, t) in enumerate(tensors, 1):
            start = stream.tell()
            dtype = 0 if t.ndim == 1 or t.shape[0] == 32 else (2 if fp16 else 4)
            if mixed and dtype == 4:
                dtype = 7 if use_q6(name) else 6
            for part in t.split(4096 if mixed else 512):
                if not dtype:
                    raw = part.float()
                elif fp16:
                    raw = part.half() if i == 1 else pack(part)
                    part.copy_(part.half())
                elif mixed:
                    raw = packed_quant(part.to(device), dtype-1).cpu()
                else:
                    raw = q4(part)
                stream.write(raw.contiguous().numpy().tobytes())
            finish(i, dtype, t.shape, start)
            if i % 10 == 1:
                print(i, stream.tell(), flush=True)
        assert len(table) == count*64 and stream.tell() < 3.85*2**30
        stream.seek(128)
        stream.write(table)
    return model


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--root', type=Path, help='HF text_encoder directory, omit for Tiny')
    p.add_argument('--spiece', type=Path)
    p.add_argument('--fp16', action='store_true')
    p.add_argument('--device', default='cpu', help='device for mixed Q5/Q6 export')
    p.add_argument('--mixed', action='store_true', default=None,
                   help='use mixed Q5/Q6 (default for XXL)')
    a = p.parse_args()
    torch.set_num_threads(6)
    export(a.out, a.root, a.spiece or (a.root.parent/'tokenizer/spiece.model' if a.root else None), a.fp16, a.mixed, a.device)
