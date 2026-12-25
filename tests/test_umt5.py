import copy
import ctypes as C
import json
import mmap
import os
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F

import export_umt5 as ex

LIB = C.CDLL("build/libwan_kernels.so")
for fn in (LIB.umt5_tokenize, LIB.umt5_encode):
    fn.argtypes = [C.c_void_p, C.c_size_t, C.c_char_p, C.c_size_t, C.c_void_p, C.c_int]


def run(blob, text, dim, limit=512, encode=True):
    ids = torch.empty(limit, dtype=torch.int32)
    out = torch.empty((limit, dim))
    raw = text.encode()
    args = (C.addressof(C.c_char.from_buffer(blob)), len(blob), raw, len(raw))
    n = LIB.umt5_tokenize(*args, ids.data_ptr(), limit)
    assert 0 < n <= limit and ids[n-1] == 1
    if encode:
        assert LIB.umt5_encode(*args, out.data_ptr(), limit) == n
    return ids[:n].long(), out[:n]


def quant_reference(model, mixed=False):
    # Simulate each group dot in the native graph independently of the kernels.
    model = copy.deepcopy(model)

    def dynamic(module, inputs):
        x = inputs[0]
        groups = x.reshape(-1, 32)
        scale = groups.abs().amax(1, keepdim=True).clamp(min=1e-30) / 127
        return ((groups / scale).round() * scale).view_as(x),

    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.Linear) or layer is model.token_embedding:
            w = layer.weight
            bits = 5 + ex.use_q6(name) if mixed else 4
            blocks = ex.packed_quant(w, bits) if mixed else ex.q4(w)
            scale = blocks[:, :2].contiguous().view(torch.float16).float()
            packed = blocks[:, 2:18]
            codes = torch.cat((packed & 15, packed >> 4), 1)
            if mixed:
                width = 4 * (bits - 4)
                for j in range(32):
                    shift = (j // width) * (bits - 4)
                    high = (blocks[:, 18 + j % width] >> shift) & ((1 << (bits - 4)) - 1)
                    codes[:, j] |= high << 4
            w.copy_(((codes.float() - (1 << (bits-1))) * scale).reshape_as(w))
            if isinstance(layer, torch.nn.Linear):
                layer.register_forward_pre_hook(dynamic)
    return model


@torch.no_grad()
def check_tiny(tmp_path, fp16, mixed=False):
    path = tmp_path/'tiny.wbin'
    model = ex.export(path, fp16=fp16, mixed=mixed)
    quant = None if fp16 else quant_reference(model, mixed)
    blob = bytearray(path.read_bytes())
    switch = C.c_int.in_dll(LIB, 'umt5_avx2_only')
    try:
        for text in ['', 'hello world', 'Москва 🐈', 'abc '*150]:
            ids, got = run(blob, text, 64)
            ref = model(ids[None])[0]
            cos = F.cosine_similarity(got.flatten().double(), ref.flatten().double(), dim=0).item()
            print(fp16, len(ids), cos, (got-ref).abs().max().item())
            assert cos > (0.9999 if fp16 else 0.97)
            if quant is not None:
                exact = quant(ids[None])[0]
                sim = F.cosine_similarity(got.flatten(), exact.flatten(), dim=0)
                assert sim > 0.9999
            switch.value = 1
            assert torch.equal(got, run(blob, text, 64)[1])
            switch.value = 0
    finally:
        switch.value = 0


def test_tiny_fp16(tmp_path):
    check_tiny(tmp_path, True)


def test_tiny_q4(tmp_path):
    check_tiny(tmp_path, False)


def test_tiny_mixed(tmp_path):
    check_tiny(tmp_path, False, mixed=True)


def test_cli(tmp_path):
    import export_wbin
    export_wbin.fixtures(tmp_path)
    ex.export(tmp_path/'tiny.wbin')
    cmd = [Path('build/wan.asm.bin').resolve(), '--weights', 'WanTiny.wbin',
           '--one-step', '--noise', 'noise.bin', '--threads', '4']
    subprocess.run(cmd+['--t5', 'tiny.wbin', '--prompt-text', 'hello мир',
                        '--dump-prompt', 'encoded', '--dump-latent', 'a'], cwd=tmp_path, check=True)
    subprocess.run(cmd+['--prompt', 'encoded', '--dump-latent', 'b'], cwd=tmp_path, check=True)
    assert (tmp_path/'a').read_bytes() == (tmp_path/'b').read_bytes()
    assert (tmp_path/'encoded').stat().st_size == 14*64*4

    # Exercise both release checkpoints, including the decoder's latent read.
    decode = [x for x in cmd if x != '--one-step'] + ['--taehv', 'TAEHVTiny.wbin']
    subprocess.run(decode + ['--t5', 'tiny.wbin', '--prompt-text', 'hello мир',
                             '--out', 'text.y4m'], cwd=tmp_path, check=True)
    subprocess.run(decode + ['--prompt', 'encoded', '--out', 'binary.y4m'],
                   cwd=tmp_path, check=True)
    assert (tmp_path/'text.y4m').read_bytes() == (tmp_path/'binary.y4m').read_bytes()


def test_sentencepiece():
    if 'UMT5_CASES' not in os.environ:
        from unittest import SkipTest
        raise SkipTest('external SentencePiece oracle')
    cases = json.loads(Path(os.environ['UMT5_CASES']).read_text())
    with open(os.environ['UMT5_WBIN'], 'rb') as stream, mmap.mmap(
            stream.fileno(), 0, access=mmap.ACCESS_COPY) as blob:
        for text, expected in cases:
            assert run(blob, text, 4096, encode=False)[0].tolist() == expected, text
    assert len(cases) >= 20
