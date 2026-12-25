"""Direct checkpoint parity against WBIN built from the same rounded state."""
import json
import re
import struct
import subprocess

import pytest
import torch
from safetensors.torch import load_file, save_file

import export_wbin as ex
from test_gpu_e2e import BIN, EULER, check_tensor, read, run_gpu, velocity
from test_gpu_streaming_14b import upload_budget


def tiny(path, dtype=torch.bfloat16):
    model, _, noise, prompt = ex.fixtures(path)
    state = {k: v.to(dtype) for k, v in model.state_dict().items()}
    ex.write_state(path / "ref.wbin", state, 0,
                   [128, 256, 2, 2, 16, 16, 64, 64, 16, 1, 2, 2], ex.wan_ids(2))
    model.load_state_dict(state)
    return state, model, noise, prompt


def sample(path, weights, *flags):
    log = run_gpu(path, "--weights", weights, "--noise", "noise.bin",
                  "--prompt", "prompt.bin", "--frames", "3", "--height", "8",
                  "--width", "8", "--dump-latent", "result", *flags)
    return read(path / "result"), log


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("diffusers", [False, True], ids=["native", "diffusers"])
def test_direct(tmp_path, dtype, diffusers):
    state, *_ = tiny(tmp_path, dtype)
    if diffusers:
        state = {"base_model.model.transformer." + ex.diffusers_name(k): v
                 for k, v in state.items()}
    save_file(state, tmp_path / "model.safetensors")
    for flags in (["--one-step"], EULER):
        expected, _ = sample(tmp_path, "ref.wbin", *flags)
        actual, _ = sample(tmp_path, "model.safetensors", *flags)
        print(dtype, "diffusers" if diffusers else "native", *flags)
        check_tensor(actual, expected, .9999)


def test_shards(tmp_path):
    state, *_ = tiny(tmp_path)
    folder = tmp_path / "checkpoint"
    folder.mkdir()
    names = ["part1.safetensors", "part2.safetensors"]
    index = {}
    for i, name in enumerate(names):
        shard = {"model.diffusion_model." + k: state[k] for k in list(state)[i::2]}
        save_file(shard, folder / name, metadata={"attention_head_dim": "64",
                                                  "max_text_seq_length": "16"})
        index.update(dict.fromkeys(shard, name))
    manifest = folder / "model.safetensors.index.json"
    manifest.write_text(json.dumps({"metadata": {"total_size": sum(
        t.numel() * t.element_size() for t in state.values())}, "weight_map": index}))
    expected, _ = sample(tmp_path, "ref.wbin", "--one-step")
    anonymous = folder / "manifest"
    anonymous.write_text(" \n" + manifest.read_text())
    for path in (",".join(str(folder / n) for n in names), folder, manifest, anonymous):
        actual, _ = sample(tmp_path, path, "--one-step")
        print("shards", str(path).replace(str(tmp_path), ""))
        check_tensor(actual, expected, .9999)


def test_quantized(tmp_path):
    state, *_ = tiny(tmp_path)
    save_file(state, tmp_path / "diffusion_pytorch_model.safetensors")
    flags = ["--one-step", "--w8a8"]
    expected, _ = sample(tmp_path, "ref.wbin", *flags)
    actual, log = sample(tmp_path, ".", *flags)
    sizes = tuple(int(re.search(rf"dit_upload_{key}_kib=(\d+)", log)[1])
                  for key in ("resident", "peak"))
    print("w8a8 KiB", sizes)
    resident, _ = upload_budget(tmp_path / "ref.wbin", True, False)
    # BF16 time_projection also needs staging, unlike WBIN FP32 vectors.
    stage = max(t.numel() * t.element_size() for t in state.values())
    scratch = max(t.numel() * 2 for k, t in state.items()
                  if k.startswith("blocks.") and t.ndim == 2)
    assert sizes == (resident, resident + ((stage + scratch) >> 10))
    check_tensor(actual, expected, .999)


def test_chunk_boundaries(tmp_path):
    # Both FFN orientations exceed 64 MiB with a partial final chunk.
    torch.manual_seed(42)
    dim, hidden = 768, 44032
    model = ex.wan.WanModel(model_type="t2v", patch_size=(1, 2, 2), text_len=16,
                            in_dim=16, dim=dim, ffn_dim=hidden, freq_dim=64, text_dim=64,
                            out_dim=16, num_heads=6, num_layers=1, cross_attn_norm=True)
    torch.nn.init.xavier_uniform_(model.head.head.weight)
    state = {k: v.to(torch.bfloat16 if "ffn.0" in k else torch.float32)
             for k, v in model.state_dict().items()}
    config = [dim, hidden, 6, 1, 16, 16, 64, 64, 16, 1, 2, 2]
    ex.write_state(tmp_path / "ref.wbin", state, 0, config, ex.wan_ids(1))
    save_file(state, tmp_path / "wide.safetensors", metadata={"text_len": "16"})
    torch.randn(16, 3, 8, 8).numpy().tofile(tmp_path / "noise.bin")
    torch.randn(11, 64).numpy().tofile(tmp_path / "prompt.bin")
    for flags in (["--one-step"], ["--one-step", "--w8a8"]):
        expected, _ = sample(tmp_path, "ref.wbin", *flags)
        actual, log = sample(tmp_path, "wide.safetensors", *flags)
        sizes = tuple(int(re.search(rf"dit_upload_{key}_kib=(\d+)", log)[1])
                      for key in ("resident", "peak"))
        print("wide", flags, sizes)
        assert sizes == upload_budget(tmp_path / "ref.wbin", "--w8a8" in flags, False)
        check_tensor(actual, expected, .9999)


@torch.no_grad()
def test_merge(tmp_path):
    state, model, x, prompt = tiny(tmp_path)
    save_file(state, tmp_path / "base.safetensors")
    a, b = torch.randn(4, 128) * .4, torch.randn(128, 4) * .4
    stem = "blocks.0.self_attn.v."
    save_file({stem + "lora_A.weight": a, stem + "lora_B.weight": b},
              tmp_path / "adapter.safetensors")
    base = velocity(model, x, prompt, 500.)
    model.blocks[0].self_attn.v.weight.addmm_(b, a)
    expected = velocity(model, x, prompt, 500.)
    assert torch.cosine_similarity(base.flatten(), expected.flatten(), 0) < .999
    actual, _ = sample(tmp_path, "base.safetensors", "--one-step",
                       "--lora", "adapter.safetensors")
    print("lora")
    check_tensor(actual, expected, .9999)


def test_train(tmp_path):
    state, _, x, prompt = tiny(tmp_path)
    save_file(state, tmp_path / "base.safetensors")
    data = struct.pack("<8s7I28x", b"WANDAT01", 1, 1, 3, 8, 8, 16, 64)
    data += x.half().numpy().tobytes()
    data += torch.nn.functional.pad(prompt, (0, 0, 0, 5)).half().numpy().tobytes()
    (tmp_path / "tiny.wds").write_bytes(data)
    for name in ("ref.wbin", "base.safetensors"):
        log = run_gpu(tmp_path, "--weights", name, "--train", "--train-data", "tiny.wds",
                      "--seed", "1337", "--train-steps", "2", "--fixed-sample",
                      "--lr", "1e-3", "--save-lora", name + ".lora")
        assert log.count("loss_e6=") == 2
    expected = load_file(tmp_path / "ref.wbin.lora")
    actual = load_file(tmp_path / "base.safetensors.lora")
    assert expected and actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])


def test_invalid(tmp_path):
    state, *_ = tiny(tmp_path)
    path = tmp_path / "broken.safetensors"
    save_file(state, path)
    raw = path.read_bytes()
    size, = struct.unpack_from("<Q", raw)
    header = raw[8:8 + size]
    payload = raw[8 + size:]

    def reject(data):
        path.write_bytes(data)
        with pytest.raises(subprocess.CalledProcessError) as error:
            sample(tmp_path, path, "--one-step")
        assert error.value.returncode == 2
        assert "dit_upload" not in error.value.output

    def encode(h):
        return struct.pack("<Q", len(h)) + h + payload

    path.write_bytes(encode(header + b" "))
    actual, _ = sample(tmp_path, path, "--one-step")
    expected, _ = sample(tmp_path, "ref.wbin", "--one-step")
    check_tensor(actual, expected, .9999)
    reject(raw[:7])
    reject(raw[:-1])
    reject(struct.pack("<Q", 2**64 - 1) + raw[8:])
    reject(encode(header.rstrip()[:-1] + b",}"))
    reject(encode(header.replace(b'"dtype"', b'"dtype":"BF16","dtype"', 1)))
    key = "blocks.0.self_attn.q.weight"
    for field, value in (("dtype", "I16"), ("shape", [64, 256]),
                         ("data_offsets", [1, 2]), ("data_offsets", [8, 1]),
                         ("data_offsets", [0, len(payload) + 1])):
        obj = json.loads(header)
        obj[key][field] = value
        reject(encode(json.dumps(obj).encode()))
    for extra in (None, "transformer." + key, "unrelated"):
        changed = state.copy()
        if extra:
            changed[extra] = state[key].clone()
        else:
            del changed[key]
        save_file(changed, path)
        reject(path.read_bytes())

