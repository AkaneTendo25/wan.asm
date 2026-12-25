"""Validate a complete ComfyUI Wan2.1 T2V-1.3B LoRA using torch and safetensors.

python tools/verify_lora_comfy.py adapter.safetensors --rank 16
python tools/verify_lora_comfy.py adapter.safetensors --reference expected.safetensors

The reference must contain the same keys, shapes and exact tensor values.
"""
import argparse
from pathlib import Path

from safetensors.torch import load_file


def shapes(layers, dim, ffn_dim, rank):
    modules = {f"{attn}.{proj}": (dim, dim)
               for attn in ("self_attn", "cross_attn") for proj in "qkvo"}
    modules.update({"ffn.0": (dim, ffn_dim), "ffn.2": (ffn_dim, dim)})
    for layer in range(layers):
        for module, (inputs, outputs) in modules.items():
            prefix = f"diffusion_model.blocks.{layer}.{module}"
            yield prefix + ".lora_A.weight", (rank, inputs)
            yield prefix + ".lora_B.weight", (outputs, rank)
            yield prefix + ".alpha", ()


def verify(state, layers, dim, ffn_dim, rank=None, reference=None):
    if rank is None:
        first = state.get("diffusion_model.blocks.0.self_attn.q.lora_A.weight")
        if first is None or first.ndim != 2:
            raise ValueError("Cannot infer rank from block 0 self-attention query A")
        rank = first.shape[0]
    if min(layers, dim, ffn_dim, rank) <= 0:
        raise ValueError("Layer count, dimensions and rank must be positive")
    expected = dict(shapes(layers, dim, ffn_dim, rank))
    for label, tensors in (("adapter", state), ("reference", reference)):
        if tensors is None:
            continue
        missing = expected.keys() - tensors.keys()
        extra = tensors.keys() - expected.keys()
        if missing or extra:
            raise ValueError(f"{label}: missing {len(missing)} {sorted(missing)[:3]}, "
                             f"unexpected {len(extra)} {sorted(extra)[:3]}")
        for key, shape in expected.items():
            value = tensors[key]
            if value.shape != shape:
                raise ValueError(f"{label}: {key} expected {shape}, got {tuple(value.shape)}")
            if not value.is_floating_point() or not value.isfinite().all() or not value.any():
                raise ValueError(f"{label}: {key} must be finite floating point and not all zero")
    if reference is not None:
        error, key = max(((state[k].double() - reference[k].double()).abs().max().item(), k)
                         for k in expected)
        if error != 0:
            raise ValueError(f"{key}: max_abs_err={error}")
    return rank


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--layers", type=int, default=30)
    parser.add_argument("--dim", type=int, default=1536)
    parser.add_argument("--ffn-dim", type=int, default=8960)
    args = parser.parse_args()
    state = load_file(str(args.adapter))
    ref = load_file(str(args.reference)) if args.reference else None
    try:
        rank = verify(state, args.layers, args.dim, args.ffn_dim, args.rank, ref)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"OK tensors={len(state)} rank={rank}" + (" max_abs_err=0" if ref is not None else ""))


if __name__ == "__main__":
    main()
