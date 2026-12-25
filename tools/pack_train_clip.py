"""Pack offline Wan2.1 training clips with torch, diffusers, safetensors, Pillow and PyAV.

python tools/pack_train_clip.py --input clips --vae wan.safetensors --out clips.dat --frames 17 --umt5 local_pipeline

Each PNG/JPG or MP4/Y4M uses a same-stem dump_prompt.py .bin (FP32) or a UTF-8
.txt caption with --umt5 (local Diffusers tokenizer/ and text_encoder/, needs
transformers and ftfy). A cached .bin takes precedence. --prompt prompt.bin
overrides all captions. Images require --frames 1. Videos use the first N frames.
Frames are scaled and center cropped to 832x480. Use a new output path.
"""
import argparse
import html
from itertools import islice
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageOps
import torch


HEADER = struct.Struct("<8s7I28x")
TEXT = (512, 4096)
SIZE = (832, 480)


def pixels(path, frames):
    def fit(image):
        return torch.from_numpy(np.array(ImageOps.fit(image.convert("RGB"), SIZE)))

    if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        with Image.open(path) as image:
            data = [fit(ImageOps.exif_transpose(image))]
    else:
        import av
        with av.open(str(path)) as video:
            data = [fit(f.to_image()) for f in islice(video.decode(video=0), frames)]
    if len(data) != frames:
        raise ValueError(f"{path}: expected {frames} frames, found {len(data)}")
    return torch.stack(data).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)


def load_vae(path, device):
    from diffusers import AutoencoderKLWan
    from safetensors.torch import load_file

    if path.is_dir():
        vae = AutoencoderKLWan.from_pretrained(
            path, local_files_only=True, use_safetensors=True)
    else:
        state = load_file(str(path))
        if "encoder.middle.0.residual.0.gamma" in state:
            from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
            state = convert_wan_vae_to_diffusers(state)
        vae = AutoencoderKLWan()
        vae.load_state_dict(state)
    return vae.eval().to(device=device, dtype=torch.float32)


def contexts(paths, args):
    model = None
    for path in paths:
        cache = args.prompt or path.with_suffix(".bin")
        if args.prompt or cache.is_file():
            size = cache.stat().st_size
            if not 0 < size <= 4 * np.prod(TEXT) or size % (4 * TEXT[1]):
                raise ValueError(f"{cache}: expected 1..512 FP32 rows of width 4096")
            yield torch.from_numpy(np.fromfile(cache, "<f4").reshape(-1, TEXT[1]))
            continue
        if not args.umt5:
            raise ValueError(f"{path}: missing {cache.name} and no --umt5 supplied")
        import ftfy
        from transformers import AutoTokenizer, UMT5EncoderModel

        caption = path.with_suffix(".txt").read_text(encoding="utf-8-sig")
        caption = " ".join(html.unescape(html.unescape(ftfy.fix_text(caption))).split())
        if model is None:
            tokenizer = AutoTokenizer.from_pretrained(
                args.umt5 / "tokenizer", local_files_only=True)
            dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
            model = UMT5EncoderModel.from_pretrained(
                args.umt5 / "text_encoder", local_files_only=True,
                torch_dtype=dtype).eval().to(args.device)
        inputs = tokenizer(caption, return_tensors="pt", truncation=True,
                           max_length=TEXT[0]).to(args.device)
        yield model(**inputs).last_hidden_state[0].float().cpu()


def fp16(tensor, shape, path):
    data = tensor.cpu().half().numpy().astype("<f2", copy=False)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"{path}: expected finite FP16 {shape}, got {data.shape}")
    return data.tobytes()


@torch.inference_mode()
def pack(paths, args, stream):
    latent = (16, (args.frames - 1) // 4 + 1, SIZE[1] // 8, SIZE[0] // 8)
    latent_bytes = 2 * int(np.prod(latent))
    stride = latent_bytes + 2 * int(np.prod(TEXT))
    # Finish UMT5 before loading the VAE so both need not fit in VRAM together.
    for i, context in enumerate(contexts(paths, args)):
        if not 1 <= len(context) <= TEXT[0]:
            raise ValueError(f"{paths[i]}: invalid token count")
        padded = torch.nn.functional.pad(context, (0, 0, 0, TEXT[0] - len(context)))
        stream.seek(HEADER.size + i * stride + latent_bytes)
        stream.write(fp16(padded, TEXT, paths[i]))
    vae = load_vae(args.vae, args.device)
    mean = torch.tensor(vae.config.latents_mean).view(16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(16, 1, 1, 1)
    for i, path in enumerate(paths):
        x = pixels(path, args.frames).to(args.device)
        z = vae.encode(x).latent_dist.mode()[0].cpu()
        stream.seek(HEADER.size + i * stride)
        stream.write(fp16((z - mean) / std, latent, path))
    # Only complete datasets receive a valid header.
    stream.seek(0)
    stream.write(HEADER.pack(b"WANDAT01", 1, len(paths), *latent[1:], *TEXT))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--umt5", type=Path)
    source.add_argument("--prompt", type=Path)
    parser.add_argument("--frames", type=int, choices=[1, 17], default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    extensions = {".png", ".jpg", ".jpeg", ".mp4", ".y4m"}
    paths = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not paths or not args.vae.exists():
        parser.error("Provide a nonempty media directory and local Wan2.1 VAE")
    with args.out.open("xb") as stream:
        pack(paths, args, stream)


if __name__ == "__main__":
    main()
