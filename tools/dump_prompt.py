"""Write unpadded Wan UMT5 context in row-major FP32."""
import argparse
import html
import os
from pathlib import Path

import torch


def native_factory():
    # Use the upstream encoder without importing CUDA pipeline dependencies.
    root = Path(os.environ.get("WAN_REFERENCE_ROOT", Path(__file__).resolve().parents[2]))
    path = root / "Wan2.2/wan/modules/t5.py"
    code = path.read_text().split("class T5EncoderModel:")[0]
    env = {}
    exec(compile(code.replace("from .tokenizers import HuggingfaceTokenizer",""),
                 str(path), "exec"), env)
    return env["umt5_xxl"]


@torch.inference_mode()
def encode(src, tokenizer, prompt, device):
    import ftfy
    from transformers import AutoTokenizer, UMT5EncoderModel

    text = " ".join(html.unescape(html.unescape(ftfy.fix_text(prompt))).split())
    native = src.endswith(".pth")
    if native and not tokenizer:
        raise ValueError("Provide --tokenizer for a native checkpoint")
    tok = (AutoTokenizer.from_pretrained(tokenizer) if tokenizer else
           AutoTokenizer.from_pretrained(src, subfolder="tokenizer"))
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=512,
                 add_special_tokens=True).to(device)
    ids, mask = inputs.input_ids, inputs.attention_mask
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    if native:
        model = native_factory()(encoder_only=True, device="meta", dtype=dtype)
        model.load_state_dict(torch.load(src, map_location="cpu", weights_only=True),
                              assign=True)
        hidden = model.eval().to(device=device, dtype=dtype)(ids, mask)
    else:
        model = UMT5EncoderModel.from_pretrained(src, subfolder="text_encoder",
                                                 torch_dtype=dtype)
        hidden = model.eval().to(device)(input_ids=ids, attention_mask=mask).last_hidden_state
    return hidden[0, mask[0].bool()].float().cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--tokenizer")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--zero-prompt", action="store_true")
    parser.add_argument("--pad-to", type=int)
    parser.add_argument("--out", default="prompt.bin")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    x = (torch.zeros(1,4096) if args.zero_prompt else
         encode(args.src, args.tokenizer, args.prompt, args.device))
    size = len(x) if args.pad_to is None else args.pad_to
    if x.shape != (len(x),4096) or not 1 <= len(x) <= size <= 512 or not x.isfinite().all():
        parser.error("Expected finite [L,4096] with 1 <= L <= padded length <= 512")
    torch.nn.functional.pad(x, (0,0,0,size-len(x))).numpy().tofile(args.out)


if __name__ == "__main__":
    main()
