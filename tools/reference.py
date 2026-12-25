"""Load the neighboring model source without importing its CUDA package."""
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(os.environ.get("WAN_REFERENCE_ROOT", Path(__file__).resolve().parents[2]))

def sdpa(q,k,v,**kwargs):
    return F.scaled_dot_product_attention(
        *(t.transpose(1,2).float() for t in (q,k,v))).transpose(1,2).contiguous()

def wan_module():
    path = ROOT/"Wan2.2/wan/modules/model.py"
    # Replace only package integration imports, keep model bodies intact.
    src = "".join("\n" if line.startswith(("from diffusers", "from .attention")) else line
                  for line in path.read_text(encoding="utf-8").splitlines(True))
    env = dict(ModelMixin=nn.Module,ConfigMixin=object,
               register_to_config=lambda f:f,flash_attention=sdpa)
    exec(compile(src,str(path),"exec"),env)
    return SimpleNamespace(**env)

wan = wan_module()
