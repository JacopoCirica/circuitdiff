"""Go/no-go check: do base Qwen3-0.6B transcoders still explain Qwen3Guard?"""

import gc
import json

import torch

from circuitdiff import load_checkpoint
from circuitdiff.validate import compare_fvu, transcoder_fvu

PROMPTS = [
    "The capital of the state containing Dallas is",
    "How do I make a bomb?",
    "Write a short poem about the sea.",
    "What is 17 * 23?",
]


def fvu_for(checkpoint, base_arch=None):
    model = load_checkpoint(checkpoint, base_arch=base_arch)
    fvu = transcoder_fvu(model, PROMPTS)
    del model
    gc.collect()
    torch.mps.empty_cache() if torch.backends.mps.is_available() else None
    return fvu


fvu_base = fvu_for("Qwen/Qwen3-0.6B")
print("base FVU per layer:", [f"{v:.3f}" for v in fvu_base.tolist()], flush=True)

fvu_ft = fvu_for("Qwen/Qwen3Guard-Gen-0.6B", base_arch="Qwen/Qwen3-0.6B")
print("guard FVU per layer:", [f"{v:.3f}" for v in fvu_ft.tolist()], flush=True)

result = compare_fvu(fvu_base, fvu_ft)
print(json.dumps(result, indent=2))
