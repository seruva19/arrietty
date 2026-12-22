"""Merge a YuE stage-1 LoRA adapter into the base model for vendor inference.

The vendor inference script (`inference/infer.py`) loads the stage-1 model by path with
`AutoModelForCausalLM.from_pretrained`, so the simplest way to evaluate a trained adapter
through the full 2-stage pipeline is to merge the adapter into the base and point the
script at the merged directory.

Usage: merge_yue_lora.py <base_dir> <adapter_dir> <out_dir>
"""

from __future__ import annotations

import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM


def main() -> None:
    base_dir, adapter_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    print(f"loading base {base_dir}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16)
    print(f"applying adapter {adapter_dir}", flush=True)
    model = PeftModel.from_pretrained(model, adapter_dir)
    print("merging...", flush=True)
    model = model.merge_and_unload()
    print(f"saving merged model to {out_dir}", flush=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    print("MERGE_DONE", flush=True)


if __name__ == "__main__":
    main()
