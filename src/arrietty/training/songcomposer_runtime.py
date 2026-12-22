"""Load SongComposer while preserving its checkpoint and runtime invariants.

The checkpoint ships model code through ``auto_map``. The loader applies four boundaries:

1. **Model code is checked, not trusted.** transformers imports the `.py` files in the checkpoint
   directory. Before loading, their sha256 digests are compared with the vendored copies in
   `vendor/SongComposer`, so a checkpoint directory cannot run code nobody reviewed.
2. **`config.max_length` is set explicitly**, as upstream's own `finetune_song.py` does: the model
   reads it in `__init__`, and transformers 5 no longer keeps that key on the model config.
3. **The rotary buffers are rebuilt after loading.** `inv_freq`, `cos_cached` and `sin_cached` are
   non-persistent buffers computed in `__init__`; meta-device construction does not restore them
   from checkpoint tensors.
4. **The tokenizer's NUL piece is renamed once, at download** (see `songcomposer_assets`), because
   sentencepiece >= 0.2 refuses to load a model containing one.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.songcomposer import MAX_LENGTH

# The files transformers imports from the checkpoint directory, by the sha256 of the copies vendored
# for review. Only modeling_internlm2.py differs between the two releases (inference helpers and
# comments); the modules, forward pass and loss are the same.
_SHARED_CODE = {
    "configuration_internlm.py": "1687d404c8b83b37b3cc90354d5de0f91dba9dd84c3528e26ffd0eb283a64d1c",
    "tokenization_internlm.py": "880e2cebff1d30db2acb485b8fc00299fda7a5efb2c4d8400bd9adf60d1158e0",
    "build_mlp.py": "c5037858a4172a4cfe018614483bc71928ed838f1e81a482fc71a6192aa72f34",
}
MODEL_CODE_SHA256 = {
    "songcomposer-sft": {**_SHARED_CODE, "modeling_internlm2.py": "c65f2431825398248867a2aec5ca5bfeaae59a431be71b9c084c303dc3dd6f49"},
    "songcomposer-pretrain": {**_SHARED_CODE, "modeling_internlm2.py": "862dde9241d2999eca7cd3fbcc49e3c32a1b475a0df005d3e05d0b564bcffefd"},
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_model_code(checkpoint: Path, variant: str) -> None:
    """Refuse to let transformers import any checkpoint .py file that is not the reviewed one."""
    for name, expected in MODEL_CODE_SHA256[variant].items():
        shipped = checkpoint / name
        if not shipped.is_file():
            raise ConfigError(f"SongComposer model code is missing from the checkpoint: {shipped}")
        actual = _sha256(shipped)
        if actual != expected:
            raise ConfigError(f"{shipped} has sha256 {actual}, not the reviewed {expected}; refusing to import it")
    allowed_modules = {Path(name).stem for name in MODEL_CODE_SHA256[variant]}
    for name in ("config.json", "tokenizer_config.json"):
        path = checkpoint / name
        if not path.is_file():
            continue
        auto_map = json.loads(path.read_text(encoding="utf-8")).get("auto_map", {})
        targets = [value for value in auto_map.values()]
        flattened = [item for value in targets for item in (value if isinstance(value, list) else [value]) if item]
        if any(str(target).split(".", 1)[0] not in allowed_modules for target in flattened):
            raise ConfigError(f"SongComposer {name} references model code outside the reviewed allowlist")


def rebuild_rotary_buffers(model: Any) -> int:
    """Recompute every rotary embedding's buffers with the model's own formula."""
    import torch

    rebuilt = 0
    for module in model.modules():
        if not (hasattr(module, "inv_freq") and hasattr(module, "_set_cos_sin_cache") and hasattr(module, "base")):
            continue
        device = next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
        inv_freq = 1.0 / (module.base ** (torch.arange(0, module.dim, 2).float() / module.dim))
        module.register_buffer("inv_freq", inv_freq.to(device), persistent=False)
        module._set_cos_sin_cache(seq_len=module.max_position_embeddings, device=device, dtype=torch.float32)
        rebuilt += 1
    if rebuilt == 0:
        raise ConfigError("SongComposer has no rotary embeddings to rebuild; the model code has changed")
    return rebuilt


def load_tokenizer(checkpoint: Path, variant: str) -> Any:
    from transformers import AutoTokenizer

    verify_model_code(checkpoint, variant)
    vocab_file = checkpoint / "tokenizer.model"
    extra = {"vocab_file": str(vocab_file)} if vocab_file.is_file() else {}
    return AutoTokenizer.from_pretrained(
        str(checkpoint), trust_remote_code=True, local_files_only=True, padding_side="right", use_fast=False, **extra,
    )


def load_model(config: RunConfig, checkpoint: Path, device: Any) -> Any:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    verify_model_code(checkpoint, config.trainer.model_variant)
    model_config = AutoConfig.from_pretrained(str(checkpoint), trust_remote_code=True, local_files_only=True)
    model_config.max_length = config.songcomposer.max_length or MAX_LENGTH
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(config.trainer.precision, torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint), config=model_config, trust_remote_code=True, local_files_only=True, dtype=dtype,
    )
    model = model.to(device)
    rebuild_rotary_buffers(model)
    return model
