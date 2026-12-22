"""Disk-backed, exact frozen-AR prefix keys/values for YuE2 acoustic training."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Mapping
from uuid import uuid4

import torch
from safetensors.torch import load_file, save_file


class YuE2ARCache:
    def __init__(self, directory: Path, identity: Mapping[str, object]):
        self.directory = Path(directory)
        # The caller supplies base/runtime/data/conditioning/training identity.
        if not identity:
            raise ValueError("AR cache requires a nonempty run identity")
        self.identity = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.directory.mkdir(parents=True, exist_ok=True)

    def get_or_create(self, model, ar_tokens: list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        from arrietty.training.yue2_objective import _backbone

        backbone = _backbone(model)
        if any(p.requires_grad for p in backbone.embed_tokens.parameters()):
            raise ValueError("AR embedding must be frozen for cached acoustic training")
        for layer in backbone.layers:
            if any(p.requires_grad for module in (layer.input_layernorm, layer.self_attn,
                                                  layer.post_attention_layernorm, layer.mlp)
                   for p in module.parameters()):
                raise ValueError("AR transformer path must be frozen for cached acoustic training")
        encoded = json.dumps({"version": 1, "identity": self.identity, "tokens": ar_tokens},
                             sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        path = self.directory / f"{digest}.safetensors"
        device = backbone.embed_tokens.weight.device
        dtype = backbone.embed_tokens.weight.dtype
        expected = {f"{side}_{i}" for i in range(len(backbone.layers)) for side in ("k", "v")}
        if path.exists():
            from safetensors import safe_open
            with safe_open(path, framework="pt", device="cpu") as handle:
                metadata = handle.metadata()
                if (metadata is None or metadata.get("digest") != digest
                        or metadata.get("version") != "1" or not metadata.get("payload_sha256")
                        or set(handle.keys()) != expected):
                    raise ValueError(f"invalid AR KV cache entry: {path}")
            tensors = load_file(str(path), device="cpu")
            if _payload_sha256(tensors) != metadata["payload_sha256"]:
                raise ValueError(f"AR KV cache payload checksum mismatch: {path}")
            result = []
            for i, layer in enumerate(backbone.layers):
                pair = (tensors[f"k_{i}"], tensors[f"v_{i}"])
                shape = (1, len(ar_tokens), layer.self_attn.num_kv_heads, layer.self_attn.head_dim)
                if any(t.shape != shape or t.dtype != dtype or not torch.isfinite(t).all() for t in pair):
                    raise ValueError(f"invalid AR KV cache tensor: {path}")
                result.append(tuple(t.to(device=device) for t in pair))
            return result

        with torch.no_grad():
            tokens = torch.tensor([ar_tokens], dtype=torch.long, device=device)
            positions = torch.arange(len(ar_tokens), device=device)[None]
            cos, sin = backbone.rotary_emb(positions)
            hidden = backbone.embed_tokens(tokens)
            result = []
            for layer in backbone.layers:
                _, k, v = layer.self_attn.project_qkv(layer.input_layernorm(hidden), cos, sin)
                result.append((k.detach(), v.detach()))
                hidden = layer(hidden, cos, sin)
        tensors = {f"{side}_{i}": value.cpu().contiguous()
                   for i, pair in enumerate(result) for side, value in zip(("k", "v"), pair)}
        temporary = self.directory / f".{digest}.{uuid4().hex}.tmp"
        try:
            save_file(tensors, str(temporary), metadata={
                "digest": digest, "version": "1", "payload_sha256": _payload_sha256(tensors),
            })
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return result


def _payload_sha256(tensors: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        digest.update(name.encode())
        digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
