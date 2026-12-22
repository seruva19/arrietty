"""Restricted loaders for the exact released VampNet checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.assets.vampnet import VARIANT, verify_vampnet_assets

_CODEC_KWARGS: dict[str, Any] = {
    "encoder_dim": 64,
    "encoder_rates": [2, 6, 8, 8],
    "decoder_dim": 1536,
    "decoder_rates": [6, 4, 4, 2, 2, 2],
    "n_codebooks": 14,
    "codebook_size": 1024,
    "codebook_dim": 8,
    "quantizer_dropout": False,
    "sample_rate": 44100,
}
_VAMPNET_KWARGS: dict[str, dict[str, Any]] = {
    "coarse.pth": {
        "n_heads": 20, "n_layers": 20, "r_cond_dim": 0,
        "n_codebooks": 4, "n_conditioning_codebooks": 0,
        "latent_dim": 8, "embedding_dim": 1280, "vocab_size": 1024,
        "flash_attn": False, "noise_mode": "mask",
    },
    "c2f.pth": {
        "n_heads": 20, "n_layers": 16, "r_cond_dim": 0,
        "n_codebooks": 14, "n_conditioning_codebooks": 4,
        "latent_dim": 8, "embedding_dim": 1280, "vocab_size": 1024,
        "flash_attn": False, "noise_mode": "mask", "dropout": 0.1,
    },
}
_TENSOR_COUNTS = {"codec.pth": 680, "coarse.pth": 168, "c2f.pth": 136}


def _same_typed_value(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(
            isinstance(key, str) and _same_typed_value(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_typed_value(left, right) for left, right in zip(actual, expected)
        )
    return actual == expected


def _verified_release_path(path: Path, filename: str) -> Path:
    supplied = Path(path).absolute()
    if supplied.name != filename:
        raise ConfigError(f"VampNet expected {filename}, got {supplied.name}")
    try:
        verified = verify_vampnet_assets(supplied.parent.parent, VARIANT)
    except RuntimeError as exc:
        raise ConfigError(f"VampNet release inventory is invalid: {exc}") from exc
    expected = verified[filename].absolute()
    if supplied != expected:
        raise ConfigError(f"VampNet checkpoint is outside the verified release: {supplied}")
    return expected


def _restricted_payload(
    path: Path, *, expected_kwargs: dict[str, Any], expected_tensors: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ConfigError(f"VampNet {path.name} is not restricted-loadable") from exc
    if not isinstance(payload, dict) or set(payload) != {"state_dict", "metadata"}:
        raise ConfigError(f"VampNet {path.name} has an unexpected top-level schema")
    metadata, state = payload["metadata"], payload["state_dict"]
    if not isinstance(metadata, dict) or set(metadata) != {"kwargs"}:
        raise ConfigError(f"VampNet {path.name} has unexpected metadata")
    if not _same_typed_value(metadata["kwargs"], expected_kwargs):
        raise ConfigError(f"VampNet {path.name} constructor metadata does not match the release")
    if (not isinstance(state, dict) or len(state) != expected_tensors
            or any(not isinstance(key, str) or not key for key in state)
            or any(not isinstance(value, torch.Tensor) or value.layout is not torch.strided
                   for value in state.values())):
        raise ConfigError(f"VampNet {path.name} tensor inventory is invalid")
    return state, metadata


def _strict_state(
    model: Any, state: dict[str, Any], *, compatible_loralib_missing: bool,
) -> None:
    import torch

    expected = model.state_dict()
    extras = set(state) - set(expected)
    missing = set(expected) - set(state)
    if extras:
        raise ConfigError(f"VampNet checkpoint has unexpected tensors: {sorted(extras)}")
    if compatible_loralib_missing:
        allowed = {name for name in expected if name.endswith((".lora_A", ".lora_B"))}
        if missing != allowed or len(allowed) != int(model.n_layers) * 10:
            raise ConfigError("VampNet checkpoint has an unexpected loralib compatibility surface")
        for name in allowed:
            tensor = expected[name]
            if name.endswith(".lora_B") and torch.count_nonzero(tensor).item() != 0:
                raise ConfigError("VampNet loralib compatibility initialization is not neutral")
    elif missing:
        raise ConfigError(f"VampNet checkpoint is missing tensors: {sorted(missing)}")
    for name, tensor in state.items():
        reference = expected[name]
        if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
            raise ConfigError(f"VampNet tensor geometry mismatch: {name}")
    complete = dict(state)
    complete.update({name: expected[name] for name in missing})
    result = model.load_state_dict(complete, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ConfigError("VampNet strict state loading did not consume the exact inventory")


def load_vampnet_checkpoint(path: Path, model_class: type[Any]) -> Any:
    filename = Path(path).name
    kwargs = _VAMPNET_KWARGS.get(filename)
    if kwargs is None:
        raise ConfigError(f"Unknown VampNet stage checkpoint: {filename}")
    verified = _verified_release_path(path, filename)
    state, metadata = _restricted_payload(
        verified, expected_kwargs=kwargs, expected_tensors=_TENSOR_COUNTS[filename],
    )
    model = model_class(**kwargs)
    _strict_state(model, state, compatible_loralib_missing=True)
    model.metadata = metadata
    return model


def load_vampnet_codec(path: Path, codec_class: type[Any]) -> Any:
    verified = _verified_release_path(path, "codec.pth")
    state, metadata = _restricted_payload(
        verified, expected_kwargs=_CODEC_KWARGS, expected_tensors=_TENSOR_COUNTS["codec.pth"],
    )
    codec = codec_class(**_CODEC_KWARGS)
    _strict_state(codec, state, compatible_loralib_missing=False)
    codec.metadata = metadata
    codec.eval()
    return codec


def freeze_upstream_loralib_parameters(model: Any) -> tuple[str, ...]:
    """Keep upstream's neutral built-in LoRA matrices outside the PEFT adapter."""
    frozen: list[str] = []
    for name, parameter in model.named_parameters():
        if name.endswith((".lora_A", ".lora_B")):
            parameter.requires_grad_(False)
            frozen.append(name)
    expected = int(model.get_base_model().n_layers) * 10
    if len(frozen) != expected:
        raise ConfigError("VampNet upstream loralib parameter inventory changed")
    return tuple(sorted(frozen))


def validate_peft_adapter_state(model: Any) -> tuple[str, ...]:
    """Confirm that PEFT exports only its configured adapter matrices."""
    from peft.utils.save_and_load import get_peft_model_state_dict

    state = get_peft_model_state_dict(model)
    names = tuple(sorted(state))
    if not names or len(names) % 2 or any(
        not name.endswith((".lora_A.weight", ".lora_B.weight")) for name in names
    ):
        raise ConfigError("VampNet PEFT adapter tensor inventory changed")
    a_prefixes = {name.removesuffix(".lora_A.weight") for name in names
                  if name.endswith(".lora_A.weight")}
    b_prefixes = {name.removesuffix(".lora_B.weight") for name in names
                  if name.endswith(".lora_B.weight")}
    if not a_prefixes or a_prefixes != b_prefixes:
        raise ConfigError("VampNet PEFT adapter matrices are not paired")
    if any(name.endswith((".lora_A", ".lora_B")) for name in names):
        raise ConfigError("VampNet upstream loralib tensors entered the PEFT adapter")
    return names
