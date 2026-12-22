from __future__ import annotations

from arrietty.training import music_flow

import json
import inspect
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.diffrhythm import (
    _valid_g2p_model, download_diffrhythm_checkpoints, missing_diffrhythm_checkpoints,
)
from arrietty.training.lora_utils import json_ready

REPOS = {"diffrhythm-1_2": "ASLP-lab/DiffRhythm-1_2", "diffrhythm-1_2-full": "ASLP-lab/DiffRhythm-1_2-full"}


@contextmanager
def source_context(vendor: Path) -> Iterator[None]:
    import torchaudio
    value = str(vendor.resolve()); previous = Path.cwd()
    had_resample = hasattr(torchaudio.functional, "Resample")
    previous_resample = getattr(torchaudio.functional, "Resample", None)
    if not had_resample:
        torchaudio.functional.Resample = torchaudio.transforms.Resample
    sys.path.insert(0, value); os.chdir(vendor)
    try:
        yield
    finally:
        os.chdir(previous)
        if had_resample:
            torchaudio.functional.Resample = previous_resample
        else:
            delattr(torchaudio.functional, "Resample")
        if value in sys.path:
            sys.path.remove(value)


def load_diffrhythm(config: RunConfig, adapter: Path | None = None) -> tuple[Any, Any, Any, Any]:
    import torch

    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "model" / "cfm.py").is_file():
        raise ConfigError("DiffRhythm requires the pinned official source")
    vendor = vendor.resolve()
    max_frames = 6144 if config.trainer.model_variant.endswith("full") else 2048
    from arrietty.diffrhythm_dependencies import prepare_diffrhythm_lyric_dependencies
    prepare_diffrhythm_lyric_dependencies()
    checkpoints_root = _ensure_diffrhythm_assets(config)
    root = checkpoints_root / config.trainer.model_variant
    checkpoint = root / "cfm_model.pt"
    vae_root = checkpoints_root / "vae"
    vae_path = vae_root / "vae_model.pt"
    g2p_model = (checkpoints_root / "g2p" / "poly_bert_model.onnx").resolve()
    if not _valid_g2p_model(g2p_model):
        raise ConfigError(
            "DiffRhythm G2P model is missing or invalid at "
            f"{g2p_model}; enable checkpoint downloads while online"
        )
    with source_context(vendor), _g2p_onnx_redirect(g2p_model):
        _patch_llama_decoder_compat()
        from model.cfm import CFM
        from model.dit import DiT
        from infer.infer_utils import CNENTokenizer, load_checkpoint
        from muq import MuQMuLan
        model_config = json.loads((vendor / "config" / "diffrhythm-1b.json").read_text(encoding="utf-8"))
        cfm = CFM(transformer=DiT(**model_config["model"], max_frames=max_frames),
                  num_channels=model_config["model"]["mel_dim"], max_frames=max_frames)
        cfm = load_checkpoint(cfm, str(checkpoint), device="cpu", use_ema=False)
        tokenizer = CNENTokenizer()
        muq = _load_local_muq(MuQMuLan, checkpoints_root / "muq")
    vae = torch.jit.load(str(vae_path), map_location="cpu").eval()
    if adapter is not None:
        # The upstream checkpoint loader returns FP16 parameters. Select the
        # requested dtype before PEFT copies adapter values into those parameters.
        cfm.to(dtype={"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[config.trainer.precision])
        if not music_flow.load_native(cfm.transformer, adapter, "diffrhythm", config.trainer.model_variant):
            load_adapter(cfm.transformer, adapter)
    return cfm, tokenizer, muq, vae


def _ensure_diffrhythm_assets(config: RunConfig) -> Path:
    checkpoints_root = config.trainer.checkpoints_dir.resolve()
    missing = missing_diffrhythm_checkpoints(checkpoints_root, config.trainer.model_variant)
    if missing:
        if config.trainer.asset_offline_mode or not config.trainer.auto_download_checkpoints:
            raise ConfigError("Missing DiffRhythm assets: " + ", ".join(missing))
        download_diffrhythm_checkpoints(checkpoints_root, config.trainer.model_variant)
        remaining = missing_diffrhythm_checkpoints(checkpoints_root, config.trainer.model_variant)
        if remaining:
            raise ConfigError("Missing DiffRhythm assets after download: " + ", ".join(remaining))
    return checkpoints_root


@contextmanager
def _g2p_onnx_redirect(model_path: Path) -> Iterator[None]:
    """Redirect only the pinned G2P ONNX lookup outside the vendor source tree."""
    import onnxruntime

    original = onnxruntime.InferenceSession

    def redirected(path: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            requested = Path(path) if isinstance(path, (str, os.PathLike)) else None
        except (TypeError, ValueError):
            requested = None
        expected = ("g2p", "sources", "g2p_chinese_model", "poly_bert_model.onnx")
        if requested is not None and tuple(part.lower() for part in requested.parts[-4:]) == expected:
            path = str(model_path)
        return original(path, *args, **kwargs)

    onnxruntime.InferenceSession = redirected
    try:
        yield
    finally:
        onnxruntime.InferenceSession = original


@contextmanager
def _muq_local_redirect(root: Path) -> Iterator[None]:
    """Resolve MuQ's nested pretrained towers from managed local snapshots."""
    from muq import MuQ
    from transformers import AutoTokenizer, XLMRobertaModel

    routes = (
        (MuQ, "OpenMuQ/MuQ-large-msd-iter", (root / "audio").resolve()),
        (XLMRobertaModel, "xlm-roberta-base", (root / "text").resolve()),
        (AutoTokenizer, "xlm-roberta-base", (root / "text").resolve()),
    )
    originals: list[tuple[Any, Any]] = []
    for model_class, repo_id, local_path in routes:
        descriptor = inspect.getattr_static(model_class, "from_pretrained")
        original = getattr(model_class, "from_pretrained")

        def redirected(cls: Any, source: Any, *args: Any, _repo: str = repo_id,
                       _path: Path = local_path, _original: Any = original, **kwargs: Any) -> Any:
            if source == _repo:
                source = str(_path)
                kwargs.pop("revision", None)
                kwargs["local_files_only"] = True
            return _original(source, *args, **kwargs)

        originals.append((model_class, descriptor))
        setattr(model_class, "from_pretrained", classmethod(redirected))
    try:
        yield
    finally:
        for model_class, descriptor in reversed(originals):
            setattr(model_class, "from_pretrained", descriptor)


def _load_local_muq(muq_class: Any, root: Path) -> Any:
    import torch

    config_path = root / "mulan" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    with _muq_local_redirect(root):
        muq = muq_class(config=config, hf_hub_cache_dir=str((root.parent / "hf_cache").resolve()))
        safetensors = root / "mulan" / "model.safetensors"
        if safetensors.is_file():
            from safetensors.torch import load_file
            state = load_file(str(safetensors), device="cpu")
        else:
            state = torch.load(root / "mulan" / "pytorch_model.bin", map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ConfigError("DiffRhythm MuQ checkpoint must contain a state dictionary")
        muq.load_state_dict(state, strict=True)
        muq.eval()
        # MuQ creates its tokenizer lazily; initialize it while the exact
        # repository redirect is active so later style prompts stay offline.
        _ = muq.mulan.text.tokenizer
    return muq


def _patch_llama_decoder_compat() -> None:
    """Restore the tuple return contract expected by official DiffRhythm."""
    from transformers.models.llama import modeling_llama

    decoder_class = modeling_llama.LlamaDecoderLayer
    current = decoder_class.forward
    if getattr(current, "_arrietty_diffrhythm_compat", False):
        return

    def compatible(module: Any, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
        result = current(module, *args, **kwargs)
        return result if isinstance(result, tuple) else (result,)

    compatible._arrietty_diffrhythm_compat = True
    decoder_class.forward = compatible


def inject_lora(config: RunConfig, transformer: Any) -> Any:
    if music_flow.native_requested(config):
        return music_flow.inject_native(config, transformer)

    from peft import LoraConfig, inject_adapter_in_model
    for parameter in transformer.parameters():
        parameter.requires_grad = False
    peft = LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                      bias=config.lora.bias, target_modules=config.lora.target_modules)
    inject_adapter_in_model(peft, transformer)
    return peft


def save_adapter(config: RunConfig, transformer: Any, peft: Any, path: Path) -> None:
    if isinstance(peft, music_flow.NativeAdapter):
        return peft.save(transformer, path)

    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    path.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in get_peft_model_state_dict(transformer).items()}
    save_file(state, path / "adapter_model.safetensors")
    payload = {"format": "arrietty-diffrhythm-lora-v1", "base_model": config.trainer.model_variant,
               "peft": json_ready(peft.to_dict())}
    (path / "adapter_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_adapter(transformer: Any, path: Path) -> None:
    from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    payload = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    inject_adapter_in_model(LoraConfig(**payload["peft"]), transformer)
    set_peft_model_state_dict(transformer, load_file(path / "adapter_model.safetensors"))
