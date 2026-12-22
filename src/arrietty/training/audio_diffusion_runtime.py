from __future__ import annotations

from arrietty.training import music_flow

import json
import types
from pathlib import Path
from typing import Any
from types import SimpleNamespace

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.audio_diffusion import download_audio_diffusion_checkpoints, missing_audio_diffusion_checkpoints
from arrietty.assets.audioldm import variant_spec, verify_audioldm_assets
from arrietty.assets.audioldm2 import variant_spec as audioldm2_variant_spec, verify_audioldm2_assets
from arrietty.training.lora_utils import json_ready
from arrietty.training.tango_patches import (
    PATCH_IDS,
    TANGO_PATCHES,
    TangoPatch,
    TangoPatchRecord,
    _install_tango_diffusers_compat,
    _install_tango_librosa_compat,
    _install_tango_scheduler_compat,
    _legacy_mel,
    _legacy_pad_center,
    last_patch_record,
    tango_import_context,
)

# Re-export compatibility helpers used by consumers of this module.
__all__ = [
    "DIFFUSERS_REPOS", "TANGO_REPOS", "PATCH_IDS", "TANGO_PATCHES", "TangoPatch",
    "TangoPatchRecord", "tango_import_context", "last_patch_record", "load_bundle",
    "inject_lora", "save_adapter", "patch_audioldm2_gradient_checkpointing",
    "_install_tango_diffusers_compat", "_install_tango_librosa_compat",
    "_install_tango_scheduler_compat", "_legacy_mel", "_legacy_pad_center",
]

_json_ready = json_ready


DIFFUSERS_REPOS = {
    "audioldm-s-full-v2": "cvssp/audioldm-s-full-v2",
    "audioldm-m-full": "cvssp/audioldm-m-full",
    "audioldm-l-full": "cvssp/audioldm-l-full",
    "audioldm2-full": "cvssp/audioldm2",
    "audioldm2-music-665k": "cvssp/audioldm2-music",
    "audioldm2-full-large-1150k": "cvssp/audioldm2-large",
}
TANGO_REPOS = {
    "tango": "declare-lab/tango", "tango-full": "declare-lab/tango-full",
    "tango-music-af-ft-mc": "declare-lab/tango-music-af-ft-mc",
    "tango2": "declare-lab/tango2", "tango2-full": "declare-lab/tango2-full",
}


# TANGO runtime compatibility patches use the ordered `tango_patches` registry
# in memory and do not mutate the user-provisioned checkout.
def load_bundle(config: RunConfig, adapter: Path | None = None) -> tuple[Any, str]:
    backend = config.trainer.backend
    if backend in {"audioldm", "audioldm2"}:
        pipe = _load_diffusers(config)
        if adapter is not None and not music_flow.load_native(pipe.unet, adapter, backend, config.trainer.model_variant):
            _load_adapter(pipe.unet, adapter)
        return pipe, "diffusers"
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "tango.py").is_file():
        raise ConfigError(
            f"{backend} requires the pinned official source in trainer.vendor_repo; run "
            f"`arrietty vendors fetch --backend {backend} --root ./vendor` and set "
            "trainer.vendor_repo to ./vendor/Tango"
        )
    root = config.trainer.checkpoints_dir / config.trainer.model_variant
    missing = missing_audio_diffusion_checkpoints(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if missing:
        if config.trainer.asset_offline_mode or not config.trainer.auto_download_checkpoints:
            raise ConfigError("Missing TANGO assets: " + ", ".join(missing))
        download_audio_diffusion_checkpoints(config.trainer.checkpoints_dir, config.trainer.model_variant)
        remaining = missing_audio_diffusion_checkpoints(config.trainer.checkpoints_dir, config.trainer.model_variant)
        if remaining:
            raise ConfigError("Missing TANGO assets after download: " + ", ".join(remaining))
    source_root = vendor / "tango2" if backend == "tango2" else vendor
    if backend == "tango2" and not source_root.is_dir():
        raise ConfigError("tango2 requires the `tango2/` subtree in the pinned TANGO checkout")
    wrapper = _load_tango_source(source_root, root)
    if adapter is not None and not music_flow.load_native(wrapper.model.unet, adapter, backend, config.trainer.model_variant):
        _load_adapter(wrapper.model.unet, adapter)
    return wrapper, "tango"


def _load_tango_source(vendor: Path, root: Path) -> Any:
    import torch
    from diffusers import DDPMScheduler
    with tango_import_context(vendor) as patches:
        from audioldm.audio.stft import TacotronSTFT
        from audioldm.variational_autoencoder import AutoencoderKL
        from models import AudioDiffusion
        vae = AutoencoderKL(**json.loads((root / "vae_config.json").read_text(encoding="utf-8")))
        stft = TacotronSTFT(**json.loads((root / "stft_config.json").read_text(encoding="utf-8")))
        main_config = json.loads((root / "main_config.json").read_text(encoding="utf-8"))
        main_config = _localize_tango_config(main_config, root.parent)
        raw_unet_config = str(main_config.get("unet_model_config_path") or "")
        unet_config = Path(raw_unet_config)
        if raw_unet_config and not unet_config.is_absolute():
            main_config["unet_model_config_path"] = str((vendor / unet_config).resolve())
        model = AudioDiffusion(**main_config)
        vae.load_state_dict(torch.load(root / "pytorch_model_vae.bin", map_location="cpu", weights_only=True))
        stft.load_state_dict(torch.load(root / "pytorch_model_stft.bin", map_location="cpu", weights_only=True))
        model.load_state_dict(torch.load(root / "pytorch_model_main.bin", map_location="cpu", weights_only=True))
        scheduler = DDPMScheduler.from_pretrained(main_config["scheduler_name"], subfolder="scheduler")
    # `patches` names exactly which runtime compat patches ran, for run auditing.
    return SimpleNamespace(vae=vae.eval(), stft=stft.eval(), model=model.eval(),
                           scheduler=scheduler, tango_patches=patches.as_dict())


def _localize_tango_config(main_config: dict[str, Any], checkpoints_root: Path) -> dict[str, Any]:
    config = dict(main_config)
    if config.get("text_encoder_name") != "google/flan-t5-large":
        raise ConfigError("TANGO checkpoint declares an unsupported text encoder")
    shared = checkpoints_root / "tango_shared"
    config["text_encoder_name"] = str((shared / "flan-t5-large").resolve())
    scheduler = str(config.get("scheduler_name") or "")
    if scheduler == "sd2-community/stable-diffusion-2-1":
        config["scheduler_name"] = str(
            (shared / "schedulers" / scheduler.replace("/", "--")).resolve()
        )
    elif scheduler != "stabilityai/stable-diffusion-2-1":
        raise ConfigError(f"TANGO checkpoint declares an unsupported scheduler: {scheduler}")
    return config


def _load_diffusers(config: RunConfig) -> Any:
    import torch
    from diffusers import AudioLDM2Pipeline, AudioLDMPipeline

    cls = AudioLDM2Pipeline if config.trainer.backend == "audioldm2" else AudioLDMPipeline
    root = config.trainer.checkpoints_dir / config.trainer.model_variant
    load_options: dict[str, Any] = {}
    if config.trainer.backend == "audioldm":
        verify_audioldm_assets(root, config.trainer.model_variant)
        source = root
        load_options = {
            "local_files_only": True,
            "use_safetensors": bool(variant_spec(config.trainer.model_variant)["use_safetensors"]),
        }
    else:
        verify_audioldm2_assets(root, config.trainer.model_variant)
        source = root
        load_options = {
            "local_files_only": True,
            "use_safetensors": bool(audioldm2_variant_spec(config.trainer.model_variant)["use_safetensors"]),
        }
    dtype = torch.float32
    if config.trainer.device.startswith("cuda") and config.trainer.precision != "fp32":
        dtype = torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16
    pipeline = cls.from_pretrained(
        source, cache_dir=str(config.trainer.checkpoints_dir / "hf_cache"),
        torch_dtype=dtype, **load_options,
    )
    if config.trainer.backend == "audioldm2":
        _patch_audioldm2_language_model(pipeline.language_model)
    return pipeline


def _patch_audioldm2_language_model(model: Any) -> bool:
    """Restore the generation helper removed from GPT2Model in Transformers 5."""
    if hasattr(model, "_update_model_kwargs_for_generation"):
        return False
    from transformers.generation.utils import GenerationMixin

    method = GenerationMixin._update_model_kwargs_for_generation
    model._update_model_kwargs_for_generation = types.MethodType(method, model)
    return True


def patch_audioldm2_gradient_checkpointing(unet: Any) -> int:
    """Adapt AudioLDM2's legacy positional checkpoint call to Diffusers 0.38."""
    patched = 0
    for module in unet.modules():
        original = getattr(module, "_gradient_checkpointing_func", None)
        if not callable(original):
            continue

        def compatible(function: Any, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            if type(function).__name__ == "Transformer2DModel" and len(args) == 7:
                args = args[:4] + (None,) + args[4:]
            return _original(function, *args, **kwargs)

        module._gradient_checkpointing_func = compatible
        patched += 1
    return patched


def inject_lora(config: RunConfig, unet: Any) -> Any:
    if music_flow.native_requested(config):
        return music_flow.inject_native(config, unet)

    from peft import LoraConfig, inject_adapter_in_model

    for parameter in unet.parameters():
        parameter.requires_grad = False
    peft_config = LoraConfig(
        r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
        bias=config.lora.bias, target_modules=config.lora.target_modules,
    )
    inject_adapter_in_model(peft_config, unet)
    return peft_config


def save_adapter(config: RunConfig, unet: Any, peft_config: Any, path: Path) -> None:
    if isinstance(peft_config, music_flow.NativeAdapter):
        return peft_config.save(unet, path)

    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in get_peft_model_state_dict(unet).items()}
    save_file(state, path / "adapter_model.safetensors")
    payload = {"format": "arrietty-audio-diffusion-lora-v1", "backend": config.trainer.backend,
               "base_model": config.trainer.model_variant, "peft": json_ready(peft_config.to_dict())}
    (path / "adapter_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_adapter(unet: Any, path: Path) -> None:
    from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    payload = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    inject_adapter_in_model(LoraConfig(**payload["peft"]), unet)
    set_peft_model_state_dict(unet, load_file(path / "adapter_model.safetensors"))
