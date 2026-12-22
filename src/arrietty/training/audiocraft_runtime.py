from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.training import music_ar
from arrietty.assets.audiocraft import REVISIONS
from arrietty.assets.audiogen import verify_audiogen_assets
from arrietty.assets.musicgen_style import verify_musicgen_style_assets
from arrietty.assets.magnet import verify_magnet_assets
from arrietty.config import ConfigError, RunConfig
from arrietty.training.lora_utils import json_ready

REPOS = {
    "jasco-chords-drums-400M": "facebook/jasco-chords-drums-400M",
    "jasco-chords-drums-1B": "facebook/jasco-chords-drums-1B",
    "magnet-small-10secs": "facebook/magnet-small-10secs",
    "magnet-medium-10secs": "facebook/magnet-medium-10secs",
    "magnet-small-30secs": "facebook/magnet-small-30secs",
    "magnet-medium-30secs": "facebook/magnet-medium-30secs",
    "musicgen-style": "facebook/musicgen-style",
    "audiogen-medium": "facebook/audiogen-medium",
}


@contextmanager
def audiocraft_import_context(vendor: Path) -> Iterator[None]:
    value = str(vendor.resolve())
    sys.path.insert(0, value)
    try:
        yield
    finally:
        if value in sys.path:
            sys.path.remove(value)


def ensure_checkpoint(config: RunConfig) -> Path:
    root = config.trainer.checkpoints_dir / config.trainer.model_variant
    if config.trainer.backend == "audiogen":
        verify_audiogen_assets(root)
        return root
    if config.trainer.backend == "musicgen_style":
        verify_musicgen_style_assets(root)
        return root
    if config.trainer.backend == "magnet":
        verify_magnet_assets(root, config.trainer.model_variant)
        return root
    if not (root / "state_dict.bin").is_file() or not (root / "compression_state_dict.bin").is_file():
        from huggingface_hub import snapshot_download
        root.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=REPOS[config.trainer.model_variant],
                          revision=REVISIONS.get(config.trainer.model_variant), local_dir=str(root),
                          allow_patterns=["state_dict.bin", "compression_state_dict.bin", "*.json", "*.pkl"])
    return root


def load_audiocraft(config: RunConfig, adapter: Path | None = None) -> Any:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "audiocraft" / "__init__.py").is_file():
        raise ConfigError("AudioCraft backend requires the pinned official source")
    root = ensure_checkpoint(config)
    with audiocraft_import_context(vendor):
        if config.trainer.backend == "jasco":
            from audiocraft.models import JASCO
            model = JASCO.get_pretrained(str(root), device="cpu",
                                         chords_mapping_path=str(vendor / "assets" / "chord_to_index_mapping.pkl"))
        elif config.trainer.backend == "magnet":
            model = _load_local_magnet(root)
        elif config.trainer.backend == "audiogen":
            model = _load_local_audiogen(root)
        elif config.trainer.backend == "musicgen_style":
            model = _load_local_musicgen_style(root)
        else:
            from audiocraft.models import MusicGen
            model = MusicGen.get_pretrained(str(root), device="cpu")
        # MAGNeT v1 requires xFormers. Other supported AudioCraft families use
        # torch SDPA because their xFormers causal bias can remain on CPU.
        from audiocraft.modules.transformer import set_efficient_attention_backend
        attention_backend = "xformers" if config.trainer.backend == "magnet" else "torch"
        set_efficient_attention_backend(attention_backend)
    if adapter is not None:
        load_adapter(config, model.lm, adapter)
    return model


def _load_local_audiogen(root: Path) -> Any:
    """Build AudioGen with its pinned T5 conditioner and no implicit downloads."""
    from audiocraft.models import AudioGen
    from audiocraft.models import builders, loaders
    from omegaconf import OmegaConf

    compression_model = loaders.load_compression_model(root, device="cpu")
    package = loaders.load_lm_model_ckpt(root)
    cfg = OmegaConf.create(package["xp.cfg"])
    cfg.device = "cpu"
    cfg.dtype = "float32"
    loaders._delete_param(cfg, "conditioners.self_wav.chroma_stem.cache_path")
    loaders._delete_param(cfg, "conditioners.args.merge_text_conditions_p")
    loaders._delete_param(cfg, "conditioners.args.drop_desc_p")
    _validate_local_audiogen_conditioner(cfg)
    (root / "t5-large").resolve(strict=True)
    previous_cwd = Path.cwd()
    previous_offline = os.environ.get("HF_HUB_OFFLINE")
    try:
        os.chdir(root)
        os.environ["HF_HUB_OFFLINE"] = "1"
        lm = builders.get_lm_model(cfg)
    finally:
        os.chdir(previous_cwd)
        if previous_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous_offline
    lm.load_state_dict(package["best_state"])
    lm.eval()
    lm.cfg = cfg
    if "self_wav" in lm.condition_provider.conditioners:
        raise ConfigError("AudioGen checkpoint unexpectedly enables waveform conditioning")
    return AudioGen(str(root), compression_model, lm)


def _load_local_magnet(root: Path) -> Any:
    """Load MAGNeT with its verified local T5 conditioner only."""
    from audiocraft.models import MAGNeT, builders, loaders
    from audiocraft.modules.transformer import set_efficient_attention_backend
    from omegaconf import OmegaConf
    compression = loaders.load_compression_model_ckpt(root)
    if "pretrained" in compression:
        raise ConfigError("MAGNeT compression checkpoint delegates to an external model")
    if not {"xp.cfg", "best_state"} <= set(compression):
        raise ConfigError("MAGNeT compression checkpoint package contract changed")
    compression_cfg = OmegaConf.create(compression["xp.cfg"])
    compression_cfg.device = "cpu"
    compression_model = builders.get_compression_model(compression_cfg)
    compression_model.load_state_dict(compression["best_state"])
    compression_model.eval()
    package = loaders.load_lm_model_ckpt(root)
    cfg = OmegaConf.create(package["xp.cfg"]); cfg.device = "cpu"; cfg.dtype = "float32"
    loaders._delete_param(cfg, "conditioners.args.merge_text_conditions_p")
    loaders._delete_param(cfg, "conditioners.args.drop_desc_p")
    cfg.transformer_lm.compression_model_framerate = int(compression_model.frame_rate)
    cfg.transformer_lm.segment_duration = cfg.dataset.segment_duration
    cfg.transformer_lm.span_len = cfg.masking.span_len
    t5 = (root / "t5-base").resolve(strict=True)
    old_offline = os.environ.get("HF_HUB_OFFLINE")
    old_t5 = os.environ.get("ARRIETTY_AUDIOCRAFT_T5_DIR")
    try:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["ARRIETTY_AUDIOCRAFT_T5_DIR"] = str(t5)
        set_efficient_attention_backend("xformers")
        lm = builders.get_lm_model(cfg)
    finally:
        if old_offline is None: os.environ.pop("HF_HUB_OFFLINE", None)
        else: os.environ["HF_HUB_OFFLINE"] = old_offline
        if old_t5 is None: os.environ.pop("ARRIETTY_AUDIOCRAFT_T5_DIR", None)
        else: os.environ["ARRIETTY_AUDIOCRAFT_T5_DIR"] = old_t5
    lm.load_state_dict(package["best_state"]); lm.eval(); lm.cfg = cfg
    _register_magnet_attention_masks(lm)
    conditioners = lm.condition_provider.conditioners
    if "self_wav" in conditioners:
        conditioners["self_wav"].match_len_on_eval = True
    return MAGNeT(name=str(root), compression_model=compression_model, lm=lm)


def _register_magnet_attention_masks(lm: Any) -> None:
    """Register MAGNeT's precomputed stage masks so normal module moves include them."""
    masks = getattr(lm, "attn_mask_per_stage", None)
    if (not isinstance(masks, list) or not callable(getattr(lm, "named_buffers", None))
            or not callable(getattr(lm, "register_buffer", None))):
        return
    names: list[str | None] = []
    for index, mask in enumerate(masks):
        if mask is None:
            names.append(None)
            continue
        name = f"_arrietty_magnet_attention_mask_{index}"
        if name not in dict(lm.named_buffers()):
            lm.register_buffer(name, mask, persistent=False)
        names.append(name)
    lm._arrietty_magnet_attention_mask_names = tuple(names)
    _sync_magnet_attention_masks(lm)


def _sync_magnet_attention_masks(lm: Any) -> None:
    names = getattr(lm, "_arrietty_magnet_attention_mask_names", None)
    if not isinstance(names, tuple):
        return
    masks = []
    for name in names:
        if name is None:
            masks.append(None)
            continue
        mask = getattr(lm, name)
        masks.append(mask)
    lm.attn_mask_per_stage = masks


def _validate_local_audiogen_conditioner(cfg: Any) -> None:
    description = cfg.conditioners.description
    if description.model != "t5" or description.t5.name != "t5-large":
        raise ConfigError("AudioGen checkpoint has an unexpected text conditioner")
    if bool(description.t5.get("normalize_text", False)):
        raise ConfigError("AudioGen text normalization must remain disabled for offline loading")


def _load_local_musicgen_style(root: Path) -> Any:
    """Build MusicGen-Style from its exact local T5 and MERT assets."""
    from audiocraft.models import MusicGen, builders, loaders
    from omegaconf import OmegaConf

    compression_package = loaders.load_compression_model_ckpt(root)
    if "pretrained" in compression_package:
        raise ConfigError("MusicGen-Style compression checkpoint delegates to an external model")
    if not {"xp.cfg", "best_state"} <= set(compression_package):
        raise ConfigError("MusicGen-Style compression checkpoint package contract changed")
    compression_cfg = OmegaConf.create(compression_package["xp.cfg"])
    compression_cfg.device = "cpu"
    compression_model = builders.get_compression_model(compression_cfg)
    compression_model.load_state_dict(compression_package["best_state"])
    compression_model.eval()
    package = loaders.load_lm_model_ckpt(root)
    cfg = OmegaConf.create(package["xp.cfg"])
    cfg.device = "cpu"
    cfg.dtype = "float32"
    loaders._delete_param(cfg, "conditioners.self_wav.chroma_stem.cache_path")
    loaders._delete_param(cfg, "conditioners.args.merge_text_conditions_p")
    loaders._delete_param(cfg, "conditioners.args.drop_desc_p")
    _validate_local_musicgen_style_conditioners(cfg)
    (root / "t5-base").resolve(strict=True)
    mert = (root / "mert-v1-95m").resolve(strict=True)
    previous_cwd = Path.cwd()
    previous_offline = os.environ.get("HF_HUB_OFFLINE")
    previous_mert = os.environ.get("ARRIETTY_AUDIOCRAFT_MERT_DIR")
    try:
        os.chdir(root)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["ARRIETTY_AUDIOCRAFT_MERT_DIR"] = str(mert)
        lm = builders.get_lm_model(cfg)
    finally:
        os.chdir(previous_cwd)
        if previous_offline is None: os.environ.pop("HF_HUB_OFFLINE", None)
        else: os.environ["HF_HUB_OFFLINE"] = previous_offline
        if previous_mert is None: os.environ.pop("ARRIETTY_AUDIOCRAFT_MERT_DIR", None)
        else: os.environ["ARRIETTY_AUDIOCRAFT_MERT_DIR"] = previous_mert
    lm.load_state_dict(package["best_state"])
    lm.eval()
    lm.cfg = cfg
    lm.condition_provider.conditioners["self_wav"].match_len_on_eval = True
    lm.condition_provider.conditioners["self_wav"]._use_masking = False
    return MusicGen(str(root), compression_model, lm)


def _validate_local_musicgen_style_conditioners(cfg: Any) -> None:
    description = cfg.conditioners.description
    style = cfg.conditioners.self_wav
    if (description.model != "t5" or description.t5.name != "t5-base"
            or bool(description.t5.get("finetune", True))
            or bool(description.t5.get("normalize_text", False))):
        raise ConfigError("MusicGen-Style checkpoint has an unexpected text conditioner")
    if style.model != "style" or style.style.model_name != "mert":
        raise ConfigError("MusicGen-Style checkpoint has an unexpected style conditioner")


def inject_lora(config: RunConfig, lm: Any) -> Any:
    if music_ar.enabled(config):
        return music_ar.inject(lm, config)
    from peft import LoraConfig, inject_adapter_in_model
    for parameter in lm.parameters():
        parameter.requires_grad = False
    peft = LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                      bias=config.lora.bias, target_modules=config.lora.target_modules)
    inject_adapter_in_model(peft, lm)
    return peft


def move_condition_provider(lm: Any, device: Any) -> None:
    """Move AudioCraft conditioners, including deliberately unregistered encoders."""
    provider = lm.condition_provider
    # Conditioner-only offload must not move LM attention state. Refresh the
    # plain native list from buffers already moved with the LM itself.
    _sync_magnet_attention_masks(lm)
    provider.to(device)
    for conditioner in provider.conditioners.values():
        if hasattr(conditioner, "device"):
            conditioner.device = device
        # These pretrained encoders are intentionally kept outside nn.Module so
        # AudioCraft checkpoints omit them; a normal lm.to() therefore misses them.
        for name in ("t5", "wav2vec", "mert", "clap", "feat_extractor"):
            encoder = getattr(conditioner, name, None)
            if encoder is not None and hasattr(encoder, "to"):
                encoder.to(device)


def save_adapter(config: RunConfig, lm: Any, peft: Any, path: Path) -> None:
    if hasattr(lm, '_music_adapter'):
        music_ar.save(lm, path)
        return
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    path.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in get_peft_model_state_dict(lm).items()}
    save_file(state, path / "adapter_model.safetensors")
    payload = {"format": "arrietty-audiocraft-lora-v1", "backend": config.trainer.backend,
               "base_model": config.trainer.model_variant, "peft": json_ready(peft.to_dict())}
    (path / "adapter_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_adapter(config: RunConfig, lm: Any, path: Path) -> None:
    if music_ar.load(lm, config, path):
        return
    import torch
    from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    try:
        payload = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Invalid AudioCraft adapter metadata: {exc}") from exc
    if (not isinstance(payload, dict) or payload.get("format") != "arrietty-audiocraft-lora-v1"
            or not isinstance(payload.get("backend"), str)
            or not isinstance(payload.get("base_model"), str)
            or not isinstance(payload.get("peft"), dict)):
        raise ConfigError("Invalid AudioCraft adapter metadata")
    if payload["backend"] != config.trainer.backend or payload["base_model"] != config.trainer.model_variant:
        raise ConfigError("AudioCraft adapter backend/base model does not match the selected model")
    try:
        peft = LoraConfig(**payload["peft"])
    except (TypeError, ValueError, KeyError) as exc:
        raise ConfigError(f"Invalid AudioCraft adapter PEFT configuration: {exc}") from exc
    state = load_file(path / "adapter_model.safetensors")
    inject_adapter_in_model(peft, lm)
    # PEFT's exported keys omit the adapter name; comparing the exported state
    # avoids mismatching them against raw module state_dict() names.
    expected = get_peft_model_state_dict(lm)
    if state.keys() != expected.keys():
        raise ConfigError("AudioCraft adapter tensor keys do not match the selected model")
    for key, value in state.items():
        target = expected[key]
        if value.shape != target.shape or value.dtype != target.dtype or not torch.isfinite(value).all().item():
            raise ConfigError(f"AudioCraft adapter tensor is incompatible or non-finite: {key}")
    result = set_peft_model_state_dict(lm, state)
    if result is not None and (result.unexpected_keys or any("lora_" in key for key in result.missing_keys)):
        raise ConfigError("AudioCraft adapter could not be fully applied")
