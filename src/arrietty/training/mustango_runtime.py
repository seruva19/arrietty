from __future__ import annotations

import json
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.mustango import missing_mustango_checkpoints, shared_asset_paths


def prepare_mustango_source(config: RunConfig) -> tuple[Path, Path]:
    vendor = config.trainer.vendor_repo
    checkpoints = config.trainer.checkpoints_dir
    if vendor is None or not (vendor / "models.py").is_file() or not (vendor / "diffusers" / "src" / "diffusers").is_dir():
        raise ConfigError("Mustango source is missing; fetch the pinned mustango-source asset")
    if checkpoints is None:
        raise ConfigError("Mustango requires trainer.checkpoints_dir")
    model_dir = checkpoints / config.trainer.model_variant
    missing = missing_mustango_checkpoints(checkpoints, config.trainer.model_variant)
    if missing:
        raise ConfigError("Mustango checkpoint is incomplete: " + ", ".join(missing))
    return vendor.resolve(), model_dir.resolve()


@contextmanager
def mustango_import_context(vendor: Path) -> Iterator[None]:
    import huggingface_hub
    import huggingface_hub.constants as hub_constants
    import librosa.filters
    import librosa.util
    import transformers
    import transformers.utils as transformer_utils

    original = list(sys.path)
    previous_use_jax = os.environ.get("USE_JAX")
    previous_use_flax = os.environ.get("USE_FLAX")
    os.environ["USE_JAX"] = "0"
    os.environ["USE_FLAX"] = "0"
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None and hasattr(jax_mod, "random") and not hasattr(jax_mod.random, "KeyArray"):
        jax_mod.random.KeyArray = getattr(jax_mod, "Array", Any)
    original_hf_hub_download = huggingface_hub.hf_hub_download
    original_pad_center = librosa.util.pad_center
    original_mel = librosa.filters.mel
    missing_hub_exports: list[str] = []
    missing_transformer_exports: list[str] = []
    had_cache_home = hasattr(hub_constants, "hf_cache_home")
    previous_cache_home = getattr(hub_constants, "hf_cache_home", None)
    if not had_cache_home:
        hub_constants.hf_cache_home = str(hub_constants.HF_HOME)
    if not hasattr(huggingface_hub, "HfFolder"):
        class HfFolder:
            @staticmethod
            def get_token() -> str | None:
                return huggingface_hub.get_token()
        huggingface_hub.HfFolder = HfFolder
        missing_hub_exports.append("HfFolder")
    def legacy_hf_hub_download(*args: Any, use_auth_token: Any = None, **kwargs: Any) -> Any:
        if use_auth_token is not None and "token" not in kwargs:
            kwargs["token"] = use_auth_token
        return original_hf_hub_download(*args, **kwargs)
    huggingface_hub.hf_hub_download = legacy_hf_hub_download
    if not hasattr(huggingface_hub, "cached_download"):
        huggingface_hub.cached_download = legacy_hf_hub_download
        missing_hub_exports.append("cached_download")
    for name, value in (("FLAX_WEIGHTS_NAME", "flax_model.msgpack"), ("ONNX_WEIGHTS_NAME", "model.onnx")):
        if not hasattr(transformer_utils, name):
            setattr(transformer_utils, name, value)
            missing_transformer_exports.append(name)
    transformer_proxy = types.ModuleType("transformers")
    transformer_proxy.__dict__.update(transformers.__dict__)
    transformer_proxy.CLIPFeatureExtractor = transformers.CLIPImageProcessor
    def legacy_transformer_export(name: str) -> Any:
        try:
            return getattr(transformers, name)
        except AttributeError:
            if name.endswith("FeatureExtractor"):
                return getattr(transformers, name.removesuffix("FeatureExtractor") + "ImageProcessor")
            raise
    transformer_proxy.__getattr__ = legacy_transformer_export
    sys.modules["transformers"] = transformer_proxy
    def legacy_pad_center(data: Any, size: int, *args: Any, **kwargs: Any) -> Any:
        return original_pad_center(data, size=size, *args, **kwargs)
    librosa.util.pad_center = legacy_pad_center
    def legacy_mel(sr: int, n_fft: int, n_mels: int = 128, fmin: float = 0.0,
                   fmax: float | None = None, **kwargs: Any) -> Any:
        return original_mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax, **kwargs)
    librosa.filters.mel = legacy_mel
    sys.path[:0] = [str(vendor / "diffusers" / "src"), str(vendor)]
    try:
        yield
    finally:
        sys.path[:] = original
        if previous_use_jax is None:
            os.environ.pop("USE_JAX", None)
        else:
            os.environ["USE_JAX"] = previous_use_jax
        if previous_use_flax is None:
            os.environ.pop("USE_FLAX", None)
        else:
            os.environ["USE_FLAX"] = previous_use_flax
        sys.modules["transformers"] = transformers
        huggingface_hub.hf_hub_download = original_hf_hub_download
        librosa.util.pad_center = original_pad_center
        librosa.filters.mel = original_mel
        if had_cache_home:
            hub_constants.hf_cache_home = previous_cache_home
        else:
            delattr(hub_constants, "hf_cache_home")
        for name in missing_hub_exports:
            delattr(huggingface_hub, name)
        for name in missing_transformer_exports:
            delattr(transformer_utils, name)


def load_mustango_bundle(config: RunConfig, *, adapter: Path | None = None) -> tuple[Any, Any, Any, Any]:
    import torch

    device = _require_cuda_device(config)
    vendor, model_dir = prepare_mustango_source(config)
    with torch.cuda.device(device), mustango_import_context(vendor):
        from audioldm.audio.stft import TacotronSTFT
        from audioldm.variational_autoencoder import AutoencoderKL
        from diffusers import DDPMScheduler
        from models import MusicAudioDiffusion

        main = _json(model_dir / "configs" / "main_config.json")
        flan, _deberta = shared_asset_paths(config.trainer.checkpoints_dir)
        if main.get("text_encoder_name") != "google/flan-t5-large":
            raise ConfigError(f"Unsupported Mustango text encoder: {main.get('text_encoder_name')}")
        main["text_encoder_name"] = str(flan.resolve())
        vae = AutoencoderKL(**_json(model_dir / "configs" / "vae_config.json"))
        stft = TacotronSTFT(**_json(model_dir / "configs" / "stft_config.json"))
        original_scheduler_loader = DDPMScheduler.from_pretrained
        DDPMScheduler.from_pretrained = classmethod(lambda cls, *_args, **_kwargs: _mustango_scheduler(cls))
        try:
            model = MusicAudioDiffusion(
                main["text_encoder_name"], main["scheduler_name"],
                unet_model_config_path=str(model_dir / "configs" / "music_diffusion_model_config.json"),
            )
        finally:
            DDPMScheduler.from_pretrained = original_scheduler_loader
        scheduler = _mustango_scheduler(DDPMScheduler)
    _bind_control_device(model, device)
    vae.load_state_dict(torch.load(model_dir / "vae" / "pytorch_model_vae.bin", map_location="cpu", weights_only=True))
    stft.load_state_dict(torch.load(model_dir / "stft" / "pytorch_model_stft.bin", map_location="cpu", weights_only=True))
    model.load_state_dict(torch.load(model_dir / "ldm" / "pytorch_model_ldm.bin", map_location="cpu", weights_only=True))
    if adapter is not None:
        _load_adapter(model.unet, adapter)
    return model, vae, stft, scheduler


def load_control_predictor(config: RunConfig) -> Any:
    from dataclasses import dataclass, is_dataclass

    _require_cuda_device(config)
    vendor, model_dir = prepare_mustango_source(config)
    with mustango_import_context(vendor):
        from mustango import MusicFeaturePredictor
        from modelling_deberta_v2 import DebertaV2ForTokenClassificationRegression
        import modelling_deberta_v2
        from transformers import AutoTokenizer, T5ForConditionalGeneration
    output_class = modelling_deberta_v2.TokenClassifierRegressionOutput
    if not is_dataclass(output_class):
        modelling_deberta_v2.TokenClassifierRegressionOutput = dataclass(output_class)
    cache_dir = None if config.trainer.checkpoints_dir is None else str(config.trainer.checkpoints_dir / "hf_cache")
    assert config.trainer.checkpoints_dir is not None
    flan, deberta = shared_asset_paths(config.trainer.checkpoints_dir)
    replacements = {"google/flan-t5-large": str(flan.resolve()), "microsoft/deberta-v3-large": str(deberta.resolve())}
    classes = (AutoTokenizer, T5ForConditionalGeneration, DebertaV2ForTokenClassificationRegression)
    originals = [(cls, "from_pretrained" in cls.__dict__, cls.__dict__.get("from_pretrained"), cls.from_pretrained)
                 for cls in classes]
    try:
        for cls, _owned, _descriptor, original in originals:
            def local_loader(_cls: Any, name: str, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
                kwargs["local_files_only"] = True
                return _original(replacements.get(name, name), *args, **kwargs)
            cls.from_pretrained = classmethod(local_loader)
        return MusicFeaturePredictor(str(model_dir), device=config.trainer.device, cache_dir=cache_dir, local_files_only=True)
    finally:
        for cls, owned, descriptor, _original in originals:
            if owned:
                cls.from_pretrained = descriptor
            else:
                delattr(cls, "from_pretrained")


def _require_cuda_device(config: RunConfig) -> Any:
    import torch

    try:
        device = torch.device(config.trainer.device)
    except (RuntimeError, ValueError) as exc:
        raise ConfigError(f"Invalid Mustango CUDA device: {config.trainer.device}") from exc
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ConfigError(
            "Mustango requires an available CUDA device because the pinned vendor control encoders allocate CUDA tensors"
        )
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ConfigError(f"Mustango CUDA device {device} is outside the visible logical device set")
    return device


def _bind_control_device(model: Any, device: Any) -> None:
    """Keep the vendor's bare `.cuda()` allocations on the requested logical GPU."""
    import torch

    for name in ("encode_beats", "encode_chords", "encode_beats_classifier_free", "encode_chords_classifier_free"):
        original = getattr(model, name)

        def on_device(*args: Any, _original: Any = original, **kwargs: Any) -> Any:
            with torch.cuda.device(device):
                return _original(*args, **kwargs)

        setattr(model, name, on_device)


def _load_adapter(unet: Any, adapter: Path) -> None:
    from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    payload = _json(adapter / "adapter_config.json")
    inject_adapter_in_model(LoraConfig(**payload["peft"]), unet)
    set_peft_model_state_dict(unet, load_file(adapter / "adapter_model.safetensors"))


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _mustango_scheduler(scheduler_class: Any) -> Any:
    return scheduler_class(
        num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
        beta_schedule="scaled_linear", prediction_type="epsilon", clip_sample=False,
    )
