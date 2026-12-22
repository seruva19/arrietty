"""Runtime bridge for the released AudioCraft-format VidMuse checkpoint."""

from __future__ import annotations

import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig
from arrietty.training.lora_utils import json_ready
from arrietty.assets.vidmuse import variant_dir

RELEASE_STATE = (852, 1_967_993_088)
DECODER_LORA_PATTERN = (
    r"^transformer\.layers\.\d+\."
    r"(?:(?:self_attn|cross_attention)\.out_proj|linear[12])$"
)
LST_LORA_PATTERN = (
    r"|^(?:local|global)_temporal_transformer\.layers\.\d+\."
    r"(?:0\.fn\.(?:to_qkv|to_out\.0)|1\.fn\.net\.(?:0|3))$"
    r"|^multi_head_cross_attention\.(?:query|key|value|final_linear)$"
    r"|^visual_feature_proj$"
)


@contextmanager
def _audiocraft_context(root: Path) -> Iterator[None]:
    value = str(root.resolve())
    sys.path.insert(0, value)
    try:
        yield
    finally:
        if value in sys.path:
            sys.path.remove(value)


def safe_checkpoint_package(path: Path) -> dict[str, Any]:
    """Load only tensors and primitive metadata from an immutable upstream package."""
    import torch

    try:
        package = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except TypeError:
        package = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(package, dict) or "best_state" not in package or "xp.cfg" not in package:
        raise ConfigError(f"Invalid exported AudioCraft checkpoint: {path}")
    return package


def safe_compression_pointer(path: Path) -> str:
    """Read the tiny AudioCraft compression export without enabling pickle globals."""
    import torch

    try:
        package = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except TypeError:
        package = torch.load(str(path), map_location="cpu", weights_only=True)
    expected = {"pretrained": "facebook/encodec_32khz", "exported": True, "version": "1.2.0"}
    if not isinstance(package, dict) or package != expected:
        raise ConfigError(f"Invalid VidMuse compression pointer: {path}")
    return package["pretrained"]


def checkpoint_tensor_count(package: dict[str, Any]) -> tuple[int, int]:
    state = package.get("best_state")
    if not isinstance(state, dict):
        raise ConfigError("VidMuse checkpoint best_state must be a tensor mapping")
    tensors = [value for value in state.values() if hasattr(value, "numel")]
    return len(tensors), sum(int(value.numel()) for value in tensors)


def _load_upstream_lm_module(source: Path, clip_dir: Path) -> Any:
    """Load the two reviewed VidMuse modules into AudioCraft's package namespace."""
    from transformers import AutoProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection

    module_dir = source / "audiocraft" / "models"
    for name in ("transformer_module", "lm"):
        qualified = f"audiocraft.models.{name if name == 'transformer_module' else 'vidmuse_lm'}"
        spec = importlib.util.spec_from_file_location(qualified, module_dir / f"{name}.py")
        if spec is None or spec.loader is None:
            raise ConfigError(f"Cannot import reviewed VidMuse source: {module_dir / f'{name}.py'}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
        if name == "transformer_module":
            sys.modules["audiocraft.models.transformer_module"] = module
            continue
        lm_module = module

    class LocalClip:
        @classmethod
        def from_pretrained(cls, _name: str) -> Any:
            config = CLIPVisionConfig.from_pretrained(str(clip_dir), local_files_only=True)
            return CLIPVisionModelWithProjection(config)

    class LocalProcessor:
        @classmethod
        def from_pretrained(cls, _name: str) -> Any:
            return AutoProcessor.from_pretrained(str(clip_dir), local_files_only=True)

    lm_module.CLIPVisionModelWithProjection = LocalClip
    lm_module.AutoProcessor = LocalProcessor
    return lm_module


def load_vidmuse(config: RunConfig, adapter: Path | None = None) -> Any:
    from omegaconf import OmegaConf

    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    source = config.trainer.vendor_repo
    base = config.vidmuse.audiocraft_vendor
    if source is None or not (source / "audiocraft" / "models" / "lm.py").is_file():
        raise ConfigError("VidMuse reviewed source subset is missing")
    if base is None or not (base / "audiocraft" / "__init__.py").is_file():
        raise ConfigError("VidMuse requires the bundled AudioCraft runtime source")
    package = safe_checkpoint_package(root / "state_dict.bin")
    count = checkpoint_tensor_count(package)
    if count != RELEASE_STATE:
        raise ConfigError(f"VidMuse checkpoint has {count} (tensors, values); pinned release has {RELEASE_STATE}")

    with _audiocraft_context(base):
        from audiocraft.models import builders
        from audiocraft.models.encodec import HFEncodecCompressionModel
        lm_module = _load_upstream_lm_module(source, root / "clip-vit-base-patch32")

        class LoadableVidMuseLM(lm_module.LMModel):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, visual_encoder="clip", if_add_gobal=True, **kwargs)

        builders.LMModel = LoadableVidMuseLM
        cfg = OmegaConf.create(package["xp.cfg"])
        cfg.device = "cpu"
        cfg.dtype = "float32"
        lm = builders.get_lm_model(cfg)
        try:
            missing, unexpected = lm.load_state_dict(package["best_state"], strict=False, assign=True)
        except TypeError:
            missing, unexpected = lm.load_state_dict(package["best_state"], strict=False)
        if missing or unexpected:
            raise ConfigError(f"VidMuse checkpoint mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")

        if safe_compression_pointer(root / "compression_state_dict.bin") != "facebook/encodec_32khz":
            raise ConfigError("VidMuse compression pointer is not facebook/encodec_32khz")
        from transformers import EncodecModel
        compression = HFEncodecCompressionModel(
            EncodecModel.from_pretrained(str(root / "encodec_32khz"), local_files_only=True)
        ).eval()
    lm.cfg = cfg
    lm.eval()
    bundle = VidMuseBundle(lm=lm, compression_model=compression)
    if adapter is not None:
        load_adapter(bundle.lm, adapter)
    return bundle


class VidMuseBundle:
    def __init__(self, *, lm: Any, compression_model: Any) -> None:
        self.lm, self.compression_model = lm, compression_model
        self.sample_rate = int(compression_model.sample_rate)
        self.audio_channels = int(compression_model.channels)
        self.frame_rate = float(compression_model.frame_rate)

    def to(self, device: Any, *, dtype: Any | None = None) -> "VidMuseBundle":
        kwargs = {"dtype": dtype} if dtype is not None else {}
        # Keep EnCodec in fp32. Training precomputation intentionally happens
        # outside the LM autocast region, and its Conv1d kernels require the
        # waveform and bias dtypes to agree. Keeping the codec in fp32 preserves
        # compatibility with fp32 audio during precomputation.
        self.lm.to(device, **kwargs)
        self.compression_model.to(device)
        visual = getattr(self.lm, "visual_encoder_model", None)
        if visual is not None:
            visual.to(device, **kwargs)
        return self


def inject_lora(config: RunConfig, lm: Any) -> Any:
    from peft import LoraConfig, inject_adapter_in_model

    for parameter in lm.parameters():
        parameter.requires_grad = False
    targets = DECODER_LORA_PATTERN + (LST_LORA_PATTERN if config.vidmuse.adaptation_scope == "decoder_lstm" else "")
    peft = LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                      bias=config.lora.bias, target_modules=targets)
    inject_adapter_in_model(peft, lm)
    return peft


def save_adapter(config: RunConfig, lm: Any, peft: Any, path: Path) -> None:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in get_peft_model_state_dict(lm).items()}
    save_file(state, path / "adapter_model.safetensors")
    payload = {"format": "arrietty-vidmuse-lora-v1", "base_model": "HKUSTAudio/VidMuse",
               "scope": config.vidmuse.adaptation_scope, "peft": json_ready(peft.to_dict())}
    (path / "adapter_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_adapter(lm: Any, path: Path) -> None:
    from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    payload = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    inject_adapter_in_model(LoraConfig(**payload["peft"]), lm)
    set_peft_model_state_dict(lm, load_file(path / "adapter_model.safetensors"))
