"""Offline SongFormer inference and structural-head fine-tuning."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from arrietty.config_base import ConfigError
from arrietty.training.music_captioning_native import ADAPTER_IDENTITY, _waveform

_RATE = 24000
_DATASET_ID = 5
_LABELS = {"intro": 0, "verse": 1, "chorus": 2, "bridge": 3, "inst": 4,
           "outro": 5, "silence": 6, "pre-chorus": 26}
_HEADS = "songformer-heads.safetensors"
_HEAD_NAMES = ("function_head", "boundary_head")
_CONFORMER = "facebook/wav2vec2-conformer-rope-large-960h-ft"
_REQUIRED = ("config.json", "model.safetensors", "configuration_songformer.py",
             "modeling_songformer.py", "model.py", "model_config.py", "muq_config2.json",
             "msd_stats.json", "dataset/custom_types.py", "dataset/label2id.py",
             "musicfm/model/musicfm_25hz.py", "musicfm/modules/conv.py", "musicfm/modules/features.py",
             "musicfm/modules/random_quantizer.py", "postprocessing/functional.py", "postprocessing/helpers.py")


def songformer_checkpoint(config):
    root = Path(config.music_captioning.native_checkpoint or
                config.trainer.checkpoints_dir / config.trainer.model_variant)
    missing = [name for name in _REQUIRED if not (root / name).is_file()]
    if missing:
        raise ConfigError(f"Expected a complete local SongFormer snapshot at {root}: {', '.join(missing)}.")
    return root


def _load_model(root, device):
    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.constants import HF_HUB_OFFLINE
    from transformers import AutoModel

    # MusicFM's constructor has an unqualified from_pretrained call for this config.
    if not HF_HUB_OFFLINE:
        raise ConfigError("Set HF_HUB_OFFLINE=1 before launching SongFormer; its MusicFM constructor "
                          "loads a Wav2Vec2-Conformer config from the local Hugging Face cache.")
    cached = try_to_load_from_cache(_CONFORMER, "config.json")
    if not isinstance(cached, str) or not Path(cached).is_file():
        raise ConfigError(f"SongFormer requires {_CONFORMER}/config.json in the local Hugging Face cache.")

    # The released custom code uses absolute imports from its snapshot.
    root = Path(root).resolve()
    for name in ("configuration_songformer", "model_config", "model", "dataset", "musicfm", "postprocessing"):
        module = sys.modules.get(name)
        if module is None:
            continue
        locations = ([module.__file__] if getattr(module, "__file__", None) else
                     list(getattr(module, "__path__", ())))
        if locations and any(not Path(location).resolve().is_relative_to(root) for location in locations):
            raise ConfigError(f"Cannot load SongFormer: Python module {name!r} is already loaded from another location.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from safetensors.torch import load_file
    from transformers import AutoConfig
    from arrietty.transformers_compat import install_wav2vec2_conformer_compat

    install_wav2vec2_conformer_compat()
    previous = os.environ.get("SONGFORMER_LOCAL_DIR")
    os.environ["SONGFORMER_LOCAL_DIR"] = str(root)
    try:
        cfg = AutoConfig.from_pretrained(root, trust_remote_code=True, local_files_only=True)
        model = AutoModel.from_config(cfg, trust_remote_code=True)
        weights = load_file(str(root / "model.safetensors"), device="cpu")
        model.load_state_dict(weights, strict=False)
    finally:
        if previous is None:
            os.environ.pop("SONGFORMER_LOCAL_DIR", None)
        else:
            os.environ["SONGFORMER_LOCAL_DIR"] = previous
    return model.to(device)


def _padded_audio(samples, hop):
    # Leave enough encoder frames for the released stride-three structure head.
    # Upstream also fails to advance when a final chunk has at most 1024 samples.
    minimum = min(hop, _RATE // 4)
    tail = len(samples) % hop
    return np.pad(samples, (0, minimum - tail)) if 0 < tail < minimum else samples


def _embeddings(model, audio, start, end):
    """Match the released 30-second and full-context encoder feature order."""
    import torch

    device = next(model.parameters()).device
    samples = torch.as_tensor(audio, dtype=torch.float32, device=device)
    hop_end = min(start + int(model.config.hop_size * _RATE), len(samples))

    def features(chunk):
        muq = model.muq(chunk[None], output_hidden_states=True)["hidden_states"][10]
        musicfm = model.musicfm.get_predictions(chunk[None])[1][10]
        return musicfm, muq

    with torch.no_grad():
        long_musicfm, long_muq = features(samples[start:end])
        parts = [features(samples[pos:min(pos + 30 * _RATE, hop_end)])
                 for pos in range(start, hop_end, 30 * _RATE)
                 if min(pos + 30 * _RATE, hop_end) - pos > 1024]
        if not parts:
            raise ConfigError("SongFormer audio is too short to compute encoder features.")
        streams = [torch.cat([part[0] for part in parts], dim=1),
                   torch.cat([part[1] for part in parts], dim=1), long_musicfm, long_muq]
        lengths = [stream.shape[1] for stream in streams]
        if max(lengths) - min(lengths) > 4:
            raise ConfigError(f"SongFormer encoder feature lengths differ: {lengths}.")
        return torch.cat([stream[:, :min(lengths), :] for stream in streams], dim=-1)


def _target_sections(target, window=None):
    structure = target.get("structure")
    if isinstance(structure, dict):
        structure = [structure]
    if not isinstance(structure, list):
        raise ConfigError("SongFormer training requires structure_json with labeled time spans.")
    # Generated manifests wrap window-relative sections in their originating window.
    if window and structure and all(isinstance(item, dict) and "sections" in item for item in structure):
        def matches(item):
            try:
                return (math.isclose(float(item["start_sec"]), window.start / window.rate, abs_tol=1e-6)
                        and math.isclose(float(item["end_sec"]), window.end / window.rate, abs_tol=1e-6))
            except (KeyError, TypeError, ValueError):
                return False
        selected = [item for item in structure if matches(item)]
        if selected:
            structure = selected
    sections = []

    def add(item, offset=0.0):
        if not isinstance(item, dict):
            raise ConfigError("SongFormer structure entries must be objects.")
        if "sections" in item:
            nested = item["sections"]
            if not isinstance(nested, list):
                raise ConfigError("SongFormer sections must be a list.")
            try:
                nested_offset = float(item.get("start_sec", 0))
            except (TypeError, ValueError) as exc:
                raise ConfigError("Invalid SongFormer structure window start.") from exc
            if not math.isfinite(nested_offset) or nested_offset < 0:
                raise ConfigError("Invalid SongFormer structure window start.")
            for entry in nested:
                add(entry, offset + nested_offset)
            return
        if "label" not in item:
            return
        try:
            start = float(item.get("start_sec", item.get("start"))) + offset
            end = float(item.get("end_sec", item.get("end"))) + offset
            label = str(item["label"]).strip().lower()
        except (TypeError, ValueError) as exc:
            raise ConfigError("Invalid SongFormer section time or label.") from exc
        label = {"instrumental": "inst", "prechorus": "pre-chorus"}.get(label, label)
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ConfigError("SongFormer section times must be finite and increasing.")
        if label not in _LABELS:
            raise ConfigError(f"Unsupported SongFormer section label {label!r}; expected {', '.join(_LABELS)}.")
        sections.append((start, end, _LABELS[label]))

    for item in structure:
        add(item)
    if not sections:
        raise ConfigError("SongFormer training requires at least one labeled section.")
    return sections


def _adapter_root(path):
    path = Path(path)
    return path.parent if path.is_file() else path


def _load_adapter(model, config):
    from safetensors.torch import load_file

    root = _adapter_root(config.eval.adapter_path)
    try:
        identity = json.loads((root / ADAPTER_IDENTITY).read_text(encoding="utf-8"))
        if identity != {"backend": config.trainer.backend, "variant": config.trainer.model_variant}:
            raise ValueError("adapter model mismatch")
        weights = load_file(str(root / _HEADS), device="cpu")
        expected = {f"{name}.{key}" for name in _HEAD_NAMES
                    for key in getattr(model.songformer, name).state_dict()}
        if set(weights) != expected:
            raise ValueError("adapter head keys do not match the model")
        for name in _HEAD_NAMES:
            prefix = name + "."
            getattr(model.songformer, name).load_state_dict(
                {key[len(prefix):]: value for key, value in weights.items() if key.startswith(prefix)}, strict=True)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise ConfigError(f"Cannot load SongFormer adapter at {root}: {exc}") from exc


class SongFormerCaptioner:
    def __init__(self, config, *, training=False):
        from arrietty.training.music_captioning_native import caption_load_precision

        self.backend = config.trainer.backend
        self.variant = config.trainer.model_variant
        self.device = str(config.trainer.device)
        if caption_load_precision(config) in {"int8", "nf4_4bit"}:
            raise ConfigError("SongFormer does not support int8 or NF4 precision.")
        self.model = _load_model(songformer_checkpoint(config), self.device)
        self.model.requires_grad_(False)
        self.model.eval()
        self._use_head_lora = False
        if config.eval.adapter_path is not None:
            _load_adapter(self.model, config)
        if training:
            if self.device.startswith("cuda"):
                self._enable_head_lora(config.lora)
            else:
                for name in _HEAD_NAMES:
                    getattr(self.model.songformer, name).requires_grad_(True)

    def _enable_head_lora(self, lora):
        from peft import LoraConfig, get_peft_model
        from torch import nn

        core = self.model.songformer
        for name in _HEAD_NAMES:
            head = getattr(core, name)
            projections = [key for key, layer in head.named_modules() if key and isinstance(layer, nn.Linear)]
            if not projections:
                raise ConfigError(f"SongFormer {name} has no supported LoRA projections.")
            adapted = get_peft_model(head, LoraConfig(
                r=lora.rank, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                target_modules=projections, bias="none",
            ))
            setattr(core, name, adapted)
        self._use_head_lora = True

    def _audio(self, path, window):
        samples = _waveform(path, window, _RATE)
        if not len(samples) or not np.isfinite(samples).all():
            raise ConfigError(f"SongFormer audio is empty or non-finite: {path}.")
        hop = int(self.model.config.hop_size * _RATE)
        if hop <= 0 or self.model.config.win_size < self.model.config.hop_size:
            raise ConfigError("Invalid SongFormer context or hop size.")
        return _padded_audio(samples, hop)

    def annotate(self, path, window):
        import torch

        samples = self._audio(path, window)
        with torch.inference_mode():
            output = self.model(samples)
        duration = (window.end - window.start) / window.rate
        raw_sections, sections = [], []
        for item in output:
            start, end = float(item["start"]), float(item["end"])
            if not math.isfinite(start) or not math.isfinite(end):
                raise ConfigError("SongFormer produced non-finite section times.")
            label = str(item["label"])
            raw_sections.append({"start": start, "end": end, "label": label})
            start, end = max(0.0, start), min(duration, end)
            if end > start:
                sections.append({"start_sec": start, "end_sec": end, "label": label})
        if not sections:
            raise ConfigError("SongFormer did not produce any valid sections.")
        sections[-1]["end_sec"] = duration
        return {"sections": sections, "raw_sections": raw_sections}

    def loss(self, path, window, target):
        import torch
        from torch.nn import functional as F

        sections = _target_sections(target, window)
        samples = self._audio(path, window)
        core = self.model.songformer
        hop = int(self.model.config.hop_size * _RATE)
        size = int(self.model.config.win_size * _RATE)
        frame_rate = float(self.model.config.frame_rates)
        total_loss, total_frames = None, 0
        duration = (window.end - window.start) / window.rate
        for start in range(0, len(samples), hop):
            end = min(start + size, len(samples))
            embeddings = _embeddings(self.model, samples, start, end)
            conv = core.down_sample_conv.depthwise_conv
            frames = ((embeddings.shape[1] + 2 * conv.padding[0]
                       - conv.dilation[0] * (conv.kernel_size[0] - 1) - 1) // conv.stride[0] + 1)
            if frames <= 0:
                raise ConfigError("SongFormer audio is too short for its structural head.")
            batch = {"input_embeddings": embeddings,
                     "dataset_ids": torch.tensor([_DATASET_ID], device=embeddings.device),
                     "masks": torch.zeros((1, frames), dtype=torch.bool, device=embeddings.device)}
            logits = core.forward_func(batch)
            functions = logits["function_logits"][0].float()
            boundaries = logits["boundary_logits"][0].float()
            if len(functions) != frames or len(boundaries) != frames:
                raise ConfigError("SongFormer structural head returned inconsistent frame counts.")
            origin = window.start / window.rate + start / _RATE
            times = origin + torch.arange(frames, device=embeddings.device, dtype=torch.float64) / frame_rate
            labels = torch.full((frames,), -100, dtype=torch.long, device=embeddings.device)
            true_boundaries = torch.zeros(frames, device=embeddings.device)
            for section_start, section_end, label in sections:
                inside = (times >= section_start) & (times < section_end) & (labels == -100)
                labels[inside] = label
                boundary = round((section_start - origin) * frame_rate)
                if 0 <= boundary < frames:
                    true_boundaries[boundary] = 1
            valid = ((labels != -100) & (times < window.start / window.rate + duration)
                     & (times < origin + self.model.config.hop_size))
            count = int(valid.sum().item())
            if count:
                function_loss = F.cross_entropy(functions[valid], labels[valid], reduction="sum")
                boundary_loss = F.binary_cross_entropy_with_logits(
                    boundaries[valid], true_boundaries[valid], reduction="sum")
                value = 0.8 * function_loss + 0.2 * boundary_loss
                total_loss = value if total_loss is None else total_loss + value
                total_frames += count
        if not total_frames:
            raise ConfigError("SongFormer structure_json has no labeled frames in this audio window.")
        return total_loss / total_frames

    def save_adapter(self, destination):
        from safetensors.torch import save_file

        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        core = self.model.songformer
        if self._use_head_lora:
            for name in _HEAD_NAMES:
                head = getattr(core, name).eval()
                setattr(core, name, head.merge_and_unload(safe_merge=True))
            self._use_head_lora = False
        weights = {f"{name}.{key}": value.detach().cpu().contiguous()
                   for name in _HEAD_NAMES
                   for key, value in getattr(core, name).state_dict().items()}
        save_file(weights, str(destination / _HEADS))
