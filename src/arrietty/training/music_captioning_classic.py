"""Offline execution and PEFT training for the specialized music captioners."""
from __future__ import annotations

import json
from pathlib import Path

from arrietty.config_base import ConfigError
from arrietty.music_captioning import AudioWindow, decode_annotation
from arrietty.training.music_captioning_native import ADAPTER_IDENTITY, _waveform, caption_load_precision

_REQUIRED_ASSETS = {
    "sonicverse": ("config.json", "adapter_config.json", "adapter_model.safetensors",
                   "non_lora_trainables.bin", "tasks.json", "mistral/config.json", "mert/config.json"),
    "futga": ("salomnn_7b.bin", "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt",
              "whisper/config.json", "vicuna/config.json"),
    "blap": ("config.json", "checkpoint.ckpt", "flan-t5-xl/config.json", "bert-base-uncased/config.json"),
    "lp_music_caps": ("bart-base/config.json",),
}
_ADAPTER = "arrietty"


def classic_checkpoint(config):
    backend, variant = config.trainer.backend, config.trainer.model_variant
    root = config.music_captioning.native_checkpoint or config.trainer.checkpoints_dir / variant
    missing = [file for file in _REQUIRED_ASSETS[backend] if not (root / file).is_file()]
    if backend == "lp_music_caps" and not any(
        (root / file).is_file() for file in ("model.safetensors", "transfer.pth")
    ):
        missing.append("model.safetensors or transfer.pth")
    if missing:
        raise ConfigError(f"Expected local {variant} assets at {root}: {', '.join(missing)}.")
    return root


def _chunks(window, limit):
    frames = round(window.rate * limit)
    for start in range(window.start, window.end, frames):
        yield AudioWindow(start, min(start + frames, window.end), window.rate)


def _load_options(config):
    import torch
    from transformers import BitsAndBytesConfig

    precision = caption_load_precision(config)
    device = str(config.trainer.device)
    dtype = torch.float32 if device == "cpu" else torch.float16 if precision == "fp16" else torch.bfloat16
    load = {"torch_dtype": dtype, "device_map": {"": device}, "local_files_only": True}
    if precision in {"int8", "nf4_4bit"}:
        if not device.startswith("cuda"):
            raise ConfigError("Native int8 and NF4 captioning require a CUDA device.")
        load["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=precision == "int8", load_in_4bit=precision == "nf4_4bit",
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        )
    return load


def _load_adapter(model, config, *, training):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    model.requires_grad_(False)
    adapter = config.eval.adapter_path
    if not training and adapter is None:
        return model
    has_release_adapter = isinstance(model, PeftModel)
    if training:
        if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
            prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        targets = {
            "sonicverse": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "futga": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "blap": ["q", "k", "v", "o"],
            "lp_music_caps": ["q_proj", "k_proj", "v_proj", "out_proj"],
        }[config.trainer.backend]
        lora = LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                          target_modules=targets, bias="none")
        if has_release_adapter:
            model.add_adapter(_ADAPTER, lora)
        else:
            model = get_peft_model(model, lora, adapter_name=_ADAPTER)
    else:
        adapter = Path(adapter)
        if adapter.is_file():
            adapter = adapter.parent
        if adapter.name == _ADAPTER:
            adapter = adapter.parent
        try:
            identity = json.loads((adapter / ADAPTER_IDENTITY).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"Cannot read native caption adapter metadata at {adapter}.") from exc
        if identity != {"backend": config.trainer.backend, "variant": config.trainer.model_variant}:
            raise ConfigError("Native music captioning adapter model mismatch.")
        if has_release_adapter:
            model.load_adapter(adapter / _ADAPTER, _ADAPTER, local_files_only=True)
        else:
            model = PeftModel.from_pretrained(model, adapter / _ADAPTER, adapter_name=_ADAPTER,
                                              local_files_only=True)
    if has_release_adapter:
        # Both sets of deltas contribute to the forward pass. Only the new adapter is optimized.
        model.base_model.set_adapter(["default", _ADAPTER])
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(training and f".{_ADAPTER}." in name)
    return model


class ClassicCaptioner:
    def __init__(self, config, *, training=False):
        from arrietty.training.music_captioning_classic_models import ClassicModel, LOADERS

        self.backend = config.trainer.backend
        self.variant = config.trainer.model_variant
        root = classic_checkpoint(config)
        load = _load_options(config)
        self.frontend: ClassicModel = LOADERS[self.backend](root, load, config)
        self.model = _load_adapter(self.frontend.model, config, training=training)
        # Keep the pretrained audio frontend fixed, including its dropout and normalization state.
        self.model.train(training)

    def _windows(self, window):
        return _chunks(window, 10) if self.backend == "sonicverse" else (window,)

    def annotate(self, path, window):
        import torch

        with torch.inference_mode():
            if self.backend != "sonicverse":
                return self.frontend.caption(self.model, path, window)
            sections = []
            for part in self._windows(window):
                raw = self.frontend.caption(self.model, path, part)
                sections.append({"start_sec": (part.start - window.start) / part.rate,
                                 "end_sec": (part.end - window.start) / part.rate,
                                 **decode_annotation(raw, self.variant)})
            caption = " ".join(dict.fromkeys(section["caption"] for section in sections if section.get("caption")))
            result = {"caption": caption, "sections": sections}
            for field in ("key", "vocals", "instruments", "mood", "genre", "bpm"):
                values = [section[field] for section in sections if section.get(field)]
                if values:
                    result[field] = values[0]
            return result

    def loss(self, path, window, target):
        import torch

        answer = target.get("caption") or target["lyrics"]
        if self.backend == "sonicverse":
            answer = json.dumps(target, ensure_ascii=False)
        if self.backend == "futga" and target.get("structure"):
            answer = f"{answer}\nFunctional segments: {json.dumps(target['structure'], ensure_ascii=False)}"
        return torch.stack([self.frontend.loss(self.model, path, part, answer)
                            for part in self._windows(window)]).mean()

    def save_adapter(self, destination):
        self.model.save_pretrained(destination, safe_serialization=True, selected_adapters=[_ADAPTER])


def _audio_tensor(path, window, rate, device, *, length=None):
    import torch
    from torch.nn import functional as F

    samples = torch.from_numpy(_waveform(path, window, rate)).unsqueeze(0)
    if length is not None:
        samples = F.pad(samples[..., :length], (0, max(0, length - samples.shape[-1])))
    return samples.to(device=device, dtype=torch.float32)
