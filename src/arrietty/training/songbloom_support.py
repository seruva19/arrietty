from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torchaudio
from omegaconf import DictConfig, OmegaConf
from peft import LoraConfig as PeftLoraConfig
from peft import get_peft_model, load_peft_weights, set_peft_model_state_dict
from torch.utils.data import Dataset

from arrietty.training import music_ar
from arrietty.checkpoints import expected_variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.data.contracts import MusicTrainingExample
from arrietty.vendors.songbloom.g2p.lyric_common import LABELS, key2processor, symbols
from arrietty.vendors.songbloom.models.musicgen.conditioners import ConditioningAttributes, WavCondition
from arrietty.vendors.songbloom.models.songbloom.songbloom_pl import SongBloom_PL
from arrietty.training.songbloom_resume import ResumeState, load_resume_state
from arrietty.training.songbloom_tensors import pad_sketch as pad_sketch


def load_songbloom_config(config_file: Path, *, parent_dir: Path) -> DictConfig:
    resolvers = {
        "eval": lambda x: eval(x),
        "concat": lambda *x: [xxx for xx in x for xxx in xx],
        "get_fname": lambda x: Path(x).stem,
        "load_yaml": lambda x: OmegaConf.load(x),
        "dynamic_path": lambda x: x.replace("???", str(parent_dir).replace("\\", "/")),
    }
    for name, resolver in resolvers.items():
        try:
            OmegaConf.register_new_resolver(name, resolver, replace=True)
        except TypeError:
            if not OmegaConf.has_resolver(name):
                OmegaConf.register_new_resolver(name, resolver)
    return OmegaConf.load(config_file)


def default_songbloom_target_modules() -> list[str]:
    return [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "to_q",
        "to_kv",
        "to_qkv",
        "to_out",
    ]


def precision_dtype(precision: str) -> torch.dtype | None:
    normalized = precision.lower()
    if normalized in {"bf16", "bfloat16", "bf16-mixed"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "16-mixed"}:
        return torch.float16
    return None


def read_lyrics(
    example: MusicTrainingExample,
    *,
    caption_fallback: bool = True,
    metadata_fallback: bool = True,
) -> str:
    if example.lyrics_path and example.lyrics_path.is_file():
        text = example.lyrics_path.read_text(encoding="utf-8").strip()
        if text:
            return text
    if caption_fallback and example.caption:
        return example.caption
    if metadata_fallback:
        parts = [tag for tag in example.tags if tag]
        if example.title:
            parts.append(example.title)
        if example.artist:
            parts.append(example.artist)
        return " ".join(parts).strip()
    return ""


class SongBloomAudioDataset(Dataset[dict[str, Any]]):
    def __init__(self, examples: list[MusicTrainingExample], config: RunConfig, sample_rate: int) -> None:
        self.examples = examples
        self.config = config
        self.sample_rate = sample_rate
        self.max_samples = int(config.dataset.max_duration * sample_rate)
        self.prompt_samples = int(config.songbloom.prompt_seconds * sample_rate)
        self.random_crop = config.songbloom.random_crop

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        waveform, sample_rate = torchaudio.load(str(example.audio_path))
        waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sample_rate, self.sample_rate)
        if self.max_samples > 0 and waveform.shape[-1] > self.max_samples:
            start = random.randint(0, waveform.shape[-1] - self.max_samples) if self.random_crop else 0
            waveform = waveform[..., start : start + self.max_samples]
        prompt = waveform[..., : min(self.prompt_samples, waveform.shape[-1])]
        return {
            "example_id": example.example_id,
            "waveform": waveform,
            "prompt": prompt,
            "lyrics": read_lyrics(
                example,
                caption_fallback=self.config.songbloom.caption_fallback,
                metadata_fallback=self.config.songbloom.metadata_fallback,
            ),
        }


def collate_songbloom(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "example_ids": [item["example_id"] for item in items],
        "waveforms": [item["waveform"] for item in items],
        "prompts": [item["prompt"] for item in items],
        "lyrics": [item["lyrics"] for item in items],
    }


def pad_waveforms(waveforms: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(int(waveform.shape[-1]) for waveform in waveforms)
    padded = []
    lengths = []
    for waveform in waveforms:
        lengths.append(int(waveform.shape[-1]))
        padded.append(F.pad(waveform, (0, max_len - waveform.shape[-1])))
    return torch.stack(padded, dim=0), torch.tensor(lengths, dtype=torch.long)


def prepare_projection(latent_dim: int, *, vocab_size: int, seed: int, device: torch.device) -> torch.Tensor:
    num_bits = int(math.log2(vocab_size))
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    projection = torch.randn((latent_dim, num_bits), generator=generator, device=device, dtype=torch.float32)
    return F.normalize(projection, dim=0)


def build_latent_hash_sketch(
    latents: torch.Tensor,
    *,
    vocab_size: int,
    seed: int,
    lengths: torch.Tensor,
) -> list[torch.Tensor]:
    projection = prepare_projection(latents.shape[1], vocab_size=vocab_size, seed=seed, device=latents.device)
    sequence = latents.transpose(1, 2).float()
    bits = (F.normalize(sequence, dim=-1) @ projection > 0).long()
    weights = (2 ** torch.arange(bits.shape[-1], device=latents.device)).long()
    token_ids = (bits * weights).sum(dim=-1)
    return [token_ids[index, : int(lengths[index])].contiguous() for index in range(token_ids.shape[0])]


def process_lyric(text: str, lyric_processor_key: str | None) -> str:
    processor = key2processor.get(lyric_processor_key) if lyric_processor_key else None
    if processor is None or not text.strip():
        return text.strip()
    if lyric_processor_key == "pinyin":
        return processor(text)
    processed = []
    for token in text.split(" "):
        normalized = token.strip()
        if not normalized:
            continue
        if normalized in symbols or normalized in LABELS:
            processed.append(normalized)
            continue
        processed.append(processor(normalized))
    return " ".join(processed)


def build_condition_tensors(
    model: SongBloom_PL,
    *,
    prompts: list[torch.Tensor],
    lyrics: list[str],
    lyric_processor_key: str | None,
    sample_rate: int,
    device: torch.device,
) -> dict[str, Any]:
    attributes: list[ConditioningAttributes] = []
    for prompt, lyric in zip(prompts, lyrics):
        attr = ConditioningAttributes()
        attr.text["lyrics"] = process_lyric(lyric, lyric_processor_key)
        prompt = prompt.to(device=device)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        attr.wav["prompt_wav"] = WavCondition(
            prompt.unsqueeze(0),
            torch.tensor([prompt.shape[-1]], device=device).long(),
            sample_rate=[sample_rate],
            path=[None],
        )
        attributes.append(attr)
    tokenized = model.model.condition_provider.tokenize(attributes)
    return model.model.condition_provider(tokenized)


def pad_latents(latent_slices: list[torch.Tensor], lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = int(lengths.max().item())
    channels = latent_slices[0].shape[0]
    padded = torch.zeros((len(latent_slices), channels, max_len), device=latent_slices[0].device, dtype=latent_slices[0].dtype)
    for index, latent in enumerate(latent_slices):
        padded[index, :, : latent.shape[-1]] = latent
    return padded, lengths


def save_training_state(
    path: Path,
    *,
    epoch: int,
    global_step: int,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    metrics: dict[str, Any],
) -> None:
    payload = {
        "epoch": epoch,
        "global_step": global_step,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "metrics": metrics,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def save_adapter_checkpoint(
    run_dir: Path,
    *,
    model: SongBloom_PL,
    epoch: int,
    global_step: int,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    metrics: dict[str, Any],
) -> Path:
    checkpoint_dir = run_dir / "checkpoints" / f"epoch-{epoch:04d}-step-{global_step:06d}"
    adapter_dir = checkpoint_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    music_ar.save(model.model, adapter_dir)
    save_training_state(
        checkpoint_dir / "training_state.pt",
        epoch=epoch,
        global_step=global_step,
        optimizer=optimizer,
        scheduler=scheduler,
        metrics=metrics,
    )
    (checkpoint_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return checkpoint_dir


@dataclass(slots=True)
class SongBloomBootstrap:
    cfg: DictConfig
    model: SongBloom_PL
    lyric_processor_key: str | None
    sample_rate: int
    resume_state: "ResumeState | None" = None


def bootstrap_songbloom_model(config: RunConfig) -> SongBloomBootstrap:
    resume_state: ResumeState | None = None
    resume_adapter_dir: Path | None = None
    if config.trainer.resume_from:
        resume_adapter_dir, resume_state = load_resume_state(config.trainer.resume_from)

    artifact_dir = expected_variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant, backend="songbloom")
    cfg_path = artifact_dir / f"{config.trainer.model_variant}.yaml"
    if not cfg_path.is_file():
        raise ConfigError(f"SongBloom config file not found: {cfg_path}")
    cfg = load_songbloom_config(cfg_path, parent_dir=artifact_dir)
    cfg.max_dur = min(float(cfg.max_dur), config.dataset.max_duration)
    if "train_dataset" in cfg:
        cfg.train_dataset.prompt_len = float(config.songbloom.prompt_seconds)
        if config.songbloom.lyric_processor != "checkpoint_default":
            cfg.train_dataset.lyric_processor = config.songbloom.lyric_processor
    if "model" in cfg:
        cfg.model.cfg_dropout = float(config.songbloom.cfg_dropout)
        cfg.model.h_dropout = float(config.songbloom.h_dropout)
        cfg.model.timestep_sampler = str(config.songbloom.timestep_sampler)
        cfg.model.attribute_dropout = {
            "text": {"lyrics": float(config.songbloom.lyrics_dropout)},
            "wav": {"prompt_wav": float(config.songbloom.prompt_wav_dropout)},
        }

    model = SongBloom_PL(cfg)
    state_dict = torch.load(
        artifact_dir / f"{config.trainer.model_variant}.pt",
        map_location="cpu",
        weights_only=True,
    )
    incompatible = model.load_state_dict(state_dict, strict=False)
    # Missing keys mean the model is incomplete -> a real error. Unexpected keys are benign:
    # the published checkpoint bundles VAE weights (vae.*) that SongBloom_PL loads separately
    # via StableVAE(**cfg.vae) in __init__, so they have no home here. The vendor loader also
    # uses strict=False and tolerates them.
    if incompatible.missing_keys:
        raise ConfigError(
            f"SongBloom checkpoint did not load cleanly (missing={len(incompatible.missing_keys)} keys, "
            f"e.g. {incompatible.missing_keys[:3]})."
        )
    if incompatible.unexpected_keys:
        print(
            f"[songbloom] Ignoring {len(incompatible.unexpected_keys)} unexpected checkpoint keys "
            f"(bundled weights loaded separately, e.g. {incompatible.unexpected_keys[0]}).",
            flush=True,
        )

    target_modules = config.lora.target_modules or default_songbloom_target_modules()
    generating = getattr(config, "run_mode", "train") == "generate"
    if generating and (music_ar.native_file(config.eval.adapter_path) or config.eval.adapter_path is None):
        music_ar.load(model.model, config, config.eval.adapter_path)
    elif not generating and music_ar.enabled(config):
        music_ar.inject(model.model, config, target_modules)
        if resume_adapter_dir is not None:
            music_ar.resume(model.model, resume_adapter_dir)
    else:
        lora_config = PeftLoraConfig(
            r=config.lora.rank,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=target_modules,
            bias=config.lora.bias,
        )
        model.model = get_peft_model(model.model, lora_config)

        # Load saved adapter weights AFTER PEFT wrapping so the LoRA layer slots exist.
        if resume_adapter_dir is not None:
            adapter_weights = load_peft_weights(str(resume_adapter_dir), device="cpu")
            set_peft_model_state_dict(model.model, adapter_weights)

    if config.trainer.gradient_checkpointing:
        if hasattr(model.model, "ar_transformer") and hasattr(model.model.ar_transformer, "gradient_checkpointing_enable"):
            # PEFT freezes the tensors entering the base transformer. Reentrant
            # checkpointing therefore drops the LoRA graph; non-reentrant mode
            # records parameter gradients even when inputs are frozen.
            model.model.ar_transformer.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if hasattr(model.model, "nar_dit") and hasattr(model.model.nar_dit, "gradient_checkpointing_enable"):
            model.model.nar_dit.gradient_checkpointing_enable()
    else:
        if hasattr(model.model, "ar_transformer") and hasattr(model.model.ar_transformer, "gradient_checkpointing"):
            model.model.ar_transformer.gradient_checkpointing = False
        if hasattr(model.model, "nar_dit") and hasattr(model.model.nar_dit, "gradient_checkpointing"):
            model.model.nar_dit.gradient_checkpointing = False
    return SongBloomBootstrap(
        cfg=cfg,
        model=model,
        lyric_processor_key=cfg.train_dataset.get("lyric_processor", None),
        sample_rate=int(cfg.get("sr", 48000)),
        resume_state=resume_state,
    )
