"""Native EzAudio S3 diffusion LoRA against explicitly pinned, local assets.

Upstream architecture: haidog-yaqub/EzAudio at 86f18268117dde73bb274401c610e639e4a8fae1.
No upstream loader is used for weights: its unrestricted ``torch.load`` is unsafe.
"""

from __future__ import annotations

from arrietty.training import encoder_cache, music_flow
from arrietty.training.music_guidance import Guidance

import csv
import hashlib
import importlib.machinery
import json
import math
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config_base import ConfigError
from arrietty.configs.ezaudio import ASSET_NAMES, LATENT_CHANNELS, LATENT_FRAMES_PER_SECOND, SAMPLE_RATE
from arrietty.assets.ezaudio import bundled_source_dir, verify_ezaudio_assets, verify_source_dir

SOURCE_COMMIT = "86f18268117dde73bb274401c610e639e4a8fae1"
TARGETS = ("to_q", "to_k", "to_v", "proj")
RELEASE_ASSETS = {
    "s3_l": {"model_checkpoint": (2387669060, "eef9eb97ac411574c44ce3f34ce6ca034f65111923f3fdb4f75dc835db43d563"),
             "model_config": (1143, "9d7f72d893a154154af95057daac6ec219b69314637438e9c33613c8c2561596")},
    "s3_xl": {"model_checkpoint": (3499437603, "97f0e5a2a000166dd4696d005b899321ab80ce9cda8bd912708cbc6761ea95a7"),
              "model_config": (1141, "e19494cca3d114e9b7e11de6dbfa6e47654ac3a5bc2391a400da67d00b09962a")},
}
SHARED_ASSETS = {"vae_checkpoint": (183037614, "3cb13e2699fa922ce6a2b3b4f53c270ec64156e0cc3f3e3645e10cdf98b740dc"),
                 "vae_config": (3590, "732d5ff3dcb89db146cc535ca8e3e96ac7287e0dde2e3e23879f5dace60c8db7")}
TEXT_REVISIONS = {"s3_l": "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a",
                  "s3_xl": "7d6315df2c2fb742f0f5b556879d730926ca9001"}
TEXT_RELEASE_FILES = {
    "s3_l": {"model.safetensors": (3132668804, "a9dd06ce490f139af36e9eb77dd3758b4fd07a08a73d5a1abe5ff2591e2d388e")},
    "s3_xl": {"model-00001-of-00002.safetensors": (9449619912, "99196ddfbe886e8ef860f52de979df64890edfc792c3d94ce0502991f347dd18"),
              "model-00002-of-00002.safetensors": (1949477672, "c0c677ddeb21009b6efd97146f37fc3a0396707fb5e63ade7aff64884dce9806")},
}
TEXT_TOKENIZER = (791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86")


class _VerifiedSourceLoader(importlib.machinery.SourceFileLoader):
    """Compile verified source directly, without consulting adjacent bytecode."""

    def get_code(self, fullname: str):
        source_path = self.get_filename(fullname)
        source = self.get_data(source_path)
        return self.source_to_code(source, source_path)


def _digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return path.stat().st_size, digest.hexdigest()


def _assets(config: Any) -> dict[str, Any]:
    section = config.ezaudio
    source = Path(section.source_dir) if section.source_dir else bundled_source_dir()
    manifest_path = Path(section.asset_manifest) if section.asset_manifest else None
    try:
        source = bundled_source_dir() if section.source_dir is None else verify_source_dir(source)
    except RuntimeError as exc:
        raise ConfigError("ezaudio.source_dir must contain the exact verified EzAudio source") from exc
    if not manifest_path or not manifest_path.is_file():
        raise ConfigError("ezaudio.asset_manifest must point to a local JSON digest manifest")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ConfigError("Invalid EzAudio asset manifest JSON") from exc
    variant = config.trainer.model_variant
    if config.trainer.auto_download_checkpoints:
        published = verify_ezaudio_assets(Path(section.model_checkpoint).parents[2], variant)
        if any(Path(getattr(section, key)) != path for key, path in published.items()
               if key not in {"asset_manifest"} and hasattr(section, key)):
            raise ConfigError("EzAudio configured asset paths do not match the verified published snapshot")
    model_name, yaml_name, t5_name = ASSET_NAMES[variant]
    expected = {"model_checkpoint": model_name, "vae_checkpoint": "1m.pt",
                "model_config": yaml_name, "vae_config": "config.json"}
    manifest_names = {
        "model_checkpoint": f"ckpts/s3/{model_name}", "model_config": f"ckpts/{yaml_name}",
        "vae_checkpoint": "ckpts/vae/1m.pt", "vae_config": "ckpts/vae/config.json",
    }
    verified: dict[str, Any] = {"source": source, "manifest": manifest}
    for key, filename in expected.items():
        path = Path(getattr(section, key)) if getattr(section, key) else None
        if path is None or path.name != filename or not path.is_file():
            raise ConfigError(f"Missing EzAudio {key}: expected local {filename}")
        spec = manifest.get("files", {}).get(manifest_names[key], {})
        size, sha = _digest(path)
        expected_size, expected_sha = {**RELEASE_ASSETS[variant], **SHARED_ASSETS}[key]
        if (not isinstance(spec.get("bytes"), int) or spec["bytes"] != size or spec.get("sha256") != sha
                or (size, sha) != (expected_size, expected_sha)):
            raise ConfigError(f"EzAudio {key} byte length or SHA-256 mismatch")
        verified[key] = path
    t5 = Path(section.text_encoder_snapshot) if section.text_encoder_snapshot else None
    revision = manifest.get("text_revision")
    text_name = "flan-t5-large" if variant == "s3_l" else "flan-t5-xl"
    if (t5 is None or not t5.is_dir() or t5.name != t5_name or
            revision != TEXT_REVISIONS[variant] or
            not (t5 / "config.json").is_file() or not (t5 / "tokenizer_config.json").is_file()):
        raise ConfigError("EzAudio requires a local, pinned FLAN-T5 snapshot with tokenizer")
    # The published provenance binds this local snapshot to the immutable revision.
    text_prefix = f"{text_name}/"
    declared_files = {
        name.removeprefix(text_prefix): spec
        for name, spec in manifest.get("files", {}).items()
        if name.startswith(text_prefix)
    }
    if not isinstance(declared_files, dict):
        raise ConfigError("EzAudio manifest must list SHA-256 and size for every FLAN-T5 file")
    actual_files = {path.relative_to(t5).as_posix(): path for path in t5.rglob("*")
                    if path.is_file() and ".cache" not in path.relative_to(t5).parts}
    if set(actual_files) != set(declared_files) or not actual_files:
        raise ConfigError("FLAN-T5 snapshot and manifest file lists differ")
    expected_text = {**TEXT_RELEASE_FILES[variant], "spiece.model": TEXT_TOKENIZER}
    if not set(expected_text) <= set(actual_files):
        raise ConfigError("FLAN-T5 snapshot lacks release safetensors or tokenizer")
    for name, path in actual_files.items():
        spec = declared_files[name]
        size, sha = _digest(path)
        if (not isinstance(spec, dict) or spec.get("bytes") != size or spec.get("sha256") != sha
                or (name in expected_text and (size, sha) != expected_text[name])):
            raise ConfigError(f"FLAN-T5 snapshot file SHA-256 mismatch: {name}")
    verified["text"] = t5
    return verified


@contextmanager
def _upstream(source: Path):
    """Isolate generic upstream ``models``/``modules`` imports from other backends."""
    root = str(source / "src")
    collisions = ("models", "modules", "utils", "dataset")
    existing = {key: value for key, value in sys.modules.items()
                if key.split(".", 1)[0] in collisions}
    for key in existing:
        del sys.modules[key]
    source_dirs = [source / "src"]
    source_dirs.extend(path for path in (source / "src").rglob("*") if path.is_dir())
    saved_importers = {str(path): sys.path_importer_cache.get(str(path)) for path in source_dirs}
    missing_importers = {str(path) for path in source_dirs if str(path) not in sys.path_importer_cache}
    for path in source_dirs:
        sys.path_importer_cache[str(path)] = importlib.machinery.FileFinder(
            str(path), (_VerifiedSourceLoader, importlib.machinery.SOURCE_SUFFIXES),
        )
    sys.path.insert(0, root)
    try:
        yield
    finally:
        sys.path.remove(root)
        for key in tuple(sys.modules):
            if key.split(".", 1)[0] in collisions:
                del sys.modules[key]
        sys.modules.update(existing)
        for path in source_dirs:
            key = str(path)
            if key in missing_importers:
                sys.path_importer_cache.pop(key, None)
            else:
                sys.path_importer_cache[key] = saved_importers[key]


def _read_model_params(asset: dict[str, Any], variant: str) -> dict[str, Any]:
    import yaml

    with asset["model_config"].open(encoding="utf-8") as stream:
        params = yaml.safe_load(stream)
    if not isinstance(params, dict):
        raise ConfigError("EzAudio model YAML must be a mapping")
    # The immutable HF release YAML names these two 32-rank conditioning
    # parameters ada_lora_*, while the matching pinned source names them
    # ada_sola_*. The author's checked-in YAML uses the latter spellings.
    model_fields = params.get("model")
    if isinstance(model_fields, dict):
        for old, new in (("ada_lora_rank", "ada_sola_rank"),
                         ("ada_lora_alpha", "ada_sola_alpha")):
            if old in model_fields:
                if new in model_fields or model_fields[old] != 32:
                    raise ConfigError(f"EzAudio release YAML has incompatible {old}")
                model_fields[new] = model_fields.pop(old)
    expected_dim = 1024 if variant == "s3_l" else 1152
    expected_depth = 24 if variant == "s3_l" else 28
    model, ae, diff, text = (params.get(k, {}) for k in ("model", "autoencoder", "diff", "text_encoder"))
    if (model.get("embed_dim") != expected_dim or model.get("depth") != expected_depth or
            model.get("out_chans") != LATENT_CHANNELS or model.get("in_chans") != 257 or
            model.get("mae") is not True or model.get("context_dim") != (1024 if variant == "s3_l" else 2048) or
            ae.get("name") != "stable_vae" or ae.get("dim") != LATENT_CHANNELS or
            ae.get("sr") != SAMPLE_RATE or ae.get("latent_sr") != LATENT_FRAMES_PER_SECOND or
            ae.get("q_first") is not True or diff.get("num_train_timesteps") != 1000 or
            diff.get("prediction_type") != "v_prediction" or text.get("max_length") != 100):
        raise ConfigError("EzAudio S3 YAML architecture/objective contract mismatch")
    return params


def _safe_state(path: Path, key: str) -> dict[str, Any]:
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ConfigError(f"EzAudio {path.name} is not a restricted-loadable state dictionary") from exc
    state = payload.get(key) if isinstance(payload, dict) else None
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ConfigError(f"EzAudio {path.name} lacks tensor state dictionary {key!r}")
    return state


def _load_components(config: Any, asset: dict[str, Any]):
    import torch
    from diffusers import DDIMScheduler
    from transformers import T5EncoderModel, T5Tokenizer

    params = _read_model_params(asset, config.trainer.model_variant)
    device = torch.device(config.trainer.device)
    with _upstream(asset["source"]):
        from models.conditioners import MaskDiT
        from modules.stable_vae.models.autoencoders import create_autoencoder_from_config

        unet = MaskDiT(**{**params["model"], "use_checkpoint": False})
        unet.load_state_dict(_safe_state(asset["model_checkpoint"], "model"), strict=True)
        vae = create_autoencoder_from_config(json.loads(asset["vae_config"].read_text(encoding="utf-8")))
        full = _safe_state(asset["vae_checkpoint"], "state_dict")
        state = {key[len("autoencoder."):]: value for key, value in full.items()
                 if key.startswith("autoencoder.")}
        if not state:
            raise ConfigError("EzAudio VAE has no autoencoder.-prefixed tensors")
        vae.load_state_dict(state, strict=True)
    tokenizer = T5Tokenizer.from_pretrained(str(asset["text"]), local_files_only=True)
    text_encoder = T5EncoderModel.from_pretrained(str(asset["text"]), local_files_only=True)
    vae.eval().requires_grad_(False).to(device)
    text_encoder.eval().requires_grad_(False).to(device)
    unet.to(device)
    return unet, vae, tokenizer, text_encoder, DDIMScheduler(**params["diff"]), params, device


def masked_velocity_loss(pred: Any, target: Any, mask: Any) -> Any:
    """Upstream's channel-and-time masked sum, not a channel-averaged MSE."""
    import torch.nn.functional as F

    squared = F.mse_loss(pred.float(), target.float(), reduction="none")
    return ((squared * mask.float()).sum(dim=(1, 2)) / mask.sum(dim=(1, 2))).mean()


def _caption(tokenizer: Any, encoder: Any, captions: list[str], device: Any, length: int):
    import torch

    tokens = tokenizer(captions, max_length=length, padding="max_length", truncation=True,
                       return_tensors="pt")
    mask = tokens.attention_mask.to(device).bool()
    with torch.no_grad():
        embedding = encoder(input_ids=tokens.input_ids.to(device), attention_mask=mask).last_hidden_state
    return embedding, mask


def _adapter_metadata(config: Any, asset: dict[str, Any], modules: list[str]) -> dict[str, Any]:
    return {"format": "arrietty-ezaudio-s3-lora-v1", "variant": config.trainer.model_variant,
            "source_commit": SOURCE_COMMIT, "assets": asset["manifest"]["files"],
            "text_encoder_revision": asset["manifest"]["text_revision"],
            "targets": modules, "rank": config.lora.rank, "alpha": config.lora.alpha}


def _verify_adapter_metadata(saved: dict[str, Any], config: Any, asset: dict[str, Any], modules: list[str]) -> None:
    if saved != _adapter_metadata(config, asset, modules):
        raise ConfigError("EzAudio adapter base-asset, variant or LoRA metadata mismatch")


def _target_names(unet: Any, config: Any) -> list[str]:
    import torch.nn as nn

    selected = tuple(config.lora.target_modules)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(TARGETS):
        raise ConfigError(f"EzAudio LoRA target_modules must be a unique nonempty subset of {','.join(TARGETS)}")
    names = [name for name, module in unet.named_modules()
             if isinstance(module, nn.Linear) and any(name.endswith("." + target) for target in selected)]
    if not names or not all(any(name.endswith("." + target) for name in names) for target in selected):
        raise ConfigError("EzAudio S3 LoRA projection names mismatch; no adapter was attached")
    return names


def _inject_lora(unet: Any, config: Any):
    names = _target_names(unet, config)
    if music_flow.native_requested(config):
        return unet, music_flow.inject_native(config, unet, names)
    from peft import LoraConfig, get_peft_model

    unet.requires_grad_(False)
    model = get_peft_model(unet, LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha,
                                            lora_dropout=config.lora.dropout, bias="none",
                                            target_modules=names))
    return model, names


def _training_controls(config: Any) -> None:
    trainer = config.trainer
    if trainer.optimizer_type not in {"adamw", "muon", "came"} or trainer.scheduler_type != "cosine":
        raise ConfigError("EzAudio supports AdamW, Muon and CAME with a cosine warmup scheduler")
    if trainer.precision not in {"fp32", "bf16", "fp16"}:
        raise ConfigError("EzAudio precision must be fp32, bf16 or fp16")
    if trainer.precision == "fp16" and not str(trainer.device).startswith("cuda"):
        raise ConfigError("EzAudio fp16 requires CUDA")
    if trainer.warmup_steps < 0 or trainer.max_grad_norm <= 0:
        raise ConfigError("EzAudio warmup_steps must be nonnegative and max_grad_norm positive")
    unsupported = {"resume_from": None,
                   "phase_offload_mode": "none", "offload_encoder": False}
    for field, expected in unsupported.items():
        if getattr(trainer, field, expected) != expected:
            raise ConfigError(f"EzAudio does not support trainer.{field}")
    if trainer.sample_every_n_epochs not in {0, 1}:
        raise ConfigError("EzAudio supports only final post-train sample cadence 0 or 1")
    if trainer.save_every not in {0, 1}:
        raise ConfigError("EzAudio supports trainer.save_every 0 or 1; periodic adapters are unsupported")
    if not trainer.gradient_checkpointing:
        raise ConfigError("EzAudio source YAML enables gradient checkpointing; trainer.gradient_checkpointing must be true")
    if trainer.num_workers != 0:
        raise ConfigError("EzAudio stochastic audio augmentation requires trainer.num_workers=0")


def _cosine_multiplier(step: int, *, warmup: int, total: int) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return (1 + math.cos(math.pi * progress)) / 2


def _rows(config: Any) -> list[tuple[Path, str]]:
    section = config.ezaudio
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {section.audio_column, section.caption_column, section.split_column,
                    section.audio_length_column}
        if not required <= set(reader.fieldnames or ()):
            raise ConfigError(f"EzAudio CSV missing columns: {sorted(required - set(reader.fieldnames or ())) }")
        rows = [((manifest.parent / row[section.audio_column]).resolve(), row[section.caption_column])
                for row in reader if row[section.split_column] == "train" and
                float(row[section.audio_length_column]) > 0]
    if not rows or any(not path.is_file() for path, _ in rows):
        raise ConfigError("EzAudio train split must contain existing audio files")
    return rows


def _audio(path: Path, *, rng: random.Random):
    import torch
    import torchaudio

    waveform, sr = torchaudio.load(str(path))
    if sr != SAMPLE_RATE:
        raise ConfigError(f"EzAudio requires 24 kHz input: {path}")
    if waveform.shape[0] == 6:
        waveform = waveform[:2].mean(dim=0, keepdim=True)
    elif waveform.shape[0] == 2:
        waveform = waveform.mean(dim=0, keepdim=True) if rng.choice((True, False)) else waveform[rng.randrange(2)].unsqueeze(0)
    elif waveform.shape[0] != 1:
        raise ConfigError(f"EzAudio accepts mono, stereo or six-channel audio: {path}")
    length = SAMPLE_RATE * 10
    offset = rng.randrange(waveform.shape[-1] - length + 1) if waveform.shape[-1] > length else 0
    clip = torch.zeros((1, length), dtype=waveform.dtype)
    take = min(length, waveform.shape[-1] - offset)
    clip[:, :take] = waveform[:, offset:offset + take]
    return clip / (clip.abs().max() + 1e-9)


def _inpaint_reference(section: Any, vae: Any, params: dict[str, Any], device: Any, frames: int):
    """Encode the exact-length 24 kHz mono reference and align the edit mask to VAE frames."""
    import torch
    import torchaudio

    path = Path(section.init_audio)
    if not path.is_file() or path.suffix.lower() != ".wav":
        raise ConfigError("EzAudio init_audio must be an existing WAV file")
    wave, sr = torchaudio.load(str(path))
    samples = round(section.seconds * SAMPLE_RATE)
    if sr != SAMPLE_RATE or wave.shape != (1, samples):
        raise ConfigError("EzAudio inpainting requires mono 24 kHz WAV exactly seconds long")
    start, end = round(section.edit_start * SAMPLE_RATE), round(section.edit_end * SAMPLE_RATE)
    frame_start, frame_end = round(section.edit_start * LATENT_FRAMES_PER_SECOND), round(section.edit_end * LATENT_FRAMES_PER_SECOND)
    if not (0 <= start < end <= samples and 0 <= frame_start < frame_end <= frames):
        raise ConfigError("EzAudio edit range must cover at least one sample and VAE latent frame")
    with torch.no_grad():
        z = vae.bottleneck.encode(vae.encoder(wave.to(device)))
        z = (z + params["autoencoder"]["shift"]) * params["autoencoder"]["scale"]
    if z.shape != (1, LATENT_CHANNELS, frames):
        raise ConfigError("EzAudio initial audio VAE length does not match requested seconds")
    mask = torch.zeros_like(z, dtype=torch.bool)
    mask[:, :, frame_start:frame_end] = True
    return wave, z, mask, start, end


def train_ezaudio_lora(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset

    _training_controls(config)
    asset = _assets(config)
    pairs = music_flow.pairs_for(config)
    rows = pairs or _rows(config)
    unet, vae, tokenizer, encoder, scheduler, params, device = _load_components(config, asset)
    blocks = (*unet.model.in_blocks, unet.model.mid_block, *unet.model.out_blocks)
    unet, names = _inject_lora(unet, config)
    native = names if isinstance(names, music_flow.NativeAdapter) else None
    flow = music_flow.FlowTraining(config, unet, config.ezaudio)
    with optimize_loaded_model(unet, config, device=device, log_event=log_event, blocks=blocks):
        rng = random.Random(config.ezaudio.seed)

        class Clips(Dataset):
            def __len__(self):
                return len(rows)

            def __getitem__(self, index):
                if pairs:
                    p = rows[index]
                    return (_audio(p.chosen_audio, rng=rng), _audio(p.rejected_audio, rng=rng), p.prompt, p.weight)
                path, caption = rows[index]
                return _audio(path, rng=rng), caption

        def latents(wave):
            z = vae.bottleneck.encode(vae.encoder(wave.to(device)))
            z = ((z + params["autoencoder"]["shift"]) * params["autoencoder"]["scale"])
            z = z[:, :, :500]
            if z.shape[-1] != 500 or z.shape[1] != LATENT_CHANNELS:
                raise ConfigError("EzAudio VAE latent shape must be [batch,128,500]")
            return z

        cache = None
        if encoder_cache.enabled(config):
            inputs = [((p.chosen_audio, p.rejected_audio), p.prompt) for p in rows] if pairs else [
                ((path,), caption) for path, caption in rows
            ]

            def encode(row, *, crop_index, seed):
                paths, caption = row
                wave = torch.stack([_audio(path, rng=random.Random(seed)) for path in paths])
                text, mask = _caption(tokenizer, encoder, [caption, ""], device, params["text_encoder"]["max_length"])
                with torch.random.fork_rng(devices=encoder_cache.rng_devices(device)):
                    torch.manual_seed(seed)
                    return latents(wave), text, mask

            def release():
                vae.cpu()
                encoder.cpu()

            cache = encoder_cache.EncoderCache(config, inputs, encode, release, log_event, device=device,
                                               section=config.ezaudio, rate=SAMPLE_RATE, duration=10, dynamic=True)
        loader = DataLoader(range(len(rows)) if cache else Clips(), batch_size=config.trainer.batch_size, shuffle=True,
                            num_workers=0)
        optimizer = music_flow.optimizer(unet, config)
        total = min(config.ezaudio.max_steps,
                    config.trainer.epochs * math.ceil(len(loader) / max(1, config.trainer.gradient_accumulation)))
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: _cosine_multiplier(step, warmup=config.trainer.warmup_steps, total=total))
        use_amp = config.trainer.precision != "fp32"
        amp_dtype = torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=config.trainer.precision == "fp16")
        accumulation = max(1, config.trainer.gradient_accumulation)
        optimizer.zero_grad(set_to_none=True)
        global_step = 0
        unet.train()
        for epoch in range(config.trainer.epochs):
            for index, batch in enumerate(loader):
                weights = None
                if cache:
                    selected = [cache.get(int(i), epoch, index) for i in batch]
                    if pairs:
                        weights = [rows[int(i)].weight for i in batch]
                    z = torch.cat([item[0][j:j+1] for j in range(2 if pairs else 1) for item in selected])
                    choices = [int(not pairs and rng.random() < params["text_encoder"]["cfg"]) for _ in selected]
                    text, text_mask = (
                        torch.stack([item[k][choice] for item, choice in zip(selected, choices, strict=True)] *
                                    (2 if pairs else 1)) for k in (1, 2)
                    )
                else:
                    if pairs:
                        chosen, rejected, captions, weights = batch
                        wave, captions = torch.cat((chosen, rejected)), captions * 2
                    else:
                        wave, captions = batch
                    with torch.no_grad():
                        z = latents(wave)
                        conditioned = captions if pairs else ["" if rng.random() < params["text_encoder"]["cfg"] else c for c in captions]
                        text, text_mask = _caption(tokenizer, encoder, conditioned, device,
                                                   params["text_encoder"]["max_length"])
                with torch.no_grad():
                    t, noise = flow.draw(z, bins=1000)
                    noisy = scheduler.add_noise(z, noise, t)
                    target = scheduler.get_velocity(z, noise, t)
                # MaskDiT masks gt in-place; pass a clone to preserve the velocity target.
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    loss = flow.loss(
                        lambda: unet(noisy, t, text, context_mask=text_mask, cls_token=None, gt=z.clone()),
                        target, t / 1000, weights=weights, loss_fn=masked_velocity_loss,
                    )
                group_size = min(accumulation, len(loader) - (index // accumulation) * accumulation)
                scaler.scale(loss / group_size).backward()
                if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                    from arrietty.training.peft_native import optimizer_step

                    if not optimizer_step(optimizer, lr_scheduler, scaler, (p for p in unet.parameters() if p.requires_grad),
                                          config.trainer.max_grad_norm):
                        continue
                    global_step += 1
                    update_metrics(global_step, total, {**flow.step(), "loss": float(loss.detach()),
                                                        "learning_rate": lr_scheduler.get_last_lr()[0]})
                    if global_step >= config.ezaudio.max_steps:
                        break
            if global_step >= config.ezaudio.max_steps:
                break
        if global_step == 0:
            raise ConfigError("EzAudio completed no optimizer steps; no adapter was written")
        if cache:
            cache.finish()
        destination = run_dir / "final_adapter"
        destination.mkdir(parents=True, exist_ok=True)
        flow.finalize()
        if native:
            native.save(unet, destination)
            names = list(native.metadata["target_modules"])
        else:
            unet.save_pretrained(destination, safe_serialization=True)
        (destination / "ezaudio.json").write_text(json.dumps(_adapter_metadata(config, asset, names), indent=2),
                                                    encoding="utf-8")
        log_event("info", "training", "EzAudio LoRA adapter saved", {"steps": global_step, "path": str(destination)})


def generate_ezaudio(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch

    if config.eval.candidate_count != 1 or config.eval.seeds_per_prompt != 1:
        raise ConfigError("EzAudio generation supports one candidate and one seed per invocation")
    if config.eval.evaluate_saved_checkpoints or config.eval.checkpoint_step is not None:
        raise ConfigError("EzAudio generation supports final adapter only, not checkpoint sweeps")
    asset = _assets(config)
    directory = Path(config.eval.adapter_path) if config.eval.adapter_path else None
    if directory is not None and not (directory / "ezaudio.json").is_file():
        raise ConfigError("EzAudio adapter inference requires final_adapter/ezaudio.json")
    unet, vae, tokenizer, encoder, scheduler, params, device = _load_components(config, asset)
    blocks = (*unet.model.in_blocks, unet.model.mid_block, *unet.model.out_blocks)
    if directory is not None:
        metadata = json.loads((directory / "ezaudio.json").read_text(encoding="utf-8"))
        names = _target_names(unet, config)
        _verify_adapter_metadata(metadata, config, asset, names)
        if not music_flow.load_native(unet, directory, "ezaudio", config.trainer.model_variant):
            from peft import PeftModel

            unet = PeftModel.from_pretrained(unet, directory, is_trainable=False, local_files_only=True)
    unet.eval().requires_grad_(False)
    seconds, steps = config.ezaudio.seconds, config.ezaudio.steps
    if not 0 < seconds <= 10 or steps <= 0:
        raise ConfigError("EzAudio generation requires seconds in (0,10] and positive steps")
    frames = round(seconds * LATENT_FRAMES_PER_SECOND)
    if frames < 1:
        raise ConfigError("EzAudio generation requires at least one latent frame")
    prompt, null = _caption(tokenizer, encoder, [config.ezaudio.prompt, ""], device, 100)
    mask = null
    generator = torch.Generator(device=device).manual_seed(config.ezaudio.seed)
    scheduler.set_timesteps(steps, device=device)
    latents = torch.randn((1, LATENT_CHANNELS, frames), generator=generator, device=device)
    reference = None
    if config.ezaudio.init_audio is not None:
        reference = _inpaint_reference(config.ezaudio, vae, params, device, frames)
    guidance = Guidance(config.ezaudio)
    base = unet.get_base_model() if hasattr(unet, "get_base_model") else unet
    with optimize_loaded_model(
        unet, config, device=device, log_event=log_event, blocks=blocks, mode="generate",
    ), music_flow.stack(base, config), torch.no_grad():
        for t in scheduler.timesteps:
            inputs = torch.cat([scheduler.scale_model_input(latents, t)] * 2)
            # MaskDiT mutates gt in-place. Keep the clean VAE reference for the
            # final splice; each CFG branch receives a fresh conditioning copy.
            known = torch.cat([reference[1]] * 2).clone() if reference else None
            edit_mask = torch.cat([reference[2]] * 2) if reference else None
            result, _ = unet(inputs, t, prompt, context_mask=mask, cls_token=None,
                             gt=known, mae_mask_infer=edit_mask)
            positive, negative = result.chunk(2)
            guided = guidance.mix(positive, negative, config.ezaudio.guidance_scale)
            latents = scheduler.step(guided, t, latents, eta=1.0, generator=generator).prev_sample
        if reference:
            latents = torch.where(reference[2], latents, reference[1])
        decoded = latents / params["autoencoder"]["scale"] - params["autoencoder"]["shift"]
        wave = vae.decoder(decoded).float().cpu()
        if reference:
            original, _, _, start, end = reference
            original = original.unsqueeze(0)
            if wave.shape[-1] < original.shape[-1]:
                raise ConfigError("EzAudio VAE decoded fewer samples than the initial audio")
            wave = wave[:, :, :original.shape[-1]]
            wave[:, :, :start] = original[:, :, :start]
            wave[:, :, end:] = original[:, :, end:]
    output = config.eval.audio_output or run_dir / "ezaudio.wav"
    output = Path(output)
    if not output.suffix:
        output = output / "ezaudio.wav"
    from arrietty.training.runtime_io import save_audio_tensor

    save_audio_tensor(output, wave[0], SAMPLE_RATE)
    log_event("info", "generation", "EzAudio WAV saved", {"path": str(output)})
    update_metrics(1, 1, {"output": str(output)})
