"""Gated native LoRA on the released PhraseLDM architecture.

Only local, user-supplied assets are accepted: the separately hosted weights do
not currently publish licensing terms sufficient for automatic provisioning.
The pinned source revision is Sonata165/PhraseLDM_code @ 6f4696ae3ee1 (Apache-2.0),
whose ``models/`` files must match SOURCE_SHA256 exactly. ``vae_inference.py`` is
pinned to the upstream file with a compatibility import adjustment for
``S2SVAE`` / ``S2SVAE2`` names.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]
TARGETS = ("to_q", "to_k", "to_v", "to_out.0")
SOURCE_SHA256: dict[str, str | tuple[str, ...]] = {
    "ldm_inference.py": "9af4a9a9d16af0999c752d8119e17857575de20bfefcb0a318d515385fbc960f",
    "diffusion_prior.py": "c641a61861a8c6e1f7a07f3a2414040fab418e480a01cfa1f69a427cf18eeb51",
    "vae_inference.py": (
        "df6c9df90ea6d51699db0e8d208819f3f67eebf47c0c5b9b040fc01a5eea1603",
        "1789bd06b2b75ebd7ae57047704faebe136c36d3be51523c9b4ff5aa50e092ff",
    ),
    "phrase_vae.py": "4a8ab70d68302c2d48ba8817d04ed296c8db8517dc3829c25ae2b29b244c96a6",
}


def _base_identity(directory: Path) -> str:
    """Bind adapters to the exact local model rather than a relocatable path."""
    model_file = directory / "model.safetensors"
    config_file = directory / "config.json"
    if not model_file.is_file() or not config_file.is_file():
        raise ConfigError("PhraseLDM model_dir needs config.json and model.safetensors")
    if any(any(directory.glob(pattern)) for pattern in ("*.bin", "*.pt", "*.ckpt")):
        raise ConfigError("PhraseLDM model_dir must not contain pickle checkpoints")
    digest = hashlib.sha256()
    for path in (config_file, model_file):
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _source(config: RunConfig) -> tuple[Any, Any]:
    source = Path(config.phraseldm.source_dir)
    for filename, expected in SOURCE_SHA256.items():
        path = source / "models" / filename
        allowed = (expected,) if isinstance(expected, str) else expected
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() not in allowed:
            raise ConfigError(f"PhraseLDM source mismatch: {filename}; use pinned upstream commit")
    from arrietty.phraseldm_remiz import prepare_remiz_resources

    prepare_remiz_resources()
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    try:
        import models.phrase_vae as _phrase_vae

        for _legacy_cls in ("S2SVAE", "S2SVAE2"):
            if not hasattr(_phrase_vae, _legacy_cls):
                setattr(_phrase_vae, _legacy_cls, getattr(_phrase_vae, "S2SVAE3", object))
        from models.ldm_inference import PhraseLDM
        from models.vae_inference import PhraseVAE
    except ImportError as exc:
        raise ConfigError(
            "PhraseLDM source dependencies are missing: install the pinned upstream "
            "diffusers, transformers, REMI-z and SonataUtil packages"
        ) from exc
    return PhraseLDM, PhraseVAE


def _load(config: RunConfig, *, adapter: Path | None = None) -> Any:
    import torch

    model_cls, _ = _source(config)
    identity = _base_identity(Path(config.phraseldm.model_dir))
    model = model_cls.from_pretrained(str(config.phraseldm.model_dir))
    if not math.isclose(config.phraseldm.latent_scale, model.scale_factor, rel_tol=1e-6, abs_tol=1e-8):
        raise ConfigError("phraseldm.latent_scale does not match the local LDM checkpoint scale_factor")
    expected = {"uncond": (False, False), "lencond": (True, False), "seccond": (False, True)}
    if (model.length_control, model.sec_control) != expected[config.trainer.model_variant]:
        raise ConfigError("PhraseLDM model assets do not match the selected conditioning variant")
    if adapter is not None:
        from peft import PeftModel

        _validate_adapter(adapter, variant=config.trainer.model_variant, base_sha256=identity)
        model.ldm = PeftModel.from_pretrained(model.ldm, str(adapter), is_trainable=False).merge_and_unload()
    return model.to(torch.device(config.trainer.device))


def _validate_adapter(adapter: Path, *, variant: str, base_sha256: str) -> None:
    """Reject unrelated or damaged adapters before PEFT mutates the loaded model."""
    from safetensors import SafetensorError, safe_open

    try:
        metadata = json.loads((adapter / "arrietty.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError("PhraseLDM adapter needs valid arrietty.json metadata") from exc
    if not isinstance(metadata, dict) or metadata.get("backend") != "phraseldm":
        raise ConfigError("PhraseLDM adapter backend mismatch")
    if metadata.get("variant") != variant or metadata.get("base_sha256") != base_sha256:
        raise ConfigError("PhraseLDM adapter does not match the selected base model")
    if metadata.get("target_modules") != list(TARGETS):
        raise ConfigError("PhraseLDM adapter target modules do not match this runtime")
    try:
        peft_config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError("PhraseLDM adapter needs valid adapter_config.json") from exc
    if not isinstance(peft_config, dict) or peft_config.get("peft_type") != "LORA":
        raise ConfigError("PhraseLDM adapter must contain a PEFT LoRA config")
    if (set(peft_config.get("target_modules") or ()) != set(TARGETS)
            or peft_config.get("modules_to_save")
            or peft_config.get("bias", "none") != "none"):
        raise ConfigError("PhraseLDM PEFT adapter targets do not match this runtime")
    if (not isinstance(peft_config.get("r"), int) or peft_config["r"] <= 0
            or not isinstance(peft_config.get("lora_alpha"), int) or peft_config["lora_alpha"] <= 0):
        raise ConfigError("PhraseLDM PEFT adapter rank and alpha must be positive")
    weights = adapter / "adapter_model.safetensors"
    if not weights.is_file():
        raise ConfigError("PhraseLDM adapter is missing adapter_model.safetensors")
    try:
        with safe_open(str(weights), framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
            a_keys = {key for key in keys if "lora_A" in key}
            b_keys = {key for key in keys if "lora_B" in key}
            if not a_keys or {key.replace("lora_A", "lora_B") for key in a_keys} != b_keys:
                raise ConfigError("PhraseLDM adapter has no complete LoRA tensor pair")
            if any(not handle.get_tensor(key).isfinite().all().item() for key in keys):
                raise ConfigError("PhraseLDM adapter contains nonfinite tensors")
    except ConfigError:
        raise
    except (OSError, ValueError, SafetensorError) as exc:
        raise ConfigError("PhraseLDM adapter safetensors are invalid") from exc


def _encode_midi(path: Path, vae: Any, multitrack_type: Any) -> Any:
    """Faithful four-slot-per-bar representation from upstream POP909 preprocessing."""
    import numpy as np
    import torch

    song = multitrack_type.from_midi(str(path))
    if not 1 <= len(song.bars) <= 128:
        raise ConfigError("PhraseLDM MIDI needs 1..128 bars")
    batches = []
    for bar in song.bars:
        if len(bar.tracks) > 3:
            raise ConfigError("PhraseLDM supports at most three REMI-z tracks per bar")
        phrases = [" ".join(track.to_remiz_seq()) for track in bar.tracks.values()]
        phrases.extend(["[INST]"] * (3 - len(phrases)))
        phrases.append("b-1")
        with torch.no_grad():
            encoded = vae.encode_batch(phrases, do_sample=False)
        if tuple(encoded.shape) != (4, 64):
            raise ConfigError("PhraseVAE must emit four 64-D phrase latents per bar")
        batches.append(encoded.detach().cpu().float().numpy())
    return np.concatenate(batches, axis=0)


def _latents(config: RunConfig) -> list[Any]:
    import numpy as np

    manifest = Path(config.dataset.manifest_csv)
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ConfigError("PhraseLDM latent manifest is empty")
    has_midi = any(row.get(config.phraseldm.midi_column) for row in rows)
    if has_midi and not config.phraseldm.midi_key_normalized:
        raise ConfigError("PhraseLDM MIDI rows require midi_key_normalized=true (C major/A minor)")
    vae = None
    multitrack_type = None
    if has_midi:
        from remi_z import MultiTrack

        _, vae_cls = _source(config)
        if config.phraseldm.vae_dir is None or config.phraseldm.tokenizer_dir is None:
            raise ConfigError("PhraseLDM MIDI preprocessing requires local VAE and tokenizer directories")
        _base_identity(Path(config.phraseldm.vae_dir))
        vae = vae_cls.from_pretrained(str(config.phraseldm.vae_dir))
        vae.tokenizer_repo_id = str(config.phraseldm.tokenizer_dir)
        vae.to(config.trainer.device).eval()
        multitrack_type = MultiTrack
    arrays = []
    for row in rows:
        raw = row.get(config.phraseldm.latent_column, "")
        midi = row.get(config.phraseldm.midi_column, "")
        if bool(raw) == bool(midi):
            raise ConfigError("PhraseLDM row needs exactly one of latent_path or midi_path")
        path = (manifest.parent / (raw or midi)).resolve()
        if not path.is_file():
            raise ConfigError(f"PhraseLDM input does not exist: {path}")
        if raw:
            if path.suffix != ".npy":
                raise ConfigError("PhraseLDM latent input must be .npy")
            array = np.load(path, allow_pickle=False)
        else:
            if path.suffix.lower() not in {".mid", ".midi"}:
                raise ConfigError("PhraseLDM MIDI input must be .mid or .midi")
            array = _encode_midi(path, vae, multitrack_type)
        if array.ndim != 2 or array.shape[1] != 64 or not 1 <= array.shape[0] <= 512 or not np.isfinite(array).all():
            raise ConfigError(f"Invalid PhraseLDM latent shape or values: {path}")
        padded = np.zeros((512, 64), dtype=np.float32)
        padded[:len(array)] = array
        arrays.append((padded, len(array)))
    return arrays


def _conditioning(model: Any, config: RunConfig, lengths: Any, device: Any) -> tuple[Any, Any, Any]:
    import torch

    count = len(lengths)
    if model.length_control:
        global_states = model.length_encoder(n_bar=lengths // 4)
    else:
        global_states = torch.zeros(count, 1, model.model_config["global_states_input_dim"], device=device)
    if model.sec_control:
        model.sec_encoder.device = device
        encoder_states, mask = model.sec_encoder([config.phraseldm.section_string] * count)
    else:
        dim = model.model_config["cross_attention_input_dim"]
        encoder_states = torch.zeros(count, 7, dim, device=device)
        mask = None
    return global_states, encoder_states, mask


def diffusion_loss(model: Any, latents: Any, lengths: Any, config: RunConfig, *, noise: Any = None,
                   timesteps: Any = None) -> Any:
    """Upstream epsilon-prediction MSE, including its all-position padded loss."""
    import torch
    from torch.nn import functional as functional

    latents = latents / config.phraseldm.latent_scale
    noise = torch.randn_like(latents) if noise is None else noise
    timesteps = torch.randint(0, model.diffusion_steps, (len(latents),), device=latents.device) if timesteps is None else timesteps
    noisy = model.noise_scheduler.add_noise(latents, noise, timesteps)
    global_states, encoder_states, mask = _conditioning(model, config, lengths, latents.device)
    predicted = model.ldm(
        noisy.transpose(1, 2), timesteps,
        encoder_hidden_states=encoder_states, global_hidden_states=global_states,
        encoder_attention_mask=mask,
    ).sample.transpose(1, 2)
    return functional.mse_loss(predicted, noise)


def train_phraseldm(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    model = _load(config)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.ldm = get_peft_model(model.ldm, LoraConfig(
        r=config.lora.rank, lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout, target_modules=list(TARGETS),
        bias="none",
    ))
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_names = [name for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_A" not in name and "lora_B" not in name for name in trainable_names):
        raise ConfigError("PhraseLDM LoRA did not match diffusion attention layers")
    arrays = _latents(config)
    from arrietty.training.lora_utils import configured_optimizer

    optimizer = configured_optimizer(model, config, weight_decay=0.01)
    device = torch.device(config.trainer.device)
    with optimize_loaded_model(model.ldm, config, device=device, log_event=log_event):
        model.train()
        step = 0
        for epoch in range(config.trainer.epochs):
            for start in range(0, len(arrays), config.trainer.batch_size):
                batch = arrays[start:start + config.trainer.batch_size]
                latent = torch.as_tensor([item[0] for item in batch], device=device)
                lengths = torch.tensor([item[1] for item in batch], dtype=torch.long, device=device)
                loss = diffusion_loss(model, latent, lengths, config) / config.trainer.gradient_accumulation
                loss.backward()
                if ((start // config.trainer.batch_size + 1) % config.trainer.gradient_accumulation == 0
                        or start + config.trainer.batch_size >= len(arrays)):
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, config.trainer.epochs * len(arrays), {"loss": float(loss.detach())})
    adapter = run_dir / "final_adapter"
    model.ldm.save_pretrained(str(adapter), safe_serialization=True)
    (adapter / "arrietty.json").write_text(json.dumps({
        "backend": "phraseldm", "variant": config.trainer.model_variant,
        "base_sha256": _base_identity(Path(config.phraseldm.model_dir)), "steps": step,
        "target_modules": list(TARGETS),
    }, indent=2), encoding="utf-8")
    log_event("info", "complete", "PhraseLDM LoRA training complete", {"adapter": str(adapter), "steps": step})


def generate_phraseldm(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from remi_z import MultiTrack

    adapter = Path(config.eval.adapter_path) if config.eval.adapter_path else None
    model = _load(config, adapter=adapter)
    _, vae_cls = _source(config)
    vae = vae_cls.from_pretrained(str(config.phraseldm.vae_dir))
    vae.tokenizer_repo_id = str(config.phraseldm.tokenizer_dir)
    vae.to(torch.device(config.trainer.device)).eval()
    freeze_loaded_model(model.eval())
    model.noise_scheduler.set_timesteps(config.phraseldm.inference_steps)
    torch.manual_seed(config.eval.seed)
    with optimize_loaded_model(model.ldm, config, device=torch.device(config.trainer.device), log_event=log_event, mode="generate"), torch.no_grad():
        count = config.phraseldm.num_outputs
        device = torch.device(config.trainer.device)
        x = torch.randn(count, model.ldm.max_pos, model.ldm.input_dim, device=device)
        lengths = torch.full((count,), config.phraseldm.bars * 4, dtype=torch.long, device=device)
        global_states, encoder_states, mask = _conditioning(model, config, lengths, device)
        for timestep in model.noise_scheduler.timesteps:
            t = torch.full((count,), int(timestep), dtype=torch.long, device=device)
            prediction = model.ldm(
                x.transpose(1, 2), t, encoder_hidden_states=encoder_states,
                global_hidden_states=global_states, encoder_attention_mask=mask,
            ).sample.transpose(1, 2)
            x = model.noise_scheduler.step(prediction, timestep, x).prev_sample
        songs = vae.decode_batch(x * model.scale_factor)
    output = config.eval.audio_output or run_dir / "phraseldm.mid"
    base = Path(output).with_suffix(".mid")
    base.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, song in enumerate(songs):
        path = base if index == 0 else base.with_name(f"{base.stem}_{index}.mid")
        MultiTrack.from_remiz_str(song, remove_repeated_eob=True).to_midi(str(path), tempo=90, verbose=False)
        paths.append(str(path))
    log_event("info", "sample", "PhraseLDM MIDI generated", {"midi": paths})
    update_metrics(1, 1, {"output": paths[0]})
