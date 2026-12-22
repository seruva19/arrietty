"""Native AudioX Base LoRA training and inference against pinned local assets.

The runtime intentionally delegates byte-level release verification to
``arrietty.assets.audiox``.  It never downloads weights and never deserializes
the author's pickle checkpoint.
"""

from __future__ import annotations

from arrietty.training import encoder_cache, music_flow
from arrietty.training.music_guidance import projected_sampler

import csv
import hashlib
import importlib
import importlib.machinery
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config_base import ConfigError

SOURCE_COMMIT = "3bdfb7081636b9e62224039e37dadaa264dc781f"
SAMPLE_RATE = 44_100
SAMPLE_SIZE = 485_100
OUTPUT_SAMPLES = (SAMPLE_SIZE // 2_048) * 2_048
AUDIO_CHANNELS = 2
VIDEO_FPS = 5
DEPTH = 24
CONDITIONING_SECONDS = 10
_SAMPLERS = {"dpmpp-2m-sde", "dpmpp-3m-sde", "k-heun", "k-lms",
             "k-dpmpp-2s-ancestral", "k-dpm-2", "k-dpm-fast"}


class _VerifiedSourceLoader(importlib.machinery.SourceFileLoader):
    """Compile verified AudioX source without consulting adjacent bytecode."""

    root: Path | None = None
    pins: dict[str, tuple[int, str]] = {}

    def get_code(self, fullname: str):
        source_path = Path(self.get_filename(fullname))
        if self.root is None:
            raise ImportError("AudioX verified source loader is not initialized")
        try:
            relative = source_path.resolve(strict=True).relative_to(self.root).as_posix()
            expected_size, expected_sha = self.pins[relative]
            payload = source_path.read_bytes()
        except (OSError, KeyError, ValueError) as exc:
            raise ImportError(f"AudioX source is outside the verified inventory: {source_path}") from exc
        if len(payload) != expected_size or hashlib.sha256(payload).hexdigest() != expected_sha:
            raise ImportError(f"AudioX source changed after verification: {relative}")
        return self.source_to_code(payload, str(source_path))


def _asset_verifier() -> Callable[[Path], dict[str, Path]]:
    try:
        module = importlib.import_module("arrietty.assets.audiox")
        verifier = getattr(module, "verify_audiox_runtime_assets")
    except (ImportError, AttributeError) as exc:
        raise ConfigError("AudioX asset support is unavailable: expected "
                          "arrietty.assets.audiox.verify_audiox_runtime_assets") from exc
    return verifier


def _assets(config: Any) -> dict[str, Path]:
    root = getattr(config.trainer, "checkpoints_dir", None)
    if not root:
        raise ConfigError("trainer.checkpoints_dir must point to converted AudioX Base assets")
    try:
        assets = _asset_verifier()(Path(root))
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"AudioX Base asset verification failed: {exc}") from exc
    if set(assets) != {"config", "model", "manifest"}:
        raise ConfigError("AudioX verifier must return exactly config, model and manifest")
    return {key: Path(value) for key, value in assets.items()}


def _validate_base_config(payload: dict[str, Any]) -> None:
    try:
        model = payload["model"]
        pre = model["pretransform"]["config"]
        conditioning = model["conditioning"]
        diffusion = model["diffusion"]
        dit = diffusion["config"]
        conds = conditioning["configs"]
    except (KeyError, TypeError) as exc:
        raise ConfigError("AudioX config is not a complete Base config") from exc
    cond_contract = [(x.get("id"), x.get("type")) for x in conds]
    expected_cond = [("video_prompt", "clip"), ("text_prompt", "t5"),
                     ("audio_prompt", "audio_autoencoder")]
    valid = (
        payload.get("model_type") == "diffusion_cond"
        and payload.get("sample_rate") == SAMPLE_RATE
        and payload.get("sample_size") == SAMPLE_SIZE
        and payload.get("audio_channels") == AUDIO_CHANNELS
        and payload.get("video_fps") == VIDEO_FPS
        and pre.get("latent_dim") == 64 and pre.get("downsampling_ratio") == 2048
        and pre.get("io_channels") == AUDIO_CHANNELS
        and conditioning.get("cond_dim") == 768 and cond_contract == expected_cond
        and diffusion.get("type") == "dit"
        and diffusion.get("cross_attention_cond_ids") ==
            ["video_prompt", "text_prompt", "audio_prompt"]
        and diffusion.get("global_cond_ids") == []
        and diffusion.get("diffusion_objective", "v") == "v"
        and dit.get("io_channels") == 64 and dit.get("embed_dim") == 1536
        and dit.get("depth") == DEPTH and dit.get("num_heads") == 24
        and dit.get("cond_token_dim") == 768
        and dit.get("transformer_type") == "continuous_transformer"
    )
    if not valid:
        raise ConfigError("AudioX assets do not describe the supported 44.1 kHz Base architecture")


@contextmanager
def _upstream(source: Path):
    from arrietty.training.runtime_prepare import _verify_audiox_source

    source = _verify_audiox_source(source)
    manifest = json.loads((source / "UPSTREAM_MANIFEST.json").read_text(encoding="utf-8"))
    pins = {
        item["path"]: (item["redistributed_bytes"], item["redistributed_sha256"])
        for item in manifest["files"]
    }
    root = str(source)
    old = {key: value for key, value in sys.modules.items()
           if key == "audiox" or key.startswith("audiox.")}
    for key in old:
        del sys.modules[key]
    source_dirs = sorted(
        {source} | {(source / relative).parent for relative in pins},
        key=lambda path: (len(path.parts), str(path)),
    )
    saved_importers = {str(path): sys.path_importer_cache.get(str(path)) for path in source_dirs}
    missing_importers = {str(path) for path in source_dirs if str(path) not in sys.path_importer_cache}
    old_root, old_pins = _VerifiedSourceLoader.root, _VerifiedSourceLoader.pins
    _VerifiedSourceLoader.root = source
    _VerifiedSourceLoader.pins = pins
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
            if key == "audiox" or key.startswith("audiox."):
                del sys.modules[key]
        sys.modules.update(old)
        for path in source_dirs:
            key = str(path)
            if key in missing_importers:
                sys.path_importer_cache.pop(key, None)
            else:
                sys.path_importer_cache[key] = saved_importers[key]
        _VerifiedSourceLoader.root, _VerifiedSourceLoader.pins = old_root, old_pins


def _load_model(config: Any, assets: dict[str, Path]):
    try:
        import torch
        from safetensors.torch import load_file
    except ImportError as exc:
        raise ConfigError("AudioX requires torch and safetensors") from exc
    payload = json.loads(assets["config"].read_text(encoding="utf-8"))
    _validate_base_config(payload)
    source = Path(config.trainer.vendor_repo)
    component_dir = assets["config"].parent / "components"
    with patch.dict(os.environ, {
        "ARRIETTY_AUDIOX_COMPONENTS_DIR": str(component_dir),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }), _upstream(source):
        from audiox.models.factory import create_model_from_config

        model = create_model_from_config(payload)
    state = load_file(str(assets["model"]), device="cpu")
    if not state:
        raise ConfigError("AudioX converted safetensors state is empty")
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ConfigError("AudioX Base safetensors do not strictly match the pinned architecture") from exc
    device = torch.device(config.trainer.device)
    model.to(device)
    # Both the output VAE and the conditioner's audio VAE are frozen.
    if model.pretransform is None or model.conditioner is None:
        raise ConfigError("AudioX Base must contain its pretransform and conditioner")
    model.pretransform.eval().requires_grad_(False)
    model.conditioner.eval().requires_grad_(False)
    return model, payload, device


def _target_names(model: Any) -> list[str]:
    """Return the exact fused self-attention projection in each Base DiT block."""
    try:
        layers = model.model.model.transformer.layers
    except AttributeError as exc:
        raise ConfigError("AudioX Base DiT transformer structure is missing") from exc
    if len(layers) != DEPTH:
        raise ConfigError(f"AudioX Base DiT must have exactly {DEPTH} blocks")
    names = [f"model.model.transformer.layers.{index}.self_attn.to_qkv" for index in range(DEPTH)]
    modules = dict(model.named_modules())
    try:
        import torch.nn as nn
    except ImportError as exc:
        raise ConfigError("AudioX requires torch") from exc
    if any(name not in modules or not isinstance(modules[name], nn.Linear) for name in names):
        raise ConfigError("AudioX Base fused attention projection structure mismatch")
    return names


def _saved_targets(model, directory, names):
    from arrietty.training.peft_native import AdapterPolicy, selected_layers

    if not (directory / "lora.pt").is_file():
        return names
    meta = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    scope = meta.get("adapter_options", {}).get("block_scope", "all")
    if scope not in ("all", "style", "timbre"):
        raise ConfigError("Invalid AudioX adapter block scope")
    policy = AdapterPolicy(b_lora_preset="full" if scope == "all" else scope)
    expected = [name for name, _ in selected_layers(model, policy, names)]
    if not expected or expected != meta.get("target_modules"):
        raise ConfigError("AudioX native targets differ from the saved scope")
    return expected


def _inject_lora(model: Any, config: Any):
    if music_flow.native_requested(config):
        names = _target_names(model)
        return model, music_flow.inject_native(config, model, names)
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ConfigError("AudioX LoRA training requires peft") from exc
    names = _target_names(model)
    model.requires_grad_(False)
    adapted = get_peft_model(model, LoraConfig(
        r=config.lora.rank, lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout, bias="none", target_modules=names))
    return adapted, names


def velocity_objective(clean: Any, noise: Any, t: Any) -> tuple[Any, Any]:
    """Author v-objective with cosine alpha/sigma schedule."""
    import torch

    alpha = torch.cos(t * math.pi / 2)[:, None, None]
    sigma = torch.sin(t * math.pi / 2)[:, None, None]
    return clean * alpha + noise * sigma, noise * alpha - clean * sigma


def sobol_timesteps(batch: int, *, engine: Any, device: Any, dtype: Any) -> Any:
    if batch <= 0:
        raise ConfigError("AudioX timestep batch must be positive")
    return engine.draw(batch).squeeze(1).to(device=device, dtype=dtype)


def empty_conditioning(prompt: str, *, batch: int, device: Any, dtype: Any) -> list[dict[str, Any]]:
    """Author-compatible text-only metadata: modalities are zero, never absent."""
    import torch

    video = torch.zeros((1, VIDEO_FPS * CONDITIONING_SECONDS, 3, 224, 224),
                        device=device, dtype=dtype)
    sync = torch.zeros((1, 240, 768), device=device, dtype=dtype)
    audio = torch.zeros((1, AUDIO_CHANNELS, SAMPLE_RATE * CONDITIONING_SECONDS),
                        device=device, dtype=dtype)
    item = {"video_prompt": {"video_tensors": video, "video_sync_frames": sync},
            "text_prompt": prompt, "audio_prompt": audio,
            "seconds_start": 0.0, "seconds_total": float(CONDITIONING_SECONDS)}
    return [item.copy() for _ in range(batch)]


def _adapter_metadata(assets: dict[str, Path], names: list[str], config: Any) -> dict[str, Any]:
    manifest = json.loads(assets["manifest"].read_text(encoding="utf-8"))
    return {"format": "arrietty-audiox-base-lora-v1", "source_commit": SOURCE_COMMIT,
            "asset_manifest": manifest, "targets": names,
            "rank": config.lora.rank, "alpha": config.lora.alpha}


def _verify_adapter_metadata(saved: dict[str, Any], assets: dict[str, Path],
                             names: list[str], config: Any) -> None:
    if saved != _adapter_metadata(assets, names, config):
        raise ConfigError("AudioX adapter identity, base assets, targets or LoRA settings mismatch")


def _save_adapter(model: Any, directory: Path, metadata: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, safe_serialization=True)
    (directory / "audiox.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _rows(config: Any) -> list[dict[str, str]]:
    manifest = Path(config.dataset.manifest_csv)
    section = config.audiox
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {section.caption_column, section.target_audio_column,
                section.video_column, section.audio_condition_column}
    if not rows or not required <= set(rows[0]):
        raise ConfigError(f"AudioX CSV must contain {sorted(required)}")
    return rows


def _controls(config: Any) -> None:
    if config.trainer.optimizer_type not in {"adamw", "muon", "came"} or config.trainer.scheduler_type != "cosine":
        raise ConfigError("AudioX supports AdamW, Muon and CAME with cosine scheduling only")
    if config.trainer.precision != "fp32":
        raise ConfigError("AudioX requires fp32 precision")
    if config.trainer.gradient_accumulation < 1:
        raise ConfigError("AudioX gradient_accumulation must be positive")


def _optimizer_steps(row_count: int, *, batch_size: int, accumulation: int,
                     epochs: int) -> int:
    if min(row_count, batch_size, accumulation, epochs) < 1:
        return 0
    microbatches = math.ceil(row_count / batch_size)
    return epochs * math.ceil(microbatches / accumulation)


def _resolve_target(raw, manifest_csv) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path.resolve()
    if manifest_csv is None:
        raise ConfigError("Relative target audio path requires dataset.manifest_csv")
    return (Path(manifest_csv).parent / path).resolve()


def train_audiox_lora(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    """Train Base attention LoRA using author conditioning and v objective."""
    import torch
    import torchaudio

    _controls(config)
    assets = _assets(config)
    pairs = music_flow.pairs_for(config)
    rows = pairs or _rows(config)
    model, _, device = _load_model(config, assets)
    model, names = _inject_lora(model, config)
    native = names if isinstance(names, music_flow.NativeAdapter) else None
    dit = (model if native else model.get_base_model()).model.model
    flow = music_flow.FlowTraining(config, model, config.audiox)
    if getattr(config.trainer, "gradient_checkpointing", False):
        # The pinned ContinuousTransformer checkpoints every layer itself.
        dit._arrietty_gc_installed = True
    with optimize_loaded_model(dit, config, device=device, log_event=log_event):
        optimizer = music_flow.optimizer(model, config)
        accumulation = config.trainer.gradient_accumulation
        microbatches = math.ceil(len(rows) / config.trainer.batch_size)
        total = _optimizer_steps(len(rows), batch_size=config.trainer.batch_size,
                                 accumulation=accumulation, epochs=config.trainer.epochs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, total))
        sobol = torch.quasirandom.SobolEngine(1, scramble=True, seed=config.audiox.seed)
        step = 0
        model.train()
        # PEFT marks the entire graph as training; keep frozen feature extractors
        # deterministic while the DiT LoRA projections are updated.
        model.pretransform.eval()
        model.conditioner.eval()

        def expand(batch):
            section = config.audiox
            batch = music_flow.pair_items(batch, lambda path, p: {
                section.target_audio_column: path, section.caption_column: p.prompt,
                section.video_column: "", section.audio_condition_column: "",
            })
            return batch

        def encode(batch, *, crop_index=0, seed=0):
            waves, metadata = [], []
            for row in batch:
                path = _resolve_target(row[config.audiox.target_audio_column], config.dataset.manifest_csv)
                wave, sr = torchaudio.load(path)
                if sr != SAMPLE_RATE or wave.shape[0] != AUDIO_CHANNELS:
                    raise ConfigError("AudioX targets must be 44.1 kHz stereo")
                if crop_index and wave.shape[-1] > SAMPLE_SIZE:
                    wave = wave[:, seed % (wave.shape[-1] - SAMPLE_SIZE + 1):]
                wave = torch.nn.functional.pad(wave[:, :SAMPLE_SIZE],
                                               (0, max(0, SAMPLE_SIZE - wave.shape[-1])))
                waves.append(wave)
                # Real video preprocessing is deliberately not guessed here.
                if row[config.audiox.video_column] or row[config.audiox.audio_condition_column]:
                    raise ConfigError("AudioX native training currently accepts empty video/audio "
                                      "conditioning only; source preprocessing assets are not pinned")
                metadata.extend(empty_conditioning(row[config.audiox.caption_column], batch=1,
                                                   device=device, dtype=wave.dtype))
            clean_audio = torch.stack(waves).to(device)
            with torch.no_grad():
                clean = model.pretransform.encode(clean_audio)
                cond = model.conditioner(metadata, device)
            return clean, cond

        cache = None
        if encoder_cache.enabled(config):
            def release():
                model.pretransform.cpu()
                model.conditioner.cpu()

            def key(batch):
                section = config.audiox
                return encoder_cache.identity([
                    (_resolve_target(row[section.target_audio_column], config.dataset.manifest_csv),
                     row[section.caption_column], row[section.video_column], row[section.audio_condition_column])
                    for row in batch
                ])

            size = config.trainer.batch_size
            batches = [rows[i:i + size] for i in range(0, len(rows), size)]
            cache = encoder_cache.EncoderCache(
                config, [expand(b) for b in batches] if pairs else batches, encode, release, log_event,
                section=config.audiox, rate=SAMPLE_RATE, duration=SAMPLE_SIZE / SAMPLE_RATE, device=device, key=key,
            )
        optimizer.zero_grad(set_to_none=True)
        for _epoch in range(config.trainer.epochs):
            for batch_index, start in enumerate(range(0, len(rows), config.trainer.batch_size)):
                batch = rows[start:start + config.trainer.batch_size]
                weights = None
                if pairs:
                    weights = [p.weight for p in batch]
                    if not cache:
                        batch = expand(batch)
                if cache:
                    clean, cond = cache.get(batch_index, _epoch, batch_index)
                else:
                    clean, cond = encode(batch)
                t, noise = flow.draw(clean, default=lambda n: sobol_timesteps(
                    n, engine=sobol, device=device, dtype=clean.dtype))
                noised, target = velocity_objective(clean, noise, t)
                loss = flow.loss(lambda: model(noised, t, cond=cond), target, t, weights=weights)
                group_start = (batch_index // accumulation) * accumulation
                group_size = min(accumulation, microbatches - group_start)
                (loss / group_size).backward()
                boundary = (batch_index + 1) % accumulation == 0 or batch_index + 1 == microbatches
                if boundary:
                    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                                   config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    step += 1
                    update_metrics(step, total, {**flow.step(), "loss": float(loss.detach()),
                                                 "learning_rate": scheduler.get_last_lr()[0]})
        if step == 0:
            raise ConfigError("AudioX completed no optimizer steps")
        if cache:
            cache.finish()
        destination = run_dir / "final_adapter"
        flow.finalize()
        if native:
            native.save(model, destination)
            metadata = _adapter_metadata(assets, native.metadata["target_modules"], config)
            (destination / "audiox.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        else:
            _save_adapter(model, destination, _adapter_metadata(assets, names, config))
        log_event("info", "training", "AudioX Base LoRA adapter saved",
                  {"steps": step, "path": str(destination)})


def generate_audiox(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    """Generate the author's near-11-second Base output through its sampler."""
    import torch

    assets = _assets(config)
    model, _, device = _load_model(config, assets)
    names = _target_names(model)
    directory = Path(config.eval.adapter_path) if config.eval.adapter_path else None
    if directory is not None:
        meta_path = directory / "audiox.json"
        if not meta_path.is_file():
            raise ConfigError("AudioX adapter is missing audiox.json identity metadata")
        _verify_adapter_metadata(json.loads(meta_path.read_text(encoding="utf-8")),
                                 assets, _saved_targets(model, directory, names), config)
        if not music_flow.load_native(model, directory, "audiox", config.trainer.model_variant):
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ConfigError("AudioX adapter inference requires peft") from exc
            adapted = PeftModel.from_pretrained(model, directory, is_trainable=False,
                                                local_files_only=True)
            # The sampler accesses model.model directly, so unwrap PEFT.
            model = adapted.get_base_model()
    section = config.audiox
    if section.sampler_type not in _SAMPLERS or section.steps <= 0:
        raise ConfigError("AudioX sampler_type or steps is unsupported")
    if section.video_path or section.audio_condition_path:
        raise ConfigError("AudioX native inference currently accepts empty video/audio conditioning "
                          "only; source preprocessing assets are not pinned")
    if section.init_audio_path is not None:
        raise ConfigError("AudioX variation/inpainting is exposed by the author sampler but is not "
                          "enabled until its preprocessing contract is pinned")
    model.eval()
    dit = getattr(getattr(model, "model", None), "model", model)
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        dit.requires_grad_(False)
    conditioning = empty_conditioning(section.prompt, batch=1, device=device,
                                      dtype=next(model.parameters()).dtype)
    with _upstream(Path(config.trainer.vendor_repo)):
        from audiox.inference.generation import generate_diffusion_cond
        with (optimize_loaded_model(dit, config, device=device, log_event=log_event, mode="infer"),
              music_flow.stack(model, config), projected_sampler(dit, section, "audiox"),
              torch.no_grad()):
            wave = generate_diffusion_cond(
                model, steps=section.steps, cfg_scale=section.cfg_scale,
                conditioning=conditioning, batch_size=1, sample_size=SAMPLE_SIZE,
                seed=section.seed, device=str(device), init_audio=None,
                sampler_type=section.sampler_type, sigma_min=section.sigma_min,
                sigma_max=section.sigma_max)
    if tuple(wave.shape) != (1, AUDIO_CHANNELS, OUTPUT_SAMPLES):
        raise ConfigError(
            f"AudioX Base sampler returned {tuple(wave.shape)}; expected "
            f"[1,{AUDIO_CHANNELS},{OUTPUT_SAMPLES}] after latent-rate flooring"
        )
    output = Path(config.eval.audio_output or run_dir / "audiox.wav")
    if not output.suffix:
        output /= "audiox.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    from arrietty.training.runtime_io import save_audio_tensor

    save_audio_tensor(output, wave[0], SAMPLE_RATE)
    log_event("info", "generation", "AudioX near-11-second WAV saved", {"path": str(output)})
    update_metrics(1, 1, {"output": str(output)})
