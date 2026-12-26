"""Native LoRA fine-tuning for pinned TRIA releases (CC BY-NC-SA weights)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError
from arrietty.training import encoder_cache
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model, tensor_bytes_for_audit
from arrietty.file_hashing import sha256_stream
from arrietty.configs.tria import DAC_SHA256, DISTILLED_VARIANT, RELEASES, SOURCE_COMMIT, VARIANT

SAMPLE_RATE = 44100
MAX_SAMPLES = SAMPLE_RATE * 6


def _verify_file(path: Path, size: int, digest: str) -> None:
    if not path.is_file() or path.stat().st_size != size:
        raise ConfigError(f"TRIA asset length mismatch: {path}")
    with path.open("rb") as stream:
        if sha256_stream(stream) != digest:
            raise ConfigError(f"TRIA asset SHA-256 mismatch: {path}")


def verify_assets(section: Any) -> Path:
    release = next((spec for spec in RELEASES.values() if spec[0] == section.variant), None)
    if release is None:
        raise ConfigError("Unknown TRIA release")
    source = Path(section.source_dir).resolve()
    root = source.parent
    from arrietty.assets.tria import verify_tria_assets
    model_variant = next(name for name, spec in RELEASES.items() if spec[0] == section.variant)
    verify_tria_assets(root, model_variant=model_variant, source_dir=source,
                       checkpoint_path=Path(section.checkpoint_path), dac_path=Path(section.dac_path))
    return source


def _source_modules(source: Path) -> tuple[Any, Any, Any, Any, Any]:
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import tria
    if Path(tria.__file__).resolve() != source / "tria" / "__init__.py":
        raise ConfigError("Imported TRIA differs from pinned source")
    from tria.features import rhythm_features
    from tria.model.tria import TRIA
    from tria.model import mask
    from tria.pipelines.tokenizer.tokenizer import Tokenizer, TokenSequence
    return TRIA, Tokenizer, TokenSequence, rhythm_features, mask


def _safe_state(path: Path, model: Any) -> None:
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ConfigError("TRIA checkpoint tensor keys mismatch")
    if any(not isinstance(t, torch.Tensor) or t.shape != expected[k].shape or t.dtype != expected[k].dtype or
           not bool(torch.isfinite(t).all()) for k, t in state.items()):
        raise ConfigError("TRIA checkpoint tensor shape/dtype/value mismatch")
    model.load_state_dict(state, strict=True)


def _base(section: Any) -> tuple[Any, Any, Any, Any, Any]:
    import torch
    source = verify_assets(section)
    TRIA, Tokenizer, TokenSequence, rhythm_features, mask = _source_modules(source)
    student = section.variant == DISTILLED_VARIANT
    model = TRIA(codebook_size=1024, n_codebooks=9, n_channels=384 if student else 512, n_feats=2,
                 n_heads=6 if student else 8, n_layers=6 if student else 12, mult=4, p_dropout=0.2, bias=True,
                 max_len=1000, pos_enc="rope", qk_norm=True, use_sdpa=True,
                 interp="nearest", share_emb=True)
    _safe_state(Path(section.checkpoint_path), model)
    from tria.pipelines.tokenizer.dac import DAC
    dac = DAC(sample_rate=44100, encoder_dim=64, encoder_rates=(2, 4, 8, 8),
              decoder_dim=1536, decoder_rates=(8, 8, 4, 2), n_codebooks=9,
              codebook_size=1024, codebook_dim=8, quantizer_dropout=0.0)
    _safe_state(Path(section.dac_path), dac)
    # Construct the upstream tokenizer without its unsafe implicit torch.load.
    tokenizer = Tokenizer.__new__(Tokenizer)
    torch.nn.Module.__init__(tokenizer)
    tokenizer.name, tokenizer.model = "dac", dac.eval()
    tokenizer.sample_rate, tokenizer.n_channels = 44100, 1
    tokenizer.n_codebooks, tokenizer.bitrate, tokenizer.codebook_size = 9, 7.7, 1024
    tokenizer.hop_length, tokenizer.normalize_db = 512, -16.0
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer, TokenSequence, rhythm_features, mask


def _features(signal: Any, fn: Any) -> Any:
    return fn(signal, sample_rate=16000, n_bands=2, n_mels=40, window_length=384,
              hop_length=192, quantization_levels=5, slow_ma_ms=200,
              post_smooth_ms=100, legacy_normalize=False, clamp_max=50.0,
              normalize_quantile=0.98)


def _read_wav(path: Path, *, samples: int = MAX_SAMPLES) -> Any:
    import torch
    import torchaudio
    from audiotools import AudioSignal
    wave, rate = torchaudio.load(str(path))
    if wave.numel() == 0 or not bool(torch.isfinite(wave).all()):
        raise ConfigError(f"Invalid TRIA WAV: {path}")
    wave = wave.mean(dim=0, keepdim=True)
    if rate != SAMPLE_RATE:
        wave = torchaudio.functional.resample(wave, rate, SAMPLE_RATE)
    wave = wave[..., :samples]
    if wave.shape[-1] < 512 or float(wave.abs().max()) <= 1e-8:
        raise ConfigError(f"Short or silent TRIA WAV: {path}")
    return AudioSignal(wave.unsqueeze(0), sample_rate=SAMPLE_RATE)


class _LoRALinear:
    @staticmethod
    def wrap(base: Any, rank: int, alpha: int) -> Any:
        import torch
        class LoRALinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base = base
                self.down = torch.nn.Linear(base.in_features, rank, bias=False)
                self.up = torch.nn.Linear(rank, base.out_features, bias=False)
                torch.nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
                torch.nn.init.zeros_(self.up.weight)

            def forward(self, x: Any) -> Any:
                return self.base(x) + self.up(self.down(x)) * (alpha / rank)
        return LoRALinear()


def attach_lora(model: Any, rank: int, alpha: int) -> tuple[str, ...]:
    import torch
    names = []
    for block_idx, block in enumerate(model.backbone.layers):
        for parent, projections, prefix in ((block.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj"), "self_attn"),
                                            (block.mlp.mlp, ("0", "2"), "mlp.mlp")):
            for name in projections:
                module = parent[int(name)] if name.isdigit() else getattr(parent, name)
                if type(module) is not torch.nn.Linear:
                    raise ConfigError("TRIA LoRA projection topology differs from pinned source")
                wrapped = _LoRALinear.wrap(module, rank, alpha)
                if name.isdigit():
                    parent[int(name)] = wrapped
                else:
                    setattr(parent, name, wrapped)
                names.append(f"backbone.layers.{block_idx}.{prefix}.{name}")
    if len(names) != 6 * len(model.backbone.layers) or len(model.backbone.layers) not in (6, 12):
        raise ConfigError("TRIA LoRA target count mismatch")
    return tuple(names)


def _adapter_state(model: Any) -> dict[str, Any]:
    return {name: p.detach().cpu().contiguous() for name, p in model.named_parameters() if p.requires_grad}


def _tensor_record(value: Any) -> dict[str, Any]:
    tensor = value.detach().cpu().contiguous()
    raw = tensor_bytes_for_audit(tensor)
    return {"dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "sha256": hashlib.sha256(raw).hexdigest()}


def _records_digest(records: dict[str, dict[str, Any]]) -> str:
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _training_state_audit(model: Any, tokenizer: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    trainable_names = {name for name, value in model.named_parameters() if value.requires_grad}
    trainable = {name: _tensor_record(value) for name, value in model.named_parameters()
                 if value.requires_grad}
    frozen = {f"model:{name}": _tensor_record(value) for name, value in model.state_dict().items()
              if name not in trainable_names}
    frozen.update({f"tokenizer:{name}": _tensor_record(value)
                   for name, value in tokenizer.state_dict().items()})
    if set(trainable) != trainable_names:
        raise ConfigError("TRIA state dictionary omits trainable tensors")
    return trainable, frozen


def _validate_saved_adapter(directory: Path, expected: dict[str, dict[str, Any]]) -> tuple[int, str]:
    from safetensors.torch import load_file
    path = directory / "adapter.safetensors"
    saved = {name: _tensor_record(value) for name, value in load_file(str(path), device="cpu").items()}
    if saved != expected:
        raise ConfigError("Saved TRIA adapter does not match live post-step tensors")
    with path.open("rb") as stream:
        return len(saved), sha256_stream(stream)


def _save_adapter(model: Any, section: Any, directory: Path, targets: tuple[str, ...]) -> None:
    from safetensors.torch import save_file
    directory.mkdir(parents=True, exist_ok=True)
    release = next((spec for spec in RELEASES.values() if spec[0] == section.variant), None)
    if release is None:
        raise ConfigError("Unknown TRIA release")
    save_file(_adapter_state(model), str(directory / "adapter.safetensors"))
    (directory / "tria.json").write_text(json.dumps({"format": "arrietty-tria-lora-v1",
        "source_commit": SOURCE_COMMIT, "variant": section.variant,
        "model_sha256": release[2], "dac_sha256": DAC_SHA256,
        "rank": section.rank, "alpha": section.alpha, "targets": targets,
        "license": "CC BY-NC-SA 4.0", "objective": "selected-codebook masked CE, full-tensor mean; LoRA fine-tuning, not teacher-student distillation"}), encoding="utf-8")


def _load_adapter(model: Any, path: Path, variant: str = VARIANT) -> None:
    import torch
    from safetensors.torch import load_file
    directory = path if path.is_dir() else path.parent
    meta = json.loads((directory / "tria.json").read_text(encoding="utf-8"))
    release = next((spec for spec in RELEASES.values() if spec[0] == variant), None)
    if release is None or (meta.get("format") != "arrietty-tria-lora-v1" or meta.get("source_commit") != SOURCE_COMMIT or
            meta.get("variant", VARIANT) != variant or
            meta.get("model_sha256") != release[2] or meta.get("dac_sha256") != DAC_SHA256 or
            type(meta.get("rank")) is not int or type(meta.get("alpha")) is not int or
            meta["rank"] < 1 or meta["alpha"] < 1):
        raise ConfigError("TRIA adapter provenance or dimensions mismatch")
    targets = attach_lora(model, meta["rank"], meta["alpha"])
    if tuple(meta.get("targets", ())) != targets:
        raise ConfigError("TRIA adapter targets mismatch")
    state = load_file(str(directory / "adapter.safetensors"), device="cpu")
    expected = dict(model.named_parameters())
    if set(state) != set(_adapter_state(model)) or any(state[k].shape != expected[k].shape or
        state[k].dtype != expected[k].dtype or not bool(torch.isfinite(state[k]).all()) for k in state):
        raise ConfigError("TRIA adapter tensor keys/shape/value mismatch")
    with torch.no_grad():
        for name, value in state.items():
            expected[name].copy_(value)


def masked_codebook_loss(logits: Any, tokens: Any, selected: Any, tokens_mask: Any, lengths: Any) -> Any:
    """Pinned trainer objective; denominator is B * C * T, not mask count."""
    import torch
    n_frames = tokens.shape[-1]
    current = torch.arange(tokens.shape[1], device=tokens.device)[None, :] == selected[:, None]
    valid = torch.arange(n_frames, device=tokens.device)[None, None, :] < lengths[:, None, None]
    loss_mask = current[:, :, None] & ~tokens_mask & valid
    ce = torch.nn.functional.cross_entropy(logits.permute(0, 3, 1, 2), tokens,
                                            reduction="none", label_smoothing=0.1)
    return (ce * loss_mask.float()).mean()


def _cfg_feature_mask(feats_mask: Any, random_draw: float, dropout: float) -> Any:
    """The pinned trainer drops all rhythm features for a sampled CFG example."""
    return feats_mask if random_draw > dropout else feats_mask & False


def _paired_rows(manifest: Path, section: Any) -> list[tuple[Path, Path]]:
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = (section.rhythm_column, section.target_column)
        if reader.fieldnames is None or not set(columns).issubset(reader.fieldnames):
            raise ConfigError("TRIA manifest requires rhythm and target WAV columns")
        rows = [tuple((manifest.parent / row[name]).resolve() for name in columns) for row in reader]
    if not rows or any(not path.is_file() for row in rows for path in row):
        raise ConfigError("TRIA manifest has missing or no paired WAVs")
    return rows


def train_tria(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch
    section = config.tria
    model, tokenizer, _, features, mask = _base(section)
    targets = attach_lora(model, section.rank, section.alpha)
    device = torch.device(config.trainer.device)
    model, tokenizer = model.to(device), tokenizer.to(device)
    model.train()
    tokenizer.eval()
    from arrietty.training.lora_utils import configured_optimizer

    roles = {key: "fast" for key, p in model.named_parameters() if p.requires_grad and key.endswith(".up.weight")}
    optimizer = configured_optimizer(model, config, lr=section.learning_rate, weight_decay=section.weight_decay, role_overrides=roles)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: tuple(model.backbone.layers)):
        rows = _paired_rows(Path(config.dataset.manifest_csv), section)
        trainable_before, frozen_before = _training_state_audit(model, tokenizer)
        cache = None
        if encoder_cache.enabled(config):
            def _tria_encode(row: tuple[Path, Path]) -> tuple[Any, Any]:
                rhythm_path, target_path = row
                rhythm = _read_wav(rhythm_path).to(device)
                target = _read_wav(target_path).to(device)
                encoded_tokens = tokenizer.encode(target).tokens
                encoded_feats = torch.nn.functional.interpolate(
                    _features(rhythm, features), size=encoded_tokens.shape[-1], mode="nearest"
                )
                return encoded_tokens.detach().cpu(), encoded_feats.detach().cpu()

            def _tria_release() -> None:
                if config.trainer.offload_after_precompute:
                    tokenizer.to("cpu")

            cache = encoder_cache.EncoderCache(
                config, rows, _tria_encode, _tria_release, log_event,
                device=device, section=(section.variant, MAX_SAMPLES), rate=SAMPLE_RATE, duration=6.0,
            )
        optimizer_steps = 0
        last_loss = last_grad_norm = last_learning_rate = None
        for step in range(section.max_steps):
            row_idx = step % len(rows)
            if cache is not None:
                tokens, feats = cache.get(row_idx, step // len(rows), step)
                n_frames = tokens.shape[-1]
            else:
                rhythm_path, target_path = rows[row_idx]
                rhythm = _read_wav(rhythm_path).to(device)
                target = _read_wav(target_path).to(device)
                with torch.no_grad():
                    tokens = tokenizer.encode(target).tokens
                    n_frames = tokens.shape[-1]
                    feats = torch.nn.functional.interpolate(_features(rhythm, features), size=n_frames, mode="nearest")
            with torch.no_grad():
                rng = mask.format_seed(section.seed + step)[0]
                proportion = mask.cosine_schedule(torch.tensor([rng.uniform(0, 1)], device=device, dtype=torch.float32))
                selected = torch.tensor([rng.randint(0, 9)], device=device, dtype=torch.long)
                current = mask.get_current_codebook_mask(tokens, selected)
                next_books = mask.get_next_codebooks_mask(tokens, selected)
                lengths = torch.tensor([n_frames], device=device)
                span_keep = mask.get_span_mask(tokens, 0.5, 0.75, section.seed + step, lengths)
                random_keep = mask.get_random_mask(tokens, proportion, section.seed + step)
                tokens_mask = mask.combine_masks(span_keep, current, next_books, random_keep)
                feats_mask = _cfg_feature_mask(~span_keep, float(rng.uniform(0, 1)), section.cfg_dropout)
            logits = model(tokens, feats, selected, tokens_mask, feats_mask, lengths=lengths)
            loss = masked_codebook_loss(logits, tokens, selected, tokens_mask, lengths)
            if not bool(torch.isfinite(loss)) or float(loss.detach()) <= 0:
                raise ConfigError("TRIA objective must be finite and positive")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), config.trainer.max_grad_norm,
                error_if_nonfinite=True)
            active_lr = float(optimizer.param_groups[0]["lr"])
            if not math.isfinite(float(grad_norm)) or float(grad_norm) <= 0:
                raise ConfigError("TRIA produced no finite positive trainable gradient")
            if not math.isfinite(active_lr) or active_lr <= 0:
                raise ConfigError("TRIA optimizer learning rate is not finite and positive")
            optimizer.step()
            optimizer_steps += 1
            optimizer.zero_grad(set_to_none=True)
            last_loss, last_grad_norm, last_learning_rate = float(loss.detach()), float(grad_norm), active_lr
            update_metrics(step + 1, section.max_steps, {"loss": last_loss,
                           "grad_norm": last_grad_norm, "learning_rate": active_lr,
                           "optimizer_steps": optimizer_steps})
        if cache is not None:
            cache.finish()
    trainable_after, frozen_after = _training_state_audit(model, tokenizer)
    if frozen_before != frozen_after:
        raise ConfigError("Frozen TRIA model or DAC state changed during training")
    changed_trainable = sorted(name for name in trainable_before
                               if trainable_before[name] != trainable_after.get(name))
    if not changed_trainable or not any(name.endswith(".up.weight") for name in changed_trainable):
        raise ConfigError("TRIA training did not update a LoRA B tensor")
    adapter_dir = run_dir / "final_adapter"
    _save_adapter(model, section, adapter_dir, targets)
    saved_tensors, saved_sha256 = _validate_saved_adapter(adapter_dir, trainable_after)
    audit_path = adapter_dir / "training_audit.json"
    audit_path.write_text(json.dumps({
        "format_version": 1, "optimizer_steps": optimizer_steps,
        "loss": last_loss, "grad_norm": last_grad_norm, "learning_rate": last_learning_rate,
        "frozen_before_sha256": _records_digest(frozen_before),
        "frozen_after_sha256": _records_digest(frozen_after),
        "frozen_tensors": len(frozen_after),
        "trainable_before_sha256": _records_digest(trainable_before),
        "trainable_after_sha256": _records_digest(trainable_after),
        "trainable_after": trainable_after, "changed_trainable": changed_trainable,
        "saved_adapter_tensors": saved_tensors, "saved_adapter_sha256": saved_sha256,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log_event("info", "tria_train_complete", "TRIA training completed.", {"adapter_path": str(adapter_dir),
              "training_audit": str(audit_path), "optimizer_steps": optimizer_steps,
              "changed_trainable": len(changed_trainable), "frozen_equal": True,
              "saved_adapter_sha256": saved_sha256})


def generate_tria(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch
    import torchaudio
    section = config.tria
    model, tokenizer, TokenSequence, features, _ = _base(section)
    if section.adapter_path is not None:
        adapter_dir = Path(section.adapter_path)
        _load_adapter(model, adapter_dir, section.variant)
        adapter_file = adapter_dir / "adapter.safetensors" if adapter_dir.is_dir() else adapter_dir
        with adapter_file.open("rb") as stream:
            adapter_sha256 = sha256_stream(stream)
        log_event("info", "tria_adapter_loaded", "TRIA adapter loaded for generation.", {"adapter_path": str(adapter_dir),
                  "adapter_sha256": adapter_sha256, "variant": section.variant})
    device = torch.device(config.trainer.device)
    model, tokenizer = freeze_loaded_model(model.to(device).eval()), freeze_loaded_model(tokenizer.to(device).eval())
    prefix_samples = int(section.prefix_duration_seconds * SAMPLE_RATE)
    target_samples = int((section.buffer_duration_seconds - section.prefix_duration_seconds) * SAMPLE_RATE)
    rhythm = _read_wav(Path(section.rhythm_wav), samples=target_samples).to(device)
    timbre = _read_wav(Path(section.timbre_wav), samples=prefix_samples).to(device)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: tuple(model.backbone.layers), mode="generate"), torch.inference_mode():
        rhythm_seq, timbre_seq = tokenizer.encode(rhythm), tokenizer.encode(timbre)
        n_prefix, n_target = timbre_seq.tokens.shape[-1], rhythm_seq.tokens.shape[-1]
        if n_prefix + n_target > 1000:
            raise ConfigError("TRIA prompt exceeds pinned 1000-frame context")
        tokens = torch.cat((timbre_seq.tokens, torch.zeros_like(rhythm_seq.tokens)), dim=-1)
        tokens_mask = torch.zeros_like(tokens, dtype=torch.bool)
        tokens_mask[..., :n_prefix] = True
        rhythm_feats = _features(rhythm, features)
        prefix_feats = torch.zeros_like(torch.nn.functional.interpolate(rhythm_feats, size=n_prefix, mode="nearest"))
        feats = torch.cat((prefix_feats, torch.nn.functional.interpolate(rhythm_feats, size=n_target, mode="nearest")), -1)
        feats_mask = torch.zeros((1, n_prefix + n_target), device=device, dtype=torch.bool)
        feats_mask[:, n_prefix:] = True
        for index in range(section.num_outputs):
            generated = model.inference(tokens, feats, tokens_mask, feats_mask,
                                        top_p=section.top_p, top_k=section.top_k,
                                        temp=section.temperature, mask_temp=section.mask_temperature,
                                        iterations=section.sampling_steps, guidance_scale=section.guidance_scale,
                                        causal_bias=section.causal_bias, seed=section.seed + index)
            sequence = TokenSequence(tokens=generated[..., n_prefix:], extras=dict(rhythm_seq.extras))
            audio = tokenizer.decode(sequence).audio_data[0].detach().cpu()
            if not bool(torch.isfinite(audio).all()) or float(audio.abs().max()) <= 1e-8:
                raise ConfigError("TRIA generated non-finite or silent audio")
            path = Path(section.output_wav) if section.output_wav and section.num_outputs == 1 else run_dir / f"tria-{index + 1}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            torchaudio.save(str(path), audio, SAMPLE_RATE)
            update_metrics(index + 1, section.num_outputs, {"output_path": str(path)})
            log_event("info", "tria_generate_complete", "TRIA audio generation completed.", {"output_path": str(path)})
