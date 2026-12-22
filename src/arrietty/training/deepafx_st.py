"""Narrow DeepAFx-ST Jamendo/autodiff adapter (Adobe Research License, research only)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model, tensor_bytes_for_audit

SOURCE_COMMIT = "d27f7a9fc0601b1247606e9018a7ca3f7bf37f6b"
CHECKPOINT_NAME = "epoch=362-step=1210241-val-jamendo-autodiff.ckpt"
CHECKPOINT_SIZE = 39_438_521
CHECKPOINT_SHA256 = "ac495c725982098046440aef7eb8b2d8401bd4519959a9fd33713c0bed19f143"
SAMPLE_RATE = 24_000
ADAPTER_FILE = "adapter_model.safetensors"


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_sha256(tensor: Any) -> str:

    raw = tensor_bytes_for_audit(tensor)
    return hashlib.sha256(raw).hexdigest()


def _training_state_audit(model: Any) -> dict[str, Any]:
    """Describe trainable and frozen state without retaining tensor copies."""
    trainable_names = {name for name, value in model.named_parameters() if value.requires_grad}
    trainable: dict[str, dict[str, Any]] = {}
    frozen_digest = hashlib.sha256()
    frozen_tensors = 0
    for name, value in model.state_dict().items():
        digest = _tensor_sha256(value)
        item = {"dtype": str(value.dtype), "shape": list(value.shape), "sha256": digest}
        if name in trainable_names:
            trainable[name] = item
        else:
            frozen_digest.update(
                f"{name}\0{value.dtype}\0{tuple(value.shape)}\0{digest}\n".encode()
            )
            frozen_tensors += 1
    if set(trainable) != trainable_names:
        raise ConfigError(
            f"DeepAFx-ST state_dict omits trainable tensors: "
            f"{sorted(trainable_names - set(trainable))[:8]}"
        )
    return {
        "trainable": trainable,
        "frozen_sha256": frozen_digest.hexdigest(),
        "frozen_tensors": frozen_tensors,
    }


def _optimizer_step(optimizer: Any, trainable: list[Any], max_grad_norm: float) -> tuple[float, float]:
    import torch

    norm = torch.nn.utils.clip_grad_norm_(
        trainable, max_grad_norm, error_if_nonfinite=True,
    )
    grad_norm = float(norm)
    learning_rate = float(optimizer.param_groups[0]["lr"])
    if not math.isfinite(grad_norm) or grad_norm <= 0:
        raise ConfigError(f"DeepAFx-ST gradient norm must be finite and positive; got {grad_norm}")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ConfigError(f"DeepAFx-ST learning rate must be finite and positive; got {learning_rate}")
    optimizer.step()
    return grad_norm, learning_rate


def verify_assets(section: Any) -> tuple[Path, Path, str]:
    """Refuse mutable source, alternative variants, or a checkpoint without an audited digest."""
    source = Path(section.source_path) if section.source_path else None
    checkpoint = Path(section.checkpoint_path) if section.checkpoint_path else None
    manifest_path = Path(section.asset_manifest) if getattr(section, "asset_manifest", None) else None
    if source is None or not (source / ".git").exists() or not (source / "deepafx_st/system.py").is_file():
        raise ConfigError("deepafx_st.source_path must be the pinned upstream Git checkout")
    revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
                            capture_output=True, text=True, check=False)
    if revision.returncode or revision.stdout.strip() != SOURCE_COMMIT or status.returncode or status.stdout.strip():
        raise ConfigError("DeepAFx-ST source revision or tracked files differ from the official pin")
    if checkpoint is None or checkpoint.name != CHECKPOINT_NAME or not checkpoint.is_file() or checkpoint.stat().st_size != CHECKPOINT_SIZE:
        raise ConfigError("Expected the 39,438,521-byte Jamendo autodiff Lightning checkpoint")
    if manifest_path is None or not manifest_path.is_file():
        raise ConfigError("deepafx_st.asset_manifest must name an audited digest manifest")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError("Invalid DeepAFx-ST asset manifest") from exc
    sha = _digest(checkpoint)
    if (manifest.get("source_commit") != SOURCE_COMMIT or
            manifest["checkpoint"].get("size") != CHECKPOINT_SIZE or
            manifest["checkpoint"].get("sha256") != sha or sha != CHECKPOINT_SHA256):
        raise ConfigError("DeepAFx-ST checkpoint digest/variant mismatch")
    return source, checkpoint, sha


@contextmanager
def _upstream(source: Path):
    # Keep this checkout's generic imports out of other backends' module cache.
    old = {key: value for key, value in sys.modules.items() if key == "deepafx_st" or key.startswith("deepafx_st.")}
    for key in old:
        del sys.modules[key]
    sys.path.insert(0, str(source))
    try:
        yield
    finally:
        sys.path.remove(str(source))
        for key in tuple(sys.modules):
            if key == "deepafx_st" or key.startswith("deepafx_st."):
                del sys.modules[key]
        sys.modules.update(old)


def _load_system(source: Path, checkpoint: Path, device: Any):
    import torch

    try:
        # The checkpoint embeds this enum in hparams. A local value-only enum
        # avoids importing upstream utility dependencies during safe inspection.
        DSPMode = Enum("DSPMode", {"NONE": "none", "TRAIN_INFER": "train_infer", "INFER": "infer"})
        with torch.serialization.safe_globals([(DSPMode, "deepafx_st.utils.DSPMode")]):
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ConfigError("DeepAFx-ST checkpoint is not restricted-loadable; unsafe pickle is forbidden") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("hyper_parameters"), dict):
        raise ConfigError("DeepAFx-ST Lightning checkpoint lacks safe hyperparameters")
    state = payload.get("state_dict")
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) and isinstance(v, torch.Tensor)
                                                         for k, v in state.items()):
        raise ConfigError("DeepAFx-ST checkpoint lacks a tensor-only state dictionary")
    params = dict(payload["hyper_parameters"])
    if (params.get("processor_model") != "autodiff" or params.get("sample_rate") != SAMPLE_RATE or
            params.get("dsp_sample_rate", SAMPLE_RATE) != SAMPLE_RATE or
            params.get("encoder_model") != "efficient_net"):
        raise ConfigError("DeepAFx-ST checkpoint is not the 24 kHz Jamendo autodiff architecture")
    with _upstream(source):
        from deepafx_st.system import System

        model = System(**params)
        model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model


def _attach_lora(model: Any, rank: int, alpha: float):
    from torch import nn

    if not 1 <= rank <= 64 or not math.isfinite(alpha) or alpha <= 0:
        raise ConfigError("DeepAFx-ST LoRA rank/alpha outside bounded range")
    for param in model.parameters():
        param.requires_grad_(False)

    class LinearLoRA(nn.Module):
        def __init__(self, base: nn.Linear):
            super().__init__()
            self.base = base
            self.down = nn.Linear(base.in_features, rank, bias=False)
            self.up = nn.Linear(rank, base.out_features, bias=False)
            nn.init.normal_(self.down.weight, std=1 / rank)
            nn.init.zeros_(self.up.weight)

        def forward(self, x):
            return self.base(x) + self.up(self.down(x)) * (alpha / rank)

    targets = [(name, layer) for name, layer in model.controller.named_modules() if isinstance(layer, nn.Linear)]
    if len(targets) != 3 or {name for name, _ in targets} != {"mlp.0", "mlp.2", "mlp.4"}:
        raise ConfigError("DeepAFx-ST controller Linear topology differs from pinned architecture")
    for name, layer in targets:
        model.controller.mlp[int(name.split(".")[1])] = LinearLoRA(layer)
    return tuple(name for name, _ in targets)


def _lora_state(model: Any) -> dict[str, Any]:
    return {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()
            if key.startswith("controller.") and (".down.weight" in key or ".up.weight" in key)}


def _read_wav(path: Path, *, max_samples: int = SAMPLE_RATE * 12):
    import torch
    import torchaudio

    wave, sr = torchaudio.load(str(path))
    if wave.numel() == 0 or not torch.isfinite(wave).all():
        raise ConfigError(f"Invalid or empty WAV: {path}")
    wave = wave[:1]
    if sr != SAMPLE_RATE:
        wave = torchaudio.functional.resample(wave, sr, SAMPLE_RATE)
    wave = wave[:, :max_samples]
    peak = wave.abs().max()
    if peak <= 1e-8:
        raise ConfigError(f"Silent WAV: {path}")
    return wave / peak * (10 ** (-12 / 20))


def _pairs(manifest_path: Path):
    """One clean recording per row; source and reference are disjoint halves of it."""
    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["recording_wav_path"]:
            raise ConfigError("DeepAFx-ST paired manifest must have only recording_wav_path")
        files = [(manifest_path.parent / row["recording_wav_path"]).resolve() for row in reader]
    if not files or any(not path.is_file() for path in files):
        raise ConfigError("DeepAFx-ST paired manifest must reference local clean WAV recordings")
    return files


def _paired_example(path: Path, *, samples: int = 131072):
    """Aligned source/target A and reference B sharing target EQ/dynamics."""
    import torch

    wave = _read_wav(path, max_samples=samples * 2)
    if wave.shape[-1] < samples * 2:
        raise ConfigError("Paired recording needs two disjoint 24 kHz analysis halves")
    clean_a, clean_b = wave[:, :samples], wave[:, samples:2 * samples]
    # Independent source and target effects; target EQ is shared across halves.
    def parameters():
        return (float(torch.empty(()).uniform_(300, 6000)),
                float(torch.empty(()).uniform_(250, 1800)),
                float(torch.empty(()).uniform_(0.35, 0.7)))

    def corrupt(x, effect):
        spectrum = torch.fft.rfft(x)
        hz = torch.fft.rfftfreq(x.shape[-1], 1 / SAMPLE_RATE)
        centre, width, depth = effect
        response = 1 - depth * torch.exp(-0.5 * ((hz - centre) / width).square())
        return torch.fft.irfft(spectrum * response, n=x.shape[-1])
    def dynamics(x, threshold, ratio):
        magnitude = x.abs()
        processed = torch.where(magnitude > threshold,
                                threshold * (magnitude / threshold).pow(1 / ratio), magnitude)
        return x.sign() * processed

    source_effect, target_effect = parameters(), parameters()
    threshold = float(torch.empty(()).uniform_(0.05, 0.2))
    ratio = float(torch.empty(()).uniform_(1.5, 4.0))
    source = corrupt(clean_a, source_effect)
    target_a = dynamics(corrupt(clean_a, target_effect), threshold, ratio)
    target_b = dynamics(corrupt(clean_b, target_effect), threshold, ratio)
    return source.unsqueeze(0), target_b.unsqueeze(0), target_a.unsqueeze(0)


def _validate_training_options(config: Any) -> None:
    trainer = config.trainer
    supported_defaults = {
        "batch_size": 1, "gradient_accumulation": 1, "epochs": 1,
        "precision": "fp32", "gradient_checkpointing": False,
        "optimizer_type": "adamw", "num_workers": 0, "resume_from": None,
        "phase_offload_mode": "none",
        "block_swap_count": 0, "precompute_vae_latents": False,
        "precompute_conditioning_embeddings": False, "offload_encoder": False,
    }
    for key, expected in supported_defaults.items():
        if getattr(trainer, key, expected) != expected:
            raise ConfigError(f"DeepAFx-ST does not support trainer.{key}={getattr(trainer, key)!r}")
    if getattr(trainer, "scheduler_type", "constant") not in ("constant", "cosine"):
        raise ConfigError("DeepAFx-ST supports constant or cosine learning-rate schedule")
    if getattr(config.lora, "dropout", 0.0) != 0.0 or getattr(config.lora, "bias", "none") != "none":
        raise ConfigError("DeepAFx-ST controller LoRA requires dropout=0 and bias=none")
    if getattr(config.lora, "target_modules", ["controller"]) != ["controller"]:
        raise ConfigError("DeepAFx-ST adapts exactly the three controller Linear projections")


def train_deepafx_st(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch
    from safetensors.torch import load_file, save_file

    section = config.deepafx_st
    _validate_training_options(config)
    source, checkpoint, sha = verify_assets(section)
    files = _pairs(Path(section.paired_manifest_csv))
    device = torch.device(config.trainer.device)
    model = _load_system(source, checkpoint, device)
    targets = _attach_lora(model, config.lora.rank, config.lora.alpha)
    model.to(device)
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        trainable = [p for p in model.parameters() if p.requires_grad]
        state_before = _training_state_audit(model)
        from arrietty.training.lora_utils import configured_optimizer

        roles = {key: "fast" for key, p in model.named_parameters() if p.requires_grad and key.endswith(".up.weight")}
        opt = configured_optimizer(model, config, role_overrides=roles)
        max_steps = section.max_steps
        if not 1 <= max_steps <= 10000:
            raise ConfigError("DeepAFx-ST max_steps must be between 1 and 10000")
        torch.manual_seed(0)
        warmup = int(getattr(config.trainer, "warmup_steps", 0))
        if warmup < 0 or warmup > max_steps:
            raise ConfigError("DeepAFx-ST warmup_steps must be between 0 and max_steps")
        schedule = getattr(config.trainer, "scheduler_type", "constant")
        if schedule == "cosine" or warmup:
            def scale(step: int) -> float:
                if step < warmup:
                    return (step + 1) / max(1, warmup)
                if schedule == "constant":
                    return 1.0
                progress = (step - warmup) / max(1, max_steps - warmup)
                return 0.5 * (1 + math.cos(math.pi * progress))
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, scale)
        else:
            scheduler = None
        losses = []
        for step in range(max_steps):
            x, ref, target = _paired_example(files[step % len(files)])
            x, ref, target = x.to(device), ref.to(device), target.to(device)
            prediction, _, _ = model(x, ref)
            # Honor the released Jamendo checkpoint's MR-STFT + L1 reconstruction
            # objective and its stored weights (typically 1 and 100 respectively).
            loss = sum(float(weight) * model.recon_losses[name](prediction, target)
                       for name, weight in zip(model.hparams.recon_losses,
                                               model.hparams.recon_loss_weights, strict=True))
            if not torch.isfinite(loss):
                raise ConfigError("DeepAFx-ST non-finite paired reconstruction loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm, learning_rate = _optimizer_step(
                opt, trainable, float(getattr(config.trainer, "max_grad_norm", 1.0))
            )
            if scheduler is not None:
                scheduler.step()
            losses.append(float(loss.detach()))
            update_metrics(step + 1, max_steps, {
                "loss": losses[-1], "grad_norm": grad_norm,
                "learning_rate": learning_rate, "optimizer_steps": step + 1,
            })
    state_after = _training_state_audit(model)
    changed_trainable = sorted(
        name for name, item in state_after["trainable"].items()
        if state_before["trainable"].get(name) != item
    )
    if state_before["frozen_sha256"] != state_after["frozen_sha256"]:
        raise ConfigError("DeepAFx-ST training changed frozen base state")
    if not any(".up.weight" in name for name in changed_trainable):
        raise ConfigError("DeepAFx-ST training did not update a controller LoRA up projection")
    adapter_dir = run_dir / "final_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_file(_lora_state(model), str(adapter_dir / ADAPTER_FILE))
    saved_state = load_file(str(adapter_dir / ADAPTER_FILE), device="cpu")
    if set(saved_state) != set(state_after["trainable"]):
        raise ConfigError("DeepAFx-ST saved adapter keys differ from live trainable state")
    for name, value in saved_state.items():
        expected = state_after["trainable"][name]
        if (str(value.dtype) != expected["dtype"] or list(value.shape) != expected["shape"] or
                _tensor_sha256(value) != expected["sha256"]):
            raise ConfigError(f"DeepAFx-ST saved adapter tensor differs from live state: {name}")
    # A redistributed derivative must carry the Adobe Research License text.
    shutil.copyfile(source / "LICENSE", adapter_dir / "LICENSE")
    (adapter_dir / "adapter_config.json").write_text(json.dumps({
        "format": "arrietty-deepafx-st-jamendo-autodiff-lora-v1", "source_commit": SOURCE_COMMIT,
        "checkpoint_sha256": sha, "checkpoint_size": CHECKPOINT_SIZE, "targets": targets,
        "rank": config.lora.rank, "alpha": config.lora.alpha, "sample_rate": SAMPLE_RATE,
        "non_commercial": True, "license": "Adobe Research License (noncommercial research only)",
        "license_file": "LICENSE", "training_objective": "checkpoint-mrstft-and-l1",
        "loss_first": losses[0], "loss_last": losses[-1],
    }, indent=2), encoding="utf-8")
    audit_path = adapter_dir / "training_audit.json"
    audit_path.write_text(json.dumps({
        "format_version": 1, "optimizer_steps": max_steps,
        "frozen_before_sha256": state_before["frozen_sha256"],
        "frozen_after_sha256": state_after["frozen_sha256"],
        "frozen_tensors": state_after["frozen_tensors"],
        "trainable_before": state_before["trainable"],
        "trainable_after": state_after["trainable"],
        "changed_trainable": changed_trainable,
        "saved_adapter_sha256": _digest(adapter_dir / ADAPTER_FILE),
    }, indent=2), encoding="utf-8")
    log_event("info", "deepafx_st_train_complete", "DeepAFx-ST training completed.", {
        "steps": max_steps, "loss": losses[-1], "loss_first": losses[0],
        "adapter": str(adapter_dir.resolve()),
        "training_audit": str(audit_path.resolve()), "changed_trainable": len(changed_trainable),
        "frozen_equal": True,
    })


def generate_deepafx_st(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch
    import torchaudio
    from safetensors.torch import load_file

    section = config.deepafx_st
    source, checkpoint, sha = verify_assets(section)
    if not section.source_wav_path or not section.reference_wav_path:
        raise ConfigError("DeepAFx-ST inference requires distinct source_wav_path and reference_wav_path")
    source_wav = Path(section.source_wav_path)
    reference_wav = Path(section.reference_wav_path)
    if source_wav.resolve() == reference_wav.resolve():
        raise ConfigError("DeepAFx-ST source and reference WAV ports must be distinct")
    device = torch.device(config.trainer.device)
    model = _load_system(source, checkpoint, device)
    adapter_binding = None
    if section.adapter_path is not None:
        adapter = Path(section.adapter_path)
        adapter_dir = adapter if adapter.is_dir() else adapter.parent
        try:
            metadata = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError("Missing or invalid DeepAFx-ST adapter metadata") from exc
        if (metadata.get("format") != "arrietty-deepafx-st-jamendo-autodiff-lora-v1" or
                metadata.get("source_commit") != SOURCE_COMMIT or metadata.get("checkpoint_sha256") != sha or
                metadata.get("non_commercial") is not True):
            raise ConfigError("DeepAFx-ST adapter provenance mismatch")
        _attach_lora(model, metadata["rank"], metadata["alpha"])
        weights = load_file(str(adapter_dir / ADAPTER_FILE), device="cpu")
        if set(weights) != set(_lora_state(model)):
            raise ConfigError("DeepAFx-ST adapter target keys mismatch")
        model.load_state_dict(weights, strict=False)
        adapter_binding = {
            "path": str(adapter_dir.resolve()),
            "sha256": _digest(adapter_dir / ADAPTER_FILE),
        }
    freeze_loaded_model(model.to(device).eval())
    x = _read_wav(source_wav, max_samples=SAMPLE_RATE * 5).unsqueeze(0).to(device)
    ref = _read_wav(reference_wav, max_samples=SAMPLE_RATE * 5).unsqueeze(0).to(device)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"), torch.no_grad():
        output, _, _ = model(x, ref)
    if not torch.isfinite(output).all():
        raise ConfigError("DeepAFx-ST inference produced non-finite audio")
    destination = Path(section.output_path) if section.output_path else run_dir / "deepafx_st.wav"
    destination.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(destination), output[0].cpu(), SAMPLE_RATE)
    update_metrics(1, 1, {"output_path": str(destination), "sample_rate": SAMPLE_RATE})
    log_event("info", "deepafx_st_generate_complete", "DeepAFx-ST generation completed.", {
        "output_path": str(destination), "adapter": adapter_binding,
    })
