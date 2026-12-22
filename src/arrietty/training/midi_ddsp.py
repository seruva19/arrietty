"""Trainer and MIDI synthesis for MIDI-DDSP (magenta/midi-ddsp restated in PyTorch).

Training follows `train_midi_ddsp.sh` with `--restore_path` at the release:

1. `train_synthesis_generator.py`, DDSP Inference phase (`train_synth_coder_first`, `midi_ddsp.synth_coder_steps`):
   the synth coder and the reverbs train on the multi-scale spectral loss between each 4 s window and its
   re-synthesis; batch-norm uses batch statistics. Not upstream: when the phase ends, the batch norms' running
   statistics are recomputed as a cumulative average over the training windows (no gradients, dropout off), because
   Keras's momentum 0.99 leaves them far behind the new data after a short fine-tune, and every later use of the synth
   coder (frozen targets, the Expression Generator's controls, evaluation, generation) reads them. Upstream's 5000-step
   phase converges them by itself; the adapter records the eval-mode loss before and after recalibration.
2. Same script, Synthesis Generator phase: `freeze_synth_coder()` (DDSP Inference and reverbs frozen, so their batch
   norms use moving statistics while their dropout stays active, as Keras does for `trainable=False` layers). The
   frozen synth coder's parameters give the note expression controls and the f0 targets; the Synthesis Generator is
   teacher-forced (input dropout 0.5, GRU dropout 0.5) and trained on `ReconLossGroup(midi_audio_loss=True,
   synth_params_loss=False)`: f0 cross-entropy + spectral loss of its own re-synthesis (ground-truth f0), plus the GAN
   (`GANLossHelper`: least-squares generator loss + 10 x feature matching; discriminator Adam 1e-4, fresh).
   One Adam(ExponentialDecay(lr, 1000, 0.99)) serves both phases, gradients clipped to global norm 2.5.
3. `dump_expression_generator_dataset.py` + `train_expression_generator.py`: per-note controls extracted by the
   fine-tuned synth coder over each whole training piece, 64-note segments (hop 1), a piece cycled per batch element,
   transposition in [-3, 3] and time stretch in {0.9 ... 1.1} per batch; MSE on the teacher-forced raw output; Adam
   1e-4 with the same decay, clip 1.0.

Generation is `synthesize_mono_midi`: notes -> `note_list_to_sequence` -> Expression Generator (autoregressive) ->
controls clipped to [0, 1] -> frames -> Synthesis Generator (f0 sampled top-p 0.95, angular cumsum) -> reverb.
"""

from __future__ import annotations

import json
import hashlib
import os
import random
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.midi_ddsp import (
    DISC_LEARNING_RATE,
    EXPRESSION_CLIP,
    EXPRESSION_LEARNING_RATE,
    INSTRUMENTS,
    LR_DECAY_RATE,
    LR_DECAY_STEPS,
    SAMPLE_RATE,
)
from arrietty.assets.midi_ddsp import ARCHIVE_PIN, ARCHIVE_URL, CODE, EXPRESSION_FILE, SYNTHESIS_FILE, variant_dir

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
TRAINING_STATE_FILE = "training_state.json"
TRAINING_TENSORS_FILE = "training_state.safetensors"
TRAINING_STATE_SCHEMA = 1
FIXED_EXAMPLES = 8
TERMS = "Apache-2.0 code (magenta/midi-ddsp); the release weights have no licence file of their own and were trained on URMP (no licence stated)"
MIDI_DDSP_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def _enable_strict_determinism(torch_module: Any, device: Any) -> None:
    """Enable the strict CUDA determinism policy needed for checkpoint resume."""
    if device.type != "cuda":
        return
    actual = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if actual != MIDI_DDSP_CUBLAS_WORKSPACE_CONFIG:
        raise ConfigError(
            "MIDI-DDSP CUDA training requires CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization; "
            "launch it through the Arrietty managed backend worker"
        )
    torch_module.use_deterministic_algorithms(True, warn_only=False)
    torch_module.backends.cudnn.deterministic = True
    torch_module.backends.cudnn.benchmark = False


def _finite_grad_norm(parameters: list[Any], *, clip_norm: float | None, label: str) -> float:
    """Return the actual pre-clip global norm and reject non-finite gradients.

    A zero norm is legitimate and is reported as such. An absent gradient set is a
    trainer error because no optimizer update could occur at that boundary.
    """
    import torch

    grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not grads:
        raise ConfigError(f"MIDI-DDSP {label} produced no gradients")
    norm = torch.sqrt(sum((gradient.float() ** 2).sum() for gradient in grads))
    if not torch.isfinite(norm) or any(not torch.isfinite(gradient).all() for gradient in grads):
        raise ConfigError(f"MIDI-DDSP {label} gradients are not finite")
    value = float(norm)
    if clip_norm is not None and clip_norm > 0:
        scale = clip_norm / max(value, clip_norm)
        for gradient in grads:
            gradient.mul_(scale)
    return value


def _file_identity(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "size": path.stat().st_size, "sha256": digest.hexdigest()}


def _release_identity(root: Path, variant: str) -> dict[str, Any]:
    from arrietty.assets.midi_ddsp import HPARAMS_FILE, MEMBERS

    target = variant_dir(root, variant)
    provenance_path = target / "PROVENANCE.json"
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"MIDI-DDSP release provenance is missing or invalid: {exc}") from exc
    expected_members = {name: {"size": size, "sha256": sha} for name, (size, sha) in MEMBERS.items()}
    if (provenance.get("variant") != variant or
            provenance.get("archive") != {"url": ARCHIVE_URL, "size": ARCHIVE_PIN[0], "sha256": ARCHIVE_PIN[1]} or
            provenance.get("code") != {"repo": CODE[0], "commit": CODE[1]} or
            provenance.get("members") != expected_members or provenance.get("read_without_tensorflow") is not True):
        raise ConfigError("MIDI-DDSP release provenance does not match the pinned archive and conversion contract")
    try:
        files = {name: _file_identity(target / name) for name in (SYNTHESIS_FILE, EXPRESSION_FILE, HPARAMS_FILE)}
    except OSError as exc:
        raise ConfigError(f"MIDI-DDSP converted release file is missing or unreadable: {exc}") from exc
    recorded = provenance.get("converted_files")
    comparable = {name: {"size": value["size"], "sha256": value["sha256"]} for name, value in files.items()}
    if recorded != comparable:
        raise ConfigError("MIDI-DDSP converted release files do not match their provisioned digests")
    return {"provenance": _file_identity(provenance_path), "files": files}


def _dataset_identity(config: RunConfig, rows: list[dict[str, Any]]) -> dict[str, Any]:
    manifest = Path(config.dataset.manifest_csv).resolve()
    manifest_file = _file_identity(manifest)
    # The runtime canonicalizer writes byte-identical absolute rows to each run's
    # transient dataset.resolved.csv. Bind its bytes, while row identities below
    # retain the stable resolved source paths and contents across fresh workers.
    return {"manifest": {"size": manifest_file["size"], "sha256": manifest_file["sha256"]},
            "rows": [{"index": index, "audio": _file_identity(row["audio"]), "midi": _file_identity(row["midi"]),
                      "instrument_id": row["instrument_id"]} for index, row in enumerate(rows)]}


def _checkpoint_identity(config: RunConfig, *, steps: int, coder_steps: int,
                         dataset: dict[str, Any], release: dict[str, Any], device_type: str) -> dict[str, Any]:
    section = config.midi_ddsp
    return {
        "backend": "midi_ddsp", "variant": config.trainer.model_variant,
        "archive_sha256": ARCHIVE_PIN[1], "release": release, "device_type": device_type,
        "steps": steps, "synth_coder_steps": coder_steps,
        "expression_steps": section.expression_steps, "use_gan": section.use_gan,
        "batch_size": max(1, config.trainer.batch_size), "learning_rate": config.trainer.learning_rate,
        "max_grad_norm": config.trainer.max_grad_norm, "expression_batch_size": section.expression_batch_size,
        "seed": config.eval.seed, **dataset,
    }


def _type_exact_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return (set(left) == set(right) and
                all(_type_exact_equal(left[key], right[key]) for key in left))
    if isinstance(left, list):
        return len(left) == len(right) and all(_type_exact_equal(a, b) for a, b in zip(left, right))
    return left == right


def _save_training_checkpoint(path: Path, *, identity: dict[str, Any], main_step: int,
                              expression_step: int, sg: Any, eg: Any, disc: Any, optimizer: Any,
                              disc_optimizer: Any, expression_optimizer: Any | None, phase: str,
                              adapter_config: dict[str, Any] | None = None) -> None:
    import torch
    from safetensors.torch import save_file

    if path.exists():
        raise ConfigError(f"MIDI-DDSP refuses to overwrite an existing training checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    staging.mkdir()
    state_id = uuid.uuid4().hex
    tensors: dict[str, Any] = {}
    for prefix, state in (("synthesis", sg.state_dict()), ("expression", eg.state_dict()),
                          ("discriminator", disc.state_dict()), ("main_optimizer", optimizer.slots()),
                          ("discriminator_optimizer", disc_optimizer.slots())):
        tensors.update({f"{prefix}.{key}": value.detach().cpu().contiguous() for key, value in state.items()})
    if expression_optimizer is not None:
        tensors.update({f"expression_optimizer.{key}": value.detach().cpu().contiguous()
                        for key, value in expression_optimizer.slots().items()})
    tensors["rng.cpu"] = torch.random.get_rng_state().cpu().contiguous()
    device = next(sg.parameters()).device
    if device.type == "cuda":
        tensors["rng.cuda"] = torch.cuda.get_rng_state(device).cpu().contiguous()
    tensor_path = staging / TRAINING_TENSORS_FILE
    save_file(tensors, str(tensor_path), metadata={"format": "midi-ddsp-training-state-v1", "state_id": state_id})
    payload = {
        "schema_version": TRAINING_STATE_SCHEMA, "state_id": state_id,
        "tensor_sha256": _file_identity(tensor_path)["sha256"], "identity": identity,
        "phase": phase, "main_step": main_step, "expression_step": expression_step,
        "optimizer_iterations": optimizer.iterations, "discriminator_optimizer_iterations": disc_optimizer.iterations,
        "expression_optimizer_iterations": expression_optimizer.iterations if expression_optimizer is not None else 0,
    }
    (staging / TRAINING_STATE_FILE).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if adapter_config is not None:
        save_file({k: v.detach().float().cpu().contiguous() for k, v in sg.state_dict().items()},
                  str(staging / ADAPTER_FILE), metadata={"format": "midi-ddsp-synthesis-generator"})
        save_file({k: v.detach().float().cpu().contiguous() for k, v in eg.state_dict().items()},
                  str(staging / EXPRESSION_FILE), metadata={"format": "midi-ddsp-expression-generator"})
        (staging / ADAPTER_CONFIG).write_text(json.dumps(adapter_config, indent=2), encoding="utf-8")
    try:
        os.replace(staging, path)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _load_training_checkpoint(path: Path, *, identity: dict[str, Any], steps: int, coder_steps: int, sg: Any, eg: Any,
                              disc: Any, optimizer: Any, disc_optimizer: Any, expression_optimizer: Any | None,
                              device: Any) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    root = path if path.is_dir() else path.parent
    metadata_path, tensors_path = root / TRAINING_STATE_FILE, root / TRAINING_TENSORS_FILE
    if not metadata_path.is_file() or not tensors_path.is_file():
        raise ConfigError(f"MIDI-DDSP resume checkpoint must contain {TRAINING_STATE_FILE} and {TRAINING_TENSORS_FILE}: {root}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"MIDI-DDSP resume metadata is invalid: {exc}") from exc
    exact_metadata = {"schema_version", "state_id", "tensor_sha256", "identity", "phase", "main_step", "expression_step",
                      "optimizer_iterations", "discriminator_optimizer_iterations", "expression_optimizer_iterations"}
    if set(metadata) != exact_metadata or metadata.get("schema_version") != TRAINING_STATE_SCHEMA:
        raise ConfigError(f"Unsupported MIDI-DDSP training-state schema: {metadata.get('schema_version')}")
    hexdigits = set("0123456789abcdef")
    if (not isinstance(metadata.get("state_id"), str) or len(metadata["state_id"]) != 32 or
            set(metadata["state_id"]) - hexdigits or not isinstance(metadata.get("tensor_sha256"), str) or
            len(metadata["tensor_sha256"]) != 64 or set(metadata["tensor_sha256"]) - hexdigits):
        raise ConfigError("MIDI-DDSP resume checkpoint has invalid state identifiers")
    if not _type_exact_equal(metadata.get("identity"), identity):
        raise ConfigError("MIDI-DDSP resume checkpoint does not match the current variant, assets, data, seed, or phase configuration")
    main_step, expression_step = metadata.get("main_step"), metadata.get("expression_step")
    if (not isinstance(main_step, int) or isinstance(main_step, bool) or not 0 <= main_step <= steps or
            not isinstance(expression_step, int) or isinstance(expression_step, bool) or
            not 0 <= expression_step <= identity["expression_steps"] or (expression_step and main_step != steps)):
        raise ConfigError("MIDI-DDSP resume checkpoint has inconsistent phase progress")
    iteration_keys = ("optimizer_iterations", "discriminator_optimizer_iterations", "expression_optimizer_iterations")
    if any(not isinstance(metadata.get(key), int) or isinstance(metadata[key], bool) or metadata[key] < 0
           for key in iteration_keys):
        raise ConfigError("MIDI-DDSP resume optimizer iterations must be nonnegative integers")
    valid_phases = {"synth_coder", "synthesis_generator", "expression_generator", "complete"}
    phase = metadata.get("phase")
    if phase not in valid_phases:
        raise ConfigError("MIDI-DDSP resume checkpoint has an invalid phase label")
    phase_consistent = (
        (phase == "synth_coder" and expression_step == 0 and main_step <= coder_steps) or
        (phase == "synthesis_generator" and expression_step == 0 and coder_steps <= main_step <= steps) or
        (phase == "expression_generator" and main_step == steps and 0 < expression_step <= identity["expression_steps"]) or
        (phase == "complete" and main_step == steps and expression_step == identity["expression_steps"])
    )
    if not phase_consistent:
        raise ConfigError("MIDI-DDSP resume checkpoint phase label disagrees with its progress")
    if _file_identity(tensors_path)["sha256"] != metadata["tensor_sha256"]:
        raise ConfigError("MIDI-DDSP resume tensor file digest does not match its metadata")
    try:
        with safe_open(str(tensors_path), framework="pt", device="cpu") as handle:
            tensor_metadata = handle.metadata() or {}
        if tensor_metadata != {"format": "midi-ddsp-training-state-v1", "state_id": metadata["state_id"]}:
            raise ConfigError("MIDI-DDSP resume JSON and safetensors state identifiers do not match")
        state = load_file(str(tensors_path), device="cpu")
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"MIDI-DDSP resume tensor file is invalid: {exc}") from exc
    if any(not torch.isfinite(value).all() for key, value in state.items() if not key.startswith("rng.")):
        raise ConfigError("MIDI-DDSP resume checkpoint contains non-finite model or optimizer tensors")
    def group(prefix: str) -> dict[str, Any]:
        marker = prefix + "."
        return {key[len(marker):]: value for key, value in state.items() if key.startswith(marker)}
    model_states: dict[str, dict[str, Any]] = {}
    for label, model in (("synthesis", sg), ("expression", eg), ("discriminator", disc)):
        current = model.state_dict()
        candidate = group(label)
        if set(candidate) != set(current) or any(candidate[key].shape != value.shape or candidate[key].dtype != value.dtype
                                                for key, value in current.items()):
            raise ConfigError(f"MIDI-DDSP resume {label} tensor keys, shapes, or dtypes do not match the current model")
        model_states[label] = candidate
    main_slots, discriminator_slots = group("main_optimizer"), group("discriminator_optimizer")
    main_template, discriminator_template = optimizer.slots(), disc_optimizer.slots()
    if (set(main_slots) != set(main_template) or set(discriminator_slots) != set(discriminator_template) or
            any(main_slots[key].shape != value.shape or main_slots[key].dtype != value.dtype
                for key, value in main_template.items()) or
            any(discriminator_slots[key].shape != value.shape or discriminator_slots[key].dtype != value.dtype
                for key, value in discriminator_template.items())):
        raise ConfigError("MIDI-DDSP resume optimizer tensor keys do not exactly match the current optimizers")
    if metadata["optimizer_iterations"] != main_step:
        raise ConfigError("MIDI-DDSP resume main optimizer iteration does not equal main phase progress")
    expected_disc = max(0, main_step - coder_steps) if identity["use_gan"] else 0
    if metadata["discriminator_optimizer_iterations"] != expected_disc:
        raise ConfigError("MIDI-DDSP resume discriminator optimizer iteration does not match GAN phase progress")
    expression_iterations = metadata.get("expression_optimizer_iterations")
    if (not isinstance(expression_iterations, int) or isinstance(expression_iterations, bool) or
            expression_iterations != expression_step):
        raise ConfigError("MIDI-DDSP resume expression optimizer iteration does not match expression phase progress")
    expected_prefixes = {"synthesis", "expression", "discriminator", "main_optimizer", "discriminator_optimizer"}
    if expression_step:
        expected_prefixes.add("expression_optimizer")
    actual_prefixes = {key.split(".", 1)[0] for key in state if not key.startswith("rng.")}
    if actual_prefixes != expected_prefixes:
        raise ConfigError("MIDI-DDSP resume checkpoint contains missing or unexpected tensor groups")
    expression_slots = group("expression_optimizer")
    if expression_step:
        if expression_optimizer is None:
            raise ConfigError("MIDI-DDSP resume checkpoint requires an Expression Generator optimizer")
        expression_template = expression_optimizer.slots()
        if (set(expression_slots) != set(expression_template) or
                any(expression_slots[key].shape != value.shape or expression_slots[key].dtype != value.dtype
                    for key, value in expression_template.items())):
            raise ConfigError("MIDI-DDSP resume expression optimizer tensors do not exactly match the current optimizer")
    expected_rng = {"rng.cpu", "rng.cuda"} if device.type == "cuda" else {"rng.cpu"}
    actual_rng = {key for key in state if key.startswith("rng.")}
    if actual_rng != expected_rng:
        raise ConfigError("MIDI-DDSP resume checkpoint RNG tensor set does not match the current device type")
    cpu_template = torch.random.get_rng_state()
    if state["rng.cpu"].dtype != torch.uint8 or state["rng.cpu"].shape != cpu_template.shape:
        raise ConfigError("MIDI-DDSP resume CPU RNG tensor has the wrong dtype or length")
    try:
        cpu_probe = torch.Generator(device="cpu")
        cpu_probe.set_state(state["rng.cpu"])
    except (RuntimeError, ValueError, TypeError) as exc:
        raise ConfigError(f"MIDI-DDSP resume CPU RNG state is invalid: {exc}") from exc
    if device.type == "cuda":
        cuda_template = torch.cuda.get_rng_state(device)
        if state["rng.cuda"].dtype != torch.uint8 or state["rng.cuda"].shape != cuda_template.shape:
            raise ConfigError("MIDI-DDSP resume CUDA RNG tensor has the wrong dtype or length")
        try:
            cuda_probe = torch.Generator(device=device)
            cuda_probe.set_state(state["rng.cuda"])
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ConfigError(f"MIDI-DDSP resume CUDA RNG state is invalid: {exc}") from exc
    try:
        sg.load_state_dict(model_states["synthesis"], strict=True)
        eg.load_state_dict(model_states["expression"], strict=True)
        disc.load_state_dict(model_states["discriminator"], strict=True)
        optimizer.load_slots(main_slots, metadata["optimizer_iterations"])
        disc_optimizer.load_slots(discriminator_slots, metadata["discriminator_optimizer_iterations"])
        if expression_step:
            assert expression_optimizer is not None
            expression_optimizer.load_slots(expression_slots, expression_iterations)
        torch.random.set_rng_state(state["rng.cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["rng.cuda"], device)
    except (KeyError, RuntimeError, ValueError, TypeError) as exc:
        raise ConfigError(f"MIDI-DDSP resume state could not be applied: {exc}") from exc
    metadata["tensor_state"] = state
    return metadata


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def load_release(root: Path, variant: str) -> tuple[dict, dict]:
    from safetensors.torch import load_file

    target = variant_dir(root, variant)
    return load_file(str(target / SYNTHESIS_FILE)), load_file(str(target / EXPRESSION_FILE))


def build_models(synthesis_state: dict, expression_state: dict, device: Any) -> tuple[Any, Any]:
    from arrietty.training.midi_ddsp_runtime import ExpressionGenerator, SynthesisGenerator

    synthesis, expression = SynthesisGenerator(), ExpressionGenerator()
    synthesis.load_state_dict(synthesis_state, strict=True)
    expression.load_state_dict(expression_state, strict=True)
    return synthesis.to(device), expression.to(device)


def uniform_noise(batch: int, samples: int, device: Any, generator: Any = None) -> Any:
    """`tf.random.uniform([batch, samples], -1, 1)`, the draw inside `FilteredNoise.get_signal`."""
    import torch

    return torch.rand((batch, samples), device=device, generator=generator) * 2.0 - 1.0


def fixed_losses(sg: Any, batch: dict, device: Any, seeds: range = range(2)) -> dict[str, float]:
    """Deterministic losses on fixed windows: the synth coder's spectral loss, and the Synthesis Generator's f0
    cross-entropy and spectral loss (teacher-forced, dropout off, fixed noise, eval-mode batch norm and reverb)."""
    import torch

    from arrietty.training.midi_ddsp_runtime import (
        conditioning_from_controls, f0_cross_entropy, harm_controls_db, spectral_loss, synthesize)

    total = {"spectral_synth": 0.0, "spectral_synth_batch_stats": 0.0, "f0_ce": 0.0, "spectral_midi": 0.0}
    n, samples = batch["audio"].shape
    q_pitch = batch["midi"].to(torch.float32)[..., None]
    # Batch norm on this batch's statistics (the synth coder's training mode, dropout off) as well as on the moving
    # statistics: after a short fine-tune the moving averages (momentum 0.99, as in Keras) still lag the new data.
    saved = {k: v.clone() for k, v in sg.synth_coder.state_dict().items() if "running_" in k}
    with torch.no_grad():
        for seed in seeds:
            generator = torch.Generator(device=device).manual_seed(1000 + seed)
            _, _, batch_audio = sg.run_synth_coder(batch, uniform_noise(n, samples, device, generator), training=False, bn_training=True)
            total["spectral_synth_batch_stats"] += float(spectral_loss(batch["audio"], batch_audio)) / len(seeds)
        sg.synth_coder.load_state_dict(saved, strict=False)
        for seed in seeds:
            generator = torch.Generator(device=device).manual_seed(1000 + seed)
            _, controls, synth_audio = sg.run_synth_coder(batch, uniform_noise(n, samples, device, generator), training=False)
            cond = conditioning_from_controls(*harm_controls_db(controls), q_pitch, batch["onsets"])
            branch = sg.teacher_forced(batch, cond, batch["f0_hz"], None, training=False, input_dropout=False)
            pred = synthesize(branch["params_pred"], uniform_noise(n, samples, device, generator))
            midi_audio = sg.reverb_module(pred["signal"], batch["instrument_id"], training=False)
            total["spectral_synth"] += float(spectral_loss(batch["audio"], synth_audio)) / len(seeds)
            total["f0_ce"] += float(f0_cross_entropy(branch["logits"], batch["f0_hz"], q_pitch)) / len(seeds)
            total["spectral_midi"] += float(spectral_loss(batch["audio"], midi_audio)) / len(seeds)
    total["synthesis_generator"] = total["f0_ce"] + total["spectral_midi"]
    return {k: round(v, 5) for k, v in total.items()}


def recalibrate_batch_norm(sg: Any, arrays: dict, batch_size: int, device: Any) -> None:
    """Reset the synth coder's batch-norm running statistics and average them over every training window."""
    import torch

    from arrietty.training import midi_ddsp_data as data
    from arrietty.training.midi_ddsp_runtime import KerasBatchNorm

    norms = [m for m in sg.synth_coder.modules() if isinstance(m, KerasBatchNorm)]
    for norm in norms:
        norm.running_mean.zero_()
        norm.running_var.fill_(1.0)
    count = len(arrays["instrument_id"])
    with torch.no_grad():
        for k, start in enumerate(range(0, count, batch_size)):
            for norm in norms:
                norm.momentum = 1.0 / (k + 1)  # a cumulative average over batches
            batch = data.to_batch(arrays, list(range(start, min(start + batch_size, count))), device)
            sg.run_synth_coder(batch, uniform_noise(batch["audio"].shape[0], batch["audio"].shape[1], device), training=False, bn_training=True)
    for norm in norms:
        norm.momentum = 0.01


def piece_conditioning(sg: Any, piece: dict, device: Any) -> dict[str, Any]:
    """`generate_and_save_synth_params` + `get_interpretable_conditioning` on one whole piece (synth coder, eval)."""
    import torch

    from arrietty.training.midi_ddsp_runtime import (
        amplitude_to_db, exp_sigmoid, harmonic_controls, hz_to_midi, midi_to_hz)

    f0 = torch.from_numpy(piece["f0_hz"])[None, :, None].to(device)
    with torch.no_grad():
        params = sg.synth_coder(torch.from_numpy(piece["audio"])[None].to(device), f0,
                                torch.from_numpy(piece["loudness_db"])[None, :, None].to(device),
                                torch.tensor([piece["instrument_id"]], device=device), False, False)
        amplitudes, distribution = harmonic_controls(params["amplitudes"], params["harmonic_distribution"], f0)
        noise_db = amplitude_to_db(exp_sigmoid(params["noise_magnitudes"] - 5.0))
        q_pitch = torch.from_numpy(piece["midi"]).to(device, torch.float32)[None, :, None]
        deviation = hz_to_midi(midi_to_hz(q_pitch, zero_silence=True)) - hz_to_midi(f0)
        deviation = torch.where(deviation.abs() > 2.0, torch.zeros_like(deviation), deviation)
        bins = torch.linspace(1, distribution.shape[-1], distribution.shape[-1], device=device)
        out = {"amplitude": amplitude_to_db(amplitudes), "brightness": (distribution * bins).mean(-1, keepdim=True),
               "noise_level": noise_db.mean(-1, keepdim=True), "pitch_deviation": deviation}
    return {k: v[0].float().cpu() for k, v in out.items()}


def pad_segments(segments: list[list[dict]], device: Any) -> tuple[Any, Any, Any, Any]:
    """`padded_batch` + `_reshape_tensors`: (note pitch, note length in seconds, controls, instrument id)."""
    import torch

    from arrietty.training.midi_ddsp_runtime import CONDITIONING_KEYS

    width = max(len(s) for s in segments)
    pitch = torch.zeros(len(segments), width, dtype=torch.long)
    length = torch.zeros(len(segments), width, 1)
    target = torch.zeros(len(segments), width, len(CONDITIONING_KEYS))
    for i, segment in enumerate(segments):
        for j, note in enumerate(segment):
            pitch[i, j], length[i, j, 0] = int(note["note_pitch"]), float(note["note_length"]) * 0.004
            target[i, j] = torch.tensor([float(note[k]) for k in CONDITIONING_KEYS])
    instrument = torch.tensor([int(s[0]["instrument_id"]) for s in segments], dtype=torch.long)
    return pitch.to(device), length.to(device), target.to(device), instrument.to(device)


def expression_loss(eg: Any, segments: list[list[dict]], device: Any) -> float:
    import torch

    from arrietty.training.midi_ddsp_runtime import expression_mse

    pitch, length, target, instrument = pad_segments(segments, device)
    with torch.no_grad():
        return round(float(expression_mse(target, eg.teacher_force(pitch, length, instrument, target, False, False))), 6)


def train_midi_ddsp(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import torch
    from arrietty.training import midi_ddsp_data as data
    from arrietty.training.ddsp_timbre_runtime import Crepe, KerasAdam
    from arrietty.training.midi_ddsp_runtime import (
        Discriminator, conditioning_from_controls, disc_inputs, disc_loss, expression_mse, f0_cross_entropy, gen_loss,
        harm_controls_db, spectral_loss, synthesize)

    section = config.midi_ddsp
    device = torch.device(config.trainer.device)
    _enable_strict_determinism(torch, device)
    rng = _seed(config.eval.seed)
    release = _release_identity(config.trainer.checkpoints_dir, config.trainer.model_variant)
    sg, eg = build_models(*load_release(config.trainer.checkpoints_dir, config.trainer.model_variant), device)

    started = time.time()
    crepe = Crepe(device)
    pieces, seconds = [], 0.0
    rows = data.read_manifest(config)
    dataset_identity = _dataset_identity(config, rows)
    for row in rows:
        notes, _ = data.read_notes(row["midi"])
        audio = data.load_audio(row["audio"])
        seconds += len(audio) / SAMPLE_RATE
        pieces.append(data.piece_features(crepe, audio, notes, row["instrument_id"], device))
    del crepe
    examples = [w for p in pieces for w in data.windows(p, int(round(section.hop_seconds * data.FRAME_RATE)))]
    if not examples:
        raise ConfigError("No MIDI-DDSP training window: every recording is shorter than 4 s")
    arrays = data.stack_examples(examples)
    prep_seconds = time.time() - started

    count, batch_size = len(examples), max(1, config.trainer.batch_size)
    steps = max(1, config.trainer.epochs * max(1, count // batch_size))
    coder_steps = min(section.synth_coder_steps, steps)
    identity = _checkpoint_identity(config, steps=steps, coder_steps=coder_steps, dataset=dataset_identity,
                                    release=release, device_type=device.type)
    fixed = data.to_batch(arrays, list(range(min(FIXED_EXAMPLES, count))), device)
    params = dict(sg.named_parameters())
    optimizer = KerasAdam(params, config.trainer.learning_rate, LR_DECAY_STEPS, LR_DECAY_RATE)
    disc = Discriminator().to(device)
    disc_optimizer = KerasAdam(dict(disc.named_parameters()), DISC_LEARNING_RATE, 1, 1.0)
    eg_optimizer = (KerasAdam(dict(eg.named_parameters()), EXPRESSION_LEARNING_RATE, LR_DECAY_STEPS, LR_DECAY_RATE)
                    if section.expression_steps > 0 else None)
    resumed: dict[str, Any] | None = None
    if config.trainer.resume_from is not None:
        resumed = _load_training_checkpoint(Path(config.trainer.resume_from), identity=identity, steps=steps,
                                             coder_steps=coder_steps, sg=sg, eg=eg, disc=disc,
                                             optimizer=optimizer, disc_optimizer=disc_optimizer,
                                             expression_optimizer=eg_optimizer, device=device)
    main_start = resumed["main_step"] if resumed is not None else 0
    expression_start = resumed["expression_step"] if resumed is not None else 0
    before = fixed_losses(sg, fixed, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    decoder_names = [n for n in params if n.startswith("midi_decoder.")]
    coder_names = [n for n in params if not n.startswith("midi_decoder.")]
    log_event("info", "launch", "Launching arrietty-native MIDI-DDSP fine-tuning.", {
        "pieces": len(pieces), "seconds": round(seconds, 1), "examples": count, "prep_seconds": round(prep_seconds, 1),
        "steps": steps, "synth_coder_steps": coder_steps, "expression_steps": section.expression_steps, "batch_size": batch_size,
        "trainable_parameters_synth_coder_phase": sum(params[n].numel() for n in coder_names),
        "trainable_parameters_synthesis_generator_phase": sum(params[n].numel() for n in decoder_names),
        "discriminator_parameters": sum(p.numel() for p in disc.parameters()), "use_gan": section.use_gan,
        "resumed_main_step": main_start, "resumed_expression_step": expression_start,
        **{f"fixed_{k}_before": v for k, v in before.items()},
    })
    if resumed is None:
        _save_training_checkpoint(run_dir / "checkpoints" / "main-step-0", identity=identity,
                                  main_step=0, expression_step=0, sg=sg, eg=eg,
                                  disc=disc, optimizer=optimizer, disc_optimizer=disc_optimizer,
                                  expression_optimizer=None,
                                  phase="synth_coder" if coder_steps else "synthesis_generator")

    started = time.time()
    window: list[float] = []
    recalibration: dict[str, Any] = {}
    for step, ids in enumerate(data.batch_order(count, batch_size, steps, rng), start=1):
        if step <= main_start:
            continue
        batch = data.to_batch(arrays, ids, device)
        n, samples = batch["audio"].shape
        sg.zero_grad(set_to_none=True)
        disc.zero_grad(set_to_none=True)
        if step <= coder_steps:
            _, _, synth_audio = sg.run_synth_coder(batch, uniform_noise(n, samples, device), training=True, bn_training=True)
            loss = spectral_loss(batch["audio"], synth_audio)
            if not torch.isfinite(loss):
                raise ConfigError(f"MIDI-DDSP synth coder loss is not finite at step {step}")
            loss.backward()
            names, metrics = coder_names, {"loss": float(loss), "spectral_synth": float(loss)}
        else:
            q_pitch = batch["midi"].to(torch.float32)[..., None]
            with torch.no_grad():
                coder_params, controls, _ = sg.run_synth_coder(batch, uniform_noise(n, samples, device), training=True, bn_training=False)
                cond = conditioning_from_controls(*harm_controls_db(controls), q_pitch, batch["onsets"])
            branch = sg.teacher_forced(batch, cond, batch["f0_hz"], None, training=True, input_dropout=True)
            pred = synthesize(branch["params_pred"], uniform_noise(n, samples, device))
            midi_audio = sg.reverb_module(pred["signal"], batch["instrument_id"], training=True)
            ce = f0_cross_entropy(branch["logits"], batch["f0_hz"], q_pitch)
            spectral = spectral_loss(batch["audio"], midi_audio)
            recon = ce + spectral
            names = decoder_names
            metrics = {"f0_ce": float(ce), "spectral_midi": float(spectral)}
            if section.use_gan:
                c, real, fake = disc_inputs(branch["z"], coder_params, branch["params_pred"])
                d_fake, d_real = disc(c, fake), disc(c, real)
                d_loss = disc_loss(d_fake, d_real)
                loss, adversarial, feature = gen_loss(d_fake, d_real, recon)
                if any(not torch.isfinite(value) for value in (ce, spectral, d_loss, adversarial, feature, loss)):
                    raise ConfigError(f"MIDI-DDSP GAN losses are not finite at step {step}")
                grads = torch.autograd.grad(loss, [params[k] for k in names], retain_graph=True, allow_unused=True)
                d_grads = torch.autograd.grad(d_loss, list(disc.parameters()), allow_unused=True)
                for key, grad in zip(names, grads):
                    params[key].grad = grad
                for parameter, grad in zip(disc.parameters(), d_grads):
                    parameter.grad = grad
                metrics.update({"disc_loss": float(d_loss), "gen_loss": float(adversarial), "fm_loss": float(feature)})
            else:
                loss = recon
                loss.backward()
            if not torch.isfinite(loss):
                raise ConfigError(f"MIDI-DDSP Synthesis Generator loss is not finite at step {step}")
            metrics["loss"] = float(loss)
        trainable = [params[k] for k in names if params[k].grad is not None]
        grad_norm = _finite_grad_norm(trainable, clip_norm=config.trainer.max_grad_norm, label=f"generator step {step}")
        for key in params:
            if key not in names:
                params[key].grad = None
        disc_grad_norm = None
        if step > coder_steps and section.use_gan:
            disc_grad_norm = _finite_grad_norm(list(disc.parameters()), clip_norm=None,
                                               label=f"discriminator step {step}")
        lr = optimizer.step()
        if step > coder_steps and section.use_gan:
            disc_lr = disc_optimizer.step()
            assert disc_grad_norm is not None
            metrics.update({"discriminator_grad_norm": disc_grad_norm, "discriminator_learning_rate": disc_lr})
        metrics.update({"grad_norm": grad_norm, "learning_rate": lr})
        window.append(metrics["loss"])
        update_metrics(step, steps, metrics)
        if step == coder_steps:
            recalibration["moving_stats_before"] = fixed_losses(sg, fixed, device)
            recalibrate_batch_norm(sg, arrays, batch_size, device)
            recalibration["moving_stats_after"] = fixed_losses(sg, fixed, device)
            log_event("info", "step", "MIDI-DDSP recalibrated the synth coder's batch-norm statistics on the training windows.", {
                "spectral_synth_release": before["spectral_synth"],
                "spectral_synth_moving_before_recalibration": recalibration["moving_stats_before"]["spectral_synth"],
                "spectral_synth_moving_after_recalibration": recalibration["moving_stats_after"]["spectral_synth"],
                "spectral_synth_batch_stats": recalibration["moving_stats_after"]["spectral_synth_batch_stats"]})
        if step % max(1, config.trainer.log_every) == 0 or step == steps or step == coder_steps:
            phase = "synth coder" if step <= coder_steps else "synthesis generator"
            log_event("info", "step", f"MIDI-DDSP {phase} step {step}/{steps}: loss={sum(window) / len(window):.5f}",
                      {"loss": sum(window) / len(window), **{k: v for k, v in metrics.items() if k != "loss"}})
            window = []
        if step == coder_steps or step == steps or step % max(1, config.trainer.save_every) == 0:
            _save_training_checkpoint(run_dir / "checkpoints" / f"main-step-{step}", identity=identity,
                                      main_step=step, expression_step=0, sg=sg, eg=eg,
                                      disc=disc, optimizer=optimizer, disc_optimizer=disc_optimizer,
                                      expression_optimizer=None, phase="synth_coder" if step <= coder_steps else "synthesis_generator")
    train_seconds = time.time() - started
    after = fixed_losses(sg, fixed, device)

    expression = {"steps": section.expression_steps}
    if section.expression_steps > 0:
        started = time.time()
        by_piece = []
        for piece in pieces:
            notes = data.piece_note_features({k: v.numpy() for k, v in piece_conditioning(sg, piece, device).items()},
                                             piece["midi"], piece["onsets"], piece["offsets"], piece["instrument_id"])
            if any(note["note_pitch"] for note in notes):
                by_piece.append(data.segment_notes(notes))
        if not by_piece:
            raise ConfigError("MIDI-DDSP: no training piece has notes for the Expression Generator")
        fixed_segments = [s for segments in by_piece for s in segments][:FIXED_EXAMPLES]
        expression["mse_before"] = expression_loss(eg, fixed_segments, device)
        assert eg_optimizer is not None
        np_rng = np.random.default_rng(config.eval.seed)
        cursor = 0
        for step in range(1, section.expression_steps + 1):
            chosen = []
            for _ in range(section.expression_batch_size):
                segments = by_piece[cursor % len(by_piece)]
                cursor += 1
                chosen.append(segments[int(np_rng.integers(len(segments)))])
            shift, stretch = int(np_rng.integers(-3, 4)), float(np_rng.choice([0.9, 0.95, 1.0, 1.05, 1.1]))
            if step <= expression_start:
                continue
            pitch, length, target, instrument = pad_segments(chosen, device)
            pitch = torch.clamp((pitch + shift) * (pitch != 0), 0, 127)
            loss = expression_mse(target, eg.teacher_force(pitch, length * stretch, instrument, target, True, True))
            if not torch.isfinite(loss):
                raise ConfigError(f"MIDI-DDSP expression loss is not finite at step {step}")
            eg.zero_grad(set_to_none=True)
            loss.backward()
            expression_grad_norm = _finite_grad_norm(list(eg.parameters()), clip_norm=EXPRESSION_CLIP,
                                                      label=f"expression step {step}")
            expression_lr = eg_optimizer.step()
            update_metrics(steps + step, steps + section.expression_steps, {
                "expression_mse": float(loss), "expression_grad_norm": expression_grad_norm,
                "expression_learning_rate": expression_lr})
            if step == section.expression_steps or step % max(1, config.trainer.save_every) == 0:
                _save_training_checkpoint(run_dir / "checkpoints" / f"expression-step-{step}", identity=identity,
                                          main_step=steps, expression_step=step,
                                          sg=sg, eg=eg, disc=disc, optimizer=optimizer,
                                          disc_optimizer=disc_optimizer, expression_optimizer=eg_optimizer,
                                          phase="expression_generator")
        expression.update({"mse_after": expression_loss(eg, fixed_segments, device), "segments": sum(len(s) for s in by_piece),
                           "seconds": round(time.time() - started, 1)})
        log_event("info", "step", f"MIDI-DDSP expression generator: mse {expression['mse_before']:.5f} -> {expression['mse_after']:.5f}", expression)

    final = run_dir / "final_adapter"
    final_expression_optimizer = eg_optimizer if section.expression_steps > 0 else None
    adapter_config = {
        "backend": "midi_ddsp", "variant": config.trainer.model_variant, "base": f"{ARCHIVE_URL} (sha256 {ARCHIVE_PIN[1]})",
        "code": f"{CODE[0]}@{CODE[1]}", "steps": steps, "synth_coder_steps": coder_steps, "expression": expression,
        "fixed_losses_before": before, "fixed_losses_after": after, "batch_norm_recalibration": recalibration,
        "kind": "full fine-tune of DDSP Inference, the Synthesis Generator and the Expression Generator (PyTorch restatement of the TensorFlow model)",
        "terms": TERMS,
    }
    _save_training_checkpoint(final, identity=identity, main_step=steps,
                              expression_step=section.expression_steps, sg=sg, eg=eg, disc=disc,
                              optimizer=optimizer, disc_optimizer=disc_optimizer,
                              expression_optimizer=final_expression_optimizer, phase="complete",
                              adapter_config=adapter_config)
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "MIDI-DDSP fine-tuned.", {
        "adapter": str(final), "steps": steps, "train_seconds": round(train_seconds, 1), "peak_vram_gb": round(peak, 2),
        **{f"fixed_{k}_before": v for k, v in before.items()}, **{f"fixed_{k}_after": v for k, v in after.items()},
        **{f"expression_{k}": v for k, v in expression.items()}})


def load_models_for_generation(config: RunConfig, device: Any) -> tuple[Any, Any, Path | None]:
    from safetensors.torch import load_file

    if config.eval.adapter_path is None:
        return (*build_models(*load_release(config.trainer.checkpoints_dir, config.trainer.model_variant), device), None)
    path = Path(config.eval.adapter_path)
    candidates = [path] if (path / ADAPTER_FILE).is_file() else sorted(p.parent for p in path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No MIDI-DDSP fine-tuned model ({ADAPTER_FILE}) found under {path}")
    adapter = candidates[-1]
    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if settings.get("variant") != config.trainer.model_variant:
        raise ConfigError(f"The MIDI-DDSP adapter was trained from {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    return (*build_models(load_file(str(adapter / ADAPTER_FILE)), load_file(str(adapter / EXPRESSION_FILE)), device), adapter)


def render(sg: Any, eg: Any, notes: list, instrument_id: int, device: Any, *, pitch_offset: int = 0, speed_rate: float = 1.0,
           sampling: str = "top_p", generator: Any = None) -> tuple[Any, dict[str, Any]]:
    """`synthesize_mono_midi`: (float32 16 kHz samples, facts including the per-note expression controls)."""
    import numpy as np
    import torch

    from arrietty.training import midi_ddsp_data as data
    from arrietty.training.midi_ddsp_runtime import CONDITIONING_KEYS, argmax_sampler, top_p_sampler

    pitches, lengths = data.notes_to_sequence(notes, pitch_offset, speed_rate)
    if any(p > 127 or p < 0 for p in pitches):
        raise ConfigError("MIDI-DDSP: a transposed note is outside MIDI 0-127")
    ident = torch.tensor([instrument_id], device=device)
    controls = eg.autoregressive(torch.tensor([pitches], device=device), torch.tensor([lengths], device=device, dtype=torch.float32)[..., None] * 0.004, ident)
    controls = torch.clamp(controls[0], 0.0, 1.0).float().cpu().numpy()
    seq = data.sequence_to_frames(pitches, lengths, controls)
    cond = {k: torch.from_numpy(seq["conditioning"][None, :, i:i + 1]).to(device) for i, k in enumerate(CONDITIONING_KEYS)}
    q_pitch = torch.from_numpy(seq["q_pitch"][None, :, None]).to(device)
    sampler = top_p_sampler(generator) if sampling == "top_p" else argmax_sampler
    gen = sg.generate(cond, q_pitch, torch.from_numpy(seq["onsets"][None]).to(device), torch.from_numpy(seq["offsets"][None]).to(device),
                      ident, uniform_noise(1, seq["frames"] * 64, device, generator), sampler)
    audio = gen["audio"][0].float().cpu().numpy()
    voiced = seq["q_pitch"] > 0
    deviation = np.abs(gen["f0_midi"][0, :, 0].float().cpu().numpy() - seq["q_pitch"])[voiced]
    facts = {"frames": seq["frames"], "notes": sum(1 for p in pitches if p), "sequence_pitch": pitches, "sequence_frames": lengths,
             "f0_median_abs_semitones_from_notes": float(np.median(deviation)) if deviation.size else 0.0,
             "controls": [{"pitch": p, "frames": l, **{k: round(float(v), 4) for k, v in zip(CONDITIONING_KEYS, c)}}
                          for p, l, c in zip(pitches, lengths, controls)]}
    return audio, facts


def generate_midi_ddsp(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    from arrietty.training import midi_ddsp_data as data

    section = config.midi_ddsp
    if section.midi_path is None:
        raise ConfigError("midi_ddsp.midi_path is required: MIDI-DDSP renders a MIDI file's notes")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    sg, eg, adapter = load_models_for_generation(config, device)
    sg.eval()
    eg.eval()
    freeze_loaded_model(sg)
    freeze_loaded_model(eg)
    notes, program = data.read_notes(Path(section.midi_path), section.track)
    generator = torch.Generator(device=device).manual_seed(config.eval.seed)
    with optimize_loaded_model(sg, config, device=device, log_event=log_event, mode="generate"), optimize_loaded_model(eg, config, device=device, log_event=log_event, mode="generate"):
        audio, facts = render(sg, eg, notes, INSTRUMENTS.index(section.render_instrument), device, pitch_offset=section.pitch_offset,
                              speed_rate=section.speed_rate, sampling=section.sampling, generator=generator)
    configured = config.eval.audio_output or (run_dir / "midi_ddsp.wav")
    output = configured if configured.suffix else configured / "midi_ddsp.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), np.clip(audio, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    output.with_suffix(".controls.json").write_text(json.dumps(facts["controls"], indent=1), encoding="utf-8")
    payload = {"path": str(output), "seconds": len(audio) / SAMPLE_RATE, "samples": len(audio), "adapter": str(adapter) if adapter else None,
               "instrument": section.render_instrument, "midi_program": program, "pitch_offset": section.pitch_offset,
               "speed_rate": section.speed_rate, "sampling": section.sampling, "rms": float(np.sqrt(np.mean(np.square(audio)))),
               "peak": float(np.abs(audio).max()), **{k: v for k, v in facts.items() if k not in ("controls", "sequence_pitch", "sequence_frames")}}
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    payload = json.loads(json.dumps(payload, default=lambda value: value.item() if hasattr(value, "item") else str(value)))  # numpy scalars
    log_event("info", "sample", "MIDI-DDSP rendered the MIDI notes with generated expression.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
