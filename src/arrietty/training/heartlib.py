from __future__ import annotations

# Import the optional pyarrow dataset extension before torch/torchaudio/muq so
# its Windows DLLs are initialized in the required order. The vendor stack may
# import it transitively; absence is allowed where the dependency is unavailable.
try:  # noqa: SIM105
    import pyarrow.dataset  # noqa: F401
except Exception:
    pass

import csv
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torchaudio
try:
    import numpy as np
except ImportError:
    np = None
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer
from arrietty.training import music_ar
from arrietty.training import lora_utils as native_lora
from arrietty.transformers_compat import Adafactor, get_scheduler

from arrietty.checkpoints import expected_variant_dir
from arrietty.assets.heartlib import heartlib_bridge_path, heartmula_model_directory, validate_heartlib_codec_layout
from arrietty.config import ConfigError, RunConfig
from arrietty.training.heartlib_bridge import MUQ_SAMPLE_RATE, BridgeEncoder, check_bridge_checkpoint
from arrietty.training.heartlib_encoder import OfficialHeartCodecEncoder
from arrietty.training.heartlib_objective import HEARTLIB_MAX_CODE
from arrietty.training.heartlib_tokens import scheduled_sampling_probability
from arrietty.training.heartlib_batch import prepare_heartlib_example
from arrietty.training.heartlib_cache import materialize_heartlib_cache
from arrietty.training.precompute_store import source_signature
from arrietty.training.resume_capabilities import validate_resume_mode
from arrietty.training.heartlib_codec import initialize_heartlib_rope_caches, load_heartcodec_compatible
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.lora_utils import (
    apply_lora_adapters,
    freeze_module,
    iter_trainable_parameters,
    load_lora_state,
    save_final_lora_adapter,
    save_lora_checkpoint,
)
from arrietty.training.heartlib_generate import generate_heartlib as generate_heartlib  # noqa: F401  re-export


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]


@dataclass(slots=True)
class HeartlibRow:
    example_id: str
    audio_path: Path | None
    token_value: str | None
    tags: str
    lyrics: str


class HeartlibDataset(Dataset[HeartlibRow]):
    def __init__(self, rows: list[HeartlibRow]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> HeartlibRow:
        return self.rows[index]


def _precision_dtype(precision: str) -> torch.dtype | None:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def _scheduler_name(name: str) -> str:
    return "cosine_with_restarts" if name == "cosine_restarts" else name


def _accumulation_group_examples(
    batch_index: int, *, batches: int, batch_size: int, examples: int, accumulation: int,
) -> int:
    """Number of examples contributing to the optimizer step containing a batch."""
    group_start = (batch_index // accumulation) * accumulation
    group_end = min(group_start + accumulation, batches)
    return sum(
        min(batch_size, max(examples - index * batch_size, 0))
        for index in range(group_start, group_end)
    )


def _optimizer(config: RunConfig, params: list[torch.nn.Parameter]):
    if config.trainer.optimizer_type == "adamw":
        return torch.optim.AdamW(params, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay)
    if config.trainer.optimizer_type == "adafactor":
        return Adafactor(
            params,
            lr=config.trainer.learning_rate,
            weight_decay=config.trainer.weight_decay,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    raise ConfigError(f"Unsupported HeartMuLa optimizer_type: {config.trainer.optimizer_type}")


def _resolve_text(value: str, manifest_dir: Path) -> str:
    candidate = (manifest_dir / value).resolve()
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    return value


def _read_rows(config: RunConfig) -> list[HeartlibRow]:
    if config.dataset.manifest_csv is None:
        raise ConfigError("dataset.manifest_csv is required for HeartMuLa.")
    manifest_path = config.dataset.manifest_csv.resolve()
    rows: list[HeartlibRow] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        exact = config.heartlib.token_source == "exact"
        if exact and config.heartlib.token_column not in (reader.fieldnames or []):
            raise ConfigError(f"HeartMuLa exact-token mode requires manifest column {config.heartlib.token_column!r}")
        for row_index, row in enumerate(reader, start=2):
            if (row.get("split") or "train").strip() != "train":
                continue
            example_id = str(row.get("id") or "").strip()
            audio_value = str(row.get("audio_path") or "").strip()
            token_value = str(row.get(config.heartlib.token_column) or "").strip()
            tags_value = str(row.get(config.heartlib.tags_column) or "").strip()
            lyrics_value = str(row.get(config.heartlib.lyrics_column) or "").strip()
            if not example_id or not tags_value or not lyrics_value or (exact and not token_value) or (not exact and not audio_value):
                continue
            rows.append(
                HeartlibRow(
                    example_id=example_id,
                    audio_path=(manifest_path.parent / audio_value).resolve() if audio_value else None,
                    token_value=token_value if exact else None,
                    tags=_resolve_text(tags_value, manifest_path.parent),
                    lyrics=_resolve_text(lyrics_value, manifest_path.parent),
                )
            )
    if not rows:
        requirement = "exact tokens, tags, and lyrics" if config.heartlib.token_source == "exact" else "audio, tags, and lyrics"
        raise ConfigError(f"HeartMuLa manifest has no train rows with {requirement}.")
    return rows


def _load_audio(path: Path, *, sample_rate: int, channels: int, max_seconds: float) -> torch.Tensor:
    waveform, sr = torchaudio.load(path)
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    if waveform.shape[0] > channels:
        waveform = waveform[:channels]
    if waveform.shape[0] < channels:
        waveform = waveform.repeat(channels, 1)[:channels]
    max_frames = int(sample_rate * max_seconds)
    if waveform.shape[-1] > max_frames:
        waveform = waveform[..., :max_frames]
    return waveform


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resume_root(path: Path) -> Path:
    return path if path.is_dir() else path.parent


def _validate_resume_metadata(config: RunConfig, metadata: dict[str, Any]) -> None:
    """Reject adapters that identify a different base or adapter layout."""
    native_lora.resume_options(config, metadata)
    expected = {
        "backend": config.trainer.backend,
        "model_variant": config.trainer.model_variant,
        "rank": config.lora.rank,
        "alpha": config.lora.alpha,
        "dropout": config.lora.dropout,
        "bias": config.lora.bias,
        "token_source": config.heartlib.token_source,
    }
    for key, value in expected.items():
        if key in metadata and (isinstance(metadata[key], bool) or metadata[key] != value):
            raise ConfigError(f"HeartMuLa resume {key} differs from this training run")
    targets = config.lora.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]
    if "target_modules" in metadata and (
        not isinstance(metadata["target_modules"], list)
        or metadata["target_modules"] != list(targets)
    ):
        raise ConfigError("HeartMuLa resume target_modules differ from this training run")


_HEARTLIB_FULL_STATE_FORMAT = "heartlib-full-state-v1"


def _class_id(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _heartlib_resume_recipe(config: RunConfig, *, batches: int) -> dict[str, Any]:
    accumulation = max(config.trainer.gradient_accumulation, 1)
    updates = max(math.ceil(batches / accumulation), 1)
    return {
        "optimizer_type": config.trainer.optimizer_type,
        "scheduler_type": config.trainer.scheduler_type,
        "warmup_steps": config.trainer.warmup_steps,
        "learning_rate": config.trainer.learning_rate,
        "weight_decay": config.trainer.weight_decay,
        "epochs": config.trainer.epochs,
        "batch_size": config.trainer.batch_size,
        "gradient_accumulation": accumulation,
        "updates_per_epoch": updates,
        "total_steps": max(updates * config.trainer.epochs, 1),
        "precision": config.trainer.precision,
    }


def _finite_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _numpy_rng_snapshot() -> dict[str, Any] | None:
    if np is None:
        return None
    try:
        algorithm, keys, position, has_gauss, cached = np.random.get_state()
        return {
            "algorithm": str(algorithm), "keys": keys.tolist(), "position": int(position),
            "has_gauss": int(has_gauss), "cached_gaussian": float(cached),
        }
    except Exception:
        # Native saving must remain usable even with an unsupported NumPy generator.
        return {"unsupported": True}


def _numpy_rng_from_snapshot(saved: Any) -> Any:
    if saved is None:
        if np is None:
            return None
        raise ConfigError("HeartMuLa full state does not contain the available NumPy RNG")
    if np is None:
        raise ConfigError("HeartMuLa full state requires NumPy to restore its RNG")
    if not isinstance(saved, dict) or saved.get("algorithm") != "MT19937":
        raise ConfigError("HeartMuLa full state contains an unsupported NumPy RNG")
    keys = saved.get("keys")
    position, has_gauss, cached = saved.get("position"), saved.get("has_gauss"), saved.get("cached_gaussian")
    if (
        not isinstance(keys, list) or len(keys) != 624
        or any(type(key) is not int or not 0 <= key < 2**32 for key in keys)
        or type(position) is not int or not 0 <= position <= 624
        or type(has_gauss) is not int or has_gauss not in (0, 1)
        or not _finite_number(cached)
    ):
        raise ConfigError("HeartMuLa full state contains an invalid NumPy RNG")
    decoded = ("MT19937", np.asarray(keys, dtype=np.uint32), position, has_gauss, float(cached))
    try:
        if np.random.get_state()[0] != "MT19937":
            raise ValueError("the current NumPy global generator is not MT19937")
        np.random.RandomState(0).set_state(decoded)
    except Exception as error:
        raise ConfigError("HeartMuLa full state contains an incompatible NumPy RNG") from error
    return decoded


def _save_training_state(
    path: Path, *, optimizer: Any, scheduler: Any, scaler: Any,
    epoch: int, step: int, device: str, recipe: dict[str, Any] | None = None,
) -> None:
    cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    current_cuda = torch.cuda.current_device() if cuda else None
    if cuda:
        requested = torch.device(device)
        owned_cuda = requested.index if requested.index is not None else current_cuda
        rng_device = f"cuda:{owned_cuda}"
    else:
        rng_device = "cpu" if str(device) == "cpu" or str(device).startswith("cpu:") else str(device)
    state = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "step": step,
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if cuda else None,
        "state_format": _HEARTLIB_FULL_STATE_FORMAT,
        "optimizer_class": _class_id(type(optimizer)),
        "scheduler_class": _class_id(type(scheduler)),
        "scaler_class": _class_id(type(scaler)),
        "resume_recipe": recipe,
        "rng_device": rng_device,
        "cuda_current_device": current_cuda,
        "python_rng": random.getstate(),
        "numpy_rng": _numpy_rng_snapshot(),
    }
    torch.save(state, path / "trainer_state.pt")


def _validate_training_state(state: dict[str, Any]) -> None:
    required = {"optimizer", "scheduler", "scaler", "epoch", "step", "rng"}
    missing = sorted(required - set(state))
    if missing:
        raise ConfigError(f"HeartMuLa trainer state is incomplete: missing {missing}")
    if type(state["epoch"]) is not int or type(state["step"]) is not int:
        raise ConfigError("HeartMuLa trainer state epoch and step must be integers")
    if state["epoch"] < 0 or state["step"] < 0:
        raise ConfigError("HeartMuLa trainer state epoch and step must be non-negative")
    rng = state["rng"]
    if not isinstance(rng, torch.Tensor) or rng.dtype != torch.uint8 or rng.ndim != 1 or rng.device.type != "cpu":
        raise ConfigError("HeartMuLa trainer state contains an invalid CPU RNG state")
    try:
        torch.Generator(device="cpu").set_state(rng)
    except Exception as error:
        raise ConfigError("HeartMuLa trainer state contains an invalid CPU RNG state") from error


def _load_training_state(path: Path) -> dict[str, Any] | None:
    state_file = _resume_root(path) / "trainer_state.pt"
    if not state_file.is_file():
        return None
    try:
        state = torch.load(state_file, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ConfigError(f"HeartMuLa could not safely load trainer state {state_file}; no fresh fallback") from error
    if not isinstance(state, dict):
        raise ConfigError("HeartMuLa trainer state must be an object")
    _validate_training_state(state)
    return state


def _validate_full_optimizer(state: dict[str, Any], model: Any, config) -> None:
    saved = state["optimizer"]
    if not isinstance(saved, dict) or not isinstance(saved.get("state"), dict):
        raise ConfigError("HeartMuLa full state has an invalid AdamW optimizer state")
    groups = saved.get("param_groups")
    from arrietty.training.peft_native import optimizer_groups

    ratio = getattr(config.lora, "loraplus_lr_ratio", 1)
    lr = config.trainer.learning_rate
    embedding = getattr(config.lora, "loraplus_lr_embedding", 0) or None
    expected = optimizer_groups(model, lr, ratio, scope=getattr(config.lora, "loraplus_scope", "lora_ab"),
                                lr_embedding=embedding,
                                fail_if_unsupported=getattr(config.lora, "loraplus_fail_if_unsupported", True))
    if ratio == 1 and embedding is None:
        expected = [{"params": expected, "lr": lr}]
    if not isinstance(groups, list) or len(groups) != len(expected):
        raise ConfigError("HeartMuLa full AdamW parameter groups differ from this adapter")
    offset = 0
    slots = saved["state"]
    for group, layout in zip(groups, expected):
        parameters = layout["params"]
        ids = list(range(offset, offset + len(parameters)))
        if (not isinstance(group, dict) or group.get("params") != ids or not parameters
                or any(type(item) is not int for item in group["params"])
                or group.get("group_name", layout.get("group_name")) != layout.get("group_name")
                or group.get("initial_lr", layout["lr"]) != layout["lr"]):
            raise ConfigError("HeartMuLa full optimizer parameter layout differs from this adapter")
        _validate_adam_group(group, ids, parameters, slots, state["step"])
        offset += len(ids)
    if set(slots) - set(range(offset)) or (state["step"] > 0 and not slots):
        raise ConfigError("HeartMuLa full state has missing or unrecognized AdamW slots")


def _validate_adam_group(group, ids, parameters, slots, step):
    betas = group.get("betas")
    if (
        not _finite_number(group.get("lr")) or group["lr"] < 0
        or not _finite_number(group.get("eps")) or group["eps"] <= 0
        or not _finite_number(group.get("weight_decay")) or group["weight_decay"] < 0
        or type(group.get("amsgrad")) is not bool
        or not isinstance(betas, (tuple, list)) or len(betas) != 2
        or any(not _finite_number(beta) or not 0 <= beta < 1 for beta in betas)
    ):
        raise ConfigError("HeartMuLa full state has invalid AdamW parameter-group settings")
    for parameter_id, parameter in zip(ids, parameters):
        if parameter_id not in slots:
            continue
        slot = slots[parameter_id]
        tensor_keys = ["exp_avg", "exp_avg_sq"] + (["max_exp_avg_sq"] if group["amsgrad"] else [])
        if not isinstance(slot, dict) or not {"step", *tensor_keys}.issubset(slot):
            raise ConfigError("HeartMuLa full state has incomplete AdamW slots")
        slot_step = slot["step"]
        if isinstance(slot_step, torch.Tensor):
            if slot_step.numel() != 1:
                raise ConfigError("HeartMuLa full state has an invalid AdamW step")
            slot_step = slot_step.item()
        if not _finite_number(slot_step) or slot_step < 0 or slot_step > step or int(slot_step) != slot_step:
            raise ConfigError("HeartMuLa full state has an invalid AdamW step")
        for key in tensor_keys:
            tensor = slot[key]
            valid = isinstance(tensor, torch.Tensor) and tensor.shape == parameter.shape and tensor.is_floating_point()
            if valid:
                try:
                    valid = bool(torch.isfinite(tensor).all())
                except Exception:
                    valid = False
            if not valid:
                raise ConfigError(f"HeartMuLa full state has an invalid AdamW {key} slot")


def _validate_full_scheduler(state: dict[str, Any]) -> None:
    saved = state["scheduler"]
    if not isinstance(saved, dict) or not {"last_epoch", "_step_count", "base_lrs", "_last_lr", "lr_lambdas"}.issubset(saved):
        raise ConfigError("HeartMuLa full state has an incomplete LambdaLR scheduler")
    if type(saved["last_epoch"]) is not int or saved["last_epoch"] != state["step"]:
        raise ConfigError("HeartMuLa full scheduler progress differs from the saved step")
    if type(saved["_step_count"]) is not int or saved["_step_count"] < 1:
        raise ConfigError("HeartMuLa full state has an invalid scheduler step count")
    groups = state["optimizer"]["param_groups"]
    for key in ("base_lrs", "_last_lr"):
        values = saved[key]
        if not isinstance(values, list) or len(values) != len(groups) or any(not _finite_number(value) or value < 0 for value in values):
            raise ConfigError(f"HeartMuLa full state has invalid scheduler {key}")
    lambdas = saved["lr_lambdas"]
    if not isinstance(lambdas, list) or len(lambdas) != len(groups) or any(item is not None and not isinstance(item, dict) for item in lambdas):
        raise ConfigError("HeartMuLa full state has invalid scheduler lambda metadata")
    if any(not math.isclose(last, group["lr"], rel_tol=1e-12, abs_tol=1e-12)
           or base != group.get("initial_lr", base)
           for last, base, group in zip(saved["_last_lr"], saved["base_lrs"], groups)):
        raise ConfigError("HeartMuLa full optimizer and scheduler learning rates differ")


def _validate_full_rng(state: dict[str, Any], device: str) -> str:
    required = {"rng_device", "cuda_current_device", "cuda_rng", "python_rng", "numpy_rng"}
    missing = sorted(required - set(state))
    if missing:
        raise ConfigError(f"HeartMuLa full state is missing RNG fields {missing}")
    try:
        target = torch.device(device)
    except Exception as error:
        raise ConfigError("HeartMuLa full resume has an invalid RNG device") from error
    current = None
    if target.type == "cpu":
        expected = "cpu"
    elif target.type == "cuda":
        if not torch.cuda.is_available():
            raise ConfigError("HeartMuLa full resume requires the owned CUDA device")
        current = torch.cuda.current_device()
        index = target.index if target.index is not None else current
        if index != current:
            raise ConfigError("HeartMuLa full resume requires its owned CUDA device to be current")
        expected = f"cuda:{index}"
    else:
        raise ConfigError("HeartMuLa full resume supports CPU or one owned CUDA device only")
    if state["rng_device"] != expected or type(state["cuda_current_device"]) is not type(current) or state["cuda_current_device"] != current:
        raise ConfigError("HeartMuLa full RNG device does not match this run")
    cuda_rng = state["cuda_rng"]
    if target.type == "cpu":
        if cuda_rng is not None:
            raise ConfigError("HeartMuLa full CPU resume cannot restore an extra CUDA RNG stream")
    else:
        if not isinstance(cuda_rng, torch.Tensor) or cuda_rng.dtype != torch.uint8 or cuda_rng.ndim != 1 or cuda_rng.device.type != "cpu":
            raise ConfigError("HeartMuLa full state contains an invalid owned CUDA RNG")
        try:
            torch.Generator(device=expected).set_state(cuda_rng)
        except Exception as error:
            raise ConfigError("HeartMuLa full state contains an invalid owned CUDA RNG") from error
    try:
        random.Random(0).setstate(state["python_rng"])
    except Exception as error:
        raise ConfigError("HeartMuLa full state contains an invalid Python RNG") from error
    _numpy_rng_from_snapshot(state["numpy_rng"])
    return expected


def _validate_full_state(
    state: dict[str, Any], *, config: RunConfig, metadata: dict[str, Any],
    recipe: dict[str, Any], model: Any,
) -> None:
    if state.get("state_format") != _HEARTLIB_FULL_STATE_FORMAT:
        raise ConfigError(
            "HeartMuLa full requires a recognized complete state from the updated saver; "
            "older native states do not record the extra RNG streams or scheduler recipe. "
            "Use resume_mode=native or weights for those checkpoints."
        )
    required_metadata = {"backend", "model_variant", "rank", "alpha", "dropout", "bias", "token_source", "target_modules", "epoch", "step"}
    missing = sorted(required_metadata - set(metadata))
    if missing:
        raise ConfigError(f"HeartMuLa full resume requires metadata fields {missing}")
    for key in ("epoch", "step"):
        if type(metadata[key]) is not int or metadata[key] != state[key]:
            raise ConfigError(f"HeartMuLa full metadata {key} differs from trainer state")
    saved_recipe = state.get("resume_recipe")
    if (
        not isinstance(saved_recipe, dict) or saved_recipe.keys() != recipe.keys()
        or any(type(saved_recipe[key]) is not type(value) or saved_recipe[key] != value for key, value in recipe.items())
    ):
        raise ConfigError("HeartMuLa full requires the same optimizer/scheduler recipe, epochs, batching and precision")
    if recipe["optimizer_type"] != "adamw":
        raise ConfigError("HeartMuLa explicit full currently supports AdamW only; use native or weights otherwise")
    classes = {
        "optimizer_class": torch.optim.AdamW,
        "scheduler_class": torch.optim.lr_scheduler.LambdaLR,
        "scaler_class": torch.cuda.amp.GradScaler,
    }
    for key, cls in classes.items():
        if state.get(key) != _class_id(cls):
            raise ConfigError(f"HeartMuLa full requires a recognized {key}")
    _validate_full_optimizer(state, model, config)
    _validate_full_scheduler(state)
    rng_device = _validate_full_rng(state, config.trainer.device)
    scaler = state["scaler"]
    if not isinstance(scaler, dict):
        raise ConfigError("HeartMuLa full state has an invalid scaler")
    enabled = recipe["precision"] == "fp16" and rng_device.startswith("cuda:")
    if enabled:
        required = {"scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"}
        if (
            not required.issubset(scaler)
            or not _finite_number(scaler.get("scale")) or scaler["scale"] <= 0
            or not _finite_number(scaler.get("growth_factor")) or scaler["growth_factor"] <= 1
            or not _finite_number(scaler.get("backoff_factor")) or not 0 < scaler["backoff_factor"] < 1
            or type(scaler.get("growth_interval")) is not int or scaler["growth_interval"] <= 0
            or type(scaler.get("_growth_tracker")) is not int or scaler["_growth_tracker"] < 0
        ):
            raise ConfigError("HeartMuLa full state has an incomplete or invalid active scaler")
    elif scaler:
        raise ConfigError("HeartMuLa full state has scaler state for a disabled scaler")
    if state["epoch"] >= config.trainer.epochs:
        raise ConfigError("HeartMuLa resume requires trainer.epochs greater than the saved epoch")


@dataclass(slots=True)
class _HeartlibResume:
    path: Path
    mode: str
    metadata: dict[str, Any]
    metadata_present: bool
    state: dict[str, Any] | None
    loaded_modules: Any
    classification: str


def _prepare_heartlib_resume(config: RunConfig, model: Any, *, recipe: dict[str, Any]) -> _HeartlibResume:
    validate_resume_mode(config.trainer)
    path = config.trainer.resume_from
    if path is None:
        raise ConfigError("HeartMuLa resume requires trainer.resume_from")
    mode = getattr(config.trainer, "resume_mode", "native")
    metadata_path = _resume_root(path) / "metadata.json"
    metadata_present = metadata_path.is_file()
    metadata: dict[str, Any] = {}
    if metadata_present:
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ConfigError(f"HeartMuLa could not read resume metadata: {metadata_path}") from error
        if not isinstance(metadata, dict):
            raise ConfigError(f"HeartMuLa resume metadata must be an object: {metadata_path}")
    _validate_resume_metadata(config, metadata)
    # Weights mode deliberately does not open trainer_state.pt at all.
    state = None if mode == "weights" else _load_training_state(path)
    if mode == "full":
        if state is None:
            raise ConfigError("HeartMuLa full resume requires trainer_state.pt; use weights for an adapter warm start")
        _validate_full_state(state, config=config, metadata=metadata, recipe=recipe, model=model)
        classification = "full_state"
    elif state is not None:
        classification = "partial_state_not_full"
    else:
        classification = "weights_warmstart"
    # All feasible full-state validation occurs before this mutates adapter weights.
    loaded_modules = load_lora_state(model, path)
    return _HeartlibResume(path, mode, metadata, metadata_present, state, loaded_modules, classification)


def _restore_training_state(
    path: Path, *, optimizer: Any, scheduler: Any, scaler: Any, device: str,
    prepared: _HeartlibResume | None = None,
) -> tuple[int, int] | None:
    # The trainer passes the very state preflight validated, rather than reopening it.
    state = _load_training_state(path) if prepared is None else prepared.state
    mode = "native" if prepared is None else prepared.mode
    if state is None:
        return None
    if mode not in {"native", "full"}:
        raise ConfigError("HeartMuLa weights mode must not restore trainer state")
    _validate_training_state(state)
    numpy_state = None
    if mode == "full":
        for key, obj in (("optimizer_class", optimizer), ("scheduler_class", scheduler), ("scaler_class", scaler)):
            if state.get(key) != _class_id(type(obj)):
                raise ConfigError(f"HeartMuLa full restore has an incompatible {key}")
        numpy_state = _numpy_rng_from_snapshot(state["numpy_rng"])
    try:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if mode == "full":
            random.setstate(state["python_rng"])
            if numpy_state is not None:
                np.random.set_state(numpy_state)
            if str(device).startswith("cuda"):
                if not torch.cuda.is_available():
                    raise RuntimeError("owned CUDA device became unavailable")
                torch.cuda.set_rng_state(state["cuda_rng"], device)
        elif state.get("cuda_rng") is not None and str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    except Exception as error:
        raise ConfigError("HeartMuLa trainer state restoration failed; no fresh fallback") from error
    return state["epoch"], state["step"]


def _finish_heartlib_resume(
    prepared: _HeartlibResume, *, optimizer: Any, scheduler: Any, scaler: Any,
    device: str, epochs: int, log_event: LogFn,
) -> tuple[int, int]:
    if prepared.mode == "weights":
        epoch, step = 0, 0
        level = "info"
        message = "Loaded HeartMuLa adapter as a weights-only warm start; training state and progress are fresh."
    elif prepared.state is None:
        epoch, step = 0, int(prepared.metadata.get("step", 0))
        level = "warning"
        message = "HeartMuLa adapter has no trainer_state.pt; native resume uses weights and optional metadata step."
    else:
        restored = _restore_training_state(
            prepared.path, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            device=device, prepared=prepared,
        )
        if restored is None:
            raise ConfigError("HeartMuLa validated trainer state is unavailable; no fresh fallback")
        epoch, step = restored
        if epoch >= epochs:
            raise ConfigError("HeartMuLa resume requires trainer.epochs greater than the saved epoch")
        level = "info"
        message = f"Restored HeartMuLa {prepared.mode} resume state after epoch {epoch}."
    log_event(level, "resume", message, {
        "resume_mode": prepared.mode,
        "classification": prepared.classification,
        "compatibility": "unknown",
        "metadata_present": prepared.metadata_present,
        "trainer_state_inspected": prepared.mode != "weights",
        "epoch": epoch,
        "global_step": step,
        "loaded_modules": prepared.loaded_modules,
    })
    return epoch, step


def train_heartlib_lora(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    validate_resume_mode(config.trainer)
    variant_dir = expected_variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant, backend="heartlib")
    source = config.heartlib.token_source
    bridge_path = heartlib_bridge_path(config) if source == "bridge_experimental" else None
    if bridge_path is not None:
        check_bridge_checkpoint(bridge_path)
    if source in {"official_encoder", "bridge_experimental"}:
        validate_heartlib_codec_layout(variant_dir, official_encoder=source == "official_encoder")
    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for HeartMuLa.")
    source_dir = vendor_repo / "src"
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))

    from heartlib.heartcodec.modeling_heartcodec import HeartCodec
    from heartlib.heartmula.modeling_heartmula import HeartMuLa

    tokenizer = Tokenizer.from_file(str(variant_dir / "tokenizer.json"))
    gen_config = _read_json(variant_dir / "gen_config.json")
    try:
        heartmula_dir = heartmula_model_directory(variant_dir, config.trainer.model_variant)
    except ValueError as error:
        raise ConfigError(str(error)) from error

    # torch_dtype (not dtype=): the dtype alias only exists in newer transformers; the
    # heartlib training env pins 4.47. The codec must load WITHOUT device_map: the
    # accelerate loading path strictly sets its scalar VQ buffers ("initted", shape [])
    # from [1]-shaped checkpoint tensors and errors out.
    model = HeartMuLa.from_pretrained(heartmula_dir, device_map=config.trainer.device, torch_dtype=_precision_dtype(config.trainer.precision))
    freeze_module(model)
    if config.trainer.checkpoints_dir is None:
        raise ConfigError("trainer.checkpoints_dir is required for HeartMuLa.")
    num_quantizers = int(model.config.audio_num_codebooks)
    bridge_encoder = None
    if config.heartlib.token_source == "official_encoder":
        bridge_encoder = OfficialHeartCodecEncoder(
            codec_class=HeartCodec,
            decoder_dir=variant_dir / "HeartCodec-oss",
            encoder_dir=variant_dir / "HeartCodec-oss-encoder",
            device=config.trainer.device,
            codebooks=num_quantizers,
        )
    elif config.heartlib.token_source == "bridge_experimental":
        codec = load_heartcodec_compatible(HeartCodec, variant_dir / "HeartCodec-oss")
        freeze_module(codec)
        assert bridge_path is not None
        bridge_encoder = BridgeEncoder(bridge_path=bridge_path, codec=codec, device=config.trainer.device)
        del codec
    matched = apply_lora_adapters(
        model,
        target_modules=config.lora.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
        rank=config.lora.rank,
        alpha=config.lora.alpha,
        dropout=config.lora.dropout,
        bias_mode=config.lora.bias,
        **native_lora.adapter_options(config),
    )
    if not matched:
        raise ConfigError("No HeartMuLa linear modules matched the requested LoRA target_modules.")
    if config.trainer.gradient_checkpointing:
        # HeartMuLa bypasses PreTrainedModel.forward and calls its two transformer
        # stacks directly, so the standard Transformers switch cannot work. The
        # objective checkpoints those stack calls when this flag is enabled.
        model._heartlib_gradient_checkpointing = True
        model._arrietty_gc_installed = True
    # LoRALinear allocates its A/B on CPU; move the whole model after adapter injection
    # (same order as the other native backends) so adapters land on the training device.
    rope_modules = initialize_heartlib_rope_caches(model)
    if not rope_modules:
        raise ConfigError("HeartMuLa transformer exposes no RoPE modules to initialize.")
    # torchtune's rope_init builds new non-persistent buffers on CPU even when
    # the module weights already live on CUDA. Move once more after rebuilding.
    model.to(config.trainer.device)
    model.train()

    with optimize_loaded_model(model, config, device=config.trainer.device, log_event=log_event,
                               blocks=(*model.backbone.layers, *model.decoder.layers)):
        reviews = music_ar.records(config)
        if reviews and source != "exact":
            rows = music_ar.candidates(reviews, lambda path, rec, key: HeartlibRow(
                key, path, None, rec.prompt, rec.lyrics,
            ))
        else:
            rows = _read_rows(config)
            if reviews:
                rows = music_ar.from_manifest(reviews, rows, lambda row: row.audio_path)
        training_rows = music_ar.grouped(reviews, rows)
        preferences = music_ar.Preferences(config, model)
        loader = DataLoader(
            HeartlibDataset(training_rows),
            batch_size=config.trainer.batch_size,
            shuffle=True,
            collate_fn=lambda batch: batch,
        )
        recipe = _heartlib_resume_recipe(config, batches=len(loader))
        start_epoch = 0
        global_step = 0
        resume = None
        if config.trainer.resume_from is not None:
            resume = _prepare_heartlib_resume(config, model, recipe=recipe)

        cached = materialize_heartlib_cache(
            config, rows, model=model, tokenizer=tokenizer, gen_config=gen_config,
            num_quantizers=num_quantizers, bridge_encoder=bridge_encoder,
            load_audio=_load_audio, sample_rate=MUQ_SAMPLE_RATE, max_code=HEARTLIB_MAX_CODE,
            encoder_identity={
                "asset_manifest": source_signature(variant_dir / "asset-manifest.json"),
            } if source == "official_encoder" else (
                {"bridge_checkpoint": source_signature(bridge_path)} if bridge_path is not None else None
            ),
            log_event=log_event,
        )
        if cached and config.trainer.precompute_vae_latents and config.trainer.offload_after_precompute:
            bridge_encoder = None
            if torch.cuda.is_available() and str(config.trainer.device).startswith("cuda"):
                torch.cuda.empty_cache()
        if (getattr(config.lora, "loraplus_lr_ratio", 1) != 1
                or getattr(config.lora, "loraplus_lr_embedding", 0) > 0
                or getattr(config.trainer, "optimizer_type", "adamw") in ("muon", "came", "adamw8bit")):
            optimizer = native_lora.configured_optimizer(model, config)
        else:
            optimizer = _optimizer(config, list(iter_trainable_parameters(model)))
        average = music_ar.Average(model, config, optimizer, config.trainer.resume_from, preferences=preferences)
        grad_accum = recipe["gradient_accumulation"]
        # total_steps counts optimizer steps (not raw batches).
        total_steps = recipe["total_steps"]
        scheduler = get_scheduler(
            _scheduler_name(config.trainer.scheduler_type),
            optimizer=optimizer,
            num_warmup_steps=config.trainer.warmup_steps,
            num_training_steps=total_steps,
        )
        dtype = _precision_dtype(config.trainer.precision)
        scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16 and str(config.trainer.device).startswith("cuda"))
        if resume is not None:
            start_epoch, global_step = _finish_heartlib_resume(
                resume, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                device=config.trainer.device, epochs=config.trainer.epochs, log_event=log_event,
            )

        log_event(
            "info",
            "model",
            "Initialized HeartMuLa LoRA training.",
            {"matched_modules": matched, "examples": len(rows), "token_source": config.heartlib.token_source, "token_provenance": config.heartlib.token_provenance, "rope_modules": rope_modules},
        )
        optimizer.zero_grad(set_to_none=True)

        initial_step = global_step
        for epoch in range(start_epoch, config.trainer.epochs):
            epoch_start_step = global_step
            epoch_loss = 0.0
            for batch_index, batch in enumerate(loader):
                probability = scheduled_sampling_probability(
                    epoch, total_epochs=config.trainer.epochs,
                    start_epoch=config.heartlib.scheduled_sampling_start_epoch,
                    maximum=config.heartlib.scheduled_sampling_max_probability,
                )

                def prepare(row):
                    return prepare_heartlib_example(
                        row=row, payload=cached.get(row.example_id, {}), config=config,
                        model=model, tokenizer=tokenizer, gen_config=gen_config,
                        num_quantizers=num_quantizers, bridge_encoder=bridge_encoder,
                        probability=probability, dtype=dtype,
                        load_audio=_load_audio, **({"tokens": True} if reviews else {}),
                    )

                if reviews:
                    example_losses = [
                        preferences.example((record, (prepare(row) for row in rows)), lambda evaluate: evaluate())
                        for record, rows in batch
                    ]
                else:
                    example_losses = [prepare(row)() for row in batch]
                loss = torch.stack(example_losses).mean()
                # Normalize over the actual examples in this optimizer group. Dividing
                # every microbatch mean by grad_accum underweights a short final group
                # and gives a short final batch the same weight as a full batch.
                group_examples = _accumulation_group_examples(
                    batch_index, batches=len(loader), batch_size=config.trainer.batch_size,
                    examples=len(training_rows), accumulation=grad_accum,
                )
                scaled_loss = torch.stack(example_losses).sum() / group_examples

                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                epoch_loss += sum(float(item.detach().cpu()) for item in example_losses)

                # Step the optimizer every grad_accum batches, or at the end of the epoch.
                # With grad_accum=1, step after each batch.
                should_step = (batch_index + 1) % grad_accum == 0 or batch_index == len(loader) - 1
                if not should_step:
                    continue

                from arrietty.training.peft_native import optimizer_step

                if not optimizer_step(optimizer, scheduler, scaler, iter_trainable_parameters(model),
                                      config.trainer.max_grad_norm):
                    continue
                global_step += 1
                update_metrics(global_step, total_steps, {"loss": round(float(loss.detach().cpu()), 6), "lr": scheduler.get_last_lr()[0], "scheduled_sampling": probability})

            mean_loss = epoch_loss / max(len(training_rows), 1)
            epoch_payload: dict[str, Any] = {"loss": round(mean_loss, 6)}
            if torch.cuda.is_available() and str(config.trainer.device).startswith("cuda"):
                epoch_payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
            log_event("info", "epoch", f"Completed HeartMuLa epoch {epoch + 1}/{config.trainer.epochs}.", epoch_payload)
            if global_step == epoch_start_step:
                continue
            if config.trainer.save_every > 0 and (epoch + 1) % config.trainer.save_every == 0:
                checkpoint_dir = save_lora_checkpoint(
                    run_dir=run_dir,
                    model=model,
                    step=global_step,
                    metadata={
                        "backend": config.trainer.backend, "model_variant": config.trainer.model_variant,
                        "epoch": epoch + 1, "step": global_step, "loss": mean_loss,
                        "rank": config.lora.rank, "alpha": config.lora.alpha, "bias": config.lora.bias,
                        "dropout": config.lora.dropout, "token_source": config.heartlib.token_source,
                        "target_modules": config.lora.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
                        **native_lora.adapter_metadata(config),
                        "matched_modules": matched,
                    },
                )
                average.checkpoint(checkpoint_dir)
                _save_training_state(
                    checkpoint_dir, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                    epoch=epoch + 1, step=global_step, device=config.trainer.device, recipe=recipe,
                )

        if global_step == initial_step:
            raise ConfigError("HeartMuLa training completed without a successful optimizer step")
        average.checkpoint(run_dir / "final_adapter", final=True)
        final_dir = save_final_lora_adapter(
            run_dir=run_dir,
            model=model,
            metadata={
                "backend": config.trainer.backend,
                "model_variant": config.trainer.model_variant,
                "epoch": config.trainer.epochs,
                "step": global_step,
                "rank": config.lora.rank,
                "alpha": config.lora.alpha,
                "dropout": config.lora.dropout,
                "bias": config.lora.bias,
                "target_modules": config.lora.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
                **native_lora.adapter_metadata(config),
                "matched_modules": matched,
                "token_source": config.heartlib.token_source,
                "token_provenance": config.heartlib.token_provenance,
            },
        )
        _save_training_state(
            final_dir, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            epoch=config.trainer.epochs, step=global_step, device=config.trainer.device, recipe=recipe,
        )
        log_event("info", "complete", "HeartMuLa LoRA training complete.", {"final_adapter": str(final_dir)})
