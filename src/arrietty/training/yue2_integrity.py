"""Dataset integrity, deterministic splitting, and resume identities for YuE2.

The helpers in this module deliberately do not import torch or the YuE2 runtime.  They
can therefore be used while validating a run, before several gigabytes of model
weights are loaded.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from arrietty.config import ConfigError

FINGERPRINT_VERSION = 1
_SPLITS = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "dev": "validation",
}


@dataclass(frozen=True)
class SplitResult:
    """A leakage-safe train/validation partition."""

    train: list[dict[str, Any]]
    validation: list[dict[str, Any]]
    validation_groups: tuple[str, ...]
    explicit: bool


def content_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash file bytes without loading an audio or feature file into memory."""
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            while chunk := handle.read(chunk_size):
                digest.update(chunk)
    except OSError as exc:
        raise ConfigError(f"Could not hash YuE2 dataset file {path}: {exc}") from exc
    return digest.hexdigest()


def normalize_manifest_split(value: Any, *, row_number: int | None = None) -> str | None:
    raw = str(value or "").strip().lower()
    if not raw:
        return None
    try:
        return _SPLITS[raw]
    except KeyError as exc:
        where = f" row {row_number}" if row_number is not None else ""
        raise ConfigError(
            f"YuE2 manifest{where} has invalid split {value!r}; use train or validation"
        ) from exc


def reject_duplicate_audio(records: Sequence[Mapping[str, Any]]) -> None:
    """Reject byte-identical audio rows, including aliases of the same file."""
    seen: dict[str, Mapping[str, Any]] = {}
    for record in records:
        digest = record.get("audio_sha256")
        path = record.get("audio_path")
        if path is None:
            continue
        digest = str(digest or content_sha256(Path(path)))
        if digest in seen:
            first = seen[digest]
            raise ConfigError(
                "YuE2 manifest contains duplicate audio content in rows "
                f"{first.get('row_number', '?')} and {record.get('row_number', '?')} "
                f"(sha256 {digest[:12]})"
            )
        seen[digest] = record


def _group(record: Mapping[str, Any]) -> str:
    value = str(record.get("source_group") or "").strip()
    if value:
        return value
    # Old manifests remain usable.  A row-scoped fallback cannot promise that two
    # excerpts from one song stay together, so production manifests should provide
    # source_group explicitly.
    return f"row:{record.get('row_number', '?')}"


def select_validation_groups(
    records: Sequence[Mapping[str, Any]], target_rows: int, *, seed: int
) -> tuple[str, ...]:
    """Select whole source groups in a stable pseudo-random order.

    ``target_rows`` is a target rather than an exact count because a source group is
    never split.  At least one group is always retained for training.
    """
    if target_rows < 0:
        raise ConfigError("yue2.validation_rows must not be negative")
    if target_rows == 0:
        return ()
    if target_rows >= len(records):
        raise ConfigError("yue2.validation_rows must leave at least one training row")
    counts: dict[str, int] = {}
    for record in records:
        group = _group(record)
        counts[group] = counts.get(group, 0) + 1
    if len(counts) < 2:
        raise ConfigError(
            "YuE2 group-held validation requires at least two source_group values"
        )
    ranked = sorted(
        counts,
        key=lambda group: hashlib.sha256(f"{seed}\0{group}".encode("utf-8")).hexdigest(),
    )
    selected: list[str] = []
    selected_rows = 0
    for group in ranked:
        # The last source group must remain in train even when a large group causes
        # the requested row count to be exceeded.
        if len(selected) + 1 >= len(ranked):
            break
        selected.append(group)
        selected_rows += counts[group]
        if selected_rows >= target_rows:
            break
    if not selected:
        raise ConfigError("YuE2 validation split could not leave a training source group")
    return tuple(selected)


def split_records(
    records: Sequence[dict[str, Any]], *, validation_rows: int = 0,
    validation_fraction: float = 0.0, seed: int = 0, require_source_groups: bool = True,
) -> SplitResult:
    """Partition rows using explicit manifest splits or a group-held selection."""
    if not records:
        raise ConfigError("YuE2 dataset is empty")
    if not 0 <= validation_fraction < 1:
        raise ConfigError("yue2.validation_fraction must be within [0, 1)")
    reject_duplicate_audio(records)
    explicit_values = [normalize_manifest_split(record.get("split"), row_number=record.get("row_number"))
                       for record in records]
    has_explicit = any(value is not None for value in explicit_values)
    if has_explicit and any(value is None for value in explicit_values):
        raise ConfigError("YuE2 manifest split must be set on every row when any explicit split is used")

    if has_explicit:
        train = [record for record, split in zip(records, explicit_values) if split == "train"]
        validation = [record for record, split in zip(records, explicit_values) if split == "validation"]
        if not train:
            raise ConfigError("YuE2 explicit split must leave at least one training row")
        if validation and require_source_groups and any(
            not record.get("source_group_explicit") for record in records
        ):
            raise ConfigError(
                "YuE2 validation requires source groups on every row; set yue2.group_column "
                "and populate it in the manifest"
            )
        owners: dict[str, str] = {}
        for record, split in zip(records, explicit_values):
            group = _group(record)
            previous = owners.setdefault(group, str(split))
            if previous != split:
                raise ConfigError(
                    f"YuE2 source_group {group!r} crosses train and validation splits"
                )
        groups = tuple(sorted({_group(record) for record in validation}))
        return SplitResult(train, validation, groups, True)

    target_rows = validation_rows
    if target_rows == 0 and validation_fraction > 0:
        target_rows = max(1, round(len(records) * validation_fraction))
    if target_rows and require_source_groups and any(
        not record.get("source_group_explicit") for record in records
    ):
        raise ConfigError(
            "YuE2 validation requires source groups on every row; set yue2.group_column "
            "and populate it in the manifest"
        )
    groups = select_validation_groups(records, target_rows, seed=seed)
    selected = set(groups)
    train = [record for record in records if _group(record) not in selected]
    validation = [record for record in records if _group(record) in selected]
    return SplitResult(train, validation, groups, False)


def _canonical(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, set):
        return sorted(_canonical(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def canonical_fingerprint(payload: Any, *, namespace: str) -> str:
    envelope = {"namespace": namespace, "version": FINGERPRINT_VERSION, "payload": _canonical(payload)}
    encoded = json.dumps(envelope, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _file_identity(record: Mapping[str, Any], key: str) -> str | None:
    path = record.get(f"{key}_path")
    if path is None:
        return None
    cached = record.get(f"{key}_sha256")
    return str(cached or content_sha256(Path(path)))


def _record_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    semantic = record.get("semantic_tokens")
    return {
        "caption": str(record.get("caption") or ""),
        "lyrics": str(record.get("lyrics") or ""),
        "abc": str(record.get("abc") or ""),
        "source_group": _group(record),
        "split": normalize_manifest_split(record.get("split")),
        "audio_sha256": _file_identity(record, "audio"),
        "semantic_tokens_sha256": (
            canonical_fingerprint(list(semantic), namespace="yue2-semantic-tokens")
            if semantic is not None else _file_identity(record, "semantic_tokens")
        ),
        "latents_sha256": _file_identity(record, "latents"),
    }


def record_fingerprint(record: Mapping[str, Any]) -> str:
    return canonical_fingerprint(_record_payload(record), namespace="yue2-record")


def dataset_fingerprint(records: Sequence[Mapping[str, Any]]) -> str:
    """Identity of ordered examples and their content, independent of file paths."""
    return canonical_fingerprint(
        [_record_payload(record) for record in records], namespace="yue2-dataset"
    )


def split_fingerprint(split: SplitResult) -> str:
    return canonical_fingerprint(
        {
            "explicit": split.explicit,
            "train": [record_fingerprint(record) for record in split.train],
            "validation": [record_fingerprint(record) for record in split.validation],
        },
        namespace="yue2-split",
    )


def _fields(section: Any, names: Iterable[str]) -> dict[str, Any]:
    return {name: getattr(section, name, None) for name in names}


def training_fingerprint(config: Any, *, dataset_sha256: str, split_sha256: str) -> str:
    """Identity of settings that must remain fixed across exact resume.

    Logging, checkpoint cadence, paths, and device are omitted intentionally.  The
    epoch/step target remains part of the identity because it defines the learning-rate
    schedule; changing it would no longer be an exact resume.
    """
    trainer = config.trainer
    yue2 = config.yue2
    lora = getattr(config, "lora", None)
    evaluation = getattr(config, "eval", None)
    payload = {
        "dataset_sha256": dataset_sha256,
        "split_sha256": split_sha256,
        "trainer": _fields(trainer, (
            "model_variant", "precision", "batch_size", "gradient_accumulation",
            "epochs", "learning_rate", "warmup_steps", "weight_decay", "max_grad_norm",
            "optimizer_type", "scheduler_type", "quantization_mode",
            "phase_offload_mode", "block_swap_count",
        )),
        "lora": _fields(lora, ("rank", "alpha", "dropout", "bias", "target_modules")) if lora else None,
        "yue2": _fields(yue2, (
            "objective", "cot", "train_on_score", "ar_loss_weight", "nar_loss_weight",
            "score_dropout", "max_length", "gradient_checkpointing", "semantic_encoder",
            "regularizer_fraction", "nar_companion", "acoustic_window_frames", "nar_disk_kv_cache",
            "nar_timestep_sampler", "timestep_sampling", "ar_kl_weight",
            "projection_learning_rate", "max_train_steps",
        )),
        "seed": getattr(evaluation, "seed", None),
    }
    if hasattr(lora, "adapter_options"):
        options = lora.adapter_options()
        for key, default in (("loraplus_scope", "lora_ab"), ("loraplus_lr_embedding", 0.0)):
            if getattr(lora, key, default) != default:
                payload[key] = getattr(lora, key)
        if options or lora.loraplus_lr_ratio != 1 or lora.ema_mode in ("power", "exp"):
            payload["native"] = [options, lora.loraplus_lr_ratio, lora.ema_mode, lora.ema_power]
    return canonical_fingerprint(payload, namespace="yue2-training")


def validate_resume_fingerprints(metadata: Mapping[str, Any], *, dataset_sha256: str,
                                 split_sha256: str, training_sha256: str) -> None:
    """Fail closed when a fingerprinted checkpoint does not match this run."""
    expected = {
        "dataset_sha256": dataset_sha256,
        "split_sha256": split_sha256,
        "training_sha256": training_sha256,
    }
    for key, value in expected.items():
        if key not in metadata:
            raise ConfigError(f"YuE2 resume checkpoint is missing {key}")
        if metadata[key] != value:
            raise ConfigError(f"YuE2 resume {key} differs from this training run")
