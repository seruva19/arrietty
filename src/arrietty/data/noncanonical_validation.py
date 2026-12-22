"""Read-only preflight checks for native non-canonical datasets."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np


def _get(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def validate_noncanonical_dataset(config: Any) -> dict[str, Any]:
    backend = _get(_get(config, "trainer"), "backend")
    issues: list[dict[str, str]] = []
    limitations: list[str] = []

    def add(code: str, message: str, severity: str = "error") -> None:
        issues.append({"severity": severity, "code": code, "message": message})

    section = _get(config, str(backend), {})
    if backend == "deepafx_st":
        _deepafx(section, add)
        limitations.append("WAV headers, duration, sample rate, silence, and decoded samples are not inspected.")
    elif backend == "diffsinger":
        _diffsinger(section, add)
        limitations.append("Only the OpenCpop text/path contract is checked; audio content, alignment, and phoneme vocabulary are deferred to upstream binarization.")
    elif backend == "folkrnn":
        _folkrnn(section, add)
        limitations.append("The checkpoint vocabulary is not loaded, so corpus tokens are not proven compatible with the folk-rnn v2 vocabulary.")
    elif backend == "rule_guided_music":
        _rule_guided(section, add)
        limitations.append("Arrays are memory-mapped and structurally inspected; musical semantics and upstream augmentation are not executed.")
    else:
        add("unsupported_backend", f"No non-canonical dataset preflight exists for backend {backend!r}.")
        limitations.append("No dataset content was inspected.")
    return {"backend": backend, "compatible": not any(i["severity"] == "error" for i in issues),
            "issues": issues, "limitations": limitations}


def _configured(section: Any, key: str, add: Any) -> Path | None:
    value = _get(section, key)
    if value is None:
        add(f"missing_{key}", f"{key} is not configured.")
        return None
    return Path(value)


def _deepafx(section: Any, add: Any) -> None:
    path = _configured(section, "paired_manifest_csv", add)
    if path is None:
        return
    if not path.is_file():
        add("missing_manifest", f"DeepAFx-ST paired manifest is missing: {path}")
        return
    try:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["recording_wav_path"]:
                add("invalid_columns", "DeepAFx-ST manifest must contain only recording_wav_path.")
                return
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        add("unreadable_manifest", f"Cannot read DeepAFx-ST manifest as UTF-8 CSV: {exc}")
        return
    if not rows:
        add("empty_manifest", "DeepAFx-ST manifest has no recordings.")
    for number, row in enumerate(rows, 2):
        raw = row.get("recording_wav_path", "")
        target = (path.parent / raw).resolve()
        if not raw or not target.is_file() or target.suffix.lower() != ".wav":
            add("invalid_recording_path", f"Row {number} does not reference an existing WAV: {raw!r}")


def _diffsinger(section: Any, add: Any) -> None:
    root = _configured(section, "raw_data_dir", add)
    if root is None:
        return
    path = root / "transcriptions.txt"
    if not path.is_file():
        add("missing_transcriptions", f"OpenCpop transcriptions.txt is missing: {path}")
        return
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, UnicodeError) as exc:
        add("unreadable_transcriptions", f"Cannot read transcriptions.txt as UTF-8: {exc}")
        return
    if not lines:
        add("empty_transcriptions", "OpenCpop transcriptions.txt has no records.")
    seen: set[str] = set()
    for number, line in enumerate(lines, 1):
        fields = line.split("|")
        if len(fields) != 7 or any(not field.strip() for field in fields):
            add("invalid_transcription_row", f"Line {number} must have seven non-empty pipe-delimited fields.")
            continue
        item_id = fields[0].strip()
        if item_id in seen:
            add("duplicate_item_id", f"Line {number} repeats item ID {item_id!r}.")
        seen.add(item_id)
        if len({len(field.split()) for field in fields[2:]}) != 1:
            add("unaligned_token_fields", f"Line {number} has unequal phoneme/note/duration/slur token counts.")
        wav = root / "wavs" / f"{item_id}.wav"
        if not wav.is_file():
            add("missing_wav", f"Line {number} references missing WAV: {wav}")


def _folkrnn(section: Any, add: Any) -> None:
    path = _configured(section, "abc_corpus_path", add)
    if path is None:
        return
    if not path.is_file():
        add("missing_corpus", f"folk-rnn corpus is missing: {path}")
        return
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        add("unreadable_corpus", f"Cannot read folk-rnn corpus as UTF-8: {exc}")
        return
    if not any(block.split() for block in text.split("\n\n")):
        add("empty_corpus", "folk-rnn corpus contains no non-empty tune blocks.")


def _rule_guided(section: Any, add: Any) -> None:
    for field in ("train_csv", "test_csv"):
        path = _configured(section, field, add)
        if path is not None:
            _rule_csv(path, field, add)


def _rule_csv(path: Path, field: str, add: Any) -> None:
    if not path.is_file():
        add(f"missing_{field}", f"Rule-Guided {field} is missing: {path}")
        return
    count = 0
    try:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not {"midi_filename", "classes"}.issubset(reader.fieldnames or ()):
                add(f"invalid_{field}_columns", f"{field} requires midi_filename and classes columns.")
                return
            for number, row in enumerate(reader, 2):
                count += 1
                value = Path(row["midi_filename"])
                if not value.is_absolute():
                    add("relative_piano_roll_path", f"{field} row {number} path must be absolute: {value}")
                    continue
                if not value.is_file() or value.suffix.lower() != ".npy":
                    add("missing_piano_roll", f"{field} row {number} has no existing .npy: {value}")
                    continue
                try:
                    array = np.load(value, allow_pickle=False, mmap_mode="r")
                    if not isinstance(array, np.ndarray):
                        array.close()
                        add("invalid_piano_roll_format", f"{field} row {number} must be a single .npy array: {value}")
                        continue
                    if array.ndim != 3 or array.shape[:2] != (3, 128) or array.shape[2] < 2689:
                        add("invalid_piano_roll_shape", f"{field} row {number} must be 3x128x>=2689: {value}")
                    elif array.dtype != np.dtype("uint8") or bool(np.any(array > 127)):
                        add("invalid_piano_roll_values", f"{field} row {number} must be uint8 in 0..127: {value}")
                except (OSError, ValueError) as exc:
                    add("unreadable_piano_roll", f"Cannot safely load {value}: {exc}")
                try:
                    label = int(row["classes"])
                except (TypeError, ValueError):
                    add("invalid_class", f"{field} row {number} class is not an integer.")
                else:
                    if label not in (0, 1, 2):
                        add("invalid_class", f"{field} row {number} class must be 0, 1, or 2.")
    except (OSError, UnicodeError, csv.Error) as exc:
        add(f"unreadable_{field}", f"Cannot read {field} as UTF-8 CSV: {exc}")
        return
    if not count:
        add(f"empty_{field}", f"Rule-Guided {field} has no rows.")
