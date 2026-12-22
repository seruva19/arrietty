from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from uuid import uuid4


def _read_text(path: Path | None) -> str:
    if path is None or not path.exists():
        return "[Instrumental]"
    text = path.read_text(encoding="utf-8").strip()
    return text or "[Instrumental]"


def _split_tags(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.replace("|", ",").split(",") if item.strip()]


def _is_instrumental(row: dict[str, str], lyrics: str, tags: list[str]) -> bool:
    task = (row.get("task") or "").strip().lower()
    if "instrument" in task:
        return True
    if lyrics.strip() == "[Instrumental]":
        return True
    return any("instrumental" in tag.lower() for tag in tags)


def _caption_from_row(row: dict[str, str], tags: list[str], fallback_name: str) -> str:
    caption = (row.get("caption") or row.get("description") or "").strip()
    if caption:
        return caption
    title = (row.get("title") or "").strip()
    artist = (row.get("artist") or "").strip()
    parts = []
    if title:
        parts.append(title)
    if artist:
        parts.append(f"by {artist}")
    if tags:
        parts.append(", ".join(tags))
    if parts:
        return " ".join(parts)
    return fallback_name.replace("_", " ").replace("-", " ")


def _session_row_id(
    row: dict[str | None, str | list[str] | None], source: Path, index: int,
) -> str:
    # DictReader can also retain surplus CSV fields under a None key. Encoding
    # sorted pairs preserves those values without mixing incomparable key types.
    row_items = sorted(row.items(), key=lambda item: (item[0] is None, item[0] or ""))
    material = json.dumps(
        {"row": row_items, "source_path": str(source), "row_index": index},
        sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return "row-" + hashlib.sha256(material).hexdigest()


def _unique_audio_alias(source: Path, output_json: Path, sample_id: str, index: int) -> Path:
    alias_dir = output_json.parent / ".acestep-audio"
    alias_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", sample_id).strip("-.") or "sample"
    alias = alias_dir / f"{safe_id}-{index:06d}-{source.name}"
    if alias.exists():
        try:
            if os.path.samefile(source, alias):
                return alias
        except OSError:
            pass
        alias.unlink()
    try:
        os.link(source, alias)
    except OSError:
        try:
            alias.symlink_to(source)
        except OSError:
            shutil.copy2(source, alias)
    return alias


def build_acestep_dataset_json(
    manifest_csv: Path,
    output_json: Path,
    *,
    dataset_name: str,
    custom_tag: str = "",
    tag_position: str = "prepend",
    genre_ratio: int = 0,
    all_instrumental: bool = False,
    for_cache_session: bool = False,
) -> dict[str, object]:
    """Build ACE-Step input; the opt-in mode is only for Cache Session consumers.

    Session mode retains resolved sources and stable missing-row IDs. It does
    not establish cache reuse; non-Session consumers need the default aliases.
    """
    if type(for_cache_session) is not bool:
        raise TypeError("for_cache_session must be a bool")

    manifest_csv = manifest_csv.resolve()
    output_json = output_json.resolve()

    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if (row.get("split") or "").strip() in ("", "train")]
    basename_counts = Counter(Path((row.get("audio_path") or "").strip()).name for row in rows)

    samples: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        audio_raw = (row.get("audio_path") or "").strip()
        if not audio_raw:
            continue
        audio_path = (manifest_csv.parent / audio_raw).resolve()
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        if for_cache_session:
            sample_id = (row.get("id") or "").strip()
            if not sample_id:
                sample_id = _session_row_id(row, audio_path, index)
        else:
            sample_id = (row.get("id") or uuid4().hex[:8]).strip()
            if basename_counts[audio_path.name] > 1:
                audio_path = _unique_audio_alias(audio_path, output_json, sample_id, index)

        lyrics_raw = (row.get("lyrics_path") or "").strip()
        lyrics_path = (manifest_csv.parent / lyrics_raw).resolve() if lyrics_raw else None
        tags = _split_tags(row.get("tags"))
        lyrics = _read_text(lyrics_path)
        instrumental = _is_instrumental(row, lyrics, tags)
        sample = {
            "id": sample_id,
            "audio_path": (
                str(audio_path) if for_cache_session or not audio_path.is_relative_to(output_json.parent)
                else audio_path.relative_to(output_json.parent)
            ),
            "filename": audio_path.name,
            "caption": _caption_from_row(row, tags, audio_path.stem),
            "genre": (row.get("genre") or "").strip(),
            "lyrics": "[Instrumental]" if instrumental else lyrics,
            "raw_lyrics": "" if instrumental else lyrics,
            "formatted_lyrics": "[Instrumental]" if instrumental else lyrics,
            "bpm": int(float(row["bpm"])) if row.get("bpm") else None,
            "keyscale": (row.get("key") or "").strip(),
            "timesignature": (row.get("time_signature") or "").strip(),
            "duration": float(row["duration_sec"]) if row.get("duration_sec") else 0.0,
            "language": (row.get("language") or "unknown").strip() or "unknown",
            "is_instrumental": instrumental,
            "custom_tag": (row.get("custom_tag") or custom_tag or "").strip(),
            "labeled": True,
            "prompt_override": (row.get("prompt_override") or "").strip() or None,
        }
        if isinstance(sample["audio_path"], Path):
            sample["audio_path"] = sample["audio_path"].as_posix()
        samples.append(sample)

    payload = {
        "metadata": {
            "name": dataset_name,
            "custom_tag": custom_tag,
            "tag_position": tag_position,
            "num_samples": len(samples),
            "all_instrumental": all_instrumental,
            "genre_ratio": genre_ratio,
        },
        "samples": samples,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
