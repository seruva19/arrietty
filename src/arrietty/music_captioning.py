"""Shared audio windowing and interchange format for music annotation."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass

from arrietty.config_base import ConfigError
from arrietty.configs.music_captioning import MAX_AUDIO_SECONDS, MODELS, STRUCTURE_ANNOTATORS, WINDOWED_CAPTIONERS


def _soundfile():
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ConfigError(
            "Music captioning audio inspection requires 'soundfile'; "
            "run inside a prepared backend environment or install the optional 'train' dependencies."
        ) from exc
    return sf

MANIFEST_COLUMNS = (
    "id", "audio_path", "caption", "short_caption", "genre", "mood", "instruments",
    "bpm", "key", "vocals", "lyrics", "structure_json", "model_id",
)
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".aiff", ".aif"}
SIDECAR_SUFFIX = ".caption.json"
MANIFEST_NAME = "manifest.csv"


@dataclass(frozen=True, slots=True)
class AudioWindow:
    start: int
    end: int
    rate: int

    @property
    def times(self):
        return {"start_sec": self.start / self.rate, "end_sec": self.end / self.rate}


def audio_windows(path, settings, backend=None):
    """Describe windows without loading the track or generating a redundant tail."""
    sf = _soundfile()
    try:
        info = sf.info(path)
    except sf.LibsndfileError as exc:
        raise ConfigError(f"Cannot read music captioning audio {path}: {exc}") from exc
    if not info.frames:
        raise ConfigError(f"Music captioning audio is empty: {path}")
    if settings.full_song_mode and backend not in WINDOWED_CAPTIONERS:
        limit = MAX_AUDIO_SECONDS.get(backend)
        if limit is None or info.frames <= limit * info.samplerate:
            yield AudioWindow(0, info.frames, info.samplerate)
            return
        if backend == "music_flamingo":
            raise ConfigError(f"Music Flamingo full-song audio exceeds {limit} seconds: {path}. "
                              "Disable full-song mode to caption it in windows.")
    window = max(1, round(settings.window_sec * info.samplerate))
    hop = max(1, round(settings.hop_sec * info.samplerate))
    for start in range(0, info.frames, hop):
        end = min(start + window, info.frames)
        yield AudioWindow(start, end, info.samplerate)
        if end == info.frames:
            break


def input_audio(source):
    if source and source.is_file():
        return [source]
    if source and source.is_dir():
        paths = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES)
        if paths:
            return paths
    raise ConfigError("Music captioning requires a local audio file or a folder containing supported audio.")


def manifest_rows(path, *, audio_dir=None):
    if path is None or not path.is_file():
        raise ConfigError(f"Music captioning CSV does not exist: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if "audio_path" not in (rows.fieldnames or ()):
            raise ConfigError("Music captioning CSV requires audio_path.")
        for row in rows:
            value = (row.get("audio_path") or "").strip()
            if not value:
                raise ConfigError(f"Music captioning CSV line {rows.line_num} requires audio_path.")
            source = type(path)(value)
            if source.is_absolute():
                resolved = source
            elif audio_dir is not None:
                resolved = audio_dir / source
                if len(source.parts) > 1 and not resolved.is_file() and (audio_dir / source.name).is_file():
                    resolved = audio_dir / source.name
            else:
                resolved = path.parent / source
            yield resolved, row


def _tempo_annotation(answer):
    token = r"<\|(\d{1,2}(?:\.\d+)?)\|>"
    patterns = {
        "instrument": r"([^\n<>]+?)\s+enters\s+at\s+" + token + r"\s+exits\s+at\s+" + token,
        "tempo": r"(\d+(?:\.\d+)?\s+BPM)\s+at\s+" + token,
        "chord": r"([\w#♭:./+-]+)\s+from\s+" + token + r"\s+to\s+" + token,
    }
    sections = re.split(r"\[(instrument|tempo|chord|stats)\]", answer, flags=re.I)
    spans, captions, stats = [], [], []
    for kind, body in zip(sections[1::2], sections[2::2], strict=True):
        kind = kind.lower()
        if kind == "stats":
            stats.append(body.strip())
            continue
        for label, start, *ends in re.findall(patterns[kind], body, flags=re.I):
            end = ends[0] if ends else start
            if float(start) <= float(end) <= 60:
                spans.append({"kind": kind, "start_sec": round(float(start), 1),
                              "end_sec": round(float(end), 1), "text": label.strip()})
        captions.append(re.sub(token, lambda match: f"{float(match[1]):.1f}s", body).strip())
    return {
        "caption": " ".join(captions + stats).strip() or answer,
        "timestamped_spans": spans,
        "stats": stats,
        "instruments": _unique(span["text"] for span in spans if span["kind"] == "instrument"),
        "bpm": "; ".join(_unique(span["text"].split()[0] for span in spans if span["kind"] == "tempo")),
    }


def _whisper_annotation(fields):
    mapped = {"overall sound": "caption", "instrumentation": "instruments", "tempo": "bpm",
              "genre": "genre", "mood": "mood", "vocals": "vocals"}
    row = {mapped.get(name.strip().lower(), name): value for name, value in fields.items()}
    if isinstance(row.get("bpm"), str):
        bpm = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:bpm|beats per minute)\b", row["bpm"], re.I)
        if bpm:
            row["bpm"] = bpm[1]
    return row


_FUTGA_BOUNDARY = re.compile(
    r"(?<![\d.])(\d+(?:\.\d+)?)\s*%?\s*(?:to|[-–—])\s*(\d+(?:\.\d+)?)\s*%"
    r"\s*\)?\s*[:.,-]?\s*", re.I,
)


def futga_annotation(answer, duration):
    """Convert explicit percentage ranges into window-relative seconds."""
    matches = list(_FUTGA_BOUNDARY.finditer(answer))
    transitions = []
    for index, match in enumerate(matches):
        start, end = map(float, match.groups())
        stop = matches[index + 1].start() if index + 1 < len(matches) else len(answer)
        if 0 <= start < end <= 100:
            transitions.append({"start_sec": round(start * duration / 100, 3),
                                "end_sec": round(end * duration / 100, 3),
                                "text": answer[match.end():stop].strip()})
    return {"caption": answer, "transitions": transitions}


def decode_annotation(raw, variant):
    whisper = variant in {"laion_music_whisper", "vocal_music_whisper"}
    if isinstance(raw, dict):
        return _whisper_annotation(raw) if whisper else raw
    answer = re.sub(r"^.*?</think>\s*", "", raw.strip(), count=1, flags=re.S)
    fenced = re.search(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", answer, flags=re.S)
    try:
        data = json.loads(fenced[1] if fenced else answer)
        if isinstance(data, dict):
            return _whisper_annotation(data) if whisper else data
    except json.JSONDecodeError:
        pass
    if whisper:
        fields = re.split(
            r"(?:\*\*)?\b(Overall Sound|Instrumentation|Tempo|Genre|Mood|Vocals)\s*(?:\*\*)?\s*:\s*(?:\*\*)?",
            answer, flags=re.I,
        )
        row = {name: value.strip() for name, value in zip(fields[1::2], fields[2::2], strict=True)}
        return {"caption": answer, **_whisper_annotation(row)}
    if variant == "tempo_rl_singletask_music":
        return _tempo_annotation(answer)
    if variant == "sonicverse_base":
        fields = re.split(r"^\s*(Key|Vocals|Instruments|Instrumentation|Mood|Genre|BPM):\s*",
                          answer, flags=re.I | re.M)
        labels = {name.lower().replace("instrumentation", "instruments"): value.strip()
                  for name, value in zip(fields[1::2], fields[2::2], strict=True)}
        return {"caption": fields[0].strip() or answer, **labels}
    if variant == "acestep_transcriber":
        _, found, lyrics = answer.partition("# Lyrics")
        lyrics = (lyrics if found else answer).strip()
        tags = re.findall(r"^\[([^\]\n]+)\]", lyrics, flags=re.M)
        return {"lyrics": lyrics, "sections": [{"label": tag} for tag in tags]}
    return {"caption": answer}


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list, bool)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    return value


def _text(value):
    if isinstance(value, list):
        return "\n".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in value)
    return str(value) if value else ""


def _unique(values):
    return list(dict.fromkeys(value for value in values if value))


def enrich_annotation(prior, annotation):
    """Keep existing manifest metadata and replace only fields emitted by the annotator."""
    result = {key: annotation[key] if annotation[key] != "" else prior.get(key) or ""
              for key in MANIFEST_COLUMNS[2:-2]}
    try:
        previous = json.loads(prior.get("structure_json") or "[]")
        if isinstance(previous, dict):
            previous = [previous]
        if not isinstance(previous, list) or not all(isinstance(item, dict) for item in previous):
            raise ValueError("expected a list of objects")
    except ValueError as exc:
        raise ConfigError(f"Invalid structure_json in source manifest for {prior.get('audio_path')}: {exc}") from exc

    current = json.loads(annotation["structure_json"])
    if previous and current and all(
        part.get("sections", []) and all(section.get("label") == "unclassified" for section in part["sections"])
        for part in current
    ):
        current = []
    timings = {"start_sec", "end_sec"}
    replaced = {key for part in current for key in part if key not in timings}
    if "sections" in replaced or "structure" in replaced:
        replaced.update({"sections", "structure", "label"})
    for part in previous:
        fields = {key: value for key, value in part.items() if key not in replaced}
        if fields.keys() - timings:
            current.append(fields)
    result["structure_json"] = json.dumps(current, ensure_ascii=False, allow_nan=False)
    return result


def _projected_structure(row, duration):
    """Re-express structure targets from the CPU adapter as window-local predictions."""
    structure = row.pop("structure", [])
    records = [structure] if isinstance(structure, dict) else structure
    try:
        for field in ("sections", "timestamped_lyrics"):
            spans = []
            for item in records:
                direct = field == "sections" and "label" in item
                offset = 0 if direct else item.get("start_sec", 0)
                for span in ([item] if direct else item.get(field, [])):
                    start = max(0, span["start_sec"] + offset)
                    end = min(duration, span["end_sec"] + offset)
                    if start < end:
                        spans.append({**span, "start_sec": start, "end_sec": end})
            if spans:
                row[field] = spans
    except (AttributeError, KeyError, TypeError) as exc:
        raise ConfigError("Projected music structure requires timestamped section or lyrics mappings.") from exc
    return row


def normalize_annotations(windows, variant):
    """Combine labels in input order and retain window-relative timing."""
    records = [decode_annotation(window["raw"], variant) for window in windows]
    if any(variant in MODELS[backend] for backend in STRUCTURE_ANNOTATORS):
        records = [
            _projected_structure(dict(row), window["end_sec"] - window["start_sec"])
            if row.get("engine") == "cpu_projection" else row
            for window, row in zip(windows, records, strict=True)
        ]
    captions = _unique(_text(row.get("caption") or row.get("prompt") or row.get("long_caption")) for row in records)
    caption = " ".join(captions)
    result = {
        "caption": caption,
        "short_caption": next((row["short_caption"] for row in records if row.get("short_caption")), caption[:160]),
        "lyrics": "\n".join(_unique(_text(row.get("lyrics") or row.get("timestamped_lyrics")) for row in records)),
    }
    for column in ("genre", "mood", "instruments", "bpm", "key", "vocals"):
        values = _unique(_cell(row.get(column)) for row in records)
        result[column] = "; ".join(map(str, values)) if len(values) > 1 else values[0] if values else ""
    structure = []
    for window, row in zip(windows, records, strict=True):
        fields = {key: row[key] for key in ("sections", "structure", "chords", "beats", "downbeats",
                                           "timestamped_lyrics", "timestamped_spans", "stats", "harmony", "timbre",
                                           "subgenre", "transitions") if row.get(key)}
        if isinstance(row.get("lyrics"), list):
            fields["timestamped_lyrics"] = row["lyrics"]
        if window.get("transitions"):
            fields["transitions"] = window["transitions"]
        if fields:
            structure.append({"start_sec": window["start_sec"], "end_sec": window["end_sec"], **fields})
    return {**result, "structure_json": json.dumps(structure, ensure_ascii=False, allow_nan=False)}
