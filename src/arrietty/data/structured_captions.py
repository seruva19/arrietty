"""Structured Captions (SCAPs) schema, deterministic prompt renderer, and hard token-budget guard."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any


_LEXICAL_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\sA-Za-z0-9]")


class StructuredCaptionError(ValueError):
    """Raised when a structured caption violates schema or rendering invariants."""


def _require_optional_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise StructuredCaptionError(f"{field_name} must be a string or None")
    cleaned = " ".join(value.split())
    return cleaned or None


def _normalize_str_tuple(values: Any, field_name: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        raw_items: Iterable[Any] = [part for part in values.replace("|", ",").split(",")]
    elif isinstance(values, Sequence) and not isinstance(values, (bytes, bytearray)):
        raw_items = values
    else:
        raise StructuredCaptionError(f"{field_name} must be a string or sequence of strings")

    seen: set[str] = set()
    normalized: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            raise StructuredCaptionError(f"{field_name} entries must be strings")
        cleaned = " ".join(item.split())
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            normalized.append(cleaned)
    return tuple(normalized)


def _normalize_extra_attributes(values: Any) -> tuple[tuple[str, str], ...]:
    if values is None:
        return ()
    pairs: list[tuple[Any, Any]]
    if isinstance(values, Mapping):
        pairs = list(values.items())
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
        pairs = []
        for entry in values:
            if (
                not isinstance(entry, Sequence)
                or isinstance(entry, (str, bytes, bytearray))
                or len(entry) != 2
            ):
                raise StructuredCaptionError("extra_attributes sequence items must be (key, value) pairs")
            pairs.append((entry[0], entry[1]))
    else:
        raise StructuredCaptionError("extra_attributes must be a mapping or sequence of (key, value) pairs")

    dedup: dict[str, tuple[str, str]] = {}
    for raw_key, raw_val in pairs:
        if not isinstance(raw_key, str) or not isinstance(raw_val, str):
            raise StructuredCaptionError("extra_attributes keys and values must be strings")
        key = " ".join(raw_key.split())
        val = " ".join(raw_val.split())
        if not key:
            raise StructuredCaptionError("extra_attributes keys must be non-empty")
        if not val:
            continue
        dedup[key.casefold()] = (key, val)
    return tuple(sorted(dedup.values(), key=lambda kv: (kv[0].casefold(), kv[0])))


def _require_finite_float(value: Any, field_name: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise StructuredCaptionError(f"{field_name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise StructuredCaptionError(f"{field_name} must be finite")
    return result


def tokenize_lexical(text: str) -> list[str]:
    """Deterministic subword-conservative lexical tokenizer for offline budget checks."""
    if not isinstance(text, str):
        raise StructuredCaptionError("Tokenizer input must be a string")
    if not text:
        return []
    return _LEXICAL_TOKEN_RE.findall(text)


def estimate_token_count(text: str) -> int:
    """Return deterministic offline token count estimate."""
    return len(tokenize_lexical(text))


def _format_seconds(seconds: float) -> str:
    return f"{seconds:.2f}s"


def _format_interval(start_sec: float, end_sec: float) -> str:
    for decimals in range(2, 10):
        start_fmt = f"{start_sec:.{decimals}f}"
        end_fmt = f"{end_sec:.{decimals}f}"
        if start_fmt != end_fmt:
            return f"{start_fmt}s-{end_fmt}s"
    return f"{start_sec:.9g}s-{end_sec:.9g}s"


def _format_bpm(bpm: float) -> str:
    rounded = round(bpm)
    if math.isclose(bpm, float(rounded), abs_tol=1e-4):
        return f"{int(rounded)} BPM"
    return f"{bpm:.1f} BPM"


@dataclass(frozen=True, slots=True)
class GlobalCaptionSpec:
    summary: str = ""
    genre: tuple[str, ...] = ()
    mood: tuple[str, ...] = ()
    instrumentation: tuple[str, ...] = ()
    bpm: float | None = None
    musical_key: str | None = None
    time_signature: str | None = None
    vocal_style: str | None = None
    production_tags: tuple[str, ...] = ()
    extra_attributes: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.summary, str):
            raise StructuredCaptionError("global.summary must be a string")
        object.__setattr__(self, "summary", " ".join(self.summary.split()))
        object.__setattr__(self, "genre", _normalize_str_tuple(self.genre, "global.genre"))
        object.__setattr__(self, "mood", _normalize_str_tuple(self.mood, "global.mood"))
        object.__setattr__(
            self,
            "instrumentation",
            _normalize_str_tuple(self.instrumentation, "global.instrumentation"),
        )
        if self.bpm is not None:
            bpm_val = _require_finite_float(self.bpm, "global.bpm")
            if not (0.0 < bpm_val <= 1000.0):
                raise StructuredCaptionError("global.bpm must be in (0, 1000]")
            object.__setattr__(self, "bpm", bpm_val)
        object.__setattr__(
            self, "musical_key", _require_optional_str(self.musical_key, "global.musical_key")
        )
        object.__setattr__(
            self,
            "time_signature",
            _require_optional_str(self.time_signature, "global.time_signature"),
        )
        object.__setattr__(
            self, "vocal_style", _require_optional_str(self.vocal_style, "global.vocal_style")
        )
        object.__setattr__(
            self,
            "production_tags",
            _normalize_str_tuple(self.production_tags, "global.production_tags"),
        )
        object.__setattr__(
            self, "extra_attributes", _normalize_extra_attributes(self.extra_attributes)
        )

    @property
    def is_empty(self) -> bool:
        return not any(
            (
                self.summary,
                self.genre,
                self.mood,
                self.instrumentation,
                self.bpm is not None,
                self.musical_key,
                self.time_signature,
                self.vocal_style,
                self.production_tags,
                self.extra_attributes,
            )
        )

    def ordered_clauses(self) -> list[tuple[str, str]]:
        """Return (field_name, clause_text) in deterministic retention-priority order."""
        clauses: list[tuple[str, str]] = []
        if self.summary:
            clauses.append(("summary", self.summary))
        if self.genre:
            clauses.append(("genre", f"genre: {', '.join(self.genre)}"))
        if self.instrumentation:
            clauses.append(("instrumentation", f"instruments: {', '.join(self.instrumentation)}"))
        if self.mood:
            clauses.append(("mood", f"mood: {', '.join(self.mood)}"))
        if self.bpm is not None:
            clauses.append(("bpm", f"tempo: {_format_bpm(self.bpm)}"))
        if self.musical_key:
            clauses.append(("musical_key", f"key: {self.musical_key}"))
        if self.time_signature:
            clauses.append(("time_signature", f"meter: {self.time_signature}"))
        if self.vocal_style:
            clauses.append(("vocal_style", f"vocals: {self.vocal_style}"))
        if self.production_tags:
            clauses.append(("production_tags", f"production: {', '.join(self.production_tags)}"))
        for attr_key, attr_val in self.extra_attributes:
            clauses.append((f"extra:{attr_key}", f"{attr_key}: {attr_val}"))
        return clauses

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> GlobalCaptionSpec:
        if payload is None:
            return cls()
        if not isinstance(payload, Mapping):
            raise StructuredCaptionError("global section must be a mapping")
        allowed = {
            "summary",
            "genre",
            "mood",
            "instrumentation",
            "bpm",
            "musical_key",
            "key",
            "time_signature",
            "vocal_style",
            "production_tags",
            "extra_attributes",
        }
        unknown = sorted(set(payload.keys()) - allowed)
        if unknown:
            raise StructuredCaptionError(f"Unknown global caption fields: {', '.join(unknown)}")
        musical_key = payload.get("musical_key", payload.get("key"))
        return cls(
            summary=payload.get("summary", ""),
            genre=payload.get("genre", ()),
            mood=payload.get("mood", ()),
            instrumentation=payload.get("instrumentation", ()),
            bpm=payload.get("bpm"),
            musical_key=musical_key,
            time_signature=payload.get("time_signature"),
            vocal_style=payload.get("vocal_style"),
            production_tags=payload.get("production_tags", ()),
            extra_attributes=payload.get("extra_attributes", ()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "genre": list(self.genre),
            "mood": list(self.mood),
            "instrumentation": list(self.instrumentation),
            "bpm": self.bpm,
            "musical_key": self.musical_key,
            "time_signature": self.time_signature,
            "vocal_style": self.vocal_style,
            "production_tags": list(self.production_tags),
            "extra_attributes": dict(self.extra_attributes),
        }


@dataclass(frozen=True, slots=True)
class TimeVaryingSegment:
    start_sec: float
    end_sec: float
    description: str
    section_label: str | None = None
    active_stems: tuple[str, ...] = ()
    energy: str | None = None

    def __post_init__(self) -> None:
        start = _require_finite_float(self.start_sec, "time_varying.start_sec")
        end = _require_finite_float(self.end_sec, "time_varying.end_sec")
        if start < 0.0:
            raise StructuredCaptionError("time_varying.start_sec must be >= 0")
        if end <= start:
            raise StructuredCaptionError("time_varying.end_sec must be > start_sec")
        if not isinstance(self.description, str):
            raise StructuredCaptionError("time_varying.description must be a string")
        desc = " ".join(self.description.split())
        if not desc:
            raise StructuredCaptionError("time_varying.description must be non-empty")
        object.__setattr__(self, "start_sec", start)
        object.__setattr__(self, "end_sec", end)
        object.__setattr__(self, "description", desc)
        object.__setattr__(
            self,
            "section_label",
            _require_optional_str(self.section_label, "time_varying.section_label"),
        )
        object.__setattr__(
            self,
            "active_stems",
            _normalize_str_tuple(self.active_stems, "time_varying.active_stems"),
        )
        object.__setattr__(
            self, "energy", _require_optional_str(self.energy, "time_varying.energy")
        )

    def sort_key(self) -> tuple[float, float, str, str, tuple[str, ...], str]:
        return (
            round(self.start_sec, 6),
            round(self.end_sec, 6),
            (self.section_label or "").casefold(),
            self.description.casefold(),
            tuple(s.casefold() for s in self.active_stems),
            (self.energy or "").casefold(),
        )

    def render_clause(self) -> str:
        header_parts = [_format_interval(self.start_sec, self.end_sec)]
        if self.section_label:
            header_parts.append(self.section_label)
        if self.active_stems:
            header_parts.append(f"stems: {', '.join(self.active_stems)}")
        if self.energy:
            header_parts.append(f"energy: {self.energy}")
        return f"[{' | '.join(header_parts)}] {self.description}"

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TimeVaryingSegment:
        if not isinstance(payload, Mapping):
            raise StructuredCaptionError("Each time_varying item must be a mapping")
        allowed = {
            "start_sec",
            "end_sec",
            "description",
            "caption",
            "section_label",
            "section",
            "active_stems",
            "energy",
        }
        unknown = sorted(set(payload.keys()) - allowed)
        if unknown:
            raise StructuredCaptionError(f"Unknown time_varying fields: {', '.join(unknown)}")
        if "start_sec" not in payload or "end_sec" not in payload:
            raise StructuredCaptionError("time_varying segment requires start_sec and end_sec")
        description = payload.get("description", payload.get("caption", ""))
        section_label = payload.get("section_label", payload.get("section"))
        return cls(
            start_sec=payload["start_sec"],
            end_sec=payload["end_sec"],
            description=description,
            section_label=section_label,
            active_stems=payload.get("active_stems", ()),
            energy=payload.get("energy"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "description": self.description,
            "section_label": self.section_label,
            "active_stems": list(self.active_stems),
            "energy": self.energy,
        }


@dataclass(frozen=True, slots=True)
class StructuredCaption:
    global_spec: GlobalCaptionSpec = field(default_factory=GlobalCaptionSpec)
    time_varying: tuple[TimeVaryingSegment, ...] = ()
    duration_sec: float | None = None
    allow_overlapping_segments: bool = True
    schema_version: str = "scaps.v1"

    def __post_init__(self) -> None:
        if not isinstance(self.global_spec, GlobalCaptionSpec):
            raise StructuredCaptionError("global_spec must be a GlobalCaptionSpec")
        if type(self.allow_overlapping_segments) is not bool:
            raise StructuredCaptionError("allow_overlapping_segments must be a boolean")
        if not isinstance(self.schema_version, str) or not self.schema_version.strip():
            raise StructuredCaptionError("schema_version must be a non-empty string")
        object.__setattr__(self, "schema_version", self.schema_version.strip())

        if not isinstance(self.time_varying, Sequence) or isinstance(
            self.time_varying, (str, bytes, bytearray)
        ):
            raise StructuredCaptionError("time_varying must be a sequence of TimeVaryingSegment")
        for seg in self.time_varying:
            if not isinstance(seg, TimeVaryingSegment):
                raise StructuredCaptionError("time_varying items must be TimeVaryingSegment instances")

        ordered = tuple(sorted(self.time_varying, key=lambda seg: seg.sort_key()))
        object.__setattr__(self, "time_varying", ordered)

        if self.duration_sec is not None:
            dur = _require_finite_float(self.duration_sec, "duration_sec")
            if dur <= 0.0:
                raise StructuredCaptionError("duration_sec must be > 0")
            object.__setattr__(self, "duration_sec", dur)
            for seg in ordered:
                if seg.end_sec > dur + 1e-6:
                    raise StructuredCaptionError(
                        f"Segment [{seg.start_sec:.2f}, {seg.end_sec:.2f}] exceeds duration_sec={dur:.2f}"
                    )

        if not self.allow_overlapping_segments and self.has_overlapping_segments:
            raise StructuredCaptionError("Overlapping time_varying segments are disallowed")

        if self.global_spec.is_empty and not ordered:
            raise StructuredCaptionError(
                "StructuredCaption requires non-empty global attributes or at least one time_varying segment"
            )

    @property
    def has_overlapping_segments(self) -> bool:
        for prev, curr in zip(self.time_varying, self.time_varying[1:]):
            if prev.end_sec > curr.start_sec + 1e-6:
                return True
        return False

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        allow_overlapping_segments: bool | None = None,
    ) -> StructuredCaption:
        if not isinstance(payload, Mapping):
            raise StructuredCaptionError("StructuredCaption payload must be a mapping")
        allowed = {
            "global",
            "global_spec",
            "time_varying",
            "duration_sec",
            "allow_overlapping_segments",
            "schema_version",
        }
        unknown = sorted(set(payload.keys()) - allowed)
        if unknown:
            raise StructuredCaptionError(f"Unknown structured caption fields: {', '.join(unknown)}")
        if "global" in payload and "global_spec" in payload:
            raise StructuredCaptionError("Specify only one of 'global' or 'global_spec'")
        raw_global = payload.get("global", payload.get("global_spec"))
        raw_segments = payload.get("time_varying", ())
        if not isinstance(raw_segments, Sequence) or isinstance(
            raw_segments, (str, bytes, bytearray)
        ):
            raise StructuredCaptionError("time_varying must be a sequence of segment mappings")
        overlap_flag = (
            payload.get("allow_overlapping_segments", True)
            if allow_overlapping_segments is None
            else allow_overlapping_segments
        )
        return cls(
            global_spec=GlobalCaptionSpec.from_dict(raw_global),
            time_varying=tuple(TimeVaryingSegment.from_dict(item) for item in raw_segments),
            duration_sec=payload.get("duration_sec"),
            allow_overlapping_segments=overlap_flag,
            schema_version=payload.get("schema_version", "scaps.v1"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "duration_sec": self.duration_sec,
            "allow_overlapping_segments": self.allow_overlapping_segments,
            "global": self.global_spec.to_dict(),
            "time_varying": [seg.to_dict() for seg in self.time_varying],
        }


@dataclass(frozen=True, slots=True)
class RenderedStructuredCaption:
    prompt: str
    token_count: int
    original_token_count: int
    max_tokens: int
    truncated: bool
    warnings: tuple[str, ...]
    warning_codes: tuple[str, ...]
    kept_segments: int
    dropped_segments: int
    dropped_global_fields: tuple[str, ...]
    has_overlapping_segments: bool
    content_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "token_count": self.token_count,
            "original_token_count": self.original_token_count,
            "max_tokens": self.max_tokens,
            "truncated": self.truncated,
            "warnings": list(self.warnings),
            "warning_codes": list(self.warning_codes),
            "kept_segments": self.kept_segments,
            "dropped_segments": self.dropped_segments,
            "dropped_global_fields": list(self.dropped_global_fields),
            "has_overlapping_segments": self.has_overlapping_segments,
            "content_sha256": self.content_sha256,
        }


def _count_with(text: str, tokenizer_fn: Callable[[str], Sequence[Any] | int] | None) -> int:
    if tokenizer_fn is None:
        return estimate_token_count(text)
    measured = tokenizer_fn(text)
    if type(measured) is int:
        if measured < 0:
            raise StructuredCaptionError("tokenizer_fn returned a negative token count")
        return measured
    if type(measured) is bool or not isinstance(measured, Sequence):
        raise StructuredCaptionError("tokenizer_fn must return a token sequence or integer count")
    return len(measured)


def _assemble_prompt(global_clauses: Sequence[str], segment_clauses: Sequence[str]) -> str:
    sections: list[str] = []
    if global_clauses:
        sections.append(f"Global: {'; '.join(global_clauses)}.")
    if segment_clauses:
        sections.append(f"Timeline: {'; '.join(segment_clauses)}.")
    return " ".join(sections)


def _hard_truncate_to_budget(
    text: str,
    max_tokens: int,
    count_fn: Callable[[str], int],
) -> str:
    """Guarantee count_fn(result) <= max_tokens even under arbitrary BPE tokenizers."""
    words = text.split()
    lo, hi = 0, len(words)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = " ".join(words[:mid])
        if count_fn(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1

    # Sub-word refinement on the next word if budget allows extra lexical/char prefix
    next_idx = best.split()
    if len(next_idx) < len(words):
        prefix = f"{best} " if best else ""
        rem_word = words[len(next_idx)]
        sub_tokens = list(_LEXICAL_TOKEN_RE.finditer(rem_word))
        for match in sub_tokens:
            trial = prefix + rem_word[: match.end()]
            if count_fn(trial) <= max_tokens:
                best = trial
            else:
                break
        if not best:
            # Character-level fallback when even the first sub-token exceeds max_tokens
            c_lo, c_hi = 0, len(rem_word)
            while c_lo <= c_hi:
                c_mid = (c_lo + c_hi) // 2
                trial = rem_word[:c_mid]
                if count_fn(trial) <= max_tokens:
                    best = trial
                    c_lo = c_mid + 1
                else:
                    c_hi = c_mid - 1

    # Non-monotonic BPE safety shrink loop
    while best and count_fn(best) > max_tokens:
        best = best[:-1].rstrip()
    if count_fn(best) > max_tokens:
        raise StructuredCaptionError(
            f"tokenizer_fn exceeds max_tokens={max_tokens} even on an empty prompt"
        )
    return best


def render_structured_caption(
    caption: StructuredCaption | Mapping[str, Any],
    *,
    max_tokens: int = 256,
    tokenizer_fn: Callable[[str], Sequence[Any] | int] | None = None,
) -> RenderedStructuredCaption:
    """Deterministically render a SCAP prompt with hard token-budget truncation guard."""
    if type(max_tokens) is not int or max_tokens < 1:
        raise StructuredCaptionError("max_tokens must be a positive integer")
    scap = (
        caption
        if isinstance(caption, StructuredCaption)
        else StructuredCaption.from_dict(caption)
    )
    count_fn = lambda s: _count_with(s, tokenizer_fn)  # noqa: E731

    named_global = scap.global_spec.ordered_clauses()
    global_texts = [text for _, text in named_global]
    segment_texts = [seg.render_clause() for seg in scap.time_varying]

    full_prompt = _assemble_prompt(global_texts, segment_texts)
    original_tokens = count_fn(full_prompt)

    warnings: list[str] = []
    warning_codes: list[str] = []
    if scap.has_overlapping_segments:
        warning_codes.append("overlapping_time_segments")
        warnings.append("time_varying contains overlapping timestamped intervals.")

    if original_tokens <= max_tokens:
        digest = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
        return RenderedStructuredCaption(
            prompt=full_prompt,
            token_count=original_tokens,
            original_token_count=original_tokens,
            max_tokens=max_tokens,
            truncated=False,
            warnings=tuple(warnings),
            warning_codes=tuple(warning_codes),
            kept_segments=len(segment_texts),
            dropped_segments=0,
            dropped_global_fields=(),
            has_overlapping_segments=scap.has_overlapping_segments,
            content_sha256=digest,
        )

    kept_segments = len(segment_texts)
    dropped_global: list[str] = []
    prompt = full_prompt

    # Stage 1: Drop trailing time_varying segments until budget is met.
    # Never drop below 1 segment when global_texts is empty, so non-empty captions
    # delegate to Stage 3 hard truncation rather than rendering an empty prompt.
    if segment_texts:
        min_keep = 0 if global_texts else 1
        found_fit = False
        for keep in range(len(segment_texts) - 1, min_keep - 1, -1):
            candidate = _assemble_prompt(global_texts, segment_texts[:keep])
            if count_fn(candidate) <= max_tokens:
                prompt = candidate
                kept_segments = keep
                found_fit = True
                break
        if not found_fit:
            kept_segments = min_keep
            prompt = _assemble_prompt(global_texts, segment_texts[:min_keep])

    dropped_segments = len(segment_texts) - kept_segments
    if dropped_segments > 0:
        warning_codes.append("time_varying_segments_truncated")
        warnings.append(
            f"Dropped {dropped_segments}/{len(segment_texts)} trailing time_varying segment(s) "
            f"to fit max_tokens={max_tokens} (original={original_tokens})."
        )

    # Stage 2: Drop lower-priority global fields if global clauses alone still exceed max_tokens.
    active_global = list(named_global)
    while len(active_global) > 1 and count_fn(_assemble_prompt([t for _, t in active_global], ())) > max_tokens:
        field_name, _ = active_global.pop()
        dropped_global.append(field_name)
        prompt = _assemble_prompt([t for _, t in active_global], ())

    if dropped_global:
        dropped_global.reverse()
        warning_codes.append("global_fields_truncated")
        warnings.append(
            f"Dropped {len(dropped_global)} lower-priority global field(s) "
            f"({', '.join(dropped_global)}) to fit max_tokens={max_tokens}."
        )

    # Stage 3: Hard token-cap truncation if the remaining seed clause still exceeds max_tokens.
    if count_fn(prompt) > max_tokens:
        prompt = _hard_truncate_to_budget(prompt, max_tokens, count_fn)
        warning_codes.append("hard_token_cap_applied")
        warnings.append(
            f"Applied hard lexical/subword cap at max_tokens={max_tokens} (original={original_tokens})."
        )
        if kept_segments > 0:
            if "Timeline:" not in prompt:
                actual_kept = 0
            else:
                timeline_body = prompt.split("Timeline:", 1)[1]
                if "[" not in timeline_body:
                    actual_kept = 0
                else:
                    actual_kept = 1
                    for idx in range(1, kept_segments):
                        if f"{segment_texts[idx - 1]}; [" in timeline_body:
                            actual_kept = idx + 1
                        else:
                            break
            if actual_kept < kept_segments:
                kept_segments = actual_kept
                dropped_segments = len(segment_texts) - kept_segments
                if "time_varying_segments_truncated" not in warning_codes:
                    warning_codes.append("time_varying_segments_truncated")
                    warnings.append(
                        f"Dropped {dropped_segments}/{len(segment_texts)} trailing time_varying segment(s) "
                        f"to fit max_tokens={max_tokens} (original={original_tokens})."
                    )

    final_tokens = count_fn(prompt)
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return RenderedStructuredCaption(
        prompt=prompt,
        token_count=final_tokens,
        original_token_count=original_tokens,
        max_tokens=max_tokens,
        truncated=True,
        warnings=tuple(warnings),
        warning_codes=tuple(warning_codes),
        kept_segments=kept_segments,
        dropped_segments=dropped_segments,
        dropped_global_fields=tuple(dropped_global),
        has_overlapping_segments=scap.has_overlapping_segments,
        content_sha256=digest,
    )
