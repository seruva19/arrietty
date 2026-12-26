"""Verifiable Vocal PER and Graded Multi-Constraint MIR rewards (0% GPU, pure CPU)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping, Sequence
import unicodedata

import numpy as np

from arrietty.audio_loudness import RATE, true_peak
from arrietty.config_base import ConfigError
from arrietty.training.audio_metrics import _resample_np, _to_stereo_np, measure_lufs
from arrietty.training.music_dataset_prep import analyze_frames, estimate_bpm

PROVENANCE_ASR_TRANSCRIPT = "asr_transcript"
PROVENANCE_FORCED_ALIGNMENT = "forced_alignment"
VALID_PER_PROVENANCES = (PROVENANCE_ASR_TRANSCRIPT, PROVENANCE_FORCED_ALIGNMENT)

DETERMINISTIC_SIGNAL_KEYS = (
    "integrated_lufs",
    "true_peak_dbtp",
    "stereo_phase_corr",
    "clip_ratio",
)
ESTIMATED_MIR_KEYS = (
    "bpm_deviation",
    "key_match",
    "chord_adherence",
)

_ARPABET_BASE = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AX", "AY",
    "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K", "L",
    "M", "N", "NG", "OW", "OY", "P", "R", "S",
    "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
    "SIL", "SP", "SPN",
})

_IPA_HINT_CHARS = frozenset("æɑɒɔəɚɜɛɪʊʌʃʒθðŋʧʤˈˌːɾʔɲʎɣβɸ")

_GRAPHEME_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tion", ("SH", "AX", "N")),
    ("sion", ("ZH", "AX", "N")),
    ("ough", ("OW",)),
    ("ight", ("AY", "T")),
    ("igh", ("AY",)),
    ("tch", ("CH",)),
    ("dge", ("JH",)),
    ("sh", ("SH",)),
    ("ch", ("CH",)),
    ("th", ("TH",)),
    ("ph", ("F",)),
    ("wh", ("W",)),
    ("ng", ("NG",)),
    ("qu", ("K", "W")),
    ("ck", ("K",)),
    ("ee", ("IY",)),
    ("ea", ("IY",)),
    ("oo", ("UW",)),
    ("ou", ("AW",)),
    ("ow", ("OW",)),
    ("ai", ("EY",)),
    ("ay", ("EY",)),
    ("oi", ("OY",)),
    ("oy", ("OY",)),
    ("ar", ("AA", "R")),
    ("er", ("ER",)),
    ("ir", ("ER",)),
    ("ur", ("ER",)),
    ("or", ("AO", "R")),
)

_SINGLE_LETTER_MAP: dict[str, tuple[str, ...]] = {
    "a": ("AE",),
    "b": ("B",),
    "c": ("K",),
    "d": ("D",),
    "e": ("EH",),
    "f": ("F",),
    "g": ("G",),
    "h": ("HH",),
    "i": ("IH",),
    "j": ("JH",),
    "k": ("K",),
    "l": ("L",),
    "m": ("M",),
    "n": ("N",),
    "o": ("AA",),
    "p": ("P",),
    "q": ("K",),
    "r": ("R",),
    "s": ("S",),
    "t": ("T",),
    "u": ("AH",),
    "v": ("V",),
    "w": ("W",),
    "x": ("K", "S"),
    "y": ("Y",),
    "z": ("Z",),
}

_NOTE_TO_PC: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}
_PC_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_KRUMHANSL_MAJOR = np.asarray(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KRUMHANSL_MINOR = np.asarray(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
_CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7),
    "maj": (0, 4, 7),
    "major": (0, 4, 7),
    "m": (0, 3, 7),
    "min": (0, 3, 7),
    "minor": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "min7": (0, 3, 7, 10),
    "5": (0, 7),
}


@dataclass(frozen=True, slots=True)
class VocalPerResult:
    per: float
    reward: float
    substitutions: int
    deletions: int
    insertions: int
    ref_length: int
    hyp_length: int
    provenance: str
    is_independent_transcript: bool
    token_mode_used: str
    alignment_confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "per": float(round(self.per, 6)),
            "reward": float(round(self.reward, 6)),
            "substitutions": int(self.substitutions),
            "deletions": int(self.deletions),
            "insertions": int(self.insertions),
            "ref_length": int(self.ref_length),
            "hyp_length": int(self.hyp_length),
            "provenance": self.provenance,
            "is_independent_transcript": bool(self.is_independent_transcript),
            "token_mode_used": self.token_mode_used,
            "alignment_confidence": (
                None if self.alignment_confidence is None else float(round(self.alignment_confidence, 6))
            ),
        }


@dataclass(frozen=True, slots=True)
class MirTargetConstraints:
    # Deterministic signal targets (BS.1770 / sample-accurate DSP)
    target_lufs: float = -14.0
    lufs_tolerance_db: float = 2.0
    max_true_peak_dbtp: float = -1.0
    min_stereo_phase_corr: float = 0.0
    max_stereo_phase_corr: float = 0.995
    require_stereo_width: bool = False
    max_clip_ratio: float = 0.001
    clip_sample_threshold: float = 0.999

    # Estimated MIR targets (heuristic / spectral-chroma estimators)
    target_bpm: float | None = None
    bpm_tolerance: float = 3.0
    bpm_decay_scale: float = 15.0
    allow_octave_bpm: bool = False
    target_key: str | None = None
    target_chords: tuple[str, ...] = ()
    chord_saturation_cosine: float = 0.85

    # Graded aggregation & anti-gaming entropy/diversity settings
    deterministic_weight: float = 0.6
    estimated_weight: float = 0.4
    diversity_penalty_weight: float = 0.25
    min_temporal_entropy: float = 0.35
    batch_similarity_ceiling: float = 0.94

    def __post_init__(self) -> None:
        if not math.isfinite(self.target_lufs) or not math.isfinite(self.max_true_peak_dbtp):
            raise ConfigError("target_lufs and max_true_peak_dbtp must be finite")
        if self.lufs_tolerance_db < 0 or not math.isfinite(self.lufs_tolerance_db):
            raise ConfigError("lufs_tolerance_db must be finite and non-negative")
        if not (-1.0 <= self.min_stereo_phase_corr <= self.max_stereo_phase_corr <= 1.0):
            raise ConfigError("Invalid stereo phase correlation bounds")
        if not (0.0 <= self.max_clip_ratio <= 1.0) or not (0.5 <= self.clip_sample_threshold <= 1.0):
            raise ConfigError("Invalid clip_ratio or clip_sample_threshold bounds")
        if self.target_bpm is not None and (not math.isfinite(self.target_bpm) or self.target_bpm <= 0):
            raise ConfigError("target_bpm must be positive and finite when set")
        if self.bpm_tolerance < 0 or self.bpm_decay_scale <= 0:
            raise ConfigError("bpm_tolerance must be >= 0 and bpm_decay_scale > 0")
        if self.target_key is not None:
            _parse_key_signature(self.target_key)
        for chord in self.target_chords:
            _chord_template(chord)
        if (
            self.deterministic_weight < 0
            or self.estimated_weight < 0
            or (self.deterministic_weight + self.estimated_weight) <= 0
        ):
            raise ConfigError("deterministic_weight and estimated_weight must be non-negative with positive sum")
        if not (0.0 <= self.diversity_penalty_weight <= 1.0):
            raise ConfigError("diversity_penalty_weight must be within [0.0, 1.0]")


@dataclass(frozen=True, slots=True)
class GradedMirResult:
    total_score: float
    deterministic_score: float
    estimated_score: float
    diversity_penalty: float
    deterministic_metrics: Mapping[str, float] = field(default_factory=dict)
    deterministic_grades: Mapping[str, float] = field(default_factory=dict)
    estimated_metrics: Mapping[str, Any] = field(default_factory=dict)
    estimated_grades: Mapping[str, float] = field(default_factory=dict)
    anti_gaming_diagnostics: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_score": float(round(self.total_score, 6)),
            "deterministic_score": float(round(self.deterministic_score, 6)),
            "estimated_score": float(round(self.estimated_score, 6)),
            "diversity_penalty": float(round(self.diversity_penalty, 6)),
            "deterministic_signal": {
                "tier": "deterministic_dsp",
                "metrics": {k: float(round(float(v), 6)) for k, v in self.deterministic_metrics.items()},
                "grades": {k: float(round(float(v), 6)) for k, v in self.deterministic_grades.items()},
            },
            "estimated_mir": {
                "tier": "estimated_mir",
                "metrics": {
                    k: (float(round(v, 6)) if isinstance(v, (int, float)) else v)
                    for k, v in self.estimated_metrics.items()
                },
                "grades": {k: float(round(float(v), 6)) for k, v in self.estimated_grades.items()},
            },
            "anti_gaming": {k: float(round(float(v), 6)) for k, v in self.anti_gaming_diagnostics.items()},
        }


def _strip_lyric_annotations(text: str) -> str:
    norm = unicodedata.normalize("NFKC", str(text or ""))
    norm = re.sub(r"\[[^\]]*\]", " ", norm)
    norm = re.sub(r"\(\s*\*\s*\)", " ", norm)
    return norm.strip()


def _looks_like_phoneme_tokens(raw_text: str) -> bool:
    stripped = raw_text.strip()
    if not stripped:
        return False
    if len(stripped) >= 2 and stripped.startswith("/") and stripped.endswith("/"):
        return True
    if any(ch in _IPA_HINT_CHARS for ch in stripped):
        return True
    parts = [p for p in re.split(r"[\s/|-]+", stripped) if p]
    if not parts:
        return False
    arpabet_matches = sum(
        1 for tok in parts if re.sub(r"[012]$", "", tok.upper()) in _ARPABET_BASE
    )
    has_stress_digit = any(re.search(r"^[A-Za-z]{1,3}[012]$", tok) for tok in parts)
    if has_stress_digit and arpabet_matches >= max(1, int(0.7 * len(parts))):
        return True
    all_upper = all(tok == tok.upper() and tok.isalpha() for tok in parts)
    return bool(all_upper and len(parts) >= 2 and arpabet_matches == len(parts))


def _word_to_phonemes(word: str) -> list[str]:
    w = word.casefold()
    if not w:
        return []
    # Handle silent trailing 'e' on multi-letter ASCII words (e.g. "make", "time").
    trim_silent_e = (
        len(w) >= 4
        and w.isascii()
        and w.isalpha()
        and w.endswith("e")
        and not w.endswith(("ee", "le", "he", "me", "be", "we"))
        and w[-2] not in "aeiouy"
    )
    work = w[:-1] if trim_silent_e else w
    out: list[str] = []
    idx = 0
    n = len(work)
    while idx < n:
        matched = False
        for pat, phones in _GRAPHEME_RULES:
            if work.startswith(pat, idx):
                out.extend(phones)
                idx += len(pat)
                matched = True
                break
        if matched:
            continue
        ch = work[idx]
        # Collapse double ASCII consonants ("ll" -> "l", "ss" -> "s").
        if idx + 1 < n and work[idx + 1] == ch and ch.isascii() and ch.isalpha() and ch not in "aeiou":
            idx += 1
        if ch in _SINGLE_LETTER_MAP:
            out.extend(_SINGLE_LETTER_MAP[ch])
        elif ch.isalnum():
            out.append(ch.upper())
        idx += 1
    return out


def normalize_phoneme_sequence(
    value: str | Sequence[str],
    *,
    token_mode: str = "auto",
    strip_stress: bool = True,
) -> tuple[tuple[str, ...], str]:
    """Deterministically normalize lyrics or explicit phoneme sequences into phoneme tokens."""
    if token_mode not in ("auto", "phoneme_tokens", "grapheme_phoneme"):
        raise ConfigError(f"Unsupported Vocal PER token_mode: {token_mode!r}")

    if isinstance(value, (list, tuple)):
        if any(not isinstance(item, str) for item in value):
            raise ConfigError("Phoneme sequence items must be strings")
        raw_tokens = [unicodedata.normalize("NFKC", item).strip().strip("/") for item in value]
        cleaned: list[str] = []
        for tok in raw_tokens:
            if not tok:
                continue
            t = re.sub(r"[ˈˌː]", "", tok) if strip_stress else tok
            t_up = re.sub(r"[012]$", "", t.upper()) if strip_stress else t.upper()
            cleaned.append(t_up if t_up in _ARPABET_BASE or t.isascii() else t.casefold())
        return tuple(cleaned), "phoneme_tokens"

    if not isinstance(value, str):
        raise ConfigError("Vocal PER expects string or sequence of phoneme token strings")

    stripped = _strip_lyric_annotations(value)
    if not stripped:
        return (), ("phoneme_tokens" if token_mode == "phoneme_tokens" else "grapheme_phoneme")

    resolved_mode = token_mode
    if resolved_mode == "auto":
        resolved_mode = "phoneme_tokens" if _looks_like_phoneme_tokens(stripped) else "grapheme_phoneme"

    if resolved_mode == "phoneme_tokens":
        inner = stripped.strip("/").strip()
        parts = [p for p in re.split(r"[\s/|-]+", inner) if p]
        tokens: list[str] = []
        for part in parts:
            tok = re.sub(r"[ˈˌː.,!?;:\"'()]", "", part) if strip_stress else re.sub(r"[.,!?;:\"'()]", "", part)
            if not tok:
                continue
            cand_up = re.sub(r"[012]$", "", tok.upper()) if strip_stress else tok.upper()
            if cand_up in _ARPABET_BASE or tok.isascii():
                tokens.append(cand_up)
            else:
                tokens.append(tok.casefold())
        return tuple(tokens), "phoneme_tokens"

    words = re.findall(r"[^\W_]+", stripped.casefold(), flags=re.UNICODE)
    out_phones: list[str] = []
    for word in words:
        out_phones.extend(_word_to_phonemes(word))
    return tuple(out_phones), "grapheme_phoneme"


def _levenshtein_counts(ref: Sequence[str], hyp: Sequence[str]) -> tuple[int, int, int]:
    """Return exact (substitutions, deletions, insertions) via optimal edit backtrace."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, m
    if m == 0:
        return 0, n, 0

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    op = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        op[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        op[0][j] = "I"

    for i in range(1, n + 1):
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            sub_cost = 0 if r_tok == hyp[j - 1] else 1
            c_sub = dp[i - 1][j - 1] + sub_cost
            c_del = dp[i - 1][j] + 1
            c_ins = dp[i][j - 1] + 1
            best = min(c_sub, c_del, c_ins)
            dp[i][j] = best
            if best == c_sub:
                op[i][j] = "M" if sub_cost == 0 else "S"
            elif best == c_del:
                op[i][j] = "D"
            else:
                op[i][j] = "I"

    subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        step = op[i][j]
        if step == "M":
            i -= 1
            j -= 1
        elif step == "S":
            subs += 1
            i -= 1
            j -= 1
        elif step == "D":
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs, dels, ins


def compute_vocal_per(
    reference: str | Sequence[str],
    hypothesis: str | Sequence[str] | Mapping[str, Any],
    *,
    provenance: str = PROVENANCE_ASR_TRANSCRIPT,
    token_mode: str = "auto",
    strip_stress: bool = True,
    alignment_confidence: float | None = None,
    require_independent_asr: bool = False,
) -> VocalPerResult:
    """Compute phoneme error rate (PER) with strict provenance enforcement.

    Forced-alignment posteriors/confidences are never conflated with true
    substitution/deletion/insertion PER: passing a numeric confidence instead
    of a decoded hypothesis raises ``ConfigError``, and ``alignment_confidence``
    is isolated in diagnostic metadata without altering ``per`` or ``reward``.
    """
    if isinstance(hypothesis, Mapping):
        if "hypothesis" not in hypothesis:
            raise ConfigError(
                "Vocal PER mapping payload must include a decoded 'hypothesis' string/sequence "
                "(alignment confidence alone cannot substitute for PER)"
            )
        provenance = str(hypothesis.get("provenance", provenance))
        if alignment_confidence is None and hypothesis.get("alignment_confidence") is not None:
            alignment_confidence = float(hypothesis["alignment_confidence"])
        hypothesis = hypothesis["hypothesis"]

    if isinstance(hypothesis, (int, float, bool)) or hypothesis is None:
        raise ConfigError(
            "Forced-alignment confidence or numeric score cannot substitute for substitution/deletion PER"
        )
    if provenance not in VALID_PER_PROVENANCES:
        raise ConfigError(
            f"Invalid Vocal PER provenance {provenance!r}; expected one of {VALID_PER_PROVENANCES}"
        )
    if require_independent_asr and provenance != PROVENANCE_ASR_TRANSCRIPT:
        raise ConfigError(
            f"Independent ASR transcript required for Vocal PER, got provenance={provenance!r}"
        )
    if alignment_confidence is not None:
        if (
            isinstance(alignment_confidence, bool)
            or not isinstance(alignment_confidence, (int, float))
            or not math.isfinite(float(alignment_confidence))
            or not (0.0 <= float(alignment_confidence) <= 1.0)
        ):
            raise ConfigError("alignment_confidence must be a finite float within [0.0, 1.0]")
        alignment_confidence = float(alignment_confidence)

    # Resolve auto mode consistently across the (reference, hypothesis) pair so
    # ARPAbet/IPA references compare in the same token space as prose hypotheses.
    resolved_mode = token_mode
    if resolved_mode == "auto":
        ref_is_seq = isinstance(reference, (list, tuple))
        hyp_is_seq = isinstance(hypothesis, (list, tuple))
        if ref_is_seq and hyp_is_seq:
            resolved_mode = "phoneme_tokens"
        elif not ref_is_seq and not hyp_is_seq:
            ref_strip = _strip_lyric_annotations(str(reference))
            hyp_strip = _strip_lyric_annotations(str(hypothesis))
            both_phonemic = (
                (not ref_strip or _looks_like_phoneme_tokens(ref_strip))
                and (not hyp_strip or _looks_like_phoneme_tokens(hyp_strip))
                and (bool(ref_strip) or bool(hyp_strip))
            )
            resolved_mode = "phoneme_tokens" if both_phonemic else "grapheme_phoneme"
        else:
            resolved_mode = "phoneme_tokens"

    if resolved_mode == "phoneme_tokens":
        ref_tokens, _ = (
            normalize_phoneme_sequence(reference, token_mode="phoneme_tokens", strip_stress=strip_stress)
            if isinstance(reference, (list, tuple)) or _looks_like_phoneme_tokens(_strip_lyric_annotations(str(reference)))
            else normalize_phoneme_sequence(reference, token_mode="grapheme_phoneme", strip_stress=strip_stress)
        )
        hyp_tokens, _ = (
            normalize_phoneme_sequence(hypothesis, token_mode="phoneme_tokens", strip_stress=strip_stress)
            if isinstance(hypothesis, (list, tuple)) or _looks_like_phoneme_tokens(_strip_lyric_annotations(str(hypothesis)))
            else normalize_phoneme_sequence(hypothesis, token_mode="grapheme_phoneme", strip_stress=strip_stress)
        )
    else:
        ref_tokens, _ = normalize_phoneme_sequence(
            reference, token_mode=resolved_mode, strip_stress=strip_stress
        )
        hyp_tokens, _ = normalize_phoneme_sequence(
            hypothesis, token_mode=resolved_mode, strip_stress=strip_stress
        )

    subs, dels, ins = _levenshtein_counts(ref_tokens, hyp_tokens)
    ref_len = len(ref_tokens)
    hyp_len = len(hyp_tokens)
    if ref_len == 0:
        per = 0.0 if hyp_len == 0 else float(hyp_len)
    else:
        per = float(subs + dels + ins) / float(ref_len)
    reward = float(np.clip(1.0 - per, 0.0, 1.0))

    return VocalPerResult(
        per=per,
        reward=reward,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        ref_length=ref_len,
        hyp_length=hyp_len,
        provenance=provenance,
        is_independent_transcript=(provenance == PROVENANCE_ASR_TRANSCRIPT),
        token_mode_used=resolved_mode,
        alignment_confidence=alignment_confidence,
    )


def _parse_key_signature(raw: str) -> tuple[int, str]:
    text = str(raw or "").strip()
    m = re.fullmatch(r"([A-Ga-g][#b]?)\s*(maj(?:or)?|min(?:or)?|m)?", text)
    if not m:
        raise ConfigError(f"Unrecognized key signature: {raw!r}")
    tonic_raw = m.group(1)[0].upper() + (m.group(1)[1:].upper() if len(m.group(1)) > 1 else "")
    pc = _NOTE_TO_PC.get(tonic_raw)
    if pc is None:
        raise ConfigError(f"Unrecognized key tonic: {raw!r}")
    qual = (m.group(2) or "major").casefold()
    mode = "minor" if qual in ("m", "min", "minor") else "major"
    return pc, mode


def _chord_template(raw: str) -> np.ndarray:
    text = str(raw or "").strip()
    m = re.fullmatch(r"([A-Ga-g][#b]?)(maj7|min7|m7|maj|major|min|minor|dim|aug|sus2|sus4|7|5|m)?", text)
    if not m:
        raise ConfigError(f"Unrecognized chord symbol: {raw!r}")
    tonic_raw = m.group(1)[0].upper() + (m.group(1)[1:].upper() if len(m.group(1)) > 1 else "")
    root = _NOTE_TO_PC.get(tonic_raw)
    if root is None:
        raise ConfigError(f"Unrecognized chord root: {raw!r}")
    qual = (m.group(2) or "").casefold()
    intervals = _CHORD_INTERVALS.get(qual)
    if intervals is None:
        raise ConfigError(f"Unsupported chord quality in {raw!r}")
    vec = np.zeros(12, dtype=np.float64)
    for idx, iv in enumerate(intervals):
        vec[(root + iv) % 12] = 1.0 if idx == 0 else 0.85
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-12)


_ALL_TRIAD_TEMPLATES: tuple[np.ndarray, ...] = tuple(
    _chord_template(f"{note}{qual}")
    for note in _PC_NAMES
    for qual in ("", "m")
)


def parse_mir_constraints_from_prompt(prompt: str) -> MirTargetConstraints:
    """Extract optional BPM, key, and chord progression targets from a text prompt."""
    text = str(prompt or "")
    target_bpm: float | None = None
    bpm_match = re.search(r"\b(\d{2,3}(?:\.\d+)?)\s*bpm\b", text, flags=re.IGNORECASE)
    if bpm_match:
        val = float(bpm_match.group(1))
        if 40.0 <= val <= 240.0:
            target_bpm = val

    target_key: str | None = None
    key_match = re.search(
        r"(?:\bkey\s*(?:of|:)?\s*|\bin\s+)([A-G][#b]?)\s*(major|minor|maj|min)\b",
        text,
        flags=re.IGNORECASE,
    )
    if not key_match:
        key_match = re.search(r"\b([A-G][#b]?)\s+(major|minor)\b", text)
    if key_match:
        tonic = key_match.group(1)[0].upper() + key_match.group(1)[1:]
        mode = "minor" if key_match.group(2).casefold().startswith("min") else "major"
        target_key = f"{tonic} {mode}"

    target_chords: tuple[str, ...] = ()
    chord_match = re.search(
        r"\bchords?\s*:\s*([A-Za-z0-9#b\s\-–/|→,]+?)(?:[.;]|$)",
        text,
        flags=re.IGNORECASE,
    )
    if chord_match:
        raw_tokens = [
            tok.strip()
            for tok in re.split(r"[\s\-–/|→,]+", chord_match.group(1))
            if tok.strip()
        ]
        parsed_chords: list[str] = []
        for tok in raw_tokens[:16]:
            try:
                _chord_template(tok)
                parsed_chords.append(tok[0].upper() + tok[1:])
            except ConfigError:
                break
        if len(parsed_chords) >= 2:
            target_chords = tuple(parsed_chords)

    return MirTargetConstraints(
        target_bpm=target_bpm,
        target_key=target_key,
        target_chords=target_chords,
    )


def _frame_chromagrams(stereo: np.ndarray, sample_rate: int, *, max_frames: int = 24) -> np.ndarray:
    """Compute [n_frames, 12] pitch-class energy frames adapting cleanly to clip length."""
    mono = stereo.mean(axis=0).astype(np.float64)
    n = mono.size
    n_fft = min(16384, max(1024, 1 << max(10, (n // 2).bit_length() - 1)))
    if n < n_fft:
        mono = np.pad(mono, (0, n_fft - n))
    n_frames = min(max_frames, max(4, mono.size // max(512, n_fft // 2)))
    starts = np.linspace(0, mono.size - n_fft, num=n_frames, dtype=int)
    window = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    band = (freqs >= 55.0) & (freqs <= 4000.0)
    if not np.any(band):
        return np.zeros((n_frames, 12), dtype=np.float64)
    pitches = np.rint(69.0 + 12.0 * np.log2(freqs[band] / 440.0)).astype(int) % 12
    frames = np.zeros((n_frames, 12), dtype=np.float64)
    for idx, st in enumerate(starts):
        spec = np.abs(np.fft.rfft(mono[st : st + n_fft] * window))
        frames[idx] = np.bincount(pitches, weights=spec[band], minlength=12)
    return frames


def _estimate_key_adaptive(chroma_sum: np.ndarray) -> tuple[str, int, str, float]:
    if float(np.std(chroma_sum)) <= 1e-12:
        return "unknown", -1, "unknown", 0.0
    best_corr = -2.0
    best_name = "unknown"
    best_pc = -1
    best_mode = "unknown"
    for mode, profile in (("major", _KRUMHANSL_MAJOR), ("minor", _KRUMHANSL_MINOR)):
        for pc, name in enumerate(_PC_NAMES):
            rolled = np.roll(profile, pc)
            corr = float(np.corrcoef(chroma_sum, rolled)[0, 1])
            if corr > best_corr:
                best_corr = corr
                best_name = f"{name} {mode}"
                best_pc = pc
                best_mode = mode
    return best_name, best_pc, best_mode, max(0.0, best_corr)


def _key_match_score(
    est_pc: int,
    est_mode: str,
    chroma_sum: np.ndarray,
    chroma_frames: np.ndarray,
    target_key: str | None,
) -> float:
    if est_pc < 0:
        return 0.0
    if target_key is None:
        # Unconstrained mode: grade segment-level key consistency (saturated at >= 0.75).
        n_seg = min(4, len(chroma_frames))
        seg_keys = []
        for seg in np.array_split(chroma_frames, n_seg, axis=0):
            k_name, k_pc, _, _ = _estimate_key_adaptive(seg.sum(axis=0))
            if k_pc >= 0:
                seg_keys.append(k_name)
        if not seg_keys:
            return 0.0
        modal = max(seg_keys.count(k) for k in set(seg_keys)) / float(len(seg_keys))
        return float(min(1.0, modal / 0.75))

    tgt_pc, tgt_mode = _parse_key_signature(target_key)
    if est_pc == tgt_pc and est_mode == tgt_mode:
        return 1.0
    # Relative major/minor pair (e.g., C major <-> A minor)
    if (tgt_mode == "major" and est_mode == "minor" and est_pc == (tgt_pc - 3) % 12) or (
        tgt_mode == "minor" and est_mode == "major" and est_pc == (tgt_pc + 3) % 12
    ):
        return 0.75
    # Circle-of-fifths neighbor or parallel major/minor
    if (est_mode == tgt_mode and (est_pc - tgt_pc) % 12 in (5, 7)) or (est_pc == tgt_pc):
        return 0.60
    tgt_profile = np.roll(_KRUMHANSL_MAJOR if tgt_mode == "major" else _KRUMHANSL_MINOR, tgt_pc)
    corr = float(np.corrcoef(chroma_sum, tgt_profile)[0, 1]) if float(np.std(chroma_sum)) > 1e-12 else 0.0
    return float(np.clip(corr * 0.4, 0.0, 0.35))


def _chord_adherence_score(
    chroma_frames: np.ndarray,
    target_chords: Sequence[str],
    *,
    saturation_cos: float = 0.85,
) -> tuple[float, float]:
    """Return (raw_cosine, saturated_grade) for chord progression or triad clarity."""
    norms = np.linalg.norm(chroma_frames, axis=1, keepdims=True)
    if float(norms.max()) <= 1e-12:
        return 0.0, 0.0
    norm_frames = chroma_frames / np.maximum(norms, 1e-12)

    if target_chords:
        templates = [_chord_template(ch) for ch in target_chords]
        segments = np.array_split(norm_frames, len(templates), axis=0)
        sims: list[float] = []
        for seg, tmpl in zip(segments, templates):
            if len(seg) == 0:
                mean_vec = norm_frames.mean(axis=0)
            else:
                mean_vec = seg.mean(axis=0)
            vec_norm = float(np.linalg.norm(mean_vec))
            if vec_norm <= 1e-12:
                sims.append(0.0)
            else:
                sims.append(float(np.clip(np.dot(mean_vec / vec_norm, tmpl), 0.0, 1.0)))
        raw_cos = float(np.mean(sims))
    else:
        # Unconstrained mode: harmonic triad clarity per frame (penalizes broadband noise).
        tmpl_mat = np.stack(_ALL_TRIAD_TEMPLATES, axis=1)  # [12, 24]
        best_per_frame = (norm_frames @ tmpl_mat).max(axis=1)
        # Subtract baseline uniform-chroma cosine (sqrt(3)/sqrt(12) = 0.5) so flat noise scores ~0.
        raw_cos = float(np.clip(( float(np.mean(best_per_frame)) - 0.50 ) / 0.50, 0.0, 1.0))
        return raw_cos, float(min(1.0, raw_cos / max(0.35, saturation_cos * 0.6)))

    grade = float(np.clip(raw_cos / max(saturation_cos, 1e-6), 0.0, 1.0))
    return raw_cos, grade


def _temporal_spectral_entropy(stereo: np.ndarray, chroma_frames: np.ndarray, sample_rate: int) -> tuple[float, np.ndarray]:
    """Compute normalized temporal/spectral entropy in [0, 1] and an L2 descriptor for batch diversity."""
    rms, flux = analyze_frames(stereo, rate=sample_rate)
    # Ignore frame 0 prepend step so steady-state continuous tones have ~0 flux variation.
    steady_flux = flux[1:] if len(flux) > 2 else flux
    steady_rms = rms[1:] if len(rms) > 2 else rms
    if len(steady_flux) >= 4 and float(np.mean(steady_flux)) > 1e-12:
        flux_cv = min(1.0, float(np.std(steady_flux) / max(float(np.mean(steady_flux)), 1e-9)) * 0.75)
    else:
        flux_cv = 0.0

    frame_diffs = float(np.linalg.norm(np.diff(chroma_frames, axis=0), axis=1).mean()) if len(chroma_frames) > 1 else 0.0
    mean_frame_norm = float(np.linalg.norm(chroma_frames, axis=1).mean())
    chroma_change = min(1.0, (frame_diffs / max(mean_frame_norm, 1e-9)) * 2.5)

    rms_cv = min(1.0, float(np.std(steady_rms) / max(float(np.mean(steady_rms)), 1e-9)) * 2.0) if len(steady_rms) > 1 else 0.0
    combined_entropy = float(np.clip(0.40 * flux_cv + 0.35 * chroma_change + 0.25 * rms_cv, 0.0, 1.0))

    # Build compact L2-normalized descriptor [chroma_flat + rms_quantiles] for batch collapse check.
    chroma_flat = chroma_frames.mean(axis=0)
    chroma_std = chroma_frames.std(axis=0)
    rms_q = np.quantile(rms, [0.1, 0.5, 0.9]) if len(rms) else np.zeros(3)
    desc = np.concatenate([chroma_flat, chroma_std, rms_q]).astype(np.float64)
    desc_norm = float(np.linalg.norm(desc))
    desc = desc / max(desc_norm, 1e-12)
    return combined_entropy, desc


def _score_single_mir(
    waveform,
    *,
    sample_rate: int,
    constraints: MirTargetConstraints,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any], dict[str, float], float, np.ndarray, float]:
    if sample_rate <= 0:
        raise ConfigError("sample_rate must be positive")
    stereo = _to_stereo_np(waveform)
    at_48k = _resample_np(stereo, int(sample_rate), RATE)

    # --- Tier 1: Deterministic Signal Metrics (BS.1770 / exact sample math) ---
    lufs_raw = measure_lufs(at_48k, sample_rate=RATE)
    integrated_lufs_val = float(lufs_raw) if math.isfinite(lufs_raw) else -160.0
    tp_lin = float(true_peak(at_48k.astype(np.float32)))
    true_peak_dbtp = float(20.0 * math.log10(max(tp_lin, 1e-8)))

    centered = stereo - stereo.mean(axis=1, keepdims=True)
    denom = float(np.linalg.norm(centered[0]) * np.linalg.norm(centered[1]))
    stereo_phase_corr = (
        float(np.clip(np.dot(centered[0], centered[1]) / denom, -1.0, 1.0)) if denom > 1e-12 else 0.0
    )
    clip_ratio = float(np.mean(np.abs(stereo) >= constraints.clip_sample_threshold))

    lufs_excess = max(0.0, abs(integrated_lufs_val - constraints.target_lufs) - constraints.lufs_tolerance_db)
    lufs_grade = 0.0 if integrated_lufs_val <= -70.0 else float(math.exp(-lufs_excess / 6.0))

    peak_overshoot = max(0.0, true_peak_dbtp - constraints.max_true_peak_dbtp)
    peak_grade = float(math.exp(-peak_overshoot / 1.5))

    if stereo_phase_corr < constraints.min_stereo_phase_corr:
        phase_deficit = constraints.min_stereo_phase_corr - stereo_phase_corr
        phase_grade = float(max(0.0, 1.0 - phase_deficit * 1.5))
    elif constraints.require_stereo_width and stereo_phase_corr > constraints.max_stereo_phase_corr:
        width_excess = stereo_phase_corr - constraints.max_stereo_phase_corr
        phase_grade = float(max(0.5, 1.0 - width_excess * 20.0))
    else:
        phase_grade = 1.0

    if clip_ratio <= constraints.max_clip_ratio:
        clip_grade = 1.0
    else:
        clip_excess = clip_ratio - constraints.max_clip_ratio
        clip_grade = float(math.exp(-clip_excess / 0.015))

    # Multiplicative safety floor against severe clipping, phase inversion, or dead silence.
    safety_gate = 1.0
    if integrated_lufs_val <= -70.0:
        safety_gate = 0.0
    else:
        if clip_ratio > max(0.01, constraints.max_clip_ratio * 5.0):
            safety_gate *= max(0.15, math.exp(-(clip_ratio - 0.005) * 25.0))
        if stereo_phase_corr < -0.25:
            safety_gate *= max(0.10, 1.0 + stereo_phase_corr)

    det_metrics = {
        "integrated_lufs": integrated_lufs_val,
        "true_peak_dbtp": true_peak_dbtp,
        "stereo_phase_corr": stereo_phase_corr,
        "clip_ratio": clip_ratio,
    }
    det_grades = {
        "integrated_lufs": lufs_grade,
        "true_peak_dbtp": peak_grade,
        "stereo_phase_corr": phase_grade,
        "clip_ratio": clip_grade,
    }
    det_score = float(np.clip(np.mean(list(det_grades.values())) * safety_gate, 0.0, 1.0))

    # --- Tier 2: Estimated MIR Metrics (tempo / key / chord adherence) ---
    _, flux = analyze_frames(stereo, rate=sample_rate)
    est_bpm = float(estimate_bpm(flux, hop_seconds=0.01))
    if constraints.target_bpm is not None:
        if est_bpm <= 0.0:
            bpm_dev = float(constraints.target_bpm)
        else:
            candidates_bpm = [est_bpm]
            if constraints.allow_octave_bpm:
                candidates_bpm.extend([est_bpm * 2.0, est_bpm * 0.5])
            bpm_dev = float(min(abs(b - constraints.target_bpm) for b in candidates_bpm))
        bpm_excess = max(0.0, bpm_dev - constraints.bpm_tolerance)
        bpm_grade = float(math.exp(-bpm_excess / constraints.bpm_decay_scale))
    else:
        parts = min(6, max(1, len(flux) // 150))
        part_bpms = [float(estimate_bpm(seg, hop_seconds=0.01)) for seg in np.array_split(flux, parts)]
        valid_bpms = [b for b in part_bpms if b > 0]
        if not valid_bpms:
            bpm_dev = 60.0
            bpm_grade = 0.0
        else:
            bpm_dev = float(np.std(valid_bpms))
            bpm_excess = max(0.0, bpm_dev - constraints.bpm_tolerance)
            bpm_grade = float(math.exp(-bpm_excess / constraints.bpm_decay_scale))

    chroma_frames = _frame_chromagrams(stereo, sample_rate)
    chroma_sum = chroma_frames.sum(axis=0)
    est_key_name, est_pc, est_mode, _ = _estimate_key_adaptive(chroma_sum)
    key_match = _key_match_score(est_pc, est_mode, chroma_sum, chroma_frames, constraints.target_key)
    key_grade = float(np.clip(key_match, 0.0, 1.0))

    chord_cos, chord_grade = _chord_adherence_score(
        chroma_frames,
        constraints.target_chords,
        saturation_cos=constraints.chord_saturation_cosine,
    )

    est_metrics: dict[str, Any] = {
        "bpm_deviation": float(bpm_dev),
        "key_match": float(key_match),
        "chord_adherence": float(chord_cos),
        "estimated_bpm": float(est_bpm),
        "estimated_key": est_key_name,
    }
    est_grades = {
        "bpm_deviation": bpm_grade,
        "key_match": key_grade,
        "chord_adherence": chord_grade,
    }
    est_score = float(np.clip(np.mean(list(est_grades.values())) * (0.0 if integrated_lufs_val <= -70.0 else 1.0), 0.0, 1.0))

    temporal_entropy, descriptor = _temporal_spectral_entropy(stereo, chroma_frames, sample_rate)
    return det_metrics, det_grades, est_metrics, est_grades, temporal_entropy, descriptor, (det_score, est_score)


def score_graded_mir_batch(
    waveforms: Sequence[Any],
    *,
    sample_rate: int = RATE,
    constraints: MirTargetConstraints | None = None,
) -> list[GradedMirResult]:
    """Score a batch of waveforms with strict deterministic/estimated separation + anti-gaming diversity penalty."""
    if not waveforms:
        raise ConfigError("score_graded_mir_batch requires at least one waveform")
    cfg = constraints or MirTargetConstraints()

    per_item = [
        _score_single_mir(w, sample_rate=sample_rate, constraints=cfg)
        for w in waveforms
    ]
    descriptors = np.stack([item[5] for item in per_item], axis=0)
    n = len(per_item)
    if n >= 2:
        sim_mat = np.clip(descriptors @ descriptors.T, -1.0, 1.0)
        off_diag = (sim_mat.sum(axis=1) - 1.0) / float(n - 1)
    else:
        off_diag = np.zeros(1, dtype=np.float64)

    w_sum = cfg.deterministic_weight + cfg.estimated_weight
    w_det = cfg.deterministic_weight / w_sum
    w_est = cfg.estimated_weight / w_sum

    results: list[GradedMirResult] = []
    for idx, (det_m, det_g, est_m, est_g, temp_ent, _, (det_score, est_score)) in enumerate(per_item):
        intra_deficit = max(0.0, cfg.min_temporal_entropy - temp_ent) / max(cfg.min_temporal_entropy, 1e-6)
        mean_sim = float(off_diag[idx])
        batch_excess = (
            max(0.0, mean_sim - cfg.batch_similarity_ceiling)
            / max(1.0 - cfg.batch_similarity_ceiling, 1e-6)
            if n >= 2
            else 0.0
        )
        raw_penalty_ratio = float(np.clip(0.65 * intra_deficit + 0.65 * batch_excess, 0.0, 1.0))
        penalty = float(cfg.diversity_penalty_weight * raw_penalty_ratio)
        combined = float(np.clip(w_det * det_score + w_est * est_score - penalty, 0.0, 1.0))

        results.append(
            GradedMirResult(
                total_score=combined,
                deterministic_score=det_score,
                estimated_score=est_score,
                diversity_penalty=penalty,
                deterministic_metrics=det_m,
                deterministic_grades=det_g,
                estimated_metrics=est_m,
                estimated_grades=est_g,
                anti_gaming_diagnostics={
                    "temporal_spectral_entropy": float(temp_ent),
                    "batch_mean_similarity": float(mean_sim),
                    "intra_entropy_deficit": float(intra_deficit),
                    "batch_collapse_excess": float(batch_excess),
                },
            )
        )
    return results


def score_graded_mir(
    waveform: Any,
    *,
    sample_rate: int = RATE,
    constraints: MirTargetConstraints | None = None,
) -> GradedMirResult:
    """Score a single audio waveform with Graded Multi-Constraint MIR."""
    return score_graded_mir_batch([waveform], sample_rate=sample_rate, constraints=constraints)[0]
