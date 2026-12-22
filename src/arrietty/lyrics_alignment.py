"""Subtitle import and deterministic alignment for Studio."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from arrietty.audio_dsp import onset_frames
from arrietty.config_base import ConfigError

_LRC = re.compile(r"\[(\d+):([0-5]\d(?:\.\d{1,3})?)\]")
_SRT = re.compile(r"(\d+):([0-5]\d):([0-5]\d[,.]\d{3})\s+-->\s+"
                  r"(\d+):([0-5]\d):([0-5]\d[,.]\d{3})")


def _timestamp(seconds, *, lrc):
    scale = 100 if lrc else 1000
    minutes, rest = divmod(round(seconds * scale), 60 * scale)
    whole, fraction = divmod(rest, scale)
    if lrc:
        return f"{minutes:02d}:{whole:02d}.{fraction:02d}"
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{whole:02d},{fraction:03d}"


def subtitle_text(cues, *, lrc):
    if lrc:
        return "".join(f"[{_timestamp(cue['start_sec'], lrc=True)}]{cue['text'].replace(chr(10), ' ')}\n"
                       for cue in cues)
    return "\n".join(f"{i}\n{_timestamp(cue['start_sec'], lrc=False)} --> "
                     f"{_timestamp(cue['end_sec'], lrc=False)}\n{cue['text']}\n"
                     for i, cue in enumerate(cues, 1))


def _import_cues(text, duration):
    def seconds(h, m, s):
        return 3600 * int(h) + 60 * int(m) + float(s.replace(",", "."))

    srt = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.splitlines()
        for i, line in enumerate(lines):
            match = _SRT.fullmatch(line.strip())
            if match:
                h, m, s, end_h, end_m, end_s = match.groups()
                srt.append((seconds(h, m, s), seconds(end_h, end_m, end_s), "\n".join(lines[i + 1:])))
                break
    if srt:
        return srt
    lrc = sorted((60 * int(m) + float(s), _LRC.sub("", line).strip())
                 for line in text.splitlines() for m, s in _LRC.findall(line))
    return [(lo, lrc[i + 1][0] if i + 1 < len(lrc) else duration, line)
            for i, (lo, line) in enumerate(lrc)]


def _whisper_cues(path, checkpoint, lines, duration):
    try:
        import whisper
    except ImportError as exc:
        raise ConfigError("Whisper alignment requires the optional openai-whisper package.") from exc
    if not callable(getattr(whisper, "load_model", None)):
        raise ConfigError("Whisper alignment requires openai-whisper.")
    # A validated local .pt file is mandatory so load_model never resolves a model name.
    model = whisper.load_model(str(checkpoint), device="cpu")
    result = model.transcribe(str(path), word_timestamps=True, fp16=False, temperature=0)
    if not lines:
        return [(segment["start"], segment["end"], segment["text"]) for segment in result["segments"]]
    words = [word for segment in result["segments"] for word in segment.get("words", [])]
    def tokens(text):
        return re.findall(r"\w+", text.casefold())
    heard = [(token, word) for word in words for token in tokens(word["word"])]
    supplied = [(token, i) for i, line in enumerate(lines) for token in tokens(line)]
    matches = SequenceMatcher(None, [token for token, _ in supplied],
                              [token for token, _ in heard], autojunk=False).get_matching_blocks()
    anchors = {}
    for match in matches:
        for i in range(match.size):
            line = supplied[match.a + i][1]
            anchors.setdefault(line, float(heard[match.b + i][1]["start"]))
    if not anchors:
        raise ConfigError("Whisper found no matching words in the supplied lyrics.")
    points = {-1: 0.0, **anchors, len(lines): duration}
    starts = np.interp(np.arange(len(lines)), sorted(points), [points[i] for i in sorted(points)])
    return list(zip(starts, [*starts[1:], duration], lines, strict=True))


def _ctc_forced_cues(samples, rate, path, lines, duration, *, ctc_align_fn=None):
    """Align lyrics lines via optional CTC forced-alignment backend (e.g. torchaudio MMS_FA)."""
    if not lines:
        raise ConfigError("CTC forced alignment requires non-empty lyrics lines.")
    if callable(ctc_align_fn):
        raw = list(ctc_align_fn(samples, rate, path, lines))
        if not raw:
            raise ConfigError("CTC forced aligner returned no cues.")
        return [(float(lo), float(hi), str(text)) for lo, hi, text in raw]
    try:
        import torch
        import torchaudio
    except ImportError as exc:
        raise ConfigError("ctc_forced mode requires torch and torchaudio (MMS_FA) or a ctc_align_fn hook.") from exc
    bundle = getattr(torchaudio.pipelines, "MMS_FA", None)
    if bundle is None:
        raise ConfigError("Installed torchaudio does not expose pipelines.MMS_FA for ctc_forced alignment.")
    # Guard against accidental network downloads inside offline/test environments.
    from urllib.parse import urlparse

    raw_bundle_path = getattr(bundle, "_path", "") or ""
    ckpt_name = Path(urlparse(str(raw_bundle_path)).path).name if raw_bundle_path else "model.pt"
    ckpt_file = Path(torch.hub.get_dir()) / "checkpoints" / ckpt_name
    if not ckpt_file.is_file():
        raise ConfigError(
            f"CTC forced alignment requires locally cached MMS_FA checkpoint {ckpt_file}."
        )
    model = bundle.get_model(with_star=False)
    model.eval()
    waveform = torch.as_tensor(samples, dtype=torch.float32)
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=1)
    waveform = waveform.unsqueeze(0)
    if rate != bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, rate, bundle.sample_rate)
    with torch.inference_mode():
        emission, _ = model(waveform)
    dict_map = bundle.get_dict(star=None)
    tokens = []
    line_spans = []
    for line in lines:
        start_idx = len(tokens)
        cleaned = re.sub(r"[^a-z' ]+", " ", line.casefold()).strip()
        for ch in cleaned:
            tok = dict_map.get("|" if ch == " " else ch)
            if tok is not None:
                tokens.append(tok)
        line_spans.append((start_idx, len(tokens)))
    if not tokens:
        raise ConfigError("Lyrics contain no alignable tokens for CTC forced alignment.")
    targets = torch.tensor([tokens], dtype=torch.int32)
    aligned, _ = torchaudio.functional.forced_align(emission, targets, blank=0)
    frame_sec = duration / max(1, emission.shape[1])
    tok_times = []
    prev = -1
    for frame_i, tok in enumerate(aligned[0].tolist()):
        if tok != 0 and tok != prev:
            tok_times.append(frame_i * frame_sec)
        prev = tok
    if len(tok_times) < len(tokens):
        raise ConfigError(
            "CTC forced alignment collapsed tokens; verify audio quality and supported script for lyrics."
        )
    cues = []
    for line_idx, (line, (lo_i, hi_i)) in enumerate(zip(lines, line_spans, strict=True), 1):
        if hi_i <= lo_i:
            raise ConfigError(
                f"Line {line_idx} contains no alignable tokens for CTC forced alignment: {line!r}"
            )
        lo_t = tok_times[lo_i]
        hi_t = tok_times[hi_i] if hi_i < len(tok_times) else duration
        cues.append((lo_t, max(lo_t + 0.05, hi_t), line))
    return cues


def align(samples, rate, path: Path, text: str, mode: str, checkpoint: Path | None, *, ctc_align_fn=None):
    duration = len(samples) / rate
    aligned = _import_cues(text, duration)
    if not aligned:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if mode == "whisper":
            aligned = _whisper_cues(path, checkpoint, lines, duration)
        elif mode == "ctc_forced":
            aligned = _ctc_forced_cues(samples, rate, path, lines, duration, ctc_align_fn=ctc_align_fn)
        elif lines:
            starts = np.arange(len(lines)) * duration / len(lines)
            if mode == "onset":
                onsets = onset_frames(samples, rate) / rate
                radius = duration / (2 * len(lines))
                for i, start in enumerate(starts):
                    if onsets.size:
                        nearest = onsets[np.argmin(np.abs(onsets - start))]
                        if abs(nearest - start) < radius:
                            starts[i] = nearest
            aligned = list(zip(starts, [*starts[1:], duration], lines, strict=True))
    cues = []
    for lo, hi, line in sorted(aligned):
        start, end = round(max(0, float(lo)), 3), round(min(duration, float(hi)), 3)
        if line.strip() and start < end:
            cues.append({"start_sec": start, "end_sec": end, "text": line.strip()})
    if not cues:
        raise ConfigError("Lyrics alignment produced no cues inside the audio duration.")
    return cues
