"""Reference editing in 25 Hz latent time and sample-accurate 48 kHz stereo."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import torch
import yaml

from arrietty.acemusic_flash_encoder import (
    ACE_SPEC_ENCODER_SAMPLE_RATE as RATE,
    ACE_SPEC_ENCODER_SAMPLES_PER_FRAME as HOP,
    encode_audio_to_acemusic_latents,
    load_audio_48k_stereo as _load_audio,
    load_ace_spec_encoder_v2,
)
from arrietty.config_base import ConfigError
from arrietty.training.acemusic_flash import MissingDependencyError


def load_audio_48k_stereo(path):
    try:
        return _load_audio(path)
    except MissingDependencyError:
        import soundfile as sf
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        wave = torch.from_numpy(samples[:, :2].T).expand(2, -1)
        return torch.nn.functional.interpolate(
            wave[None], size=max(1, round(len(samples) * RATE / rate)), mode="linear", align_corners=False
        )[0]


def parse_musical_blueprint(text):
    text = text.strip()
    if re.search(r"(?m)^[XTK]:\s*\S", text):
        result = {"abc": text}
        for tag, value in re.findall(r"(?m)^([TQKM]):[ \t]*(.+)$", text):
            key = {"T": "title", "Q": "bpm", "M": "time_signature", "K": "key"}[tag]
            value = value.strip()
            if tag == "Q" and "=" in value:
                tempo = re.fullmatch(r"(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)", value)
                if not tempo or not int(tempo[2]):
                    raise ConfigError("Invalid ABC tempo")
                value = round(float(tempo[3]) * 4 * int(tempo[1]) / int(tempo[2]), 1)
            result.setdefault(key, value)
    else:
        try:
            result = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid blueprint YAML: {exc}") from exc
    if not isinstance(result, dict) or not isinstance(result.get("sections", []), list):
        raise ConfigError("Expected a blueprint mapping with ordered sections")
    if "bpm" in result:
        try:
            bpm = float(result["bpm"])
        except (ValueError, TypeError) as exc:
            raise ConfigError("Invalid blueprint bpm") from exc
        if not math.isfinite(bpm) or bpm <= 0:
            raise ConfigError("Invalid blueprint bpm")
        result["bpm"] = bpm
    for part in result.get("sections", []):
        if not isinstance(part, dict) or not isinstance(part.get("name"), str) or not part["name"].strip():
            raise ConfigError("Each blueprint section needs a name")
        if "bars" in part and (type(part["bars"]) is not int or part["bars"] < 1):
            raise ConfigError("Section bars must be a positive integer")
    if not isinstance(result.get("abc", ""), str):
        raise ConfigError("Expected ABC notation as text")
    return result


def compile_blueprint_conditioning(blueprint, style_prompt="", lyrics=""):
    def chords(value):
        return " ".join(map(str, value)) if isinstance(value, list) else str(value)

    tags = [style_prompt, blueprint.get("title"), blueprint.get("style"), blueprint.get("caption")]
    if "bpm" in blueprint:
        tags.append(f"{blueprint['bpm']:g} BPM")
    for field, label in (("key", "Key"), ("time_signature", "Time signature"), ("chords", "Chords")):
        if blueprint.get(field):
            tags.append(f"{label}: {chords(blueprint[field])}")
    lines = []
    replacement = False
    for part in blueprint.get("sections", []):
        name = part["name"].strip()
        lines.append(f"[{name}]")
        if part.get("lyrics"):
            replacement |= bool(str(part["lyrics"]).strip())
            lines.append(str(part["lyrics"]).strip())
        description = [name]
        if part.get("bars"):
            description.append(f"{part['bars']} bars")
        if part.get("chords"):
            description.append(chords(part["chords"]))
        tags.append(" ".join(description))
    metadata = {}
    if "bpm" in blueprint:
        metadata["bpm"] = blueprint["bpm"]
    key = str(blueprint.get("keyscale") or blueprint.get("key") or "").strip()
    match = re.fullmatch(r"([A-G])([#b♭]?)\s*(m|min|minor|maj|major)?", key)
    if match:
        mode = "minor" if match[3] in ("m", "min", "minor") else "major"
        metadata["keyscale"] = f"{match[1]}{match[2].replace('b', '♭')} {mode}"
    meter = blueprint.get("timesignature") or blueprint.get("time_signature")
    if meter and re.fullmatch(r"\d+(?:/\d+)?", str(meter)):
        metadata["timesignature"] = str(meter).split("/")[0]
    return dict(metadata=metadata, style_prompt=", ".join(str(t).strip() for t in tags if t) or "Instrumental",
                lyrics="\n".join(lines) if replacement else lyrics, abc=blueprint.get("abc", ""))


@dataclass
class EditWindow:
    source: torch.Tensor  # [2, samples]
    offset: int
    start: int
    end: int
    fade: int
    mode: str
    strength: float
    context: int = 0
    rendered: np.ndarray | None = None

    @property
    def padding(self):
        # Left-pad a partial context frame so free latent time starts at the cut.
        return (self.offset - self.start) % HOP if self.mode == "retake_extend" else 0

    @property
    def frames(self):
        stop = self.end if self.mode != "repaint" else min(self.source.size(1), self.end + self.context)
        return math.ceil((stop - self.offset + self.padding) / HOP)

    def encode(self, encoder):
        stop = self.start if self.mode == "retake_extend" else self.offset + self.frames * HOP
        wave = self.source[:, self.offset:stop]
        if self.padding:
            wave = torch.nn.functional.pad(wave, (self.padding, 0))
        return encoder(wave)

    def conditioning(self, noise, reference):
        expected = math.ceil((self.start - self.offset) / HOP) if self.mode == "retake_extend" else self.frames
        if reference.shape != (expected, noise.size(-1)):
            raise ConfigError("Unexpected reference latent shape")
        clean = torch.zeros_like(noise)
        clean[:, :len(reference)] = reference.to(noise)
        if self.mode == "cover":
            return {"initial": torch.lerp(clean, noise, self.strength), "start_time": self.strength}
        index = torch.arange(noise.size(1), device=noise.device)
        if self.mode == "retake_extend":
            free = (index >= len(reference)).float()
        else:
            left = (self.start - self.offset) // HOP
            right = math.ceil((self.end - self.offset) / HOP)
            edge = torch.minimum(index - left + 1, right - index)
            width = max(1, min(self.fade // HOP, (right - left) // 2))
            free = torch.sin(edge.clamp(0, width) * (math.pi / (2 * width))).square()

        def constrain(value, time):
            return torch.lerp(torch.lerp(clean, noise, time), value, free[None, :, None])
        return {"initial": noise, "constraint": constrain}

    def stitch(self, decoded):
        audio = np.asarray(decoded, dtype=np.float32)[self.padding:]
        if audio.ndim != 2 or audio.shape[1] != 2 or len(audio) < self.end - self.offset or not np.isfinite(audio).all():
            raise ConfigError("Invalid decoded edit window")
        original = self.source.T.numpy()
        if self.mode == "cover":
            return _limit(audio[:self.end])
        extending = self.mode == "retake_extend"
        fade = min(self.fade, self.start - self.offset if extending else (self.end - self.start) // 2)
        begin = self.start - fade if extending else self.start
        patch = _limit(audio[begin - self.offset:self.end - self.offset])
        if fade:
            phase = np.linspace(0, math.pi / 2, fade, dtype=np.float32)[:, None]
            # Complementary weights keep a full-scale original within bounds without limiting it.
            weight = np.sin(phase) ** 2
            patch[:fade] = original[begin:begin + fade] * (1 - weight) + patch[:fade] * weight
            patch[0] = original[begin]
            if not extending:
                patch[-fade:] = patch[-fade:] * weight[::-1] + original[self.end - fade:self.end] * (1 - weight[::-1])
                patch[-1] = original[self.end - 1]
        if extending:
            return np.concatenate((original[:begin], patch))
        result = original.copy()
        result[begin:self.end] = patch
        return result


def _limit(audio):
    magnitude = np.abs(audio)
    return np.where(magnitude <= 0.94, audio, np.sign(audio) * (0.94 + 0.05 * np.tanh((magnitude - 0.94) / 0.05)))


def retake_extend_acemusic_flash(section, source):
    start = round(section.extend_at_seconds * RATE)
    if not 0 < start <= source.size(1) or section.extend_at_seconds > source.size(1) / RATE:
        raise ConfigError("extend_at_seconds must be within the source and positive")
    context = max(1, round(section.context_window_seconds * RATE))
    offset = max(0, start - context)
    return EditWindow(source, offset, start, start + max(1, round(section.extend_duration_seconds * RATE)),
                      round(section.crossfade_seconds * RATE), "retake_extend", 1.0)


def repaint_acemusic_flash(section, source):
    start = round(section.repaint_start_seconds * RATE)
    end = round(section.repaint_end_seconds * RATE)
    if not 0 <= start < end <= source.size(1) or section.repaint_end_seconds > source.size(1) / RATE:
        raise ConfigError("Expected 0 <= repaint_start_seconds < repaint_end_seconds <= source duration")
    return EditWindow(source, max(0, start - round(section.context_window_seconds * RATE)), start, end,
                      round(section.crossfade_seconds * RATE), "repaint", 1.0, round(section.context_window_seconds * RATE))


def cover_blueprint_acemusic_flash(section, source):
    return EditWindow(source, 0, 0, source.size(1), 0, "cover", section.cover_strength)


def prepare_edit(section):
    if not section.source_audio_path or not section.source_audio_path.is_file():
        raise ConfigError("Editing requires an existing source_audio_path")
    source = load_audio_48k_stereo(section.source_audio_path)
    return {"cover": cover_blueprint_acemusic_flash, "repaint": repaint_acemusic_flash,
            "retake_extend": retake_extend_acemusic_flash}[section.edit_mode](section, source)


def encode_reference(window, device, path):
    if not path.is_file():
        raise ConfigError(f"Editing requires AceSpecEncoderV2 at spec_encoder_path: {path}")
    encoder = load_ace_spec_encoder_v2(path, device=device)
    return window.encode(lambda wave: encode_audio_to_acemusic_latents(encoder, wave, device=device))
