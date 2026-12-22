from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.versband import effective_versband_reference

SAMPLE_RATE = 24_000
HOP_LENGTH = 320
PAD_MEL = -5.0


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def _load_audio(path: Path, duration: float):
    import torch
    import torchaudio

    audio, sample_rate = torchaudio.load(str(path))
    audio = audio.mean(0)
    if sample_rate != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, sample_rate, SAMPLE_RATE)
    length = int(duration * SAMPLE_RATE)
    return torch.nn.functional.pad(audio[:length], (0, max(0, length - audio.numel())))


def _mel(audio):
    import librosa
    import numpy as np
    import torch

    # Match the pinned VersBand preprocess/NAT_mel.py MelNet path. In
    # particular, upstream pads before a non-centred STFT and compresses the
    # magnitude with log10; torchaudio's default mel and natural log are not
    # interchangeable with the features used by the AccompBand model.
    # Exact arguments passed to MelNet by the pinned upstream
    # AccompBand uses 24 kHz audio and 80-bin mel features.
    n_fft = win_length = 1280
    mel_basis = torch.from_numpy(
        np.asarray(
            librosa.filters.mel(
                sr=SAMPLE_RATE,
                n_fft=n_fft,
                n_mels=80,
                fmin=0,
                fmax=8_000,
            )
        )
    ).to(device=audio.device, dtype=audio.dtype)
    window = torch.hann_window(win_length, device=audio.device, dtype=audio.dtype)
    padding = (n_fft - HOP_LENGTH) // 2
    # Reflection padding requires the input dimension to exceed the pad width.
    # Normal dataset clips are much longer; pad sub-frame and explicitly
    # configured tiny clips deterministically as well.
    audio = torch.nn.functional.pad(audio, (0, max(0, padding + 1 - audio.numel())))
    waveform = audio.clamp(-1.0, 1.0).unsqueeze(0)
    waveform = torch.nn.functional.pad(
        waveform.unsqueeze(1), (padding, padding), mode="reflect"
    ).squeeze(1)
    spectrum = torch.stft(
        waveform,
        n_fft,
        hop_length=HOP_LENGTH,
        win_length=win_length,
        window=window,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    components = torch.view_as_real(spectrum)
    magnitude = torch.sqrt(components.pow(2).sum(-1) + 1e-9)
    mel = torch.matmul(mel_basis, magnitude)
    return torch.log10(torch.clamp(mel, min=1e-5)).squeeze(0)


def _array_or_features(path: Path | None, audio, *, kind: str, frames: int):
    import librosa
    import numpy as np
    import torch

    if path is not None:
        values = np.asarray(np.load(path, allow_pickle=False)).reshape(-1)
    else:
        waveform = audio.detach().cpu().numpy()
        if kind == "midi":
            pitch, _, _ = librosa.pyin(waveform, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
            values = np.where(np.isfinite(pitch), np.rint(librosa.hz_to_midi(pitch)), 128)
        else:
            _, indices = librosa.beat.beat_track(y=waveform, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
            values = np.zeros(frames, dtype=np.int64); values[np.asarray(indices)[np.asarray(indices) < frames]] = 1
    fill = 128 if kind == "midi" else 0
    output = torch.full((frames,), fill, dtype=torch.long)
    source = torch.as_tensor(values[:frames], dtype=torch.long)
    output[: source.numel()] = source
    return output.clamp(0, 128 if kind == "midi" else 2)


class VersBandDataset:
    def __init__(self, config: RunConfig):
        import torch

        self._dataset_base = torch.utils.data.Dataset
        manifest = config.dataset.manifest_csv; assert manifest is not None
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        self.manifest, self.section = manifest, config.versband
        if not self.rows:
            raise ConfigError("VersBand manifest is empty")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        target = _resolve(self.manifest, str(row.get("audio_path") or ""))
        vocal = _resolve(self.manifest, str(row.get(self.section.vocal_audio_column) or ""))
        caption = str(row.get(self.section.caption_column) or "").strip()
        if not target.is_file() or not vocal.is_file() or not caption:
            raise ConfigError(f"VersBand row {index + 1} needs accompaniment audio, vocal audio, and caption")
        target_audio = _load_audio(target, self.section.duration_seconds)
        vocal_audio = _load_audio(vocal, self.section.duration_seconds)
        target_mel, vocal_mel = _mel(target_audio), _mel(vocal_audio)[:20]
        frames = min(target_mel.shape[-1], vocal_mel.shape[-1])
        midi_raw, beats_raw = str(row.get(self.section.midi_column) or ""), str(row.get(self.section.beats_column) or "")
        midi_path = _resolve(self.manifest, midi_raw) if midi_raw else None
        beats_path = _resolve(self.manifest, beats_raw) if beats_raw else None
        if midi_path is not None and not midi_path.is_file(): raise ConfigError(f"Missing MIDI feature array: {midi_path}")
        if beats_path is not None and not beats_path.is_file(): raise ConfigError(f"Missing beat feature array: {beats_path}")
        if frames < 1:
            raise ConfigError(f"VersBand row {index + 1} produced no mel frames")
        return {
            "image": target_mel[:, :frames], "acoustic": vocal_mel[:, :frames],
            "midi": _array_or_features(midi_path, vocal_audio, kind="midi", frames=frames).unsqueeze(0),
            "beats": _array_or_features(beats_path, vocal_audio, kind="beats", frames=frames).unsqueeze(0),
            "caption": caption, "name": target.stem,
        }


def collate_versband(items: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    frames = max(item["image"].shape[-1] for item in items)
    def pad(value, fill):
        return torch.nn.functional.pad(value, (0, frames - value.shape[-1]), value=fill)
    image = torch.stack([pad(item["image"], PAD_MEL) for item in items])
    acoustic = torch.stack([pad(item["acoustic"], PAD_MEL) for item in items])
    midi = torch.stack([pad(item["midi"], 128) for item in items]).long()
    beats = torch.stack([pad(item["beats"], 2) for item in items]).long()
    names, captions = [item["name"] for item in items], [item["caption"] for item in items]
    return {"image": image, "caption": {"caption": captions, "acoustic": {"acoustic": acoustic, "midi": midi, "beats": beats}, "name": names}}


def _inference_feature_paths(config: RunConfig, reference: Path) -> dict[str, Path | None]:
    """Use the reference's manifest arrays when supplied, else extract features.

    Manifest feature columns also apply during inference when the reference vocal
    identifies a row. Unrelated training rows must never condition a new vocal.
    """
    section = config.versband
    paths: dict[str, Path | None] = {"midi": None, "beats": None}
    manifest = config.dataset.manifest_csv
    if manifest is not None and manifest.is_file():
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            matches = [
                row for row in csv.DictReader(handle)
                if str(row.get(section.vocal_audio_column) or "").strip()
                and _resolve(manifest, str(row[section.vocal_audio_column]).strip()).resolve() == reference.resolve()
            ]
        for kind in paths:
            column = getattr(section, f"{kind}_column")
            candidates = {
                _resolve(manifest, value).resolve() if value else None
                for row in matches
                for value in [str(row.get(column) or "").strip()]
            }
            if len(candidates) > 1:
                raise ConfigError(f"VersBand reference has conflicting {kind} arrays in manifest; disambiguate its vocal rows")
            if candidates:
                paths[kind] = candidates.pop()
    for kind, path in paths.items():
        if path is not None and not path.is_file():
            raise ConfigError(f"Missing VersBand inference {kind} feature array: {path}")
    return paths


def build_versband_inference_batch(config: RunConfig) -> dict[str, Any]:
    reference = effective_versband_reference(config)
    if reference is None or not reference.is_file():
        raise ConfigError(
            "VersBand inference requires an existing Reference Vocal Audio path "
            f"(eval.reference_audio or versband.reference_audio_path): {reference}"
        )
    feature_paths = _inference_feature_paths(config, reference)
    vocal_audio = _load_audio(reference, config.versband.duration_seconds)
    vocal_mel = _mel(vocal_audio)[:20]
    frames = int(vocal_mel.shape[-1])
    if frames < 1:
        raise ConfigError("VersBand reference audio produced no mel frames")
    item = {
        "image": vocal_mel[:, :frames],
        "acoustic": vocal_mel[:, :frames],
        "midi": _array_or_features(feature_paths["midi"], vocal_audio, kind="midi", frames=frames).unsqueeze(0),
        "beats": _array_or_features(feature_paths["beats"], vocal_audio, kind="beats", frames=frames).unsqueeze(0),
        "caption": config.eval.style_prompt.strip() or "instrumental accompaniment",
        "name": reference.stem,
    }
    return collate_versband([item])
