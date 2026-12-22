"""Configuration for MLP Singer: Korean lyrics and a MIDI melody -> a sung a cappella voice.

A parallel, attention-free MLP-Mixer maps per-frame phoneme and pitch ids to 80-bin log-mel frames, which
HiFi-GAN turns into 22.05 kHz audio. The released acoustic checkpoint was trained on the Korean songs of the
Children's Song Dataset; the vocoder is HiFi-GAN's own universal V1 generator, whose mel settings match.

Implementation details (see vendor/MLPSinger/UPSTREAM_NOTICE.md):

* Lyrics are Korean. Each syllable is split by upstream's grapheme-to-phoneme rules into onset, nucleus and
  coda ids (47 in all); a syllable is matched to exactly one MIDI note, and a count mismatch is an error.
* Pitch ids are `note - 52` for MIDI notes 53..77; 0 is silence. A note outside that range cannot be sung.
* Frames are 256 samples at 22.05 kHz; onset and coda last 3 frames each, the vowel takes the rest of the note.
* The model sees 192-frame windows. Upstream generates by cutting a song into independent 192-frame chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("mlp-singer-csd",)

# checkpoints/default/config.json of the release
MODEL_CONFIG = {
    "num_pitch": 26, "d_pitch": 32, "num_phone": 47, "d_phone": 256, "mel_dim": 80,
    "num_layers": 16, "seq_len": 192, "expansion_factor": 2, "dropout": 0.5,
}
# configs/preprocess.json; HiFi-GAN universal V1 uses the same STFT and mel settings
PREPROCESS_CONFIG = {
    "n_fft": 1024, "hop_length": 256, "win_length": 1024, "n_mel_channels": 80, "sampling_rate": 22050,
    "mel_fmin": 0.0, "mel_fmax": 8000.0, "max_wav_value": 32768.0, "consonant_emphasis": 3, "min_note": 52,
}
SAMPLE_RATE = 22_050
HOP = 256
CHUNK = 192
MIN_NOTE = 52
MAX_NOTE = MIN_NOTE + MODEL_CONFIG["num_pitch"] - 1  # 77


@dataclass(slots=True)
class MLPSingerConfig:
    midi_column: str = "midi_path"
    lyrics_column: str = "lyrics_path"
    audio_column: str = "audio_path"

    # --- generation ---
    midi_path: Path | None = None
    lyrics_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MLPSingerConfig":
        data = payload or {}
        return cls(
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            lyrics_column=str(data.get("lyrics_column", "lyrics_path") or "lyrics_path"),
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            midi_path=_coerce_path(data.get("midi_path"), base_dir=base_dir),
            lyrics_path=_coerce_path(data.get("lyrics_path"), base_dir=base_dir),
        )


def validate_mlp_singer_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported MLP Singer variant; expected one of {', '.join(VARIANTS)}")
    section = config.mlp_singer
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("MLP Singer training requires dataset.manifest_csv")
    for name in ("midi_path", "lyrics_path"):
        value = getattr(section, name)
        if value is not None and not Path(value).is_file():
            raise ConfigError(f"mlp_singer.{name} does not exist: {value}")
