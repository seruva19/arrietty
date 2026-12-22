"""Dataset for Pop2Piano: paired pop audio and its piano cover.

One manifest row is one recording. The released feature extractor splits the audio
into beat-aligned chunks - it runs a beat tracker over the signal first - and each
chunk becomes one training example paired with the notes of the cover that fall inside
it. `pop2piano_tokens.py` does that pairing and explains why the labels cannot come
from the shipped forward tokenizer.

The number of chunks is a property of the recording, not a setting: it is however many
beat groups the tracker finds. `max_chunks` only bounds how many of them one example
carries, so a long recording does not turn into one enormous batch.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.training.pop2piano_tokens import encode_labels


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


class Pop2PianoManifestDataset:
    def __init__(self, config: RunConfig, processor: Any, *, require_midi: bool = True):
        manifest = config.dataset.manifest_csv
        direct = self.section_source(config) if not require_midi else None
        if direct is not None:
            self.manifest = None
            self.section = getattr(config, "pop2piano")
            self.processor = processor
            self.rows = [{self.section.audio_column: str(direct)}]
            return
        if manifest is None:
            raise ConfigError("Pop2Piano manifest is missing")
        if not manifest.is_file():
            raise ConfigError(f"Pop2Piano manifest is missing: {manifest}")
        self.manifest = manifest
        self.section = getattr(config, "pop2piano")
        self.processor = processor
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        if not self.rows:
            raise ConfigError("Pop2Piano manifest is empty")
        columns = [self.section.audio_column]
        if require_midi:
            columns.append(self.section.midi_column)
        for column in columns:
            if column not in self.rows[0]:
                raise ConfigError(
                    f"Pop2Piano manifest has no '{column}' column; "
                    f"{'training needs paired audio and piano MIDI' if require_midi else 'generation needs audio'}. "
                    f"Columns are {', '.join(self.rows[0])}"
                )

    @staticmethod
    def section_source(config: RunConfig) -> Path | None:
        return getattr(config, "pop2piano").source_audio

    def __len__(self) -> int:
        return len(self.rows)

    def composer(self, index: int) -> str:
        return str(self.rows[index].get(self.section.composer_column) or self.section.composer)

    def audio_path(self, index: int) -> Path:
        value = str(self.rows[index][self.section.audio_column] or "").strip()
        if not value:
            raise ConfigError(f"Pop2Piano manifest row {index + 2} has no audio path")
        path = Path(value)
        if path.is_absolute():
            return path
        assert self.manifest is not None
        return _resolve(self.manifest, value)

    def midi_path(self, index: int) -> Path:
        assert self.manifest is not None
        return _resolve(self.manifest, self.rows[index][self.section.midi_column])

    def features(self, index: int) -> dict[str, Any]:
        """Run the released feature extractor over one recording."""
        import librosa

        path = self.audio_path(index)
        if not path.is_file():
            raise ConfigError(f"Pop2Piano audio file is missing: {path}")
        rate = int(self.processor.feature_extractor.sampling_rate)
        audio, _ = librosa.load(str(path), sr=rate, mono=True)
        return self.processor.feature_extractor(audio, sampling_rate=rate, return_tensors="pt")

    def __getitem__(self, index: int) -> dict[str, Any]:
        import pretty_midi
        import torch

        inputs = self.features(index)
        chunks = int(inputs["input_features"].shape[0])

        midi_path = self.midi_path(index)
        if not midi_path.is_file():
            raise ConfigError(f"Pop2Piano piano MIDI is missing: {midi_path}")
        midi = pretty_midi.PrettyMIDI(str(midi_path))
        notes = sorted(
            (note for instrument in midi.instruments for note in instrument.notes),
            key=lambda note: (note.start, note.pitch),
        )
        beatstep = inputs["extrapolated_beatstep"][0].numpy()
        labels = encode_labels(notes, beatstep, chunks, self.processor.tokenizer)

        keep = min(chunks, self.section.max_chunks)
        limit = self.section.max_label_length
        return {
            "input_features": inputs["input_features"][:keep],
            "labels": [torch.tensor(row[:limit], dtype=torch.long) for row in labels[:keep]],
            "composer": self.composer(index),
            "notes": len(notes),
        }


def collate_pop2piano(items: list[dict[str, Any]], *, pad_token_id: int) -> dict[str, Any]:
    """Flatten every recording's chunks into one batch of chunks.

    A chunk is the unit the model sees, so a batch of two recordings with four chunks
    each is eight examples rather than two. Label padding is -100 so it leaves the
    loss; the encoder side is already a fixed-size feature tensor.
    """
    import torch

    features = torch.cat([item["input_features"] for item in items], dim=0)
    rows = [row for item in items for row in item["labels"]]
    width = max(int(row.shape[0]) for row in rows)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    for position, row in enumerate(rows):
        labels[position, : row.shape[0]] = row
    composers = [item["composer"] for item in items for _ in item["labels"]]
    return {"input_features": features, "labels": labels, "composers": composers}
