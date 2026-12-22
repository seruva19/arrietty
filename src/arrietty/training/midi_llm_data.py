"""Dataset and vocabulary glue for MIDI-LLM.

The released checkpoint is Llama 3.2 1B with its embedding table grown from
128,256 to 183,286 rows. Rows above `LLAMA_VOCAB_SIZE` hold MIDI events in the
Anticipation arrival-time encoding, so a training example is one flat sequence:

    <caption tokens, Llama vocab> <MIDI_BOS> <MIDI event tokens, offset vocab>

Text and MIDI therefore share one causal LM loss; only the offset differs.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig

# Mirrors midi_llm/utils.py in the upstream repository. The offset is the base
# Llama vocabulary size, and the MIDI stream always opens with this BOS row.
LLAMA_VOCAB_SIZE = 128256
MIDI_BOS_ID = 55026
MIDI_BOS_TOKEN = LLAMA_VOCAB_SIZE + MIDI_BOS_ID

# Anticipation encodes each note as a (time, duration, note) triple.
EVENT_WIDTH = 3


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def midi_to_tokens(path: Path) -> list[int]:
    """Read a MIDI file into Anticipation event tokens, unshifted."""
    from anticipation.convert import midi_to_events

    try:
        events = midi_to_events(str(path))
    except Exception as error:  # noqa: BLE001 - upstream raises bare exceptions
        raise ConfigError(f"MIDI-LLM could not tokenize {path}: {error}") from error
    if not events:
        raise ConfigError(f"MIDI-LLM found no notes in {path}")
    return [int(token) for token in events]


def tokens_to_midi(tokens: list[int], path: Path) -> tuple[int, int]:
    """Write Anticipation event tokens to a MIDI file.

    Returns (events decoded, note-on events written). The file is well formed - every
    note-on is matched by a note-off - but a strict reader resolves FEWER notes than
    note-on events when the model restrikes a pitch that is still sounding. So this is
    deliberately named for what it counts, not for what a MIDI library will report.
    """
    from anticipation.convert import events_to_midi

    usable = trim_to_events(tokens)
    if not usable:
        raise ConfigError("MIDI-LLM produced no decodable events")
    midi = events_to_midi(usable)
    midi.save(str(path))
    note_events = sum(
        1
        for track in midi.tracks
        for message in track
        if message.type == "note_on" and getattr(message, "velocity", 0) > 0
    )
    return len(usable) // EVENT_WIDTH, note_events


def trim_to_events(tokens: list[int]) -> list[int]:
    """Drop out-of-vocabulary tails and truncate to whole (time, dur, note) triples.

    Sampling is unconstrained, so the model can emit a text-vocabulary row or the
    BOS row again. Either one ends the decodable prefix: a partial triple would
    desynchronise every following event rather than corrupt one note.
    """
    usable: list[int] = []
    for token in tokens:
        if token < 0 or token >= MIDI_BOS_ID:
            break
        usable.append(token)
    return usable[: len(usable) - len(usable) % EVENT_WIDTH]


def has_excessive_notes(tokens: list[int], limit: int) -> bool:
    """Reject degenerate outputs that stack more notes on one onset than `limit`.

    Upstream applies the same guard before saving; a run of identical onsets is
    the characteristic failure of an under-trained or over-heated sample.
    """
    counts: dict[int, int] = {}
    for index in range(0, len(tokens) - EVENT_WIDTH + 1, EVENT_WIDTH):
        onset = tokens[index]
        counts[onset] = counts.get(onset, 0) + 1
        if counts[onset] > limit:
            return True
    return False


def caption_prefix(config: RunConfig, caption: str) -> str:
    """The exact prompt shape used at training: system prefix, caption, trailing space."""
    return f"{config.midi_llm.system_prompt}{caption.strip()} "


class MidiLlmManifestDataset:
    """Pairs a text caption with a MIDI file, as (input_ids, labels)."""

    def __init__(self, config: RunConfig, tokenizer: Any):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = config.midi_llm
        self.config = config
        self.tokenizer = tokenizer
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        if not self.rows:
            raise ConfigError("MIDI-LLM manifest is empty")
        missing = [
            column
            for column in (self.section.caption_column, self.section.midi_path_column)
            if column not in self.rows[0]
        ]
        if missing:
            raise ConfigError(f"MIDI-LLM manifest lacks required columns: {missing}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        row = self.rows[index]
        caption = str(row.get(self.section.caption_column) or "").strip()
        if not caption:
            raise ConfigError(f"MIDI-LLM row {index} has an empty caption")
        raw = str(row.get(self.section.midi_path_column) or "").strip()
        if not raw:
            raise ConfigError(f"MIDI-LLM row {index} has no MIDI path")
        path = _resolve(self.manifest, raw)
        if not path.is_file():
            raise ConfigError(f"MIDI-LLM MIDI file is missing: {path}")

        text_ids = self.tokenizer(caption_prefix(self.config, caption), add_special_tokens=True)["input_ids"]
        midi_ids = [token + LLAMA_VOCAB_SIZE for token in midi_to_tokens(path)]
        input_ids = [*text_ids, MIDI_BOS_TOKEN, *midi_ids][: self.section.context_length]
        if len(input_ids) <= len(text_ids) + 1:
            raise ConfigError(
                f"MIDI-LLM caption leaves no room for MIDI at context_length="
                f"{self.section.context_length}: {path}"
            )

        labels = list(input_ids)
        if not self.section.loss_on_text:
            # Predict the MIDI continuation only. The BOS row stays supervised so
            # the model still learns where the caption ends.
            for position in range(min(len(text_ids), len(labels))):
                labels[position] = -100
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )


def collate_midi_llm(items: list[Any], *, pad_token_id: int):
    """Right-pad a batch; padded positions are masked out of both loss and attention."""
    import torch

    inputs, labels = zip(*items)
    width = max(int(item.shape[0]) for item in inputs)
    input_batch = torch.full((len(inputs), width), pad_token_id, dtype=torch.long)
    label_batch = torch.full((len(inputs), width), -100, dtype=torch.long)
    attention = torch.zeros((len(inputs), width), dtype=torch.long)
    for row, (sequence, target) in enumerate(zip(inputs, labels)):
        length = int(sequence.shape[0])
        input_batch[row, :length] = sequence
        label_batch[row, :length] = target
        attention[row, :length] = 1
    return input_batch, label_batch, attention
