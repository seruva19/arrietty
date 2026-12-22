"""REMI dataset for MuseMorphose.

Input contract: one pickle per piece holding `(bar_positions, events)`, where an event
is `{"name": ..., "value": ...}` - the format the published REMI-pop-1.7K dataset
ships. MIDI is deliberately NOT accepted: upstream provides no MIDI-to-REMI encoder,
and its `Chord` events come from a chord recogniser that was never released. Guessing
that step would put the corpus outside the training distribution, which shows up only
as a poor model, never as an error.

Attribute classes are computed here rather than read from a sidecar, using the upstream
thresholds, so a user's own REMI needs no extra preprocessing.
"""

from __future__ import annotations

import csv
import io
import pickle
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig

# Upstream `attributes.py`: bar-level bins, 8 classes each via searchsorted.
RHYTHM_BOUNDS = (0.2, 0.25, 0.32, 0.38, 0.44, 0.5, 0.63)
POLYPHONY_BOUNDS = (2.63, 3.06, 3.50, 4.00, 4.63, 5.44, 6.44)
# A bar is 16 sixteenth-note slots in the REMI grid this model was trained on.
SLOTS_PER_BAR = 16


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


class _PlainDataUnpickler(pickle.Unpickler):
    """Read pickle containers without allowing imports or object construction."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"global {module}.{name} is not allowed")

    def persistent_load(self, pid: Any) -> Any:
        raise pickle.UnpicklingError("persistent pickle references are not allowed")


def _load_plain_pickle(path: Path, label: str) -> Any:
    try:
        return _PlainDataUnpickler(io.BytesIO(path.read_bytes())).load()
    except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, IndexError, TypeError, ValueError) as exc:
        raise ConfigError(f"MuseMorphose {label} is not a plain-data pickle: {path}") from exc


def load_vocabulary(path: Path) -> tuple[dict[str, int], dict[int, Any]]:
    """The upstream vocabulary pickle is `[event2idx, idx2event]`."""
    if not path.is_file():
        raise ConfigError(f"MuseMorphose REMI vocabulary is missing: {path}")
    payload = _load_plain_pickle(path, "vocabulary")
    if not isinstance(payload, (list, tuple)) or len(payload) < 2:
        raise ConfigError(f"MuseMorphose vocabulary has an unexpected layout: {path}")
    event2idx, idx2event = payload[0], payload[1]
    if not isinstance(event2idx, dict) or not all(
        isinstance(key, str) and isinstance(value, int) and not isinstance(value, bool)
        for key, value in event2idx.items()
    ):
        raise ConfigError(f"MuseMorphose vocabulary event table is invalid: {path}")
    if not isinstance(idx2event, dict) or not all(
        isinstance(key, int) and not isinstance(key, bool) and isinstance(value, str)
        for key, value in idx2event.items()
    ):
        raise ConfigError(f"MuseMorphose vocabulary reverse table is invalid: {path}")
    return event2idx, idx2event


def load_piece(path: Path) -> tuple[list[int], list[dict[str, Any]]]:
    if not path.is_file():
        raise ConfigError(f"MuseMorphose REMI piece is missing: {path}")
    payload = _load_plain_pickle(path, "REMI piece")
    if not isinstance(payload, (list, tuple)) or len(payload) < 2:
        raise ConfigError(
            f"MuseMorphose expects a pickle of (bar_positions, events): {path}"
        )
    bar_positions, events = payload[0], payload[1]
    if not isinstance(bar_positions, (list, tuple)) or not all(
        isinstance(position, int) and not isinstance(position, bool) for position in bar_positions
    ):
        raise ConfigError(f"MuseMorphose piece has invalid bar_positions: {path}")
    if not isinstance(events, (list, tuple)) or not events:
        raise ConfigError(f"MuseMorphose piece has no events: {path}")
    if not all(
        isinstance(event, dict)
        and set(event) == {"name", "value"}
        and isinstance(event["name"], str)
        and (event["value"] is None or isinstance(event["value"], (str, int, float)))
        and not isinstance(event["value"], bool)
        for event in events
    ):
        raise ConfigError(f"MuseMorphose piece has invalid REMI events: {path}")
    return list(bar_positions), list(events)


def _classify(value: float, bounds: tuple[float, ...]) -> int:
    """`numpy.searchsorted` semantics, without importing numpy for seven comparisons."""
    for index, bound in enumerate(bounds):
        if value < bound:
            return index
    return len(bounds)


def bar_attributes(events: list[dict[str, Any]], bar_positions: list[int]) -> tuple[list[int], list[int]]:
    """Per-bar (rhythmic intensity, polyphony) classes, by the upstream definitions.

    Rhythmic intensity is the fraction of the bar's sixteenth-note slots that carry an
    onset; polyphony is the mean number of notes per slot that has any.
    """
    rhythm: list[int] = []
    polyphony: list[int] = []
    boundaries = [*bar_positions, len(events)]
    for start, end in zip(boundaries, boundaries[1:]):
        slots: dict[int, int] = {}
        position = 0
        for event in events[start:end]:
            name = str(event.get("name", ""))
            # The released vocabulary spells a within-bar position as `Beat_<slot>`.
            if name in ("Beat", "Position"):
                try:
                    position = int(str(event.get("value")).split("_")[-1])
                except (TypeError, ValueError):
                    position = 0
            elif name == "Note_Pitch":
                slots[position] = slots.get(position, 0) + 1
        onset_slots = len(slots)
        notes = sum(slots.values())
        rhythm.append(_classify(onset_slots / SLOTS_PER_BAR, RHYTHM_BOUNDS))
        polyphony.append(_classify(notes / max(1, onset_slots), POLYPHONY_BOUNDS))
    return rhythm, polyphony


class MuseMorphoseManifestDataset:
    """One REMI piece per row, cut into a bar window the model can hold."""

    def __init__(self, config: RunConfig, vocabulary: dict[str, int]):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = config.musemorphose
        self.vocabulary = vocabulary
        # Upstream appends PAD one past the vocabulary rather than reserving a token
        # inside it, which is why the model head has one more row than the vocab has
        # entries. Falling back to 0 would pad with Bar_None and corrupt every padded
        # position, silently.
        self.pad_token = len(vocabulary)
        if not manifest.is_file():
            raise ConfigError(f"MuseMorphose manifest is missing: {manifest}")
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or []
            self.rows = list(reader)
        if self.section.remi_column not in columns:
            raise ConfigError(
                f"MuseMorphose manifest lacks the REMI column {self.section.remi_column!r}; "
                f"columns are {', '.join(columns) or '(none)'}"
            )
        if not self.rows:
            raise ConfigError("MuseMorphose manifest is empty")

    def __len__(self) -> int:
        return len(self.rows)

    def piece_path(self, index: int) -> Path:
        raw = str(self.rows[index].get(self.section.remi_column) or "").strip()
        if not raw:
            raise ConfigError(f"MuseMorphose manifest row {index + 2} has no REMI path")
        return _resolve(self.manifest, raw)

    def __getitem__(self, index: int):
        import torch

        path = self.piece_path(index)
        bar_positions, events = load_piece(path)
        rhythm, polyphony = bar_attributes(events, bar_positions)

        bars = min(self.section.max_bars, max(1, len(bar_positions)))
        window_end = bar_positions[bars] if bars < len(bar_positions) else len(events)
        boundaries = [*bar_positions[:bars], window_end]
        def encode(event: dict[str, Any]) -> int:
            # The released vocabulary carries no UNK token, so an unmapped event is a
            # genuine mismatch between the corpus and the model, not something to
            # paper over with a placeholder.
            token = f"{event.get('name')}_{event.get('value')}"
            index = self.vocabulary.get(token)
            if index is None:
                raise ConfigError(
                    f"MuseMorphose vocabulary has no entry for {token!r}: {path}. "
                    "The released vocabulary covers REMI-pop-1.7K; check the piece's events."
                )
            return int(index)

        # The encoder sees each bar separately; the decoder sees the flat stream.
        encoder_bars = []
        for start, end in zip(boundaries, boundaries[1:]):
            tokens = [encode(event) for event in events[start:end]][: self.section.enc_seqlen]
            tokens += [self.pad_token] * (self.section.enc_seqlen - len(tokens))
            encoder_bars.append(tokens)
        while len(encoder_bars) < bars:
            encoder_bars.append([self.pad_token] * self.section.enc_seqlen)

        flat = [encode(event) for event in events[: boundaries[-1]]][: self.section.dec_seqlen]
        decoder_input = flat[:-1] or flat
        decoder_target = flat[1:] or flat

        # Where each bar starts inside the decoder stream, plus a closing sentinel.
        positions = [min(p, len(decoder_input)) for p in bar_positions[:bars]]
        positions.append(len(decoder_input))

        return {
            "encoder_bars": torch.tensor(encoder_bars, dtype=torch.long),
            "decoder_input": torch.tensor(decoder_input, dtype=torch.long),
            "decoder_target": torch.tensor(decoder_target, dtype=torch.long),
            "bar_positions": torch.tensor(positions, dtype=torch.long),
            "rhythm": torch.tensor(rhythm[:bars] or [0], dtype=torch.long),
            "polyphony": torch.tensor(polyphony[:bars] or [0], dtype=torch.long),
        }


def collate_musemorphose(items: list[dict[str, Any]], *, pad_token_id: int):
    """Pad a batch to the widest example; targets use -100 so padding leaves the loss."""
    import torch

    bars = max(int(item["encoder_bars"].shape[0]) for item in items)
    enc_len = int(items[0]["encoder_bars"].shape[1])
    dec_len = max(int(item["decoder_input"].shape[0]) for item in items)
    batch = len(items)

    # (seqlen_per_bar, batch, n_bars), the shape the upstream forward expects.
    encoder = torch.full((enc_len, batch, bars), pad_token_id, dtype=torch.long)
    decoder_input = torch.full((dec_len, batch), pad_token_id, dtype=torch.long)
    decoder_target = torch.full((dec_len, batch), -100, dtype=torch.long)
    rhythm = torch.zeros((dec_len, batch), dtype=torch.long)
    polyphony = torch.zeros((dec_len, batch), dtype=torch.long)
    positions = torch.zeros((batch, bars + 1), dtype=torch.long)

    for column, item in enumerate(items):
        item_bars = int(item["encoder_bars"].shape[0])
        encoder[:, column, :item_bars] = item["encoder_bars"].transpose(0, 1)
        length = int(item["decoder_input"].shape[0])
        decoder_input[:length, column] = item["decoder_input"]
        decoder_target[:length, column] = item["decoder_target"]
        bar_pos = item["bar_positions"].tolist()
        positions[column, : len(bar_pos)] = item["bar_positions"]
        # Attribute classes are per bar but the decoder reads them per position, so
        # each bar's class is broadcast across the positions it covers.
        for bar, (start, end) in enumerate(zip(bar_pos, bar_pos[1:])):
            if bar >= int(item["rhythm"].shape[0]):
                break
            rhythm[start:end, column] = item["rhythm"][bar]
            polyphony[start:end, column] = item["polyphony"][bar]

    # The encoder reads every one of `enc_len` slots per bar, so the mask must cover
    # padded POSITIONS, not just wholly padded bars. PAD appears nowhere in real
    # content, which makes the token itself a sound test. Shape is (batch * n_bars,
    # seqlen_per_bar), matching the upstream forward.
    padding_mask = encoder.permute(1, 2, 0).reshape(batch * bars, enc_len) == pad_token_id

    return {
        "encoder": encoder,
        "decoder_input": decoder_input,
        "decoder_target": decoder_target,
        "bar_positions": positions,
        "rhythm": rhythm,
        "polyphony": polyphony,
        "padding_mask": padding_mask,
    }
