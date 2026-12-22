"""MIDI songs for MuseCoco, cut and described by upstream's own extractor, and the per-epoch attribute draws.

Each file goes once through `DataExtractor('v3', 'REMIGEN2').extract(cut_method='random_2', normalize_pitch_value=True)`,
as `extract_data.py` runs it: the song is transposed to C major or A minor, tokenized, and cut into pieces of up to 16
bars, each with the 15 attribute values the checkpoint was trained on. Pieces with more than 2,560 music tokens are
dropped, as `split_data.py` drops them for the checkpoint's `truncated_2560` data. Every epoch draws which attributes
each piece gives anew (`get_input_command_token_v3` with `--command_mask_prob -1`), as `CommandDataset` does per item.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError
from arrietty.training.musecoco_runtime import TRUNCATED_LENGTH, Dictionary, attribute_vectors, example, extract_pieces, full_command, training_command


def read_midis(config: Any) -> list[Path]:
    section = config.musecoco
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.midi_column not in rows[0]:
        raise ConfigError(f"MuseCoco manifest needs a {section.midi_column} column: {manifest}")
    paths = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.midi_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"MuseCoco row {index}: {section.midi_column} is missing or not a file: {raw!r}")
        paths.append(path)
    return paths


def prepare_pieces(upstream: Any, paths: list[Path], warn: Callable[[str, dict], None] | None = None) -> list[dict[str, Any]]:
    """Every usable piece: its REMIGEN2 music tokens and its attribute vectors."""
    pieces: list[dict[str, Any]] = []
    for path in paths:
        try:
            tokens, found = extract_pieces(upstream, path)
        except Exception as error:  # upstream's extract_data.py skips a file it cannot process, and so does this
            if warn:
                warn(f"MuseCoco could not extract {path.name}: {error}", {"path": str(path)})
            continue
        for piece in found:
            music = tokens[piece["token_begin"]:piece["token_end"]]
            if len(music) > TRUNCATED_LENGTH:
                continue
            pieces.append({"name": f"{path.name}:{piece['bar_begin']}-{piece['bar_end']}", "music": music,
                           "values": piece["values"], "vectors": attribute_vectors(upstream, piece["values"])})
    return pieces


def epoch_examples(vocab: Dictionary, pieces: list[dict[str, Any]], rng: Any) -> list[dict[str, Any]]:
    return [example(vocab, training_command(piece["vectors"], rng), piece["music"]) for piece in pieces]


def fixed_examples(vocab: Dictionary, pieces: list[dict[str, Any]], limit: int, max_music: int = TRUNCATED_LENGTH) -> list[dict[str, Any]]:
    """Every attribute given, for measurements that must not change between runs."""
    return [example(vocab, full_command(piece["vectors"]), piece["music"][:max_music]) for piece in pieces[:limit]]
