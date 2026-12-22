"""Mix YuE2-generated songs into semantic batches so a small dataset cannot erode token grammar.

The minted pack holds the true semantic tokens YuE2 produced for 4,732 of its own songs.
Training draws from the ``minted`` split; a fixed slice of ``minted_val`` is scored at each
checkpoint and should stay flat. Pack songs are longer than a training context, so each is
cut to its opening ``yue2.max_length`` tokens (the song start keeps positions meaningful);
``MUSIC_END`` is kept only when the whole song fits.
"""
from __future__ import annotations

import math
from pathlib import Path

from arrietty.config import ConfigError
from arrietty.training.yue2_data import CODEC_OFFSET, MUSIC_END, text_prefix

MIN_BODY_TOKENS = 16


def regularizer_example(record: dict, tokenizer, max_length: int) -> dict | None:
    """A semantic-only example from one pack song, or None when its prompt leaves no room."""
    try:
        prefix = text_prefix(tokenizer, record["style"], record["lyrics"], "off", "")
    except ConfigError:
        return None
    room = max_length - len(prefix) - 1
    if room < MIN_BODY_TOKENS:
        return None
    codec = [int(value) for value in record["codec"]]
    complete = len(codec) <= room
    body = [value + CODEC_OFFSET for value in codec[:room]] + ([MUSIC_END] if complete else [])
    input_ids = prefix + body
    labels = [-100] * len(prefix) + body
    return {"prefix_ids": prefix, "semantic_tokens": codec[:room], "latents": None, "input_ids": input_ids,
            "labels": labels, "regularizer": record["name"], "complete": complete}


class RegularizerPool:
    def __init__(self, path: Path, tokenizer, max_length: int, *, validation_songs: int = 6):
        from arrietty.assets.yue2_realaudio import load_regularizer, sha256_file

        records = load_regularizer(path)
        self.tokenizer, self.max_length = tokenizer, max_length
        self.train = [record for record in records if record["src"] == "minted"]
        held = sorted((record for record in records if record["src"] == "minted_val"), key=lambda r: r["name"])
        self.validation = []
        for record in held:
            example = regularizer_example(record, tokenizer, max_length)
            if example is not None:
                self.validation.append(example)
            if len(self.validation) == validation_songs:
                break
        if not self.train or (validation_songs and not self.validation):
            raise ConfigError(f"yue2.max_length={max_length} leaves no room for minted regularizer songs")
        self.identity = {"name": "mothersuperior-minted-v1", "sha256": sha256_file(path), "train_songs": len(self.train),
                         "validation_songs": [example["regularizer"] for example in self.validation]}

    def draw(self, generator) -> dict:
        import torch

        for _ in range(32):
            record = self.train[int(torch.randint(len(self.train), (1,), generator=generator))]
            example = regularizer_example(record, self.tokenizer, self.max_length)
            if example is not None:
                return example
        raise ConfigError(f"yue2.max_length={self.max_length} leaves no room for minted regularizer songs")


def regularizer_count(dataset_items: int, fraction: float, generator) -> int:
    """Regularizer songs to add so they make up ``fraction`` of a group in expectation."""
    import torch

    if fraction <= 0 or dataset_items <= 0:
        return 0
    expected = dataset_items * fraction / (1.0 - fraction)
    whole = math.floor(expected)
    return whole + int(float(torch.rand((), generator=generator)) < expected - whole)
