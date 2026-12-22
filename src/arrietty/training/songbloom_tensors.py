from __future__ import annotations

import torch


def pad_sketch(sketches: list[torch.Tensor], *, eos_token_id: int) -> torch.Tensor:
    max_len = max(int(sketch.shape[-1]) for sketch in sketches)
    padded = torch.full((len(sketches), max_len), eos_token_id, dtype=torch.long, device=sketches[0].device)
    for index, sketch in enumerate(sketches):
        padded[index, : sketch.shape[-1]] = sketch
    return padded
