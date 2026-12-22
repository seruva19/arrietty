"""SonicMaster's corpus: a degraded recording, its clean counterpart, and an instruction.

Every row is a *triple*, and that is what makes this backend different from every other
audio one here. The others learn a distribution over music; this one learns a
transformation, so it needs both ends of it.

**The objective is a flow from the degraded latent to the clean one - there is no noise
anywhere.** Upstream's `forward` interpolates

    interpolated = (1 - u) * degraded_latents + u * clean_latents
    target       = clean_latents - degraded_latents

and asks the transformer to predict that difference at `timestep = 1 - u`. Every other
flow-matching backend in this catalogue interpolates between *noise* and data. Wiring
this one the usual way trains a perfectly good unconditional music model that ignores
the recording it was given.

**Latents are computed once per item on the selected device.** Chunks contain
30 seconds of stereo at 44.1 kHz. The trainer pins `num_workers` to 0 so dataloader
processes do not duplicate the VAE encoder.

**Both sides must be the same length.** A degraded file and its clean counterpart that
differ by even one sample produce latents of different frame counts, and the subtraction
in the objective then broadcasts instead of failing - silently training on a misaligned
pair. `check_alignment` compares them before the first step.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.sonicmaster import SAMPLE_RATE


class SonicMasterManifestDataset:
    """Degraded/clean pairs with an instruction, encoded to latents on demand."""

    def __init__(self, config: Any, vae: Any, device: Any) -> None:
        self.config = config
        self.section = config.sonicmaster
        self.vae = vae
        self.device = device
        self.rows = self._read(config.dataset.manifest_csv)
        self.samples = self.section.chunk_seconds * SAMPLE_RATE

    def _read(self, manifest: Path) -> list[dict[str, str]]:
        with Path(manifest).open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ConfigError(f"SonicMaster manifest is empty: {manifest}")
        for column in (
            self.section.audio_column, self.section.target_column, self.section.prompt_column
        ):
            if column not in rows[0]:
                raise ConfigError(
                    f"SonicMaster learns a transformation, so every row needs all three "
                    f"of it: a degraded recording ({self.section.audio_column!r}), the "
                    f"clean one ({self.section.target_column!r}) and the instruction "
                    f"({self.section.prompt_column!r}). {manifest} has "
                    f"{', '.join(sorted(rows[0]))}."
                )
        return rows

    def __len__(self) -> int:
        return len(self.rows)

    def _path(self, index: int, column: str) -> Path:
        value = (self.rows[index].get(column) or "").strip()
        if not value:
            raise ConfigError(f"row {index} of the SonicMaster manifest has no {column!r}")
        path = Path(value)
        if not path.is_absolute():
            path = (Path(self.config.dataset.manifest_csv).parent / path).resolve()
        if not path.is_file():
            raise ConfigError(f"SonicMaster audio is missing: {path}")
        return path

    def _load(self, path: Path) -> Any:
        import torchaudio

        from arrietty.training.sonicmaster import prepare_audio

        waveform, sample_rate = torchaudio.load(str(path))
        waveform = prepare_audio(waveform, sample_rate)
        return waveform[:, : self.samples]

    def check_alignment(self) -> list[tuple[int, int, int]]:
        """Rows whose two sides differ in length, with both lengths."""
        mismatched = []
        for index in range(len(self)):
            degraded = self._load(self._path(index, self.section.audio_column))
            clean = self._load(self._path(index, self.section.target_column))
            if degraded.shape[1] != clean.shape[1]:
                mismatched.append((index, degraded.shape[1], clean.shape[1]))
        return mismatched

    def __getitem__(self, index: int) -> tuple[Any, Any, str]:
        import torch

        degraded = self._load(self._path(index, self.section.audio_column))
        clean = self._load(self._path(index, self.section.target_column))
        if degraded.shape[1] != clean.shape[1]:
            raise ConfigError(
                f"row {index}: the degraded recording is {degraded.shape[1]} samples and "
                f"the clean one {clean.shape[1]}. The objective subtracts one latent from "
                f"the other, which would broadcast rather than fail."
            )
        if degraded.shape[1] < self.samples:
            pad = self.samples - degraded.shape[1]
            degraded = torch.nn.functional.pad(degraded, (0, pad))
            clean = torch.nn.functional.pad(clean, (0, pad))

        with torch.no_grad():
            degraded_latent = self.vae.encode(
                degraded.unsqueeze(0).to(self.device)
            ).latent_dist.mode()
            clean_latent = self.vae.encode(
                clean.unsqueeze(0).to(self.device)
            ).latent_dist.mode()
        prompt = (self.rows[index].get(self.section.prompt_column) or "").strip()
        if not prompt:
            raise ConfigError(
                f"row {index} has no instruction. The instruction is what selects the "
                f"enhancement; an empty one trains the model to do nothing in particular."
            )
        # `[1, C, T]` -> `[T, C]`, which is the layout the transformer reads.
        return clean_latent[0].transpose(0, 1), degraded_latent[0].transpose(0, 1), prompt

    def report(self) -> dict[str, Any]:
        mismatched = self.check_alignment()
        return {
            "pairs": len(self),
            "chunk_seconds": self.section.chunk_seconds,
            "misaligned_pairs": len(mismatched),
            "instructions": len({
                (row.get(self.section.prompt_column) or "").strip() for row in self.rows
            }),
        }


def collate_sonicmaster(batch: list[tuple[Any, Any, str]]) -> tuple[Any, Any, list[str]]:
    import torch

    clean, degraded, prompts = zip(*batch)
    return torch.stack(list(clean)), torch.stack(list(degraded)), list(prompts)
