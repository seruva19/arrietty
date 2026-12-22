from __future__ import annotations
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset
from arrietty.training import music_ar
from arrietty.transformers_compat import Adafactor

from arrietty.config import ConfigError, RunConfig
from arrietty.training.songgeneration_generate import generate_songgeneration  # noqa: F401


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]
AUTO_PROMPT_TYPES = frozenset({
    "Pop", "Latin", "Rock", "Electronic", "Metal", "Country", "R&B/Soul",
    "Ballad", "Jazz", "World", "Hip-Hop", "Funk", "Soundtrack", "Auto",
})


@dataclass(slots=True)
class SongGenerationRow:
    example_id: str
    audio_path: Path
    lyrics: str
    description: str
    prompt_audio_path: Path | None
    auto_prompt_type: str


class SongGenerationDataset(Dataset[SongGenerationRow]):
    def __init__(self, rows: list[SongGenerationRow], *, max_duration_sec: float) -> None:
        self.rows = rows
        self.max_duration_sec = max_duration_sec

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> SongGenerationRow:
        return self.rows[index]


def _precision_dtype(precision: str) -> torch.dtype | None:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def _optimizer(config: RunConfig, params: list[torch.nn.Parameter]):
    if config.trainer.optimizer_type == "adamw":
        return torch.optim.AdamW(params, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay)
    if config.trainer.optimizer_type == "adafactor":
        return Adafactor(
            params,
            lr=config.trainer.learning_rate,
            weight_decay=config.trainer.weight_decay,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    raise ConfigError(f"Unsupported SongGeneration optimizer_type: {config.trainer.optimizer_type}")


def _scheduler_name(name: str) -> str:
    if name == "cosine_restarts":
        return "cosine_with_restarts"
    return name


def _load_audio(path: Path, *, sample_rate: int, max_duration_sec: float) -> torch.Tensor:
    waveform, sr = torchaudio.load(path)
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    max_frames = int(sample_rate * max_duration_sec)
    if waveform.shape[-1] > max_frames:
        waveform = waveform[..., :max_frames]
    return waveform


def _read_rows(config: RunConfig) -> list[SongGenerationRow]:
    if config.dataset.manifest_csv is None:
        raise ConfigError("dataset.manifest_csv is required for SongGeneration.")
    manifest_path = config.dataset.manifest_csv.resolve()
    rows: list[SongGenerationRow] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if (row.get("split") or "train").strip() != "train":
                continue
            example_id = (row.get("id") or "").strip()
            audio_rel = (row.get("audio_path") or "").strip()
            if not example_id or not audio_rel:
                continue
            audio_path = (manifest_path.parent / audio_rel).resolve()
            lyrics_path = (row.get("lyrics_path") or "").strip()
            if lyrics_path:
                lyrics = (manifest_path.parent / lyrics_path).resolve().read_text(encoding="utf-8")
            else:
                lyrics = str(row.get("lyrics") or row.get("caption") or "").strip()
            description = str(
                row.get(config.songgeneration.description_column)
                or row.get(config.songgeneration.fallback_caption_column)
                or row.get("caption")
                or ""
            ).strip()
            prompt_value = str(row.get(config.songgeneration.prompt_audio_column) or "").strip()
            auto_prompt_type = str(row.get(config.songgeneration.auto_prompt_column) or "").strip()
            if prompt_value and auto_prompt_type:
                raise ConfigError(
                    f"SongGeneration row {example_id} sets both prompt audio and auto prompt; choose one."
                )
            prompt_audio_path = (manifest_path.parent / prompt_value).resolve() if prompt_value else None
            if prompt_audio_path is not None and not prompt_audio_path.is_file():
                raise ConfigError(f"SongGeneration prompt audio not found: {prompt_audio_path}")
            if auto_prompt_type and auto_prompt_type not in AUTO_PROMPT_TYPES:
                raise ConfigError(
                    f"SongGeneration row {example_id} has unsupported auto prompt type: {auto_prompt_type}"
                )
            if config.songgeneration.normalize_case:
                lyrics = lyrics.lower()
                description = description.lower()
            rows.append(
                SongGenerationRow(
                    example_id=example_id,
                    audio_path=audio_path,
                    lyrics=lyrics,
                    description=description,
                    prompt_audio_path=prompt_audio_path,
                    auto_prompt_type=auto_prompt_type,
                )
            )
    if not rows:
        raise ConfigError("SongGeneration manifest has no train rows.")
    return rows


def _collate(rows: list[SongGenerationRow]) -> dict[str, Any]:
    return {
        "ids": [row.example_id for row in rows],
        "audio_paths": [row.audio_path for row in rows],
        "lyrics": [row.lyrics for row in rows],
        "descriptions": [row.description for row in rows],
        "prompt_audio_paths": [row.prompt_audio_path for row in rows],
        "auto_prompt_types": [row.auto_prompt_type for row in rows],
    }


def _register_omega_resolvers() -> None:
    """Register the OmegaConf resolvers the vendor config.yaml relies on
    (`${eval:...}`, `${load_yaml:...}`, etc.). Mirrors vendor generate.py. Idempotent."""
    from omegaconf import OmegaConf

    for name, fn in [
        ("eval", lambda x: eval(x)),  # noqa: S307 - vendor config uses arithmetic expressions
        ("concat", lambda *x: [item for sub in x for item in sub]),
        ("get_fname", lambda: os.path.splitext(os.path.basename(sys.argv[0]))[0]),
        ("load_yaml", lambda x: list(OmegaConf.load(x))),
    ]:
        try:
            OmegaConf.register_new_resolver(name, fn)
        except Exception:
            # Already registered (resolvers are global); safe to skip.
            pass


def _build_demucs_separator(vendor_repo: Path, device: str) -> Any:
    """Load the vendor htdemucs source-separation model (BagOfModels)."""
    from third_party.demucs.models.pretrained import get_model_from_yaml

    yaml_path = vendor_repo / "third_party" / "demucs" / "ckpt" / "htdemucs.yaml"
    pth_path = vendor_repo / "third_party" / "demucs" / "ckpt" / "htdemucs.pth"
    model = get_model_from_yaml(str(yaml_path), str(pth_path))
    model.to(device).eval()
    return model


def _separate_vocal_bgm(
    demucs: Any,
    mixed_48k: torch.Tensor,
    *,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Source-separate a 48 kHz mixed waveform into (vocal, bgm), both at 48 kHz.

    Mirrors the vendor `Separator` in generate.py: resample to demucs rate, normalise by
    the channel-mean reference, run apply_model, denormalise, take the 'vocal' stem, and
    set bgm = mixed - vocal. Done fully in-memory (no 10s file-load cap)."""
    from third_party.demucs.models.apply import apply_model

    dm_sr = int(demucs.samplerate)
    dm_ch = int(demucs.audio_channels)
    # demucs expects [channels, samples] at its native rate, stereo.
    wav = mixed_48k
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    if dm_sr != 48000:
        wav = torchaudio.functional.resample(wav, 48000, dm_sr)
    if wav.shape[0] == 1 and dm_ch == 2:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > dm_ch:
        wav = wav[:dm_ch]
    wav = wav.to(device)
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        sources = apply_model(
            demucs, wav[None], device=device, shifts=1, split=True, overlap=0.25,
            progress=False, num_workers=0, segment=None,
        )[0]
    sources = sources * ref.std() + ref.mean()
    vocal_idx = demucs.sources.index("vocal") if "vocal" in demucs.sources else demucs.sources.index("vocals")
    vocal = sources[vocal_idx]  # [C, T] @ dm_sr
    if dm_sr != 48000:
        vocal = torchaudio.functional.resample(vocal, dm_sr, 48000)
    # bgm = mixed - vocal at 48 kHz (vendor semantics). Align lengths and channels.
    mixed = mixed_48k.to(vocal.device)
    if mixed.dim() == 1:
        mixed = mixed.unsqueeze(0)
    n = min(mixed.shape[-1], vocal.shape[-1])
    mixed = mixed[..., :n]
    vocal = vocal[..., :n]
    bgm = mixed - vocal  # broadcasts if mixed is mono and vocal stereo (matches vendor)
    return vocal, bgm


def _encode_3stream(
    *,
    mixed_48k: torch.Tensor,
    audio_tokenizer: Any,
    seperate_tokenizer: Any,
    demucs: Any,
    device: str,
) -> torch.Tensor:
    """Produce the [3, T] target token tensor (mixed, vocal, bgm) for one clip."""
    vocal, bgm = _separate_vocal_bgm(demucs, mixed_48k, device=device)
    with torch.no_grad():
        mixed_in = mixed_48k.to(device)
        if mixed_in.dim() == 2:
            mixed_in = mixed_in.unsqueeze(0)  # [1, C, T]
        codes_mixed, _ = audio_tokenizer.encode(mixed_in)  # [1, 1, Tm]
        codes_vocal, codes_bgm = seperate_tokenizer.encode(
            vocal.unsqueeze(0).to(device), bgm.unsqueeze(0).to(device)
        )  # each [1, 1, T]
    tmin = min(codes_mixed.shape[-1], codes_vocal.shape[-1], codes_bgm.shape[-1])
    codes_all = torch.cat(
        [codes_mixed[..., :tmin], codes_vocal[..., :tmin], codes_bgm[..., :tmin]], dim=1
    )  # [1, 3, T]
    return codes_all[0].long().cpu()  # cache on CPU


class SongGenerationPromptEncoder:
    """Build the exact [B, 3, prompt_frames] tensor consumed by lm_levo."""

    def __init__(
        self,
        config: RunConfig,
        *,
        vendor_repo: Path,
        audio_tokenizer: Any,
        seperate_tokenizer: Any,
        demucs: Any,
        device: str,
        sample_rate: int,
    ) -> None:
        self.config = config
        self.vendor_repo = vendor_repo
        self.audio_tokenizer = audio_tokenizer
        self.seperate_tokenizer = seperate_tokenizer
        self.demucs = demucs
        self.device = device
        self.sample_rate = sample_rate
        self.frames = max(1, int(float(config.songgeneration.prompt_seconds) * 25))
        self.cache: dict[tuple[str, str], torch.Tensor] = {}
        self._auto_prompts: Any = None

    def warm(self, rows: list[SongGenerationRow]) -> None:
        for row in rows:
            self.encode(row.prompt_audio_path, row.auto_prompt_type, row.lyrics)

    def batch(self, batch: dict[str, Any]) -> torch.Tensor:
        prompts = [
            self.encode(path, auto_type, lyrics)
            for path, auto_type, lyrics in zip(
                batch["prompt_audio_paths"], batch["auto_prompt_types"], batch["lyrics"], strict=True,
            )
        ]
        return torch.stack(prompts, dim=0)

    def encode(self, path: Path | None, auto_type: str, lyrics: str) -> torch.Tensor:
        if path is not None:
            key = ("audio", str(path))
            if key not in self.cache:
                mixed = _load_audio(
                    path,
                    sample_rate=self.sample_rate,
                    max_duration_sec=float(self.config.songgeneration.prompt_seconds),
                )
                self.cache[key] = _encode_3stream(
                    mixed_48k=mixed,
                    audio_tokenizer=self.audio_tokenizer,
                    seperate_tokenizer=self.seperate_tokenizer,
                    demucs=self.demucs,
                    device=self.device,
                )
            return self._fit(self.cache[key])
        if auto_type:
            language = self._language(lyrics)
            key = (auto_type, language)
            if key not in self.cache:
                choices = self._auto_prompt_choices(auto_type, language)
                token = torch.as_tensor(choices[0]).long().cpu()
                if token.dim() == 3 and token.shape[0] == 1:
                    token = token[0]
                if token.dim() != 2 or token.shape[0] != 3:
                    raise ConfigError(
                        f"SongGeneration auto prompt {auto_type}/{language} has invalid shape {tuple(token.shape)}"
                    )
                self.cache[key] = token
            return self._fit(self.cache[key])
        return torch.full((3, self.frames), 16385, dtype=torch.long)

    def _fit(self, token: torch.Tensor) -> torch.Tensor:
        token = token[:, : self.frames]
        return F.pad(token, (0, self.frames - token.shape[-1]), value=16385)

    def _auto_prompt_choices(self, auto_type: str, language: str) -> Any:
        if self._auto_prompts is None:
            source = self.vendor_repo / "tools" / "new_auto_prompt.pt"
            if not source.is_file():
                raise ConfigError(f"SongGeneration auto-prompt bundle not found: {source}")
            self._auto_prompts = torch.load(source, map_location="cpu", weights_only=True)
        try:
            choices = self._auto_prompts[auto_type][language]
        except (KeyError, TypeError) as exc:
            raise ConfigError(f"SongGeneration auto prompt has no {auto_type}/{language} entry") from exc
        if len(choices) == 0:
            raise ConfigError(f"SongGeneration auto prompt has an empty {auto_type}/{language} entry")
        return choices

    @staticmethod
    def _language(text: str) -> str:
        if not text:
            return "en"
        chinese = sum("\u4e00" <= character <= "\u9fff" for character in text)
        return "zh" if chinese / len(text) >= 0.2 else "en"


def _save_adapters(run_dir: Path, *, lm: Any, step: int, metrics: dict[str, Any]) -> Path:
    checkpoint_dir = run_dir / "checkpoints" / f"step-{step:06d}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(lm, "_music_adapter"):
        music_ar.save(lm, checkpoint_dir)
    else:
        lm.transformer.save_pretrained(str(checkpoint_dir / "transformer"))
        lm.transformer2.save_pretrained(str(checkpoint_dir / "transformer2"))
    (checkpoint_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return checkpoint_dir
