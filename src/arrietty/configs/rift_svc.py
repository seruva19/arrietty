"""Configuration for RIFT-SVC: singing voice conversion with a rectified-flow Diffusion Transformer.

Version 3's DiT predicts the flow from noise to a 128-bin log-mel, conditioned per frame on ContentVec features, pitch and
loudness (RMS), and per clip on a speaker embedding; OpenVPI's 2024.02 NSF-HiFiGAN renders 44.1 kHz audio. Inference
integrates the flow with Euler steps and combines two classifier-free guidances: against a time-downsampled content
vector and against the null speaker.

Implementation details (see vendor/RIFTSVC/UPSTREAM_NOTICE.md):

* The pre-trained checkpoints carry no speaker embedding: a fine-tune adds its own speakers, as upstream's non-strict
  load does, and starts the new rows from the model's own initialisation.
* Pitch: upstream extracts RMVPE, whose weights carry no licence. Harvest (pyworld) and CREPE (torchcrepe) are offered
  instead, placed on the mel grid by upstream's own `post_process_f0`.
* ContentVec comes from the MIT Transformers port `lengyue233/content-vec-best`, the very file upstream bundles.
* Code and weights are CC BY-NC-SA 4.0, and so is the vocoder: every run is non-commercial.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

# config/model/dit-<dim>-<depth>.yaml over dit-base.yaml, as each checkpoint's hyper_parameters record them (only the
# 512-8 release was trained with `zero_null_spk`)
MODEL_CONFIGS = {
    "rift-svc-v3-512-8": {"dim": 512, "depth": 8, "head_dim": 64, "ff_mult": 4, "kernel_size": 31, "n_mel_channels": 128, "zero_null_spk": True},
    "rift-svc-v3-768-12": {"dim": 768, "depth": 12, "head_dim": 64, "ff_mult": 4, "kernel_size": 31, "n_mel_channels": 128},
    "rift-svc-v3-1024-16": {"dim": 1024, "depth": 16, "head_dim": 64, "ff_mult": 4, "kernel_size": 31, "n_mel_channels": 128},
}
VARIANTS = tuple(MODEL_CONFIGS)
F0_EXTRACTORS = ("harvest", "crepe")

SAMPLE_RATE = 44_100
HOP_SIZE = 512
N_FFT = 2048
N_MELS = 128
MEL_FMIN, MEL_FMAX = 40, 16_000
CONTENT_SAMPLE_RATE = 16_000
TARGET_LUFS = -18.0
F0_MIN, F0_MAX = 50.0, 1100.0
MAX_FRAMES = 256  # config/finetune.yaml dataset.max_frame_len


@dataclass(slots=True)
class RIFTSVCConfig:
    audio_column: str = "audio_path"
    speaker_column: str = "speaker"
    f0_extractor: str = "harvest"
    max_frames: int = MAX_FRAMES
    freeze_adaln_and_tembed: bool = True
    drop_speaker_prob: float = 0.0

    # --- generation ---
    source_path: Path | None = None
    speaker: str = ""
    key_shift: float = 0.0
    steps: int = 32
    ds_cfg_strength: float = 0.2
    spk_cfg_strength: float = 0.8
    skip_cfg_strength: float = 0.0
    cfg_skip_layers: int | None = None
    cfg_rescale: float = 0.7
    cvec_downsample_rate: int = 2

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "RIFTSVCConfig":
        data = payload or {}
        skip = data.get("cfg_skip_layers")
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            speaker_column=str(data.get("speaker_column", "speaker") or "speaker"),
            f0_extractor=str(data.get("f0_extractor", "harvest")),
            max_frames=int(data.get("max_frames", MAX_FRAMES)),
            freeze_adaln_and_tembed=bool(data.get("freeze_adaln_and_tembed", True)),
            drop_speaker_prob=float(data.get("drop_speaker_prob", 0.0)),
            source_path=_coerce_path(data.get("source_path"), base_dir=base_dir),
            speaker=str(data.get("speaker", "") or ""),
            key_shift=float(data.get("key_shift", 0.0)),
            steps=int(data.get("steps", 32)),
            ds_cfg_strength=float(data.get("ds_cfg_strength", 0.2)),
            spk_cfg_strength=float(data.get("spk_cfg_strength", 0.8)),
            skip_cfg_strength=float(data.get("skip_cfg_strength", 0.0)),
            cfg_skip_layers=None if skip in (None, "") else int(skip),
            cfg_rescale=float(data.get("cfg_rescale", 0.7)),
            cvec_downsample_rate=int(data.get("cvec_downsample_rate", 2)),
        )


def validate_rift_svc_config(config: Any) -> None:
    variant = config.trainer.model_variant
    if variant not in VARIANTS:
        raise ConfigError(f"Unsupported RIFT-SVC variant; expected one of {', '.join(VARIANTS)}")
    section = config.rift_svc
    if section.f0_extractor not in F0_EXTRACTORS:
        raise ConfigError(f"rift_svc.f0_extractor must be one of {', '.join(F0_EXTRACTORS)}: RMVPE's weights carry no licence")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("RIFT-SVC training requires dataset.manifest_csv")
    if not 32 <= section.max_frames <= 2048:
        raise ConfigError(f"rift_svc.max_frames must be in [32, 2048]; upstream fine-tunes on {MAX_FRAMES}-frame crops")
    if not 0.0 <= section.drop_speaker_prob < 1.0:
        raise ConfigError("rift_svc.drop_speaker_prob must be in [0, 1)")
    if not 1 <= section.steps <= 1000:
        raise ConfigError("rift_svc.steps must be in [1, 1000]")
    for name in ("ds_cfg_strength", "spk_cfg_strength", "skip_cfg_strength", "cfg_rescale"):
        if getattr(section, name) < 0:
            raise ConfigError(f"rift_svc.{name} must be >= 0")
    depth = MODEL_CONFIGS[variant]["depth"]
    if section.skip_cfg_strength > 0 and (section.cfg_skip_layers is None or not 0 <= section.cfg_skip_layers < depth):
        raise ConfigError(f"rift_svc.cfg_skip_layers must name a layer in [0, {depth}) when skip_cfg_strength > 0")
    if section.cvec_downsample_rate < 1:
        raise ConfigError("rift_svc.cvec_downsample_rate must be >= 1")
    if not -24 <= section.key_shift <= 24:
        raise ConfigError("rift_svc.key_shift is in semitones and must be within [-24, 24]")
    if section.source_path is not None and not Path(section.source_path).is_file():
        raise ConfigError(f"rift_svc.source_path does not exist: {section.source_path}")
