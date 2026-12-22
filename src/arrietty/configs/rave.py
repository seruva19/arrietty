"""Configuration for RAVE (acids-ircam/RAVE): a realtime audio variational autoencoder for timbre transfer at 48 kHz.

RAVE encodes audio (through a PQMF filter bank) into a low-rate latent sequence and decodes it back; running a recording
through a model trained on another sound re-synthesises it in that sound's timbre. The released weights provisioned here
are the Intelligent Instruments Lab's three complete training checkpoints (`Intelligent-Instruments-Lab/rave-models`,
CC BY-NC 4.0): PyTorch Lightning checkpoints with the encoder, decoder, discriminator and both optimisers, trained with
the IIL fork of RAVE (`victor-shepardson/RAVE`), whose code matches them. The collection's other models are TorchScript
streaming exports without the discriminator and are not provisioned.

Implementation details (see vendor/RAVE/UPSTREAM_NOTICE.md):

* The model is built from the checkpoint's own `config.gin` with the vendored fork and loaded strictly.
* Fine-tuning is the fork's transfer learning, as the IIL card prescribes: `train.py --transfer_ckpt` with
  `configs/transfer.gin` - the checkpoint's weights (encoder, decoder, discriminator) with fresh optimisers, a
  reconstruction-only phase of `phase_1_steps` (transfer.gin: 100), then the adversarial phase; the encoder keeps training
  (`freeze_encoder = False`); the KL weight warms up from 1e-6 to the config's target over 20,000 steps.
* Losses are `RAVE.training_step`'s: multi-scale spectral distance on the PQMF bands and on the waveform, the KL term,
  and after phase 1 hinge adversarial + 20 x feature matching, the discriminator updated on every fourth batch instead of
  the generator. Adam (0.5, 0.9): 1e-3 for the generator (LinearLR 1.0 -> 0.1 over phase 1), 1e-4 for the discriminator.
* Data follows `rave.dataset.get_dataset` with the fork's defaults: random crops of `n_signal` samples (126,976 by default,
  a multiple of every model's block size), all-pass phase mangling with probability 0.8, 16-bit dequantisation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("organ_archive_b512_r48000", "organ_archive_b2048_r48000", "voice_multi_b2048_r48000")
BLOCK_SIZES = {"organ_archive_b512_r48000": 512, "organ_archive_b2048_r48000": 2048, "voice_multi_b2048_r48000": 2048}

SAMPLE_RATE = 48_000
N_SIGNAL = 126_976  # train.py --n_signal default: 62 blocks of 2048 (248 of 512), cropped from each preprocessed chunk
CHUNK_SIGNAL = 2 * 131_072  # preprocess.py stores chunks of n_signal * 4 bytes of s16le: 2 x --num_signal (131,072) samples
PHASE_1_STEPS = 100  # configs/transfer.gin
ALLPASS_P = 0.8
GEN_LR, DIS_LR, BETAS = 1e-3, 1e-4, (0.5, 0.9)
MAX_SOURCE_SECONDS = 600.0


@dataclass(slots=True)
class RAVEConfig:
    audio_column: str = "audio_path"
    n_signal: int = N_SIGNAL
    phase_1_steps: int = PHASE_1_STEPS
    allpass_p: float = ALLPASS_P
    discriminator_learning_rate: float = DIS_LR

    # --- generation (timbre transfer) ---
    source_path: Path | None = None
    temperature: float = 0.0  # 0: the latent mean; 1: a sample from the posterior, as `RAVE.forward` draws it

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "RAVEConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            n_signal=int(data.get("n_signal", N_SIGNAL)),
            phase_1_steps=int(data.get("phase_1_steps", PHASE_1_STEPS)),
            allpass_p=float(data.get("allpass_p", ALLPASS_P)),
            discriminator_learning_rate=float(data.get("discriminator_learning_rate", DIS_LR)),
            source_path=_coerce_path(data.get("source_path"), base_dir=base_dir),
            temperature=float(data.get("temperature", 0.0)),
        )


def validate_rave_config(config: Any) -> None:
    variant = config.trainer.model_variant
    if variant not in VARIANTS:
        raise ConfigError(f"Unsupported RAVE variant; expected one of {', '.join(VARIANTS)}")
    section = config.rave
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("RAVE training requires dataset.manifest_csv")
    block = BLOCK_SIZES[variant]
    if section.n_signal < 16 * block or section.n_signal % block:
        raise ConfigError(f"rave.n_signal must be a multiple of the model's block size ({block}) and at least {16 * block} samples")
    if section.phase_1_steps < 0:
        raise ConfigError("rave.phase_1_steps must be zero or positive")
    if not 0.0 <= section.allpass_p <= 1.0:
        raise ConfigError("rave.allpass_p is a probability in [0, 1]")
    if section.discriminator_learning_rate <= 0:
        raise ConfigError("rave.discriminator_learning_rate must be positive")
    if not 0.0 <= section.temperature <= 1.0:
        raise ConfigError("rave.temperature must be within [0, 1]")
    if config.trainer.precision not in ("fp32", "no"):
        raise ConfigError("RAVE trains in float32, as upstream does: set trainer.precision to fp32")
    if section.source_path is not None and not Path(section.source_path).is_file():
        raise ConfigError(f"rave.source_path does not exist: {section.source_path}")
