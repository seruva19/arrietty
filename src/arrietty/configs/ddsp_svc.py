"""Configuration for DDSP-SVC: singing voice conversion by a DDSP synthesiser refined by shallow diffusion.

The published pre-trained model is release 5.0's "DDSP cascade diffusion" checkpoint: ContentVec units, pitch and
loudness drive a combtooth subtractive synthesiser whose mel a 6-layer Conformer diffusion model refines over its last
`k_step` steps, and OpenVPI's NSF-HiFiGAN turns the mel into 44.1 kHz audio. This checkpoint requires the
vendored release-5.0 implementation.

Implementation details (see vendor/DDSPSVC/UPSTREAM_NOTICE.md):

* The encoder uses ContentVec's layer-12 features through the MIT Transformers port, converted from the legacy
  fairseq checkpoint.
* Pitch: upstream defaults to RMVPE, whose weights carry no licence. Harvest (pyworld) and CREPE (torchcrepe) are
  offered instead; both are extractors upstream supports with the same config.
* The vocoder's weights are CC BY-NC-SA 4.0, so every DDSP-SVC run is non-commercial.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("ddsp-svc-5.0",)
F0_EXTRACTORS = ("harvest", "crepe")

SAMPLE_RATE = 44_100
BLOCK_SIZE = 512
ENCODER_SAMPLE_RATE = 16_000
ENCODER_HOP = 320
UNIT_CHANNELS = 768
F0_MIN, F0_MAX = 65.0, 800.0
K_STEP_MAX = 100

# configs/diffusion-fast.yaml at the release-5.0 tag: the published checkpoint's keys are this cascade, not DiffusionNew
MODEL_CONFIG = {
    "type": "DiffusionFast", "win_length": 2048, "n_layers": 6, "n_chans": 512, "k_step_max": K_STEP_MAX,
    "use_pitch_aug": True, "n_spk": 1,
}


@dataclass(slots=True)
class DDSPSVCConfig:
    audio_column: str = "audio_path"
    f0_extractor: str = "harvest"
    clip_seconds: float = 2.0

    # --- generation ---
    source_path: Path | None = None
    key_shift: float = 0.0
    k_step: int = K_STEP_MAX
    speedup: int = 10
    method: str = "dpm-solver"

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "DDSPSVCConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            f0_extractor=str(data.get("f0_extractor", "harvest")),
            clip_seconds=float(data.get("clip_seconds", 2.0)),
            source_path=_coerce_path(data.get("source_path"), base_dir=base_dir),
            key_shift=float(data.get("key_shift", 0.0)),
            k_step=int(data.get("k_step", K_STEP_MAX)),
            speedup=int(data.get("speedup", 10)),
            method=str(data.get("method", "dpm-solver")),
        )


def validate_ddsp_svc_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported DDSP-SVC variant; expected one of {', '.join(VARIANTS)}")
    section = config.ddsp_svc
    if section.f0_extractor not in F0_EXTRACTORS:
        raise ConfigError(f"ddsp_svc.f0_extractor must be one of {', '.join(F0_EXTRACTORS)}: RMVPE's weights carry no licence")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("DDSP-SVC training requires dataset.manifest_csv")
    if not 1.0 <= section.clip_seconds <= 10.0:
        raise ConfigError("ddsp_svc.clip_seconds must be in [1, 10]; upstream trains on 2 s windows")
    if not 0 <= section.k_step <= K_STEP_MAX:
        raise ConfigError(f"ddsp_svc.k_step must be in [0, {K_STEP_MAX}]: the diffusion model was trained on its last {K_STEP_MAX} steps")
    if section.speedup < 1 or section.method not in ("dpm-solver", "ddim", "pndm", "unipc"):
        raise ConfigError("ddsp_svc.speedup must be >= 1 and method one of dpm-solver, ddim, pndm, unipc")
    if (section.k_step > 0 and section.speedup > 1 and section.method == "dpm-solver"
            and section.k_step // section.speedup < 2):
        raise ConfigError(
            "ddsp_svc dpm-solver requires k_step // speedup >= 2: "
            "the released sampler uses a second-order multistep solver"
        )
    if section.source_path is not None and not Path(section.source_path).is_file():
        raise ConfigError(f"ddsp_svc.source_path does not exist: {section.source_path}")
