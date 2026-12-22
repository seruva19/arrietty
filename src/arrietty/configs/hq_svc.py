"""Configuration for HQ-SVC: zero-shot singing voice conversion from a decoupled codec, refined by DDSP and diffusion.

FACodec (NaturalSpeech 3's codec, frozen) turns 16 kHz audio into 256-dimensional content features and a speaker
embedding. HQ-SVC's EVA module fuses them with pitch, loudness and phase, a combtooth DDSP synthesiser renders a first
44.1 kHz mel, a 20-layer WaveNet refines it by shallow diffusion over the last 100 steps, and OpenVPI's NSF-HiFiGAN
renders audio. The target voice is given by recordings of it: their FACodec speaker embeddings are averaged.

Implementation details are summarized in `docs/backends/hq_svc/README.md` and `THIRD_PARTY_NOTICES.md`:

* Upstream has published no training code. The objective is the model's own `forward(infer=False)`, which returns the
  paper's four terms (DDSP mel MSE, diffusion noise MSE, InfoNCE speaker loss, speaker-F0 L1), summed unweighted as the
  paper's Eq. 9 sums them.
* Pitch: upstream extracts RMVPE, whose weights carry no licence. Harvest (pyworld) and CREPE (torchcrepe) are offered,
  placed on the mel frames exactly as upstream places RMVPE's 10 ms track.
* The vocoder is byte-identical to OpenVPI's `nsf-hifigan-v1` release, CC BY-NC-SA 4.0: every run is non-commercial.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("hq-svc-250k",)
F0_EXTRACTORS = ("harvest", "crepe")
# `unipc` is dispatched by upstream's diffusion.py, but its `uni_pc.py` is not in the released utils/models tree
METHODS = ("dpm-solver", "pndm", "ddim")

SAMPLE_RATE = 44_100
ENCODER_SAMPLE_RATE = 16_000
HOP_SIZE = 512
# configs/hq_svc_infer.yaml
F0_MIN, F0_MAX = 60.0, 1200.0
K_STEP_MAX = 100
SPEEDUP = 10
MODEL_ARGS = {"use_tfm": True, "mode": ["film_mlp", "infonce", "pred_f0"]}
# the paper drops clips shorter than 2.1 s; DDSP-SVC, whose trainer HQ-SVC follows, crops 2 s windows from them
CLIP_SECONDS = 2.0
REFERENCE_LIMIT = 20  # gradio_app.py averages at most 20 target files


@dataclass(slots=True)
class HQSVCConfig:
    audio_column: str = "audio_path"
    speaker_column: str = "speaker"
    f0_extractor: str = "harvest"
    clip_seconds: float = CLIP_SECONDS
    speaker_loss: bool = True
    f0_loss: bool = True

    # --- generation ---
    source_path: Path | None = None
    reference_path: Path | None = None
    speaker: str = ""
    key_shift: float = 0.0
    auto_key: bool = False
    k_step: int = K_STEP_MAX
    speedup: int = SPEEDUP
    method: str = "dpm-solver"

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "HQSVCConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            speaker_column=str(data.get("speaker_column", "speaker") or "speaker"),
            f0_extractor=str(data.get("f0_extractor", "harvest")),
            clip_seconds=float(data.get("clip_seconds", CLIP_SECONDS)),
            speaker_loss=bool(data.get("speaker_loss", True)),
            f0_loss=bool(data.get("f0_loss", True)),
            source_path=_coerce_path(data.get("source_path"), base_dir=base_dir),
            reference_path=_coerce_path(data.get("reference_path"), base_dir=base_dir),
            speaker=str(data.get("speaker", "") or ""),
            key_shift=float(data.get("key_shift", 0.0)),
            auto_key=bool(data.get("auto_key", False)),
            k_step=int(data.get("k_step", K_STEP_MAX)),
            speedup=int(data.get("speedup", SPEEDUP)),
            method=str(data.get("method", "dpm-solver")),
        )


def validate_hq_svc_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported HQ-SVC variant; expected one of {', '.join(VARIANTS)}")
    section = config.hq_svc
    if section.f0_extractor not in F0_EXTRACTORS:
        raise ConfigError(f"hq_svc.f0_extractor must be one of {', '.join(F0_EXTRACTORS)}: RMVPE's weights carry no licence")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("HQ-SVC training requires dataset.manifest_csv")
    if not 1.0 <= section.clip_seconds <= 10.0:
        raise ConfigError("hq_svc.clip_seconds must be in [1, 10]; upstream trains on clips of at least 2.1 s")
    if not 1 <= section.k_step <= K_STEP_MAX:
        raise ConfigError(f"hq_svc.k_step must be in [1, {K_STEP_MAX}]: the diffusion model was trained on its last {K_STEP_MAX} steps")
    if section.method not in METHODS:
        raise ConfigError(f"hq_svc.method must be one of {', '.join(METHODS)}")
    if not 1 <= section.speedup <= section.k_step:
        raise ConfigError("hq_svc.speedup must be in [1, k_step]")
    if not -24 <= section.key_shift <= 24:
        raise ConfigError("hq_svc.key_shift is in semitones and must be within [-24, 24]")
    if section.source_path is not None and not Path(section.source_path).is_file():
        raise ConfigError(f"hq_svc.source_path does not exist: {section.source_path}")
    if section.reference_path is not None and not Path(section.reference_path).exists():
        raise ConfigError(f"hq_svc.reference_path does not exist: {section.reference_path}")
