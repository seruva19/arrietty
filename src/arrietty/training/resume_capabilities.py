"""Backend capability contract for ``trainer.resume_from``."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from arrietty.config_base import ConfigError


ResumeKind = Literal["full", "partial", "weights", "vendor"]


@dataclass(frozen=True, slots=True)
class ResumeCapability:
    kind: ResumeKind
    description: str


BACKEND_RESUME: dict[str, ResumeCapability] = {
    "acestep": ResumeCapability("vendor", "delegated to the ACE-Step trainer"),
    "acemusic_flash": ResumeCapability("partial", "Native resume loads language-model LoRA weights and, when trainer_state.pt is present, optimizer, scheduler, epoch, step, and CPU RNG state; CUDA RNG state is not restored."),
    "diffrhythm2": ResumeCapability("weights", "adapter weights and step metadata"),
    "heartlib": ResumeCapability("partial", "Native resume loads adapter weights and, when present, optimizer, scheduler, scaler, progress and torch CPU/one-CUDA RNG state. Adapter-only resumes may retain metadata step. Native does not guarantee full RNG restoration; explicit full is validated separately."),
    "minimax_music3": ResumeCapability("partial", "Partial resume: loads/saves the AR adapter (and depth adapter when enabled), optimizer, scheduler, epoch, and global step; RNG state is not saved, so the checkpoint does not provide full-state or RNG restoration."),
    "midi_ddsp": ResumeCapability("full", "all three models, optimizer slots, phase progress, and RNG state"),
    "muse": ResumeCapability("vendor", "delegated to the Transformers trainer"),
    "songbloom": ResumeCapability("partial", "Partial resume: loads/saves the adapter, optimizer, scheduler, epoch, and global step; RNG state is not saved, so the checkpoint does not provide full-state or RNG restoration."),
    "songgeneration": ResumeCapability("weights", "both adapters and progress metadata"),
    "stable_audio3": ResumeCapability("weights", "LoRA checkpoint passed to the vendor trainer"),
    "yue2": ResumeCapability("full", "adapter, optimizer, scheduler, epoch, step, and RNG state"),
}


def resume_capability(backend: str, *, training_components: str | None = None) -> ResumeCapability | None:
    capability = BACKEND_RESUME.get(backend)
    if backend == "minimax_music3" and training_components == "renderer":
        return None
    return capability


def validate_resume_mode(trainer: Any) -> None:
    """Validate the request without loading checkpoints or initializing a device."""
    mode = getattr(trainer, "resume_mode", "native")
    if type(mode) is not str or mode not in {"native", "weights", "full"}:
        raise ConfigError("trainer.resume_mode must be native, weights, or full")
    if mode == "native":
        return
    path = getattr(trainer, "resume_from", None)
    if path is None or (isinstance(path, str) and not path.strip()):
        raise ConfigError(f"trainer.resume_mode={mode} requires trainer.resume_from")
    if trainer.backend != "heartlib":
        raise ConfigError(
            f"trainer.resume_mode={mode!r} is an unsupported explicit resume mode for "
            f"backend {trainer.backend!r}; explicit weights/full currently require heartlib. "
            "Use resume_mode=native for that backend's native resume behavior."
        )


def validate_resume_support(config: Any) -> None:
    """Reject configured resume requests that the selected trainer would ignore."""
    validate_resume_mode(config.trainer)
    if config.trainer.resume_from is None:
        return
    components = (
        config.minimax_music3.training_components
        if config.trainer.backend == "minimax_music3" else None
    )
    if resume_capability(config.trainer.backend, training_components=components) is None:
        suffix = " renderer-only mode" if config.trainer.backend == "minimax_music3" else ""
        raise ConfigError(
            f"trainer.resume_from is not supported by the {config.trainer.backend}{suffix} trainer"
        )


def resume_hidden_fields(backend: str) -> list[str]:
    """Hide resume in templates for backends with no resume-capable mode."""
    return [] if backend in BACKEND_RESUME else ["resume_from"]
