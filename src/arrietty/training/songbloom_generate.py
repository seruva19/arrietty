from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import torch
import torchaudio

from arrietty.training import music_ar
from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.assets.songbloom_pos import with_songbloom_pos

if TYPE_CHECKING:
    from arrietty.training.songbloom_support import SongBloomBootstrap
    from arrietty.vendors.songbloom.models.songbloom.songbloom_pl import SongBloom_Sampler


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]

# SongBloom encodes at 25 latent frames per second (see SongBloom_Sampler.__init__,
# line 80 of songbloom_pl.py: max_frames=self.max_duration * 25).
_SONGBLOOM_FRAME_RATE: float = 25.0


def _sync_lora_from_adapter(config: RunConfig, adapter_path: Path) -> None:
    """Sync config.lora from the trained adapter's adapter_config.json.

    The PEFT shell uses config.lora and must match the saved adapter's rank and targets.
    """
    cfg_file = adapter_path / "adapter_config.json"
    if not cfg_file.is_file():
        return
    data = json.loads(cfg_file.read_text(encoding="utf-8"))
    if data.get("r") is not None:
        config.lora.rank = int(data["r"])
    if data.get("lora_alpha") is not None:
        config.lora.alpha = int(data["lora_alpha"])
    if data.get("lora_dropout") is not None:
        config.lora.dropout = float(data["lora_dropout"])
    if data.get("target_modules"):
        config.lora.target_modules = list(data["target_modules"])
    if data.get("bias"):
        config.lora.bias = str(data["bias"])


def _build_sampler(bootstrap: SongBloomBootstrap, adapter_path: Path | None, device: torch.device, dtype: torch.dtype) -> SongBloom_Sampler:
    """Wrap the trained model into a SongBloom_Sampler.

    Load the adapter into the bootstrapped PEFT model and pass its submodules
    to the sampler constructor.
    """
    from peft import load_peft_weights, set_peft_model_state_dict

    from arrietty.vendors.songbloom.models.songbloom.songbloom_pl import SongBloom_Sampler

    model = bootstrap.model.eval()
    model = model.to(device)
    model.vae = model.vae.to(device)

    # Load the trained PEFT adapter into the wrapped diffusion model.
    if adapter_path is not None and not music_ar.native_file(adapter_path):
        adapter_weights = load_peft_weights(str(adapter_path), device=str(device))
        set_peft_model_state_dict(model.model, adapter_weights)

    # Cast the diffusion sub-module to the requested dtype; VAE stays float32
    # because it has batchnorm-style layers that can be numerically sensitive.
    diffusion = model.model.to(dtype=dtype)

    cfg = bootstrap.cfg
    # prompt_duration comes from cfg.sr * cfg.train_dataset.prompt_len (mirrors
    # build_from_trainer lines 104-105 in songbloom_pl.py) but is optional.
    prompt_duration: float | None = None
    if "sr" in cfg and "train_dataset" in cfg and "prompt_len" in cfg.train_dataset:
        prompt_duration = float(cfg.sr) * float(cfg.train_dataset.prompt_len)

    sampler = SongBloom_Sampler(
        compression_model=model.vae,
        diffusion=diffusion,
        lyric_processor_key=bootstrap.lyric_processor_key,
        max_duration=float(cfg.max_dur),
        prompt_duration=int(prompt_duration) if prompt_duration is not None else None,
    )
    return sampler


def _load_style_prompt(reference_audio: Path | None, style_prompt: str, target_sample_rate: int, device: torch.device) -> torch.Tensor:
    """Return a [C, T] waveform tensor from a file path, or a short silence.

    SongBloom_Sampler.generate asserts prompt_wav.ndim == 2 (line 131 of
    songbloom_pl.py). Explicit eval.reference_audio always takes precedence and
    must exist. For legacy compatibility on SongBloom only, a style_prompt that
    points to an existing audio file is still accepted as prompt audio. Plain
    text keeps the historic unconditioned-silence fallback.
    """
    if reference_audio is not None:
        if not reference_audio.is_file():
            raise ConfigError(f"SongBloom reference audio does not exist: {reference_audio}")
        waveform, sr = torchaudio.load(str(reference_audio))
        if sr != target_sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, target_sample_rate)
        return waveform.to(device)
    candidate = Path(style_prompt) if style_prompt else None
    if candidate is not None and candidate.is_file():
        waveform, sr = torchaudio.load(str(candidate))
        if sr != target_sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, target_sample_rate)
        return waveform.to(device)
    # Fallback: 1 second of silence, shape [1, sample_rate]
    return torch.zeros(1, target_sample_rate, device=device)


def generate_songbloom(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    adapter_path = config.eval.adapter_path
    if adapter_path is not None and not Path(adapter_path).is_dir():
        raise ConfigError(f"eval.adapter_path must be a PEFT adapter directory: {adapter_path}")

    return _generate_songbloom_with_pos(config, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics)


@with_songbloom_pos
def _generate_songbloom_with_pos(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn,
) -> None:
    """Run inference with an optional SongBloom LoRA adapter.

    The sampler uses the bootstrapped PEFT model and the selected adapter.
    An existing style-prompt audio file is resampled to the model sample rate;
    otherwise one second of silence produces style-unconditioned output.
    """
    from arrietty.training.songbloom_support import bootstrap_songbloom_model, precision_dtype

    adapter_path = config.eval.adapter_path
    log_event(
        "info",
        "generate",
        "Starting SongBloom generation.",
        {
            "adapter_path": str(adapter_path) if adapter_path else None,
            "lyrics": config.eval.lyrics,
            "duration_seconds": config.eval.duration_seconds,
            "steps": config.eval.steps,
            "cfg_strength": config.eval.cfg_strength,
            "seed": config.eval.seed,
        },
    )

    device = torch.device(config.trainer.device)
    dtype = precision_dtype(config.trainer.precision) or torch.float32

    # Match the PEFT shell to the selected adapter before bootstrapping the model.
    if adapter_path is not None and not music_ar.native_file(adapter_path):
        _sync_lora_from_adapter(config, Path(adapter_path))
    bootstrap = bootstrap_songbloom_model(config)

    sampler = _build_sampler(bootstrap, adapter_path, device, dtype)

    # Set generation parameters from eval config.
    # max_frames drives output length: SongBloom uses 25 latent frames/sec
    # (established by the default set_generation_params call in __init__ line 80).
    max_frames = int(config.eval.duration_seconds * _SONGBLOOM_FRAME_RATE)
    sampler.set_generation_params(
        cfg_coef=float(config.eval.cfg_strength),
        steps=int(config.eval.steps),
        max_frames=max(max_frames, 1),
    )

    torch.manual_seed(config.eval.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(config.eval.seed)

    sample_rate: int = sampler.sample_rate  # from compression_model.sample_rate
    prompt_wav = _load_style_prompt(config.eval.reference_audio, config.eval.style_prompt, sample_rate, device)

    with optimize_loaded_model(sampler.diffusion, config, device=device, log_event=log_event, mode="generate"), music_ar.stack(sampler.diffusion, config), torch.no_grad():
        audio = sampler.generate(config.eval.lyrics, prompt_wav)

    # audio is [B, C, T] or [C, T] from compression_model.decode; squeeze batch dim.
    if audio.ndim == 3:
        audio = audio.squeeze(0)
    audio = audio.cpu()

    out_subdir = str(config.eval.audio_output) if config.eval.audio_output is not None else "eval"
    out_dir = run_dir / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "generated.wav"
    torchaudio.save(str(out_path), audio, sample_rate, encoding="PCM_S", bits_per_sample=16)

    log_event(
        "info",
        "generate",
        "SongBloom generation complete.",
        {
            "output_path": str(out_path),
            "sample_rate": sample_rate,
            "duration_seconds": config.eval.duration_seconds,
        },
    )
    update_metrics(1, 1, {"generated": 1, "output_path": str(out_path)})
