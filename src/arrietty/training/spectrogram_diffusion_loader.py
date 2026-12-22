"""Compatibility loader for Spectrogram Diffusion on the pinned diffusers release.

`SpectrogramDiffusionPipeline` is a deprecated code path in diffusers - unmaintained
since 0.33.1. The pinned 0.38.0 release requires these compatibility constraints:

1. `from_pretrained` cannot be used at all. The repository's `model_index.json` names
   `continuous_encoder/spectrogram_diffusion.py`, a module that moved when the pipeline
   was deprecated, and diffusers raises rather than resolving it. The components are
   therefore loaded individually and the pipeline assembled by hand.
2. `OnnxRuntimeModel.from_pretrained` ignores its `subfolder` argument and looks for
   `model.onnx` at the repository root, so the vocoder 404s. It is fetched by explicit
   path instead and loaded from the directory it lands in.
3. That same method does `kwargs.pop("provider_options")` with no default, so omitting
   the argument raises `KeyError` rather than using a default.
4. The ONNX session uses `CPUExecutionProvider` for vocoding.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.config import ConfigError

SUBFOLDERS = ("notes_encoder", "continuous_encoder", "decoder", "scheduler")


def load_components(base: Path) -> dict[str, Any]:
    """Load the three neural stacks, the scheduler and the vocoder from a local dir."""
    from diffusers import DDPMScheduler
    from diffusers.pipelines.deprecated.spectrogram_diffusion import (
        SpectrogramContEncoder,
        SpectrogramNotesEncoder,
        T5FilmDecoder,
    )
    try:
        from diffusers.pipelines.deprecated.spectrogram_diffusion.pipeline_spectrogram_diffusion import (
            OnnxRuntimeModel,
        )
    except ImportError:
        try:
            from diffusers.pipelines.onnx_utils import OnnxRuntimeModel
        except ImportError:
            import onnxruntime as ort

            class OnnxRuntimeModel:  # type: ignore[no-redef]
                """Minimal drop-in for removed diffusers OnnxRuntimeModel."""

                def __init__(self, session: Any) -> None:
                    self.model = session

                @classmethod
                def from_pretrained(cls, model_dir: str, **_kwargs: Any) -> "OnnxRuntimeModel":
                    onnx_files = sorted(Path(model_dir).glob("*.onnx"))
                    if not onnx_files:
                        raise FileNotFoundError(f"No ONNX model found in {model_dir}")
                    return cls(ort.InferenceSession(str(onnx_files[0]), providers=["CPUExecutionProvider"]))

                def __call__(self, **kwargs: Any) -> Any:
                    inputs = {inp.name: kwargs[inp.name] for inp in self.model.get_inputs() if inp.name in kwargs}
                    return self.model.run(None, inputs)

    for subfolder in SUBFOLDERS:
        if not (base / subfolder).is_dir():
            raise ConfigError(f"Spectrogram Diffusion checkpoint is incomplete: {base / subfolder}")
    vocoder = base / "melgan" / "model.onnx"
    if not vocoder.is_file():
        raise ConfigError(f"Spectrogram Diffusion vocoder is missing: {vocoder}")

    def _ensure_extended_attention_mask(module: Any) -> Any:
        if hasattr(module, "get_extended_attention_mask"):
            return module
        import types
        import torch

        def _get_extended_attention_mask(
            self: Any,
            attention_mask: torch.Tensor,
            input_shape: tuple[int, ...],
            device: Any = None,
            dtype: Any = None,
        ) -> torch.Tensor:
            if dtype is None:
                try:
                    dtype = next(self.parameters()).dtype
                except StopIteration:
                    dtype = torch.float32
            if attention_mask.dim() == 3:
                extended = attention_mask[:, None, :, :]
            elif attention_mask.dim() == 2:
                extended = attention_mask[:, None, None, :]
            else:
                raise ValueError(f"Unsupported attention_mask shape: {tuple(attention_mask.shape)}")
            extended = extended.to(dtype=dtype)
            if device is not None:
                extended = extended.to(device=device)
            return (1.0 - extended) * torch.finfo(dtype).min

        module.get_extended_attention_mask = types.MethodType(_get_extended_attention_mask, module)
        return module

    return {
        "notes_encoder": _ensure_extended_attention_mask(
            SpectrogramNotesEncoder.from_pretrained(str(base), subfolder="notes_encoder")
        ),
        "continuous_encoder": _ensure_extended_attention_mask(
            SpectrogramContEncoder.from_pretrained(str(base), subfolder="continuous_encoder")
        ),
        "decoder": _ensure_extended_attention_mask(
            T5FilmDecoder.from_pretrained(str(base), subfolder="decoder")
        ),
        "scheduler": DDPMScheduler.from_pretrained(str(base), subfolder="scheduler"),
        # The pinned loader requires the containing directory and an explicit
        # `provider_options` value.
        "melgan": OnnxRuntimeModel.from_pretrained(str(vocoder.parent), provider_options=None),
    }


def build_pipeline(components: dict[str, Any]):
    """Assemble the pipeline the constructor way, since `from_pretrained` cannot."""
    from diffusers.pipelines.deprecated.spectrogram_diffusion import SpectrogramDiffusionPipeline

    return SpectrogramDiffusionPipeline(
        notes_encoder=components["notes_encoder"],
        continuous_encoder=components["continuous_encoder"],
        decoder=components["decoder"],
        scheduler=components["scheduler"],
        melgan=components["melgan"],
    )


def midi_tokens(path: Path) -> list[list[int]]:
    """Segment a MIDI file into the token sequences the notes encoder reads."""
    from diffusers import MidiProcessor

    if not path.is_file():
        raise ConfigError(f"Spectrogram Diffusion MIDI file is missing: {path}")
    tokens = MidiProcessor()(str(path))
    if not tokens:
        raise ConfigError(f"Spectrogram Diffusion MIDI file produced no segments: {path}")
    return tokens
