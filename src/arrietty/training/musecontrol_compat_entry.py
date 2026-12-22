from __future__ import annotations

import argparse
import collections
import collections.abc
from contextlib import contextmanager
import os
import runpy
import sys
from pathlib import Path

OFFICIAL_STABLE_AUDIO_OPEN = "stabilityai/stable-audio-open-1.0"


def resolve_stable_audio_source(source: str | Path) -> str | Path:
    if str(source) == "stabilityai/stable-audio-open-1.0":
        return os.environ.get("MUSECONTROL_BASE_MODEL", OFFICIAL_STABLE_AUDIO_OPEN)
    return source


def install_legacy_runtime_compat() -> None:
    """Expose APIs required by madmom 0.16 without changing the shared runtime."""
    for name in ("Mapping", "MutableMapping", "Sequence", "MutableSequence"):
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))

    import numpy as np

    aliases = {"bool": bool, "float": float, "int": int, "complex": complex}
    for name, value in aliases.items():
        if name not in np.__dict__:
            setattr(np, name, value)

    try:
        import torchaudio
        if not hasattr(torchaudio, "set_audio_backend"):
            torchaudio.set_audio_backend = lambda *_args, **_kwargs: None
        if not hasattr(torchaudio, "info"):
            from dataclasses import dataclass
            import soundfile as sf

            @dataclass
            class _AudioMetaData:
                sample_rate: int
                num_frames: int
                num_channels: int
                bits_per_sample: int = 16
                encoding: str = "PCM_S"

            def _sf_info(uri, *args, **kwargs):
                meta = sf.info(str(uri))
                return _AudioMetaData(
                    sample_rate=int(meta.samplerate),
                    num_frames=int(meta.frames),
                    num_channels=int(meta.channels),
                )

            torchaudio.info = _sf_info
    except ImportError:
        pass


def install_stable_audio_source_compat() -> None:
    """Allow an explicit MuseControlLite base-model override without changing its default."""
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline

    descriptor = DiffusionPipeline.__dict__["from_pretrained"]
    original = descriptor.__func__
    if getattr(original, "_musecontrol_source_compat", False):
        return

    def compatible(cls, source: str | Path, *args, **kwargs):
        resolved = resolve_stable_audio_source(source)
        try:
            return original(cls, resolved, *args, **kwargs)
        except Exception as exc:
            text = str(exc).lower()
            if (
                str(resolved) == OFFICIAL_STABLE_AUDIO_OPEN
                and any(tok in text for tok in ("401", "403", "gated", "unauthorized", "forbidden", "access to model"))
            ):
                fallback_kwargs = dict(kwargs)
                fallback_kwargs.setdefault("revision", "385bdecabe7f8a613a4e1d568362f0e00d1f692b")
                fallback_kwargs["token"] = False
                return original(cls, "AEmotionStudio/stable-audio-open-models", *args, **fallback_kwargs)
            raise

    compatible._musecontrol_source_compat = True
    DiffusionPipeline.from_pretrained = classmethod(compatible)


def install_llama_rotary_compat() -> None:
    from transformers import LlamaConfig
    from transformers.models.llama import modeling_llama

    original = modeling_llama.LlamaRotaryEmbedding
    if getattr(original, "_musecontrol_dim_compat", False):
        return

    class CompatibleLlamaRotaryEmbedding(original):
        _musecontrol_dim_compat = True

        def __init__(self, config=None, device=None, *, dim=None):
            if isinstance(config, int):
                dim, config = config, None
            if config is None:
                width = int(dim or 64)
                config = LlamaConfig(hidden_size=width, num_attention_heads=1, num_key_value_heads=1)
            try:
                super().__init__(config, device=device)
            except TypeError:
                super().__init__(config)

    modeling_llama.LlamaRotaryEmbedding = CompatibleLlamaRotaryEmbedding


def select_cuda_device_from_environment() -> None:
    device_index = os.environ.get("ARRIETTY_CUDA_DEVICE_INDEX")
    if device_index is None:
        return
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visibility is not None and (not visibility.strip() or visibility.strip() == "-1"):
        raise RuntimeError("MuseControlLite cannot run because CUDA_VISIBLE_DEVICES disables all GPUs")
    index = int(device_index)
    if index < 0:
        raise RuntimeError("MuseControlLite CUDA device index cannot be negative")
    import torch

    torch.cuda.set_device(index)


@contextmanager
def bounded_precompute_workers(script: Path):
    """Apply the configured worker limit inside the isolated vendor subprocess."""
    feature_scripts = {"extract_musical_attribute_conditions.py", "extract_musical_attribute_conditions_melody_stereo.py"}
    if script.name not in feature_scripts | {"stable_audio_VAE_encode.py"}:
        yield
        return
    try:
        workers = int(os.environ.get("ARRIETTY_MUSECONTROL_NUM_WORKERS", "0"))
    except ValueError as exc:
        raise RuntimeError("Invalid MuseControlLite worker count") from exc
    if workers < 0:
        raise RuntimeError("MuseControlLite worker count cannot be negative")
    source = script.read_text(encoding="utf-8")
    if script.name in feature_scripts:
        if source.count("num_processes = min(cpu_count(), 20)") != 1 or source.count("with Pool(num_processes) as pool:") != 1:
            raise RuntimeError("MuseControlLite feature extractor has an unexpected pool location")
        import multiprocessing

        original = multiprocessing.Pool

        class SerialPool:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

            def imap(self, function, values):
                return map(function, values)

        def bounded_pool(processes=None, *args, **kwargs):
            if workers == 0:
                return SerialPool()
            if processes is None or processes < 1:
                raise RuntimeError("MuseControlLite feature extractor requested an invalid pool size")
            return original(min(processes, workers), *args, **kwargs)

        multiprocessing.Pool = bounded_pool
        try:
            yield
        finally:
            multiprocessing.Pool = original
        return
    if source.count("num_workers=4,") != 1 or source.count("dataloader = DataLoader(") != 1:
        raise RuntimeError("MuseControlLite VAE encoder has an unexpected DataLoader location")
    import torch.utils.data

    original_loader = torch.utils.data.DataLoader

    def bounded_loader(*args, **kwargs):
        if kwargs.get("num_workers") != 4:
            raise RuntimeError("MuseControlLite VAE encoder requested an unexpected worker count")
        kwargs["num_workers"] = workers
        return original_loader(*args, **kwargs)

    torch.utils.data.DataLoader = bounded_loader
    try:
        yield
    finally:
        torch.utils.data.DataLoader = original_loader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("script", type=Path)
    args, remainder = parser.parse_known_args()
    install_legacy_runtime_compat()
    install_stable_audio_source_compat()
    install_llama_rotary_compat()
    select_cuda_device_from_environment()
    sys.argv = [str(args.script), *remainder]
    sys.path.insert(0, str(args.script.resolve().parent))
    with bounded_precompute_workers(args.script):
        runpy.run_path(str(args.script), run_name="__main__")


if __name__ == "__main__":
    main()
