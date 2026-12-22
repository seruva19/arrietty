"""Importing the vendored HQ-SVC and building what it reads.

The vendored tree requires these isolated import and runtime adaptations:

* `utils/models/` and `utils/nsf_hifigan/` have no `__init__.py`, and the names inside are generic (`models`, `ddsp`,
  `env`, `slicer`). The tree is registered under the private package name `hqsvc`; FACodec's `ns3_codec` under
  `hqsvc_ns3_codec`.
* `nsf_hifigan/models.py` imports `env` and `nsf_utils`, and `data_preprocessing.py` imports `ddsp.vocoder` and `slicer`,
  as top-level modules (upstream appends directories to `sys.path`). Those names are pointed at the vendored modules for
  the import only; `data_preprocessing.py`'s own `sys.path.append` is undone.
* Everything introduced is removed from `sys.modules` after import and put back only inside `activated()`: the
  diffusion sampler imports `dpm_solver_pytorch` lazily.
* The released state dict carries 17 tensors of two modules the released `Unit2ControlFacV5A` no longer builds
  (`unit2ctrl.ca`, `unit2ctrl.fusion`); upstream's `load_state_dict(strict=False)` drops them silently. Here they are
  dropped by name and anything else missing or unexpected is an error.

Features are upstream's `get_processed_file`, called as `gradio_app.py` calls it, with a pitch extractor that places
harvest's or CREPE's 10 ms track on the mel frames exactly as upstream's `F0_Extractor` places RMVPE's.
"""

from __future__ import annotations

import json
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.hq_svc import ENCODER_SAMPLE_RATE, F0_MAX, F0_MIN, HOP_SIZE, MODEL_ARGS, SAMPLE_RATE
from arrietty.assets.hq_svc import (
    DECODER_SAFETENSORS,
    ENCODER_SAFETENSORS,
    MODEL_SAFETENSORS,
    VOCODER_CONFIG,
    VOCODER_SAFETENSORS,
    variant_dir,
)

PACKAGE = "hqsvc"
CODEC_PACKAGE = "hqsvc_ns3_codec"
ALIASES = ("env", "nsf_utils", "ddsp", "ddsp.vocoder", "slicer")
# tensors of modules the released code no longer builds; upstream's strict=False discards them
UNUSED_PREFIXES = ("ddsp_model.unit2ctrl.ca.", "ddsp_model.unit2ctrl.fusion.")
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "utils" / "models" / "models_v2_beta.py").is_file():
        raise ConfigError("HQ-SVC source is missing; provision it with `arrietty vendors fetch --backend hq_svc --root ./vendor` and set trainer.vendor_repo")
    return Path(vendor)


def _package(name: str, path: Path) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def _tracked(name: str) -> bool:
    return name.split(".")[0] in {PACKAGE, CODEC_PACKAGE} or name in ALIASES


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib
    import importlib.util

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    utils = Path(key) / "utils"
    saved = {name: module for name, module in sys.modules.items() if _tracked(name)}
    for name in saved:
        del sys.modules[name]
    path_before = list(sys.path)
    try:
        _package(PACKAGE, utils)
        _package(f"{PACKAGE}.models", utils / "models")
        _package(f"{PACKAGE}.nsf_hifigan", utils / "nsf_hifigan")
        model_module = importlib.import_module(f"{PACKAGE}.models.models_v2_beta")
        importlib.import_module(f"{PACKAGE}.models.dpm_solver_pytorch")  # imported lazily by the sampler
        ddsp_vocoder = importlib.import_module(f"{PACKAGE}.models.ddsp.vocoder")
        sys.modules["env"] = importlib.import_module(f"{PACKAGE}.nsf_hifigan.env")
        sys.modules["nsf_utils"] = importlib.import_module(f"{PACKAGE}.nsf_hifigan.nsf_utils")
        hifigan = importlib.import_module(f"{PACKAGE}.nsf_hifigan.models")
        stft = importlib.import_module(f"{PACKAGE}.nsf_hifigan.nvSTFT")
        sys.modules["ddsp"] = sys.modules[f"{PACKAGE}.models.ddsp"]
        sys.modules["ddsp.vocoder"] = ddsp_vocoder
        sys.modules["slicer"] = importlib.import_module(f"{PACKAGE}.slicer")
        preprocessing = importlib.import_module(f"{PACKAGE}.data_preprocessing")
        codec_dir = utils / "Amphion" / "models" / "codec" / "ns3_codec"
        spec = importlib.util.spec_from_file_location(CODEC_PACKAGE, codec_dir / "__init__.py", submodule_search_locations=[str(codec_dir)])
        codec = importlib.util.module_from_spec(spec)
        sys.modules[CODEC_PACKAGE] = codec
        spec.loader.exec_module(codec)
        introduced = {name: module for name, module in sys.modules.items() if name.split(".")[0] in {PACKAGE, CODEC_PACKAGE}}
    finally:
        sys.path[:] = path_before
        for name in [name for name in sys.modules if _tracked(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    upstream = SimpleNamespace(
        path=key, modules=introduced, HQ_SVC=model_module.HQ_SVC, infonce_loss=model_module.infonce_loss,
        get_f0_loss=model_module.get_f0_loss, Volume_Extractor=ddsp_vocoder.Volume_Extractor, F0_Extractor=ddsp_vocoder.F0_Extractor,
        Generator=hifigan.Generator, AttrDict=hifigan.AttrDict, STFT=stft.STFT,
        get_processed_file=preprocessing.get_processed_file, FACodecEncoderV2=codec.FACodecEncoderV2,
        FACodecDecoderV2=codec.FACodecDecoderV2,
    )
    _LOADED[key] = upstream
    return upstream


@contextmanager
def activated(upstream: Any):
    saved = {name: module for name, module in sys.modules.items() if name.split(".")[0] in {PACKAGE, CODEC_PACKAGE}}
    for name in saved:
        del sys.modules[name]
    sys.modules.update(upstream.modules)
    try:
        yield upstream
    finally:
        for name in [name for name in sys.modules if name.split(".")[0] in {PACKAGE, CODEC_PACKAGE}]:
            del sys.modules[name]
        sys.modules.update(saved)


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / MODEL_SAFETENSORS).is_file():
        raise ConfigError(f"HQ-SVC checkpoints are missing under {root}")
    return root


class PitchExtractor:
    """Upstream's `F0_Extractor.extract` with harvest or CREPE in RMVPE's place: a 10 ms track, unvoiced frames bridged for
    the interpolation onto the hop grid, then zero again wherever the interpolated voicing is below one half."""

    def __init__(self, method: str, device: Any):
        if method not in ("harvest", "crepe"):
            raise ConfigError(f"Unknown HQ-SVC pitch extractor: {method}")
        self.method = method
        self.device = device

    def track(self, audio: Any) -> Any:
        import numpy as np

        if self.method == "harvest":
            import pyworld

            f0, _ = pyworld.harvest(audio.astype(np.float64), SAMPLE_RATE, f0_floor=F0_MIN, f0_ceil=F0_MAX, frame_period=10)
            return f0.astype(np.float32)
        import librosa
        import torch
        import torchcrepe

        wave16 = torch.from_numpy(librosa.resample(audio, orig_sr=SAMPLE_RATE, target_sr=ENCODER_SAMPLE_RATE)).float()[None].to(self.device)
        with torch.no_grad():
            pitch, periodicity = torchcrepe.predict(wave16, ENCODER_SAMPLE_RATE, 160, F0_MIN, F0_MAX, "full", batch_size=512,
                                                    device=self.device, return_periodicity=True)
        periodicity = torchcrepe.filter.median(periodicity, 3)
        pitch = torchcrepe.filter.mean(pitch, 3)
        pitch[periodicity < 0.21] = 0
        return pitch.squeeze(0).cpu().numpy().astype(np.float32)

    def extract(self, audio: Any, uv_interp: bool = False, device: Any = None, silence_front: float = 0) -> Any:
        import numpy as np

        n_frames = int(len(audio) // HOP_SIZE) + 1
        f0 = self.track(audio)
        uv = f0 == 0
        if len(f0[~uv]) > 0:
            f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
        origin_time = 0.01 * np.arange(len(f0))
        target_time = HOP_SIZE / SAMPLE_RATE * np.arange(n_frames)
        f0 = np.interp(target_time, origin_time, f0)
        uv = np.interp(target_time, origin_time, uv.astype(float)) > 0.5
        f0[uv] = 0
        if uv_interp:
            uv = f0 == 0
            if len(f0[~uv]) > 0:
                f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
            f0[f0 < F0_MIN] = F0_MIN
        return f0


class Vocoder:
    """Upstream's `utils/vocoder.py` `Vocoder` interface (extract / infer) around NSF-HiFiGAN loaded strictly from safetensors."""

    def __init__(self, upstream: Any, root: Path, device: Any):
        from safetensors.torch import load_file

        settings = json.loads((root / VOCODER_CONFIG).read_text(encoding="utf-8"))
        for name, expected in (("sampling_rate", SAMPLE_RATE), ("hop_size", HOP_SIZE), ("num_mels", 128)):
            if int(settings[name]) != expected:
                raise ConfigError(f"NSF-HiFiGAN {name} is {settings[name]}; HQ-SVC uses {expected}")
        self.h = upstream.AttrDict(settings)
        generator = upstream.Generator(self.h)
        generator.load_state_dict(load_file(str(root / VOCODER_SAFETENSORS)), strict=True)
        generator.remove_weight_norm()
        self.generator = generator.to(device).eval()
        self.stft = upstream.STFT(self.h.sampling_rate, self.h.num_mels, self.h.n_fft, self.h.win_size, self.h.hop_size,
                                  self.h.fmin, self.h.fmax)
        self.device = device

    def extract(self, audio: Any, sample_rate: int = 0, keyshift: float = 0) -> Any:
        """(batch, samples) at 44.1 kHz -> (batch, frames, 128) log-mel; differentiable, as the DDSP loss needs."""
        return self.stft.get_mel(audio, keyshift=keyshift).transpose(1, 2)

    def infer(self, mel: Any, f0: Any) -> Any:
        import torch

        with torch.no_grad():
            return self.generator(mel.transpose(1, 2), f0[:, : mel.size(1)])


class Codec:
    """`load_facodec` in `data_preprocessing.py`: the same constructor arguments, strict loads from safetensors, eval mode."""

    def __init__(self, upstream: Any, root: Path, device: Any):
        from safetensors.torch import load_file

        encoder = upstream.FACodecEncoderV2(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
        decoder = upstream.FACodecDecoderV2(
            in_channels=256, upsample_initial_channel=1024, ngf=32, up_ratios=[5, 5, 4, 2], vq_num_q_c=2, vq_num_q_p=1,
            vq_num_q_r=3, vq_dim=256, codebook_dim=8, codebook_size_prosody=10, codebook_size_content=10,
            codebook_size_residual=10, use_gr_x_timbre=True, use_gr_residual_f0=True, use_gr_residual_phone=True,
        )
        encoder.load_state_dict(load_file(str(root / ENCODER_SAFETENSORS)), strict=True)
        decoder.load_state_dict(load_file(str(root / DECODER_SAFETENSORS)), strict=True)
        self.encoder = encoder.to(device).eval()
        self.decoder = decoder.to(device).eval()


def model_args() -> Any:
    """`load_config(configs/hq_svc_infer.yaml)`: a DotDict, so every key the file does not set reads as None."""

    class DotDict(dict):
        def __getattr__(self, name):
            return self.get(name)

    return DotDict(MODEL_ARGS)


def split_state(state: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    used = {k: v for k, v in state.items() if not k.startswith(UNUSED_PREFIXES)}
    return used, sorted(set(state) - set(used))


def build_model(upstream: Any, root: Path | None, device: Any) -> Any:
    """HQ_SVC as `load_hq_svc` builds it; `root=None` leaves it untrained."""
    from safetensors.torch import load_file

    with activated(upstream):
        model = upstream.HQ_SVC(HOP_SIZE, model_args())
    if root is not None:
        state, _ = split_state(load_file(str(root / MODEL_SAFETENSORS)))
        result = model.load_state_dict(state, strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise ConfigError(f"HQ-SVC weights do not match the vendored model: missing {list(result.missing_keys)[:4]}, "
                              f"unexpected {list(result.unexpected_keys)[:4]}")
    return model.to(device)


def build_runtime(config: Any, device: Any, *, model: bool = True) -> SimpleNamespace:
    upstream = load_vendor(vendor_root(config))
    root = assets_root(config)
    return SimpleNamespace(
        upstream=upstream, root=root, device=device, vocoder=Vocoder(upstream, root, device), codec=Codec(upstream, root, device),
        f0=PitchExtractor(config.hq_svc.f0_extractor, device), volume=upstream.Volume_Extractor(HOP_SIZE),
        model=build_model(upstream, root, device) if model else None,
    )


def features(runtime: Any, path: Path) -> dict[str, Any] | None:
    """`get_processed_file` as `gradio_app.py` calls it: content, speaker, interpolated and raw pitch, volume and mel, on
    the mel's frames. None when the file has no voiced frame."""
    import torch

    with activated(runtime.upstream), torch.no_grad():
        data = runtime.upstream.get_processed_file(str(path), SAMPLE_RATE, ENCODER_SAMPLE_RATE, runtime.vocoder, runtime.volume,
                                                   runtime.f0, runtime.codec.encoder, runtime.codec.decoder, None, None,
                                                   device=runtime.device)
    if data is None:
        return None
    return {"content": data["vq_post"].float().cpu(), "spk": data["spk"].reshape(-1).float().cpu(), "f0": data["f0"].float(),
            "f0_origin": data["f0_origin"], "volume": data["vol"].float(), "mel": data["mel"].float().cpu()}


__all__ = ["Codec", "PitchExtractor", "UNUSED_PREFIXES", "Vocoder", "activated", "assets_root", "build_model", "build_runtime",
           "features", "load_vendor", "model_args", "split_state", "vendor_root"]
