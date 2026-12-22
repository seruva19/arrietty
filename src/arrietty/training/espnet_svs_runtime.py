"""Importing the vendored ESPnet files and running VISinger 2 as ESPnet's GAN SVS task runs it.

* The vendored tree is ESPnet 202511's own `espnet` and `espnet2` packages (97 files byte-identical to the
  `espnet==202511` wheel), with `gan_svs/vits/generator.py` and `vits.py` from commit `b08bffad2`, ESPnet's fix that lets
  inference take phone durations. They are imported once, removed from `sys.modules`, and put back only inside `activated()`, so an installed ESPnet (of
  any version) and this tree never see each other.
* The model is rebuilt as `GANSVSTask.build_model` builds it from the release's `config.yaml`: log-mel extractor, syllable
  score features, Dio pitch, global mean-variance normaliser, and `VITS` with the VISinger 2 generator and discriminator.
  The whole ESPnet state (1,322 tensors) loads strictly.
* Inference is `ESPnetGANSVSModel.inference` with `SingingGenerate`'s decoding settings; the losses are the model's own
  `forward` (generator turn, then discriminator turn).
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.assets.espnet_svs import CONFIG, MODEL_SAFETENSORS, SINGERS, STATS, variant_dir

PACKAGES = ("espnet", "espnet2")
EAGER = (
    "espnet2.gan_svs.espnet_model", "espnet2.gan_svs.vits", "espnet2.layers.global_mvn",
    "espnet2.svs.feats_extract.score_feats_extract", "espnet2.tts.feats_extract.dio", "espnet2.tts.feats_extract.log_mel_fbank",
)
# SingingGenerate's defaults, which the release was decoded with
DECODE = {"use_teacher_forcing": False}
# Terms of the generator's loss that read the score (the rest reconstruct the recording through the posterior)
SCORE_TERMS = ("generator_kl_loss", "generator_pitch_loss", "generator_phn_dur_loss", "generator_score_dur_loss", "generator_mel_am_loss")
RECONSTRUCTION_TERMS = SCORE_TERMS + ("generator_mel_loss", "generator_mel_ddsp_loss")
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "espnet2" / "gan_svs" / "vits" / "vits.py").is_file():
        raise ConfigError("ESPnet SVS's vendored source is missing: vendor/ESPnetSVS")
    return Path(vendor)


def _ours(name: str) -> bool:
    return name.split(".")[0] in PACKAGES


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    saved = {name: module for name, module in sys.modules.items() if _ours(name)}
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, key)
    try:
        loaded = {name: importlib.import_module(name) for name in EAGER}
        introduced = {name: module for name, module in sys.modules.items() if _ours(name)}
    finally:
        sys.path.remove(key)
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    upstream = SimpleNamespace(
        path=key, modules=introduced,
        ESPnetGANSVSModel=loaded["espnet2.gan_svs.espnet_model"].ESPnetGANSVSModel, VITS=loaded["espnet2.gan_svs.vits"].VITS,
        GlobalMVN=loaded["espnet2.layers.global_mvn"].GlobalMVN,
        SyllableScoreFeats=loaded["espnet2.svs.feats_extract.score_feats_extract"].SyllableScoreFeats,
        Dio=loaded["espnet2.tts.feats_extract.dio"].Dio, LogMelFbank=loaded["espnet2.tts.feats_extract.log_mel_fbank"].LogMelFbank,
    )
    _LOADED[key] = upstream
    return upstream


@contextmanager
def activated(upstream: Any):
    saved = {name: module for name, module in sys.modules.items() if _ours(name)}
    for name in saved:
        del sys.modules[name]
    sys.modules.update(upstream.modules)
    sys.path.insert(0, upstream.path)
    try:
        yield upstream
    finally:
        sys.path.remove(upstream.path)
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / MODEL_SAFETENSORS).is_file():
        raise ConfigError(f"ESPnet SVS checkpoints are missing under {root}")
    return root


def singer_table(root: Path) -> dict[str, int]:
    rows = [line.split() for line in (Path(root) / SINGERS).read_text(encoding="utf-8").splitlines() if line.strip()]
    return {name: int(sid) for name, sid in rows if name != "<unk>"}


def build_model(upstream: Any, root: Path) -> tuple[Any, dict[str, Any]]:
    """`GANSVSTask.build_model` for this release's configuration."""
    import yaml

    cfg = yaml.safe_load((Path(root) / CONFIG).read_text(encoding="utf-8"))
    with activated(upstream):
        feats_extract = upstream.LogMelFbank(**cfg["feats_extract_conf"])
        pitch_conf = dict(cfg["pitch_extract_conf"])
        pitch_conf.setdefault("reduction_factor", cfg["svs_conf"].get("reduction_factor", 1))
        model = upstream.ESPnetGANSVSModel(
            postfrontend=None, text_extract=None, feats_extract=feats_extract,
            score_feats_extract=upstream.SyllableScoreFeats(**cfg["score_feats_extract_conf"]), label_extract=None,
            pitch_extract=upstream.Dio(**pitch_conf), ying_extract=None, duration_extract=None, energy_extract=None,
            normalize=upstream.GlobalMVN(stats_file=str(Path(root) / STATS)), pitch_normalize=None, energy_normalize=None,
            svs=upstream.VITS(idim=len(cfg["token_list"]), odim=feats_extract.output_size(), **cfg["svs_conf"]))
    return model, cfg


def build_runtime(config: Any, device: Any) -> SimpleNamespace:
    from safetensors.torch import load_file

    upstream = load_vendor(vendor_root(config))
    root = assets_root(config)
    model, cfg = build_model(upstream, root)
    model.load_state_dict(load_file(str(root / MODEL_SAFETENSORS)), strict=True)
    return SimpleNamespace(upstream=upstream, model=model.to(device), cfg=cfg, token_list=list(cfg["token_list"]),
                           singers=singer_table(root), device=device, root=root)


def model_losses(runtime: Any, batch: dict[str, Any], forward_generator: bool) -> dict[str, Any]:
    """`ESPnetGANSVSModel.forward`; it trims `duration_phn` in place, so it is given a copy."""
    inputs = dict(batch, duration_phn=batch["duration_phn"].clone())
    with activated(runtime.upstream):
        return runtime.model(**inputs, forward_generator=forward_generator)


def sing(runtime: Any, arrays: dict[str, Any], sid: int, noise_scale: float, noise_scale_dur: float) -> Any:
    """`SingingGenerate.__call__` for a GAN SVS model: `ESPnetGANSVSModel.inference` on one score."""
    import numpy as np
    import torch

    batch = {key: torch.as_tensor(np.asarray(value)).to(runtime.device) for key, value in arrays.items() if value is not None}
    batch["text"] = batch["label"]
    with torch.no_grad(), activated(runtime.upstream):
        out = runtime.model.inference(**batch, sids=torch.tensor([sid], device=runtime.device), noise_scale=noise_scale,
                                      noise_scale_dur=noise_scale_dur, **DECODE)
    return out["wav"].float().cpu().numpy()
