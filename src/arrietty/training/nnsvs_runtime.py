"""Importing the vendored NNSVS and assembling its synthesiser from the provisioned files.

The vendored tree is the `nnsvs` package itself (MIT), unmodified. It is imported with its root on `sys.path` only while
importing. `nnsvs.data.data_source` imports `parallel_wavegan` at module scope for its mel front-end; WORLD features never
call it, so a stand-in module that raises on use is present only during that import and removed afterwards.

Synthesis is upstream's `SPSVS.svs`. `SPSVS.__init__` reads a packed voicebank directory (pickled checkpoints and
per-array `.npy` scalers); here the same attributes are set from the safetensors files instead and the upstream methods
run unchanged. The synthesis settings are the recipe defaults in `config_nnsvs.SYNTHESIS`.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.nnsvs import SYNTHESIS
from arrietty.assets.nnsvs import MODELS, QUESTION_FILE, SCALERS_SAFETENSORS, variant_dir

_LOADED: dict[str, SimpleNamespace] = {}
_STAND_INS = ("parallel_wavegan", "parallel_wavegan.bin", "parallel_wavegan.bin.preprocess")


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "nnsvs" / "svs.py").is_file():
        raise ConfigError("NNSVS's vendored source is missing: vendor/NNSVS with the nnsvs package")
    return Path(vendor)


def _mel_unavailable(*_args: Any, **_kwargs: Any) -> None:
    raise RuntimeError("parallel_wavegan's mel front-end is not vendored; NNSVS here uses WORLD features")


def load_vendor(vendor: Path) -> SimpleNamespace:
    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    import importlib

    installed = [name for name in _STAND_INS if name in sys.modules]
    if not installed:
        for name in _STAND_INS:
            sys.modules[name] = types.ModuleType(name)
        sys.modules["parallel_wavegan.bin.preprocess"].logmelfilterbank = _mel_unavailable
    sys.path.insert(0, key)
    try:
        svs = importlib.import_module("nnsvs.svs")
        source = importlib.import_module("nnsvs.data.data_source")
        util = importlib.import_module("nnsvs.util")
        hts_io = importlib.import_module("nnsvs.io.hts")
        logger = importlib.import_module("nnsvs.logger")
    finally:
        sys.path.remove(key)
        if not installed:
            for name in _STAND_INS:
                sys.modules.pop(name, None)
    _LOADED[key] = SimpleNamespace(
        SPSVS=svs.SPSVS, MusicalLinguisticSource=source.MusicalLinguisticSource, WORLDAcousticSource=source.WORLDAcousticSource,
        MinMaxScaler=util.MinMaxScaler, StandardScaler=util.StandardScaler, extract_static_scaler=util.extract_static_scaler,
        get_pitch_index=hts_io.get_pitch_index, get_pitch_indices=hts_io.get_pitch_indices, getLogger=logger.getLogger,
    )
    return _LOADED[key]


def checkpoint_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / "acoustic_model.safetensors").is_file():
        raise ConfigError(f"NNSVS checkpoints are missing under {root}; run download-checkpoints")
    return root


def model_config(root: Path, kind: str) -> Any:
    from omegaconf import OmegaConf

    return OmegaConf.load(str(root / f"{kind}_model.yaml"))


def build_model(root: Path, kind: str, state: dict | None = None) -> Any:
    """`hydra.utils.instantiate(netG)` from the release's model.yaml, loaded strictly."""
    from hydra.utils import instantiate
    from safetensors.torch import load_file

    model = instantiate(model_config(root, kind).netG)
    model.load_state_dict(state if state is not None else load_file(str(root / f"{kind}_model.safetensors")), strict=True)
    return model


def scalers(upstream: Any, root: Path) -> dict[str, Any]:
    from safetensors import safe_open

    with safe_open(str(root / SCALERS_SAFETENSORS), framework="np") as handle:
        kinds = json.loads(handle.metadata()["kinds"])
        arrays = {key: handle.get_tensor(key) for key in handle.keys()}
    out = {}
    for name, kind in kinds.items():
        a = {key.split(".", 1)[1]: value for key, value in arrays.items() if key.startswith(f"{name}.")}
        if kind == "MinMaxScaler":
            out[name] = upstream.MinMaxScaler(a["min_"], a["scale_"], a["data_min_"], a["data_max_"], tuple(float(v) for v in a["feature_range"]))
        else:
            out[name] = upstream.StandardScaler(a["mean_"], a["var_"], a["scale_"])
    return out


def question_set(root: Path) -> tuple[dict, dict]:
    from nnmnkwii.io import hts

    # Training features use append_hat_for_LL=False; jp_etk_002.hed produces the
    # same feature definitions under either setting.
    return hts.load_question_set(str(root / QUESTION_FILE), append_hat_for_LL=False)


def build_engine(upstream: Any, root: Path, device: Any, acoustic_state: dict | None = None) -> Any:
    """An `SPSVS` with the release's time-lag and duration models and the given (or released) acoustic model."""
    from omegaconf import OmegaConf

    engine = upstream.SPSVS.__new__(upstream.SPSVS)
    engine.device = device
    engine.logger = upstream.getLogger(verbose=0)
    engine.config = OmegaConf.create(SYNTHESIS)
    engine.feature_type, engine.sample_rate = SYNTHESIS["feature_type"], SYNTHESIS["sample_rate"]
    engine.binary_dict, engine.numeric_dict = question_set(root)
    engine.pitch_idx = upstream.get_pitch_index(engine.binary_dict, engine.numeric_dict)
    engine.pitch_indices = upstream.get_pitch_indices(engine.binary_dict, engine.numeric_dict)
    scale = scalers(upstream, root)
    for kind in MODELS:
        model = build_model(root, kind, acoustic_state if kind == "acoustic" else None).to(device).eval()
        setattr(engine, f"{kind}_model", model)
        setattr(engine, f"{kind}_config", model_config(root, kind))
        setattr(engine, f"{kind}_in_scaler", scale[f"in_{kind}"])
        setattr(engine, f"{kind}_out_scaler", scale[f"out_{kind}"])
    engine.acoustic_out_static_scaler = upstream.extract_static_scaler(engine.acoustic_out_scaler, engine.acoustic_config)
    engine.postfilter_model = engine.postfilter_config = engine.postfilter_out_scaler = None
    engine.vocoder = engine.vocoder_config = engine.vocoder_in_scaler = None
    return engine


def score_labels(path: Path, key_shift: int, work_dir: Path) -> Any:
    """HTS full-context labels of a score: MusicXML through Sinsy (after an optional transposition), or a `.lab` as is."""
    from nnmnkwii.io import hts

    from arrietty.training.nnsvs_data import transpose_musicxml

    path = Path(path)
    if path.suffix.lower() == ".lab":
        return hts.load(str(path))
    import pysinsy

    text = path.read_text(encoding="utf-8")
    if key_shift:
        work_dir.mkdir(parents=True, exist_ok=True)
        moved = work_dir / f"{path.stem}_key{key_shift:+d}.musicxml"
        moved.write_text(transpose_musicxml(text, key_shift), encoding="utf-8")
        path = moved
    lines = pysinsy.extract_fullcontext(str(path))
    if not lines:
        raise ConfigError(f"Sinsy produced no labels from {path.name}: it needs Japanese kana lyrics on every sung note")
    return hts.load(lines=lines)


def synthesize(engine: Any, labels: Any, vuv_threshold: float) -> tuple[Any, int]:
    """`SPSVS.svs` with the WORLD vocoder and the recipe's `world_gv` settings: (int16 waveform, 48000)."""
    import torch

    with torch.no_grad():
        return engine.svs(labels, vocoder_type="world", post_filter_type="gv", trajectory_smoothing=True,
                          trajectory_smoothing_cutoff=50, trajectory_smoothing_cutoff_f0=20, vuv_threshold=vuv_threshold)
