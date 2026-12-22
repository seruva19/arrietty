"""Importing the vendored Seed-VC and assembling its five components.

This module assembles components from the unmodified vendored source.

Upstream's `train.py` builds the components as methods on a trainer class, reading a
config and downloading as it goes. Arrietty needs them separable - the trainer and the
converter want different subsets, and provisioning is Arrietty's own - so they are
assembled here from local files instead, in the same order and with the same
constructor arguments.

`modules/` uses flat relative imports, so the tree root goes on `sys.path` and its
names are removed again on exit: `modules` is generic enough that leaving it behind
would shadow something later in the same process.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig

# The configuration Arrietty uses. See the vendor notice for why this one.
PRESET = "configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml"
VOCODER_CONFIG = "configs/hifigan.yml"
CONTENT_ENCODER = "facebook/wav2vec2-xls-r-300m"
CONTENT_LAYER = 12


def vendor_root(config: RunConfig) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "modules" / "commons.py").is_file():
        raise ConfigError(
            "Seed-VC requires trainer.vendor_repo to point at the vendored source "
            "(vendor/SeedVC)"
        )
    return vendor


_IN_ISOLATED_SEEDVC_WORKER = False


def enable_seedvc_worker_inprocess() -> None:
    """Called strictly by `arrietty.training.seedvc_worker` inside an isolated subprocess."""
    global _IN_ISOLATED_SEEDVC_WORKER
    _IN_ISOLATED_SEEDVC_WORKER = True


def _venv_prefix(python_path: Path) -> Path:
    parent = python_path.parent
    if parent.name.lower() in {"bin", "scripts"}:
        return parent.parent
    return parent


def _same_environment(candidate: Path) -> bool:
    cand_abs = Path(os.path.abspath(str(candidate)))
    host_abs = Path(os.path.abspath(sys.executable))
    if cand_abs == host_abs:
        return True
    return _venv_prefix(cand_abs) == Path(os.path.abspath(sys.prefix))


def _managed_seedvc_python() -> Path | None:
    """Return the validated managed `seedvc` backend environment Python if provisioned."""
    try:
        from arrietty.backend_environments import backend_environment

        env_info = backend_environment("seedvc")
    except Exception:
        return None
    if env_info is None or not env_info.valid or not env_info.python.is_file():
        return None
    return Path(os.path.abspath(str(env_info.python)))


def resolve_seedvc_python() -> list[str]:
    """Return an isolated Python interpreter command for running GPL-3.0 Seed-VC code."""
    managed_py = _managed_seedvc_python()
    explicit = os.environ.get("ARRIETTY_SEEDVC_PYTHON", "").strip()
    if explicit:
        # Preserve symlink path (do NOT .resolve()) so Linux venv interpreters keep their pyvenv.cfg prefix.
        path = Path(os.path.abspath(os.path.expanduser(explicit)))
        if not path.is_file():
            raise ConfigError(f"ARRIETTY_SEEDVC_PYTHON does not exist: {path}")
        if not path.name.lower().startswith("python"):
            raise ConfigError(
                f"ARRIETTY_SEEDVC_PYTHON must point to a Python interpreter, got: {path.name}"
            )
        is_managed = managed_py is not None and _venv_prefix(path) == _venv_prefix(managed_py)
        if _same_environment(path) and not is_managed:
            raise ConfigError(
                "ARRIETTY_SEEDVC_PYTHON must point to a dedicated isolated venv interpreter, "
                "not the core Arrietty interpreter."
            )
        return [str(path)]
    if managed_py is not None:
        return [str(managed_py)]
    repo_root = Path(__file__).resolve().parents[3]
    for candidate in (
        repo_root / ".venv-seedvc" / "Scripts" / "python.exe",
        repo_root / ".venv-seedvc" / "bin" / "python",
    ):
        if candidate.is_file():
            cand_abs = Path(os.path.abspath(str(candidate)))
            if not _same_environment(cand_abs):
                return [str(cand_abs)]
    raise ConfigError(
        "Seed-VC upstream code is GPL-3.0 and must run in an isolated subprocess environment. "
        "Provision it with `arrietty environments prepare --backend seedvc` or set ARRIETTY_SEEDVC_PYTHON."
    )


def seedvc_worker_env(device: str) -> tuple[str, dict[str, str]]:
    """Build sanitized isolated subprocess env and remapped CUDA device string."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "PYTHONPATH", "ARRIETTY_SEEDVC_WORKER"}
    }
    env["PYTHONNOUSERSITE"] = "1"
    worker_device = device
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif device.startswith("cuda:"):
        raw_idx = device.split(":", 1)[1].strip()
        existing = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if raw_idx.isdigit():
            logical_idx = int(raw_idx)
            if existing:
                visible = [item.strip() for item in existing.split(",") if item.strip()]
                if 0 <= logical_idx < len(visible):
                    env["CUDA_VISIBLE_DEVICES"] = visible[logical_idx]
                    worker_device = "cuda:0"
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(logical_idx)
                worker_device = "cuda:0"
    return worker_device, env


@contextmanager
def upstream_context(config: RunConfig) -> Iterator[Any]:
    """Put the vendored tree on `sys.path` and yield the helpers Arrietty needs.

    Enforces the GPL-3.0 subprocess isolation boundary so core Arrietty never
    imports vendored Seed-VC modules in-process.
    """
    import types

    if not _IN_ISOLATED_SEEDVC_WORKER:
        raise ConfigError(
            "Seed-VC upstream code is GPL-3.0 and cannot be imported in-process by core Arrietty. "
            "Run via the isolated Seed-VC subprocess worker."
        )
    vendor = vendor_root(config)
    entry = str(vendor)
    before = set(sys.modules)
    sys.path.insert(0, entry)
    try:
        from modules.commons import build_model, load_checkpoint, recursive_munch

        yield types.SimpleNamespace(
            build_model=build_model,
            load_checkpoint=load_checkpoint,
            recursive_munch=recursive_munch,
            root=vendor,
        )
    finally:
        if entry in sys.path:
            sys.path.remove(entry)
        for name in set(sys.modules) - before:
            if name.split(".")[0] in {"modules", "hf_utils"}:
                sys.modules.pop(name, None)


def load_preset(vendor: Path) -> dict[str, Any]:
    import yaml

    path = vendor / PRESET
    if not path.is_file():
        raise ConfigError(f"Seed-VC preset is missing from the vendored tree: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# Upstream calls `setup_caches` with this sequence length in both `train.py` and
# `inference.py`; it matches the preset's `block_size`.
MAX_SEQUENCE = 8192


def build_dit(
    upstream: Any, checkpoints: Path, device: Any, *, batch_size: int = 1
) -> tuple[Any, Any]:
    """The flow-matching decoder and the length regulator, from `dit.pth`.

    The estimator's rotary tables are allocated by `setup_caches`, which both of
    upstream's entry points call before anything else and which raises "Caches must be
    initialized first" if skipped. Doing it here means neither the trainer nor the
    converter can forget it.
    """
    preset = load_preset(upstream.root)
    settings = upstream.recursive_munch(preset["model_params"])
    model = upstream.build_model(settings, stage="DiT")
    checkpoint = checkpoints / "dit.pth"
    if not checkpoint.is_file():
        raise ConfigError(f"Seed-VC decoder is missing: {checkpoint}")
    model, _, _, _ = upstream.load_checkpoint(
        model, None, str(checkpoint),
        load_only_params=True, ignore_modules=[], is_distributed=False,
    )
    for module in model.values():
        module.to(device)
    model["cfm"].estimator.setup_caches(
        max_batch_size=batch_size, max_seq_length=MAX_SEQUENCE
    )
    return model, settings


def build_content_encoder(device: Any):
    """XLS-R, read at layer 12 - the layer the checkpoint was trained against.

    Reading a different layer produces features of the right shape and the wrong
    meaning, which trains without error.
    """
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(CONTENT_ENCODER)
    model = Wav2Vec2Model.from_pretrained(CONTENT_ENCODER)
    # Truncate above layer 12 so last_hidden_state supplies the checkpoint's
    # required hidden_states[12] features.
    model.encoder.layers = model.encoder.layers[:CONTENT_LAYER]
    # Upstream runs this encoder in half precision; the features are conditioning, not
    # a loss target, and the checkpoint was trained against them at this precision.
    return extractor, model.to(device).eval().half()


def build_style_encoder(upstream: Any, checkpoints: Path, device: Any):
    """CAMPPlus, which takes 80-bin Kaldi fbank features rather than a waveform."""
    import torch

    sys.path.insert(0, str(upstream.root))
    try:
        from modules.campplus.DTDNN import CAMPPlus
    finally:
        if str(upstream.root) in sys.path:
            sys.path.remove(str(upstream.root))

    model = CAMPPlus(feat_dim=80, embedding_size=192)
    weights = checkpoints / "campplus_cn_common.bin"
    if not weights.is_file():
        raise ConfigError(f"Seed-VC speaker encoder is missing: {weights}")
    model.load_state_dict(torch.load(str(weights), map_location="cpu", weights_only=True))
    return model.to(device).eval()


def build_vocoder(upstream: Any, checkpoints: Path, device: Any):
    """The self-contained HiFT vocoder, rather than NVIDIA's BigVGAN."""
    import torch
    import yaml

    configuration = yaml.safe_load(
        (upstream.root / VOCODER_CONFIG).read_text(encoding="utf-8")
    )
    sys.path.insert(0, str(upstream.root))
    try:
        from modules.hifigan.generator import HiFTGenerator
        from modules.hifigan.f0_predictor import ConvRNNF0Predictor

        generator = HiFTGenerator(
            **configuration["hift"],
            f0_predictor=ConvRNNF0Predictor(**configuration["f0_predictor"]),
        )
    finally:
        if str(upstream.root) in sys.path:
            sys.path.remove(str(upstream.root))

    weights = checkpoints / "hift.pt"
    if not weights.is_file():
        raise ConfigError(f"Seed-VC vocoder is missing: {weights}")
    state = torch.load(str(weights), map_location="cpu", weights_only=True)
    # Strict, as upstream loads it. A tolerant load here would accept the similarly
    # named `hift.pt` from the Seed-VC repository and produce a vocoder that runs and
    # sounds wrong.
    generator.load_state_dict(state)
    return generator.to(device).eval()
