"""Opt-in native continuation using prepared upstream training data."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from arrietty.config import ConfigError
from arrietty.configs.audio_midi import VOCAL_VARIANTS
from arrietty.training.audio_midi import PRESET_FILE, _input
from arrietty.training.music_analysis import _write_json
from arrietty.training.vocal_native import _directory, native_preflight

HUMANENESS_REVISION = "4d24a4f5973637d41b2dac1de2752c8cc8953f92"


def load_export(path, payload):
    if (payload["version"] != 1 or payload["engine"] != "native"
            or payload["variant"] not in VOCAL_VARIANTS[payload["backend"]]):
        raise ValueError("native vocal checkpoint identity")
    root = (path if path.is_dir() else path.parent).resolve()
    relative = Path(payload["checkpoint"])
    checkpoint = (root / relative).resolve()
    if relative.is_absolute() or not checkpoint.is_relative_to(root) or checkpoint == root:
        raise ValueError("native vocal checkpoint must be inside the adapter directory")
    if payload["backend"] == "soulx_singer":
        if not checkpoint.is_file() or checkpoint.suffix != ".pt":
            raise ValueError("SoulX export must be a model checkpoint")
    elif not (checkpoint / "config.json").is_file() or not any(
        candidate.is_file()
        for pattern in ("model*.safetensors", "pytorch_model.bin")
        for candidate in checkpoint.glob(pattern)
    ):
        raise ValueError("native vocal snapshot is incomplete")
    return checkpoint


def _launch_training(command, source, env):
    try:
        subprocess.run(command, cwd=source, env=env, check=True, timeout=86400)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigError(f"Upstream vocal training failed: {exc}") from exc


def train_native_vocal(config, run_dir, log_event, update_metrics):
    settings = config.audio_midi
    backend, variant = config.trainer.backend, config.trainer.model_variant
    source, checkpoint = native_preflight(config)
    device = str(config.trainer.device)
    if device != "cuda" and not (device.startswith("cuda:") and device[5:].isdigit()):
        raise ConfigError("Native upstream vocal continuation requires a CUDA device.")
    final = run_dir.resolve() / "final_adapter"
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), str(source / "src"), env.get("PYTHONPATH"))))
    if ":" in device:
        env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1"]
    if backend == "soulx_singer":
        runner = _input(settings.native_runner, "local SoulX trainer Python").resolve()
        if runner.suffix.lower() != ".py":
            raise ConfigError("The SoulX trainer must be a local Python file.")
        export = final / "model.pt"
        args = [sys.executable, str(runner), "--checkpoint", str(checkpoint), "--variant", variant,
                "--manifest", str(_input(config.dataset.manifest_csv, "paired training CSV").resolve()),
                "--device", "cuda", "--seed", str(config.eval.seed), "--output", str(export)]
    elif backend == "vocalrender":
        recipe = _input(settings.native_training_input, "VocalRender training YAML").resolve()
        trainer = _input(source / "scripts/train_vocalrender_svs.py", "VocalRender upstream trainer")
        args = [*command, str(trainer), "--config_path", str(recipe),
                "--set", f"model.pretrained_path={json.dumps(checkpoint.as_posix())}",
                "--set", "model.lora=null", "--set", "model.distribute=false",
                "--set", f"runtime.save_path={json.dumps((final / 'checkpoints').as_posix())}"]
        export = final / "checkpoints" / "latest"
    else:
        prepared = _directory(settings.native_training_input, "prepared Humaneness data")
        trainer = _input(source / "training/train.py", "Humaneness upstream trainer")
        env.update(HSV_BASE_DIR=str(checkpoint), HSV_BASE_REPO="laion/Humaneness-Singing-Voice-0.1-Alpha",
                   HSV_BASE_REVISION=HUMANENESS_REVISION, HSV_RUN_DIR=str(final), HSV_DATA_DIR=str(prepared),
                   HSV_EPOCHS=str(config.trainer.epochs), HSV_GLOBAL_BATCH=str(config.trainer.batch_size),
                   HSV_PEAK_LR=str(config.trainer.learning_rate))
        args = [*command, str(trainer), "--mode", "production"]
    final.mkdir(parents=True, exist_ok=True)
    _launch_training(args, source, env)
    if backend == "humaneness_sv":
        exports = sorted(path.parent for path in (final / "exports").glob("*/config.json"))
        if not exports:
            raise ConfigError("The Humaneness trainer did not export a reloadable checkpoint.")
        export = exports[-1]
        runtime = export / "runtime"
        runtime.mkdir(exist_ok=True)
        for name in ("base_infer.py", "native_cfg.py"):
            target = runtime / name
            if not target.is_file():
                shutil.copyfile(_input(source / "runtime" / name, "Humaneness inference support"), target)
    metadata = {"version": 1, "engine": "native", "kind": "native_vocal_checkpoint",
                "backend": backend, "variant": variant, "checkpoint": export.relative_to(final).as_posix()}
    try:
        load_export(final, metadata)
    except ValueError as exc:
        raise ConfigError(f"{backend} training did not yield a reloadable checkpoint: {exc}") from exc
    _write_json(final / PRESET_FILE, metadata)
    update_metrics(1, 1, {"global_step": 1})
    log_event("info", "complete", "Saved native vocal checkpoint.", {"path": str(export)})
