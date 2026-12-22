"""Verified official Stable Audio 3 base assets and explicit local loading routes."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import runpy
import stat
import sys
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("small-music-base", "small-sfx-base", "medium-base")
SHARED_ENCODER = "shared/t5gemma-b-b-ul2"
ASSET_PINS: tuple[dict[str, Any], ...] = ({'destination': 'variants/small-music-base/model.safetensors',
  'repo': 'stabilityai/stable-audio-3-small-music-base',
  'revision': '4249e9179cd64a03fc016919c88d0e6f2c5617f3',
  'filename': 'model.safetensors',
  'bytes': 2270384940,
  'sha256': '79691fac2a08a99a229b98963f8377ddc78c16f5c63f7e3a022375c311093ab4',
  'required_by_variants': ['small-music-base']},
 {'destination': 'variants/small-music-base/model_config.json',
  'repo': 'stabilityai/stable-audio-3-small-music-base',
  'revision': '4249e9179cd64a03fc016919c88d0e6f2c5617f3',
  'filename': 'model_config.json',
  'bytes': 8452,
  'sha256': 'e97f53a0882a99b0307cf7d87d63423f75925b5def5efc180d29740899c62486',
  'required_by_variants': ['small-music-base']},
 {'destination': 'variants/small-sfx-base/model.safetensors',
  'repo': 'stabilityai/stable-audio-3-small-sfx-base',
  'revision': 'b332479a012f83c24c4381f331ce594284ec8a81',
  'filename': 'model.safetensors',
  'bytes': 2270384940,
  'sha256': '0c7cddb22cd7bf5e8169c6731a9eb7690c27ef5b53e8a4f9b4b2aaf8afcdaea2',
  'required_by_variants': ['small-sfx-base']},
 {'destination': 'variants/small-sfx-base/model_config.json',
  'repo': 'stabilityai/stable-audio-3-small-sfx-base',
  'revision': 'b332479a012f83c24c4381f331ce594284ec8a81',
  'filename': 'model_config.json',
  'bytes': 8476,
  'sha256': 'cecfbca43fa8ece5d1d128fba74a39594ea954b2b128048534f72665c6721165',
  'required_by_variants': ['small-sfx-base']},
 {'destination': 'variants/medium-base/model.safetensors',
  'repo': 'stabilityai/stable-audio-3-medium-base',
  'revision': 'c397d9a6912dc8b1f71a80e7b9673f4d307e7f8c',
  'filename': 'model.safetensors',
  'bytes': 9222116660,
  'sha256': 'c443fcc4d491475064cd0ff3eb92459b1e5f5060e86d96d016f048e528e24195',
  'required_by_variants': ['medium-base']},
 {'destination': 'variants/medium-base/model_config.json',
  'repo': 'stabilityai/stable-audio-3-medium-base',
  'revision': 'c397d9a6912dc8b1f71a80e7b9673f4d307e7f8c',
  'filename': 'model_config.json',
  'bytes': 7842,
  'sha256': '27e2a299f0bda6ff742d3387398f929299575642f2c6a4d4c4f94830928fd0d5',
  'required_by_variants': ['medium-base']},
 {'destination': 'shared/t5gemma-b-b-ul2/config.json',
  'repo': 'stabilityai/stable-audio-3-small-music-base',
  'revision': '4249e9179cd64a03fc016919c88d0e6f2c5617f3',
  'filename': 't5gemma-b-b-ul2/config.json',
  'bytes': 2540,
  'sha256': '575334409716886ac2952f5a275ed92868deef8a0ea560258d9970a431c6fb3a',
  'required_by_variants': ['small-music-base', 'small-sfx-base', 'medium-base']},
 {'destination': 'shared/t5gemma-b-b-ul2/generation_config.json',
  'repo': 'stabilityai/stable-audio-3-small-music-base',
  'revision': '4249e9179cd64a03fc016919c88d0e6f2c5617f3',
  'filename': 't5gemma-b-b-ul2/generation_config.json',
  'bytes': 156,
  'sha256': '1068b94599a94ceea097dd3936819f108c2e70806d7c6cc5ec425610af347625',
  'required_by_variants': ['small-music-base', 'small-sfx-base', 'medium-base']},
 {'destination': 'shared/t5gemma-b-b-ul2/model.safetensors',
  'repo': 'stabilityai/stable-audio-3-small-music-base',
  'revision': '4249e9179cd64a03fc016919c88d0e6f2c5617f3',
  'filename': 't5gemma-b-b-ul2/model.safetensors',
  'bytes': 1183022944,
  'sha256': '9b05ea5a4f211d023832f706fb2c0e83e4fc721b6da35ab69ceb0b55eb7800d3',
  'required_by_variants': ['small-music-base', 'small-sfx-base', 'medium-base']},
 {'destination': 'shared/t5gemma-b-b-ul2/special_tokens_map.json',
  'repo': 'stabilityai/stable-audio-3-small-music-base',
  'revision': '4249e9179cd64a03fc016919c88d0e6f2c5617f3',
  'filename': 't5gemma-b-b-ul2/special_tokens_map.json',
  'bytes': 636,
  'sha256': 'baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351',
  'required_by_variants': ['small-music-base', 'small-sfx-base', 'medium-base']},
 {'destination': 'shared/t5gemma-b-b-ul2/tokenizer.json',
  'repo': 'stabilityai/stable-audio-3-small-music-base',
  'revision': '4249e9179cd64a03fc016919c88d0e6f2c5617f3',
  'filename': 't5gemma-b-b-ul2/tokenizer.json',
  'bytes': 34362429,
  'sha256': '7794135caa3ea73918949c902a781cc61dab674a4b59c17d85931c77c1114cbd',
  'required_by_variants': ['small-music-base', 'small-sfx-base', 'medium-base']},
 {'destination': 'shared/t5gemma-b-b-ul2/tokenizer.model',
  'repo': 'stabilityai/stable-audio-3-small-music-base',
  'revision': '4249e9179cd64a03fc016919c88d0e6f2c5617f3',
  'filename': 't5gemma-b-b-ul2/tokenizer.model',
  'bytes': 4241003,
  'sha256': '61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2',
  'required_by_variants': ['small-music-base', 'small-sfx-base', 'medium-base']},
 {'destination': 'shared/t5gemma-b-b-ul2/tokenizer_config.json',
  'repo': 'stabilityai/stable-audio-3-small-music-base',
  'revision': '4249e9179cd64a03fc016919c88d0e6f2c5617f3',
  'filename': 't5gemma-b-b-ul2/tokenizer_config.json',
  'bytes': 46437,
  'sha256': '9546baec0dfefec0e29873edea9488ecde153f846e18c06ea48cb44587bf408f',
  'required_by_variants': ['small-music-base', 'small-sfx-base', 'medium-base']})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain_ancestors(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            break
        if stat.S_ISLNK(info.st_mode) or int(getattr(info, "st_file_attributes", 0)) & 0x400:
            raise ConfigError(f"Stable Audio 3 local asset path contains a link: {current}")
    return path


def verify_local_assets(root: Path, variant: str) -> dict[str, Path]:
    if variant not in VARIANTS:
        raise ConfigError(f"Unsupported Stable Audio 3 base variant: {variant}")
    root = _plain_ancestors(root)
    selected = [row for row in ASSET_PINS if variant in row["required_by_variants"]]
    if len(selected) != 9:
        raise ConfigError("Stable Audio 3 pinned local asset closure is incomplete")
    for row in selected:
        path = _plain_ancestors(root / row["destination"])
        if (not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size != row["bytes"]
                or _sha256(path) != row["sha256"]):
            raise ConfigError(
                f"Stable Audio 3 requires its exact official {variant} local asset: {path}. "
                "Provision the selected base checkpoint and shared public-base T5Gemma files; "
                "a gated repository or another model variant is not a fallback."
            )
    return {"config": root / "variants" / variant / "model_config.json",
            "checkpoint": root / "variants" / variant / "model.safetensors",
            "encoder": root / SHARED_ENCODER}


def local_model_config(original: dict[str, Any], encoder: Path, variant: str) -> dict[str, Any]:
    """Change only the declared encoder location, preserving every model setting."""
    config = json.loads(json.dumps(original))
    prompts = [c for c in config["model"]["conditioning"]["configs"] if c["type"] == "t5gemma"]
    if len(prompts) != 1:
        raise ConfigError("Stable Audio 3 requires the pinned single T5Gemma conditioner")
    prompt = prompts[0]["config"]
    expected_owner = "stabilityai/stable-audio-3-" + variant.removesuffix("-base")
    if prompt.get("repo_id") != expected_owner or prompt.get("subfolder") != "t5gemma-b-b-ul2":
        raise ConfigError("Stable Audio 3 official encoder declaration differs from the pinned base config")
    prompt.pop("repo_id")
    prompt.pop("subfolder")
    prompt["model_path"] = str(encoder)
    return config


def prepare_local_model(root: Path, variant: str, output_dir: Path) -> tuple[Path, Path]:
    paths = verify_local_assets(root, variant)
    original = json.loads(paths["config"].read_text(encoding="utf-8"))
    resolved = local_model_config(original, paths["encoder"], variant)
    output_dir = _plain_ancestors(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = _plain_ancestors(output_dir / (variant + ".local-model-config.json"))
    payload = (json.dumps(resolved, indent=2) + "\n").encode()
    if target.exists():
        if target.read_bytes() != payload:
            raise ConfigError(f"Refusing to overwrite a different Stable Audio 3 resolved config: {target}")
    else:
        with target.open("xb") as stream:
            stream.write(payload)
    proof = {"variant": variant, "source_config": str(paths["config"]),
             "source_config_sha256": _sha256(paths["config"]), "resolved_config_sha256": _sha256(target),
             "checkpoint": str(paths["checkpoint"]), "checkpoint_sha256": _sha256(paths["checkpoint"]),
             "encoder": str(paths["encoder"]), "encoder_origin": "official ungated base release",
             "verified_assets": [row for row in ASSET_PINS if variant in row["required_by_variants"]],
             "gated_repo_cache_alias": False,
             "changed_fields": ["prompt.config.repo_id", "prompt.config.subfolder", "prompt.config.model_path"]}
    receipt = _plain_ancestors(output_dir / (variant + ".local-assets.json"))
    encoded = (json.dumps(proof, indent=2) + "\n").encode()
    if receipt.exists():
        if receipt.read_bytes() != encoded:
            raise ConfigError(f"Stable Audio 3 asset binding changed: {receipt}")
    else:
        with receipt.open("xb") as stream:
            stream.write(encoded)
    return target, paths["checkpoint"]


def bind_selected_local_model(root: Path, variant: str, output_dir: Path) -> None:
    config_path, checkpoint = prepare_local_model(root, variant, output_dir)
    from stable_audio_3 import model_configs

    @dataclass(frozen=True)
    class LocalModelConfig(model_configs.ModelConfig):
        def resolve(self):
            return str(config_path), str(checkpoint)

    original = model_configs.models[variant]
    local = LocalModelConfig(original.repo_id, original.config_path, original.ckpt_path)
    # These are explicit resolver entries for the selected public base model,
    # not repository/cache aliases or changes to model computation.
    model_configs.models[variant] = local
    model_configs.base_models[variant] = local
    model_configs.all_models[variant] = local
    autoencoder = "same-l" if variant == "medium-base" else "same-s"
    # The existing loader extracts this variant's actual pretransform tensors
    # from its combined checkpoint, never another model's decoder.
    model_configs.ae_models[autoencoder] = local
    model_configs.all_models[autoencoder] = local


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", choices=("train", "preencode", "generate"), required=True)
    parser.add_argument("--vendor-repo", type=Path, required=True)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--model-variant", choices=VARIANTS, required=True)
    parser.add_argument("--resolved-config-dir", type=Path, required=True)
    parser.add_argument("--asset-offline-mode", action="store_true")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    selected = "same-l" if args.model_variant == "medium-base" else "same-s"
    expected = selected if args.entry == "preencode" else args.model_variant
    index = arguments.index("--model") if arguments.count("--model") == 1 else -1
    if index < 0 or index + 1 >= len(arguments) or arguments[index + 1] != expected:
        raise ConfigError("Stable Audio 3 local assets must match the actual selected model")
    if args.asset_offline_mode:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    vendor = _plain_ancestors(args.vendor_repo)
    if not (vendor / "stable_audio_3/model_configs.py").is_file():
        raise ConfigError("Stable Audio 3 vendor source is missing")
    sys.path.insert(0, str(vendor))
    bind_selected_local_model(args.checkpoints_dir, args.model_variant, args.resolved_config_dir)
    sys.argv = [str(__file__), *arguments]
    if args.entry == "train":
        from arrietty.training.stable_audio3_train import main as train
        train()
    elif args.entry == "preencode":
        runpy.run_path(str(vendor / "scripts/pre_encode_dataset.py"), run_name="__main__")
    else:
        runpy.run_module("stable_audio_3.cli", run_name="__main__")


if __name__ == "__main__":
    main()
