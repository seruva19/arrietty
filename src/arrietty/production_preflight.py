from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from arrietty.acestep_paths import (
    acestep_effective_tensor_cache_root,
    validate_acestep_path_roots,
)
from arrietty.checkpoints import missing_checkpoints
from arrietty.production_specs import production_spec


def _python_matches(requirement: str) -> bool:
    version = (sys.version_info.major, sys.version_info.minor)
    if requirement in {"3.10", "3.12"}:
        return requirement == f"{version[0]}.{version[1]}"
    return version in {(3, 10), (3, 11)}


def _asset_issues(config: Any, require_full_quality: bool) -> list[str]:
    backend = config.trainer.backend
    issues: list[str] = []
    if backend == "muse":
        root = config.muse.mucodec_repo
        required = ("ckpt/mucodec.pt", "muq_dev/muq.pt", "tools/audioldm_48k.pth")
        if root is None:
            issues.append("muse.mucodec_repo is not configured")
        else:
            issues.extend(f"missing MuCodec asset: {name}" for name in required if not (root / name).is_file())
        # `muse.decoder_python` is an optional override, not a requirement: MuCodec's
        # `code2sound` reads the RVQ codes directly and never touches the MuQ encoder,
        # so the decode path carries no Fairseq import. A path is still honoured when
        # one is configured, but it must point at a real interpreter.
        decoder = config.muse.decoder_python
        if decoder is not None and not decoder.is_file():
            issues.append("muse.decoder_python is set but does not point to an interpreter")
    elif backend == "heartlib" and config.run_mode == "train":
        from arrietty.config_base import ConfigError
        from arrietty.assets.heartlib import heartlib_bridge_path, validate_heartlib_codec_layout

        source = config.heartlib.token_source
        variant_dir = config.trainer.checkpoints_dir / config.trainer.model_variant
        if source in {"official_encoder", "bridge_experimental"}:
            try:
                validate_heartlib_codec_layout(variant_dir, official_encoder=source == "official_encoder")
            except (ConfigError, OSError) as exc:
                issues.append(str(exc))
        if config.heartlib.token_source == "bridge_experimental":
            try:
                from arrietty.training.heartlib_bridge import check_bridge_checkpoint

                check_bridge_checkpoint(heartlib_bridge_path(config))
            except (ConfigError, ImportError, OSError) as exc:
                issues.append(str(exc))
            if require_full_quality:
                issues.append("HeartLib bridge encoding produces approximate audio tokens")
    elif backend == "shao" and require_full_quality:
        from arrietty.checkpoints import expected_variant_dir

        variant = expected_variant_dir(
            config.trainer.checkpoints_dir, config.trainer.model_variant, backend="shao"
        )
        if not (variant / "superresolution" / "iter_0010000" / ".metadata").is_file():
            issues.append("missing Shao super-resolution weights")
        vendor = config.trainer.vendor_repo
        if vendor is None or not (vendor / "models" / "Tokenizer").is_dir():
            issues.append("missing Shao tokenizer")
    elif backend == "yue":
        vendor = config.trainer.vendor_repo
        if vendor is None or not any(vendor.rglob("*xcodec*")):
            issues.append("missing YuE xcodec runtime assets")
    elif backend == "minimax_music3":
        from arrietty.assets.minimax_music3 import missing_minimax_music3_assets

        issues.extend(missing_minimax_music3_assets(config))
    elif backend == "acemusic_flash":
        from arrietty.assets.acemusic_flash import missing_acemusic_flash_assets

        issues.extend(missing_acemusic_flash_assets(config))
        if importlib.util.find_spec("acemusic") is None:
            issues.append("missing acemusic runtime package")
    return issues


def _acestep_path_candidates(config: Any) -> dict[str, Any]:
    trainer = config.trainer
    dataset = config.dataset
    paths: dict[str, Any] = {
        "configured output directory": config.output_dir,
        "checkpoint directory": trainer.checkpoints_dir,
    }
    manifest = getattr(dataset, "manifest_csv", None)
    if manifest is not None:
        paths["dataset manifest"] = manifest

    cache_requested = bool(
        getattr(trainer, "precompute_vae_latents", False)
        or getattr(trainer, "precompute_conditioning_embeddings", False)
    )
    if cache_requested:
        cache_dir = getattr(trainer, "precompute_cache_dir", None)
        if cache_dir is not None:
            paths["effective tensor cache root"] = acestep_effective_tensor_cache_root(
                cache_dir, getattr(trainer, "model_variant", "")
            )
    else:
        tensor_dir = getattr(dataset, "tensor_dir", None)
        if tensor_dir is not None:
            paths["configured tensor directory"] = tensor_dir

    audio_dir = getattr(dataset, "audio_dir", None)
    if audio_dir is not None:
        paths["consumed audio directory"] = audio_dir
    return paths


def production_report(
    config: Any, *, commercial: bool = False, require_full_quality: bool = False,
    accept_conditional_terms: bool = False,
) -> dict[str, Any]:
    backend = config.trainer.backend
    spec = production_spec(backend)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    add("python", _python_matches(spec.python), {"required": spec.python, "actual": f"{sys.version_info.major}.{sys.version_info.minor}"})
    missing_imports = [name for name in spec.imports if importlib.util.find_spec(name) is None]
    add("dependencies", not missing_imports, {"missing": missing_imports})
    missing = (
        []
        if backend == "minimax_music3"
        else missing_checkpoints(
            config.trainer.checkpoints_dir, config.trainer.model_variant, backend=backend, config=config
        )
    )
    add("checkpoints", not missing, {"missing": missing})
    if config.trainer.vendor_repo is not None:
        add("vendor_repo", config.trainer.vendor_repo.is_dir(), str(config.trainer.vendor_repo))
    assets = _asset_issues(config, require_full_quality)
    add("runtime_assets", not assets, {"issues": assets})
    if backend == "acestep":
        try:
            common_root = validate_acestep_path_roots(_acestep_path_candidates(config))
        except ValueError as exc:
            add("path_roots", False, {"issues": [str(exc)]})
        else:
            add("path_roots", True, {"common_root": str(common_root)})
    free_gb = shutil.disk_usage(config.output_dir.parent if config.output_dir.parent.exists() else Path.cwd()).free / 2**30
    add("disk", free_gb >= 10, {"free_gb": round(free_gb, 2), "minimum_gb": 10})
    quality_ok = not require_full_quality or (
        (spec.sampling == "full" or not assets) and (backend != "heartlib" or not missing)
    )
    add("sampling_quality", quality_ok, {"tier": spec.sampling, "notes": list(spec.notes)})
    commercial_ok = not commercial or spec.commercial == "eligible" or (
        spec.commercial == "conditional" and accept_conditional_terms
    )
    add("commercial_use", commercial_ok, {"status": spec.commercial})
    if backend == "funmusic":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        isolated = bool(visible) and len([item for item in visible.split(",") if item.strip()]) == config.funmusic.num_processes
        add("gpu_isolation", isolated, {"CUDA_VISIBLE_DEVICES": visible, "processes": config.funmusic.num_processes})
    return {"backend": backend, "ok": all(item["ok"] for item in checks), "checks": checks}
