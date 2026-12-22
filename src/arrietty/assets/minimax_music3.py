from __future__ import annotations

from pathlib import Path
from typing import Any


def resolved_minimax_music3_assets(config: Any) -> dict[str, Path]:
    """Return the file assets required by the selected MiniMax operation."""
    section = config.minimax_music3
    root = config.trainer.checkpoints_dir / config.trainer.model_variant
    defaults = {
        "DiT": root / "diffusion_models" / "minimax_music3_dit_fp16.safetensors",
        "DAV decoder": root / "vae" / "minimax_music3_dav.safetensors",
        "DAV encoder": root / "official" / "dav.pth",
    }
    paths = {
        "DiT": section.dit_path or defaults["DiT"],
        "DAV decoder": section.dav_decoder_path or defaults["DAV decoder"],
        "DAV encoder": section.dav_encoder_path or defaults["DAV encoder"],
    }
    if config.run_mode == "generate":
        names = ("DiT", "DAV decoder")
    else:
        names: tuple[str, ...] = ()
        if section.training_components in {"renderer", "joint"}:
            names += ("DiT", "DAV encoder")
        if config.trainer.sample_every_n_epochs > 0:
            names += ("DiT", "DAV decoder")
    required = {name: paths[name] for name in dict.fromkeys(names)}
    attributes = {"DiT": "dit_path", "DAV decoder": "dav_decoder_path", "DAV encoder": "dav_encoder_path"}
    for name, path in required.items():
        if getattr(section, attributes[name]) is None:
            setattr(section, attributes[name], path)
    return required


def _missing_ar_bundle(root: Path) -> list[str]:
    from arrietty.checkpoint_songgen import missing_songgen_snapshot

    missing = missing_songgen_snapshot(root / "language_model", "language_model")
    tokenizer = root / "tokenizer"
    tokenizer_config = tokenizer / "tokenizer_config.json"
    if not tokenizer_config.is_file() or tokenizer_config.stat().st_size == 0:
        missing.append("tokenizer/tokenizer_config.json")
    if not any(
        (tokenizer / name).is_file() and (tokenizer / name).stat().st_size > 0
        for name in ("tokenizer.json", "tokenizer.model", "vocab.json")
    ):
        missing.append("tokenizer/tokenizer data")
    decoder = root / "rvq_depth_decoder" / "diffusion_pytorch_model.safetensors"
    if not decoder.is_file() or decoder.stat().st_size == 0:
        missing.append("rvq_depth_decoder/diffusion_pytorch_model.safetensors")
    return missing


def _resolve_ar_model(config: Any) -> Path | None:
    model = str(config.minimax_music3.ar_model).strip()
    local = Path(model).expanduser()
    if local.is_dir():
        return local if not _missing_ar_bundle(local) else None
    if local.is_absolute():
        return None
    if not config.trainer.asset_offline_mode:
        return None
    try:
        from huggingface_hub import snapshot_download

        cached = Path(snapshot_download(repo_id=model, local_files_only=True))
        return cached if not _missing_ar_bundle(cached) else None
    except Exception:
        return None


def missing_minimax_music3_assets(config: Any) -> list[str]:
    """Describe missing assets without contacting the network."""
    missing = [
        f"MiniMax Music 3 {name}: {path}"
        for name, path in resolved_minimax_music3_assets(config).items()
        if not path.is_file()
    ]
    ar_model = str(config.minimax_music3.ar_model).strip()
    local_ar = Path(ar_model).expanduser()
    resolved_ar = _resolve_ar_model(config)
    remote_online = (
        bool(ar_model)
        and not local_ar.exists()
        and not local_ar.is_absolute()
        and not config.trainer.asset_offline_mode
    )
    if resolved_ar is None and not remote_online:
        missing.append(f"MiniMax Music 3 AR model is unavailable locally: {config.minimax_music3.ar_model}")
    elif resolved_ar is not None and config.trainer.asset_offline_mode:
        config.minimax_music3.ar_model = str(resolved_ar.resolve())
    adapter = config.minimax_music3.ar_adapter_path
    if adapter is not None and not adapter.exists():
        missing.append(f"configured AR adapter does not exist: {adapter}")
    return missing
