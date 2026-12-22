from pathlib import Path
from types import SimpleNamespace

from arrietty.minimax_music3_assets import missing_minimax_music3_assets, resolved_minimax_music3_assets
from arrietty.config_minimax_music3 import MiniMaxMusic3Config
from arrietty.config import RunConfig


def _config(
    tmp_path: Path,
    *,
    run_mode: str = "train",
    components: str = "autoregressive",
    sample_every: int = 0,
    offline: bool = False,
    **paths,
):
    return SimpleNamespace(
        run_mode=run_mode,
        trainer=SimpleNamespace(
            backend="minimax_music3",
            checkpoints_dir=tmp_path / "checkpoints",
            model_variant="music3",
            sample_every_n_epochs=sample_every,
            asset_offline_mode=offline,
            auto_download_checkpoints=False,
            vendor_repo=None,
        ),
        minimax_music3=SimpleNamespace(
            training_components=components,
            ar_model=paths.get("ar_model", "MiniMaxAI/MiniMax-Music3"),
            dit_path=paths.get("dit_path"),
            dav_decoder_path=paths.get("dav_decoder_path"),
            dav_encoder_path=paths.get("dav_encoder_path"),
            ar_adapter_path=None,
            rvq_encoder_path=None,
        ),
    )


def _file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"asset")
    return path


def _ar_bundle(path: Path) -> Path:
    _file(path / "language_model" / "config.json")
    _file(path / "language_model" / "model.safetensors")
    _file(path / "tokenizer" / "tokenizer_config.json")
    _file(path / "tokenizer" / "tokenizer.json")
    _file(path / "rvq_depth_decoder" / "diffusion_pytorch_model.safetensors")
    return path


def test_ar_only_training_does_not_require_renderer_assets(tmp_path: Path) -> None:
    config = _config(tmp_path)

    assert resolved_minimax_music3_assets(config) == {}
    assert missing_minimax_music3_assets(config) == []


def test_renderer_training_requires_dit_and_encoder_but_not_decoder(tmp_path: Path) -> None:
    dit = _file(tmp_path / "custom" / "dit.safetensors")
    encoder = _file(tmp_path / "custom" / "dav.pth")
    config = _config(tmp_path, components="renderer", dit_path=dit, dav_encoder_path=encoder)

    assert resolved_minimax_music3_assets(config) == {"DiT": dit, "DAV encoder": encoder}
    assert missing_minimax_music3_assets(config) == []


def test_sampling_adds_decoder_and_respects_explicit_override(tmp_path: Path) -> None:
    dit = _file(tmp_path / "dit.safetensors")
    encoder = _file(tmp_path / "encoder.pth")
    explicit_decoder = tmp_path / "elsewhere" / "decoder.safetensors"
    default_decoder = _file(tmp_path / "checkpoints" / "music3" / "vae" / "minimax_music3_dav.safetensors")
    config = _config(
        tmp_path,
        components="renderer",
        sample_every=1,
        dit_path=dit,
        dav_encoder_path=encoder,
        dav_decoder_path=explicit_decoder,
    )

    assert default_decoder.is_file()
    assert missing_minimax_music3_assets(config) == [f"MiniMax Music 3 DAV decoder: {explicit_decoder}"]


def test_generation_needs_dit_and_decoder_without_encoder(tmp_path: Path) -> None:
    dit = _file(tmp_path / "dit.safetensors")
    decoder = _file(tmp_path / "decoder.safetensors")
    config = _config(tmp_path, run_mode="generate", dit_path=dit, dav_decoder_path=decoder)

    assert resolved_minimax_music3_assets(config) == {"DiT": dit, "DAV decoder": decoder}
    assert missing_minimax_music3_assets(config) == []


def test_required_default_paths_are_written_back_for_runtime(tmp_path: Path) -> None:
    config = _config(tmp_path, components="autoregressive", sample_every=1)

    resolved_minimax_music3_assets(config)

    assert config.minimax_music3.dit_path == (
        tmp_path / "checkpoints" / "music3" / "diffusion_models" / "minimax_music3_dit_fp16.safetensors"
    )
    assert config.minimax_music3.dav_decoder_path == (
        tmp_path / "checkpoints" / "music3" / "vae" / "minimax_music3_dav.safetensors"
    )
    assert config.minimax_music3.dav_encoder_path is None


def test_ar_model_reference_resolves_explicit_and_existing_local_paths(tmp_path: Path) -> None:
    explicit = MiniMaxMusic3Config.from_dict({"ar_model": "./not-created"}, base_dir=tmp_path)
    existing_dir = tmp_path / "models" / "ar"
    existing_dir.mkdir(parents=True)
    existing = MiniMaxMusic3Config.from_dict({"ar_model": "models/ar"}, base_dir=tmp_path)

    assert explicit.ar_model == str((tmp_path / "not-created").resolve())
    assert existing.ar_model == str(existing_dir.resolve())


def test_ar_model_reference_preserves_hugging_face_id(tmp_path: Path) -> None:
    section = MiniMaxMusic3Config.from_dict({"ar_model": "MiniMaxAI/MiniMax-Music3"}, base_dir=tmp_path)

    assert section.ar_model == "MiniMaxAI/MiniMax-Music3"


def test_run_config_normalizes_sampling_assets_for_ar_only_training(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("caption,lyrics,rvq_tokens_path\nambient,[instrumental],tokens.pt\n", encoding="utf-8")
    config = RunConfig.from_dict(
        {
            "project_name": "minimax-assets",
            "output_dir": str(tmp_path / "output"),
            "dataset": {"manifest_csv": str(manifest), "max_duration": 1},
            "trainer": {
                "backend": "minimax_music3",
                "model_variant": "music3",
                "checkpoints_dir": str(tmp_path / "checkpoints"),
                "sample_every_n_epochs": 1,
            },
            "minimax_music3": {"training_components": "autoregressive"},
        }
    )

    assert config.minimax_music3.dit_path == (
        tmp_path / "checkpoints" / "music3" / "diffusion_models" / "minimax_music3_dit_fp16.safetensors"
    )
    assert config.minimax_music3.dav_decoder_path == (
        tmp_path / "checkpoints" / "music3" / "vae" / "minimax_music3_dav.safetensors"
    )


def test_offline_ar_model_must_resolve_from_local_cache(tmp_path: Path, monkeypatch) -> None:
    cached = _ar_bundle(tmp_path / "hub" / "snapshot")
    calls = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda **kwargs: calls.append(kwargs) or str(cached),
    )
    config = _config(tmp_path, offline=True)

    assert missing_minimax_music3_assets(config) == []
    assert calls == [{"repo_id": "MiniMaxAI/MiniMax-Music3", "local_files_only": True}]
    assert config.minimax_music3.ar_model == str(cached.resolve())


def test_offline_ar_model_reports_cache_miss(tmp_path: Path, monkeypatch) -> None:
    def cache_miss(**_kwargs):
        raise OSError("not cached")

    monkeypatch.setattr("huggingface_hub.snapshot_download", cache_miss)
    config = _config(tmp_path, offline=True)

    assert missing_minimax_music3_assets(config) == [
        "MiniMax Music 3 AR model is unavailable locally: MiniMaxAI/MiniMax-Music3"
    ]


def test_partial_local_ar_directory_is_rejected(tmp_path: Path) -> None:
    partial = tmp_path / "partial-ar"
    _file(partial / "language_model" / "config.json")
    config = _config(tmp_path, ar_model=str(partial))

    assert missing_minimax_music3_assets(config) == [
        f"MiniMax Music 3 AR model is unavailable locally: {partial}"
    ]


def test_runtime_preflight_uses_mode_aware_requirements(tmp_path: Path, monkeypatch) -> None:
    from arrietty.training.runtime import TrainerManager

    config = _config(tmp_path)
    managed = SimpleNamespace(record=SimpleNamespace(stage="", config_path=tmp_path / "config.yaml"))
    monkeypatch.setattr("arrietty.vendor_assets.verify_vendor_source", lambda _config: None)
    monkeypatch.setattr(
        "arrietty.training.runtime.missing_checkpoints",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("generic MiniMax check must not run")),
    )

    TrainerManager._ensure_checkpoints(object(), config, managed)


def test_production_asset_check_uses_mode_aware_requirements(tmp_path: Path) -> None:
    from arrietty.production_preflight import _asset_issues

    assert _asset_issues(_config(tmp_path), require_full_quality=False) == []
