from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.checkpoint_paths import expected_variant_dir
from arrietty.checkpoints import download_required_checkpoints, missing_checkpoints
from arrietty.native_symbolic_assets import PinnedFile
from scripts.backend_matrix import build_inventory


def _file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fixture")
    return path


@pytest.mark.parametrize("backend", ("ezaudio", "phraseldm", "rule_guided_music"))
def test_native_checkpoint_roots_are_not_ace_variant_directories(tmp_path: Path, backend: str) -> None:
    assert expected_variant_dir(tmp_path, "unused", backend=backend) == tmp_path


@pytest.mark.parametrize(
    ("variant", "model_name", "config_name", "encoder_name"),
    (
        ("s3_l", "ezaudio_s3_l.pt", "ezaudio-l.yml", "flan-t5-large"),
        ("s3_xl", "ezaudio_s3_xl.pt", "ezaudio-xl.yml", "flan-t5-xl"),
    ),
)
def test_ezaudio_preflight_honors_explicit_asset_paths(
    tmp_path: Path, variant: str, model_name: str, config_name: str, encoder_name: str
) -> None:
    assets = tmp_path / "assets-outside-trainer-root"
    section = SimpleNamespace(
        model_checkpoint=_file(assets / model_name),
        model_config=_file(assets / config_name),
        vae_checkpoint=_file(assets / "vae" / "1m.pt"),
        vae_config=_file(assets / "vae" / "config.json"),
        text_encoder_snapshot=assets / encoder_name,
    )
    section.text_encoder_snapshot.mkdir()
    config = SimpleNamespace(ezaudio=section)
    assert missing_checkpoints(tmp_path / "unused", variant, backend="ezaudio", config=config) == []
    section.model_checkpoint = assets / "wrong-variant.pt"
    assert missing_checkpoints(tmp_path / "unused", variant, backend="ezaudio", config=config) == [
        "model_checkpoint"
    ]
    assert missing_checkpoints(tmp_path, "unknown", backend="ezaudio", config=config) == [
        "unsupported variant: unknown"
    ]


@pytest.mark.parametrize("variant", ("uncond", "lencond"))
def test_phraseldm_preflight_honors_explicit_asset_paths(tmp_path: Path, variant: str) -> None:
    assets = tmp_path / "external-phrase-assets"
    section = SimpleNamespace(
        model_dir=assets / "model",
        vae_dir=assets / "vae",
        tokenizer_dir=assets / "tokenizer",
    )
    for path in (section.model_dir, section.vae_dir, section.tokenizer_dir):
        path.mkdir(parents=True)
    generate = SimpleNamespace(phraseldm=section, run_mode="generate")
    assert missing_checkpoints(tmp_path / "unused", variant, backend="phraseldm", config=generate) == []
    section.tokenizer_dir = assets / "missing-tokenizer"
    assert missing_checkpoints(tmp_path, variant, backend="phraseldm", config=generate) == ["tokenizer_dir"]
    train = SimpleNamespace(phraseldm=section, run_mode="train")
    assert missing_checkpoints(tmp_path, variant, backend="phraseldm", config=train) == []
    assert missing_checkpoints(tmp_path, "unknown", backend="phraseldm", config=train) == [
        "unsupported variant: unknown"
    ]


def test_rule_guided_music_preflight_honors_explicit_asset_paths(tmp_path: Path) -> None:
    assets = tmp_path / "external-rule-assets"
    section = SimpleNamespace(
        vae_checkpoint=_file(assets / "epoch_14.ckpt"),
        diffusion_checkpoint=_file(assets / "ema_0.9999_1200000.pt"),
    )
    config = SimpleNamespace(rule_guided_music=section)
    assert missing_checkpoints(
        tmp_path / "unused", "dit-rotary-xl-8", backend="rule_guided_music", config=config
    ) == []
    section.diffusion_checkpoint = assets / "missing.pt"
    assert missing_checkpoints(
        tmp_path, "dit-rotary-xl-8", backend="rule_guided_music", config=config
    ) == ["diffusion_checkpoint"]
    assert missing_checkpoints(tmp_path, "unknown", backend="rule_guided_music", config=config) == [
        "unsupported variant: unknown"
    ]


def test_rule_guided_download_uses_pinned_release_and_native_paths(tmp_path: Path, monkeypatch) -> None:
    import arrietty.native_symbolic_assets as assets

    payloads = {"vae/release.ckpt": b"vae", "diffusion/release.pt": b"diffusion"}
    pins = tuple(
        PinnedFile(remote, local, len(content), __import__("hashlib").sha256(content).hexdigest())
        for (remote, content), local in zip(
            payloads.items(), ("epoch_14.ckpt", "ema_0.9999_1200000.pt"), strict=True
        )
    )
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path = tmp_path / "cache" / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payloads[kwargs["filename"]])
        return str(path)

    monkeypatch.setattr(assets, "RULE_GUIDED_FILES", pins)
    monkeypatch.setattr(assets, "hf_hub_download", download)
    root = tmp_path / "checkpoints"
    result = download_required_checkpoints(
        root, "dit-rotary-xl-8", backend="rule_guided_music"
    )

    assert set(result) == {"epoch_14.ckpt", "ema_0.9999_1200000.pt"}
    assert (root / "epoch_14.ckpt").read_bytes() == b"vae"
    assert (root / "ema_0.9999_1200000.pt").read_bytes() == b"diffusion"
    assert all(call["repo_id"] == assets.RULE_GUIDED_REPO for call in calls)
    assert all(call["revision"] == assets.RULE_GUIDED_REVISION for call in calls)
    assert download_required_checkpoints(
        root, "dit-rotary-xl-8", backend="rule_guided_music"
    ) == {}
    assert len(calls) == 2


def test_rule_guided_download_rejects_wrong_remote_bytes(tmp_path: Path, monkeypatch) -> None:
    import arrietty.native_symbolic_assets as assets

    expected = b"expected"
    monkeypatch.setattr(assets, "RULE_GUIDED_FILES", (
        PinnedFile("release.ckpt", "epoch_14.ckpt", len(expected),
                   __import__("hashlib").sha256(expected).hexdigest()),
        PinnedFile("diffusion.pt", "ema_0.9999_1200000.pt", len(expected),
                   __import__("hashlib").sha256(expected).hexdigest()),
    ))
    cached = tmp_path / "cache.ckpt"
    cached.write_bytes(b"incorrect")
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_kwargs: str(cached))

    with pytest.raises(RuntimeError, match="identity mismatch"):
        download_required_checkpoints(
            tmp_path / "checkpoints", "dit-rotary-xl-8", backend="rule_guided_music"
        )
    assert not (tmp_path / "checkpoints" / "epoch_14.ckpt").exists()


def test_rule_guided_download_honors_explicit_config_paths(tmp_path: Path, monkeypatch) -> None:
    import arrietty.native_symbolic_assets as assets

    payloads = {"vae/release.ckpt": b"vae", "diffusion/release.pt": b"diffusion"}
    pins = tuple(
        PinnedFile(remote, local, len(content), __import__("hashlib").sha256(content).hexdigest())
        for (remote, content), local in zip(
            payloads.items(), ("epoch_14.ckpt", "ema_0.9999_1200000.pt"), strict=True
        )
    )

    def download(**kwargs):
        path = tmp_path / "cache" / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payloads[kwargs["filename"]])
        return str(path)

    monkeypatch.setattr(assets, "RULE_GUIDED_FILES", pins)
    monkeypatch.setattr(assets, "hf_hub_download", download)
    section = SimpleNamespace(
        vae_checkpoint=tmp_path / "custom" / "vae" / "base.ckpt",
        diffusion_checkpoint=tmp_path / "custom" / "dit" / "base.pt",
    )
    config = SimpleNamespace(rule_guided_music=section)
    unused_root = tmp_path / "unused-default-root"

    result = download_required_checkpoints(
        unused_root, "dit-rotary-xl-8", backend="rule_guided_music", config=config,
    )

    assert section.vae_checkpoint.read_bytes() == b"vae"
    assert section.diffusion_checkpoint.read_bytes() == b"diffusion"
    assert set(result.values()) == {
        str(section.vae_checkpoint), str(section.diffusion_checkpoint),
    }
    assert not unused_root.exists()
    assert missing_checkpoints(
        unused_root, "dit-rotary-xl-8", backend="rule_guided_music", config=config,
    ) == []


def test_rule_guided_download_rejects_symlink_destination_before_fetch(
    tmp_path: Path, monkeypatch
) -> None:
    import arrietty.native_symbolic_assets as assets

    outside = _file(tmp_path / "outside.ckpt")
    linked = tmp_path / "linked.ckpt"
    try:
        linked.symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation is unavailable")
    config = SimpleNamespace(rule_guided_music=SimpleNamespace(
        vae_checkpoint=linked,
        diffusion_checkpoint=tmp_path / "diffusion.pt",
    ))
    called = []
    monkeypatch.setattr(assets, "hf_hub_download", lambda **kwargs: called.append(kwargs))

    with pytest.raises(RuntimeError, match="symlink checkpoint destination"):
        download_required_checkpoints(
            tmp_path / "unused", "dit-rotary-xl-8",
            backend="rule_guided_music", config=config,
        )
    assert called == []
    assert outside.read_bytes() == b"fixture"


def test_phraseldm_download_fails_before_network_without_weight_terms(
    tmp_path: Path, monkeypatch
) -> None:
    import arrietty.native_symbolic_assets as assets

    called = []
    monkeypatch.setattr(assets, "hf_hub_download", lambda **kwargs: called.append(kwargs))
    destination = tmp_path / "checkpoints"
    with pytest.raises(RuntimeError, match="publish no license metadata"):
        download_required_checkpoints(destination, "uncond", backend="phraseldm")
    assert called == []
    assert not destination.exists()


def test_deepafx_preflight_and_download_forward_exact_config_paths(
    tmp_path: Path, monkeypatch
) -> None:
    import arrietty.deepafx_assets as assets

    root = tmp_path / "deepafx"
    section = SimpleNamespace(
        source_path=root / "source",
        checkpoint_path=root / assets.CHECKPOINT_NAME,
        asset_manifest=root / assets.MANIFEST_NAME,
    )
    config = SimpleNamespace(
        deepafx_st=section,
        trainer=SimpleNamespace(auto_download_checkpoints=True),
    )
    missing_calls = []
    provision_calls = []
    monkeypatch.setattr(
        assets,
        "missing_deepafx_assets",
        lambda passed_root, **kwargs: missing_calls.append((passed_root, kwargs)) or ["source"],
    )
    monkeypatch.setattr(
        assets,
        "provision_deepafx_assets",
        lambda passed_root, **kwargs: provision_calls.append((passed_root, kwargs)) or {"root": str(passed_root)},
    )

    assert missing_checkpoints(
        root, "jamendo-autodiff", backend="deepafx_st", config=config,
    ) == ["source"]
    assert download_required_checkpoints(
        root, "jamendo-autodiff", backend="deepafx_st", config=config,
    ) == {"root": str(root)}
    expected = {
        "source_path": section.source_path,
        "checkpoint_path": section.checkpoint_path,
        "asset_manifest": section.asset_manifest,
    }
    assert missing_calls == [(root, expected)]
    assert provision_calls == [(root, expected)]


def test_deepafx_manual_preflight_preserves_explicit_consumer_verified_layout(
    tmp_path: Path, monkeypatch
) -> None:
    import arrietty.deepafx_assets as assets

    config = SimpleNamespace(
        trainer=SimpleNamespace(auto_download_checkpoints=False),
        deepafx_st=SimpleNamespace(
            source_path=tmp_path / "expert" / "source",
            checkpoint_path=tmp_path / "expert" / assets.CHECKPOINT_NAME,
            asset_manifest=tmp_path / "expert" / "provenance.json",
        ),
    )
    monkeypatch.setattr(
        assets, "missing_deepafx_assets", lambda *_args, **_kwargs: pytest.fail("canonical verifier"),
    )

    assert missing_checkpoints(
        tmp_path / "managed", "jamendo-autodiff", backend="deepafx_st", config=config,
    ) == []


def test_deepafx_download_requires_loaded_config_before_provision(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="requires the loaded config"):
        download_required_checkpoints(
            tmp_path / "deepafx", "jamendo-autodiff", backend="deepafx_st",
        )
    assert not (tmp_path / "deepafx").exists()


def test_tria_preflight_and_download_use_variant_scoped_canonical_paths(
    tmp_path: Path, monkeypatch
) -> None:
    import arrietty.tria_assets as assets

    variant = "tria-distilled-tiny-fsl"
    root = tmp_path / "tria"
    variant_root = root / variant
    source, checkpoint, dac, _ = assets.canonical_paths(variant_root, variant)
    config = SimpleNamespace(
        trainer=SimpleNamespace(auto_download_checkpoints=True, model_variant=variant),
        tria=SimpleNamespace(source_dir=source, checkpoint_path=checkpoint, dac_path=dac),
    )
    missing_calls, provision_calls = [], []
    monkeypatch.setattr(assets, "missing_tria_assets",
                        lambda passed_root, **kwargs: missing_calls.append((passed_root, kwargs)) or ["model"])
    monkeypatch.setattr(assets, "provision_tria_assets",
                        lambda passed_root, **kwargs: provision_calls.append((passed_root, kwargs)) or {"root": str(passed_root)})
    expected = {"model_variant": variant, "source_dir": source,
                "checkpoint_path": checkpoint, "dac_path": dac}
    assert missing_checkpoints(root, variant, backend="tria", config=config) == ["model"]
    assert download_required_checkpoints(root, variant, backend="tria", config=config) == {"root": str(variant_root)}
    assert missing_calls == [(variant_root, expected)]
    assert provision_calls == [(variant_root, expected)]


def test_midigpt_preflight_and_download_use_variant_scoped_canonical_paths(
    tmp_path: Path, monkeypatch
) -> None:
    import arrietty.midigpt_assets as assets

    variant = "midigpt-yellow-medium"
    root = tmp_path / "midigpt"
    variant_root = root / variant
    source, checkpoint, _ = assets.canonical_paths(variant_root, variant)
    config = SimpleNamespace(
        trainer=SimpleNamespace(auto_download_checkpoints=True, model_variant=variant),
        midigpt=SimpleNamespace(source_dir=variant_root, checkpoint_path=checkpoint),
    )
    missing_calls, provision_calls = [], []
    monkeypatch.setattr(assets, "missing_midigpt_assets",
                        lambda passed_root, **kwargs: missing_calls.append((passed_root, kwargs)) or ["model"])
    monkeypatch.setattr(assets, "provision_midigpt_assets",
                        lambda passed_root, **kwargs: provision_calls.append((passed_root, kwargs)) or {"root": str(passed_root)})
    expected = {"variant": variant, "source_dir": source, "checkpoint_path": checkpoint}
    assert missing_checkpoints(root, variant, backend="midigpt", config=config) == ["model"]
    assert download_required_checkpoints(root, variant, backend="midigpt", config=config) == {"root": str(variant_root)}
    assert missing_calls == [(variant_root, expected)]
    assert provision_calls == [(variant_root, expected)]


def test_every_declared_matrix_variant_has_a_controlled_checkpoint_result(tmp_path: Path) -> None:
    pairs = {(row["backend"], row["variant"]) for row in build_inventory(Path.cwd())["rows"]}
    assert len(pairs) >= 275
    for backend, variant in sorted(pairs):
        if (backend, variant) == ("fluxmusic", "biggiant"):
            with pytest.raises(ConfigError, match="FluxMusic biggiant is unavailable"):
                missing_checkpoints(tmp_path, variant, backend=backend)
            continue
        result = missing_checkpoints(tmp_path, variant, backend=backend)
        assert isinstance(result, list), (backend, variant, result)
        assert all(isinstance(item, str) and item for item in result), (backend, variant, result)


def test_config_consumers_forward_loaded_config_to_checkpoint_preflight(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    from arrietty import api_config_files, cli, production_preflight
    from arrietty.contracts import ProjectPaths

    config_path = tmp_path / "config.yaml"
    config_path.write_text("fixture", encoding="utf-8")
    config = SimpleNamespace(
        project_name="native-route",
        source_path=config_path,
        output_dir=tmp_path / "output",
        dataset=SimpleNamespace(manifest_csv=None, dataset_json=None),
        trainer=SimpleNamespace(
            backend="ezaudio",
            model_variant="s3_l",
            checkpoints_dir=tmp_path / "unused",
            vendor_repo=None,
        ),
        ezaudio=SimpleNamespace(),
    )
    seen = []
    downloaded_with = []

    def record(*_args, **kwargs):
        seen.append(kwargs.get("config"))
        return []

    monkeypatch.setattr(cli, "load_run_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(cli, "missing_checkpoints", record)
    monkeypatch.setattr(
        cli, "download_required_checkpoints",
        lambda *_args, **kwargs: downloaded_with.append(kwargs.get("config")) or {},
    )
    monkeypatch.setattr("arrietty.runtime_assets.download_runtime_assets", lambda _config: {})
    cli.download_checkpoints_command(str(config_path))
    capsys.readouterr()

    monkeypatch.setattr(api_config_files, "_config_paths", lambda _paths: [config_path])
    monkeypatch.setattr(api_config_files, "load_project_config", lambda *_args: config)
    monkeypatch.setattr(api_config_files, "missing_checkpoints", record)
    paths = ProjectPaths(
        root=tmp_path,
        configs=tmp_path,
        graph_configs=tmp_path / "graphs",
        docs=tmp_path / "docs",
        src=tmp_path / "src",
        web=tmp_path / "web",
        examples=tmp_path / "examples",
    )
    assert api_config_files.list_config_payloads(paths)[0]["missing_checkpoints"] == []

    monkeypatch.setattr(production_preflight, "missing_checkpoints", record)
    monkeypatch.setattr(production_preflight, "production_spec", lambda _backend: SimpleNamespace(
        python=f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
        imports=(), sampling="full", notes=(), commercial="eligible",
    ))
    report = production_preflight.production_report(config)
    assert next(check for check in report["checks"] if check["name"] == "checkpoints")["ok"]
    assert seen == [config, config, config, config]
    assert downloaded_with == [config]
