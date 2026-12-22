from __future__ import annotations

from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

from arrietty import checkpoints
from arrietty.config_base import ConfigError
from arrietty.config_diffsinger import (
    DIFFSINGER_ASSET_FILENAMES,
    DiffSingerConfig,
    managed_diffsinger_assets,
    validate_diffsinger_config,
)
from arrietty.diffsinger_source import managed_source_dir
from arrietty.model_backends import diffsinger as backend


def _config(tmp_path: Path, *, auto: bool = True, section: DiffSingerConfig | None = None):
    return SimpleNamespace(
        run_mode="generate",
        trainer=SimpleNamespace(
            auto_download_checkpoints=auto,
            checkpoints_dir=tmp_path / "checkpoints" / "diffsinger",
            model_variant="opencpop-midi-b-e2e",
            gradient_accumulation=1,
            precision="fp32",
        ),
        diffsinger=section or DiffSingerConfig(input_json=tmp_path / "input.json"),
    )


@pytest.fixture(autouse=True)
def _offline_source_publisher(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(checkpoints, "publish_diffsinger_source", lambda root: {"source_root": str(root)})
    monkeypatch.setattr(checkpoints, "verify_diffsinger_source", lambda root: {"root": str(root)})


def test_cold_config_resolves_managed_four_file_layout(tmp_path: Path) -> None:
    config = _config(tmp_path)
    validate_diffsinger_config(config)
    expected = managed_diffsinger_assets(config.trainer.checkpoints_dir)
    assert {key: getattr(config.diffsinger, key) for key in expected} == expected
    assert config.diffsinger.source_dir == managed_source_dir(config.trainer.checkpoints_dir)
    assert checkpoints.missing_checkpoints(
        config.trainer.checkpoints_dir,
        config.trainer.model_variant,
        backend="diffsinger",
        config=config,
    ) == list(DIFFSINGER_ASSET_FILENAMES.values())


def test_checkpoint_dispatch_publishes_canonical_root_and_preserves_resolved_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    validate_diffsinger_config(config)
    called: list[Path] = []
    monkeypatch.setattr(
        checkpoints,
        "publish_diffsinger_assets",
        lambda root: called.append(Path(root)) or {"root": str(root), "publication_nonce": "fixture"},
    )
    result = checkpoints.download_required_checkpoints(
        config.trainer.checkpoints_dir,
        config.trainer.model_variant,
        backend="diffsinger",
        config=config,
    )
    assert called == [next(iter(managed_diffsinger_assets(config.trainer.checkpoints_dir).values())).parent]
    assert result["publication_nonce"] == "fixture"
    assert config.diffsinger.vocoder_checkpoint.name == "vocoder.ckpt"


def test_explicit_paths_take_precedence_and_are_not_auto_rewritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit_root = tmp_path / "expert"
    explicit_root.mkdir()
    paths = {key: explicit_root / filename for key, filename in DIFFSINGER_ASSET_FILENAMES.items()}
    for path in paths.values():
        path.write_bytes(b"explicit")
    explicit_source = tmp_path / "source"
    explicit_source.mkdir()
    section = DiffSingerConfig(
        source_dir=explicit_source,
        input_json=tmp_path / "input.json",
        **paths,
    )
    config = _config(tmp_path, section=section)
    validate_diffsinger_config(config)
    assert {key: getattr(section, key) for key in paths} == paths
    assert section.source_dir == explicit_source
    assert checkpoints.missing_checkpoints(
        config.trainer.checkpoints_dir,
        config.trainer.model_variant,
        backend="diffsinger",
        config=config,
    ) == []
    monkeypatch.setattr(
        checkpoints,
        "publish_diffsinger_source",
        lambda _root: pytest.fail("explicit source must not invoke the publisher"),
    )
    monkeypatch.setattr(
        checkpoints,
        "publish_diffsinger_assets",
        lambda _root: pytest.fail("explicit assets must not invoke the publisher"),
    )
    assert checkpoints.download_required_checkpoints(
        config.trainer.checkpoints_dir,
        config.trainer.model_variant,
        backend="diffsinger",
        config=config,
    ) == {}


def test_missing_explicit_source_is_rejected_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit_root = tmp_path / "expert"
    explicit_root.mkdir()
    paths = {key: explicit_root / filename for key, filename in DIFFSINGER_ASSET_FILENAMES.items()}
    for path in paths.values():
        path.write_bytes(b"explicit")
    section = DiffSingerConfig(
        source_dir=tmp_path / "missing-source",
        input_json=tmp_path / "input.json",
        **paths,
    )
    config = _config(tmp_path, section=section)
    validate_diffsinger_config(config)
    assert checkpoints.missing_checkpoints(
        config.trainer.checkpoints_dir,
        config.trainer.model_variant,
        backend="diffsinger",
        config=config,
    ) == ["source_dir"]
    monkeypatch.setattr(
        checkpoints,
        "publish_diffsinger_source",
        lambda _root: pytest.fail("missing explicit source must fail before publication"),
    )
    with pytest.raises(RuntimeError, match="source_dir"):
        checkpoints.download_required_checkpoints(
            config.trainer.checkpoints_dir,
            config.trainer.model_variant,
            backend="diffsinger",
            config=config,
        )


def test_mixed_explicit_and_managed_paths_publish_managed_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit = tmp_path / "expert" / "acoustic.ckpt"
    explicit.parent.mkdir()
    explicit.write_bytes(b"explicit")
    section = DiffSingerConfig(
        input_json=tmp_path / "input.json",
        acoustic_checkpoint=explicit,
    )
    config = _config(tmp_path, section=section)
    validate_diffsinger_config(config)
    managed = managed_diffsinger_assets(config.trainer.checkpoints_dir)
    called: list[Path] = []
    monkeypatch.setattr(
        checkpoints, "publish_diffsinger_assets",
        lambda root: called.append(Path(root)) or {"root": str(root)},
    )
    checkpoints.download_required_checkpoints(
        config.trainer.checkpoints_dir, config.trainer.model_variant,
        backend="diffsinger", config=config,
    )
    assert section.acoustic_checkpoint == explicit
    assert called == [next(iter(managed.values())).parent]


def test_missing_explicit_path_is_rejected_without_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit_source = tmp_path / "source"
    explicit_source.mkdir()
    section = DiffSingerConfig(
        source_dir=explicit_source, input_json=tmp_path / "input.json",
        acoustic_checkpoint=tmp_path / "missing.ckpt",
    )
    config = _config(tmp_path, section=section)
    validate_diffsinger_config(config)
    monkeypatch.setattr(
        checkpoints, "publish_diffsinger_assets",
        lambda _root: pytest.fail("missing explicit path must fail before publication"),
    )
    with pytest.raises(RuntimeError, match="acoustic_checkpoint"):
        checkpoints.download_required_checkpoints(
            config.trainer.checkpoints_dir, config.trainer.model_variant,
            backend="diffsinger", config=config,
        )


def test_cold_dispatch_uses_private_container_below_normal_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    validate_diffsinger_config(config)
    config.trainer.checkpoints_dir.mkdir(parents=True, mode=0o755)
    config.trainer.checkpoints_dir.chmod(0o755)
    seen: list[Path] = []

    def fake_publish(root: Path):
        root = Path(root)
        seen.append(root)
        assert stat.S_IMODE(root.parent.stat().st_mode) == 0o700
        return {"root": str(root)}

    monkeypatch.setattr(checkpoints, "publish_diffsinger_assets", fake_publish)
    checkpoints.download_required_checkpoints(
        config.trainer.checkpoints_dir, config.trainer.model_variant,
        backend="diffsinger", config=config,
    )
    expected_root = next(iter(managed_diffsinger_assets(config.trainer.checkpoints_dir).values())).parent
    assert seen == [expected_root]


def test_manual_mode_requires_all_resolved_files(tmp_path: Path) -> None:
    config = _config(tmp_path, auto=False)
    with pytest.raises(ConfigError, match="existing local file"):
        validate_diffsinger_config(config)


def test_backend_surface_defaults_to_managed_publication() -> None:
    assert checkpoints.auto_download_supported("diffsinger")
    assert backend.ASSET_DOWNLOAD_DEFAULT is True
    fields = backend.build_node_definitions(Path("."), {})[backend.RUNTIME_NODE_TYPE]["fields"]
    auto = next(field for field in fields if field["key"] == "auto_download_checkpoints")
    assert auto["default"] is True


def test_generated_graph_uses_custom_managed_checkpoint_root(tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(tmp_path, "diffsinger")
    custom = tmp_path / "custom-checkpoints"
    next(node for node in graph["nodes"] if node["id"] == "model")["params"]["checkpoints_dir"] = str(custom)
    data = next(node for node in graph["nodes"] if node["id"] == "data")
    assert all(data["params"][key] == "" for key in DIFFSINGER_ASSET_FILENAMES)
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.trainer.checkpoints_dir == custom
    assert {
        key: getattr(config.diffsinger, key) for key in DIFFSINGER_ASSET_FILENAMES
    } == managed_diffsinger_assets(custom)
