from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty import ezaudio_assets as assets


def _pin(data: bytes) -> tuple[int, str]:
    return len(data), hashlib.sha256(data).hexdigest()


def _fixture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[tuple[str, str], Path]:
    payloads = {
        "README.md": b"terms",
        "ckpts/ezaudio-l.yml": b"model",
        "ckpts/s3/ezaudio_s3_l.pt": b"weights",
        "ckpts/vae/1m.pt": b"vae",
        "ckpts/vae/config.json": b"vae-config",
    }
    text = {"README.md": b"apache", "config.json": b"{}", "tokenizer_config.json": b"{}",
            "spiece.model": b"spiece", "model.safetensors": b"t5"}
    monkeypatch.setattr(assets, "OPEN_PINS", {name: _pin(data) for name, data in payloads.items()})
    monkeypatch.setitem(assets.VARIANT_FILES, "s3_l", {
        "model_checkpoint": "ckpts/s3/ezaudio_s3_l.pt", "model_config": "ckpts/ezaudio-l.yml"})
    monkeypatch.setattr(assets, "TEXT_PINS", {"s3_l": {name: _pin(data) for name, data in text.items()}})
    cache: dict[tuple[str, str], Path] = {}
    for repo, values in ((assets.OPEN_REPO, payloads), (assets.TEXT_REPOS["s3_l"], text)):
        for name, data in values.items():
            path = tmp_path / "cache" / repo.replace("/", "_") / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            cache[(repo, name)] = path
    monkeypatch.setattr(assets, "hf_hub_download", lambda *, repo_id, filename, **_: str(cache[(repo_id, filename)]))
    return cache


def test_download_publishes_exact_snapshot_and_reuses_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fixture(monkeypatch, tmp_path)
    rename = assets._rename_noreplace

    def publish(stage: Path, target: Path) -> None:
        assert assets.verify_ezaudio_assets(stage, "s3_l")["model_checkpoint"].read_bytes() == b"weights"
        rename(stage, target)

    monkeypatch.setattr(assets, "_rename_noreplace", publish)
    result = assets.download_ezaudio_assets(tmp_path / "checkpoints", "s3_l")
    root = tmp_path / "checkpoints" / "s3_l"
    assert Path(result["model_checkpoint"]).read_bytes() == b"weights"
    record = json.loads((root / assets.PROVENANCE).read_text(encoding="utf-8"))
    assert record["opensound_revision"] == assets.OPEN_REVISION
    assert record["text_revision"] == assets.TEXT_REVISIONS["s3_l"]
    assert len(record["publication_nonce"]) == 32
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_: pytest.fail("valid assets must be reused"))
    assert assets.download_ezaudio_assets(tmp_path / "checkpoints", "s3_l")["text_encoder_snapshot"] == str(root / "flan-t5-large")


def test_published_text_inventory_is_consumed_by_training_assets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from arrietty.training import ezaudio as training

    _fixture(monkeypatch, tmp_path)
    published = assets.download_ezaudio_assets(tmp_path / "checkpoints", "s3_l")
    root = tmp_path / "checkpoints" / "s3_l"
    monkeypatch.setattr(training, "verify_source_dir", lambda path: path)
    monkeypatch.setattr(training, "RELEASE_ASSETS", {"s3_l": {
        "model_checkpoint": _pin(b"weights"), "model_config": _pin(b"model"),
    }})
    monkeypatch.setattr(training, "SHARED_ASSETS", {
        "vae_checkpoint": _pin(b"vae"), "vae_config": _pin(b"vae-config"),
    })
    monkeypatch.setattr(training, "TEXT_RELEASE_FILES", {
        "s3_l": {"model.safetensors": _pin(b"t5")},
    })
    monkeypatch.setattr(training, "TEXT_TOKENIZER", _pin(b"spiece"))
    section = SimpleNamespace(
        source_dir=tmp_path / "source",
        **published,
    )
    config = SimpleNamespace(
        trainer=SimpleNamespace(model_variant="s3_l", auto_download_checkpoints=True),
        ezaudio=section,
    )

    verified = training._assets(config)
    assert verified["text"] == root / "flan-t5-large"


def test_download_refuses_invalid_existing_and_linked_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fixture(monkeypatch, tmp_path)
    root = tmp_path / "checkpoints" / "s3_l"
    root.mkdir(parents=True)
    (root / "foreign.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="incomplete or invalid"):
        assets.download_ezaudio_assets(tmp_path / "checkpoints", "s3_l")
    assert (root / "foreign.txt").read_text(encoding="utf-8") == "keep"


def test_download_preserves_concurrent_foreign_target(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fixture(monkeypatch, tmp_path)
    target = tmp_path / "checkpoints" / "s3_l"

    def race(stage: Path, destination: Path) -> None:
        destination.mkdir()
        (destination / "foreign.txt").write_text("keep", encoding="utf-8")
        raise FileExistsError(destination)

    monkeypatch.setattr(assets, "_rename_noreplace", race)
    with pytest.raises(FileExistsError):
        assets.download_ezaudio_assets(tmp_path / "checkpoints", "s3_l")
    assert (target / "foreign.txt").read_text(encoding="utf-8") == "keep"
    assert not list(target.parent.glob(".*.partial"))


@pytest.mark.skipif(os.name == "nt", reason="open directory descriptor replacement contract is POSIX-specific")
def test_download_preserves_substituted_staging_directory_even_with_copied_nonce(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fixture(monkeypatch, tmp_path)
    original = assets._copy_pinned
    replaced: list[Path] = []

    def substitute(*args, **kwargs) -> None:
        destination = Path(args[4])
        stage = next(parent for parent in destination.parents if parent.name.endswith(".partial"))
        if not replaced:
            marker_record = json.loads((stage / assets.PROVENANCE).read_text(encoding="utf-8"))
            shutil.rmtree(stage)
            stage.mkdir()
            (stage / assets.PROVENANCE).write_text(json.dumps(marker_record), encoding="utf-8")
            (stage / "foreign.txt").write_text("keep", encoding="utf-8")
            replaced.append(stage)
            raise RuntimeError("injected replacement")
        original(*args, **kwargs)

    monkeypatch.setattr(assets, "_copy_pinned", substitute)
    with pytest.raises(RuntimeError, match="unowned EzAudio staging path"):
        assets.download_ezaudio_assets(tmp_path / "checkpoints", "s3_l")
    assert (replaced[0] / "foreign.txt").read_text(encoding="utf-8") == "keep"


def test_download_rejects_unexpected_staged_inventory_before_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fixture(monkeypatch, tmp_path)
    write_json = assets._write_json_fsync
    staged: list[Path] = []

    def inject(path: Path, payload: dict) -> None:
        write_json(path, payload)
        if payload.get("files"):
            (path.parent / "foreign.bin").write_bytes(b"foreign")
            staged.append(path.parent)

    monkeypatch.setattr(assets, "_write_json_fsync", inject)
    monkeypatch.setattr(assets, "_rename_noreplace", lambda *_: pytest.fail("invalid stage was published"))
    with pytest.raises(RuntimeError, match="published file inventory mismatch"):
        assets.download_ezaudio_assets(tmp_path / "checkpoints", "s3_l")
    assert staged and (staged[0] / "foreign.bin").read_bytes() == b"foreign"
    assert not (tmp_path / "checkpoints" / "s3_l").exists()


def test_initial_marker_failure_removes_only_owned_empty_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(
        assets,
        "_write_json_fsync",
        lambda *_: (_ for _ in ()).throw(OSError("marker write failed")),
    )
    with pytest.raises(OSError, match="marker write failed"):
        assets.download_ezaudio_assets(tmp_path / "checkpoints", "s3_l")
    assert not list((tmp_path / "checkpoints").glob(".*.partial"))


def test_verifier_rejects_linked_provenance_and_alternate_weight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fixture(monkeypatch, tmp_path)
    assets.download_ezaudio_assets(tmp_path / "checkpoints", "s3_l")
    root = tmp_path / "checkpoints" / "s3_l"
    (root / "model.bin").write_bytes(b"alternate")
    with pytest.raises(RuntimeError, match="published file inventory mismatch"):
        assets.verify_ezaudio_assets(root, "s3_l")
    (root / "model.bin").unlink()
    provenance = root / assets.PROVENANCE
    external = tmp_path / "foreign-provenance.json"
    external.write_bytes(provenance.read_bytes())
    provenance.unlink()
    try:
        provenance.symlink_to(external)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(RuntimeError, match="provenance is missing"):
        assets.verify_ezaudio_assets(root, "s3_l")


def test_download_accepts_valid_huggingface_cache_symlink(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache = _fixture(monkeypatch, tmp_path)
    links: dict[tuple[str, str], Path] = {}
    for key, blob in cache.items():
        link = tmp_path / "snapshot" / key[0].replace("/", "_") / key[1]
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(blob)
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")
        links[key] = link
    monkeypatch.setattr(
        assets,
        "hf_hub_download",
        lambda *, repo_id, filename, **_: str(links[(repo_id, filename)]),
    )
    result = assets.download_ezaudio_assets(tmp_path / "checkpoints", "s3_l")
    assert Path(result["model_checkpoint"]).read_bytes() == b"weights"


def test_download_rejects_bad_cache_hash_and_cleans_owned_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache = _fixture(monkeypatch, tmp_path)
    cache[(assets.OPEN_REPO, "ckpts/ezaudio-l.yml")].write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="Pinned EzAudio download mismatch"):
        assets.download_ezaudio_assets(tmp_path / "checkpoints", "s3_l")
    assert not list((tmp_path / "checkpoints").glob(".*.partial"))
    assert not (tmp_path / "checkpoints" / "s3_l").exists()


def test_variants_have_distinct_complete_model_and_text_inventories(tmp_path: Path) -> None:
    assert set(assets.VARIANT_FILES) == {"s3_l", "s3_xl"}
    for variant in ("s3_l", "s3_xl"):
        layout = assets._layout(variant)
        assert layout["model_checkpoint"][0] == assets.VARIANT_FILES[variant]["model_checkpoint"]
        assert layout["model_config"][0] == assets.VARIANT_FILES[variant]["model_config"]
        assert layout["vae_checkpoint"][0] == assets.SHARED_FILES["vae_checkpoint"]
        assert layout["terms:README.md"][0] == "terms/README.md"
        assert sum(key.startswith("text:") for key in layout) == len(assets.TEXT_PINS[variant])
    with pytest.raises(RuntimeError, match="Unsupported EzAudio variant"):
        assets.download_ezaudio_assets(tmp_path / "checkpoints", "unknown")
    assert not (tmp_path / "checkpoints").exists()


def test_bundled_source_matches_exact_manifest_and_preserves_upstream_identities() -> None:
    root = assets.bundled_source_dir()
    manifest = json.loads((root / "UPSTREAM_MANIFEST.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == len(assets.SOURCE_PINS) == 56
    modified = {
        name: row for name, row in manifest["files"].items()
        if row.get("upstream_sha256", row["sha256"]) != row["sha256"]
    }
    assert len(modified) == 19
    assert manifest["redistribution_modifications"]["files"] == sorted(modified)
    assert manifest["redistribution_modifications"]["scope"] == "comments_and_documentation_strings"
    assert modified["src/modules/dac/nn/layers.py"]["upstream_sha256"] == (
        "ec2649649d787b166a138d5ad9dcd585aeabbcd93670771b30cbbbab731c4b63"
    )
    assert modified["src/models/conditioners.py"]["upstream_sha256"] == (
        "dc51dd27f146d7538acf7a70f4f9a36272f6d06ef51b2f7e94748e3fc12f32c8"
    )
    assert modified["src/modules/stable_vae/models/nn/layers.py"]["upstream_sha256"] == (
        "ec2649649d787b166a138d5ad9dcd585aeabbcd93670771b30cbbbab731c4b63"
    )
    assert modified["src/modules/stable_vae/models/factory.py"]["upstream_sha256"] == (
        "7409b3f4b790d82e838344dff531f2e2399eeea8139297d9b325f878b415f44a"
    )
    assert all(row["upstream_sha256"] != row["sha256"] for row in modified.values())


def test_source_verifier_rejects_modified_bundled_code(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = tmp_path / "source"
    source = root / "src/models/conditioners.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"reviewed")
    monkeypatch.setattr(assets, "SOURCE_PINS", {"src/models/conditioners.py": _pin(b"reviewed")})
    manifest = root / "UPSTREAM_MANIFEST.json"
    manifest.write_text(json.dumps({
        "commit": assets.SOURCE_COMMIT,
        "files": {"src/models/conditioners.py": {
            "bytes": len(b"reviewed"), "sha256": hashlib.sha256(b"reviewed").hexdigest()}},
    }), encoding="utf-8")
    (root / "__init__.py").write_text("", encoding="utf-8")
    (root / "UPSTREAM_NOTICE.md").write_text("notice", encoding="utf-8")
    monkeypatch.setattr(assets, "SOURCE_MANIFEST_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest())
    assert assets.verify_source_dir(root) == root
    source.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="source mismatch"):
        assets.verify_source_dir(root)
    source.write_bytes(b"reviewed")
    external = tmp_path / "external.py"
    external.write_text("foreign", encoding="utf-8")
    try:
        (root / "linked.py").symlink_to(external)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(RuntimeError, match="linked path"):
        assets.verify_source_dir(root)


def test_source_verifier_allows_only_caches_backed_by_verified_python(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    root = tmp_path / "source"
    source = root / "src/models/conditioners.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"reviewed")
    monkeypatch.setattr(assets, "SOURCE_PINS", {"src/models/conditioners.py": _pin(b"reviewed")})
    manifest = root / "UPSTREAM_MANIFEST.json"
    manifest.write_text(json.dumps({
        "commit": assets.SOURCE_COMMIT,
        "files": {"src/models/conditioners.py": {
            "bytes": len(b"reviewed"), "sha256": hashlib.sha256(b"reviewed").hexdigest()}},
    }), encoding="utf-8")
    (root / "__init__.py").write_text("", encoding="utf-8")
    (root / "UPSTREAM_NOTICE.md").write_text("notice", encoding="utf-8")
    monkeypatch.setattr(assets, "SOURCE_MANIFEST_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest())

    cache = source.parent / "__pycache__"
    cache.mkdir()
    (cache / "conditioners.cpython-311.pyc").write_bytes(b"ordinary installed cache")
    assert assets.verify_source_dir(root) == root

    (cache / "unverified.cpython-311.pyc").write_bytes(b"foreign cache")
    with pytest.raises(RuntimeError, match="unexpected file inventory"):
        assets.verify_source_dir(root)
