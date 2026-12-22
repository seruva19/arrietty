from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import zipfile
from pathlib import Path

import pytest

from arrietty import ddsp_svc_assets as assets

VARIANT = "ddsp-svc-5.0"


def _pin(data: bytes) -> tuple[int, str]:
    return len(data), hashlib.sha256(data).hexdigest()


def _fixture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, bytes]:
    cascade = b"cascade-release"
    contentvec = b"contentvec-release"
    config = b'{"model_type":"hubert"}'
    archive_io = io.BytesIO()
    with zipfile.ZipFile(archive_io, "w") as bundle:
        bundle.writestr("nsf_hifigan/model", b"vocoder-release")
        bundle.writestr("nsf_hifigan/config.json", b'{"sampling_rate":44100}')
        bundle.writestr("nsf_hifigan/NOTICE.txt", b"CC BY-NC-SA 4.0")
    archive = archive_io.getvalue()
    monkeypatch.setattr(assets, "CASCADE_PIN", _pin(cascade))
    monkeypatch.setattr(assets, "VOCODER_PIN", _pin(archive))
    monkeypatch.setattr(assets, "CONTENTVEC_WEIGHTS", ("pytorch_model.bin", *_pin(contentvec)))
    monkeypatch.setattr(assets, "CONTENTVEC_CONFIG_PIN", ("config.json", *_pin(config)))

    def download_url(url: str, destination: Path) -> None:
        destination.write_bytes(cascade if url == assets.CASCADE_URL else archive)

    def download_hf(pin: tuple[str, int, str], destination: Path) -> None:
        destination.write_bytes(contentvec if pin[0] == "pytorch_model.bin" else config)
        assets._check(destination, pin[1], pin[2], pin[0])

    def convert(cascade_source, vocoder_source, contentvec_source, output: Path) -> dict[str, int]:
        assert cascade_source.read() == cascade
        assert vocoder_source.read() == b"vocoder-release"
        assert contentvec_source.read() == contentvec
        for name, data in ((assets.CASCADE_SAFETENSORS, b"safe-cascade"),
                           (assets.VOCODER_SAFETENSORS, b"safe-vocoder"),
                           (assets.CONTENTVEC_SAFETENSORS, b"safe-contentvec")):
            output.joinpath(name).write_bytes(data)
        return {"cascade": 3, "vocoder": 5, "contentvec": 7}

    monkeypatch.setattr(assets, "_download_url", download_url)
    monkeypatch.setattr(assets, "_download_hf", download_hf)
    monkeypatch.setattr(assets, "_convert_inputs", convert)
    return {"cascade": cascade, "archive": archive, "contentvec": contentvec, "config": config}


def test_exact_snapshot_is_published_and_reused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fixture(monkeypatch, tmp_path)
    result = assets.download_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT)
    root = Path(result["variant_dir"])
    record = json.loads((root / assets.PROVENANCE).read_text(encoding="utf-8"))
    assert record["sources"] == assets._sources()
    assert record["tensors"] == {"cascade": 3, "vocoder": 5, "contentvec": 7}
    assert set(record["files"]) == set(assets.FILES[:-1])
    assert record["terms_evidence"] == assets.VOCODER_NOTICE
    monkeypatch.setattr(assets, "_download_url", lambda *_: pytest.fail("valid assets must be reused"))
    assert assets.download_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT)["variant_dir"] == str(root)
    assert assets.missing_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT) == []
    (root / assets.CASCADE_SAFETENSORS).write_bytes(b"tampered")
    assert "exact published inventory" in assets.missing_ddsp_svc_checkpoints(
        tmp_path / "checkpoints", VARIANT,
    )[0]


def test_raw_digest_failure_precedes_pickle_conversion_and_cleans_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(assets, "_download_url", lambda _url, destination: destination.write_bytes(b"wrong"))
    monkeypatch.setattr(assets, "_convert_inputs", lambda *_: pytest.fail("unverified pickle was converted"))
    with pytest.raises(RuntimeError, match="Pinned DDSP-SVC input mismatch"):
        assets.download_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT)
    assert not list((tmp_path / "checkpoints").glob(".*.partial"))


def test_legitimate_huggingface_snapshot_symlink_resolves_to_verified_blob(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    hub = pytest.importorskip("huggingface_hub")
    payload = b"verified-cache-blob"
    pin = ("config.json", *_pin(payload))
    blob = tmp_path / "blobs" / pin[2]
    blob.parent.mkdir()
    blob.write_bytes(payload)
    snapshot = tmp_path / "snapshots" / "revision" / "config.json"
    snapshot.parent.mkdir(parents=True)
    try:
        snapshot.symlink_to(blob)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    monkeypatch.setattr(hub, "hf_hub_download", lambda **_: str(snapshot))
    destination = tmp_path / "owned" / "config.json"
    assets._download_hf(pin, destination)
    assert destination.read_bytes() == payload and not destination.is_symlink()


def test_invalid_existing_root_is_preserved(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fixture(monkeypatch, tmp_path)
    root = tmp_path / "checkpoints" / VARIANT
    root.mkdir(parents=True)
    (root / "foreign").write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="provenance"):
        assets.download_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT)
    assert (root / "foreign").read_text(encoding="utf-8") == "keep"


def test_concurrent_foreign_target_is_not_replaced(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fixture(monkeypatch, tmp_path)
    target = tmp_path / "checkpoints" / VARIANT

    def race(_parent_fd: int | None, _stage: Path, destination: Path) -> None:
        destination.mkdir()
        (destination / "foreign").write_text("keep", encoding="utf-8")
        raise FileExistsError(destination)

    monkeypatch.setattr(assets, "_rename_noreplace", race)
    with pytest.raises(FileExistsError):
        assets.download_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT)
    assert (target / "foreign").read_text(encoding="utf-8") == "keep"


@pytest.mark.skipif(os.name == "nt", reason="held directory descriptor contract is POSIX-specific")
def test_substituted_stage_with_copied_nonce_is_preserved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    original = assets._download_url
    replaced: list[Path] = []

    def substitute(url: str, destination: Path) -> None:
        stage = next(parent for parent in destination.parents if parent.name.endswith(".partial"))
        marker = json.loads((stage / assets.STAGE_MARKER).read_text(encoding="utf-8"))
        shutil.rmtree(stage)
        stage.mkdir()
        (stage / assets.STAGE_MARKER).write_text(json.dumps(marker), encoding="utf-8")
        (stage / "foreign").write_text("keep", encoding="utf-8")
        replaced.append(stage)
        raise RuntimeError("injected substitution")

    monkeypatch.setattr(assets, "_download_url", substitute)
    with pytest.raises(RuntimeError, match="unowned DDSP-SVC staging"):
        assets.download_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT)
    assert replaced and (replaced[0] / "foreign").read_text(encoding="utf-8") == "keep"
    monkeypatch.setattr(assets, "_download_url", original)


def test_marker_failure_removes_only_empty_owned_stage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(assets, "_write_json", lambda *_: (_ for _ in ()).throw(OSError("marker failure")))
    with pytest.raises(OSError, match="marker failure"):
        assets.download_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT)
    assert not list((tmp_path / "checkpoints").glob(".*.partial"))


def test_post_hash_input_swap_is_rejected_and_preserved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    revalidate = assets._revalidate_open_path
    swapped: list[Path] = []

    def swap(handle, path: Path, label: str) -> None:
        if label == "cascade" and not swapped:
            path.unlink()
            path.write_bytes(b"foreign replacement")
            swapped.append(path)
        revalidate(handle, path, label)

    monkeypatch.setattr(assets, "_revalidate_open_path", swap)
    with pytest.raises(RuntimeError, match="changed before conversion"):
        assets.download_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT)
    assert swapped and swapped[0].read_bytes() == b"foreign replacement"
    assert not (tmp_path / "checkpoints" / VARIANT).exists()


@pytest.mark.skipif(os.name == "nt", reason="held parent directory descriptor contract is POSIX-specific")
def test_parent_substitution_preserves_replacement_and_original_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    verify = assets._verify_target
    moved: list[Path] = []

    def substitute(target: Path, variant: str):
        result = verify(target, variant)
        if target.name.endswith(".partial") and not moved:
            parent = target.parent
            displaced = tmp_path / "original-checkpoints"
            parent.rename(displaced)
            parent.mkdir()
            (parent / "foreign").write_text("keep", encoding="utf-8")
            moved.append(displaced / target.name)
        return result

    monkeypatch.setattr(assets, "_verify_target", substitute)
    with pytest.raises(RuntimeError, match="publication parent changed"):
        assets.download_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT)
    assert (tmp_path / "checkpoints" / "foreign").read_text(encoding="utf-8") == "keep"
    assert moved and moved[0].is_dir()


def test_linked_ancestor_is_rejected_before_hashing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fixture(monkeypatch, tmp_path)
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    try:
        linked.symlink_to(real, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    monkeypatch.setattr(assets, "_sha256", lambda *_: pytest.fail("linked foreign content was hashed"))
    with pytest.raises(RuntimeError, match="link or reparse"):
        assets.download_ddsp_svc_checkpoints(linked, VARIANT)


def test_verifier_rejects_extra_and_linked_published_entries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    assets.download_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT)
    root = tmp_path / "checkpoints" / VARIANT
    (root / "alternate.bin").write_bytes(b"foreign")
    with pytest.raises(RuntimeError, match="published inventory"):
        assets.verify_ddsp_svc_assets(tmp_path / "checkpoints", VARIANT)
    (root / "alternate.bin").unlink()
    notice = root / assets.VOCODER_NOTICE
    foreign = tmp_path / "foreign-notice"
    foreign.write_bytes(notice.read_bytes())
    notice.unlink()
    try:
        notice.symlink_to(foreign)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(RuntimeError, match="link"):
        assets.verify_ddsp_svc_assets(tmp_path / "checkpoints", VARIANT)


def test_unexpected_staged_inventory_is_not_published(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    convert = assets._convert_inputs

    def inject(cascade_source, vocoder_source, contentvec_source, output: Path) -> dict[str, int]:
        result = convert(cascade_source, vocoder_source, contentvec_source, output)
        (output / "foreign.bin").write_bytes(b"foreign")
        return result

    monkeypatch.setattr(assets, "_convert_inputs", inject)
    monkeypatch.setattr(assets, "_rename_noreplace", lambda *_: pytest.fail("invalid stage was published"))
    with pytest.raises(RuntimeError, match="published inventory"):
        assets.download_ddsp_svc_checkpoints(tmp_path / "checkpoints", VARIANT)
    assert not (tmp_path / "checkpoints" / VARIANT).exists()
    assert not list((tmp_path / "checkpoints").glob(".*.partial"))


def test_unsupported_publication_platform_fails_before_writes_or_downloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    root = tmp_path / "checkpoints"
    monkeypatch.setattr(assets, "_secure_publication_supported", lambda: False)
    monkeypatch.setattr(assets, "_download_url", lambda *_: pytest.fail("download attempted"))
    monkeypatch.setattr(assets, "_download_hf", lambda *_: pytest.fail("download attempted"))
    monkeypatch.setattr(assets, "_convert_inputs", lambda *_: pytest.fail("conversion attempted"))

    with pytest.raises(RuntimeError, match="requires Linux"):
        assets.download_ddsp_svc_checkpoints(root, VARIANT)
    assert not root.exists()

    foreign = root / VARIANT
    foreign.mkdir(parents=True)
    marker = foreign / "foreign.bin"
    marker.write_bytes(b"preserve")
    with pytest.raises(RuntimeError, match="provenance is missing or linked"):
        assets.download_ddsp_svc_checkpoints(root, VARIANT)
    assert marker.read_bytes() == b"preserve"
