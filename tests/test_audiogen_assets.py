from __future__ import annotations
import hashlib
from pathlib import Path
import pytest
import arrietty.audiogen_assets as assets


def _payload(size: int, seed: bytes) -> bytes:
    return (seed * (size // len(seed) + 1))[:size]


def test_official_inventory_and_terms_are_immutable() -> None:
    assert assets.REPO_ID == "facebook/audiogen-medium"
    assert assets.REVISION == "1277dd7dfd8fa57a205a70acc5de0ee90804502f"
    assert assets.TERMS == "cc-by-nc-4.0"
    assert assets.README_SHA256 == assets.FILE_PINS["README.md"][1]
    assert set(assets.FILE_PINS) == {".gitattributes", "README.md", "compression_state_dict.bin", "state_dict.bin"}
    assert assets.FILE_PINS["compression_state_dict.bin"] == (235740815, "5a520e64ca99226a9956f83b06df0617b713183fcdc384779883a6bb46dc1095")
    assert assets.FILE_PINS["state_dict.bin"] == (3678455287, "f3b20997834de1ca47d6a31d00a5dc37019b279c7c8f250fd482d56def04faaa")
    assert assets.T5_REPO_ID == "google-t5/t5-large"
    assert assets.T5_REVISION == "150ebc2c4b72291e770f58e6057481c8d2ed331a"
    assert assets.T5_TERMS == "apache-2.0"
    assert assets.T5_FILE_PINS["model.safetensors"] == (2950736730, "bb566a699a6939ffa2ac2fa7eb26fd02b13d4d14956186d7af1e46ce19c67d32")
    assert {"config.json","spiece.model","tokenizer.json","README.md"} <= set(assets.T5_FILE_PINS)


def test_invalid_existing_snapshot_is_never_replaced(tmp_path: Path) -> None:
    target=tmp_path/"audiogen-medium"; target.mkdir(); (target/"state_dict.bin").write_bytes(b"bad")
    with pytest.raises(RuntimeError,match="AudioGen snapshot is incomplete or invalid"):
        assets.download_audiogen_assets(target)
    assert (target/"state_dict.bin").read_bytes()==b"bad"


def test_download_verifies_every_file_before_atomic_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache=tmp_path/"cache"; cache.mkdir(); calls=[]; pins={}
    for index,name in enumerate(assets.FILE_PINS):
        content=_payload(31+index,bytes([65+index])); path=cache/name.replace("/","-"); path.write_bytes(content)
        pins[name]=(len(content),hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(assets,"FILE_PINS",pins)
    monkeypatch.setattr(assets,"T5_FILE_PINS",{})
    def fetch(**kwargs):
        calls.append(kwargs); return str(cache/kwargs["filename"].replace("/","-"))
    monkeypatch.setattr(assets,"hf_hub_download",fetch)
    target=tmp_path/"assets"/"audiogen-medium"
    result=assets.download_audiogen_assets(target)
    assets.verify_audiogen_assets(target)
    assert result["revision"]==assets.REVISION and (target/assets.PROVENANCE_FILE).is_file()
    assert [call["filename"] for call in calls]==list(pins)
    assert all(call["repo_id"]==assets.REPO_ID and call["revision"]==assets.REVISION for call in calls)
    assert not list(target.parent.glob(".audiogen-medium.staging-*"))


def test_broken_symlink_target_is_rejected(tmp_path: Path) -> None:
    target=tmp_path/"audiogen-medium"
    try:
        target.symlink_to(tmp_path/"missing",target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")
    with pytest.raises(RuntimeError,match="incomplete or invalid"):
        assets.download_audiogen_assets(target)
    assert target.is_symlink()


def test_concurrent_foreign_directory_is_not_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache=tmp_path/"cache"; cache.mkdir(); pins={}
    for index,name in enumerate(assets.FILE_PINS):
        content=_payload(41+index,bytes([75+index])); path=cache/name.replace("/","-"); path.write_bytes(content)
        pins[name]=(len(content),hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(assets,"FILE_PINS",pins)
    monkeypatch.setattr(assets,"T5_FILE_PINS",{})
    monkeypatch.setattr(assets,"hf_hub_download",lambda **kwargs: str(cache/kwargs["filename"].replace("/","-")))
    target=tmp_path/"assets"/"audiogen-medium"; actual=assets._rename_noreplace
    def race(source, destination):
        destination.mkdir(); (destination/"foreign.txt").write_text("keep",encoding="utf-8"); actual(source,destination)
    monkeypatch.setattr(assets,"_rename_noreplace",race)
    with pytest.raises(FileExistsError): assets.download_audiogen_assets(target)
    assert (target/"foreign.txt").read_text(encoding="utf-8")=="keep"
    assert not list(target.parent.glob(".audiogen-medium.*.partial"))


def test_invalid_cached_source_never_publishes_or_overwrites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache=tmp_path/"cache"; cache.mkdir(); bad=cache/"bad"; bad.write_bytes(b"wrong")
    monkeypatch.setattr(assets,"FILE_PINS",{"state_dict.bin":(5,hashlib.sha256(b"right").hexdigest())})
    monkeypatch.setattr(assets,"T5_FILE_PINS",{})
    monkeypatch.setattr(assets,"hf_hub_download",lambda **_kwargs: str(bad))
    target=tmp_path/"assets"/"audiogen-medium"
    with pytest.raises(RuntimeError,match="download mismatch"):
        assets.download_audiogen_assets(target)
    assert bad.read_bytes()==b"wrong" and not target.exists()
    assert not list(target.parent.glob(".audiogen-medium.*.partial"))


def test_standard_huggingface_cache_symlinks_resolve_to_verified_blobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs=tmp_path/"blobs"; snapshot=tmp_path/"snapshots"; blobs.mkdir(); snapshot.mkdir()
    pins={}; links={}
    for index,name in enumerate(assets.FILE_PINS):
        content=_payload(51+index,bytes([85+index])); blob=blobs/f"blob-{index}"; blob.write_bytes(content)
        link=snapshot/name.replace("/","-")
        try: link.symlink_to(blob)
        except OSError as exc: pytest.skip(f"file symlinks unavailable: {exc}")
        pins[name]=(len(content),hashlib.sha256(content).hexdigest()); links[name]=link
    monkeypatch.setattr(assets,"FILE_PINS",pins)
    monkeypatch.setattr(assets,"T5_FILE_PINS",{})
    monkeypatch.setattr(assets,"hf_hub_download",lambda **kwargs: str(links[kwargs["filename"]]))
    target=tmp_path/"assets"/"audiogen-medium"
    assets.download_audiogen_assets(target); assets.verify_audiogen_assets(target)
    assert all((target/name).is_file() and not (target/name).is_symlink() for name in pins)


def test_broken_huggingface_cache_symlink_fails_without_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    returned=tmp_path/"snapshot-file"
    try: returned.symlink_to(tmp_path/"absent-blob")
    except OSError as exc: pytest.skip(f"file symlinks unavailable: {exc}")
    monkeypatch.setattr(assets,"FILE_PINS",{"state_dict.bin":(5,hashlib.sha256(b"right").hexdigest())})
    monkeypatch.setattr(assets,"T5_FILE_PINS",{})
    monkeypatch.setattr(assets,"hf_hub_download",lambda **_kwargs: str(returned))
    target=tmp_path/"assets"/"audiogen-medium"
    with pytest.raises(RuntimeError,match="cache path is invalid"):
        assets.download_audiogen_assets(target)
    assert returned.is_symlink() and not target.exists()


def test_primary_and_t5_assets_are_published_from_their_exact_revisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache=tmp_path/"cache"; cache.mkdir(); calls=[]
    primary=b"primary"; auxiliary=b"auxiliary"
    (cache/"primary").write_bytes(primary); (cache/"auxiliary").write_bytes(auxiliary)
    monkeypatch.setattr(assets,"FILE_PINS",{"state_dict.bin":(len(primary),hashlib.sha256(primary).hexdigest())})
    monkeypatch.setattr(assets,"T5_FILE_PINS",{"model.safetensors":(len(auxiliary),hashlib.sha256(auxiliary).hexdigest())})
    def fetch(**kwargs):
        calls.append(kwargs)
        return str(cache/("primary" if kwargs["repo_id"]==assets.REPO_ID else "auxiliary"))
    monkeypatch.setattr(assets,"hf_hub_download",fetch)
    target=tmp_path/"audiogen-medium"
    assets.download_audiogen_assets(target)
    assert (target/"state_dict.bin").read_bytes()==primary
    assert (target/"t5-large/model.safetensors").read_bytes()==auxiliary
    assert [(x["repo_id"],x["revision"]) for x in calls]==[
        (assets.REPO_ID,assets.REVISION),(assets.T5_REPO_ID,assets.T5_REVISION)]
