from __future__ import annotations
import hashlib
from pathlib import Path
import pytest
import arrietty.musicgen_style_assets as assets


def _payload(size: int, seed: bytes) -> bytes:
    return (seed * (size // len(seed) + 1))[:size]


def test_official_style_inventory_and_terms_are_immutable() -> None:
    assert (assets.REPO_ID, assets.REVISION, assets.TERMS) == (
        "facebook/musicgen-style", "bd0bbe32a093ef751414cf2dd7a9a7e4fef16e96", "cc-by-nc-4.0")
    assert assets.FILE_PINS["compression_state_dict.bin"] == (236001935, "37d256b525d4117f8bbf790ab448a8e9f4746cd401900fe1ae72e154b1513a30")
    assert assets.FILE_PINS["state_dict.bin"] == (2836706311, "87f54d61170fa09cd8a724ef0055a18bfeb213ba339239b4ce8ddf0c7f2ce0a3")
    assert (assets.T5_REPO_ID, assets.T5_REVISION, assets.T5_TERMS) == (
        "google-t5/t5-base", "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1", "apache-2.0")
    assert assets.T5_FILE_PINS["model.safetensors"] == (891646390, "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4")
    assert (assets.MERT_REPO_ID, assets.MERT_REVISION, assets.MERT_TERMS) == (
        "m-a-p/MERT-v1-95M", "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5", "cc-by-nc-4.0")
    assert assets.MERT_FILE_PINS["pytorch_model.bin"] == (377552987, "a2b8b747f72c06e0595aeae41ae5473f4364938c6b39b2c58be38c48e6bd3fcd")
    assert "MERT-v1-95M_fairseq.pt" not in assets.MERT_FILE_PINS


def _fake_inventories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cache=tmp_path/"cache"; cache.mkdir(); calls=[]; entries=[]
    for prefix, attr, repo, revision in (("", "FILE_PINS", assets.REPO_ID, assets.REVISION),
                                         ("t5-base", "T5_FILE_PINS", assets.T5_REPO_ID, assets.T5_REVISION),
                                         ("mert-v1-95m", "MERT_FILE_PINS", assets.MERT_REPO_ID, assets.MERT_REVISION)):
        content=_payload(31+len(entries),bytes([65+len(entries)])); path=cache/f"file-{len(entries)}"; path.write_bytes(content)
        pins={"asset.bin":(len(content),hashlib.sha256(content).hexdigest())}; monkeypatch.setattr(assets,attr,pins)
        entries.append((prefix,path,repo,revision))
    def fetch(**kwargs):
        calls.append(kwargs)
        for prefix,path,repo,revision in entries:
            if kwargs["repo_id"]==repo: return str(path)
        raise AssertionError(kwargs)
    monkeypatch.setattr(assets,"hf_hub_download",fetch)
    return calls, entries


def test_three_exact_repositories_publish_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls,entries=_fake_inventories(tmp_path,monkeypatch); target=tmp_path/"musicgen-style"
    assets.download_musicgen_style_assets(target); assets.verify_musicgen_style_assets(target)
    assert [(c["repo_id"],c["revision"]) for c in calls] == [(x[2],x[3]) for x in entries]
    assert (target/"asset.bin").is_file() and (target/"t5-base/asset.bin").is_file() and (target/"mert-v1-95m/asset.bin").is_file()


def test_invalid_existing_snapshot_is_never_replaced(tmp_path: Path) -> None:
    target=tmp_path/"musicgen-style"; target.mkdir(); (target/"state_dict.bin").write_bytes(b"bad")
    with pytest.raises(RuntimeError,match="incomplete or invalid"): assets.download_musicgen_style_assets(target)
    assert (target/"state_dict.bin").read_bytes()==b"bad"


def test_invalid_cached_source_never_publishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad=tmp_path/"bad"; bad.write_bytes(b"wrong")
    monkeypatch.setattr(assets,"FILE_PINS",{"state_dict.bin":(5,hashlib.sha256(b"right").hexdigest())})
    monkeypatch.setattr(assets,"T5_FILE_PINS",{})
    monkeypatch.setattr(assets,"MERT_FILE_PINS",{})
    monkeypatch.setattr(assets,"hf_hub_download",lambda **_kwargs:str(bad))
    target=tmp_path/"musicgen-style"
    with pytest.raises(RuntimeError,match="download mismatch"):
        assets.download_musicgen_style_assets(target)
    assert bad.read_bytes()==b"wrong" and not target.exists()


def test_initial_marker_failure_removes_only_the_owned_empty_staging_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original=Path.write_text
    def fail_marker(path, *args, **kwargs):
        if path.name==assets.PROVENANCE_FILE: raise OSError("marker write failed")
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,"write_text",fail_marker)
    target=tmp_path/"musicgen-style"
    with pytest.raises(OSError,match="marker write failed"):
        assets.download_musicgen_style_assets(target)
    assert not target.exists() and not list(tmp_path.glob(".musicgen-style.*.partial"))


def test_concurrent_foreign_directory_is_not_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_inventories(tmp_path,monkeypatch); target=tmp_path/"musicgen-style"; actual=assets._rename_noreplace
    def race(source,destination):
        destination.mkdir(); (destination/"foreign.txt").write_text("keep",encoding="utf-8"); actual(source,destination)
    monkeypatch.setattr(assets,"_rename_noreplace",race)
    with pytest.raises(FileExistsError): assets.download_musicgen_style_assets(target)
    assert (target/"foreign.txt").read_text(encoding="utf-8")=="keep"
    assert not list(tmp_path.glob(".musicgen-style.*.partial"))


def test_standard_huggingface_cache_symlink_resolves_to_verified_blob(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls,entries=_fake_inventories(tmp_path,monkeypatch); links={}
    for _,path,repo,_ in entries:
        link=tmp_path/(repo.replace("/","-")+"-link")
        try: link.symlink_to(path)
        except OSError as exc: pytest.skip(f"file symlinks unavailable: {exc}")
        links[repo]=link
    monkeypatch.setattr(assets,"hf_hub_download",lambda **kwargs:str(links[kwargs["repo_id"]]))
    target=tmp_path/"musicgen-style"; assets.download_musicgen_style_assets(target)
    assert all(p.is_file() and not p.is_symlink() for p in (target/"asset.bin",target/"t5-base/asset.bin",target/"mert-v1-95m/asset.bin"))
