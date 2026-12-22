from __future__ import annotations

import hashlib
from pathlib import Path
import pytest

import arrietty.heartlib_assets as assets
from arrietty.config import ConfigError


def test_official_codec_layout_requires_encoder_directory_and_exact_file_sizes(monkeypatch, tmp_path):
    decoder = _repo("owner/codec", "b" * 40, "codec", "decoder.safetensors", b"codec")
    encoder = _repo("owner/encoder", "d" * 40, "encoder", "encoder.safetensors", b"encoder")
    monkeypatch.setattr(assets, "CODEC", decoder)
    monkeypatch.setattr(assets, "ENCODER", encoder)
    (tmp_path / "codec").mkdir()
    (tmp_path / "codec" / "decoder.safetensors").write_bytes(b"codec")
    assets.validate_heartlib_codec_layout(tmp_path, official_encoder=False)
    (tmp_path / "encoder").write_bytes(b"a file instead of a directory")
    with pytest.raises(ConfigError, match="HeartCodec directory"):
        assets.validate_heartlib_codec_layout(tmp_path, official_encoder=True)

    variant = tmp_path / "variant"
    (variant / "codec").mkdir(parents=True)
    (variant / "encoder").mkdir()
    (variant / "codec" / "decoder.safetensors").write_bytes(b"codec")
    weight = variant / "encoder" / "encoder.safetensors"
    weight.write_bytes(b"corrupt short")
    with pytest.raises(ConfigError, match="wrong size"):
        assets.validate_heartlib_codec_layout(variant, official_encoder=True)
    weight.write_bytes(b"encoder")
    assets.validate_heartlib_codec_layout(variant, official_encoder=True)


def test_bridge_preflight_rejects_missing_and_incompatible_state(tmp_path):
    import torch
    from arrietty.training.heartlib_bridge import check_bridge_checkpoint

    checkpoint = tmp_path / "bridge.pt"
    with pytest.raises(ConfigError, match="requires a compatible bridge checkpoint"):
        check_bridge_checkpoint(checkpoint)
    torch.save({"inp.weight": torch.ones(1)}, checkpoint)
    with pytest.raises(ConfigError, match="requires a compatible bridge checkpoint"):
        check_bridge_checkpoint(checkpoint)


def _repo(repo: str, revision: str, destination: str, name: str, payload: bytes):
    readme = f"# {repo}\n\nLicense: Apache-2.0\n".encode()
    return assets.PinnedRepo(
        repo,
        revision,
        destination,
        (
            assets.PinnedFile(name, len(payload), hashlib.sha256(payload).hexdigest()),
            assets.PinnedFile("README.md", len(readme), hashlib.sha256(readme).hexdigest()),
        ),
    )


def _tiny(monkeypatch, tmp_path: Path):
    blobs={"gen":b"generation","model":b"model","codec":b"codec","encoder":b"encoder"}
    monkeypatch.setattr(assets,"GENERATION",_repo("owner/gen","a"*40,"","gen.json",blobs["gen"]))
    monkeypatch.setattr(assets,"CODEC",_repo("owner/codec","b"*40,"codec","codec.bin",blobs["codec"]))
    monkeypatch.setattr(assets,"ENCODER",_repo("owner/encoder","d"*40,"encoder","encoder.bin",blobs["encoder"]))
    monkeypatch.setattr(assets,"_MODELS",{"heartmula_3b":_repo("owner/model","c"*40,"model","model.bin",blobs["model"])})
    cache=tmp_path/"cache"; cache.mkdir()
    def fetch(*,repo_id,revision,filename,repo_type):
        assert repo_type=="model"
        key={"owner/gen":"gen","owner/model":"model","owner/codec":"codec","owner/encoder":"encoder"}[repo_id]
        payload = blobs[key] if filename != "README.md" else f"# {repo_id}\n\nLicense: Apache-2.0\n".encode()
        path=cache/f"{key}-{filename}"; path.write_bytes(payload); return str(path)
    monkeypatch.setattr(assets,"hf_hub_download",fetch)
    return blobs


def test_download_publishes_complete_verified_tree(monkeypatch,tmp_path):
    _tiny(monkeypatch,tmp_path); root=tmp_path/"assets"
    result=assets.download_heartlib_assets(root,"heartmula_3b")
    assert Path(result["variant_dir"]).is_dir()
    manifest=assets.verify_heartlib_assets(root,"heartmula_3b")
    assert manifest["format"]=="arrietty-heartlib-assets-v2"
    assert manifest["terms"]=="Pinned repository model cards declare Apache-2.0"
    assert len(manifest["terms_evidence"])==4
    assert len(manifest["files"])==8
    assert assets.missing_heartlib_assets(root,"heartmula_3b")==[]
    assert not list(root.glob("*.partial"))


def test_corrupt_or_foreign_target_is_preserved(monkeypatch,tmp_path):
    _tiny(monkeypatch,tmp_path); root=tmp_path/"assets"; target=root/"heartmula_3b"; target.mkdir(parents=True); marker=target/"user.txt"; marker.write_text("keep")
    with pytest.raises(RuntimeError,match="manifest"):
        assets.download_heartlib_assets(root,"heartmula_3b")
    assert marker.read_text()=="keep"


def test_missing_rejects_marker_only_tree(monkeypatch,tmp_path):
    _tiny(monkeypatch,tmp_path); target=tmp_path/"heartmula_3b"; target.mkdir(); (target/"gen.json").write_text("generation")
    assert assets.missing_heartlib_assets(tmp_path,"heartmula_3b")==[str(target/assets.PROVENANCE)]


def test_download_identity_mismatch_does_not_publish(monkeypatch,tmp_path):
    _tiny(monkeypatch,tmp_path)
    monkeypatch.setattr(assets,"hf_hub_download",lambda **kwargs: str((tmp_path/"bad.bin")))
    (tmp_path/"bad.bin").write_bytes(b"wrong")
    with pytest.raises(RuntimeError,match="Pinned HeartLib download mismatch"):
        assets.download_heartlib_assets(tmp_path/"assets","heartmula_3b")
    assert not (tmp_path/"assets/heartmula_3b").exists()
