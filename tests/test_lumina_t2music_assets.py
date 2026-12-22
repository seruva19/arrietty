from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import arrietty.lumina_t2music_assets as assets
from arrietty.checkpoint_paths import expected_variant_dir
from arrietty.checkpoints import download_required_checkpoints, missing_checkpoints

MODEL = {"music_generation/119.ckpt":b"model","maa2/maa2.ckpt":b"vae","bigvnat/best_netG.pt":b"vocoder","bigvnat/args.yml":b"config"}
ENCODER = {"config.json":b"{}","generation_config.json":b"gen","model.safetensors":b"safe","special_tokens_map.json":b"special","spiece.model":b"tokens","tokenizer.json":b"tokenizer","tokenizer_config.json":b"tokenizer-config"}

@pytest.fixture
def pins(monkeypatch):
 monkeypatch.setattr(assets,"FILE_PINS",{n:(len(v),hashlib.sha256(v).hexdigest()) for n,v in MODEL.items()})
 monkeypatch.setattr(assets,"TEXT_ENCODER_FILE_PINS",{n:(len(v),hashlib.sha256(v).hexdigest()) for n,v in ENCODER.items()})

def fake_hub(tmp_path:Path,monkeypatch,*,corrupt:str|None=None,fail:str|None=None):
 calls=[]; cache=tmp_path/"hub-cache"; cache.mkdir()
 def download(**kwargs):
  calls.append(kwargs); name=kwargs["filename"]
  if name==fail: raise RuntimeError("injected download failure")
  data=(MODEL if kwargs["repo_id"]==assets.MODEL_REPO else ENCODER)[name]
  path=cache/("model" if kwargs["repo_id"]==assets.MODEL_REPO else "encoder")/name; path.parent.mkdir(parents=True,exist_ok=True)
  path.write_bytes(b"bad" if name==corrupt else data)
  link=cache/("links"+str(len(calls))); link.symlink_to(path.resolve())
  return str(link)
 monkeypatch.setattr(assets,"hf_hub_download",download); return calls

def test_pinned_contract_and_variant_path(tmp_path:Path):
 assert assets.MODEL_REVISION=="79615fdfa80ca1b74b71b4d3f809f3fb4aa20c50"
 assert assets.TEXT_ENCODER_REVISION=="0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"
 assert expected_variant_dir(tmp_path,assets.VARIANT,backend="lumina_t2music")==tmp_path/assets.VARIANT
 with pytest.raises(ValueError): assets.variant_dir(tmp_path,"main")

def test_atomic_download_is_exact_pinned_and_reusable(tmp_path:Path,monkeypatch,pins):
 calls=fake_hub(tmp_path,monkeypatch); root=tmp_path/"assets"
 result=download_required_checkpoints(root,assets.VARIANT,backend="lumina_t2music")
 assert result["revision"]==assets.MODEL_REVISION
 assert len(calls)==11 and {(c["repo_id"],c["revision"]) for c in calls}=={(assets.MODEL_REPO,assets.MODEL_REVISION),(assets.TEXT_ENCODER_REPO,assets.TEXT_ENCODER_REVISION)}
 assert all(c["repo_type"]=="model" for c in calls)
 assert missing_checkpoints(root,assets.VARIANT,backend="lumina_t2music")==[]
 assert assets.download_lumina_t2music_checkpoints(root,assets.VARIANT)==result
 assert len(calls)==11

def test_verifier_rejects_extra_mutated_and_linked_content(tmp_path:Path,monkeypatch,pins):
 fake_hub(tmp_path,monkeypatch); root=tmp_path/"assets"; assets.download_lumina_t2music_checkpoints(root,assets.VARIANT)
 (root/assets.VARIANT/"unexpected.bin").write_bytes(b"foreign")
 (root/"flan-t5-large"/"unexpected-empty").mkdir()
 (root/"flan-t5-large"/"config.json").write_bytes(b"bad")
 assert f"{assets.VARIANT}/unexpected.bin" in assets.missing_lumina_t2music_checkpoints(root,assets.VARIANT)
 assert "flan-t5-large/config.json" in assets.missing_lumina_t2music_checkpoints(root,assets.VARIANT)
 assert "flan-t5-large/unexpected-empty" in assets.missing_lumina_t2music_checkpoints(root,assets.VARIANT)
 with pytest.raises(RuntimeError,match="integrity/completeness"): assets.verify_lumina_t2music_assets(root)

def test_download_failure_cleans_owned_staging_without_final_roots(tmp_path:Path,monkeypatch,pins):
 fake_hub(tmp_path,monkeypatch,fail="maa2/maa2.ckpt"); root=tmp_path/"assets"
 with pytest.raises(RuntimeError,match="injected"): assets.download_lumina_t2music_checkpoints(root,assets.VARIANT)
 assert not (root/assets.VARIANT).exists() and not (root/"flan-t5-large").exists()
 assert list(root.glob(".*.partial"))==[]

def test_bad_cache_blob_never_publishes(tmp_path:Path,monkeypatch,pins):
 fake_hub(tmp_path,monkeypatch,corrupt="music_generation/119.ckpt"); root=tmp_path/"assets"
 with pytest.raises(RuntimeError,match="download mismatch"): assets.download_lumina_t2music_checkpoints(root,assets.VARIANT)
 assert not (root/assets.VARIANT).exists() and not (root/"flan-t5-large").exists()

def test_preexisting_invalid_root_is_preserved(tmp_path:Path,monkeypatch,pins):
 fake_hub(tmp_path,monkeypatch); root=tmp_path/"assets"; target=root/assets.VARIANT; target.mkdir(parents=True); foreign=target/"foreign"; foreign.write_bytes(b"keep")
 with pytest.raises(RuntimeError,match="integrity/completeness"): assets.download_lumina_t2music_checkpoints(root,assets.VARIANT)
 assert foreign.read_bytes()==b"keep"

def test_linked_ancestor_is_rejected(tmp_path:Path,pins):
 real=tmp_path/"real"; real.mkdir(); linked=tmp_path/"linked"; linked.symlink_to(real,target_is_directory=True)
 with pytest.raises(RuntimeError,match="linked"): assets.missing_lumina_t2music_checkpoints(linked,assets.VARIANT)

def test_linked_nested_parent_is_rejected_before_hashing_foreign_data(tmp_path:Path,monkeypatch,pins):
 root=tmp_path/"assets"; model=root/assets.VARIANT; model.mkdir(parents=True)
 foreign=tmp_path/"foreign"; foreign.mkdir(); payload=foreign/"maa2.ckpt"; payload.write_bytes(b"do-not-read")
 (model/"maa2").symlink_to(foreign,target_is_directory=True)
 hashed=[]
 def observed_hash(path:Path):
  hashed.append(path)
  if path.is_relative_to(foreign): raise AssertionError("foreign linked data was hashed")
  return "0"*64
 monkeypatch.setattr(assets,"_sha256",observed_hash)
 missing=assets.missing_lumina_t2music_checkpoints(root,assets.VARIANT)
 assert f"{assets.VARIANT}/maa2/maa2.ckpt" in missing
 assert all(not path.is_relative_to(foreign) for path in hashed)
 assert payload.read_bytes()==b"do-not-read"

def test_initial_marker_failure_removes_only_owned_empty_stage(tmp_path:Path,monkeypatch,pins):
 fake_hub(tmp_path,monkeypatch); root=tmp_path/"assets"; original=Path.write_text
 def fail_marker(self:Path,*args,**kwargs):
  if self.name==".ownership.json": raise OSError("injected marker failure")
  return original(self,*args,**kwargs)
 monkeypatch.setattr(Path,"write_text",fail_marker)
 with pytest.raises(OSError,match="marker failure"): assets.download_lumina_t2music_checkpoints(root,assets.VARIANT)
 assert list(root.glob(".*.partial"))==[]

def test_publication_collision_preserves_foreign_winner(tmp_path:Path,monkeypatch,pins):
 fake_hub(tmp_path,monkeypatch); root=tmp_path/"assets"; original=assets._rename_noreplace
 def collide(source:Path,target:Path):
  if target.name==assets.VARIANT:
   target.mkdir(); (target/"foreign").write_bytes(b"winner"); raise FileExistsError(target)
  return original(source,target)
 monkeypatch.setattr(assets,"_rename_noreplace",collide)
 with pytest.raises(FileExistsError): assets.download_lumina_t2music_checkpoints(root,assets.VARIANT)
 assert (root/assets.VARIANT/"foreign").read_bytes()==b"winner"
 assert not (root/"flan-t5-large").exists()
