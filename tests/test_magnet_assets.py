from pathlib import Path
import hashlib
import pytest
import arrietty.magnet_assets as assets
import os,sys
from types import SimpleNamespace

def test_all_magnet_variants_have_exact_primary_and_local_t5_inventory():
    assert set(assets.MODELS)=={"magnet-small-10secs","magnet-medium-10secs","magnet-small-30secs","magnet-medium-30secs"}
    for variant in assets.MODELS:
        inventory=assets.pins(variant)
        assert set(("state_dict.bin","compression_state_dict.bin"))<=set(inventory)
        assert "t5-base/model.safetensors" in inventory
        assert all(size>0 and len(digest)==64 for size,digest in inventory.values())


def test_magnet_uses_the_accepted_exact_t5_base_inventory():
    from arrietty.musicgen_style_assets import T5_FILE_PINS, T5_REPO_ID, T5_REVISION

    repo_id, revision, inventory = assets.T5
    assert (repo_id, revision) == (T5_REPO_ID, T5_REVISION)
    assert inventory == T5_FILE_PINS
    assert ".gitattributes" in inventory
    assert "tokenizer_config.json" not in inventory

def test_magnet_rejects_foreign_existing_root(monkeypatch,tmp_path:Path):
    root=tmp_path/"magnet-small-10secs";root.mkdir();(root/"foreign").write_text("keep")
    monkeypatch.setattr(assets,"pins",lambda _v:{"state_dict.bin":(1,hashlib.sha256(b"x").hexdigest())})
    with pytest.raises(RuntimeError,match="incomplete or invalid"):
        assets.download_magnet_assets(root,"magnet-small-10secs")
    assert (root/"foreign").read_text()=="keep"

def test_magnet_rejects_linked_t5_directory(monkeypatch,tmp_path:Path):
    root=tmp_path/"variant";root.mkdir();outside=tmp_path/"outside";outside.mkdir();(root/"t5-base").symlink_to(outside,target_is_directory=True)
    monkeypatch.setattr(assets,"pins",lambda _v:{"t5-base/config.json":(1,"0"*64)})
    assert assets.missing_magnet_assets(root,"magnet-small-10secs")

def test_magnet_rejects_linked_higher_ancestor(monkeypatch,tmp_path:Path):
    outside=tmp_path/"outside";outside.mkdir()
    linked=tmp_path/"linked";linked.symlink_to(outside,target_is_directory=True)
    root=linked/"variant"
    monkeypatch.setattr(assets,"pins",lambda _v:{"state_dict.bin":(1,"0"*64)})
    assert assets.missing_magnet_assets(root,"magnet-small-10secs")

def test_magnet_cache_hash_mismatch_cleans_staging(monkeypatch,tmp_path:Path):
    _tiny_publisher(monkeypatch,tmp_path);(tmp_path/"cache"/"README.md").write_bytes(b"bad")
    with pytest.raises(RuntimeError,match="download mismatch"):assets.download_magnet_assets(tmp_path/"variant","v")
    assert not list(tmp_path.glob("*.partial"))

def test_magnet_unknown_variant_fails_before_staging(tmp_path:Path):
    with pytest.raises(ValueError,match="Unsupported MAGNeT variant"):
        assets.download_magnet_assets(tmp_path/"variant","unknown")
    assert not list(tmp_path.glob("*.partial"))

@pytest.mark.parametrize("failure,has_self_wav",[(False,False),(False,True),(True,False)])
def test_magnet_local_t5_flags_and_environment_restoration(monkeypatch,tmp_path:Path,failure,has_self_wav):
    from arrietty.training import audiocraft_runtime as runtime
    root=tmp_path/"variant";(root/"t5-base").mkdir(parents=True)
    import torch
    conditioners=torch.nn.ModuleDict({"self_wav":torch.nn.Identity()} if has_self_wav else {})
    model=SimpleNamespace(frame_rate=50,load_state_dict=lambda _s:None,eval=lambda:None,condition_provider=SimpleNamespace(conditioners=conditioners))
    cfg=SimpleNamespace(device=None,dtype=None,conditioners=SimpleNamespace(args=SimpleNamespace()),transformer_lm=SimpleNamespace(),dataset=SimpleNamespace(segment_duration=10),masking=SimpleNamespace(span_len=3))
    seen=[];attention=[]
    def build(_cfg):
        assert attention==["xformers"]
        seen.append((os.environ.get("HF_HUB_OFFLINE"),os.environ.get("ARRIETTY_AUDIOCRAFT_T5_DIR")))
        if failure: raise RuntimeError("builder failed")
        return model
    loaders=SimpleNamespace(load_compression_model_ckpt=lambda _r:{"xp.cfg":{},"best_state":{}},load_lm_model_ckpt=lambda _r:{"xp.cfg":{},"best_state":{}},_delete_param=lambda *_a:None)
    builders=SimpleNamespace(get_compression_model=lambda _c:model,get_lm_model=build)
    magnet=type("MAGNeT",(),{"__init__":lambda self,**kwargs:setattr(self,"kwargs",kwargs)})
    monkeypatch.setitem(sys.modules,"audiocraft.models",SimpleNamespace(MAGNeT=magnet,builders=builders,loaders=loaders))
    monkeypatch.setitem(sys.modules,"audiocraft.modules.transformer",SimpleNamespace(set_efficient_attention_backend=attention.append))
    monkeypatch.setitem(sys.modules,"omegaconf",SimpleNamespace(OmegaConf=SimpleNamespace(create=lambda _x:cfg)))
    monkeypatch.setenv("HF_HUB_OFFLINE","old");monkeypatch.setenv("ARRIETTY_AUDIOCRAFT_T5_DIR","old-t5")
    if failure:
        with pytest.raises(RuntimeError,match="builder failed"):runtime._load_local_magnet(root)
    else:
        result=runtime._load_local_magnet(root)
        assert set(result.kwargs)=={"name","compression_model","lm"}
        if has_self_wav:
            assert conditioners["self_wav"].match_len_on_eval is True
    assert seen==[("1",str((root/"t5-base").resolve()))]
    assert os.environ["HF_HUB_OFFLINE"]=="old" and os.environ["ARRIETTY_AUDIOCRAFT_T5_DIR"]=="old-t5"

def test_magnet_load_preserves_official_xformers_backend(monkeypatch,tmp_path:Path):
    from arrietty.training import audiocraft_runtime as runtime
    vendor=tmp_path/"vendor";(vendor/"audiocraft").mkdir(parents=True);(vendor/"audiocraft"/"__init__.py").write_text("")
    config=SimpleNamespace(trainer=SimpleNamespace(backend="magnet",vendor_repo=vendor))
    selected=[];model=object()
    monkeypatch.setattr(runtime,"ensure_checkpoint",lambda _config:tmp_path/"checkpoint")
    monkeypatch.setattr(runtime,"_load_local_magnet",lambda _root:model)
    monkeypatch.setitem(sys.modules,"audiocraft.modules.transformer",SimpleNamespace(set_efficient_attention_backend=selected.append))
    assert runtime.load_audiocraft(config) is model
    assert selected==["xformers"]


@pytest.mark.parametrize("target", ["cpu", "cuda"])
def test_magnet_stage_attention_masks_follow_registered_buffer_device(target):
    import torch
    from arrietty.training.audiocraft_runtime import (
        _register_magnet_attention_masks,
        _sync_magnet_attention_masks,
    )

    if target == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device(target)

    class NativeMaskOwner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(2, 2)
            self.attn_mask_per_stage = [torch.zeros(1, 1, 8, 8), None]

    lm = NativeMaskOwner()
    original = lm.attn_mask_per_stage[0]
    _register_magnet_attention_masks(lm)
    if target == "cpu":
        lm.to(dtype=torch.float64)
    else:
        lm.to(device)
    _sync_magnet_attention_masks(lm)

    registered = dict(lm.named_buffers())["_arrietty_magnet_attention_mask_0"]
    assert registered.device == lm.projection.weight.device
    assert registered.dtype == (torch.float64 if target == "cpu" else torch.float32)
    assert lm.attn_mask_per_stage[0] is registered
    assert lm.attn_mask_per_stage[1] is None
    assert lm.attn_mask_per_stage[0] is not original
    assert "_arrietty_magnet_attention_mask_0" not in lm.state_dict()


def test_conditioner_move_does_not_move_magnet_lm_masks(monkeypatch):
    import torch
    from arrietty.training.audiocraft_runtime import (
        _register_magnet_attention_masks,
        move_condition_provider,
    )

    class Provider(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conditioners = torch.nn.ModuleDict()

    class NativeMaskOwner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.condition_provider = Provider()
            self.attn_mask_per_stage = [torch.zeros(1, 1, 8, 8)]

    lm = NativeMaskOwner()
    _register_magnet_attention_masks(lm)
    registered = dict(lm.named_buffers())["_arrietty_magnet_attention_mask_0"]
    moved = []
    monkeypatch.setattr(
        lm.condition_provider, "to",
        lambda device: moved.append(device) or lm.condition_provider,
    )
    move_condition_provider(lm, torch.device("meta"))
    assert moved == [torch.device("meta")]
    assert lm.attn_mask_per_stage[0] is registered
    assert lm.attn_mask_per_stage[0].device == torch.device("cpu")

def _tiny_publisher(monkeypatch,tmp_path):
    files={"README.md":b"terms","state_dict.bin":b"state","compression_state_dict.bin":b"codec"}
    t5={"README.md":b"t5terms","config.json":b"config"};cache=tmp_path/"cache";cache.mkdir()
    for name,data in {**files,**{f"t5-{n}":d for n,d in t5.items()}}.items():(cache/name).write_bytes(data)
    pin=lambda data:(len(data),hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(assets,"MODELS",{"v":("repo","revision",len(files["state_dict.bin"]),pin(files["state_dict.bin"])[1])})
    monkeypatch.setattr(assets,"READMES",{"v":pin(files["README.md"])});monkeypatch.setattr(assets,"COMP",pin(files["compression_state_dict.bin"]));monkeypatch.setattr(assets,"T5",("t5repo","t5revision",{n:pin(d) for n,d in t5.items()}))
    calls=[]
    def download(**kw):calls.append(kw);return str(cache/(f"t5-{kw['filename']}" if kw["repo_id"]=="t5repo" else kw["filename"]))
    monkeypatch.setattr(assets,"hf_hub_download",download);return calls

def test_magnet_tiny_success_binds_repositories_and_provenance(monkeypatch,tmp_path):
    calls=_tiny_publisher(monkeypatch,tmp_path);root=tmp_path/"published";assets.download_magnet_assets(root,"v")
    assert {(x["repo_id"],x["revision"]) for x in calls}=={("repo","revision"),("t5repo","t5revision")}
    proof=__import__("json").loads((root/"arrietty-magnet-assets.json").read_text());assert proof["revision"]=="revision" and proof["t5"]["revision"]=="t5revision"

def test_magnet_collision_preserves_foreign_winner(monkeypatch,tmp_path):
    _tiny_publisher(monkeypatch,tmp_path);root=tmp_path/"published"
    def collide(_s,target):target.mkdir();(target/"foreign").write_text("keep");raise FileExistsError(target)
    monkeypatch.setattr(assets,"_rename_noreplace",collide)
    with pytest.raises(FileExistsError):assets.download_magnet_assets(root,"v")
    assert (root/"foreign").read_text()=="keep"

def test_magnet_marker_failure_cleans_owned_stage(monkeypatch,tmp_path):
    original=Path.write_text
    monkeypatch.setattr(Path,"write_text",lambda self,*a,**k: (_ for _ in ()).throw(OSError("marker")) if self.name=="arrietty-magnet-assets.json" else original(self,*a,**k))
    with pytest.raises(OSError,match="marker"):assets.download_magnet_assets(tmp_path/"published","magnet-small-10secs")
    assert not list(tmp_path.glob("*.partial"))
