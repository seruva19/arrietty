from __future__ import annotations

import hashlib
import io
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import arrietty.diffrhythm_assets as assets
import arrietty.training.diffrhythm_runtime as runtime
from arrietty.training.diffrhythm_runtime import _g2p_onnx_redirect, _load_local_muq, _muq_local_redirect


@pytest.fixture(autouse=True)
def _small_exact_muq_pins(monkeypatch):
    model = b"cfm"
    vae = b"vae"
    monkeypatch.setattr(assets, "MODEL_ASSETS", {
        variant: (repo, f"{variant}-revision", len(model), hashlib.sha256(model).hexdigest())
        for variant, repo in assets.REPOS.items()
    })
    monkeypatch.setattr(assets, "VAE_ASSET", (
        "ASLP-lab/DiffRhythm-vae", "vae-revision", len(vae), hashlib.sha256(vae).hexdigest(),
    ))
    contents = {
        "mulan": {"config.json": b"{}", "pytorch_model.bin": b"weights"},
        "audio": {"config.json": b"{}", "pytorch_model.bin": b"weights"},
        "text": {
            "config.json": b"{}", "pytorch_model.bin": b"weights",
            "sentencepiece.bpe.model": b"tokens", "tokenizer_config.json": b"{}",
        },
    }
    monkeypatch.setattr(assets, "MUQ_FILE_PINS", {
        role: {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in files.items()}
        for role, files in contents.items()
    })


def _base_assets(root: Path, variant: str) -> None:
    (root / variant).mkdir(parents=True)
    (root / variant / "cfm_model.pt").write_bytes(b"cfm")
    (root / "vae").mkdir()
    (root / "vae" / "vae_model.pt").write_bytes(b"vae")
    for role in assets.MUQ_ASSETS:
        directory = root / "muq" / role
        directory.mkdir(parents=True)
        (directory / "config.json").write_text("{}", encoding="utf-8")
        (directory / "pytorch_model.bin").write_bytes(b"weights")
        if role == "text":
            (directory / "sentencepiece.bpe.model").write_bytes(b"tokens")
            (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def test_missing_checkpoints_includes_invalid_g2p_model(tmp_path: Path, monkeypatch) -> None:
    _base_assets(tmp_path, "diffrhythm-1_2")
    model = tmp_path / "g2p" / "poly_bert_model.onnx"
    model.parent.mkdir()
    model.write_bytes(b"partial")

    assert assets.missing_diffrhythm_checkpoints(tmp_path, "diffrhythm-1_2") == [
        "g2p/poly_bert_model.onnx"
    ]


@pytest.mark.parametrize("variant", ["diffrhythm-1_2", "diffrhythm-1_2-full"])
def test_missing_checkpoints_rejects_same_size_model_and_vae_corruption(
    tmp_path: Path, monkeypatch, variant: str,
) -> None:
    _base_assets(tmp_path, variant)
    monkeypatch.setattr(assets, "_valid_g2p_model", lambda _path: True)
    (tmp_path / variant / "cfm_model.pt").write_bytes(b"CFM")
    (tmp_path / "vae" / "vae_model.pt").write_bytes(b"VAE")

    assert assets.missing_diffrhythm_checkpoints(tmp_path, variant)[:2] == [
        f"{variant}/cfm_model.pt", "vae/vae_model.pt",
    ]


@pytest.mark.parametrize("variant", ["diffrhythm-1_2", "diffrhythm-1_2-full"])
def test_model_downloads_use_pinned_revisions_and_atomic_verified_install(
    tmp_path: Path, monkeypatch, variant: str,
) -> None:
    calls = []
    cache = tmp_path / "downloads"; cache.mkdir()

    def download(**kwargs):
        calls.append(kwargs)
        data = b"vae" if kwargs["filename"] == "vae_model.pt" else b"cfm"
        path = cache / f"{len(calls)}-{kwargs['filename']}"; path.write_bytes(data); return str(path)

    monkeypatch.setattr(assets, "hf_hub_download", download)
    monkeypatch.setattr(assets, "download_diffrhythm_g2p", lambda _root: {})
    monkeypatch.setattr(assets, "download_diffrhythm_muq", lambda _root: {})

    result = assets.download_diffrhythm_checkpoints(tmp_path / "checkpoints", variant)

    assert (tmp_path / "checkpoints" / variant / "cfm_model.pt").read_bytes() == b"cfm"
    assert (tmp_path / "checkpoints" / "vae" / "vae_model.pt").read_bytes() == b"vae"
    assert [call["revision"] for call in calls] == [
        assets.MODEL_ASSETS[variant][1], assets.VAE_ASSET[1],
    ]
    assert all(call["cache_dir"] == str(tmp_path / "checkpoints" / "hf_cache") for call in calls)
    assert set(result) == {"model", "vae"}
    assert not list((tmp_path / "checkpoints").rglob("*.part"))


def test_model_download_rejects_corrupt_bytes_without_publication(tmp_path: Path, monkeypatch) -> None:
    cache = tmp_path / "download"; cache.write_bytes(b"CFM")
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_kwargs: str(cache))
    monkeypatch.setattr(assets, "download_diffrhythm_g2p", lambda _root: {})
    monkeypatch.setattr(assets, "download_diffrhythm_muq", lambda _root: {})

    with pytest.raises(RuntimeError, match="integrity"):
        assets.download_diffrhythm_checkpoints(tmp_path / "checkpoints", "diffrhythm-1_2")

    assert not (tmp_path / "checkpoints" / "diffrhythm-1_2" / "cfm_model.pt").exists()
    assert not list((tmp_path / "checkpoints").rglob("*.part"))


def test_model_download_refuses_invalid_existing_target_before_network(
    tmp_path: Path, monkeypatch,
) -> None:
    target = tmp_path / "diffrhythm-1_2" / "cfm_model.pt"; target.parent.mkdir(); target.write_bytes(b"CFM")
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_kwargs: pytest.fail("network forbidden"))

    with pytest.raises(RuntimeError, match="Refusing to replace"):
        assets.download_diffrhythm_checkpoints(tmp_path, "diffrhythm-1_2")

    assert target.read_bytes() == b"CFM"


def test_model_download_refuses_valid_bytes_through_target_symlink(
    tmp_path: Path, monkeypatch,
) -> None:
    outside = tmp_path / "outside.pt"; outside.write_bytes(b"cfm")
    target = tmp_path / "diffrhythm-1_2" / "cfm_model.pt"; target.parent.mkdir()
    try:
        target.symlink_to(outside)
    except OSError:
        pytest.skip("file symlinks are unavailable")
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_kwargs: pytest.fail("network forbidden"))

    with pytest.raises(RuntimeError, match="links or reparse points"):
        assets.download_diffrhythm_checkpoints(tmp_path, "diffrhythm-1_2")

    assert target.is_symlink()
    assert outside.read_bytes() == b"cfm"


def test_model_download_rejects_valid_target_with_reparse_attribute(
    tmp_path: Path, monkeypatch,
) -> None:
    target = tmp_path / "diffrhythm-1_2" / "cfm_model.pt"
    target.parent.mkdir(); target.write_bytes(b"cfm")
    original_lstat = assets.os.lstat
    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))

    def marked_lstat(path):
        result = original_lstat(path)
        if Path(path) == target:
            return SimpleNamespace(st_mode=result.st_mode, st_file_attributes=reparse_flag)
        return result

    monkeypatch.setattr(assets.os, "lstat", marked_lstat)
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_kwargs: pytest.fail("network forbidden"))

    with pytest.raises(RuntimeError, match="links or reparse points"):
        assets.download_diffrhythm_checkpoints(tmp_path, "diffrhythm-1_2")

    assert target.read_bytes() == b"cfm"


def test_model_download_rejects_symlinked_hf_cache_before_network(
    tmp_path: Path, monkeypatch,
) -> None:
    outside = tmp_path / "outside-cache"; outside.mkdir()
    cache = tmp_path / "hf_cache"
    try:
        cache.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_kwargs: pytest.fail("network forbidden"))

    with pytest.raises(RuntimeError, match="links or reparse points"):
        assets.download_diffrhythm_checkpoints(tmp_path, "diffrhythm-1_2")

    assert list(outside.iterdir()) == []


def test_g2p_download_is_verified_and_atomically_installed(tmp_path: Path, monkeypatch) -> None:
    content = b"pinned onnx fixture"
    _base_assets(tmp_path, "diffrhythm-1_2")
    monkeypatch.setattr(assets, "G2P_ONNX_SIZE", len(content))
    monkeypatch.setattr(assets, "G2P_ONNX_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(assets, "urlopen", lambda *_a, **_k: io.BytesIO(content))

    result = assets.download_diffrhythm_checkpoints(tmp_path, "diffrhythm-1_2")

    model = tmp_path / "g2p" / "poly_bert_model.onnx"
    assert model.read_bytes() == content
    assert result["g2p"] == str(model)
    assert not model.with_suffix(".onnx.part").exists()


def test_shared_g2p_download_returns_existing_verified_asset(tmp_path: Path, monkeypatch) -> None:
    content = b"verified shared g2p"
    model = tmp_path / "g2p" / "poly_bert_model.onnx"
    model.parent.mkdir()
    model.write_bytes(content)
    monkeypatch.setattr(assets, "G2P_ONNX_SIZE", len(content))
    monkeypatch.setattr(assets, "G2P_ONNX_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(assets, "urlopen", lambda *_a, **_k: pytest.fail("must not download"))

    assert assets.missing_diffrhythm_g2p(tmp_path) == []
    assert assets.download_diffrhythm_g2p(tmp_path) == {}


def test_g2p_download_preserves_foreign_stage_file(tmp_path: Path, monkeypatch) -> None:
    content = b"verified"
    directory = tmp_path / "g2p"
    directory.mkdir()
    foreign = directory / ".poly_bert_model.foreign.onnx.part"
    foreign.write_bytes(b"owned by another process")
    monkeypatch.setattr(assets, "G2P_ONNX_SIZE", len(content))
    monkeypatch.setattr(assets, "G2P_ONNX_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(assets, "urlopen", lambda *_a, **_k: io.BytesIO(content))

    assets.download_diffrhythm_g2p(tmp_path)

    assert foreign.read_bytes() == b"owned by another process"
    assert list(directory.glob(".poly_bert_model.*.onnx.part")) == [foreign]


def test_g2p_download_refuses_invalid_existing_target_before_network(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "g2p" / "poly_bert_model.onnx"
    target.parent.mkdir()
    target.write_bytes(b"foreign")
    monkeypatch.setattr(assets, "urlopen", lambda *_a, **_k: pytest.fail("network must not open"))

    with pytest.raises(RuntimeError, match="Refusing to replace"):
        assets.download_diffrhythm_g2p(tmp_path)

    assert target.read_bytes() == b"foreign"


def test_g2p_download_accepts_exact_concurrent_winner(tmp_path: Path, monkeypatch) -> None:
    content = b"verified concurrent winner"
    target = tmp_path / "g2p" / "poly_bert_model.onnx"
    monkeypatch.setattr(assets, "G2P_ONNX_SIZE", len(content))
    monkeypatch.setattr(assets, "G2P_ONNX_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(assets, "urlopen", lambda *_a, **_k: io.BytesIO(content))

    def publish_winner(_stage, destination):
        Path(destination).write_bytes(content)
        raise FileExistsError

    monkeypatch.setattr(assets.os, "link", publish_winner)

    assert assets.download_diffrhythm_g2p(tmp_path) == {"g2p": str(target)}
    assert target.read_bytes() == content
    assert list(target.parent.glob(".poly_bert_model.*.onnx.part")) == []


def test_g2p_download_preserves_invalid_concurrent_winner(tmp_path: Path, monkeypatch) -> None:
    content = b"verified candidate"
    target = tmp_path / "g2p" / "poly_bert_model.onnx"
    monkeypatch.setattr(assets, "G2P_ONNX_SIZE", len(content))
    monkeypatch.setattr(assets, "G2P_ONNX_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(assets, "urlopen", lambda *_a, **_k: io.BytesIO(content))

    def publish_invalid_winner(_stage, destination):
        Path(destination).write_bytes(b"foreign")
        raise FileExistsError

    monkeypatch.setattr(assets.os, "link", publish_invalid_winner)

    with pytest.raises(RuntimeError, match="Concurrent"):
        assets.download_diffrhythm_g2p(tmp_path)

    assert target.read_bytes() == b"foreign"
    assert list(target.parent.glob(".poly_bert_model.*.onnx.part")) == []


def test_g2p_download_rejects_oversize_stream_and_removes_owned_stage(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setattr(assets, "G2P_ONNX_SIZE", 4)
    monkeypatch.setattr(assets, "urlopen", lambda *_a, **_k: io.BytesIO(b"12345"))

    with pytest.raises(RuntimeError, match="exceeds"):
        assets.download_diffrhythm_g2p(tmp_path)

    directory = tmp_path / "g2p"
    assert not (directory / "poly_bert_model.onnx").exists()
    assert list(directory.glob(".poly_bert_model.*.onnx.part")) == []


def test_g2p_download_rejects_symlinked_asset_directory(tmp_path: Path, monkeypatch) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (tmp_path / "g2p").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    monkeypatch.setattr(assets, "urlopen", lambda *_a, **_k: pytest.fail("network must not open"))

    with pytest.raises(RuntimeError, match="links or reparse points"):
        assets.download_diffrhythm_g2p(tmp_path)


def test_g2p_path_rejects_windows_reparse_attribute_without_network(
    tmp_path: Path, monkeypatch,
) -> None:
    directory = tmp_path / "g2p"
    directory.mkdir()
    original_lstat = assets.os.lstat
    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))

    def marked_lstat(path):
        result = original_lstat(path)
        if Path(path) == directory:
            class Marked:
                st_mode = result.st_mode
                st_file_attributes = reparse_flag
            return Marked()
        return result

    monkeypatch.setattr(assets.os, "lstat", marked_lstat)
    monkeypatch.setattr(assets, "urlopen", lambda *_a, **_k: pytest.fail("network must not open"))

    with pytest.raises(RuntimeError, match="links or reparse points"):
        assets.download_diffrhythm_g2p(tmp_path)


@pytest.mark.skipif(os.name != "nt", reason="Windows junction semantics")
def test_g2p_download_rejects_real_windows_junction(tmp_path: Path, monkeypatch) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    junction = tmp_path / "g2p"
    completed = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction), str(outside)],
        check=False, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        pytest.skip("junction creation is unavailable")
    monkeypatch.setattr(assets, "urlopen", lambda *_a, **_k: pytest.fail("network must not open"))

    with pytest.raises(RuntimeError, match="links or reparse points"):
        assets.download_diffrhythm_g2p(tmp_path)


def test_corrupt_g2p_download_is_not_installed(tmp_path: Path, monkeypatch) -> None:
    _base_assets(tmp_path, "diffrhythm-1_2")
    monkeypatch.setattr(assets, "urlopen", lambda *_a, **_k: io.BytesIO(b"wrong"))

    with pytest.raises(RuntimeError, match="integrity"):
        assets.download_diffrhythm_checkpoints(tmp_path, "diffrhythm-1_2")

    assert not (tmp_path / "g2p" / "poly_bert_model.onnx").exists()


def test_onnx_redirect_is_narrow_and_restored(tmp_path: Path, monkeypatch) -> None:
    calls = []

    def session(path, *args, **kwargs):
        calls.append(path)
        return object()

    module = SimpleNamespace(InferenceSession=session)
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    external = tmp_path / "poly_bert_model.onnx"

    with _g2p_onnx_redirect(external):
        module.InferenceSession("vendor/g2p/sources/g2p_chinese_model/poly_bert_model.onnx")
        module.InferenceSession("other.onnx")
        module.InferenceSession(b"serialized-model")

    assert calls == [str(external), "other.onnx", b"serialized-model"]
    assert module.InferenceSession is session


@pytest.mark.parametrize("offline,auto_download", [(True, True), (False, False)])
def test_runtime_does_not_download_when_asset_policy_forbids_it(
    tmp_path: Path, monkeypatch, offline: bool, auto_download: bool,
) -> None:
    config = SimpleNamespace(trainer=SimpleNamespace(
        checkpoints_dir=tmp_path, model_variant="diffrhythm-1_2",
        asset_offline_mode=offline, auto_download_checkpoints=auto_download,
    ))
    monkeypatch.setattr(runtime, "missing_diffrhythm_checkpoints", lambda *_a: ["g2p/poly_bert_model.onnx"])
    monkeypatch.setattr(runtime, "download_diffrhythm_checkpoints", lambda *_a: pytest.fail("download forbidden"))

    with pytest.raises(runtime.ConfigError, match="g2p/poly_bert_model.onnx"):
        runtime._ensure_diffrhythm_assets(config)


def test_partial_muq_snapshot_is_reported(tmp_path: Path, monkeypatch) -> None:
    _base_assets(tmp_path, "diffrhythm-1_2")
    monkeypatch.setattr(assets, "_valid_g2p_model", lambda _path: True)
    (tmp_path / "muq" / "text" / "sentencepiece.bpe.model").unlink()

    assert assets.missing_diffrhythm_checkpoints(tmp_path, "diffrhythm-1_2") == ["muq/text"]


def test_muq_downloads_use_pinned_revisions_and_managed_directories(tmp_path: Path, monkeypatch) -> None:
    _base_assets(tmp_path, "diffrhythm-1_2")
    monkeypatch.setattr(assets, "_valid_g2p_model", lambda _path: True)
    for role in assets.MUQ_ASSETS:
        for file in (tmp_path / "muq" / role).iterdir():
            file.unlink()
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        directory = Path(kwargs["local_dir"]); directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text("{}", encoding="utf-8")
        (directory / "pytorch_model.bin").write_bytes(b"weights")
        if directory.name == "text":
            (directory / "sentencepiece.bpe.model").write_bytes(b"tokens")
            (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        return str(directory)

    monkeypatch.setattr(assets, "snapshot_download", snapshot_download)
    result = assets.download_diffrhythm_checkpoints(tmp_path, "diffrhythm-1_2")

    assert [call["revision"] for call in calls] == [entry[1] for entry in assets.MUQ_ASSETS.values()]
    assert set(result) == {"muq_mulan", "muq_audio", "muq_text"}
    assert all(Path(call["local_dir"]).parent == tmp_path / "muq" for call in calls)
    assert [call["allow_patterns"] for call in calls] == [
        list(assets.MUQ_FILE_PINS[role]) for role in assets.MUQ_ASSETS
    ]


def test_muq_snapshot_rejects_same_size_corruption(tmp_path: Path) -> None:
    _base_assets(tmp_path, "diffrhythm-1_2")
    audio = tmp_path / "muq" / "audio" / "pytorch_model.bin"
    audio.write_bytes(b"WEIGHTS")

    assert not assets._valid_muq_snapshot(tmp_path / "muq" / "audio", "audio")


def test_muq_download_refuses_existing_corrupt_asset(tmp_path: Path, monkeypatch) -> None:
    _base_assets(tmp_path, "diffrhythm-1_2")
    monkeypatch.setattr(assets, "_valid_g2p_model", lambda _path: True)
    audio = tmp_path / "muq" / "audio" / "pytorch_model.bin"
    audio.write_bytes(b"WEIGHTS")
    monkeypatch.setattr(assets, "snapshot_download", lambda **_kwargs: pytest.fail("must not download"))

    with pytest.raises(RuntimeError, match="Refusing to replace invalid DiffRhythm MuQ audio assets"):
        assets.download_diffrhythm_checkpoints(tmp_path, "diffrhythm-1_2")


def test_nested_muq_repositories_redirect_exactly_to_local_snapshots(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class FakeMuQ:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            calls.append(("audio", source, kwargs)); return object()

    class FakeXLM:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            calls.append(("text", source, kwargs)); return object()

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            calls.append(("tokenizer", source, kwargs)); return object()

    monkeypatch.setitem(sys.modules, "muq", SimpleNamespace(MuQ=FakeMuQ))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=FakeTokenizer, XLMRobertaModel=FakeXLM,
    ))

    with _muq_local_redirect(tmp_path / "muq"):
        FakeMuQ.from_pretrained("OpenMuQ/MuQ-large-msd-iter")
        FakeXLM.from_pretrained("xlm-roberta-base")
        FakeTokenizer.from_pretrained("xlm-roberta-base")
        FakeTokenizer.from_pretrained("unrelated/model")
    FakeMuQ.from_pretrained("OpenMuQ/MuQ-large-msd-iter")

    assert calls[:3] == [
        ("audio", str((tmp_path / "muq" / "audio").resolve()), {"local_files_only": True}),
        ("text", str((tmp_path / "muq" / "text").resolve()), {"local_files_only": True}),
        ("tokenizer", str((tmp_path / "muq" / "text").resolve()), {"local_files_only": True}),
    ]
    assert calls[3] == ("tokenizer", "unrelated/model", {})
    assert calls[4] == ("audio", "OpenMuQ/MuQ-large-msd-iter", {})


def test_local_muq_eagerly_resolves_lazy_tokenizer_inside_redirect(tmp_path: Path, monkeypatch) -> None:
    import torch
    calls = []

    class FakeMuQ:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            calls.append(("audio", source, kwargs)); return object()

    class FakeXLM:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            calls.append(("text", source, kwargs)); return object()

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            calls.append(("tokenizer", source, kwargs)); return object()

    class LazyText:
        @property
        def tokenizer(self):
            return FakeTokenizer.from_pretrained("xlm-roberta-base")

    class FakeOuter:
        def __init__(self, *, config, hf_hub_cache_dir):
            calls.append(("outer", config, hf_hub_cache_dir))
            FakeMuQ.from_pretrained("OpenMuQ/MuQ-large-msd-iter")
            FakeXLM.from_pretrained("xlm-roberta-base")
            self.mulan = SimpleNamespace(text=LazyText())

        def load_state_dict(self, state, *, strict):
            calls.append(("state", state, strict))

        def eval(self):
            calls.append(("eval",)); return self

    monkeypatch.setitem(sys.modules, "muq", SimpleNamespace(MuQ=FakeMuQ))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=FakeTokenizer, XLMRobertaModel=FakeXLM,
    ))

    mulan = tmp_path / "muq" / "mulan"; mulan.mkdir(parents=True)
    (mulan / "config.json").write_text('{"mulan": {"sr": 24000}}', encoding="utf-8")
    (mulan / "pytorch_model.bin").write_bytes(b"native weights")
    monkeypatch.setattr(torch, "load", lambda path, **kwargs: (
        calls.append(("torch.load", Path(path), kwargs)), {"weight": torch.ones(1)}
    )[-1])

    _load_local_muq(FakeOuter, tmp_path / "muq")

    assert [entry[0] for entry in calls] == [
        "outer", "audio", "text", "torch.load", "state", "eval", "tokenizer",
    ]
    assert calls[1][2] == {"local_files_only": True}
    assert calls[2][2] == {"local_files_only": True}
    assert calls[3][2] == {"map_location": "cpu", "weights_only": True}
    assert calls[4][2] is True
