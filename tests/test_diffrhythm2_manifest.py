from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from arrietty.config import ConfigError, RunConfig
import arrietty.training.diffrhythm2 as trainer
import arrietty.checkpoints as checkpoints
from arrietty.checkpoint_catalog import (
    DIFFRHYTHM2_FILES,
    DIFFRHYTHM2_MULAN_REVISION,
    DIFFRHYTHM2_REVISION,
)
from arrietty.training.diffrhythm2 import DiffRhythm2Row, _read_rows
from arrietty.training.diffrhythm2_generate import _audio_output_path, _decoder_sample_rate
from arrietty.diffrhythm2_inputs import resolve_row_conditioning, validate_lyrics


@pytest.fixture(autouse=True)
def _small_exact_checkpoint_pins(monkeypatch):
    digest = hashlib.sha256(b"asset").hexdigest()
    monkeypatch.setattr(
        checkpoints, "DIFFRHYTHM2_FILE_PINS",
        {filename: (5, digest) for filename in DIFFRHYTHM2_FILES},
    )


def test_generic_lyrics_path_column_is_accepted(tmp_path: Path) -> None:
    (tmp_path / "clip.wav").write_bytes(b"audio")
    (tmp_path / "lyrics.txt").write_text("[Verse]\nhello", encoding="utf-8")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "audio_path", "caption", "lyrics_path"])
        writer.writeheader()
        writer.writerow({
            "id": "clip",
            "audio_path": "clip.wav",
            "caption": "warm acoustic song",
            "lyrics_path": "lyrics.txt",
        })

    config = RunConfig.from_dict({
        "project_name": "sound-domain-test",
        "output_dir": str(tmp_path / "output"),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {
            "backend": "diffrhythm2",
            "model_variant": "diffrhythm2",
            "checkpoints_dir": str(tmp_path / "checkpoints"),
            "vendor_repo": str(tmp_path / "vendor" / "DiffRhythm2"),
        },
        "diffrhythm2": {"allow_experimental_logmel_targets": True},
    })

    rows = _read_rows(config)
    assert len(rows) == 1
    assert rows[0].lyrics == "[Verse]\nhello"
    assert rows[0].style_prompt == "warm acoustic song"


@pytest.mark.parametrize("lyrics", ["", "  ", "[00:68.20] Hello", "[00:01.00]", "[00:05] A\n[00:04] B"])
def test_invalid_lyrics_raise_a_conditioning_diagnostic(lyrics):
    with pytest.raises(ConfigError, match="DiffRhythm2"):
        validate_lyrics(lyrics)


def test_diff2_conditioning_accepts_timed_text_and_rejects_missing_or_empty_references(tmp_path):
    row = {"lyrics": "[00:01.50] Hello\n[00:03.5] Again", "caption": "bright folk"}
    assert resolve_row_conditioning(row, None, tmp_path) == (row["lyrics"], row["caption"])
    row["caption"] = "reference.wav"
    with pytest.raises(ConfigError, match="non-empty audio file"):
        resolve_row_conditioning(row, None, tmp_path)
    (tmp_path / "reference.wav").touch()
    with pytest.raises(ConfigError, match="non-empty audio file"):
        resolve_row_conditioning(row, None, tmp_path)
    (tmp_path / "blank.lrc").touch()
    with pytest.raises(ConfigError, match="non-empty text"):
        resolve_row_conditioning({"lyrics_path": "blank.lrc", "caption": "bright folk"}, None, tmp_path)


def test_training_fails_closed_without_native_latents_or_explicit_proxy_opt_in(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Music VAE encoder is missing"):
        RunConfig.from_dict({
            "project_name": "fail-closed",
            "output_dir": str(tmp_path / "output"),
            "dataset": {"manifest_csv": str(tmp_path / "manifest.csv")},
            "trainer": {
                "backend": "diffrhythm2",
                "model_variant": "diffrhythm2",
                "checkpoints_dir": str(tmp_path / "checkpoints"),
                "vendor_repo": str(tmp_path / "vendor"),
            },
        })


def test_generation_output_accepts_file_or_directory(tmp_path: Path) -> None:
    assert _audio_output_path(tmp_path / "sample.wav", tmp_path / "run") == tmp_path / "sample.wav"
    assert _audio_output_path(tmp_path / "samples", tmp_path / "run") == tmp_path / "samples" / "generated.wav"


def test_generation_uses_released_decoder_sample_rate() -> None:
    decoder = SimpleNamespace(h=SimpleNamespace(sampling_rate=48000))
    assert _decoder_sample_rate(decoder) == 48000


def test_checkpoint_download_is_revision_pinned(tmp_path: Path, monkeypatch) -> None:
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        target = Path(kwargs["local_dir"]) / kwargs["filename"]
        target.write_bytes(b"asset")
        return str(target)

    monkeypatch.setattr(checkpoints, "hf_hub_download", download)
    g2p_calls = []
    monkeypatch.setattr(
        checkpoints, "download_diffrhythm_g2p",
        lambda root: g2p_calls.append(root) or {"g2p": str(root / "g2p" / "poly_bert_model.onnx")},
    )
    muq_calls = []
    monkeypatch.setattr(
        checkpoints, "download_diffrhythm_muq",
        lambda root: muq_calls.append(root) or {"muq_mulan": str(root / "muq" / "mulan")},
    )
    checkpoints.download_required_checkpoints(tmp_path, "diffrhythm2", backend="diffrhythm2")

    assert {call["filename"] for call in calls} == set(DIFFRHYTHM2_FILES)
    assert {call["revision"] for call in calls} == {DIFFRHYTHM2_REVISION}
    assert g2p_calls == [tmp_path]
    assert muq_calls == [tmp_path]


def test_checkpoint_download_refuses_existing_corrupt_asset(tmp_path: Path, monkeypatch) -> None:
    variant = tmp_path / "diffrhythm2"
    variant.mkdir()
    (variant / "model.safetensors").write_bytes(b"wrong")
    monkeypatch.setattr(checkpoints, "hf_hub_download", lambda **_kwargs: pytest.fail("must not download"))

    with pytest.raises(RuntimeError, match="Refusing to replace invalid DiffRhythm2 asset"):
        checkpoints.download_required_checkpoints(tmp_path, "diffrhythm2", backend="diffrhythm2")


def test_checkpoint_preflight_requires_verified_external_g2p(tmp_path: Path, monkeypatch) -> None:
    variant = tmp_path / "diffrhythm2"
    variant.mkdir()
    for filename in DIFFRHYTHM2_FILES:
        (variant / filename).write_bytes(b"asset")
    monkeypatch.setattr(checkpoints, "missing_diffrhythm_g2p", lambda root: [
        "g2p/poly_bert_model.onnx"
    ] if root == tmp_path else pytest.fail("unexpected checkpoint root"))
    monkeypatch.setattr(checkpoints, "missing_diffrhythm_muq", lambda _root: [])

    assert checkpoints.missing_checkpoints(
        tmp_path, "diffrhythm2", backend="diffrhythm2"
    ) == ["g2p/poly_bert_model.onnx"]


def test_checkpoint_preflight_requires_exact_local_muq_roles(tmp_path: Path, monkeypatch) -> None:
    variant = tmp_path / "diffrhythm2"
    variant.mkdir()
    for filename in DIFFRHYTHM2_FILES:
        (variant / filename).write_bytes(b"asset")
    monkeypatch.setattr(checkpoints, "missing_diffrhythm_g2p", lambda _root: [])
    monkeypatch.setattr(checkpoints, "missing_diffrhythm_muq", lambda root: [
        "muq/audio"
    ] if root == tmp_path else pytest.fail("unexpected checkpoint root"))

    assert checkpoints.missing_checkpoints(
        tmp_path, "diffrhythm2", backend="diffrhythm2"
    ) == ["muq/audio"]


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("overflow", [False, True])
def test_training_exports_only_after_successful_updates(
    tmp_path: Path, monkeypatch, resume, overflow,
) -> None:
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))
            self.transformer = nn.Identity()

        def load_state_dict(self, _state):
            return None

    class Asset:
        def to(self, _device):
            return self

    class Scheduler:
        def step(self):
            pass

        def get_last_lr(self):
            return [0.01]

    model = Model()
    vendor = tmp_path / "vendor"
    variant = tmp_path / "variant"
    vendor.mkdir()
    variant.mkdir()
    (variant / "config.json").write_text('{"mel_dim": 1, "block_size": 1}')
    modules = {
        "safetensors": ModuleType("safetensors"),
        "muq": SimpleNamespace(MuQMuLan=object),
        "safetensors.torch": SimpleNamespace(load_file=lambda _path: {}),
        "diffrhythm2": ModuleType("diffrhythm2"),
        "diffrhythm2.backbones": ModuleType("diffrhythm2.backbones"),
        "diffrhythm2.cfm": SimpleNamespace(CFM=lambda **_kwargs: model),
        "diffrhythm2.backbones.dit": SimpleNamespace(DiT=lambda **_kwargs: nn.Identity()),
        "bigvgan": ModuleType("bigvgan"),
        "bigvgan.model": SimpleNamespace(Generator=lambda *_args: Asset()),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(trainer, "expected_variant_dir", lambda *_a, **_k: variant)
    monkeypatch.setattr(trainer, "CNENTokenizer", lambda _vendor, _model: Asset())
    local_muq_roots = []
    monkeypatch.setattr(
        trainer, "_load_local_muq",
        lambda _class, root: local_muq_roots.append(root) or Asset(),
    )
    monkeypatch.setattr(trainer, "freeze_module", lambda _model: None)
    monkeypatch.setattr(trainer, "apply_lora_adapters", lambda *_a, **_k: ["q_proj"])
    from contextlib import contextmanager
    events = []

    @contextmanager
    def session(current, _config, **kwargs):
        assert current is model and kwargs["mode"] == "train"
        events.append("open")
        try:
            yield
        finally:
            events.append("close")

    monkeypatch.setattr(trainer, "optimize_loaded_model", session)
    monkeypatch.setattr(trainer, "iter_trainable_parameters", lambda _model: iter([model.weight]))
    monkeypatch.setattr(trainer, "_optimizer", lambda _config, params: torch.optim.SGD(params, lr=0.01))
    monkeypatch.setattr(trainer, "get_scheduler", lambda *_a, **_k: Scheduler())
    monkeypatch.setattr(trainer, "_read_rows", lambda _config: [DiffRhythm2Row("one", tmp_path / "a.wav", "la", "style")])
    monkeypatch.setattr(trainer, "materialize_diffrhythm2_cache", lambda *_a, **_k: {"one": {"target_latent": torch.zeros(1), "text_tokens": torch.zeros(1), "style_prompt": torch.zeros(1)}})
    def predict(current, **_kwargs):
        assert events == ["open"]
        return current.weight.unsqueeze(0), torch.zeros(1)

    monkeypatch.setattr(trainer, "_predict_velocity", predict)
    monkeypatch.setattr(trainer, "save_lora_checkpoint", lambda **_k: pytest.fail("periodic save must be disabled"))
    saved = {}
    monkeypatch.setattr(trainer, "save_final_lora_adapter", lambda **kwargs: saved.update(kwargs) or tmp_path / "run" / "final_adapter")
    config = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="diffrhythm2", vendor_repo=vendor,
            checkpoints_dir=tmp_path / "models", model_variant="diffrhythm2",
            device="cpu", resume_from=None, batch_size=1, gradient_accumulation=1,
            epochs=1, warmup_steps=0, scheduler_type="linear", precision="fp32",
            max_grad_norm=1.0, save_every=0, sample_every_n_epochs=0,
            precompute_conditioning_embeddings=False, offload_after_precompute=False,
        ),
        lora=SimpleNamespace(target_modules=[], rank=2, alpha=4, dropout=0.0, bias="none"),
        dataset=SimpleNamespace(max_duration=1),
        diffrhythm2=SimpleNamespace(
            max_secs=1, sample_steps=1, cfg_strength=1.0,
            allow_experimental_logmel_targets=True,
        ),
    )

    if resume:
        from arrietty.training import peft_native

        import json

        config.trainer.resume_from = tmp_path
        with monkeypatch.context() as patch:
            patch.setattr(trainer, "apply_lora_adapters", lambda *a, **k: pytest.fail("injected before validation"))
            for key, value in (("lora_alpha", 9), ("lora_rank", 9), ("backend", "other"), ("model_variant", "bad")):
                (tmp_path / "metadata.json").write_text(json.dumps({key: value}))
                with pytest.raises(ConfigError, match=key):
                    trainer.train_diffrhythm2_lora(config, run_dir=tmp_path, log_event=lambda *_: None,
                                                  update_metrics=pytest.fail)
        (tmp_path / "metadata.json").write_text('{"adapter_options":{"use_rslora":true},"step":3}')
        with pytest.raises(ConfigError, match="adapter_options"):
            trainer.train_diffrhythm2_lora(config, run_dir=tmp_path / "run", log_event=lambda *_: None,
                                          update_metrics=pytest.fail)
        local_muq_roots.clear()
        config.lora.adapter_options = lambda: {"use_rslora": True}
        monkeypatch.setattr(trainer, "load_lora_state", lambda *_: ["q_proj"])
        original = trainer._read_rows
        monkeypatch.setattr(trainer, "_read_rows", lambda cfg: original(cfg) * 2)
        step = peft_native.optimizer_step
        attempts = []

        def skip_first(*args):
            attempts.append(True)
            return len(attempts) > 1 and step(*args)

        monkeypatch.setattr(peft_native, "optimizer_step", skip_first)
    if overflow:
        from arrietty.training import peft_native

        config.trainer.save_every = 1
        monkeypatch.setattr(peft_native, "optimizer_step", lambda *args: False)
        with pytest.raises(ConfigError, match="zero optimizer updates"):
            trainer.train_diffrhythm2_lora(config, run_dir=tmp_path, log_event=lambda *_: None,
                                          update_metrics=pytest.fail)
        assert not saved
        return
    progress = []
    trainer.train_diffrhythm2_lora(
        config, run_dir=tmp_path / "run", log_event=lambda *_a, **_k: None,
        update_metrics=lambda current, *_: progress.append(current),
    )
    if resume:
        assert saved["metadata"]["adapter_options"] == {"use_rslora": True}
        assert len(attempts) == 2
    assert progress == [4 if resume else 1]

    assert saved["model"] is model
    assert model.weight.item() < 1.0
    assert saved["metadata"]["step"] == (4 if resume else 1)
    assert saved["metadata"]["epoch"] == 1
    assert saved["metadata"]["base_revision"] == DIFFRHYTHM2_REVISION
    assert saved["metadata"]["mulan_revision"] == DIFFRHYTHM2_MULAN_REVISION
    assert saved["metadata"]["vendor_revision"] == "13a7b091f45124f611e36ee674973234f38d55b6"
    assert local_muq_roots == [tmp_path / "models" / "muq"]
    assert events == ["open", "close"]
