from __future__ import annotations

import csv
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest
from safetensors.torch import save_file

from arrietty.config import ConfigError, RunConfig
from arrietty.model_backends.minimax_music3 import relocate_checkpoint_params
from arrietty.training.minimax_music3 import _lr_multiplier, _rows
from arrietty.training.music3_ar_training import _lr_scale, load_rvq_tokens
from arrietty.training.music3_ar_training import teacher_forced_losses
from arrietty.training.music3_core.adapters import adapter_parameters, inject_lora, load_adapter, save_adapter
from arrietty.data.manifest_paths import materialize_manifest_paths


def _config(tmp_path: Path) -> RunConfig:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"audio")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_path", "caption", "lyrics"])
        writer.writeheader()
        writer.writerow({"audio_path": audio.name, "caption": "ambient piano", "lyrics": "[instrumental]"})
    return RunConfig.from_dict({
        "project_name": "sound-domain-test",
        "output_dir": str(tmp_path / "output"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 8},
        "trainer": {"backend": "minimax_music3", "model_variant": "music3", "checkpoints_dir": str(tmp_path / "checkpoints")},
        "lora": {"rank": 4, "alpha": 8},
        "minimax_music3": {
            "dit_path": str(tmp_path / "dit.safetensors"),
            "dav_decoder_path": str(tmp_path / "dav.safetensors"),
            "dav_encoder_path": str(tmp_path / "dav.pth"),
            "rvq_encoder_path": str(tmp_path / "community-rvq.safetensors"),
            "ar_adapter_path": str(tmp_path / "community-ar"),
        },
    })


def test_manifest_bridge_resolves_audio_and_conditioning(tmp_path: Path) -> None:
    rows = _rows(_config(tmp_path))
    assert rows == [{"audio_path": str(tmp_path / "clip.wav"), "caption": "ambient piano", "lyrics": "[instrumental]"}]


def test_native_adapter_roundtrip(tmp_path: Path) -> None:
    source = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.SiLU(), torch.nn.Linear(8, 6))
    targets = inject_lora(source, rank=4, alpha=8, dropout=0.0)
    for parameter in adapter_parameters(source):
        parameter.data.normal_()
    adapter = save_adapter(source, tmp_path / "adapter", rank=4, alpha=8, dropout=0.0)
    target = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.SiLU(), torch.nn.Linear(8, 6))
    load_adapter(target, adapter)
    assert len(targets) == 2
    assert all(torch.count_nonzero(parameter) for parameter in adapter_parameters(target))


def test_minimax_cosine_schedule_warms_up_and_decays() -> None:
    values = [
        _lr_multiplier(step, total_steps=200, warmup_steps=50, scheduler_type="cosine")
        for step in (0, 49, 50, 125, 200)
    ]
    assert values[0] == pytest.approx(0.02)
    assert values[1] == pytest.approx(1.0)
    assert values[2] == pytest.approx(1.0)
    assert values[3] == pytest.approx(0.5)
    assert values[4] == pytest.approx(0.0)


def test_ar_scheduler_uses_optimizer_step_scale() -> None:
    values = [_lr_scale(step, total=10, warmup=2, schedule="linear") for step in (0, 1, 2, 6, 10)]

    assert values == pytest.approx([0.5, 1.0, 1.0, 0.5, 0.0])


def test_rvq_and_ar_adapter_paths_survive_config_roundtrip(tmp_path: Path) -> None:
    config = _config(tmp_path)
    payload = config.to_dict()["minimax_music3"]
    assert payload["rvq_encoder_path"].endswith("community-rvq.safetensors")
    assert payload["ar_adapter_path"].endswith("community-ar")


def test_ar_target_modules_accept_comma_separated_ui_value(tmp_path: Path) -> None:
    payload = _config(tmp_path).to_dict()
    payload["minimax_music3"]["ar_target_modules"] = "q_proj, k_proj\nv_proj"

    config = RunConfig.from_dict(payload)

    assert config.minimax_music3.ar_target_modules == ["q_proj", "k_proj", "v_proj"]


def test_exact_rvq_targets_are_normalized_and_validated(tmp_path: Path) -> None:
    source = torch.zeros((8, 3), dtype=torch.long)
    source[0] = torch.tensor([0, 12, 16383])
    path = tmp_path / "tokens.pt"
    torch.save(source, path)

    tokens = load_rvq_tokens(path.name, manifest_dir=tmp_path)

    assert tokens.shape == (3, 8)
    assert tokens[:, 0].tolist() == [0, 12, 16383]


def test_ar_manifest_requires_configured_exact_token_column(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.minimax_music3.training_components = "autoregressive"

    with pytest.raises(ConfigError, match="rvq_tokens_path"):
        _rows(config)


def test_ar_only_manifest_accepts_cache_without_audio_path(tmp_path: Path) -> None:
    token_path = tmp_path / "cache.safetensors"
    save_file({"rvq_codes": torch.zeros(3, 8, dtype=torch.int32), "dav_latents": torch.zeros(1)}, token_path)
    manifest = tmp_path / "ar.csv"
    manifest.write_text(f"caption,lyrics,rvq_tokens_path\nambient,[instrumental],{token_path.name}\n", encoding="utf-8")
    config = _config(tmp_path)
    config.dataset.manifest_csv = manifest
    config.minimax_music3.training_components = "autoregressive"

    rows = _rows(config)
    tokens = load_rvq_tokens(rows[0]["rvq_tokens"], manifest_dir=tmp_path)

    assert rows[0]["audio_path"] == ""
    assert tokens.shape == (3, 8)


def test_manifest_preparation_preserves_rvq_file_origin_and_inline_json(tmp_path: Path) -> None:
    token_path = tmp_path / "features" / "base.safetensors"
    token_path.parent.mkdir()
    save_file({"rvq_codes": torch.zeros(3, 8, dtype=torch.int32)}, token_path)
    inline = "[[0,0,0,0,0,0,0,0]]"
    manifest = tmp_path / "joint.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption", "lyrics", "rvq_tokens_path"])
        writer.writeheader()
        writer.writerow({"caption": "file", "lyrics": "[instrumental]", "rvq_tokens_path": "features/base.safetensors"})
        writer.writerow({"caption": "inline", "lyrics": "[instrumental]", "rvq_tokens_path": inline})
    config = _config(tmp_path)
    config.dataset.manifest_csv = manifest
    config.minimax_music3.training_components = "joint"

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    with config.dataset.manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["rvq_tokens_path"] == str(token_path.resolve())
    assert rows[1]["rvq_tokens_path"] == inline
    assert load_rvq_tokens(rows[0]["rvq_tokens_path"], manifest_dir=config.dataset.manifest_csv.parent).shape == (3, 8)


def test_ar_only_manifest_preparation_allows_empty_audio_and_inline_tokens(tmp_path: Path) -> None:
    inline = "[[0,0,0,0,0,0,0,0]]"
    manifest = tmp_path / "ar-only.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_path", "caption", "rvq_tokens_path"])
        writer.writeheader()
        writer.writerow({"audio_path": "", "caption": "ambient", "rvq_tokens_path": inline})
    config = _config(tmp_path)
    config.dataset.manifest_csv = manifest
    config.minimax_music3.training_components = "autoregressive"

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    assert report["resolved_paths"] == 0
    with config.dataset.manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["audio_path"] == ""
    assert row["rvq_tokens_path"] == inline


@pytest.mark.parametrize("components", ["renderer", "joint"])
def test_renderer_manifest_preparation_still_requires_audio(tmp_path: Path, components: str) -> None:
    manifest = tmp_path / f"{components}.csv"
    manifest.write_text("audio_path,caption,rvq_tokens_path\n,ambient,[[0 0 0 0 0 0 0 0]]\n", encoding="utf-8")
    config = _config(tmp_path)
    config.dataset.manifest_csv = manifest
    config.minimax_music3.training_components = components

    with pytest.raises(ConfigError, match="missing audio_path"):
        materialize_manifest_paths(config, tmp_path / "run")


def test_ar_teacher_forcing_reaches_global_and_local_adapters() -> None:
    from arrietty.training.music3_core.conditioning_model import AUDIO_OFFSET, SEMANTIC_VOCAB

    device = torch.device("cuda" if os.environ.get("SOUND_REF_GPU_TEST") == "1" else "cpu")
    width = 4
    vocab = AUDIO_OFFSET + SEMANTIC_VOCAB + 1

    class Core(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(vocab, width)

        def forward(self, *, inputs_embeds, **_kwargs):
            return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(dim=1))

    class LanguageModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = Core()
            self.lm_head = torch.nn.Linear(width, vocab, bias=False)

        @property
        def dtype(self):
            return self.lm_head.weight.dtype

    class Decoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.audio_embeddings = torch.nn.Embedding(7 * 1024, width)
            self.projection = torch.nn.Linear(width, width, bias=False)
            self.audio_heads = torch.nn.ModuleList(torch.nn.Linear(width, 1024, bias=False) for _ in range(7))

        def forward(self, inputs):
            return inputs.cumsum(dim=1)

    class Tokenizer:
        def __call__(self, _text, return_tensors):
            assert return_tensors == "pt"
            return SimpleNamespace(input_ids=torch.tensor([[1, 2]]))

    language_model = LanguageModel().to(device)
    decoder = Decoder().to(device)
    codes = torch.tensor([[3, 1, 2, 3, 4, 5, 6, 7], [4, 7, 6, 5, 4, 3, 2, 1]])

    global_loss, local_loss = teacher_forced_losses(language_model, decoder, Tokenizer(), "caption", "[instrumental]", codes)
    (global_loss + local_loss).backward()

    assert torch.isfinite(global_loss + local_loss)
    assert language_model.lm_head.weight.grad is not None
    assert decoder.audio_heads[0].weight.grad is not None


def test_checkpoint_relocation_updates_native_assets(tmp_path: Path) -> None:
    params = {"dit_path": "old", "dav_decoder_path": "old", "dav_encoder_path": "old"}

    relocate_checkpoint_params(params, tmp_path / "checkpoints")

    assert params["dit_path"] == str(tmp_path / "checkpoints" / "music3" / "diffusion_models" / "minimax_music3_dit_fp16.safetensors")
    assert params["dav_encoder_path"] == str(tmp_path / "checkpoints" / "music3" / "official" / "dav.pth")
