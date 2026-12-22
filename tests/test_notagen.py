from __future__ import annotations

import math
from pathlib import Path

import pytest

from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.config import ConfigError
from arrietty.notagen_assets import FILES, REVISION, download_notagen_checkpoints, missing_notagen_checkpoints


def test_notagen_training_template_compiles_symbolic_lora(tmp_path: Path) -> None:
    config = compile_graph_spec(_template_graph(tmp_path, "notagen"), project_root=tmp_path).config
    assert config.trainer.backend == "notagen"
    assert config.trainer.model_variant == "notagen-x"
    assert config.lora.target_modules == ["c_attn", "c_proj", "c_fc"]
    assert config.notagen.abc_column == "abc_path"


def test_notagen_inference_template_has_renderer(tmp_path: Path) -> None:
    graph = _inference_template_graph(tmp_path, "notagen")
    assert {node["type"] for node in graph["nodes"]} >= {"notagen_abc_data", "notagen_sampling", "notagen_renderer"}
    next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.run_mode == "generate"
    assert config.lora.target_modules == ["c_attn", "c_proj", "c_fc"]


def test_notagen_contract_has_real_training_and_generation() -> None:
    from arrietty.model_backends.notagen import RUNTIME_CONTRACT

    assert RUNTIME_CONTRACT["train"][2] == "train_notagen_lora"
    assert RUNTIME_CONTRACT["generate"][2] == "generate_notagen"


def test_notagen_asset_registry_covers_every_variant(tmp_path: Path) -> None:
    assert set(FILES) == {"notagen-small", "notagen-medium", "notagen-large", "notagen-x"}
    assert missing_notagen_checkpoints(tmp_path, "notagen-x") == [str(Path("notagen-x") / FILES["notagen-x"])]


def test_notagen_download_is_pinned(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return tmp_path / kwargs["filename"]

    monkeypatch.setattr("arrietty.notagen_assets.hf_hub_download", fake_download)
    download_notagen_checkpoints(tmp_path, "notagen-small")
    assert calls[0]["revision"] == REVISION == "46b9f1466410ed702ca2f63d529524f406b7b30d"


class _Patchilizer:
    @staticmethod
    def split_bars(lines):
        return [part for line in lines for part in line.split("|") if part]


@pytest.mark.parametrize(
    ("abc", "message"),
    [
        ("X:1\n[V:1]Caf\N{LATIN SMALL LETTER E WITH ACUTE}|\n", "7-bit ASCII"),
        ("X:1\nK:C\nC D E F|\n", "no [V:n] ABC body"),
        ("X:1\n[V:1]|||\n", "no trainable ABC bars"),
    ],
)
def test_notagen_rejects_invalid_training_abc(abc: str, message: str, tmp_path: Path) -> None:
    import re
    from arrietty.training.notagen_data import _validate_trainable_abc

    with pytest.raises(ConfigError, match=re.escape(message)):
        _validate_trainable_abc(abc, tmp_path / "score.abc", _Patchilizer())


def test_notagen_accepts_ascii_voice_bars(tmp_path: Path) -> None:
    from arrietty.training.notagen_data import _validate_trainable_abc

    _validate_trainable_abc("X:1\nK:C\n[V:1]C D E F|G A B c|\n", tmp_path / "score.abc", _Patchilizer())


def test_notagen_generation_seeds_every_upstream_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    import torch
    from arrietty.training import notagen

    calls = []
    monkeypatch.setattr(notagen.random, "seed", lambda seed: calls.append(("python", seed)))
    monkeypatch.setattr(np.random, "seed", lambda seed: calls.append(("numpy", seed)))
    monkeypatch.setattr(torch, "manual_seed", lambda seed: calls.append(("torch", seed)))
    notagen._seed_generation(17)
    assert calls == [("python", 17), ("numpy", 17), ("torch", 17)]


def test_notagen_training_audit_detects_only_actual_trainable_update() -> None:
    import torch
    from arrietty.training.notagen import _optimizer_step, _training_state_audit

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = torch.nn.Linear(3, 2)
            self.base.requires_grad_(False)
            self.lora_A = torch.nn.Parameter(torch.ones(2, 2))
            self.lora_B = torch.nn.Parameter(torch.zeros(2, 2))
            self.register_buffer("fixed_scale", torch.tensor(2.0))

        def forward(self, value):
            return self.base(value) + (value[:, :2] @ self.lora_A @ self.lora_B)

    model = TinyModel()
    trainable = [value for value in model.parameters() if value.requires_grad]
    before = _training_state_audit(model)
    optimizer = torch.optim.AdamW(trainable, lr=0.05, weight_decay=0.0)
    loss = model(torch.ones(1, 3)).square().mean()
    loss.backward()
    norm, learning_rate = _optimizer_step(optimizer, trainable, 1.0)
    after = _training_state_audit(model)

    assert math.isfinite(norm) and norm > 0
    assert learning_rate == 0.05
    assert before["frozen_sha256"] == after["frozen_sha256"]
    assert before["frozen_tensors"] == after["frozen_tensors"] == 3
    assert before["trainable"]["lora_B"]["sha256"] != after["trainable"]["lora_B"]["sha256"]
    assert before["trainable_sha256"] != after["trainable_sha256"]


def test_notagen_training_audit_detects_frozen_mutation() -> None:
    import torch
    from arrietty.training.notagen import _training_state_audit

    model = torch.nn.Linear(2, 2)
    model.weight.requires_grad_(False)
    before = _training_state_audit(model)
    with torch.no_grad():
        model.weight.add_(1)
    after = _training_state_audit(model)

    assert before["frozen_sha256"] != after["frozen_sha256"]
    assert before["trainable"] == after["trainable"]


def test_notagen_optimizer_boundary_rejects_zero_gradient() -> None:
    import torch
    from arrietty.training.notagen import _optimizer_step

    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    (parameter.sum() * 0).backward()
    with pytest.raises(ConfigError, match="gradient norm must be finite and positive"):
        _optimizer_step(optimizer, [parameter], 1.0)
    assert torch.equal(parameter, torch.ones(2))


def test_notagen_reduced_stream_becomes_renderable_abc() -> None:
    from arrietty.training.notagen import _normalize_renderable_abc

    reduced = "X:1\n%Romantic\nV:2 treble\n[r:0/0][V:1]C D E F|[V:2]C, D, E, F,|\n"
    normalized = _normalize_renderable_abc(reduced)

    assert "[r:" not in normalized
    assert all(header in normalized for header in ("M:4/4", "L:1/4", "K:C", "V:1 treble"))
