from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from arrietty.config import ConfigError
from arrietty.training.songgen import (
    _batch_examples,
    _enable_gradient_checkpointing,
    _normalize_accumulated_gradients,
)


def _accumulated_gradient(microbatches: list[torch.Tensor]) -> torch.Tensor:
    weight = torch.nn.Parameter(torch.tensor(0.25))
    for values in microbatches:
        loss = ((weight - values) ** 2).mean()
        (loss * len(values)).backward()
    _normalize_accumulated_gradients([weight], sum(len(values) for values in microbatches))
    return weight.grad.detach().clone()


@pytest.mark.parametrize(
    "microbatches",
    [
        [torch.tensor([1.0, 2.0]), torch.tensor([4.0])],
        [torch.tensor([1.0, 2.0])],
    ],
    ids=["uneven-microbatches", "short-final-group"],
)
def test_songgen_accumulation_matches_whole_group_example_mean(
    microbatches: list[torch.Tensor],
) -> None:
    accumulated = _accumulated_gradient(microbatches)
    weight = torch.nn.Parameter(torch.tensor(0.25))
    values = torch.cat(microbatches)
    ((weight - values) ** 2).mean().backward()

    torch.testing.assert_close(accumulated, weight.grad)


def test_songgen_batch_examples_uses_tensor_batch_dimension() -> None:
    assert _batch_examples({"metadata": ["one"], "labels": torch.zeros(3, 8, 10)}) == 3
    with pytest.raises(ConfigError, match="no batched tensor"):
        _batch_examples({"metadata": "one"})


def test_songgen_checkpointing_requests_nonreentrant_execution() -> None:
    calls: list[dict[str, object]] = []
    model = SimpleNamespace(
        gradient_checkpointing_enable=lambda **kwargs: calls.append(kwargs)
    )

    _enable_gradient_checkpointing(model)

    assert calls == [
        {"gradient_checkpointing_kwargs": {"use_reentrant": False}}
    ]


def test_songgen_training_keeps_session_open_through_backward_and_save(monkeypatch, tmp_path) -> None:
    from contextlib import contextmanager
    from arrietty.training import songgen

    events = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))
            self.decoder = torch.nn.Module()
            self.decoder.model = torch.nn.Module()
            self.decoder.model.decoder = torch.nn.Module()
            self.decoder.model.decoder.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
            self.decoder.save_pretrained = lambda _path: events.append("save")

        def forward(self, **batch):
            assert events == ["open"]
            return SimpleNamespace(loss=(self.weight * batch["input_ids"]).square().mean())

    model = Model()
    monkeypatch.setattr(songgen, "materialize_preprocessed_dataset", lambda *_args, **_kwargs: tmp_path)
    monkeypatch.setattr(songgen, "_training_objects", lambda *_args: (model, [{"input_ids": torch.ones(1)}]))

    @contextmanager
    def session(current, _config, **kwargs):
        assert current is model and kwargs["mode"] == "train"
        assert tuple(kwargs["blocks"]) == tuple(model.decoder.model.decoder.layers)
        events.append("open")
        try:
            yield
        finally:
            events.append("close")

    monkeypatch.setattr(songgen, "optimize_loaded_model", session)
    config = SimpleNamespace(trainer=SimpleNamespace(device="cpu", precision="fp32", learning_rate=0.01,
        weight_decay=0.0, gradient_accumulation=1, epochs=1, warmup_steps=0, scheduler_type="constant",
        max_grad_norm=1.0, save_every=0))
    songgen.train_songgen_lora(config, run_dir=tmp_path, log_event=lambda *_args: None,
                              update_metrics=lambda *_args: None)
    assert events == ["open", "save", "close"]
    assert model.weight.item() < 1.0
