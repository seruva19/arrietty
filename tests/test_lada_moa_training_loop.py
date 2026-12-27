from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from arrietty.configs.training import TrainerConfig
from arrietty.training import lada_band as training
from arrietty.training.lada_band_runtime import load_lada_band_adapter


class TinyPredictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        attention = nn.Module()
        attention.q_proj = nn.Linear(4, 4, bias=False)
        attention.v_proj = nn.Linear(4, 4, bias=False)
        attention.o_proj = nn.Linear(4, 4, bias=False)
        layer = nn.Module()
        layer.self_attn = attention
        self.lm = nn.Module()
        self.lm.layers = nn.ModuleList([layer])
        self.to_logits = nn.Linear(4, 16_384, bias=False)

    def forward(self, vocal, accompaniment, valid, prefixes, prefix_mask):
        del vocal, valid, prefix_mask
        inputs = F.one_hot(accompaniment.remainder(4), num_classes=4).float()
        attention = self.lm.layers[0].self_attn
        hidden = attention.o_proj(attention.q_proj(inputs) + attention.v_proj(inputs))
        logits = self.to_logits(hidden)
        if prefixes is not None:
            blank = logits.new_zeros((logits.shape[0], prefixes.shape[1], logits.shape[-1]))
            logits = torch.cat((blank, logits), dim=1)
        return logits


def test_moa_trainer_saves_reloadable_periodic_and_final_adapters(tmp_path, monkeypatch) -> None:
    torch.manual_seed(11)
    model = TinyPredictor()
    base_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    tokens = torch.arange(26, dtype=torch.long).remainder(4)
    prepared = {
        "vocal_tokens_path": tmp_path / "vocal.npy", "accompaniment_tokens_path": tmp_path / "accompaniment.npy",
        "vocal_ids": tokens, "accompaniment_ids": tokens,
        "prefix": torch.zeros(2, 768), "where": "tiny official pair",
    }
    monkeypatch.setattr(training, "read_rows", lambda _config: [prepared])
    monkeypatch.setattr(training, "prepare_row", lambda row: row)
    monkeypatch.setattr(training, "load_predictor", lambda _config: model)
    section = SimpleNamespace(
        adapter_kind="moa", objective_preset="official", moa_rank=2, moa_num_experts=2,
        moa_alpha=4.0, moa_dropout=0.0, moa_router_temperature=1.0,
        moa_target_modules="q_proj,v_proj,o_proj", moa_layers=(0,), moa_last_n_layers=0,
        duration_seconds=1.0, condition_dropout=0.0, rtd_weight=0.0,
    )
    trainer = TrainerConfig(
        checkpoints_dir=tmp_path, backend="lada_band", model_variant="lada-band-1b",
        device="cpu", gradient_checkpointing=False, learning_rate=1e-3,
        weight_decay=0.0, batch_size=1, gradient_accumulation=1, epochs=1,
        warmup_steps=0, scheduler_type="constant", max_grad_norm=1.0, save_every=1,
    )
    config = SimpleNamespace(lada_band=section, trainer=trainer, eval=SimpleNamespace(seed=0))
    metrics = []
    training.train_lada_band_lora(
        config, run_dir=tmp_path, log_event=lambda *_args: None,
        update_metrics=lambda step, total, values: metrics.append((step, total, values)),
    )

    assert len(metrics) == 1 and torch.isfinite(torch.tensor(metrics[0][2]["loss"]))
    assert metrics[0][2]["rtd_loss"] == 0.0
    for relative in ("checkpoints/epoch-0001", "final_adapter"):
        adapter = tmp_path / relative
        assert (adapter / "adapter_model.safetensors").is_file()
        reloaded = TinyPredictor()
        reloaded.load_state_dict(base_state)
        assert load_lada_band_adapter(reloaded, adapter, "lada-band-1b") == "arrietty-lada-band-moa-v1"
        x = tokens.unsqueeze(0)
        with torch.no_grad():
            torch.testing.assert_close(
                reloaded(x, x, torch.ones_like(x, dtype=torch.bool), None, None),
                model(x, x, torch.ones_like(x, dtype=torch.bool), None, None),
            )
