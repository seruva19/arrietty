import pytest
import torch

from arrietty.training.lr_schedule import build_lr_scheduler, lr_multiplier


def test_lr_multiplier_supports_warmup_and_all_exposed_schedules() -> None:
    assert lr_multiplier(0, total_steps=10, warmup_steps=2, scheduler_type="constant") == pytest.approx(0.5)
    assert lr_multiplier(2, total_steps=10, warmup_steps=2, scheduler_type="constant") == pytest.approx(1.0)
    assert lr_multiplier(6, total_steps=10, warmup_steps=2, scheduler_type="linear") == pytest.approx(0.5)
    assert lr_multiplier(6, total_steps=10, warmup_steps=2, scheduler_type="cosine") == pytest.approx(0.5)


def test_scheduler_changes_optimizer_learning_rate() -> None:
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    scheduler = build_lr_scheduler(
        optimizer, total_steps=4, warmup_steps=0, scheduler_type="linear",
    )

    optimizer.step()
    scheduler.step()

    assert scheduler.get_last_lr()[0] < 0.01
