from __future__ import annotations

import torch

from arrietty.training.lada_band import _accumulation_group_size


def test_short_last_group_uses_its_own_mean_gradient() -> None:
    values = torch.tensor([1.0, 3.0, 5.0])
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    gradients = []
    for index, value in enumerate(values, 1):
        divisor = _accumulation_group_size(index, total_batches=3, accumulation=2)
        assert divisor == (2 if index <= 2 else 1)
        (parameter * value / divisor).backward()
        if index % 2 == 0 or index == 3:
            gradients.append(parameter.grad.item())
            parameter.grad = None
    assert gradients == [2.0, 5.0]
