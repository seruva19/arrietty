import torch

from arrietty.training.heartlib import _accumulation_group_examples


def test_partial_accumulation_group_matches_full_group_mean_gradient() -> None:
    # Five examples, batch size two, accumulation two => groups [4, 1].
    # Exercise the first group with an uneven final microbatch shape as well by
    # comparing the generic scaling rule for a three-example group [2, 1].
    inputs = torch.tensor([1.0, 2.0, 4.0])
    targets = torch.tensor([0.0, 1.0, 3.0])

    reference = torch.nn.Parameter(torch.tensor(0.5))
    (((reference * inputs - targets) ** 2).mean()).backward()

    accumulated = torch.nn.Parameter(torch.tensor(0.5))
    batches = (inputs[:2], inputs[2:])
    target_batches = (targets[:2], targets[2:])
    for batch_index, (values, expected) in enumerate(zip(batches, target_batches)):
        per_example = (accumulated * values - expected) ** 2
        denominator = _accumulation_group_examples(
            batch_index, batches=2, batch_size=2, examples=3, accumulation=2,
        )
        (per_example.sum() / denominator).backward()

    assert torch.allclose(accumulated.grad, reference.grad)


def test_short_final_group_is_not_divided_by_configured_accumulation() -> None:
    assert _accumulation_group_examples(
        4, batches=5, batch_size=2, examples=9, accumulation=4,
    ) == 1
