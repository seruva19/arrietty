from __future__ import annotations

from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "VersBand"


@pytest.fixture(scope="module")
def stock_ae():
    torch = pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    pytest.importorskip("taming")

    from arrietty.training.versband_runtime import instantiate_ae, source_context

    config = SimpleNamespace(
        trainer=SimpleNamespace(vendor_repo=VENDOR),
        versband=SimpleNamespace(ae_checkpoint_path=None),
    )
    torch.manual_seed(190)
    with source_context(VENDOR):
        model = instantiate_ae(config).cpu().train()
        model.learning_rate = 1e-4
        optimizers, schedulers = model.configure_optimizers()
        yield torch, model, optimizers, schedulers


def test_stock_ae_optimizer_ownership_and_two_branch_updates(stock_ae) -> None:
    torch, model, optimizers, schedulers = stock_ae
    generator_optimizer, discriminator_optimizer = optimizers
    from arrietty.training.versband import _train_ae_batch

    assert schedulers == []
    assert type(generator_optimizer) is torch.optim.Adam
    assert type(discriminator_optimizer) is torch.optim.Adam
    assert {group["betas"] for group in generator_optimizer.param_groups} == {(0.5, 0.9)}
    assert {group["betas"] for group in discriminator_optimizer.param_groups} == {(0.5, 0.9)}

    expected_generator = {
        id(parameter)
        for parameter in chain(
            model.encoder.parameters(),
            model.decoder.parameters(),
            model.quant_conv.parameters(),
            model.post_quant_conv.parameters(),
        )
    }
    expected_discriminator = {id(parameter) for parameter in model.loss.discriminator.parameters()}
    actual_generator = {id(parameter) for group in generator_optimizer.param_groups for parameter in group["params"]}
    actual_discriminator = {id(parameter) for group in discriminator_optimizer.param_groups for parameter in group["params"]}
    assert actual_generator == expected_generator
    assert actual_discriminator == expected_discriminator
    assert actual_generator.isdisjoint(actual_discriminator)
    assert id(model.loss.logvar) not in actual_generator | actual_discriminator

    assert model.loss.discriminator_iter_start == 80001
    assert model.loss.perceptual_weight == 0.0
    assert model.loss.r1_reg_weight == 3

    inputs = torch.randn(1, 80, 64)
    generator_before = model.quant_conv.weight.detach().clone()
    discriminator_before = next(model.loss.discriminator.parameters()).detach().clone()

    generator_loss, discriminator_loss, generator_log, discriminator_log = _train_ae_batch(
        model,
        inputs,
        generator_optimizer,
        discriminator_optimizer,
        max_grad_norm=1.0,
        batch_step=0,
    )
    assert torch.isfinite(torch.tensor(generator_loss))
    assert torch.isfinite(torch.tensor(discriminator_loss))
    assert torch.isfinite(generator_log["train/nll_loss"])
    assert torch.isfinite(generator_log["train/kl_loss"])
    assert generator_log["train/disc_factor"].item() == 0.0
    assert discriminator_loss > 0.0
    assert torch.isfinite(discriminator_log["train/r1_prnalty"])
    assert not torch.equal(generator_before, model.quant_conv.weight.detach())
    assert not torch.equal(discriminator_before, next(model.loss.discriminator.parameters()).detach())

    boundary_generator_loss, boundary_discriminator_loss, boundary_generator_log, boundary_discriminator_log = _train_ae_batch(
        model,
        inputs,
        generator_optimizer,
        discriminator_optimizer,
        max_grad_norm=1.0,
        batch_step=80001,
    )
    assert torch.isfinite(torch.tensor(boundary_generator_loss))
    assert torch.isfinite(torch.tensor(boundary_discriminator_loss))
    assert boundary_generator_log["train/disc_factor"].item() == 2.0
    assert torch.isfinite(boundary_discriminator_log["train/r1_prnalty"])


def test_stock_ae_checkpoint_contains_and_reads_full_loss_state(stock_ae, tmp_path: Path) -> None:
    torch, model, _, _ = stock_ae
    from arrietty.training.versband_runtime import _state, checkpoint_state

    state = checkpoint_state(model)["state_dict"]
    assert "loss.logvar" in state
    assert any(name.startswith("loss.discriminator.") for name in state)
    assert "encoder.conv_in.weight" in state
    assert "decoder.conv_out.weight" in state

    checkpoint = tmp_path / "ae.ckpt"
    torch.save({"state_dict": state}, checkpoint)
    restored = _state(checkpoint)
    assert restored.keys() == state.keys()
    torch.testing.assert_close(restored["loss.logvar"], state["loss.logvar"])
    torch.testing.assert_close(restored["loss.discriminator.main.0.weight"], state["loss.discriminator.main.0.weight"])
    torch.testing.assert_close(restored["encoder.conv_in.weight"], state["encoder.conv_in.weight"])

