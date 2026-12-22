import pytest
import torch
from safetensors.torch import load_file

from arrietty.config import ConfigError
from arrietty.training import multilora as multi


def test_flow_schedule_and_projection():
    assert multi.flow_schedule(2, 3).tolist() == [1, 0.75, 0]
    cond = torch.tensor([[1., 0.]])
    delta, state = multi.projected_guidance(cond, torch.ones_like(cond))
    assert delta.tolist() == [[0, 1]] and state.tolist() == [[1, 1]]
    for solver in ("euler", "ab3", "midpoint", "heun", "dpmpp_2m"):
        output = multi.sample_dit_flow(lambda x, t: torch.ones_like(x), cond, solver=solver, steps=4)
        torch.testing.assert_close(output, cond - 1)


def test_merge_rules_and_export(tmp_path):
    a, b = torch.eye(2)
    a, b = a[None], b[None]
    merge = multi.merge_multiple_adapters
    assert torch.equal(merge([a, b], [2, -1]), 2*a - b)
    torch.testing.assert_close(merge([a, b], [0.5, 0.5], method="slerp"), (a+b)/2**0.5)
    assert torch.equal(merge([a, b], method="ties"), a+b)
    assert torch.equal(merge([a, b], method="dare", drop_rate=0), a+b)
    assert torch.equal(merge([a, b], method="dare", seed=3), merge([a, b], method="dare", seed=3))
    path = tmp_path / "stack.safetensors"
    multi.export_single_file_safetensors(path, {"layer": a+b})
    state = load_file(path)
    assert torch.equal(state["lora_layer.lora_up.weight"] @ state["lora_layer.lora_down.weight"], a+b)
    with pytest.raises(ConfigError, match="overwrite"):
        multi.export_single_file_safetensors(path, {"layer": b})


def test_controller_removes_native_hooks(tmp_path):
    slot = multi.MultiLoraSlot(tmp_path, dit_scale=0.5, step_interval_start=0.5)
    controller = multi.MultiLoraController([slot])
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    x = torch.ones(1, 2)
    base = model(x)
    torch.save({"0.lora_A": torch.eye(2), "0.lora_B": torch.eye(2)}, tmp_path / "lora.pt")
    with controller.attach(model, "dit", {0: (tmp_path, dict(rank=2, alpha=2, target_modules=["0"]))}):
        torch.testing.assert_close(model(x), base)
        controller.set_step(1, 2)
        torch.testing.assert_close(model(x), base + 0.5)
    torch.testing.assert_close(model(x), base)


@pytest.mark.parametrize("ranks", [None, [], {"": 2}, {" ": 2}, {1: 2}, {"missing": 2}])
def test_invalid_rank_map(tmp_path, ranks):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    torch.save({"0.lora_A": torch.eye(2), "0.lora_B": torch.eye(2)}, tmp_path / "lora.pt")
    meta = dict(rank=2, alpha=2, target_modules=["0"], adapter_options={"rank_map": ranks})
    controller = multi.MultiLoraController([multi.MultiLoraSlot(tmp_path)])
    with pytest.raises(ConfigError, match="rank_map"), controller.attach(model, "dit", {0: (tmp_path, meta)}):
        pytest.fail("invalid rank map accepted")


@pytest.mark.parametrize("name", ["0", "transformer.0"])
def test_wrapped_rank_map(tmp_path, name):
    model = torch.nn.Module()
    model.transformer = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
    torch.save({"transformer.0.lora_A": torch.ones(1, 2), "transformer.0.lora_B": torch.ones(2, 1)},
               tmp_path / "lora.pt")
    meta = dict(backend="diffrhythm2", rank=2, alpha=1, matched_modules=["0"],
                adapter_options={"rank_map": {name: 1}})
    controller = multi.MultiLoraController([multi.MultiLoraSlot(tmp_path)])
    base = model.transformer(torch.eye(2))
    with controller.attach(model, "dit", {0: (tmp_path, meta)}):
        torch.testing.assert_close(model.transformer(torch.eye(2)), base + 1)
    meta["adapter_options"]["rank_map"]["1"] = 1
    with pytest.raises(ConfigError, match="rank_map"), controller.attach(model, "dit", {0: (tmp_path, meta)}):
        pytest.fail("missing wrapped projection accepted")


def test_native_adapter_metadata_and_static_stack(tmp_path):
    from copy import deepcopy
    from arrietty.config import RunConfig
    from arrietty.config_music_policies import MultiLoraStack
    from arrietty.training import lora_utils

    config = RunConfig(project_name="test", output_dir=tmp_path)
    config.lora.adapter_kind = "dora"
    model = torch.nn.Sequential(torch.nn.Linear(3, 4))
    source = deepcopy(model)
    lora_utils.apply_lora_adapters(source, target_modules=["0"], rank=2, alpha=2, dropout=0,
                                  bias_mode="none", **config.lora.adapter_options())
    with torch.no_grad():
        source[0].lora_B.fill_(0.25)
    adapter = lora_utils.save_final_lora_adapter(
        run_dir=tmp_path, model=source, metadata={"rank": 2, "alpha": 2, "matched_modules": ["0"], **lora_utils.adapter_metadata(config)},
    )
    config.multilora_stack = MultiLoraStack((multi.MultiLoraSlot(adapter),))
    x = torch.eye(3)
    with lora_utils.inference_stack(model, config, "lm"):
        torch.testing.assert_close(model(x), source(x))
    assert not model[0]._forward_hooks
