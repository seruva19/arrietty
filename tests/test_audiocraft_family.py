from __future__ import annotations

import csv
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.training.audiocraft_data import read_audiocraft_rows
from arrietty.training.audiocraft import _magnet_loss, _magnet_mask
from arrietty.training.audiocraft import _move_audiocraft_model, _sync_model_device
from arrietty.training.grad_accum import accumulation_sample_weight


@pytest.mark.parametrize("values,batch_size,accumulation,expected_gradients", [
    ([1.0, 3.0, 9.0], 1, 2, [2.0, 9.0]),
    ([1.0, 3.0, 9.0], 2, 2, [13.0 / 3.0]),
    ([1.0, 3.0, 9.0, 11.0, 17.0], 2, 2, [6.0, 17.0]),
])
def test_audiocraft_accumulation_uses_actual_sample_count(
    values: list[float], batch_size: int, accumulation: int, expected_gradients: list[float],
) -> None:
    import torch

    parameter = torch.nn.Parameter(torch.tensor(1.0))
    gradients = []
    batches = list(range(0, len(values), batch_size))
    for index, start in enumerate(batches, 1):
        chunk = values[start:start + batch_size]
        mean_loss = torch.stack([parameter * value for value in chunk]).mean()
        (mean_loss * accumulation_sample_weight(index, len(values), batch_size,
                                                accumulation, len(chunk))).backward()
        if index % accumulation == 0 or index == len(batches):
            gradients.append(parameter.grad.item())
            parameter.grad = None
    assert gradients == pytest.approx(expected_gradients)


@pytest.mark.parametrize("backend", ["jasco", "magnet", "musicgen_style", "audiogen"])
def test_audiocraft_template_compiles_training_and_inference(tmp_path: Path, backend: str) -> None:
    training = compile_graph_spec(_template_graph(tmp_path, backend), project_root=tmp_path).config
    inference_graph = _inference_template_graph(tmp_path, backend)
    next(node for node in inference_graph["nodes"] if node["id"] == "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    inference = compile_graph_spec(inference_graph, project_root=tmp_path).config
    assert training.trainer.backend == backend
    assert training.audiocraft.caption_column == "caption"
    assert inference.run_mode == "generate"
    module = __import__(f"arrietty.model_backends.{backend}", fromlist=["RUNTIME_CONTRACT"])
    assert module.RUNTIME_CONTRACT["train"][2] == "train_audiocraft_lora"


@pytest.mark.parametrize("backend", ["jasco", "magnet", "musicgen", "musicgen_style", "audiogen"])
def test_audiocraft_inference_graph_can_select_frozen_base(tmp_path: Path, backend: str) -> None:
    graph = _inference_template_graph(tmp_path, backend)
    selector = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    selector["params"]["selected_checkpoint_path"] = ""
    selector["params"]["selected_checkpoint_step"] = None
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.run_mode == "generate"
    assert config.eval.adapter_path is None


@pytest.mark.parametrize("device_name,precision", [("cpu", "fp16"), ("cuda:0", "fp16"),
                                                  ("cuda:0", "bf16"), ("cuda:0", "fp32")])
def test_audiocraft_move_refreshes_model_device_and_autocast(device_name: str, precision: str) -> None:
    import torch

    class Autocast:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    device = torch.device(device_name)
    model = SimpleNamespace(
        lm=SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=device)])),
        device=torch.device("cpu"), autocast=Autocast(enabled=False),
    )

    _sync_model_device(model, device, precision=precision)

    assert model.device == device
    assert model.autocast.kwargs == ({"enabled": False} if device.type == "cpu" or precision == "fp32" else
                                     {"enabled": True, "device_type": "cuda",
                                      "dtype": torch.bfloat16 if precision == "bf16" else torch.float16})


def test_audiocraft_sync_accepts_unindexed_current_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    class Autocast:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    model = SimpleNamespace(
        lm=SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=torch.device("cuda:0"))])),
        device=torch.device("cpu"), autocast=Autocast(enabled=False),
    )

    _sync_model_device(model, torch.device("cuda"))

    assert model.device == torch.device("cuda:0")
    assert model.autocast.kwargs["device_type"] == "cuda"


def test_audiocraft_sync_rejects_different_explicit_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    model = SimpleNamespace(
        lm=SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=torch.device("cuda:0"))])),
        device=torch.device("cpu"), autocast=SimpleNamespace(),
    )

    with pytest.raises(ConfigError, match=r"remained on cuda:0, expected cuda:1"):
        _sync_model_device(model, torch.device("cuda:1"))


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("backend,precision,expected_dtype", [
    ("jasco", "bf16", "bfloat16"), ("jasco", "fp32", None),
    ("audiogen", "bf16", "bfloat16"), ("audiogen", "fp32", None),
    ("musicgen_style", "bf16", "float16"),
])
def test_audiocraft_train_generate_move_uses_backend_precision(
    training: bool, backend: str, precision: str, expected_dtype: str | None,
) -> None:
    import torch

    class Autocast:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Module:
        def __init__(self):
            self.device = torch.device("cpu")
            self.training = False

        def to(self, device):
            self.device = device
            return self

        def train(self, mode=True):
            self.training = mode
            return self

        def eval(self):
            return self.train(False)

        def parameters(self):
            return iter([SimpleNamespace(device=self.device)])

    config = SimpleNamespace(trainer=SimpleNamespace(backend=backend, precision=precision))
    model = SimpleNamespace(lm=Module(), compression_model=Module(),
                            device=torch.device("cpu"), autocast=Autocast(enabled=False))
    device = torch.device("cuda:0")

    _move_audiocraft_model(config, model, device, training=training)

    assert model.device == device
    assert model.lm.training is training
    assert model.compression_model.device == device
    assert model.compression_model.training is False
    assert model.autocast.kwargs == ({"enabled": False} if expected_dtype is None else
                                     {"enabled": True, "device_type": "cuda",
                                      "dtype": getattr(torch, expected_dtype)})


def test_audiocraft_manifest_resolves_controls(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    with wave.open(str(audio), "wb") as handle:
        handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(32000)
        handle.writeframes(b"\0\0" * 3200)
    manifest = tmp_path / "data.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_path", "caption", "reference_audio_path"])
        writer.writeheader(); writer.writerow({"audio_path": "clip.wav", "caption": "jazz trio", "reference_audio_path": "clip.wav"})
    config = RunConfig.from_dict({"project_name": "style", "output_dir": str(tmp_path / "out"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 30},
        "trainer": {"backend": "musicgen_style", "model_variant": "musicgen-style",
                    "checkpoints_dir": str(tmp_path / "models"), "vendor_repo": str(tmp_path / "vendor")}})
    row = read_audiocraft_rows(config)[0]
    assert Path(row["reference_audio_path"]) == audio.resolve()


def test_magnet_mask_uses_exact_count_with_one_token_minimum() -> None:
    import torch

    probabilities = torch.tensor([0.0, 0.49, 1.0])
    mask = _magnet_mask(probabilities, frames=4)

    assert mask.sum(dim=1).tolist() == [1, 2, 4]


def test_default_magnet_workflow_uses_ten_second_clip_window(tmp_path: Path) -> None:
    config = compile_graph_spec(_template_graph(tmp_path, "magnet"), project_root=tmp_path).config

    assert config.trainer.model_variant == "magnet-small-10secs"
    assert config.dataset.max_duration == 10


def _magnet_payload(tmp_path: Path, variant: str) -> dict:
    return {
        "project_name": "magnet-test",
        "output_dir": str(tmp_path / "output"),
        "dataset": {"manifest_csv": str(tmp_path / "data.csv"), "max_duration": 10},
        "trainer": {
            "backend": "magnet",
            "model_variant": variant,
            "checkpoints_dir": str(tmp_path / "models"),
            "vendor_repo": str(tmp_path / "vendor"),
        },
    }


@pytest.mark.parametrize("variant", ["magnet-small-10secs", "magnet-medium-10secs"])
def test_ten_second_magnet_variants_reject_longer_duration(tmp_path: Path, variant: str) -> None:
    payload = _magnet_payload(tmp_path, variant)
    payload["audiocraft"] = {"duration_seconds": 11}

    with pytest.raises(ConfigError, match="between 0 and 10 seconds"):
        RunConfig.from_dict(payload)


def test_thirty_second_magnet_variant_accepts_thirty_seconds(tmp_path: Path) -> None:
    payload = _magnet_payload(tmp_path, "magnet-small-30secs")
    payload["dataset"]["max_duration"] = 30
    payload["audiocraft"] = {"duration_seconds": 30}

    assert RunConfig.from_dict(payload).audiocraft.duration_seconds == 30


def test_magnet_loss_is_finite_when_sampled_probability_is_zero(monkeypatch) -> None:
    import torch
    from types import SimpleNamespace

    calls = 0

    def controlled_rand(shape, *, device=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            return torch.ones(shape, device=device)
        return torch.arange(shape[-1], device=device, dtype=torch.float32).expand(shape)

    class LM:
        special_token_id = 8

        def compute_predictions(self, inputs, _unused, conditions, *, stage):
            assert (inputs[:, stage] == self.special_token_id).sum() == 1
            return SimpleNamespace(logits=torch.zeros((*inputs.shape, 8), requires_grad=True))

    monkeypatch.setattr(torch, "rand", controlled_rand)
    loss = _magnet_loss(LM(), torch.zeros((1, 2, 4), dtype=torch.long), {})

    assert torch.isfinite(loss)
