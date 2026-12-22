from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError


def _config(run_mode: str = "generate", **section):
    from arrietty.config_aria import AriaConfig

    return SimpleNamespace(
        run_mode=run_mode,
        trainer=SimpleNamespace(model_variant="medium-gen"),
        dataset=SimpleNamespace(manifest_csv=None),
        aria=AriaConfig(**section),
    )


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("directory_output", [False, True])
def test_generation_retains_each_external_output_in_run_artifacts(
    tmp_path: Path, monkeypatch, count: int, directory_output: bool,
) -> None:
    pytest.importorskip("torch")
    import sys
    from types import ModuleType

    from arrietty.training import aria, magenta_rnn
    from arrietty.training.artifact_index import build_artifact_index

    class MidiDict:
        @staticmethod
        def from_midi(_path):
            return object()

    class Tokenizer:
        def detokenize(self, tokens):
            class Midi:
                def to_midi(self):
                    return self

                def save(self, path):
                    Path(path).write_text(f"midi {tokens[0]}", encoding="utf-8")

            return Midi()

    class Model:
        def eval(self):
            return self

    package = ModuleType("ariautils")
    package.__path__ = []
    midi_module = ModuleType("ariautils.midi")
    midi_module.MidiDict = MidiDict
    monkeypatch.setitem(sys.modules, "ariautils", package)
    monkeypatch.setitem(sys.modules, "ariautils.midi", midi_module)
    monkeypatch.setattr(aria, "aria_tokenizer", lambda: Tokenizer())
    monkeypatch.setattr(aria, "_inference_prompt", lambda *_args: [1])
    monkeypatch.setattr(aria, "load_aria", lambda *_args, **_kwargs: Model())
    monkeypatch.setattr(aria, "_cpu_sample", lambda *_args: [[index] for index in range(count)])

    def render(_soundfont, midi, wav):
        wav.write_text(midi.read_text(encoding="utf-8"), encoding="utf-8")
        return 1

    monkeypatch.setattr(magenta_rnn, "render_wav", render)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (external / "unrelated.wav").write_text("unrelated", encoding="utf-8")
    configured = external / "results" if directory_output else external / "chosen.wav"
    primary = configured / "aria.wav" if directory_output else configured
    config = SimpleNamespace(
        aria=SimpleNamespace(prompt_midi=tmp_path / "prompt.mid", prompt_duration_seconds=1.0,
                             max_new_tokens=4, num_outputs=count, soundfont_path=None),
        trainer=SimpleNamespace(device="cpu", vendor_repo=None, model_variant="medium-gen"),
        eval=SimpleNamespace(seed=1, adapter_path=None, audio_output=configured),
    )
    events = []
    aria.generate_aria(config, run_dir=run_dir,
        log_event=lambda _level, _kind, _message, payload: events.append(payload),
        update_metrics=lambda *_args: None)

    outputs = next(event["outputs"] for event in events if event and "outputs" in event)
    assert len(outputs) == count
    for index, output in enumerate(outputs):
        wav = primary if index == 0 else primary.with_name(f"{primary.stem}_{index}.wav")
        for path in (wav, wav.with_suffix(".mid")):
            assert path.read_text(encoding="utf-8") == f"midi {index}"
            assert (run_dir / "samples" / path.name).read_text(encoding="utf-8") == f"midi {index}"
        assert output["wav"] == str(wav)
    indexed = {item["name"] for item in build_artifact_index(run_dir)["artifacts"]}
    assert indexed == {path.name for path in (run_dir / "samples").iterdir()}
    assert len(indexed) == 2 * count
    assert "unrelated.wav" not in indexed


def test_release_source_tokenizer_and_both_weights_are_immutable_pins() -> None:
    from arrietty.aria_assets import (
        ASSETS, BUNDLED_SOURCE_FILES, HF_REPO, HF_REVISION, SOURCE_REPO,
        UTILS_REPO, validate_bundled_aria_source,
    )

    assert SOURCE_REPO == ("EleutherAI/aria", "c2f67bc90b49335543c0249fe00fb84a9337faf8")
    assert UTILS_REPO == ("EleutherAI/aria-utils", "4ed0749d2d70918610f03a5316bf283479ff9d09")
    assert HF_REPO == "loubb/aria-medium-base"
    assert HF_REVISION == "5a1ef36c5007ee10fbe57d61d96725a7244bd2b2"
    assert ASSETS["medium-gen"].filename == "model-gen.safetensors"
    assert ASSETS["medium-gen"].size == 2_634_170_640
    assert ASSETS["medium-gen"].sha256 == "5e6b07ee2680f0044deea30da613d89b12e3e30d012d1812b388d6b8d8306c90"
    assert ASSETS["medium-base"].sha256 == "9057480d90c91e0b9000f365ceafcbd7e21cd1940dc4bb25f1bd328cbe26c28f"
    root = validate_bundled_aria_source()
    assert set(BUNDLED_SOURCE_FILES) == {
        "model.py", "inference/__init__.py", "inference/model_cuda.py",
        "inference/sample_cuda.py", "LICENSE",
    }
    assert (root / "UPSTREAM_NOTICE.md").is_file()


def test_bundled_runtime_uses_package_relative_internal_imports(project_root: Path) -> None:
    runtime = project_root / "src/arrietty/vendors/aria"
    model_cuda = (runtime / "inference/model_cuda.py").read_text(encoding="utf-8")
    sample_cuda = (runtime / "inference/sample_cuda.py").read_text(encoding="utf-8")
    assert "from ..model import ModelConfig" in model_cuda
    assert "from . import sample_min_p, sample_top_p" in sample_cuda
    assert "from .model_cuda import TransformerLM" in sample_cuda
    assert "from aria." not in model_cuda
    assert "from aria." not in sample_cuda
    change_notice = "Modified by Arrietty from EleutherAI/aria revision"
    revision = "c2f67bc90b49335543c0249fe00fb84a9337faf8"
    assert change_notice in model_cuda and revision in model_cuda
    assert change_notice in sample_cuda and revision in sample_cuda


def test_explicit_vendor_checkout_requires_the_pinned_source_inventory(tmp_path: Path) -> None:
    from arrietty.training.aria import _source_context

    source = tmp_path / "upstream"
    (source / "aria").mkdir(parents=True)
    (source / "aria/model.py").write_text("# pinned override fixture\n", encoding="utf-8")
    config = SimpleNamespace(trainer=SimpleNamespace(vendor_repo=source))
    with pytest.raises(ConfigError, match="aria/model.py has sha256"):
        _source_context(config)


def test_model_loader_rejects_schema_compatible_checkpoint_tamper(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    from arrietty.aria_assets import MODEL_CONFIG, aria_provenance
    from arrietty.training.aria import _instantiate_model

    root = tmp_path / "medium-gen"
    root.mkdir()
    # A valid safetensors container with a plausible model key must still be
    # rejected by the real loader boundary before tokenizer/model imports.
    save_file({"model.tok_embeddings.weight": torch.zeros(1, 1)}, str(root / "model.safetensors"))
    (root / "model_config.json").write_text(__import__("json").dumps(MODEL_CONFIG), encoding="utf-8")
    (root / "PROVENANCE.json").write_text(__import__("json").dumps(aria_provenance("medium-gen")), encoding="utf-8")
    config = SimpleNamespace(trainer=SimpleNamespace(
        checkpoints_dir=tmp_path, model_variant="medium-gen", vendor_repo=None,
        gradient_checkpointing=False,
    ))
    with pytest.raises(ConfigError, match="expected 2634170640"):
        _instantiate_model(config, optimized_inference=False)


def test_changed_checkpoint_is_rejected(tmp_path: Path) -> None:
    from arrietty.aria_assets import validate_aria_asset

    candidate = tmp_path / "model.safetensors"
    candidate.write_bytes(b"not aria")
    with pytest.raises(RuntimeError, match="expected"):
        validate_aria_asset(candidate, "medium-gen")


def test_config_validation_and_path_parsing(tmp_path: Path) -> None:
    from arrietty.config_aria import AriaConfig, validate_aria_config

    validate_aria_config(_config())
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_aria_config(_config("train"))
    with pytest.raises(ConfigError, match="exceed 130"):
        validate_aria_config(_config(max_new_tokens=100))
    with pytest.raises(ConfigError, match="top_p"):
        validate_aria_config(_config(top_p=0.2))
    parsed = AriaConfig.from_dict(
        {"prompt_midi": "", "force_end": "false", "max_seq_len": "128", "top_p": "0.9"},
        base_dir=tmp_path,
    )
    assert parsed.prompt_midi is None
    assert parsed.force_end is False
    assert parsed.max_seq_len == 128
    assert parsed.top_p == 0.9


def test_pad_masked_ce_ignores_only_pad_targets() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.aria import pad_masked_cross_entropy

    logits = torch.tensor(
        [[[3.0, 0.0, -2.0], [0.0, 3.0, -2.0], [-8.0, -8.0, 8.0]]],
        requires_grad=True,
    )
    targets = torch.tensor([[0, 1, 2]])
    loss, mask = pad_masked_cross_entropy(logits, targets, pad_id=2)
    expected = torch.nn.functional.cross_entropy(logits[:, :2].reshape(-1, 3), targets[:, :2].reshape(-1))
    assert torch.equal(mask, torch.tensor([[True, True, False]]))
    assert torch.allclose(loss, expected)
    loss.backward()
    assert logits.grad is not None and torch.equal(logits.grad[:, 2], torch.zeros_like(logits.grad[:, 2]))


def test_lora_targets_exactly_five_projection_families() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.aria import EXPECTED_LORA_MODULES, TARGET_FAMILIES, inject_aria_lora
    from arrietty.training.lora_utils import LoRALinear

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name in TARGET_FAMILIES:
                setattr(self, name, torch.nn.Linear(4, 4, bias=False))
            self.norm = torch.nn.LayerNorm(4)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encode_layers = torch.nn.ModuleList(Block() for _ in range(16))
            self.lm_head = torch.nn.Linear(4, 4, bias=False)

    model = Model()
    replaced = inject_aria_lora(model, rank=2, alpha=4, dropout=0.0)
    assert len(replaced) == EXPECTED_LORA_MODULES == 80
    assert {name.rsplit(".", 1)[-1] for name in replaced} == set(TARGET_FAMILIES)
    assert sum(isinstance(module, LoRALinear) for module in model.modules()) == 80
    assert {name.rsplit(".", 1)[-1] for name, parameter in model.named_parameters() if parameter.requires_grad} == {
        "lora_A", "lora_B"
    }

    from arrietty.training.aria import _training_state_audit
    before = _training_state_audit(model)
    first_b = next(parameter for name, parameter in model.named_parameters() if name.endswith("lora_B"))
    first_b.data.add_(1)
    after_lora = _training_state_audit(model)
    assert before["frozen_sha256"] == after_lora["frozen_sha256"]
    assert before["lora"] != after_lora["lora"]
    frozen = next(parameter for name, parameter in model.named_parameters() if not parameter.requires_grad)
    frozen.data.add_(1)
    assert after_lora["frozen_sha256"] != _training_state_audit(model)["frozen_sha256"]


def test_token_window_shift_and_pad_contract() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.aria import collate_token_sequences

    src, target = collate_token_sequences(
        [[0, 7, 8, 1], [0, 9, 1]], max_seq_len=8, pad_id=2,
        device=torch.device("cpu"), rng=__import__("random").Random(0), random_window=False,
    )
    assert src.tolist() == [[0, 7, 8], [0, 9, 1]]
    assert target.tolist() == [[7, 8, 1], [9, 1, 2]]


def test_pitch_augmentation_round_trips_through_tokenizer_contract() -> None:
    from arrietty.training.aria import augment_pitch_tokens

    class FakeTokenizer:
        def decode(self, sequence: list[int]) -> list[int]:
            return sequence

        def export_pitch_aug(self, max_pitch_aug: int):
            assert max_pitch_aug == 5
            return lambda sequence: [token + 100 for token in sequence]

        def encode(self, sequence: list[int]) -> list[int]:
            return sequence

    assert augment_pitch_tokens([1, 2], FakeTokenizer(), 5) == [101, 102]
    assert augment_pitch_tokens([1, 2], FakeTokenizer(), 0) == [1, 2]


def test_bfloat16_base_and_float32_lora_share_an_autocast_forward() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.aria import _model_autocast
    from arrietty.training.lora_utils import LoRALinear

    layer = LoRALinear(
        torch.nn.Linear(4, 3, bias=False).to(torch.bfloat16),
        rank=2, alpha=2, dropout=0.0, bias_mode="none",
    )
    with _model_autocast(layer, torch.device("cpu")):
        result = layer(torch.ones(2, 4, dtype=torch.bfloat16))
    assert result.shape == (2, 3)


def test_one_step_schedule_reports_the_rate_consumed_by_optimizer() -> None:
    torch = pytest.importorskip("torch")

    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([parameter], lr=3e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 1.0 - 0.9 * min(1.0, max(0.0, step / 1)),
    )
    parameter.grad = torch.tensor(1.0)
    active = float(optimizer.param_groups[0]["lr"])
    optimizer.step()
    scheduler.step()
    assert active == pytest.approx(3e-4)
    assert scheduler.get_last_lr()[0] == pytest.approx(3e-5)


def test_backend_contract_and_product_files(project_root: Path) -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import aria as backend

    assert backend_attribute("aria", "READINESS") is backend.READINESS
    assert backend.RUNTIME_CONTRACT["train"][2] == "train_aria"
    assert backend.RUNTIME_CONTRACT["generate"][2] == "generate_aria"
    assert backend.ADAPTER_TARGETS.split(",") == list(__import__("arrietty.training.aria", fromlist=["TARGET_FAMILIES"]).TARGET_FAMILIES)
    for relative in (
        "configs/aria/example.yaml", "configs/aria/workflow-training.json",
        "configs/aria/workflow-inference.json", "docs/backends/aria/README.md",
    ):
        assert (project_root / relative).is_file(), relative
