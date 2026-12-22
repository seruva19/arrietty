from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError


def _section(**values):
    from arrietty.config_moonbeam import MoonbeamConfig

    return MoonbeamConfig(**values)


def _config(run_mode: str = "generate", **section):
    return SimpleNamespace(
        run_mode=run_mode,
        trainer=SimpleNamespace(model_variant="moonbeam-309m"),
        dataset=SimpleNamespace(manifest_csv=None),
        moonbeam=_section(**section),
    )


def _tiny_config() -> dict:
    config = {
        "hidden_size": 24,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 6,
        "num_key_value_heads": 6,
        "max_len": 16,
        "onset_vocab_size": 10,
        "dur_vocab_size": 10,
        "octave_vocab_size": 13,
        "pitch_class_vocab_size": 14,
        "instrument_vocab_size": 131,
        "velocity_vocab_size": 130,
        "decode_vocab_size": 0,
        "decoder": {"hidden_size": 12, "num_hidden_layers": 2},
    }
    from arrietty.training.moonbeam_tokenizer import MoonbeamTokenizer

    tokenizer = MoonbeamTokenizer(config)
    config["decode_vocab_size"] = tokenizer.decode_vocab_size
    return config


def test_release_pins_and_both_variants() -> None:
    from arrietty.moonbeam_assets import ASSETS, HF_REPO, HF_REVISION, SOURCE_REPO

    assert SOURCE_REPO == ("guozixunnicolas/Moonbeam", "4e2c015c89ae44a9542a7e9a67f9d7098f487ef1")
    assert HF_REPO == "guozixunnicolas/moonbeam-midi-foundation-model"
    assert HF_REVISION == "0fd9afc7b9feca9eee2723fd26f80218484e108c"
    assert ASSETS["moonbeam-309m"].size == 618_898_970
    assert ASSETS["moonbeam-309m"].sha256 == "9bdc14ef0b7075529b58e38fcac6d4ee5f502a598b7c0505755920046a3cf710"
    assert ASSETS["moonbeam-839m"].size == 1_677_779_478
    assert ASSETS["moonbeam-839m"].sha256 == "290255603ee940cfaa59e0dc1ca498cbb090df4747e026e6ab107ca79b9d4c40"


def test_release_pickle_rejected_before_deserialization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from arrietty.moonbeam_assets import convert_release_pickle

    source = tmp_path / "changed.pt"
    source.write_bytes(b"not moonbeam")
    called = False

    def forbidden(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("deserializer must not run")

    monkeypatch.setattr(torch, "load", forbidden)
    with pytest.raises(RuntimeError, match="Refusing to deserialize"):
        convert_release_pickle(source, tmp_path / "model.safetensors", "moonbeam-309m")
    assert called is False


def test_conversion_uses_weights_only_after_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file
    import arrietty.moonbeam_assets as assets

    source, destination = tmp_path / "release.pt", tmp_path / "model.safetensors"
    source.write_bytes(b"verified by test double")
    calls = []
    monkeypatch.setattr(assets, "validate_release_pickle", lambda path, variant: calls.append((path, variant)))

    def load(path, *, map_location, weights_only):
        calls.append((Path(path), map_location, weights_only))
        return {"model_state_dict": {"module.weight": torch.ones(2, 3)}}

    monkeypatch.setattr(torch, "load", load)
    assets.convert_release_pickle(source, destination, "moonbeam-309m")
    assert calls == [(source, "moonbeam-309m"), (source, "cpu", True)]
    assert set(load_file(str(destination))) == {"weight"}


def test_config_continuation_and_fail_closed_conditional(tmp_path: Path) -> None:
    from arrietty.config_moonbeam import MoonbeamConfig, validate_moonbeam_config

    validate_moonbeam_config(_config())
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_moonbeam_config(_config("train"))
    with pytest.raises(ConfigError, match="user-supplied"):
        validate_moonbeam_config(_config(generation_mode="conditional"))
    with pytest.raises(ConfigError, match="interval"):
        validate_moonbeam_config(_config(generation_mode="infill", infill_start_seconds=4, infill_end_seconds=2,
                                         conditional_adapter_path=tmp_path, indexed_tokens_path=tmp_path))
    parsed = MoonbeamConfig.from_dict(
        {"prompt_midi": "", "max_seq_len": "128", "metadata_json": "{}"}, base_dir=tmp_path
    )
    assert parsed.prompt_midi is None
    assert parsed.max_seq_len == 128


def test_compound_labels_use_absolute_inputs_and_delta_onset_targets() -> None:
    from arrietty.training.moonbeam_tokenizer import MoonbeamTokenizer

    tokenizer = MoonbeamTokenizer(_tiny_config())
    compounds = tokenizer.encode_compounds(
        [[5, 2, 4, 0, 3, 64], [8, 3, 4, 2, 3, 60]], add_sos=True, add_eos=True
    )
    labels = tokenizer.labels_for_compounds(compounds)
    assert compounds[1][0] == 5 and compounds[2][0] == 8
    assert labels[1][1] == tokenizer.attribute_offsets[0] + 5
    assert labels[2][1] == tokenizer.attribute_offsets[0] + 3
    assert labels[0] == tokenizer.sos_label
    assert labels[-1] == tokenizer.eos_label


def test_native_objective_is_six_teacher_forced_subevents() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.moonbeam_model import MoonbeamForCausalLM
    from arrietty.training.moonbeam_tokenizer import MoonbeamTokenizer

    deterministic = torch.are_deterministic_algorithms_enabled()
    deterministic_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill_uninitialized = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        config = _tiny_config()
        tokenizer = MoonbeamTokenizer(config)
        compounds = tokenizer.encode_compounds(
            [[0, 2, 4, 0, 0, 64], [2, 3, 4, 2, 0, 60]], add_sos=True, add_eos=True
        )
        labels = tokenizer.labels_for_compounds(compounds)
        model = MoonbeamForCausalLM(config)
        translations = [
            module.translation_bias
            for module in model.modules()
            if hasattr(module, "translation_bias")
        ]
        assert len(translations) == 5
        assert all(torch.isfinite(value).all() for value in translations)
        output = model(
            torch.tensor([compounds]), labels=torch.tensor([labels]),
            attention_mask=torch.ones(1, len(compounds), dtype=torch.bool),
        )
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = fill_uninitialized
        torch.use_deterministic_algorithms(deterministic, warn_only=deterministic_warn_only)
    assert output.loss is not None and torch.isfinite(output.loss)
    assert output.generation_logits is not None
    assert output.generation_logits.shape[:2] == (len(compounds) - 1, 6)
    assert output.valid_subevents == (len(compounds) - 1) * 6
    output.loss.backward()
    assert model.decoder.gru.weight_ih_l0.grad is not None


def test_lora_targets_exact_upstream_families_including_embedding() -> None:
    pytest.importorskip("torch")
    from arrietty.training.moonbeam import TARGET_FAMILIES, inject_moonbeam_lora, moonbeam_lora_state_dict
    from arrietty.training.moonbeam_model import MoonbeamForCausalLM

    config = _tiny_config()
    model = MoonbeamForCausalLM(config)
    replaced = inject_moonbeam_lora(model, rank=2, alpha=4, dropout=0)
    assert len(replaced) == config["num_hidden_layers"] * 4 + 4
    assert {name.rsplit(".", 1)[-1] for name in replaced} == set(TARGET_FAMILIES)
    assert "decoder_embedding" in replaced
    assert len(moonbeam_lora_state_dict(model)) == len(replaced) * 2
    assert {name.rsplit(".", 1)[-1] for name, parameter in model.named_parameters() if parameter.requires_grad} == {
        "lora_A", "lora_B"
    }


def test_backend_contract_product_files_and_documented_release_gaps(project_root: Path) -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import moonbeam as backend

    assert backend_attribute("moonbeam", "READINESS") is backend.READINESS
    assert backend.RUNTIME_CONTRACT["train"][2] == "train_moonbeam"
    assert backend.RUNTIME_CONTRACT["generate"][2] == "generate_moonbeam"
    assert backend.ADAPTER_TARGETS.split(",") == list(
        __import__("arrietty.training.moonbeam", fromlist=["TARGET_FAMILIES"]).TARGET_FAMILIES
    )
    for relative in (
        "configs/moonbeam/example.yaml", "configs/moonbeam/workflow-training.json",
        "configs/moonbeam/workflow-inference.json", "docs/backends/moonbeam/README.md",
    ):
        assert (project_root / relative).is_file(), relative
    documentation = (project_root / "docs/backends/moonbeam/README.md").read_text(encoding="utf-8")
    assert "Only continuation and training are available" in documentation
    assert "Conditional ComMU needs a matching adapter" in documentation
    assert "`indexed_tokens_dict.json`" in documentation
    assert "ATEPP-Bach assets are not published" in documentation
    assert "conditional and infill modes fail closed" in documentation
    inference = json.loads((project_root / "configs/moonbeam/workflow-inference.json").read_text(encoding="utf-8"))
    types = {node["type"] for node in inference["nodes"]}
    assert {"model_moonbeam", "runtime_moonbeam", "moonbeam_data", "moonbeam_sampling", "inference_moonbeam"} <= types
