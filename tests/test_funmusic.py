from __future__ import annotations

import csv
from pathlib import Path

import pytest

from arrietty.config import RunConfig
from arrietty.checkpoints import missing_checkpoints
from arrietty.graph_compile import compile_graph_spec
from arrietty.training.funmusic import _normalize_adapter_key, _variant_config, build_funmusic_generate_command, build_funmusic_train_command, extract_funmusic_checkpoint_adapters, prepare_funmusic_config, prepare_funmusic_data_lists
from arrietty.config_base import ConfigError


def _config(tmp_path: Path) -> RunConfig:
    vendor = tmp_path / "FunMusic"
    (vendor / "inspiremusic" / "bin").mkdir(parents=True)
    (vendor / "inspiremusic" / "bin" / "train.py").write_text("", encoding="utf-8")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["funmusic_parquet", "split"])
        writer.writeheader()
        writer.writerows([
            {"funmusic_parquet": "train.parquet", "split": "train"},
            {"funmusic_parquet": "cv.parquet", "split": "validation"},
        ])
    return RunConfig.from_dict({
        "project_name": "funmusic-test", "output_dir": str(tmp_path / "out"),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": "funmusic", "vendor_repo": str(vendor), "checkpoints_dir": str(tmp_path / "checkpoints"), "model_variant": "InspireMusic-1.5B", "num_workers": 1},
        "lora": {"rank": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"]},
    })


def test_prepares_split_data_lists_and_lora_command(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.trainer.gradient_checkpointing = True
    train_list, cv_list = prepare_funmusic_data_lists(config, tmp_path / "run")
    assert train_list.read_text(encoding="utf-8").strip().endswith("train.parquet")
    assert cv_list.read_text(encoding="utf-8").strip().endswith("cv.parquet")
    command = build_funmusic_train_command(config, tmp_path / "run", train_list, cv_list, tmp_path / "train.yaml")
    assert Path(command[5]).name == "runtime_entry.py"
    assert command[6] == "funmusic-train"
    assert command[command.index("--quantization-mode") + 1] == "none"
    assert "--lora" in command
    assert command[command.index("--lora_rank") + 1] == "8"
    targets = command.index("--lora_target_modules")
    assert command[targets + 1 : targets + 3] == ["q_proj", "v_proj"]
    from arrietty.training.funmusic_train import _parser
    args, _vendor = _parser().parse_known_args(command[7:])
    assert args.gradient_checkpointing


def test_repairs_vendor_relative_path_after_manifest_materialization(tmp_path: Path) -> None:
    config = _config(tmp_path)
    parquet = config.trainer.vendor_repo / "examples" / "sample.tar"
    parquet.parent.mkdir(parents=True)
    parquet.touch()
    materialized = tmp_path / "output" / "node" / "dataset.materialized.csv"
    materialized.parent.mkdir(parents=True)
    materialized.write_text(
        "funmusic_parquet,split\n../../vendor/FunMusic/examples/sample.tar,train\n"
        "../../vendor/FunMusic/examples/sample.tar,validation\n",
        encoding="utf-8",
    )
    config.dataset.manifest_csv = materialized

    train_list, cv_list = prepare_funmusic_data_lists(config, tmp_path / "run")

    assert train_list.read_text(encoding="utf-8").strip() == str(parquet.resolve())
    assert cv_list.read_text(encoding="utf-8").strip() == str(parquet.resolve())


def test_generated_config_uses_configured_model_assets(tmp_path: Path) -> None:
    config = _config(tmp_path)
    source = config.trainer.vendor_repo / "examples" / "music_generation" / "conf" / "inspiremusic_1.5b.yaml"
    source.parent.mkdir(parents=True)
    source.write_text(
        "basemodel_path: '../../pretrained_models/InspireMusic-1.5B/'\n"
        "generator_path: '../../pretrained_models/InspireMusic-1.5B/music_tokenizer'\n"
        "train_conf:\n"
        "    lr: 0.0001\n    warmup_steps: 100\n    max_epoch: 10\n    grad_clip: 5\n"
        "    accum_grad: 2\n    log_interval: 10\n    save_per_step: 100\n",
        encoding="utf-8",
    )

    generated = prepare_funmusic_config(config, tmp_path / "run").read_text(encoding="utf-8")

    model_root = (tmp_path / "checkpoints" / "InspireMusic-1.5B").resolve().as_posix()
    assert f"basemodel_path: '{model_root}'" in generated
    assert f"generator_path: '{model_root}/music_tokenizer'" in generated


def test_rejects_unknown_model_variant(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="trainer.model_variant"):
        payload = {
            "project_name": "funmusic-test",
            "output_dir": str(tmp_path / "out"),
            "dataset": {"manifest_csv": str(tmp_path / "missing.csv")},
            "trainer": {
                "backend": "funmusic",
                "vendor_repo": str(tmp_path / "FunMusic"),
                "checkpoints_dir": str(tmp_path / "checkpoints"),
                "model_variant": "unknown",
            },
        }
        from arrietty.config import RunConfig
        RunConfig.from_dict(payload)


def test_normalizes_funmusic_checkpoint_key_for_peft() -> None:
    key = "llm.model.base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"

    assert _normalize_adapter_key(key) == "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"


def test_exports_every_funmusic_epoch_as_peft_adapter(tmp_path: Path) -> None:
    import os
    import torch
    from safetensors.torch import load_file

    config = _config(tmp_path)
    source = tmp_path / "run" / "funmusic" / "lora"
    source.mkdir(parents=True)
    for epoch in (2, 1):
        torch.save({
            "llm.model.layers.0.q_proj.lora_A.default.weight": torch.ones(2, 3),
            "llm.model.layers.0.q_proj.lora_B.default.weight": torch.full((3, 2), float(epoch)),
        }, source / f"epoch_{epoch}_whole.pt")
        # Copying checkpoints can make the lower epoch appear newer on disk.
        os.utime(source / f"epoch_{epoch}_whole.pt", (100 - epoch, 100 - epoch))

    adapters = extract_funmusic_checkpoint_adapters(config, tmp_path / "run")

    assert [path.name for path in adapters] == ["epoch-0001", "epoch-0002"]
    assert all((path / "adapter_config.json").is_file() for path in adapters)
    tensor = load_file(adapters[1] / "adapter_model.safetensors")["layers.0.q_proj.lora_B.weight"]
    assert tensor.mean().item() == 2.0


def test_builds_adapter_aware_generation_command(tmp_path: Path) -> None:
    config = _config(tmp_path)

    command = build_funmusic_generate_command(
        config, tmp_path / "train.yaml", tmp_path / "cv.list", tmp_path / "adapter", tmp_path / "samples"
    )

    assert Path(command[1]).name == "runtime_entry.py"
    assert command[2] == "funmusic-infer"
    assert command[command.index("--adapter-path") + 1] == str(tmp_path / "adapter")
    assert command[command.index("--seed") + 1] == str(config.eval.seed)
    assert command[command.index("--output-sample-rate") + 1] == "48000"
    assert "--fast" not in command


@pytest.mark.parametrize(
    ("variant", "config_name"),
    [
        ("InspireMusic-Base-24kHz", "inspiremusic_base_24khz.yaml"),
        ("InspireMusic-1.5B-24kHz", "inspiremusic_1.5b_24khz.yaml"),
    ],
)
def test_declares_each_published_24khz_variant(variant: str, config_name: str) -> None:
    assert _variant_config(variant) == config_name


@pytest.mark.parametrize("variant", ["InspireMusic-Base-24kHz", "InspireMusic-1.5B-24kHz"])
def test_24khz_generation_routes_fast_mono_output(tmp_path: Path, variant: str) -> None:
    config = _config(tmp_path)
    config.trainer.model_variant = variant

    command = build_funmusic_generate_command(
        config, tmp_path / "train.yaml", tmp_path / "cv.list", tmp_path / "adapter", tmp_path / "samples"
    )

    assert command[command.index("--output-sample-rate") + 1] == "24000"
    assert "--fast" in command


def test_15b_24khz_uses_and_validates_checkpoint_config(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.trainer.model_variant = "InspireMusic-1.5B-24kHz"
    model_root = tmp_path / "checkpoints" / config.trainer.model_variant
    model_root.mkdir(parents=True)
    (model_root / "inspiremusic.yaml").write_text(
        "sample_rate: 24000\nllm_input_size: 1536\nllm_output_size: 1536\n"
        "basemodel_path: old\ngenerator_path: old\ntrain_conf:\n"
        "    lr: 0.1\n    warmup_steps: 1\n    max_epoch: 1\n    grad_clip: 1\n"
        "    accum_grad: 1\n    log_interval: 1\n    save_per_step: 1\n",
        encoding="utf-8",
    )

    generated = prepare_funmusic_config(config, tmp_path / "run").read_text(encoding="utf-8")

    assert f"basemodel_path: '{model_root.resolve().as_posix()}'" in generated


def test_24khz_rejects_incompatible_explicit_config(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.trainer.model_variant = "InspireMusic-Base-24kHz"
    wrong = tmp_path / "48khz.yaml"
    wrong.write_text("sample_rate: 48000\nllm_input_size: 896\nllm_output_size: 896\n", encoding="utf-8")
    config.funmusic.config_path = wrong

    with pytest.raises(ConfigError, match="Do not reuse a 48-kHz config"):
        prepare_funmusic_config(config, tmp_path / "run")


def test_15b_24khz_preflight_requires_published_config(tmp_path: Path) -> None:
    variant = "InspireMusic-1.5B-24kHz"
    root = tmp_path / variant
    root.mkdir()
    for name in ("llm.pt", "flow.pt", "music_tokenizer", "wavtokenizer"):
        path = root / name
        path.mkdir() if "." not in name else path.touch()

    incomplete = missing_checkpoints(tmp_path, variant, backend="funmusic")
    assert f"{variant}/inspiremusic.yaml" in incomplete
    assert f"{variant}/music_tokenizer/config.json" in incomplete
    assert f"{variant}/wavtokenizer/model.pt" in incomplete
    (root / "inspiremusic.yaml").touch()
    assert missing_checkpoints(tmp_path, variant, backend="funmusic") == incomplete


@pytest.mark.parametrize(
    ("slug", "variant"),
    [("base-24khz", "InspireMusic-Base-24kHz"), ("1.5b-24khz", "InspireMusic-1.5B-24kHz")],
)
def test_24khz_workflows_compile_round_trip(slug: str, variant: str) -> None:
    import json

    project_root = Path(__file__).resolve().parents[1]
    for mode in ("training", "inference"):
        graph = json.loads(
            (project_root / "configs" / "funmusic" / f"workflow-{mode}-{slug}.json").read_text(encoding="utf-8")
        )
        compiled = compile_graph_spec(graph, project_root=project_root).config
        assert compiled.trainer.model_variant == variant
        assert compiled.run_mode == ("train" if mode == "training" else "generate")
