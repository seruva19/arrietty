from pathlib import Path

import pytest

from arrietty.model_backends import tria


def _fields(definition):
    return {field["key"]: field["default"] for field in definition["fields"]}


def test_model_node_exposes_asset_selection_not_derived_paths(tmp_path: Path) -> None:
    definition = tria.build_node_definitions(tmp_path, {})[tria.MODEL_NODE_TYPE]
    model = _fields(definition)
    backend_root = tmp_path / "checkpoints" / "tria"
    assert Path(model["checkpoints_dir"]) == backend_root
    assert model["model_variant"] == "tria-fsl"
    assert {"source_dir", "checkpoint_path", "dac_path"}.isdisjoint(model)
    assert definition["summary_fields"] == ["model_variant", "checkpoints_dir"]


@pytest.mark.parametrize("variant,upstream", [
    ("tria-fsl", "small_musdb_moises_fsl_2b"),
    ("tria-musdb-moises", "small_musdb_moises_2b"),
    ("tria-distilled-tiny-fsl", "distilled_tiny_musdb_moises_fsl_2b"),
])
def test_compile_adds_selected_variant_once_and_preserves_audio_gate(
    tmp_path: Path, variant: str, upstream: str,
) -> None:
    backend_root = tmp_path / "checkpoints" / "tria"
    payload = {
        "run_mode": "generate",
        "dataset": {},
        "quality": {"audio_fail_run": True},
        "trainer": {"checkpoints_dir": str(backend_root), "learning_rate": 1e-4,
                    "weight_decay": 1e-6},
        "lora": {"rank": 8, "alpha": 16},
        "eval": {"adapter_path": str(tmp_path / "adapter")},
    }
    tria.extend_compile_payload(
        payload,
        model_node={"params": {"model_variant": variant, "max_steps": 7, "cfg_dropout": 0.35}},
        optional_inputs={"paired_data": {"params": {}}, "sampler": {"params": {}}},
        output_dir=tmp_path / "out",
    )
    root = backend_root / variant
    assert Path(payload["tria"]["source_dir"]) == root / "source"
    assert Path(payload["tria"]["checkpoint_path"]) == root / f"pretrained/tria/{upstream}/latest/model.pt"
    assert Path(payload["tria"]["dac_path"]) == root / "pretrained/tokenizer/dac/dac_44.1kHz_7.7kbps.pt"
    assert payload["tria"]["max_steps"] == 7
    assert payload["tria"]["cfg_dropout"] == pytest.approx(0.35)
    assert f"{variant}/{variant}" not in Path(payload["tria"]["checkpoint_path"]).as_posix()
    assert payload["quality"]["audio_fail_run"] is True
