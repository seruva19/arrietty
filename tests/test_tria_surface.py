"""TRIA graph keeps training pairs and inference conditioning distinct."""

from pathlib import Path

from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.config_tria import (NON_FSL_VARIANT, NON_FSL_MODEL_VARIANT,
                                  DISTILLED_VARIANT, DISTILLED_MODEL_VARIANT)


def test_tria_training_and_inference_contracts() -> None:
    root = Path(__file__).resolve().parents[1]
    training = _template_graph(root, "tria")
    inference = _inference_template_graph(root, "tria")
    pair = next(node for node in training["nodes"] if node["id"] == "pairs")
    assert {"rhythm_column", "target_column"} <= pair["params"].keys()
    assert "timbre_column" not in pair["params"]
    sample = next(node for node in inference["nodes"] if node["id"] == "sampling")
    assert sample["params"]["rhythm_wav"] != sample["params"]["timbre_wav"]
    train_config = compile_graph_spec(training, project_root=root).config
    infer_config = compile_graph_spec(inference, project_root=root).config
    assert train_config.tria.rhythm_column == "rhythm_wav_path"
    assert train_config.tria.target_column == "target_wav_path"
    assert infer_config.tria.rhythm_wav != infer_config.tria.timbre_wav
    assert infer_config.tria.adapter_path is None
    assert infer_config.tria.sampling_steps == 8
    assert infer_config.tria.top_p == 0.85
    assert infer_config.tria.top_k is None
    assert infer_config.tria.mask_temperature == 10.5
    assert infer_config.tria.guidance_scale == 2.0
    assert infer_config.tria.causal_bias == 1.0
    assert infer_config.tria.prefix_duration_seconds == 1.0
    assert infer_config.tria.buffer_duration_seconds == 7.0
    assert train_config.tria.cfg_dropout == 0.2

    sample["params"].update(top_p=0.7, top_k=32, guidance_scale=3.0,
                            prefix_duration_seconds=0.5, buffer_duration_seconds=5.0)
    adjusted = compile_graph_spec(inference, project_root=root).config.tria
    assert (adjusted.top_p, adjusted.top_k, adjusted.guidance_scale) == (0.7, 32, 3.0)
    assert (adjusted.prefix_duration_seconds, adjusted.buffer_duration_seconds) == (0.5, 5.0)


def test_additional_variants_compile_from_both_graphs() -> None:
    root = Path(__file__).resolve().parents[1]
    for selected, variant in ((NON_FSL_MODEL_VARIANT, NON_FSL_VARIANT),
                              (DISTILLED_MODEL_VARIANT, DISTILLED_VARIANT)):
        for template in (_template_graph, _inference_template_graph):
            graph = template(root, "tria")
            model = next(node for node in graph["nodes"] if node["id"] == "model")
            model["params"]["model_variant"] = selected
            config = compile_graph_spec(graph, project_root=root).config
            assert config.trainer.model_variant == selected
            assert config.tria.variant == variant
            assert variant in str(config.tria.checkpoint_path)
