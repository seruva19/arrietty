import json

import pytest
import yaml

from arrietty.acestep_runner import resolve_acestep_variant
from arrietty.checkpoint_catalog import VARIANT_REPOS, VARIANT_REVISIONS
from arrietty.checkpoint_paths import expected_variant_dir
from arrietty.config import RunConfig
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from scripts.validate_workflows import validate_inference_draft


@pytest.mark.parametrize(("suffix", "shift"), [("shift1", 1.0), ("shift3", 3.0), ("continuous", 3.0)])
def test_turbo_variant_studio_workflows(project_root, suffix, shift):
    variant = f"turbo_{suffix}"
    directory = project_root / "configs" / "acestep"
    preset = directory / f"variant-turbo-{suffix}.yaml"
    config = RunConfig.from_dict(yaml.safe_load(preset.read_text(encoding="utf-8")), base_dir=directory)
    assert config.trainer.model_variant == variant
    assert config.acestep.shift == shift
    folder = f"acestep-v15-turbo-{suffix}"
    assert resolve_acestep_variant(variant) == folder
    assert expected_variant_dir(config.trainer.checkpoints_dir, variant).name == folder
    assert VARIANT_REPOS[variant] == f"ACE-Music/{folder}"
    assert len(VARIANT_REVISIONS[variant]) == 40
    fields = _node_type_map(project_root)["model_acestep"]["fields"]
    assert variant in next(field["options"] for field in fields if field["key"] == "model_variant")

    for form in ("training", "inference", "inference-review"):
        path = directory / f"workflow-{form}-turbo-{suffix}.json"
        graph = json.loads(path.read_text(encoding="utf-8"))
        if form == "training":
            compiled = compile_graph_spec(graph, project_root=project_root)
        else:
            status, compiled, required = validate_inference_draft(graph, backend="acestep", project_root=project_root)
            assert status == "bound_compile" and required is None
            assert compiled.config.run_mode == "generate"
            assert compiled.config.eval.compare_base == (form == "inference-review")
        assert compiled.config.trainer.model_variant == variant
        assert compiled.config.acestep.shift == shift
