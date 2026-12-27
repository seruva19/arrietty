from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_normalize import normalize_graph_spec
from arrietty.graph_shared import GRAPH_VERSION
from arrietty.graph_storage import (
    list_saved_graph_workflows,
    load_graph_workflow,
    materialize_graph_run,
    save_graph_workflow,
)
from arrietty.graph_templates import _inference_template_graph, _template_graph


_MISSING = object()

def test_concurrent_same_name_runs_get_distinct_graph_snapshots(tmp_path: Path) -> None:
    config = SimpleNamespace(project_name="Same name", eval=None)

    def materialize(revision: int):
        graph = {
            "version": GRAPH_VERSION, "name": "Same name", "edges": [],
            "nodes": [{"id": "input", "type": "dataset_source", "params": {"revision": revision}}],
        }
        return materialize_graph_run(SimpleNamespace(config=config, graph=graph, yaml_text=f"revision: {revision}"), tmp_path)

    with ThreadPoolExecutor(max_workers=4) as executor:
        snapshots = list(executor.map(materialize, range(8)))

    assert len({graph_path.parent for _, graph_path in snapshots}) == 8
    for revision, (config_path, graph_path) in enumerate(snapshots):
        assert config_path.parent == graph_path.parent
        assert config_path.read_text(encoding="utf-8") == f"revision: {revision}"
        assert json.loads(graph_path.read_text(encoding="utf-8"))["nodes"][0]["params"]["revision"] == revision


@pytest.mark.parametrize("version", [_MISSING, None, 7, 9, "8", 8.0, True])
@pytest.mark.parametrize("boundary", ["normalize", "compile", "save"])
def test_explicit_current_version_is_required(tmp_path: Path, version, boundary: str) -> None:
    graph = {"name": "draft", "nodes": [], "edges": []}
    if version is not _MISSING:
        graph["version"] = version
    before = deepcopy(graph)
    with pytest.raises(ConfigError, match="(?i)graph version"):
        if boundary == "normalize":
            normalize_graph_spec(graph, tmp_path)
        elif boundary == "compile":
            compile_graph_spec(graph, project_root=tmp_path)
        else:
            save_graph_workflow(graph, name="draft", project_root=tmp_path)
    assert graph == before


def test_catalog_skips_invalid_workflows_but_direct_load_stays_strict(tmp_path: Path, caplog) -> None:
    from starlette.testclient import TestClient

    from arrietty.api import create_app
    from arrietty.contracts import discover_project_paths

    (tmp_path / "web").mkdir()
    paths = discover_project_paths(tmp_path)
    paths.graph_configs.mkdir(parents=True, exist_ok=True)
    (paths.graph_configs / "old.json").write_text(
        json.dumps({"name": "old", "graph": {"version": 7, "nodes": [], "edges": []}}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="(?i)graph version"):
        load_graph_workflow("old", tmp_path)
    graph = {"version": GRAPH_VERSION, "nodes": [], "edges": []}
    saved = save_graph_workflow(graph, name="Valid", project_root=tmp_path)
    assert list_saved_graph_workflows(tmp_path) == [saved]
    assert "old.json" in caplog.text
    (paths.graph_configs / "broken.json").write_text("{", encoding="utf-8")
    with TestClient(create_app(tmp_path, trusted_test_client=True)) as client:
        response = client.get("/api/graphs/catalog")
    assert response.status_code == 200
    assert response.json()["saved_workflows"] == [{"name": "Valid", "slug": saved.slug}]
    assert "broken.json" in caplog.text
    with pytest.raises(ConfigError, match="(?i)graph version"):
        materialize_graph_run(SimpleNamespace(graph={"version": 7}), tmp_path)


def test_current_draft_storage_round_trip(tmp_path: Path) -> None:
    graph = {"version": GRAPH_VERSION, "name": "draft", "nodes": [], "edges": []}
    saved = save_graph_workflow(graph, name="draft", project_root=tmp_path)
    loaded = load_graph_workflow(saved.slug, tmp_path)
    assert loaded.graph == saved.graph
    assert loaded.graph["version"] == GRAPH_VERSION


def test_normalization_preserves_current_nodes_and_layout(tmp_path: Path) -> None:
    graph = {
        "version": GRAPH_VERSION,
        "name": "  ",
        "nodes": [
            {"id": "model", "type": "model_acestep", "params": {}, "position": {"x": 17, "y": 19}},
            {"id": "optimizer", "type": "optimizer", "params": None},
        ],
        "edges": [],
    }
    before = deepcopy(graph)
    normalized = normalize_graph_spec(graph, tmp_path)
    assert graph == before
    assert normalized["version"] == GRAPH_VERSION
    assert normalized["name"] == "Untitled Graph"
    assert [node["type"] for node in normalized["nodes"]] == ["model_acestep", "optimizer"]
    assert normalized["nodes"][0]["position"] == {"x": 17.0, "y": 19.0}
    assert normalized["nodes"][1]["params"] == {}
    assert normalized["edges"] == []


def test_malformed_edges_and_params_are_not_discarded(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Graph edges must be objects"):
        normalize_graph_spec({"version": GRAPH_VERSION, "nodes": [], "edges": ["bad"]}, tmp_path)
    with pytest.raises(ConfigError, match="Node params must be a mapping"):
        normalize_graph_spec({
            "version": GRAPH_VERSION,
            "nodes": [{"id": "optimizer", "type": "optimizer", "params": []}],
            "edges": [],
        }, tmp_path)


def test_song_regions_validation_remains_active(tmp_path: Path) -> None:
    graph = {
        "version": GRAPH_VERSION,
        "nodes": [{"id": "regions", "type": "song_regions_editor", "params": {"unexpected": 1}}],
        "edges": [],
    }
    with pytest.raises(ConfigError, match="unsupported parameters"):
        normalize_graph_spec(graph, tmp_path)


def test_current_catalog_types_and_template_versions(project_root: Path) -> None:
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_shared import MODEL_BACKENDS, RUNTIME_NODE_TYPES
    from arrietty.graph_templates import _graph_templates

    definitions = _node_type_map(project_root)
    assert {"model_acestep", "model_songbloom", "optimizer", "acestep_guidance"} <= definitions.keys()
    assert {"songbloom_prompt", "songbloom_lyrics", "songbloom_sketch", "songbloom_loss", "songbloom_condition_dropout"} <= definitions.keys()
    assert {"workspace", "training_run", "runtime", "training_loop", "memory_policy", "conditioning", "acestep_tensor_cache"}.isdisjoint(definitions)
    assert MODEL_BACKENDS["model_acestep"] == "acestep"
    assert MODEL_BACKENDS["model_songbloom"] == "songbloom"
    assert "runtime" not in RUNTIME_NODE_TYPES
    templates = _graph_templates(project_root, definitions)
    assert templates
    for template in templates:
        assert template["graph"]["version"] == GRAPH_VERSION, template["name"]


@pytest.mark.parametrize("preset_key", ["preset", "few_shot_preset"])
def test_studio_training_policy_roundtrip(project_root: Path, preset_key: str) -> None:
    from arrietty.config import RunConfig
    from arrietty.graph_catalog import _node_type_map

    catalog = _node_type_map(project_root)
    graph = _template_graph(project_root, "tangoflux", catalog)
    adapter = next(node for node in graph["nodes"] if node["type"] == "lora_adapter")
    policies = {
        "preference_rl": dict(grpo_mode="tempflow_grpo", grpo_temporal_decay=1.5, grpo_min_temporal_weight=0.2,
                              grpo_branch_steps=6, grpo_diversity_penalty_weight=0.12, grpo_ode_solver="midpoint"),
        "music_flow": dict(midi_repa_weight=0.3, self_flow_weight=0.2, self_flow_t_gap=0.25,
                           self_flow_loss_mode="mse", self_flow_allow_extra_forward=True),
        "few_shot": dict(preset="small_16_50", vram_budget_gb=12, max_crop_seconds=25, freeze_ar_branch=True,
                         vocal_separation_prestep=True, spectral_delta_w_diagnostics=True),
        "lora_adapter": dict(lora_pro_enabled=True, lora_pro_eps=2e-6, lora_pro_allow_loraplus_compose=True),
    }
    for kind, values in policies.items():
        fields = {field["key"]: field for field in catalog[kind]["fields"]}
        for key in values:
            field = fields["few_shot_preset" if key == "preset" else key]
            assert field["help"].strip()
            if isinstance(values[key], str):
                assert field["kind"] == "select" and values[key] in field["options"]
        if kind == "lora_adapter":
            adapter["params"].update(values)
            continue
        params = dict(values)
        if kind == "few_shot":
            params[preset_key] = params.pop("preset")
        if kind == "preference_rl":
            assert fields["grpo_branch_steps"]["step"] == 1
            assert fields["grpo_mode"]["default"] == "legacy_single_step"
        graph["nodes"].append(dict(id=kind, type=kind, params=params))
        graph["edges"].append(dict(source=kind, source_port=kind, target="trainer", target_port=kind))

    config = compile_graph_spec(graph, project_root).config
    for cfg in (config, RunConfig.from_dict(config.to_dict(), validate=False)):
        for kind, values in policies.items():
            section = getattr(cfg, {"lora_adapter": "lora", "music_flow": "tangoflux"}.get(kind, kind))
            assert {key: getattr(section, key) for key in values} == values


def test_public_catalog_sink_ports_match_current_contract(project_root: Path) -> None:
    from arrietty.graph_nodes import _node_type_catalog
    from arrietty.graph_paths import _default_paths
    from arrietty.model_backends.registry import iter_backend_modules

    catalog = {definition["type"]: definition for definition in _node_type_catalog(project_root)}
    modules = list(iter_backend_modules())
    backends = {str(module.BACKEND) for module in modules}
    assert len(modules) == len(backends) == 172
    assert sum(definition.get("role") == "inference_sink" for definition in catalog.values()) == 172
    assert {
        definition["backend"]
        for definition in catalog.values()
        if definition.get("role") == "inference_sink"
    } == backends

    from arrietty.config_music_policies import DIFFUSION_BACKENDS, FLOW_BACKENDS, VENDOR_BRIDGES, VOCAL_BACKENDS

    def policy_ports(backend, training):
        controls = []
        if backend in DIFFUSION_BACKENDS | FLOW_BACKENDS:
            controls.append(("music_flow", "Music Flow"))
        if training and backend in VENDOR_BRIDGES:
            controls.append(("music_preparation", "Music Dataset Preparation"))
        if training and backend in VOCAL_BACKENDS:
            controls.append(("vocal_options", "Vocal Training"))
        controls.extend([("multilora_stack", "Multi-LoRA Stack"), ("reward_scorer", "Reward Scorer"),
                         ("preference_rl", "Preference RL")])
        if training:
            controls.append(("few_shot", "Few-Shot"))
        return [dict(key=key, kind=key, label=label, required=False, allowed_source_roles=["conditioning_policy"])
                for key, label in controls]

    defaults = _default_paths(project_root)
    for module in modules:
        backend = str(module.BACKEND)
        assets_port = {
            "key": "assets", "label": "model assets", "kind": "model_assets",
            "required": True, "allowed_source_roles": ["asset_provisioner"],
            "allowed_source_backends": [backend],
        }
        inference = catalog[f"inference_{backend}"]
        assert inference["role"] == "inference_sink"
        assert catalog[f"assets_{backend}"]["role"] == "asset_provisioner"
        inference_inputs = inference["inputs"]
        assert sum(port["key"] == "assets" for port in inference_inputs) == 1, backend
        runtime = next(port for port in inference_inputs if port["key"] == "runtime")
        assert runtime.get("required", True) is False, backend

        trainer_type = getattr(module, "TRAINER_NODE_TYPE", None)
        if bool(getattr(module, "TRAINING_SUPPORTED", True)) and trainer_type is not None:
            raw_inputs = list(module.build_node_definitions(project_root, defaults)[str(trainer_type)]["inputs"])
            required = {"recipe"} if backend in {"acestep", "songbloom", "yue"} else set()
            if backend == "heartlib":
                required.add("token_source")
            assert required <= {port["key"] for port in raw_inputs}, backend
            expected_training = [
                {**port, "required": True} if port["key"] in required else port
                for port in raw_inputs
            ]
            assert catalog[str(trainer_type)]["role"] == "training_sink"
            assert catalog[str(trainer_type)]["inputs"] == [*expected_training, assets_port, *policy_ports(backend, True)], backend
        else:
            raw_inputs = list(module.build_inference_input_ports())

        omitted = getattr(module, "INFERENCE_OMIT_INPUTS", set())
        inherited = [
            port for port in raw_inputs
            if port["key"] not in omitted
            and str(port.get("key", "")) not in {"dataset", "scheduler", "checkpointing", "runtime"}
            and not bool(port.get("training_only"))
        ]
        suffix = [*inherited, assets_port, *policy_ports(backend, False)]
        assert inference_inputs[-len(suffix):] == suffix, backend

    for node_type, optional_keys in {
        "trainer_yue": ("schema", "preprocess", "data", "tracking"),
        "inference_yue": ("runtime", "recipe", "schema", "preprocess", "data", "tracking"),
        "trainer_heartlib": ("tags", "sampler"),
        "inference_heartlib": ("runtime", "token_source", "tags", "sampler"),
    }.items():
        ports = {port["key"]: port for port in catalog[node_type]["inputs"]}
        for key in optional_keys:
            assert ports[key].get("required", True) is False, (node_type, key)


@pytest.mark.parametrize("backend", ["acestep", "songbloom", "heartlib", "yue"])
def test_current_training_templates_compile_without_graph_repair(project_root: Path, backend: str) -> None:
    graph = _template_graph(project_root, backend)
    before = deepcopy(graph)
    normalized = normalize_graph_spec(graph, project_root)
    assert graph == before
    assert normalized["version"] == GRAPH_VERSION
    assert [(n["id"], n["type"], n["params"]) for n in normalized["nodes"]] == [
        (n["id"], n["type"], n["params"]) for n in graph["nodes"]
    ]
    assert normalized["edges"] == graph["edges"]
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.run_mode == "train"
    assert compiled.config.trainer.backend == backend


def test_acestep_guidance_and_tensor_paths_remain_functional(project_root: Path) -> None:
    graph = _template_graph(project_root, "acestep")
    nodes = {node["type"]: node for node in graph["nodes"]}
    nodes["acestep_guidance"]["params"]["cfg_ratio"] = 0.37
    dataset_json = project_root / "output" / "current-dataset.json"
    tensor_dir = project_root / "output" / "current-tensors"
    nodes["acestep_recipe"]["params"]["dataset_json"] = str(dataset_json)
    nodes["output_target"]["params"]["tensor_dir"] = str(tensor_dir)
    nodes["assets_acestep"]["params"]["download_checkpoints"] = False
    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.trainer.cfg_ratio == pytest.approx(0.37)
    assert config.dataset.dataset_json == dataset_json
    assert config.dataset.tensor_dir == tensor_dir
    assert config.trainer.auto_download_checkpoints is False


def test_songbloom_visible_controls_remain_functional(project_root: Path) -> None:
    graph = _template_graph(project_root, "songbloom")
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes["prompt"]["params"]["prompt_seconds"] = 13.0
    nodes["lyrics"]["params"].update(lyric_processor="raw", caption_fallback=False, metadata_fallback=False)
    nodes["sketch"]["params"]["sketch_seed"] = 99
    nodes["loss"]["params"].update(ar_loss_weight=0.25, nar_loss_weight=0.75)
    nodes["condition-dropout"]["params"].update(cfg_dropout=0.2, h_dropout=0.1)
    config = compile_graph_spec(graph, project_root=project_root).config.songbloom
    assert config.prompt_seconds == pytest.approx(13.0)
    assert config.lyric_processor == "raw"
    assert config.caption_fallback is False and config.metadata_fallback is False
    assert config.sketch_seed == 99
    assert config.ar_loss_weight == pytest.approx(0.25)
    assert config.nar_loss_weight == pytest.approx(0.75)
    assert config.cfg_dropout == pytest.approx(0.2)
    assert config.h_dropout == pytest.approx(0.1)


def test_heartlib_token_source_is_consumed(project_root: Path) -> None:
    graph = _template_graph(project_root, "heartlib")
    token = next(node for node in graph["nodes"] if node["type"] == "heartlib_token_source")
    token["params"].update(token_source="exact", token_column="custom_tokens")
    config = compile_graph_spec(graph, project_root=project_root).config.heartlib
    assert config.token_source == "exact"
    assert config.token_column == "custom_tokens"


def test_yue_recipe_defaults_and_connected_precedence(project_root: Path, tmp_path: Path) -> None:
    from arrietty.graph_nodes import _node_type_map
    from arrietty.graph_paths import _default_paths
    from arrietty.model_backends import yue

    fields = {
        field["key"]: field.get("default")
        for field in _node_type_map(project_root)["yue_recipe"]["fields"]
    }
    current_defaults = {
        "tokenizer_model": _default_paths(project_root)["yue_tokenizer"],
        "mmap_dir": str((project_root / "output" / "node-yue-en-cot" / "yue" / "mmap").resolve()),
        "data_cache_dir": str((project_root / "output" / "node-yue-en-cot" / "yue" / "cache").resolve()),
        "model_cache_dir": str((project_root / "checkpoints" / "yue" / ".hf-cache").resolve()),
    }
    assert {key: fields[key] for key in current_defaults} == current_defaults

    # Absent policy sources use the extension's empty fallbacks, not invented paths.
    payload = {"trainer": {"model_variant": "yue_base"}}
    yue.extend_compile_payload(
        payload,
        model_node={"id": "model", "params": {"vendor_repo": str(tmp_path)}},
        optional_inputs={},
        output_dir=tmp_path,
    )
    assert {key: payload["yue"][key] for key in current_defaults} == {
        key: "" for key in current_defaults
    }

    graph = _template_graph(project_root, "yue")
    nodes = {node["type"]: node for node in graph["nodes"]}
    recipe_path = (tmp_path / "recipe-mmap").resolve()
    preprocess_path = (tmp_path / "preprocess-mmap").resolve()
    nodes["yue_recipe"]["params"]["mmap_dir"] = str(recipe_path)
    nodes["yue_mmap_prep"]["params"].pop("mmap_dir", None)
    config = compile_graph_spec(graph, project_root=project_root).config
    assert Path(config.yue.mmap_dir) == recipe_path
    nodes["yue_mmap_prep"]["params"]["mmap_dir"] = str(preprocess_path)
    config = compile_graph_spec(graph, project_root=project_root).config
    assert Path(config.yue.mmap_dir) == preprocess_path


@pytest.mark.parametrize(("backend", "port", "source_type"), [
    ("acestep", "recipe", "acestep_recipe"),
    ("songbloom", "recipe", "songbloom_recipe"),
    ("yue", "recipe", "yue_recipe"),
    ("heartlib", "token_source", "heartlib_token_source"),
])
def test_connected_required_training_sources_are_collected(
    project_root: Path, backend: str, port: str, source_type: str,
) -> None:
    from arrietty.graph_compile_inputs import resolve_optional_sink_inputs
    from arrietty.graph_nodes import _node_type_map
    from arrietty.graph_sink_select import select_graph_sink
    from arrietty.graph_validate import _normalize_edges

    definitions = _node_type_map(project_root)
    graph = select_graph_sink(_template_graph(project_root, backend), "trainer")
    node_index = {node["id"]: node for node in graph["nodes"]}
    edges = _normalize_edges(graph["edges"], node_index=node_index, definitions=definitions)
    resolved = resolve_optional_sink_inputs(
        sink_node=node_index["trainer"], definitions=definitions,
        node_index=node_index, normalized_edges=edges,
    )
    assert resolved["assets"] is not None and resolved["assets"]["type"] == f"assets_{backend}"
    assert resolved[port] is not None and resolved[port]["type"] == source_type


def test_connected_inference_assets_are_consumed(project_root: Path, tmp_path: Path) -> None:
    graph = _inference_template_graph(project_root, "acestep")
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes["model-assets"]["params"].update(download_checkpoints=False, offline_mode=True)
    nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.trainer.auto_download_checkpoints is False
    assert config.trainer.asset_offline_mode is True


def test_heartlib_token_source_stays_optional_in_inference(project_root: Path, tmp_path: Path) -> None:
    graph = _inference_template_graph(project_root, "heartlib")
    removed = {node["id"] for node in graph["nodes"] if node["type"] == "heartlib_token_source"}
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] not in removed]
    graph["edges"] = [
        edge for edge in graph["edges"]
        if edge["source"] not in removed and edge["target"] not in removed
    ]
    assert not any(
        edge["target"] == "inference" and edge["target_port"] == "token_source"
        for edge in graph["edges"]
    )
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.heartlib.token_source == "official_encoder"


@pytest.mark.parametrize(("backend", "port"), [
    ("acestep", "assets"),
    ("songbloom", "assets"),
    ("heartlib", "assets"),
    ("yue", "assets"),
    ("acestep", "recipe"),
    ("songbloom", "recipe"),
    ("yue", "recipe"),
    ("heartlib", "token_source"),
])
def test_missing_explicit_training_input_is_rejected(
    project_root: Path, backend: str, port: str,
) -> None:
    from arrietty.graph_nodes import _node_type_map

    graph = _template_graph(project_root, backend)
    trainer = next(node for node in graph["nodes"] if node["id"] == "trainer")
    metadata = next(item for item in _node_type_map(project_root)[trainer["type"]]["inputs"] if item["key"] == port)
    assert metadata.get("required") is True
    graph["edges"] = [edge for edge in graph["edges"] if not (edge["target"] == "trainer" and edge["target_port"] == port)]
    with pytest.raises(ConfigError) as error:
        compile_graph_spec(graph, project_root=project_root)
    assert f"requires input '{metadata['label']}'" in str(error.value)


@pytest.mark.parametrize("backend", ["acestep", "songbloom", "heartlib", "yue"])
def test_missing_inference_assets_are_rejected(project_root: Path, backend: str) -> None:
    from arrietty.graph_nodes import _node_type_map

    graph = _inference_template_graph(project_root, backend)
    inference = next(node for node in graph["nodes"] if node["id"] == "inference")
    metadata = next(item for item in _node_type_map(project_root)[inference["type"]]["inputs"] if item["key"] == "assets")
    assert metadata.get("required") is True
    graph["edges"] = [edge for edge in graph["edges"] if not (edge["target"] == "inference" and edge["target_port"] == "assets")]
    with pytest.raises(ConfigError) as error:
        compile_graph_spec(graph, project_root=project_root)
    assert f"requires input '{metadata['label']}'" in str(error.value)


def test_missing_training_log_is_rejected(project_root: Path) -> None:
    graph = _template_graph(project_root, "acestep")
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] != "training-log"]
    graph["edges"] = [edge for edge in graph["edges"] if "training-log" not in (edge["source"], edge["target"])]
    graph["edges"].append({"source": "runtime", "source_port": "runtime", "target": "trainer", "target_port": "runtime"})
    with pytest.raises(ConfigError, match="requires a Training Log"):
        compile_graph_spec(graph, project_root=project_root)


def test_missing_sample_output_is_rejected(project_root: Path) -> None:
    graph = _template_graph(project_root, "acestep")
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] != "sample-output"]
    graph["edges"] = [edge for edge in graph["edges"] if "sample-output" not in (edge["source"], edge["target"])]
    with pytest.raises(ConfigError, match="requires a Sample Output"):
        compile_graph_spec(graph, project_root=project_root)


@pytest.mark.parametrize("node_type", ["project", "dataset_manifest", "lora", "scheduler", "runtime", "output", "workspace", "training_run", "training_loop", "memory_policy", "conditioning", "acestep_tensor_cache"])
def test_obsolete_nodes_are_rejected_even_in_a_current_graph(project_root: Path, node_type: str) -> None:
    graph = _template_graph(project_root, "acestep")
    graph["nodes"].append({"id": "unsupported-node", "type": node_type, "params": {}})
    with pytest.raises(ConfigError, match="Unsupported node type"):
        compile_graph_spec(graph, project_root=project_root)


def test_wrong_asset_backend_is_rejected(project_root: Path) -> None:
    graph = _template_graph(project_root, "acestep")
    next(node for node in graph["nodes"] if node["id"] == "model-assets")["type"] = "assets_songbloom"
    with pytest.raises(ConfigError, match="expects acestep"):
        compile_graph_spec(graph, project_root=project_root)


def test_wrong_runtime_backend_is_rejected(project_root: Path) -> None:
    from arrietty.graph_sink_select import select_graph_sink

    graph = select_graph_sink(_template_graph(project_root, "acestep"))
    next(node for node in graph["nodes"] if node["id"] == "runtime")["type"] = "runtime_songbloom"
    with pytest.raises(ConfigError, match="Runtime backend mismatch"):
        compile_graph_spec(graph, project_root=project_root)


def test_colliding_workflow_names_have_independent_saved_ids(tmp_path):
    graph = {"version": GRAPH_VERSION, "name": "Draft", "nodes": [], "edges": []}
    names = ["\u041f\u0435\u0441\u043d\u044f", "\u0413\u043e\u043b\u043e\u0441", "A+B", "A B"]
    saved = [save_graph_workflow(graph, name=name, project_root=tmp_path) for name in names]
    assert len({workflow.slug for workflow in saved}) == len(names)
    renamed = save_graph_workflow(graph, name="Renamed", project_root=tmp_path, workflow_id=saved[0].slug)
    assert renamed.slug == saved[0].slug
    assert [load_graph_workflow(workflow.slug, tmp_path).name for workflow in saved] == ["Renamed", *names[1:]]
