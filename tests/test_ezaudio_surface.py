from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty.config_ezaudio import EzAudioConfig, validate_ezaudio_config
from arrietty.model_backends import ezaudio


def _config(tmp_path: Path, variant: str = "s3_l") -> SimpleNamespace:
    model, yaml, t5 = (("ezaudio_s3_l.pt", "ezaudio-l.yml", "flan-t5-large") if variant == "s3_l"
                       else ("ezaudio_s3_xl.pt", "ezaudio-xl.yml", "flan-t5-xl"))
    section = EzAudioConfig.from_dict({
        "model_checkpoint": f"ckpts/s3/{model}", "model_config": f"ckpts/{yaml}",
        "vae_checkpoint": "ckpts/vae/1m.pt", "vae_config": "ckpts/vae/config.json",
        "text_encoder_snapshot": t5,
    }, base_dir=tmp_path)
    return SimpleNamespace(run_mode="train", dataset=SimpleNamespace(manifest_csv=tmp_path / "clips.csv"),
                           trainer=SimpleNamespace(model_variant=variant, auto_download_checkpoints=False,
                                                   save_every=1), ezaudio=section)


@pytest.mark.parametrize("variant", ["s3_l", "s3_xl"])
def test_exact_variant_assets_and_training_contract(tmp_path: Path, variant: str) -> None:
    config = _config(tmp_path, variant)
    validate_ezaudio_config(config)
    assert config.ezaudio.max_steps == 1000
    assert ezaudio.RUNTIME_CONTRACT["train"] == ("native", "arrietty.training.ezaudio", "train_ezaudio_lora")
    assert ezaudio.READINESS["support"] == "implemented"


def test_manual_assets_are_strict_and_automatic_mode_defers_paths(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.ezaudio.model_checkpoint = tmp_path / "ezaudio_s3_xl.pt"
    with pytest.raises(ConfigError, match="model_checkpoint"):
        validate_ezaudio_config(config)
    config = _config(tmp_path)
    config.trainer.auto_download_checkpoints = True
    config.ezaudio.model_checkpoint = None
    config.ezaudio.vae_checkpoint = None
    validate_ezaudio_config(config)
    config = _config(tmp_path)
    config.ezaudio.vae_config = tmp_path / "elsewhere/config.json"
    with pytest.raises(ConfigError, match="colocated"):
        validate_ezaudio_config(config)


def test_inpainting_controls_are_typed_and_bounded(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.run_mode = "generate"
    config.ezaudio = EzAudioConfig.from_dict({**{
        key: str(getattr(config.ezaudio, key)) for key in
        ("model_checkpoint", "model_config", "vae_checkpoint", "vae_config", "text_encoder_snapshot")},
        "init_audio": "clip.wav", "edit_start": 1, "edit_end": 2}, base_dir=tmp_path)
    validate_ezaudio_config(config)
    assert config.ezaudio.init_audio == tmp_path / "clip.wav"
    config.ezaudio.edit_end = 11
    with pytest.raises(ConfigError, match="edit range"):
        validate_ezaudio_config(config)
    config.ezaudio.edit_end = None
    with pytest.raises(ConfigError, match="together"):
        validate_ezaudio_config(config)


def test_inpainting_graph_yaml_roundtrip(tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(tmp_path, "ezaudio")
    next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "final_adapter")
    prompt = next(node for node in graph["nodes"] if node["id"] == "prompt")
    prompt["params"].update(
        init_audio=str(_write_inpainting_wav(tmp_path / "clip.wav", seconds=2)),
        seconds=2.0, edit_start=1.0, edit_end=2.0,
    )
    result = compile_graph_spec(graph, project_root=tmp_path)
    assert result.config.ezaudio.init_audio == tmp_path / "clip.wav"
    assert result.config.to_dict()["ezaudio"]["init_audio"] == str(tmp_path / "clip.wav")


def _write_inpainting_wav(path: Path, *, seconds: int = 1) -> Path:
    import wave

    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24_000)
        audio.writeframes(bytes(2 * 24_000 * seconds))
    return path


def test_inpainting_workflow_draft_and_bound_roundtrip(tmp_path: Path) -> None:
    import json
    from arrietty.config_run import RunConfig
    from arrietty.graph_compile import compile_graph_spec
    from scripts.validate_workflows import validate_inference_draft

    workflow = Path(__file__).resolve().parents[1] / "configs/ezaudio/workflow-inpainting.json"
    graph = json.loads(workflow.read_text(encoding="utf-8"))
    prompt = next(node for node in graph["nodes"] if node["type"] == "ezaudio_prompt")
    assert prompt["params"]["init_audio"] == ""
    assert (prompt["params"]["edit_start"], prompt["params"]["edit_end"]) == (0.25, 0.75)
    message = "EzAudio inpainting requires init_audio, edit_start and edit_end together"

    with pytest.raises(ConfigError) as missing:
        compile_graph_spec(graph, project_root=tmp_path)
    assert str(missing.value) == message
    status, compiled, required_input = validate_inference_draft(
        graph, backend="ezaudio", project_root=tmp_path
    )
    assert status == "requires_input"
    assert compiled is None
    assert required_input == message
    assert prompt["params"]["init_audio"] == ""

    audio_path = _write_inpainting_wav(tmp_path / "inpainting.wav")
    prompt["params"]["init_audio"] = str(audio_path)
    status, compiled, required_input = validate_inference_draft(
        graph, backend="ezaudio", project_root=tmp_path
    )
    assert status == "bound_compile"
    assert required_input is None
    assert compiled is not None
    config = compiled.config
    assert config.run_mode == "generate"
    assert config.ezaudio.init_audio == audio_path
    assert (config.ezaudio.edit_start, config.ezaudio.edit_end) == (0.25, 0.75)
    payload = config.to_dict()
    assert payload["ezaudio"]["init_audio"] == str(audio_path)
    restored = RunConfig.from_dict(payload, base_dir=tmp_path)
    assert restored.ezaudio.init_audio == audio_path
    assert (restored.ezaudio.edit_start, restored.ezaudio.edit_end) == (0.25, 0.75)

    # The same error with audio already supplied is an incomplete edit range,
    # not a missing-audio draft.
    prompt["params"]["edit_end"] = None
    with pytest.raises(ConfigError) as incomplete:
        validate_inference_draft(graph, backend="ezaudio", project_root=tmp_path)
    assert str(incomplete.value) == message


@pytest.mark.parametrize(
    ("edit_start", "edit_end"),
    [(-0.1, 0.75), (0.75, 0.25), (0.25, 0.25), (0.25, 1.01)],
)
def test_inpainting_invalid_bounds_not_hidden_when_audio_missing(
    tmp_path: Path, edit_start: float, edit_end: float,
) -> None:
    import json
    from arrietty.graph_compile import compile_graph_spec
    from scripts.validate_workflows import validate_inference_draft

    workflow = Path(__file__).resolve().parents[1] / "configs/ezaudio/workflow-inpainting.json"
    graph = json.loads(workflow.read_text(encoding="utf-8"))
    prompt = next(node for node in graph["nodes"] if node["type"] == "ezaudio_prompt")
    prompt["params"].update(edit_start=edit_start, edit_end=edit_end)
    with pytest.raises(ConfigError) as missing:
        compile_graph_spec(graph, project_root=tmp_path)
    assert str(missing.value) == "EzAudio inpainting requires init_audio, edit_start and edit_end together"
    with pytest.raises(ConfigError) as draft_error:
        validate_inference_draft(graph, backend="ezaudio", project_root=tmp_path)
    assert str(draft_error.value) == "EzAudio edit range must satisfy 0 <= edit_start < edit_end <= seconds"
    assert prompt["params"]["init_audio"] == ""

    prompt["params"]["init_audio"] = str(_write_inpainting_wav(tmp_path / "inpainting.wav"))
    with pytest.raises(ConfigError) as bound_error:
        compile_graph_spec(graph, project_root=tmp_path)
    assert str(bound_error.value) == str(draft_error.value)


def test_generated_ezaudio_setup_links_inpainting_workflow() -> None:
    from scripts.generate_backend_docs import render_backend

    rendered = render_backend(ezaudio)
    link = "../../../configs/ezaudio/workflow-inpainting.json"
    assert f"]({link})" in rendered
    assert "Initial Audio WAV (`init_audio`)" in rendered
    root = Path(__file__).resolve().parents[1]
    assert (root / "docs" / "backends" / "ezaudio" / link).resolve().is_file()


def test_graph_assets_and_policy_roundtrip(tmp_path: Path) -> None:
    defs = ezaudio.build_node_definitions(tmp_path, {})
    model = defs[ezaudio.MODEL_NODE_TYPE]
    assert {"model_checkpoint", "model_config", "vae_checkpoint", "vae_config", "text_encoder_snapshot", "max_steps"} <= {
        field["key"] for field in model["fields"]}
    auto = {field["key"]: field for field in defs[ezaudio.RUNTIME_NODE_TYPE]["fields"]}["auto_download_checkpoints"]
    assert auto["default"] is True
    assert len(ezaudio.build_template_extra_edges()) == 2
    assert len(ezaudio.build_inference_extra_edges()) == 2
    payload = {"trainer": {}, "lora": {"target_modules": "to_q,to_v"}}
    ezaudio.extend_compile_payload(payload, model_node={"params": {
        "model_checkpoint": "ckpts/s3/ezaudio_s3_xl.pt", "model_config": "ckpts/ezaudio-xl.yml",
        "vae_checkpoint": "ckpts/vae/1m.pt", "vae_config": "ckpts/vae/config.json",
        "text_encoder_snapshot": "flan-t5-xl", "max_steps": 37,
    }}, optional_inputs={
        "data": {"params": {"audio_column": "file"}},
        "prompt": {"params": {"prompt": "bells", "seconds": 4}},
        "sampler": {"params": {"steps": 42, "guidance_scale": 4.5, "seed": 123}},
    }, output_dir=tmp_path)
    assert payload["ezaudio"]["max_steps"] == 37
    assert payload["ezaudio"]["text_encoder_snapshot"] == "flan-t5-xl"
    assert payload["ezaudio"]["audio_column"] == "file"
    assert payload["ezaudio"]["prompt"] == "bells"
    assert payload["ezaudio"]["seed"] == 123
    assert "init_audio" in {field["key"] for field in defs["ezaudio_prompt"]["fields"]}
    assert payload["trainer"]["auto_download_checkpoints"] is True
    assert payload["lora"]["target_modules"] == "to_q,to_v"


def test_variant_switch_updates_only_template_asset_paths(tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(tmp_path, "ezaudio")
    model = next(node for node in graph["nodes"] if node["id"] == "model")
    model["params"]["model_variant"] = "s3_xl"
    compiled = compile_graph_spec(graph, project_root=tmp_path).config
    assert compiled.ezaudio.model_checkpoint.name == "ezaudio_s3_xl.pt"
    assert compiled.ezaudio.model_config.name == "ezaudio-xl.yml"
    assert compiled.ezaudio.text_encoder_snapshot.name == "flan-t5-xl"


def test_training_graph_allows_disabled_or_final_only_checkpoint_cadence(tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(tmp_path, "ezaudio")
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpointing")
    assert checkpoint["params"]["save_every"] == 1
    assert compile_graph_spec(graph, project_root=tmp_path).config.trainer.save_every == 1
    checkpoint["params"]["save_every"] = 0
    assert compile_graph_spec(graph, project_root=tmp_path).config.trainer.save_every == 0
    checkpoint["params"]["save_every"] = 2
    with pytest.raises(ConfigError, match="periodic adapters are unsupported"):
        compile_graph_spec(graph, project_root=tmp_path)


def test_generate_validates_variant_assets_without_adapter(tmp_path: Path) -> None:
    from arrietty.config_run import RunConfig
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(tmp_path, "ezaudio")
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"]["selected_checkpoint_path"] = str(tmp_path / "final_adapter")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.run_mode == "generate"
    assert config.eval.adapter_path is not None
    payload = config.to_dict()
    payload["eval"]["adapter_path"] = None
    RunConfig.from_dict(payload, base_dir=tmp_path)
    payload["ezaudio"]["model_checkpoint"] = "wrong.pt"
    with pytest.raises(ConfigError, match="ezaudio.model_checkpoint"):
        RunConfig.from_dict(payload, base_dir=tmp_path)


def test_final_sample_uses_adapter_and_disables_checkpoint_sweep(tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph
    from arrietty.training.post_train_sample import build_post_train_sample_config

    config = compile_graph_spec(_template_graph(tmp_path, "ezaudio"), project_root=tmp_path).config
    adapter = tmp_path / "run" / "final_adapter"
    adapter.mkdir(parents=True)
    sample = build_post_train_sample_config(config, tmp_path / "run", tmp_path / "run" / "samples")
    assert sample.eval.adapter_path == adapter
    assert sample.eval.evaluate_saved_checkpoints is False
    assert sample.eval.seed == sample.ezaudio.seed
