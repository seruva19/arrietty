from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from arrietty.config import ConfigError, RunConfig, TrainerConfig, dump_run_config
from arrietty.training.resume_capabilities import resume_capability, validate_resume_support


def _trainer(tmp_path, **values):
    return TrainerConfig.from_dict({"checkpoints_dir": "models", "backend": "heartlib", **values}, base_dir=tmp_path)


def test_native_is_the_default_and_heartlib_native_is_not_unconditionally_full(tmp_path):
    assert _trainer(tmp_path).resume_mode == "native"
    assert resume_capability("heartlib").kind == "partial"


@pytest.mark.parametrize("value", [None, "", "FULL", "strict", False, 1])
def test_invalid_resume_modes_are_rejected(tmp_path, value):
    with pytest.raises(ConfigError, match="resume_mode"):
        _trainer(tmp_path, resume_mode=value, resume_from="checkpoint")


@pytest.mark.parametrize("mode", ["weights", "full"])
@pytest.mark.parametrize("path", [None, "", "   "])
def test_explicit_modes_require_a_path(tmp_path, mode, path):
    with pytest.raises(ConfigError, match="requires trainer.resume_from"):
        _trainer(tmp_path, resume_mode=mode, resume_from=path)


@pytest.mark.parametrize("backend", ["acestep", "songbloom", "musicgen", "minimax_music3"])
@pytest.mark.parametrize("mode", ["weights", "full"])
def test_other_backends_reject_explicit_modes_before_training(tmp_path, backend, mode):
    with pytest.raises(ConfigError, match="unsupported explicit resume mode.*heartlib"):
        TrainerConfig.from_dict({
            "checkpoints_dir": "models", "backend": backend,
            "resume_from": "checkpoint", "resume_mode": mode,
        }, base_dir=tmp_path)
    mutated = SimpleNamespace(trainer=SimpleNamespace(backend=backend, resume_from=Path("checkpoint"), resume_mode=mode))
    with pytest.raises(ConfigError, match="unsupported explicit resume mode"):
        validate_resume_support(mutated)


@pytest.mark.parametrize("mode", ["native", "weights", "full"])
def test_config_and_yaml_round_trip_resume_mode(tmp_path, mode):
    payload = {
        "project_name": "resume", "output_dir": "out", "dataset": {"manifest_csv": "data.csv"},
        "trainer": {"backend": "heartlib", "checkpoints_dir": "models", "resume_from": "checkpoint", "resume_mode": mode},
    }
    config = RunConfig.from_dict(payload, base_dir=tmp_path, validate=False)
    serialized = yaml.safe_load(dump_run_config(config))
    assert config.to_dict()["trainer"]["resume_mode"] == mode
    assert serialized["trainer"]["resume_mode"] == mode
    restored = RunConfig.from_dict(serialized, base_dir=tmp_path, validate=False)
    assert restored.trainer.resume_mode == mode


def _compile_with_checkpoint(monkeypatch, tmp_path, *, backend, mode, resume_from="checkpoint"):
    # Exercise the actual trainer compiler, config construction and YAML dump;
    # topology resolution is isolated so this test needs no model assets.
    import arrietty.graph_compile_trainers as compiler

    def node(name, **params):
        return {"id": name, "type": name, "params": params}

    nodes = {
        "sink": node("sink"),
        "data": node("data", manifest_csv="data.csv"),
        "caption": node("caption"),
        "clip": node("clip", max_duration=30),
        "scheduler": node("scheduler", scheduler_type="linear", warmup_steps=1),
        "optimizer": node("optimizer", optimizer_type="adamw"),
        "adapter": node("adapter", target_modules="q_proj"),
        "model": node("model", model_variant="unit", checkpoints_dir="models"),
        "runtime": node("runtime", device="cpu", precision="fp32"),
        "logger": node("logger"),
        "checkpoint": node("checkpoint", resume_from=resume_from, resume_mode=mode),
        "output": node("output", output_dir="out"),
        "sample": node("sample"),
    }
    definitions = {name: {} for name in nodes}
    definitions["sink"] = {"title": "Trainer"}
    definitions["caption"] = {"role": compiler.ROLE_DATASET_RECIPE_POLICY}
    definitions["adapter"] = {"role": compiler.ROLE_ADAPTER_BUILDER}
    by_role = {
        compiler.ROLE_DATASET_FINALIZER: nodes["clip"],
        compiler.ROLE_SCHEDULER_POLICY: nodes["scheduler"],
        compiler.ROLE_OPTIMIZER_POLICY: nodes["optimizer"],
        compiler.ROLE_ADAPTER_BUILDER: nodes["adapter"],
        compiler.ROLE_MODEL_SOURCE: nodes["model"],
        compiler.ROLE_RUNTIME_POLICY: nodes["runtime"],
        compiler.ROLE_LOGGING_POLICY: nodes["logger"],
        compiler.ROLE_CHECKPOINT_POLICY: nodes["checkpoint"],
    }

    def resolve(_node_id, *, accepted_roles, **_kwargs):
        return next(value for role, value in by_role.items() if role in accepted_roles)

    monkeypatch.setattr(compiler, "_resolve_connected_node", resolve)
    monkeypatch.setattr(compiler, "_resolve_output_nodes", lambda _id, *, source_port, **_kwargs: [nodes["output" if source_port == "artifacts" else "sample"]])
    monkeypatch.setattr(compiler, "_dataset_recipe_path", lambda *_args, **_kwargs: [nodes["data"], nodes["caption"], nodes["clip"]])
    monkeypatch.setattr(compiler, "_dataset_preprocess_steps", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(compiler, "_direct_connected_node", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(compiler, "_checkpoint_evaluator_bindings", lambda **_kwargs: [])
    monkeypatch.setattr(compiler, "resolve_optional_sink_inputs", lambda **_kwargs: {})
    monkeypatch.setattr(compiler, "resolve_training_quality", lambda **_kwargs: {})
    monkeypatch.setattr(compiler, "prompt_control_diagnostics", lambda **_kwargs: [])
    for name in ("_backend_for_trainer_type", "_backend_for_runtime_type", "_backend_for_model_type"):
        monkeypatch.setattr(compiler, name, lambda _type: backend)
    monkeypatch.setattr(compiler, "get_backend_module", lambda _backend: SimpleNamespace(extend_compile_payload=lambda _payload, **_kwargs: None))
    actual_config = compiler.RunConfig

    class ParseWithoutBackendValidation:
        @classmethod
        def from_dict(cls, payload, *, base_dir):
            return actual_config.from_dict(payload, base_dir=base_dir, validate=False)

    monkeypatch.setattr(compiler, "RunConfig", ParseWithoutBackendValidation)
    return compiler._compile_trainer_graph(
        project_root=tmp_path, normalized={"name": "resume"}, node_index=nodes,
        normalized_edges=[], definitions=definitions, sink_node=nodes["sink"],
    )


def test_checkpoint_graph_transports_mode_into_config_and_yaml(monkeypatch, tmp_path):
    compiled = _compile_with_checkpoint(monkeypatch, tmp_path, backend="heartlib", mode="full")
    assert compiled.config.trainer.resume_mode == "full"
    assert compiled.config_payload["trainer"]["resume_mode"] == "full"
    assert yaml.safe_load(compiled.yaml_text)["trainer"]["resume_mode"] == "full"


@pytest.mark.parametrize("backend,mode,path,match", [
    ("songbloom", "weights", "checkpoint", "unsupported explicit resume mode"),
    ("heartlib", "full", "", "requires trainer.resume_from"),
    ("heartlib", True, "checkpoint", "resume_mode"),
])
def test_checkpoint_graph_rejects_invalid_requests(monkeypatch, tmp_path, backend, mode, path, match):
    with pytest.raises(ConfigError, match=match):
        _compile_with_checkpoint(monkeypatch, tmp_path, backend=backend, mode=mode, resume_from=path)
