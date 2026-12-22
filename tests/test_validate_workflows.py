"""The all-backend workflow preflight must distinguish inputs from defects."""
from __future__ import annotations

from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from arrietty.graph_compile import compile_graph_spec
from scripts.validate_workflows import validate_backend


ROOT = Path(__file__).resolve().parents[1]


def test_manifest_template_is_bound_for_headless_compile() -> None:
    report = validate_backend(ROOT, "anticipatory", check_vendor=False)
    assert report["inference_status"] == "bound_compile"
    assert report["inference_review_status"] == "bound_compile"
    assert report["inference_model_variant"] == "music-small-800k"


def test_task_input_draft_is_explicitly_incomplete() -> None:
    report = validate_backend(ROOT, "lada_band", check_vendor=False)
    assert report["training_status"] == "requires_input"
    assert report["training_fixture"] == "tokens_only"
    assert "codec_component_root" in str(report["training_required_input"])
    assert report["inference_status"] == "requires_input"
    assert "vocal_tokens_path" in str(report["required_input"])
    assert report["inference_review_status"] == "requires_input"
    assert "vocal_tokens_path" in str(report["inference_review_required_input"])
    assert report["inference_model_variant"] is None


def test_ezaudio_default_generation_remains_bound() -> None:
    report = validate_backend(ROOT, "ezaudio", check_vendor=False)
    assert report["inference_status"] == "bound_compile"
    assert report["inference_review_status"] == "bound_compile"
    assert report["required_input"] is None
    assert report["inference_review_required_input"] is None
    assert report["inference_model_variant"] == "s3_l"


def test_ezaudio_unrelated_inference_defect_propagates(tmp_path: Path) -> None:
    from arrietty.config import ConfigError
    from scripts.validate_workflows import validate_inference_draft

    path = ROOT / "configs" / "ezaudio" / "workflow-inpainting.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    model = next(node for node in graph["nodes"] if node["type"] == "model_ezaudio")
    model["params"]["model_checkpoint"] = "wrong.pt"
    with pytest.raises(ConfigError) as error:
        validate_inference_draft(graph, backend="ezaudio", project_root=tmp_path)
    assert str(error.value) == "ezaudio.model_checkpoint must point to local ezaudio_s3_l.pt for s3_l"


def test_ezaudio_input_probe_propagates_later_defects(tmp_path: Path, monkeypatch) -> None:
    import wave
    from arrietty.config import ConfigError
    import scripts.validate_workflows as workflowvalidator

    path = ROOT / "configs" / "ezaudio" / "workflow-inpainting.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    original_compile = workflowvalidator.compile_graph_spec

    def compile_with_later_defect(candidate, *, project_root):
        prompt = next(node for node in candidate["nodes"] if node["type"] == "ezaudio_prompt")
        audio_path = prompt["params"].get("init_audio")
        if audio_path:
            with wave.open(str(audio_path), "rb") as audio:
                assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) == (
                    1, 2, 24_000, 24_000
                )
            raise ConfigError("unrelated downstream defect")
        return original_compile(candidate, project_root=project_root)

    monkeypatch.setattr(workflowvalidator, "compile_graph_spec", compile_with_later_defect)
    with pytest.raises(ConfigError, match="^unrelated downstream defect$"):
        workflowvalidator.validate_inference_draft(graph, backend="ezaudio", project_root=tmp_path)
    prompt = next(node for node in graph["nodes"] if node["type"] == "ezaudio_prompt")
    assert prompt["params"]["init_audio"] == ""


@pytest.mark.parametrize(
    ("relative", "machine_path"),
    [
        ("README.md", "C:/Users/alice/clip.wav"),
        ("docs/nested/setup.md", "/home/alice/clip.wav"),
        ("configs/ezaudio/nested/workflow.json", r"C:\Users\alice\clip.wav"),
        ("configs/nested/example.yaml", "/mnt/data/clip.wav"),
        ("configs/nested/example.yml", "D:/data/clip.wav"),
    ],
)
def test_ci_machine_path_check_executes_for_documentation_and_configs(
    tmp_path: Path, relative: str, machine_path: str,
) -> None:
    import shutil
    import subprocess
    import yaml

    bash = shutil.which("bash")
    if bash is None or shutil.which("grep") is None:
        pytest.skip("the CI path check requires bash and grep")
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    script = next(
        step["run"] for step in workflow["jobs"]["tests"]["steps"]
        if step.get("name") == "Reject machine-specific paths in documentation and configs"
    )
    (tmp_path / "README.md").write_text("portable\n", encoding="utf-8")
    docs = tmp_path / "docs" / "nested"
    docs.mkdir(parents=True)
    (docs / "setup.md").write_text("portable\n", encoding="utf-8")
    configs = tmp_path / "configs" / "nested"
    configs.mkdir(parents=True)
    (configs / "portable.json").write_text("{}\n", encoding="utf-8")
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{}\n" if target.suffix == ".json" else "portable\n", encoding="utf-8")

    def run_guard():
        return subprocess.run(
            [bash, "-e", "-c", script], cwd=tmp_path, capture_output=True, text=True, check=False
        )

    clean = run_guard()
    assert clean.returncode == 0, (clean.stdout, clean.stderr)
    contents = json.dumps({"audio": machine_path}) if target.suffix == ".json" else f"audio: {machine_path}"
    target.write_text(contents + "\n", encoding="utf-8")
    dirty = run_guard()
    assert dirty.returncode != 0, (dirty.stdout, dirty.stderr)
    assert relative in dirty.stdout


@pytest.mark.parametrize(("backend", "attribute", "expected"), [
    ("musecoco", "prompt", "A gentle piano waltz."),
    ("textune", "prompt", "A lively original folk reel."),
])
def test_saved_inline_prompt_examples_compile(backend: str, attribute: str, expected: str) -> None:
    path = ROOT / "configs" / backend / "workflow-inference.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    config = compile_graph_spec(graph, project_root=ROOT).config
    assert getattr(getattr(config, backend), attribute) == expected
    report = validate_backend(ROOT, backend, check_vendor=False)
    assert report["inference_status"] == report["inference_review_status"] == "bound_compile"


@pytest.mark.parametrize(
    ("backend", "review", "source", "target", "message"),
    [
        ("ezaudio", False, "checkpoint-stack", "inference", "checkpoint stack"),
        ("ezaudio", True, "checkpoint-stack", "adapter-quality", "adapter quality validation"),
        ("ezaudio", True, "inference", "audio-quality", "quality validation"),
        ("ezaudio", True, "audio-quality", "sample-stack", "sample review"),
        ("anticipatory", True, "inference", "sample-stack", "symbolic output"),
    ],
)
def test_preflight_rejects_broken_template_paths(
    monkeypatch, backend: str, review: bool, source: str, target: str, message: str,
) -> None:
    import scripts.validate_workflows as workflowvalidator

    original = workflowvalidator._inference_template_graph

    def broken_graph(root, name, definitions, *, review=False):
        graph = original(root, name, definitions, review=review)
        if review is target_review:
            graph["edges"] = [
                edge for edge in graph["edges"]
                if (edge["source"], edge["target"]) != (source, target)
            ]
        return graph

    target_review = review
    monkeypatch.setattr(workflowvalidator, "_inference_template_graph", broken_graph)
    with pytest.raises(ValueError, match=message):
        validate_backend(ROOT, backend, check_vendor=False)


def test_preflight_propagates_unrelated_review_compile_error(monkeypatch) -> None:
    from arrietty.config import ConfigError
    import scripts.validate_workflows as workflowvalidator

    original = workflowvalidator.compile_graph_spec

    def compile_with_review_error(graph, *, project_root):
        if graph.get("name", "").endswith(" Inference + Review"):
            raise ConfigError("unrelated review defect")
        return original(graph, project_root=project_root)

    monkeypatch.setattr(workflowvalidator, "compile_graph_spec", compile_with_review_error)
    with pytest.raises(ConfigError, match="^unrelated review defect$"):
        validate_backend(ROOT, "ezaudio", check_vendor=False)


def test_saved_melodyt5_variation_has_complete_inline_abc_bar() -> None:
    path = ROOT / "configs" / "melodyt5" / "workflow-inference.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    config = compile_graph_spec(graph, project_root=ROOT).config
    assert config.melodyt5.task == "variation"
    assert config.melodyt5.input_abc == "L:1/8\nM:4/4\nK:C\n| CDEF GABc |"
    assert config.melodyt5.build_prompt().startswith("%%input\n%%variation\n")
    assert config.melodyt5.build_prompt().endswith("| CDEF GABc |\n%%output\n")


def test_saved_text2score_plan_has_model_conditioning_fields() -> None:
    path = ROOT / "configs" / "text2score" / "workflow-inference.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    config = compile_graph_spec(graph, project_root=ROOT).config
    plan = config.text2score.resolved_plan()
    assert "Total Measures: 1" in plan
    assert plan.count("Measure: 1") == 1
    for field in ("Instruments: Violins", "Pitch Range: 60-76", "Note Density: Moderate",
                  "Tempo: 108 BPM", "Time Signature: 4/4", "Key Signature: 0",
                  "Chords: [0, 4, 7]"):
        assert field in plan


def test_saved_prompt_singer_score_reaches_checkpoint_vocabulary() -> None:
    from arrietty.training.prompt_singer import score_conditioning
    from arrietty.training.prompt_singer_runtime import Dictionary

    path = ROOT / "configs" / "prompt_singer" / "workflow-inference.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    config = compile_graph_spec(graph, project_root=ROOT).config
    section = config.prompt_singer
    assert section.phones == "n_zh i_zh h_zh ao_zh"
    assert section.phone_durations == "0.15 0.35 0.15 0.45"
    assert section.notes == "60 60 62 62"
    dictionary = Dictionary(ROOT / "vendor" / "PromptSinger" / "data" / "dict_uni.txt")
    conditioning = score_conditioning(SimpleNamespace(dictionary=dictionary), section)
    assert conditioning["frames"] == 55
    assert len(conditioning["phones"]) == len(conditioning["f0"]) == 55
    assert dictionary.unk not in conditioning["phones"].tolist()


def test_lada_audio_template_requires_verified_codec(tmp_path: Path, bind_lada_codec) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(tmp_path, "lada_band")
    with pytest.raises(ConfigError, match="codec_component_root"):
        compile_graph_spec(graph, project_root=tmp_path)
    model = next(node for node in graph["nodes"] if node["id"] == "model")
    model["params"]["codec_component_root"] = str(tmp_path / "unavailable-codec")
    with pytest.raises(ConfigError, match="codec component unavailable"):
        compile_graph_spec(graph, project_root=tmp_path)
    bind_lada_codec(graph)
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.lada_band.output_mode == "audio"
    assert config.lada_band.codec_component_root == tmp_path / "codec-component"


def test_versband_default_reference_audio_requires_input_and_is_not_counted_runnable(
    monkeypatch, capsys
) -> None:
    import sys
    from scripts.validate_workflows import main

    template_path = ROOT / "configs" / "versband" / "workflow-inference.json"
    original_template = template_path.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_workflows.py",
            "--project-root",
            str(ROOT),
            "--backend",
            "versband",
        ],
    )

    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    report = result["workflows"][0]
    assert report["training_supported"] is True
    assert report["training_status"] == "bound_compile"
    assert report["inference_status"] == "requires_input"
    assert report["inference_review_status"] == "requires_input"
    assert report["required_input"] == (
        "VersBand generation requires an existing Reference Vocal Audio path "
        "(eval.reference_audio or versband.reference_audio_path): None"
    )
    assert report["inference_review_required_input"] == report["required_input"]
    assert result["bound_compile_count"] == 0
    assert result["requires_input_count"] == 1
    assert result["review_bound_compile_count"] == 0
    assert result["review_requires_input_count"] == 1
    assert template_path.read_bytes() == original_template


def test_versband_unrelated_inference_config_error_propagates(monkeypatch) -> None:
    from arrietty.config import ConfigError
    import scripts.validate_workflows as workflowvalidator

    original_compile = workflowvalidator.compile_graph_spec

    def compile_with_unrelated_error(graph, *, project_root):
        if any(node.get("id") == "inference" for node in graph.get("nodes", [])):
            raise ConfigError("VersBand duration_seconds must be between 0 and 20")
        return original_compile(graph, project_root=project_root)

    monkeypatch.setattr(workflowvalidator, "compile_graph_spec", compile_with_unrelated_error)
    with pytest.raises(ConfigError, match="VersBand duration_seconds"):
        validate_backend(ROOT, "versband", check_vendor=False)


def test_versband_real_compiler_rejects_missing_reference_audio(tmp_path: Path) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(ROOT, "versband")
    nodes = {str(node["id"]): node for node in graph.get("nodes", [])}
    checkpoint_stack = nodes["checkpoint-stack"]
    checkpoint_stack.setdefault("params", {})["selected_checkpoint_path"] = str(
        ROOT / "output" / ".workflow-validation-adapter"
    )
    checkpoint_stack["params"]["selected_checkpoint_step"] = 1
    nodes["model"].setdefault("params", {})["checkpoints_dir"] = str(
        tmp_path / "checkpoints" / "versband"
    )

    with pytest.raises(
        ConfigError,
        match=(
            r"^VersBand generation requires an existing Reference Vocal Audio path "
            r"\(eval\.reference_audio or versband\.reference_audio_path\): None$"
        ),
    ):
        compile_graph_spec(graph, project_root=ROOT)
