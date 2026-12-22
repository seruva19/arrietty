from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from arrietty.acemusic_flash_assets import (
    acemusic_flash_snapshot_patterns,
    missing_acemusic_flash_assets,
    required_acemusic_flash_files,
    resolved_acemusic_flash_assets,
)
from arrietty.config import ConfigError, RunConfig, load_run_config
from arrietty.config_acemusic_flash import validate_acemusic_flash_config
from arrietty.training.acemusic_flash import (
    build_chat_prompt,
    merge_acemusic_flash_adapter,
    prepare_user_prompt,
    read_acemusic_flash_rows,
    validate_acemusic_flash_adapter,
)


def _config(tmp_path: Path, *, variant: str = "acemusic_flash_bf16", run_mode: str = "train") -> RunConfig:
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption", "lyrics", "audio_path", "split"])
        writer.writeheader()
        writer.writerow({"caption": "Melancholic cinematic pop", "lyrics": "", "audio_path": "", "split": "train"})
    config = RunConfig.from_dict({
        "project_name": "acemusic-test",
        "output_dir": str(tmp_path / "output"),
        "run_mode": run_mode,
        "dataset": {"manifest_csv": str(manifest), "max_duration": 30.0},
        "trainer": {
            "backend": "acemusic_flash",
            "model_variant": variant,
            "checkpoints_dir": str(tmp_path / "checkpoints" / "acemusic_flash"),
        },
        "eval": {"style_prompt": "Melancholic cinematic pop", "lyrics": "[Instrumental]", "duration_seconds": 10.0},
        "lora": {"rank": 4, "alpha": 8, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        "acemusic_flash": {"lm_backend": {
            "acemusic_flash_bf16": "transformers",
            "acemusic_flash_fp8": "vllm",
            "acemusic_flash_int8": "nanovllm",
            "acemusic_flash_int4": "nanovllm",
        }[variant]},
    })
    return config


def _write_assets(config: RunConfig, *, variant: str | None = None) -> Path:
    selected = variant or config.trainer.model_variant
    lm_subdir = {
        "acemusic_flash_bf16": "lm",
        "acemusic_flash_fp8": "lm-fp8",
        "acemusic_flash_int8": "lm-int8",
        "acemusic_flash_int4": "lm-int4",
    }[selected]
    root = config.trainer.checkpoints_dir / selected
    for directory in (root, root / lm_subdir, root / "dit", root / "decoder"):
        directory.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / lm_subdir / "config.json").write_text("{}", encoding="utf-8")
    (root / lm_subdir / "model.safetensors").write_bytes(b"weights")
    (root / "dit" / "config.json").write_text("{}", encoding="utf-8")
    (root / "dit" / "weights.safetensors").write_bytes(b"weights")
    (root / "decoder" / "config.json").write_text("{}", encoding="utf-8")
    (root / "decoder" / "weights.safetensors").write_bytes(b"weights")
    return root


def test_prompt_format_matches_upstream_instrumental_contract() -> None:
    assert prepare_user_prompt(" dark pop ", "") == "# Caption\ndark pop\n\n# Lyric\n[Instrumental]\n"
    assert prepare_user_prompt("pop", "[00:01] [Verse]\n[*]") == "# Caption\npop\n\n# Lyric\n[Instrumental]\n"
    sung = prepare_user_prompt("pop", "[Verse]\nhello")
    assert "# Lyric\n[Verse]\nhello\n" in sung
    chat = build_chat_prompt(sung)
    assert chat.startswith("<|im_start|>system\n# Instruction\nGenerate audio semantic tokens")
    assert chat.endswith("<|im_start|>assistant\n")
    with pytest.raises(ConfigError, match="captions must be non-empty"):
        prepare_user_prompt(" ", "lyrics")


def test_manifest_rows_support_custom_columns_and_text_files(tmp_path: Path) -> None:
    caption_file = tmp_path / "caption.txt"
    lyric_file = tmp_path / "lyric.txt"
    caption_file.write_text("cinematic piano", encoding="utf-8")
    lyric_file.write_text("la la", encoding="utf-8")
    manifest = tmp_path / "custom.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["title", "words", "split"])
        writer.writeheader()
        writer.writerow({"title": caption_file.name, "words": lyric_file.name, "split": "train"})
        writer.writerow({"title": "unused", "words": "unused", "split": "validation"})
    config = _config(tmp_path)
    config.dataset.manifest_csv = manifest
    config.acemusic_flash.caption_column = "title"
    config.acemusic_flash.lyrics_column = "words"

    rows = read_acemusic_flash_rows(config)

    assert len(rows) == 1
    assert rows[0].caption == "cinematic piano"
    assert rows[0].lyrics == "la la"


@pytest.mark.parametrize("tokens_column", ["music_tokens_path", "custom_codes"])
def test_materialized_manifest_preserves_sidecars(tmp_path, tokens_column):
    import numpy as np
    import safetensors.torch as st
    import torch
    from arrietty.acemusic_flash_tokenizer import load_music_tokens_npy
    from arrietty.config import dump_run_config
    from arrietty.data.manifest_paths import materialize_manifest_paths

    cfg = _config(tmp_path)
    section = cfg.acemusic_flash
    section.music_tokens_column = tokens_column
    section.caption_column, section.lyrics_column = "title", "lyrics_path"
    section.ag_repa_weight = 0.1
    section.ag_repa_teacher = "mert"
    root = tmp_path / "source"
    root.mkdir()
    (root / "song.wav").touch()
    (root / "style.md").write_text("slow piano")
    (root / "verse.lrc").write_text("[00:01]hello")
    np.save(root / "codes.npy", np.arange(3))
    st.save_file({"teacher_features": torch.ones(3)}, root / "features.safetensors")
    cfg.dataset.manifest_csv = root / "train.csv"
    cfg.dataset.manifest_csv.write_text(
        f"audio_path,title,lyrics_path,{tokens_column},teacher_features_path,mert_teacher_features_path\n"
        "song.wav,style.md,verse.lrc,codes.npy,features.safetensors,features.safetensors\n"
        ",literal title,literal lyrics,codes.npy,,\n"
        ",missing.md,../outside.lrc,codes.npy,,\n"
    )
    (tmp_path / "outside.lrc").write_text("outside source directory")
    run = tmp_path / "run"
    materialize_manifest_paths(cfg, run)
    assert cfg.dataset.manifest_csv == run / "dataset.resolved.csv"
    with cfg.dataset.manifest_csv.open(encoding="utf-8", newline="") as stream:
        first = next(csv.DictReader(stream))
        assert Path(first["mert_teacher_features_path"]) == root / "features.safetensors"
    row, inline, literal_paths = read_acemusic_flash_rows(cfg)
    snapshot = run / "config.resolved.yaml"
    snapshot.write_text(dump_run_config(cfg), encoding="utf-8")
    reloaded = load_run_config(snapshot)
    assert reloaded.acemusic_flash._source_manifest is None
    assert read_acemusic_flash_rows(reloaded) == [row, inline, literal_paths]
    assert (literal_paths.caption, literal_paths.lyrics) == ("missing.md", "../outside.lrc")
    assert (row.audio_path, row.caption, row.lyrics) == (root / "song.wav", "slow piano", "[00:01]hello")
    assert (inline.caption, inline.lyrics) == ("literal title", "literal lyrics")
    assert load_music_tokens_npy(row.music_tokens_path).tolist() == [0, 1, 2]
    assert st.load_file(row.teacher_features_path)["teacher_features"].tolist() == [1, 1, 1]


def test_manifest_missing_configured_column_is_actionable(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.acemusic_flash.lyrics_column = "missing_words"
    with pytest.raises(ConfigError, match="missing column"):
        read_acemusic_flash_rows(config)


@pytest.mark.parametrize("variant,lm_subdir", [
    ("acemusic_flash_bf16", "lm"),
    ("acemusic_flash_fp8", "lm-fp8"),
    ("acemusic_flash_int8", "lm-int8"),
    ("acemusic_flash_int4", "lm-int4"),
])
def test_variant_asset_layout_and_snapshot_scope(tmp_path: Path, variant: str, lm_subdir: str) -> None:
    config = _config(tmp_path, variant=variant)
    root = _write_assets(config)
    paths = resolved_acemusic_flash_assets(config)

    assert paths["root"] == root
    assert paths["language model"] == root / lm_subdir
    assert missing_acemusic_flash_assets(config) == []
    required = required_acemusic_flash_files(config)
    assert required[f"{lm_subdir}/model.safetensors"] == root / lm_subdir / "model.safetensors"
    assert acemusic_flash_snapshot_patterns(variant) == ["config.json", "dit/**", "decoder/**", f"{lm_subdir}/**"]
    assert "drafter/config.json" not in required


def test_missing_assets_report_required_files_without_network(tmp_path: Path) -> None:
    config = _config(tmp_path, variant="acemusic_flash_int8")
    missing = missing_acemusic_flash_assets(config)
    assert any("lm-int8/config.json" in item for item in missing)
    assert any("dit/weights.safetensors" in item for item in missing)
    assert any("decoder/weights.safetensors" in item for item in missing)


def test_config_validation_bounds_and_serialization(tmp_path: Path) -> None:
    config = _config(tmp_path)
    validate_acemusic_flash_config(config)
    payload = config.to_dict()["acemusic_flash"]
    assert payload["lm_dir"].endswith("acemusic_flash_bf16\\lm") or payload["lm_dir"].endswith("acemusic_flash_bf16/lm")
    assert payload["lm_backend"] == "transformers"
    assert payload["dit_steps"] == 15

    config.acemusic_flash.dit_steps = 101
    with pytest.raises(ConfigError, match="1 to 100"):
        validate_acemusic_flash_config(config)
    config.acemusic_flash.dit_steps = 15
    config.acemusic_flash.cfg_scale = 20.5
    with pytest.raises(ConfigError, match="cfg_scale=1.0"):
        validate_acemusic_flash_config(config)


def test_generation_duration_limit_and_quantized_adapter_rejection(tmp_path: Path) -> None:
    config = _config(tmp_path, run_mode="generate")
    config.eval.duration_seconds = 601
    with pytest.raises(ConfigError, match="duration_seconds"):
        validate_acemusic_flash_config(config)

    config = _config(tmp_path, variant="acemusic_flash_int4", run_mode="generate")
    config.eval.adapter_path = tmp_path / "adapter"
    with pytest.raises(ConfigError, match="BF16"):
        validate_acemusic_flash_config(config)


def test_adapter_metadata_identity_is_enforced(tmp_path: Path) -> None:
    config = _config(tmp_path)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "metadata.json").write_text(json.dumps({"backend": "acemusic_flash", "model_variant": "acemusic_flash_fp8"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="model_variant mismatch"):
        validate_acemusic_flash_adapter(config, adapter)
    (adapter / "metadata.json").write_text(json.dumps({"backend": "other", "model_variant": "acemusic_flash_bf16"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="not an ACE Music Flash adapter"):
        validate_acemusic_flash_adapter(config, adapter)


def test_merge_adapter_edits_only_matching_base_weight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    monkeypatch.setattr("arrietty.training.acemusic_flash._training_dependencies", lambda: (torch, None, safetensors_torch))

    lm_dir = tmp_path / "lm"
    lm_dir.mkdir()
    base = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    untouched = torch.tensor([5.0])
    safetensors_torch.save_file({
        "model.layers.0.self_attn.q_proj.weight": base,
        "model.layers.0.self_attn.k_proj.weight": untouched,
    }, str(lm_dir / "model.safetensors"))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    # rank=1 alpha=2 gives scaling 2; B@A is [[2,4],[4,8]], scaled once here by
    # using halves so the final delta is exactly [[2,4],[4,8]].
    safetensors_torch.save_file({
        "model.layers.0.self_attn.q_proj.lora_A": torch.tensor([[1.0, 2.0]]),
        "model.layers.0.self_attn.q_proj.lora_B": torch.tensor([[1.0], [2.0]]),
    }, str(adapter / "adapter_model.safetensors"))
    destination = tmp_path / "merged"

    merge_acemusic_flash_adapter(
        lm_dir,
        adapter,
        destination,
        {"rank": 1, "alpha": 2, "backend": "acemusic_flash", "model_variant": "acemusic_flash_bf16"},
    )

    merged = safetensors_torch.load_file(str(destination / "model.safetensors"), device="cpu")
    assert torch.allclose(merged["model.layers.0.self_attn.q_proj.weight"], base + torch.tensor([[2.0, 4.0], [4.0, 8.0]]))
    assert torch.equal(merged["model.layers.0.self_attn.k_proj.weight"], untouched)


@pytest.mark.parametrize("mismatch", [
    {"loop_layout": [0, 2, 1]}, {"loop_depth": 3}, {"loop_core_start": 0}, {"loop_core_end": 3},
])
def test_merge_rejects_mismatched_lm_loop_before_staging(tmp_path, mismatch):
    lm = tmp_path / "lm"
    (lm / "loop").mkdir(parents=True)
    (lm / "loop/config.json").write_text(json.dumps(dict(layout=[1, 1, 1], depth=2)))
    destination = tmp_path / "output/merged"
    with pytest.raises(ConfigError, match="loop layout or depth mismatch"):
        merge_acemusic_flash_adapter(lm, tmp_path / "adapter", destination, dict(rank=1, alpha=2, **mismatch))
    assert not destination.parent.exists()


def test_merge_adapter_maps_unwrapped_training_names_to_released_text_tower(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    monkeypatch.setattr("arrietty.training.acemusic_flash._training_dependencies", lambda: (torch, None, safetensors_torch))

    lm_dir = tmp_path / "lm"
    lm_dir.mkdir()
    base = torch.ones(2, 2)
    safetensors_torch.save_file({
        "model.language_model.layers.8.self_attn.q_proj.weight": base,
    }, str(lm_dir / "model.safetensors"))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    safetensors_torch.save_file({
        "model.layers.8.self_attn.q_proj.lora_A": torch.tensor([[1.0, 0.0]]),
        "model.layers.8.self_attn.q_proj.lora_B": torch.tensor([[1.0], [1.0]]),
    }, str(adapter / "adapter_model.safetensors"))
    destination = tmp_path / "merged"

    merge_acemusic_flash_adapter(
        lm_dir,
        adapter,
        destination,
        {"rank": 1, "alpha": 1, "backend": "acemusic_flash", "model_variant": "acemusic_flash_bf16"},
    )

    merged = safetensors_torch.load_file(str(destination / "model.safetensors"), device="cpu")
    assert torch.allclose(
        merged["model.language_model.layers.8.self_attn.q_proj.weight"],
        base + torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
    )


def test_training_module_keeps_heavy_imports_lazy() -> None:
    import arrietty.training.acemusic_flash as module

    assert module.__dict__.get("torch") is None
    assert module.__dict__.get("transformers") is None
    assert module.__dict__.get("acemusic") is None


def test_graph_templates_compile_train_and_generate(tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph, _template_graph

    train = compile_graph_spec(_template_graph(tmp_path, "acemusic_flash"), project_root=tmp_path).config
    assert train.run_mode == "train"
    assert train.trainer.backend == "acemusic_flash"
    assert train.acemusic_flash.training_target == "lm"
    assert train.acemusic_flash.allow_non_commercial_tokenizer_download is False
    assert train.trainer.model_variant == "acemusic_flash_bf16"
    assert train.acemusic_flash.lm_dir == tmp_path / "checkpoints" / "acemusic_flash" / "acemusic_flash_bf16" / "lm"
    assert train.lora.target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]

    inference = compile_graph_spec(_inference_template_graph(tmp_path, "acemusic_flash"), project_root=tmp_path).config
    assert inference.run_mode == "generate"
    assert inference.eval.style_prompt
    assert inference.eval.duration_seconds <= 600
    assert inference.acemusic_flash.dit_steps == 15
    assert inference.acemusic_flash.cfg_scale == 1.0


@pytest.mark.parametrize("target", ["dit", "lm", "both"])
@pytest.mark.parametrize("mode", ["train", "generate"])
def test_audio_graph_round_trip(tmp_path: Path, target: str, mode: str) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph, _template_graph

    template = _template_graph if mode == "train" else _inference_template_graph
    graph = template(tmp_path, "acemusic_flash")
    nodes = {node["id"]: node["params"] for node in graph["nodes"]}
    adapter = tmp_path / "dit-adapter"
    adapter.mkdir()
    (adapter / "metadata.json").write_text(json.dumps({"backend": "acemusic_flash", "target": "dit"}))
    model = {
        "spec_encoder_path": str(tmp_path / "encoder.safetensors"),
        "audio_tokenizer_path": str(tmp_path / "tokenizer.safetensors"),
    }
    policy = {
        "training_target": target,
        "music_tokens_column": "custom_tokens",
        "use_closed_loop_encoder": False,
        "allow_non_commercial_tokenizer_download": True,
        "dit_timestep_sampling": "uniform",
        "dit_continuation_prob": 0.35,
        "dit_max_audio_frames": 512,
        "dit_cache_dir": str(tmp_path / "cache"),
        "lm_use_loop": False,
        "lm_mask_prompt_loss": False,
        "dit_adapter_path": str(adapter),
    }
    assert model.keys() <= nodes["model"].keys()
    assert policy.keys() <= nodes["acemusic-policy"].keys()
    nodes["model"].update(model)
    nodes["acemusic-policy"].update(policy)
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.run_mode == mode
    restored = RunConfig.from_dict(config.to_dict(), base_dir=tmp_path, validate=True)
    assert restored.acemusic_flash == config.acemusic_flash
    for key, value in (model | policy).items():
        expected = Path(value) if key.endswith(("_path", "_dir")) else value
        assert getattr(restored.acemusic_flash, key) == expected


def test_graph_rejects_string_tokenizer_consent(tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(tmp_path, "acemusic_flash")
    policy = next(node for node in graph["nodes"] if node["id"] == "acemusic-policy")
    policy["params"]["allow_non_commercial_tokenizer_download"] = "false"
    with pytest.raises(ConfigError, match="allow_non_commercial_tokenizer_download"):
        compile_graph_spec(graph, project_root=tmp_path)


def test_acemusic_flash_field_help(tmp_path: Path) -> None:
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_field_help import apply_graph_field_help

    definitions = apply_graph_field_help(_node_type_map(tmp_path))
    for node_type in ("model_acemusic_flash", "acemusic_flash_policy"):
        for field in definitions[node_type]["fields"]:
            assert field.get("help", "").strip(), (node_type, field["key"])


@pytest.mark.parametrize("path", sorted((Path(__file__).resolve().parents[1] / "configs/acemusic_flash").glob("*.yaml")),
                         ids=lambda path: path.name)
def test_acemusic_flash_yaml(path: Path) -> None:
    config = load_run_config(path)
    assert config.trainer.backend == "acemusic_flash"
    assert config.acemusic_flash.allow_non_commercial_tokenizer_download is False


def test_generation_adapter_policy_is_optional_base() -> None:
    from arrietty.generation_capabilities import generation_adapter_policy

    assert generation_adapter_policy("acemusic_flash") == "optional-base"


@pytest.mark.parametrize("mode", ["base", "lm", "dit", "extra", "both", "separate"])
def test_generation_invokes_real_upstream_pipeline_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode) -> None:
    quantized = mode in ("dit", "extra")
    variant = "acemusic_flash_int8" if quantized else "acemusic_flash_bf16"
    config = _config(tmp_path, run_mode="generate", variant=variant)
    root = _write_assets(config)

    def metadata(path, target):
        path.mkdir(parents=True)
        meta = {"backend": "acemusic_flash", "model_variant": "acemusic_flash_bf16"}
        if target != "lm":  # Legacy LM metadata.
            meta["target"] = target
        (path / "metadata.json").write_text(json.dumps(meta))
        return path

    def merge(source, path, destination, meta):
        assert meta["target"] == ("dit" if source.name == "dit" else "lm")
        destination.mkdir()

    if mode != "base":
        monkeypatch.setattr("arrietty.training.acemusic_flash_dit.merge_acemusic_flash_dit_adapter", merge)
        monkeypatch.setattr("arrietty.training.acemusic_flash.merge_acemusic_flash_adapter", merge)
    if mode in ("extra", "separate"):
        config.acemusic_flash.dit_adapter_path = metadata(tmp_path / "extra", "dit")
    if mode in ("lm", "dit", "both", "separate"):
        config.eval.adapter_path = metadata(tmp_path / "adapter", "lm" if mode == "separate" else mode)
    if mode == "both":
        for name in ("lm", "dit"):
            metadata(config.eval.adapter_path / f"{name}_adapter", name)
    config.eval.audio_output = tmp_path / "audio-out"
    _check_generation(config, tmp_path, monkeypatch, mode, root)


def _check_generation(config, tmp_path, monkeypatch, mode, root, check_workers=None, *, render=False,
                      music_tokens=(1, 2, 3, 4, 5)):
    import numpy as np

    quantized = mode in ("dit", "extra")
    calls = {}

    def validate_options(values):
        calls["options"] = values
        return {**values, "redo": 16, "sampler": "ab3", "steps": 15, "cfg_scale": 1.0}

    class Session:
        def __init__(self, session_root, options):
            self.directory = Path(session_root) / "session"
            self.directory.mkdir(parents=True)
            self.options = options
            self.events = []
            self.status = "created"
            self.pcm = self.directory / "audio.f32"
            np.ones((4800, 2), dtype="<f4").tofile(self.pcm)

    class Pipeline:
        def __init__(self, commands, logs, *, staged, quiet):
            calls["commands"] = commands
            calls["staged"] = staged
            assert quiet is True

        def run(self, session):
            if render:
                assert session.options["fixed_window"] and not session.options["streaming"]
                session.state = dict(condition=dict(caption="song", lyrics="", duration_seconds=0.2),
                                     music_tokens=list(music_tokens))
                session.timeline = SimpleNamespace(validate_latent=lambda: None)
                session.append = lambda start, data: None
                self.render_whole(session)
            session.status = "complete"

        def close(self):
            calls["closed"] = True

    def worker_commands(args):
        assert args.target.is_dir() and args.dit.is_dir()
        if check_workers:
            check_workers(args)
        calls["worker_args"] = args
        return {"lm": ["lm"], "audio": ["audio"]}

    def committed_pcm(path):
        return np.memmap(path, dtype="<f4", mode="r", shape=(4800, 2))

    def write_wav(audio, output):
        import wave
        with wave.open(str(output), "wb") as handle:
            handle.setparams((2, 2, 48000, len(audio), "NONE", "not compressed"))
            handle.writeframes((audio * 1000).astype("<i2").tobytes())

    monkeypatch.setattr(
        "arrietty.training.acemusic_flash._require_acemusic_runtime",
        lambda: (committed_pcm, write_wav, worker_commands, validate_options, Pipeline, Session),
    )
    monkeypatch.setattr(
        "arrietty.audio_quality.inspect_audio",
        lambda path, **kwargs: {
            "sample_rate": 48000,
            "channels": 2,
            "duration_seconds": 0.1,
            "ok": True,
            "issues": [],
        },
    )
    events = []
    metrics = []
    from arrietty.training.acemusic_flash import generate_acemusic_flash

    generate_acemusic_flash(
        config,
        run_dir=tmp_path / "run",
        log_event=lambda level, event, message, payload=None: events.append((event, payload)),
        update_metrics=lambda epoch, step, payload: metrics.append(payload),
    )

    args = calls["worker_args"]
    assert args.backend == "pytorch"
    assert args.lm_backend == ("nanovllm" if quantized else "transformers")
    if mode in ("lm", "both", "separate"):
        assert args.target.name == "merged_lm"
    else:
        assert args.target == root / ("lm-int8" if quantized else "lm")
    if mode in ("base", "lm"):
        assert args.dit == root / "dit"
    else:
        assert args.dit.name == "merged_dit"
    assert args.decoder == root / "decoder"
    assert calls["staged"] is True
    if config.acemusic_flash.blueprint_yaml:
        assert config.eval.style_prompt in calls["options"]["caption"]
    else:
        assert calls["options"]["caption"] == config.eval.style_prompt
    assert calls["options"]["steps"] == 15
    assert metrics[-1]["sample_rate"] == 48000
    assert metrics[-1]["channels"] == 2
    assert (tmp_path / "audio-out" / "acemusic-flash.wav").is_file()
    return calls["options"]


def _fake_scheduler_module(monkeypatch: pytest.MonkeyPatch, torch):
    module = ModuleType("arrietty.transformers_compat")

    def get_scheduler(name, *, optimizer, num_warmup_steps, num_training_steps):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)

    module.get_scheduler = get_scheduler
    module.Adafactor = torch.optim.AdamW
    monkeypatch.setitem(sys.modules, "arrietty.transformers_compat", module)


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    vocab_size = 130
    special = {"<|im_end|>": 1, "</think>": 110, "<|32767|>": 129,
               **{f"<|{i:05d}|>": 111 + i for i in range(18)}}

    def convert_tokens_to_ids(self, token):
        return self.special.get(token)

    def __call__(self, text: str, **kwargs):
        import re
        from collections import UserDict

        parts = re.findall(r"<\|(?:im_end|\d{5})\|>|</think>|.", text, re.DOTALL)
        ids = [self.special[part] if part in self.special else ord(part[0]) % 108 + 2 for part in parts]
        if kwargs.get("truncation"):
            ids = ids[: int(kwargs.get("max_length", len(ids)))]
        return UserDict({"input_ids": ids or [1]})


def _tiny_causal_lm(torch):
    class Tower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(130, 8)
            self.q_proj = torch.nn.Linear(8, 8)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=self.q_proj(self.embed(input_ids)))

    model = torch.nn.Module()
    model.model = Tower()
    model.lm_head = torch.nn.Linear(8, 130)
    return model


@pytest.mark.parametrize("audio", [False, True])
def test_native_training_writes_finite_nonzero_adapter_and_trainer_state(tmp_path, monkeypatch, audio):
    import numpy as np

    from arrietty.training import acemusic_flash as flash

    batches = []
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    original = flash._lm_training_loss

    def record(model, input_ids, attention_mask, labels):
        batches.append((input_ids, labels))
        return original(model, input_ids, attention_mask, labels)

    monkeypatch.setattr(flash, "_lm_training_loss", record)

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            assert kwargs["extra_special_tokens"] == {}
            return _TinyTokenizer()

    class AutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            torch.manual_seed(123)
            return _tiny_causal_lm(torch)

    fake_transformers = SimpleNamespace(AutoTokenizer=AutoTokenizer, AutoModelForCausalLM=AutoModel)
    monkeypatch.setattr(
        "arrietty.training.acemusic_flash._training_dependencies",
        lambda: (torch, fake_transformers, safetensors_torch),
    )
    _fake_scheduler_module(monkeypatch, torch)

    config = _config(tmp_path)
    _write_assets(config)
    config.trainer.device = "cpu"
    config.trainer.precision = "fp32"
    config.trainer.batch_size = 1
    config.trainer.gradient_accumulation = 1
    config.trainer.epochs = 1
    config.trainer.learning_rate = 0.01
    config.trainer.warmup_steps = 0
    config.trainer.scheduler_type = "constant"
    config.trainer.save_every = 1
    config.trainer.log_every = 1
    config.lora.rank = 2
    config.lora.alpha = 2
    config.lora.dropout = 0.0
    config.acemusic_flash.lm_use_loop = False
    config.acemusic_flash.max_seq_length = 64

    if audio:
        np.save(tmp_path / "tokens.npy", np.array([0, 32767], dtype=np.int32))
        config.dataset.manifest_csv.write_text("caption,lyrics,music_tokens_path\npop,,tokens.npy\n")
        config.acemusic_flash.max_seq_length = 512
    events = []
    metrics = []
    from arrietty.training.acemusic_flash import train_acemusic_flash

    train_acemusic_flash(
        config,
        run_dir=tmp_path / "run",
        log_event=lambda level, event, message, payload=None: events.append((event, level)),
        update_metrics=lambda epoch, step, payload: metrics.append((epoch, step, payload)),
    )

    inputs, labels = batches[0]
    assert ("loop_unavailable", "info") not in events
    if audio:
        prompt = flash.build_lm_training_prompt("pop", "")
        assert prompt == flash.build_chat_prompt(flash.prepare_user_prompt("pop", "") + "\n\n# Reference\nnone\nuse_abc: false")
        target = "<think>\nduration: 0.08\n</think>\n\n<|00000|><|32767|><|im_end|>"
        assert inputs[0].tolist() == _TinyTokenizer()(prompt + target)["input_ids"]
        assert labels[0].tolist() == [-100] * len(_TinyTokenizer()(prompt)["input_ids"]) + _TinyTokenizer()(target)["input_ids"]
    else:
        assert ("text_only_fallback", "warning") in events
        assert torch.equal(inputs, labels)

    adapter_dir = tmp_path / "run" / "final_adapter"
    assert (adapter_dir / "adapter_model.safetensors").is_file()
    assert (adapter_dir / "trainer_state.pt").is_file()
    metadata = json.loads((adapter_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["backend"] == "acemusic_flash"
    assert metadata["model_variant"] == "acemusic_flash_bf16"
    assert metadata["target"] == "lm"
    assert metadata["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert metadata["epoch"] == 1
    state = safetensors_torch.load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    assert any(name.endswith("q_proj.lora_B") for name in state)
    assert all(torch.isfinite(tensor).all() for tensor in state.values())
    assert any((tensor != 0).any() for tensor in state.values())
    trainer_state = torch.load(adapter_dir / "trainer_state.pt", map_location="cpu", weights_only=True)
    assert trainer_state["epoch"] == 1
    assert trainer_state["step"] == metadata["step"]
    assert "optimizer" in trainer_state and "scheduler" in trainer_state and "rng" in trainer_state
    assert any(name == "complete" for name, _ in events)
    assert metrics


def test_native_training_resume_restores_adapter_and_optimizer_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    class AutoTokenizer:
        @staticmethod
        def from_pretrained(*args, local_files_only):
            assert local_files_only
            return _TinyTokenizer()

    class AutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            torch.manual_seed(123)
            return _tiny_causal_lm(torch)

    monkeypatch.setattr(
        "arrietty.training.acemusic_flash._training_dependencies",
        lambda: (torch, SimpleNamespace(AutoTokenizer=AutoTokenizer, AutoModelForCausalLM=AutoModel), safetensors_torch),
    )
    _fake_scheduler_module(monkeypatch, torch)

    config = _config(tmp_path)
    _write_assets(config)
    config.trainer.device = "cpu"
    config.trainer.precision = "fp32"
    config.trainer.batch_size = 1
    config.trainer.gradient_accumulation = 1
    config.trainer.epochs = 1
    config.trainer.learning_rate = 0.01
    config.trainer.warmup_steps = 0
    config.trainer.scheduler_type = "constant"
    config.trainer.save_every = 0
    config.lora.rank = 2
    config.lora.alpha = 2
    config.lora.dropout = 0.0
    config.acemusic_flash.lm_use_loop = False
    config.acemusic_flash.max_seq_length = 64

    from arrietty.training.acemusic_flash import train_acemusic_flash

    train_acemusic_flash(
        config,
        run_dir=tmp_path / "first",
        log_event=lambda *args, **kwargs: None,
        update_metrics=lambda *args: None,
    )

    resumed = _config(tmp_path)
    _write_assets(resumed)
    resumed.trainer.device = "cpu"
    resumed.trainer.precision = "fp32"
    resumed.trainer.batch_size = 1
    resumed.trainer.gradient_accumulation = 1
    resumed.trainer.epochs = 2
    resumed.trainer.learning_rate = 0.01
    resumed.trainer.warmup_steps = 0
    resumed.trainer.scheduler_type = "constant"
    resumed.trainer.save_every = 0
    resumed.trainer.resume_from = tmp_path / "first" / "final_adapter"
    resumed.lora.rank = 2
    resumed.lora.alpha = 2
    resumed.lora.dropout = 0.0
    resumed.acemusic_flash.lm_use_loop = False
    resumed.acemusic_flash.max_seq_length = 64

    for key in ("alpha", "rank", "bias", "dropout", "target_modules", "lm_use_loop"):
        metadata_file = resumed.trainer.resume_from / "metadata.json"
        saved = metadata_file.read_text()
        metadata_file.write_text(json.dumps({**json.loads(saved), key: "different"}))
        with pytest.raises(ConfigError, match=key):
            train_acemusic_flash(resumed, run_dir=tmp_path / "bad", log_event=lambda *a: None, update_metrics=lambda *a: None)
        metadata_file.write_text(saved)
    events = []
    train_acemusic_flash(
        resumed,
        run_dir=tmp_path / "second",
        log_event=lambda level, event, message, payload=None: events.append((event, payload)),
        update_metrics=lambda *args: None,
    )

    metadata = json.loads((tmp_path / "second" / "final_adapter" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["epoch"] == 2
    assert metadata["step"] == 2
    resume_events = [payload for name, payload in events if name == "resume"]
    assert resume_events and resume_events[0]["state"] == "optimizer/scheduler state"
    assert resume_events[0]["epoch"] == 1
    assert resume_events[0]["step"] == 1


def test_quantized_generation_rejects_incompatible_transformers_baseline(tmp_path: Path) -> None:
    for variant in ("acemusic_flash_int8", "acemusic_flash_int4"):
        config = _config(tmp_path, variant=variant, run_mode="generate")
        config.acemusic_flash.lm_backend = "transformers"
        with pytest.raises(ConfigError, match="INT8/INT4"):
            validate_acemusic_flash_config(config)
    config = _config(tmp_path, variant="acemusic_flash_fp8", run_mode="generate")
    config.acemusic_flash.lm_backend = "nanovllm"
    with pytest.raises(ConfigError, match="FP8"):
        validate_acemusic_flash_config(config)
    config.acemusic_flash.lm_backend = "vllm"
    validate_acemusic_flash_config(config)


def test_graph_compile_selects_supported_quantized_lm_backend(tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    expected = {
        "acemusic_flash_bf16": "transformers",
        "acemusic_flash_fp8": "vllm",
        "acemusic_flash_int8": "nanovllm",
        "acemusic_flash_int4": "nanovllm",
    }
    for variant, backend in expected.items():
        graph = _inference_template_graph(tmp_path, "acemusic_flash")
        model = next(node for node in graph["nodes"] if node["type"] == "model_acemusic_flash")
        model["params"]["model_variant"] = variant
        config = compile_graph_spec(graph, project_root=tmp_path).config
        assert config.acemusic_flash.lm_backend == backend


def test_audio_config_round_trip_assets_and_manifest(tmp_path: Path) -> None:
    import numpy as np

    from arrietty.acemusic_flash_assets import (
        default_ace_spec_encoder_path,
        default_acemusic_flash_audio_tokenizer_path,
    )

    config = _config(tmp_path)
    assert config.acemusic_flash.training_target == "lm"
    assert not config.acemusic_flash.allow_non_commercial_tokenizer_download
    paths = resolved_acemusic_flash_assets(config)
    root = config.trainer.checkpoints_dir
    assert paths["spec encoder"] == default_ace_spec_encoder_path(root) == root / "ace_spec_encoder_v2.safetensors"
    assert paths["audio tokenizer"] == default_acemusic_flash_audio_tokenizer_path(root) == root / "flash-audiotok-v1.safetensors"
    payload = config.to_dict()
    payload["acemusic_flash"].update(
        training_target="both", spec_encoder_path=str(root / "encoder"), use_closed_loop_encoder=False,
        audio_tokenizer_path=str(root / "tokenizer"), allow_non_commercial_tokenizer_download=True,
        music_tokens_column="codes", dit_timestep_sampling="uniform", dit_continuation_prob=0.25,
        dit_max_audio_frames=15000, dit_cache_dir=str(root / "cache"), dit_adapter_path=str(root / "adapter"),
        lm_use_loop=False, lm_mask_prompt_loss=False,
    )
    config = RunConfig.from_dict(payload)
    validate_acemusic_flash_config(config)
    assert config.to_dict()["acemusic_flash"] == payload["acemusic_flash"]
    assert RunConfig.from_dict(config.to_dict()).acemusic_flash == config.acemusic_flash
    _write_assets(config)
    assert resolved_acemusic_flash_assets(config)["audio tokenizer"] == root / "tokenizer"
    assert missing_acemusic_flash_assets(config) == [f"ACE Music Flash spec encoder: {root / 'encoder'}"]
    (root / "encoder").write_bytes(b"synthetic")
    assert missing_acemusic_flash_assets(config) == []
    config.dataset.manifest_csv.write_text("caption,lyrics,codes\npop,,ids.npy\nrock,,\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="codes.*ids.npy"):
        read_acemusic_flash_rows(config)
    np.save(tmp_path / "ids.npy", [1])
    first, second = read_acemusic_flash_rows(config)
    assert first.music_tokens_path == (tmp_path / "ids.npy").resolve()
    assert second.music_tokens_path is None


@pytest.mark.parametrize(("key", "value"), [
    ("training_target", "bad"), ("dit_timestep_sampling", "bad"), ("music_tokens_column", " "),
    ("dit_continuation_prob", float("nan")), ("dit_continuation_prob", float("inf")),
    ("dit_continuation_prob", -0.01), ("dit_continuation_prob", 1.01),
    ("dit_max_audio_frames", 0), ("dit_max_audio_frames", 3), ("dit_max_audio_frames", 15002),
    ("dit_max_audio_frames", True), ("dit_steps", 3.5), ("dit_steps", False),
    ("staged", "false"), ("abc_mode", "false"), ("whole_song", "false"),
    ("dit_max_audio_frames", 2.5), ("allow_non_commercial_tokenizer_download", "false"),
])
def test_audio_config_invalid(tmp_path: Path, key, value) -> None:
    payload = _config(tmp_path).to_dict()
    payload["acemusic_flash"][key] = value
    with pytest.raises(ConfigError, match=key):
        validate_acemusic_flash_config(RunConfig.from_dict(payload))


@pytest.mark.parametrize("values", [[], [[0]], [-1], [32768], [1.5], [2**32], [True]])
def test_invalid_music_tokens(tmp_path: Path, values) -> None:
    import numpy as np

    from arrietty.acemusic_flash_tokenizer import format_music_tokens_text, load_music_tokens_npy

    path = tmp_path / "tokens.npy"
    np.save(path, values)
    with pytest.raises(ConfigError):
        load_music_tokens_npy(path)
    with pytest.raises(ConfigError):
        format_music_tokens_text(values)


def test_music_token_sources_and_opt_in(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    from arrietty import acemusic_flash_tokenizer as bridge

    monkeypatch.setitem(sys.modules, "wannabe_tokenizer", None)
    with pytest.raises(bridge.MissingDependencyError, match="GIT_LFS_SKIP_SMUDGE"):
        bridge.AceMusicFlashAudioTokenizer(tmp_path / "weights")
    with pytest.raises(ConfigError, match="ace-music-v1-flash-community-license.*non-commercial.*music_tokens_path"):
        bridge.download_acemusic_flash_audio_tokenizer(tmp_path)
    path = tmp_path / "tokens.npy"
    np.save(path, np.array([0, 7, 32767], dtype=np.uint64))
    ids = bridge.resolve_row_music_tokens(music_tokens_path=path, audio_path=path, tokenizer=object())
    assert ids.dtype == np.int32 and ids.flags.c_contiguous
    assert bridge.format_music_tokens_text(ids) == "<|00000|><|00007|><|32767|>"
    with pytest.raises(ConfigError, match="music_tokens_path"):
        bridge.resolve_row_music_tokens(music_tokens_path=None, audio_path=None)
    assert bridge.resolve_row_music_tokens(music_tokens_path=None, audio_path=None, required=False) is None

    def tokenize_file(audio_path, *, max_seconds):
        assert audio_path == path and max_seconds == 1.5
        return [123]

    result = bridge.resolve_row_music_tokens(
        music_tokens_path=None, audio_path=path, tokenizer=SimpleNamespace(tokenize_file=tokenize_file), max_seconds=1.5,
    )
    assert result.dtype == np.int32 and result.tolist() == [123]


def test_optional_audio_tokenizer_runtime(tmp_path: Path, monkeypatch, caplog) -> None:
    import numpy as np

    from arrietty.acemusic_flash_tokenizer import AceMusicFlashAudioTokenizer

    class Runtime:
        def __init__(self, path, device):
            assert path == str(tmp_path / "checkpoint") and device == "cpu"

        def tokenize(self, wave):
            return [wave.shape[1]]

    monkeypatch.setitem(sys.modules, "wannabe_tokenizer", SimpleNamespace(WannabeTokenizer=Runtime))
    monkeypatch.setitem(sys.modules, "wannabe_tokenizer.audio", SimpleNamespace(
        SAMPLE_RATE=100, load_audio=lambda path: np.zeros((2, 200)),
    ))
    tok = AceMusicFlashAudioTokenizer(tmp_path / "checkpoint")
    assert "non-commercial" in caplog.text
    assert tok.tokenize_file(tmp_path / "song", max_seconds=0.5).tolist() == [50]
    monkeypatch.setattr(sys.modules["wannabe_tokenizer.audio"], "load_audio", lambda path: np.zeros(200))
    assert tok.tokenize_file(tmp_path / "mono", max_seconds=0.5).tolist() == [50]
    with pytest.raises(ConfigError):
        tok.tokenize_waveform(np.zeros((2, 32768)))


@pytest.fixture(scope="module")
def small_encoder():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    from arrietty.acemusic_flash_encoder import AceSpecEncoderV2

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(2, threads))
        yield AceSpecEncoderV2(seq_dim=48, seq_layers=1, seq_heads=6).eval()
    finally:
        torch.set_num_threads(threads)


def test_encoder_default_layout(small_encoder) -> None:
    import torch

    with torch.device("meta"):
        model = type(small_encoder)()
    assert (model.seq_dim, model.seq_layers, model.seq_heads) == (768, 6, 12)
    assert len(model.state_dict()) == 407
    assert sum(p.numel() for p in model.parameters()) == 84_154_124


def test_encoder_closed_loop_and_one_pass(small_encoder) -> None:
    import torch

    from arrietty.acemusic_flash_encoder import encode_audio_to_acemusic_latents

    calls = []

    class Decoder(torch.nn.Module):
        def bottleneck_block(self, z):
            calls.append("bottleneck")
            return z

        def pre_split_block(self, x):
            calls.append("split")
            assert x.shape == (1, 16, 2, 8)
            return x

        def decoder_stream(self, x):
            calls.append("stream")
            assert x.shape == (2, 8, 2, 8)
            return x.new_zeros(2, 2, 8, 2048)

        def output_conv(self, x):
            calls.append("output")
            return x

    wave = torch.linspace(-0.2, 0.2, 1921).repeat(2, 1)
    decoder = Decoder()
    with torch.inference_mode():
        base, refined = small_encoder.forward_dual_stage(wave, decoder)
    assert calls == ["bottleneck", "split", "stream", "output"]
    assert base.shape == (1, 128, 2)
    torch.testing.assert_close(base, refined)
    calls.clear()
    result = encode_audio_to_acemusic_latents(small_encoder, wave, spec_decoder=decoder, use_closed_loop=False)
    assert not calls
    torch.testing.assert_close(result, base[0].T)


def test_encoder_closed_loop_modulelist_decoder(small_encoder) -> None:
    import torch

    from arrietty.acemusic_flash_encoder import encode_audio_to_acemusic_latents

    calls = []

    class Stage(torch.nn.Module):
        def __init__(self, tag: str, *, expand: bool = False):
            super().__init__()
            self.tag = tag
            self.expand = expand

        def forward(self, x):
            calls.append(self.tag)
            if self.expand:
                return x.new_zeros(x.shape[0], 2, 4 * x.shape[2], 2048)
            return x

    class ModuleListDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder_stream = torch.nn.ModuleList([Stage("b0"), Stage("b1", expand=True)])

        def bottleneck_block(self, z):
            calls.append("bottleneck")
            return z

        def pre_split_block(self, x):
            calls.append("split")
            return x

        def output_conv(self, x):
            calls.append("output")
            return x

    wave = torch.linspace(-0.2, 0.2, 1921).repeat(2, 1)
    latents, used_cl = encode_audio_to_acemusic_latents(
        small_encoder, wave, spec_decoder=ModuleListDecoder(), use_closed_loop=True, return_closed_loop_used=True
    )
    assert used_cl is True
    assert latents.shape == (2, 128)
    assert calls == ["bottleneck", "split", "b0", "b1", "output", "b0", "b1", "output"]


def test_encoder_overlap_add(small_encoder) -> None:
    import torch

    from arrietty.acemusic_flash_encoder import encode_audio_to_acemusic_latents

    wave = torch.linspace(-0.1, 0.1, 3 * 1920).repeat(2, 1)
    result = encode_audio_to_acemusic_latents(small_encoder, wave, window_frames=2, stride_frames=1)
    assert result.shape == (3, 128) and result.is_contiguous()
    assert result.device.type == "cpu" and result.dtype == torch.float32 and torch.isfinite(result).all()
    with torch.inference_mode():
        a, b = small_encoder(torch.stack([wave[:, :3840], wave[:, 1920:]])).transpose(1, 2)
        torch.testing.assert_close(result, torch.stack([a[0], (a[1] + b[0]) / 2, b[1]]))


def test_encoder_checkpoint_round_trip(small_encoder, tmp_path: Path) -> None:
    import torch
    from torch.nn.utils.parametrize import is_parametrized

    from arrietty.acemusic_flash_encoder import load_ace_spec_encoder_v2

    path = tmp_path / "encoder.safetensors"
    small_encoder.save_weights(path)
    wave = torch.zeros(2, 1920)
    for fold in (False, True):
        model = load_ace_spec_encoder_v2(path, fold_weight_norm=fold)
        assert not model.training and model.get_config_dict() == small_encoder.get_config_dict()
        assert is_parametrized(model.in_conv_4096, "weight") == (not fold)
        actual = model.encode_track(wave)
        if not fold:
            assert model.state_dict().keys() == small_encoder.state_dict().keys()
            expected = actual
        else:
            torch.testing.assert_close(actual, expected)


def test_load_audio_48k_stereo(tmp_path: Path, small_encoder) -> None:
    import numpy as np
    import torch

    sf = pytest.importorskip("soundfile")
    from arrietty.acemusic_flash_encoder import encode_audio_to_acemusic_latents, load_audio_48k_stereo

    path = tmp_path / "mono.wav"
    sf.write(path, np.linspace(-0.5, 0.5, 4410), 44100)
    audio = load_audio_48k_stereo(path)
    assert audio.shape == (2, 4800) and audio.dtype == torch.float32
    torch.testing.assert_close(audio[0], audio[1])
    assert encode_audio_to_acemusic_latents(small_encoder, path, max_seconds=0.04).shape == (1, 128)


def test_audio_component_downloads_are_explicit(tmp_path: Path, monkeypatch, small_encoder) -> None:
    from arrietty import acemusic_flash_encoder as encoder
    from arrietty import acemusic_flash_tokenizer as bridge

    calls = []

    def download(*, repo_id, filename, local_dir):
        calls.append((repo_id, filename))
        path = Path(local_dir or tmp_path) / filename
        path.write_bytes(b"synthetic")
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    root = tmp_path / "assets"
    with pytest.raises(ConfigError):
        bridge.download_acemusic_flash_audio_tokenizer(root)
    assert not calls and not root.exists()
    assert encoder.download_ace_spec_encoder_v2(root, filename="custom.safetensors") == root / "custom.safetensors"
    assert (root / "custom.safetensors").read_bytes() == b"synthetic"
    path = bridge.download_acemusic_flash_audio_tokenizer(root, allow_non_commercial_download=True)
    assert path == root / "flash-audiotok-v1.safetensors"
    assert calls == [
        (encoder.ACE_SPEC_ENCODER_V2_REPO, "ace_spec_encoder_v2.safetensors"),
        (bridge.ACEMUSIC_FLASH_AUDIO_TOKENIZER_REPO, "flash-audiotok-v1.safetensors"),
    ]


@pytest.fixture
def tiny_dit(tmp_path, small_encoder):
    import torch
    from safetensors.torch import save_file

    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from arrietty.training.acemusic_flash_dit import DiTTower, FlowText2Music

    config = _config(tmp_path)
    root = _write_assets(config)
    directory = root / "dit"
    spec = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                linear_num_key_heads=2, linear_num_value_heads=2,
                linear_key_head_dim=8, linear_value_head_dim=8,
                layer_types=["full_attention", "linear_attention"],
                rope_parameters=dict(type="default", rope_theta=10000000., partial_rotary_factor=0.25))
    (directory / "config.json").write_text(json.dumps(dict(patch_size=1, tower=spec, text_tower=spec)))
    (directory / "tokenizer").mkdir()
    (directory / "tokenizer" / "tokenizer.json").write_text("{}")
    torch.manual_seed(17)
    model = FlowText2Music(16, 16, {
        "embeddings.mask_embed.weight": torch.empty(2, 16),
        "embeddings.time_embed.weight": torch.empty(12, 16),
        "embeddings.ace_music_token_embed.weight": torch.empty(64, 8),
    })
    state = {"model." + k: v for k, v in model.state_dict().items()}
    for name in ("model", "prompt_encoder", "lyrics_encoder"):
        tower = DiTTower(spec, bidirectional=name == "model")
        for key, tensor in tower.state_dict().items():
            if key == "norm.weight":
                state["model.final_norm.weight" if name == "model" else name + ".norm.weight"] = tensor
            else:
                state[name + ".transformer." + key] = tensor
        if name != "model":
            state[name + ".embed_tokens.weight"] = torch.randn(32, 16)
    for i in range(2):
        prefix = f"model.transformer.layers.{i}.refiner_"
        state[prefix + "key"] = torch.randn(3, 16)
        state[prefix + "value"] = torch.randn(3, 16)
        state[prefix + "scale"] = torch.tensor(0.25)
    state.update(silence_latents=torch.randn(1, 3, 128), prompt_null_emb=torch.randn(16), lyrics_null_emb=torch.randn(16))
    save_file(state, directory / "weights.safetensors", metadata={"fixture": "native"})
    resolved_acemusic_flash_assets(config)
    config.acemusic_flash.training_target = "dit"
    return config


def _dit_inputs():
    import torch

    return (torch.randn(6, 128), torch.randn(6, 128), torch.ones(6, dtype=torch.long),
            torch.arange(6), torch.tensor([0.3]), torch.randn(1, 3, 16), torch.randn(1, 4, 16))


def test_dit_refiner_and_wrapped_query(tiny_dit):
    import torch

    from arrietty.training import acemusic_flash_dit as dit

    model, _ = dit.load_dit(tiny_dit.acemusic_flash.dit_dir, "cpu", torch.float32)
    assert model.transformer.has_refiner
    inputs = _dit_inputs()
    inputs[0].requires_grad_()
    base = model(*inputs)
    grad = torch.autograd.grad(base.sum(), inputs[0])[0]
    mixer = model.transformer.layers[1].linear_attn
    x = torch.randn(1, 6, 16)
    _, query = dit._gdn_with_query(mixer, x)
    dit.apply_lora_adapters(model, target_modules=[*dit.ACEMUSIC_FLASH_DIT_DEFAULT_TARGET_MODULES, "in_proj_qkv"],
                            rank=2, alpha=4, dropout=0, bias_mode="none")
    model.train()
    model.transformer.gradient_checkpointing = True
    actual = model(*inputs)
    torch.testing.assert_close(actual, base, atol=1e-5, rtol=0)
    actual.sum().backward()
    torch.testing.assert_close(inputs[0].grad, grad, atol=1e-5, rtol=0)
    assert mixer.in_proj_qkv.lora_B.grad.abs().sum() > 0
    with torch.no_grad():
        mixer.in_proj_qkv.lora_B.fill_(0.1)
    _, updated = dit._gdn_with_query(mixer, x)
    assert not torch.allclose(updated, query)
    projected = mixer.in_proj_qkv(x)[..., :mixer.key_dim].transpose(1, 2)
    expected = torch.nn.functional.conv1d(projected, mixer.conv1d.weight[:mixer.key_dim],
                                          padding=mixer.conv1d.padding, groups=mixer.key_dim)
    torch.testing.assert_close(updated, torch.nn.functional.silu(expected[..., :6]).transpose(1, 2).reshape_as(updated))


def test_dit_refiner_compatible_with_block_swap_stream_and_steering(tiny_dit):
    import torch

    from arrietty.training import acemusic_flash_dit as dit
    from arrietty.training.activation_steering import (
        STEERING_SCHEMA_VERSION,
        SteeringArtifactMetadata,
        SteeringHookSession,
        SteeringVectorBundle,
    )
    from arrietty.training.block_swap import BlockSwapPlan, TransformerBlockSwap, stream_module

    model, _ = dit.load_dit(tiny_dit.acemusic_flash.dit_dir, "cpu", torch.float32)
    tower = model.transformer
    assert tower.has_refiner
    refiner_indices = [i for i, layer in enumerate(tower.layers) if hasattr(layer, "refiner_key")]
    assert refiner_indices

    inputs = _dit_inputs()
    with torch.no_grad():
        base = model(*inputs)

    plan = BlockSwapPlan(
        total_blocks=len(tower.layers),
        resident_blocks=0,
        swapped_indices=tuple(range(len(tower.layers))),
    )
    with TransformerBlockSwap(list(tower.layers), plan, device=torch.device("cpu")):
        with torch.no_grad():
            swapped_out = model(*inputs)
    torch.testing.assert_close(swapped_out, base, atol=1e-5, rtol=0)

    with stream_module(tower, device=torch.device("cpu"), blocks=list(tower.layers)):
        with torch.no_grad():
            streamed_out = model(*inputs)
    torch.testing.assert_close(streamed_out, base, atol=1e-5, rtol=0)

    target_idx = refiner_indices[-1]
    hidden_dim = int(tower.norm.weight.shape[0])
    vec = torch.ones(hidden_dim, dtype=torch.float32)
    bundle = SteeringVectorBundle(
        vectors={target_idx: vec},
        rms_scales={target_idx: 0.5},
        metadata=SteeringArtifactMetadata(
            backend_id="acemusic_flash",
            method="rfm_agop",
            concept_name="energy",
            layers=(target_idx,),
            layer_importance={str(target_idx): 1.0},
            hidden_dims={str(target_idx): hidden_dim},
            schema_version=STEERING_SCHEMA_VERSION,
        ),
    )
    with torch.no_grad():
        with SteeringHookSession(tower, [(bundle, 1.0, ((0.0, 0.0), (0.5, 1.5), (1.0, 0.0)))], backend_id="acemusic_flash"):
            steered_out = model(*inputs)
    assert torch.isfinite(steered_out).all()
    assert not torch.allclose(steered_out, base, atol=1e-5)


@pytest.mark.parametrize("target", ["dit", "both"])
def test_dit_target_policy_roundtrip(tmp_path, target):
    from arrietty.training import acemusic_flash_dit as dit

    payload = _config(tmp_path).to_dict()
    payload["acemusic_flash"]["training_target"] = target
    standard = ["q_proj", "k_proj", "v_proj", "o_proj"]
    expanded = list(dit.ACEMUSIC_FLASH_DIT_DEFAULT_TARGET_MODULES)
    assert len(expanded) == 14
    for preset, modules, expected in (
        (None, standard, expanded), ("explicit", standard, standard), ("auto", ["q_proj"], ["q_proj"]),
    ):
        payload["lora"]["target_modules"] = modules
        if preset:
            payload["acemusic_flash"]["target_modules_preset"] = preset
        config = RunConfig.from_dict(payload)
        for cfg in (config, RunConfig.from_dict(config.to_dict())):
            assert cfg.lora.target_modules == modules
            assert dit._dit_targets(cfg.lora, cfg.acemusic_flash) == expected


def test_dit_cache_train_resume_merge(tiny_dit, small_encoder, tmp_path, monkeypatch):
    import math

    import numpy as np
    import safetensors.torch as st
    import soundfile as sf
    import torch
    import transformers

    from arrietty.training import acemusic_flash as flash
    from arrietty.training import acemusic_flash_dit as dit

    config = tiny_dit
    section = config.acemusic_flash
    section.spec_encoder_path = tmp_path / "encoder.safetensors"
    small_encoder.save_weights(section.spec_encoder_path)
    section.use_closed_loop_encoder = False
    section.dit_cache_dir = tmp_path / "cache"
    section.dit_continuation_prob = 1.0
    sf.write(tmp_path / "song.wav", np.linspace(-0.2, 0.2, 1920 * 5), 48000)
    np.save(tmp_path / "tokens.npy", np.arange(6))
    manifest = config.dataset.manifest_csv
    manifest.write_text("caption,lyrics,audio_path,music_tokens_path\npop,[Instrumental],song.wav,tokens.npy\n")
    calls = []

    def tokenize(text, **kwargs):
        calls.append((text, kwargs["max_length"]))
        return SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]))

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenize)
    config.trainer.device = "cpu"
    config.trainer.precision = "fp32"
    config.trainer.epochs = config.trainer.save_every = 1
    config.trainer.gradient_checkpointing = True
    config.trainer.warmup_steps = 0
    config.trainer.scheduler_type = "constant"
    config.trainer.learning_rate = 0.002
    config.lora.dropout = 0.0
    config.lora.bias = "lora_only"
    config.lora.target_modules = list(dit.ACEMUSIC_FLASH_DIT_DEFAULT_TARGET_MODULES)
    metrics = []

    def train(folder):
        flash.train_acemusic_flash(config, run_dir=folder, log_event=lambda *a: None,
                                    update_metrics=lambda e, s, m: metrics.append((e, s, m)))
        assert math.isfinite(metrics[-1][2]["final_loss"])
        return folder / "final_adapter"

    first = train(tmp_path / "first")
    assert metrics[-1][:2] == (1, 1)
    assert (first.parent / "checkpoints" / "step-000001" / "trainer_state.pt").is_file()
    assert [limit for _, limit in calls] == [512, 2048]
    assert "- duration: 1 seconds\n<|endoftext|>" in calls[0][0]
    assert calls[1][0] == "# Languages\nzxx\n\n# Lyric\n[Instrumental]<|endoftext|>\n"
    cache, = section.dit_cache_dir.glob("*.safetensors")
    data = st.load_file(cache)
    assert set(data) == {"latents", "music_tokens", "prompt_h", "lyric_h"}
    assert data["latents"].shape == (5, 128) and data["music_tokens"].dtype == torch.int32
    assert data["prompt_h"].shape == data["lyric_h"].shape == (1, 3, 16)

    config.trainer.resume_from = first
    assert flash.load_acemusic_flash_adapter_metadata(first)["target_modules"] == config.lora.target_modules
    # Resume the same checkpoint from a legacy config with the LM default list.
    payload = config.to_dict()
    payload["lora"]["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj"]
    config = RunConfig.from_dict(payload)
    section = config.acemusic_flash
    config.trainer.epochs = 2
    section.dit_timestep_sampling = "uniform"
    section.dit_max_audio_frames = 4
    with monkeypatch.context() as patch:
        patch.setattr(dit, "load_ace_spec_encoder_v2", lambda *a, **kw: pytest.fail("cache miss"))
        patch.setattr(dit, "_load_text", lambda *a, **kw: pytest.fail("cache miss"))
        adapter = train(tmp_path / "second")
    assert metrics[-1][:2] == (2, 2)
    meta = flash.load_acemusic_flash_adapter_metadata(adapter)
    assert (meta["target"], meta["epoch"], meta["step"]) == ("dit", 2, 2)
    assert torch.load(adapter / "trainer_state.pt", weights_only=True)["optimizer"]["state"]
    model, _ = dit.load_dit(section.dit_dir, "cpu", torch.float32)
    dit.apply_lora_adapters(model, target_modules=meta["target_modules"], rank=meta["rank"],
                            alpha=meta["alpha"], dropout=0, bias_mode=meta["bias"])
    flash._load_adapter_parameters(torch, st, model, adapter, lora_linear_type=dit.LoRALinear)
    merged = tmp_path / "merged"
    dit.merge_acemusic_flash_dit_adapter(section.dit_dir, adapter, merged, meta)
    original = section.dit_dir / "weights.safetensors"
    output = merged / "weights.safetensors"
    assert (merged / "tokenizer" / "tokenizer.json").read_text() == "{}"
    offset, header = dit._header(original)
    assert original.read_bytes()[:offset] == output.read_bytes()[:offset]
    before, after = st.load_file(original), st.load_file(output)
    assert before.keys() == after.keys()
    for key in header:
        if not key.startswith("model.") or "refiner_" in key:
            assert torch.equal(before[key], after[key])
    assert not torch.equal(before["model.prompt_proj.weight"], after["model.prompt_proj.weight"])
    reloaded, _ = dit.load_dit(merged, "cpu", torch.float32)
    inputs = _dit_inputs()
    torch.testing.assert_close(reloaded(*inputs), model(*inputs), atol=1e-4, rtol=0)

    def recache():
        return dit.prepare_dit_cache(config, read_acemusic_flash_rows(config), tmp_path,
                                     torch.device("cpu"), torch.float32, lambda *a: None)[0]

    manifest.write_text(manifest.read_text().replace("pop", "jazz"))
    changed = recache()
    assert changed != cache and "jazz" in calls[-2][0]
    np.save(tmp_path / "tokens.npy", np.arange(4))
    newest = recache()
    assert newest != changed
    assert len(calls) == 6
    newest.write_bytes(b"truncated")
    assert recache() == newest
    assert len(calls) == 8
    assert len(st.load_file(newest)["latents"]) == 4
    had_identifier = bool(dit._identifier())
    monkeypatch.setattr(dit, "_identifier", lambda: object() if not had_identifier else None)
    assert recache() != newest
    np.save(tmp_path / "tokens.npy", np.arange(11))
    with pytest.raises(ConfigError, match="frame count mismatch"):
        recache()


def test_dit_velocity_padding_and_continuation(monkeypatch):
    import torch

    from arrietty.training.acemusic_flash_dit import flow_loss

    sample = dict(latents=torch.full((5, 128), 2.), music_tokens=torch.arange(5),
                  prompt_h=torch.zeros(1, 2, 4), lyric_h=torch.zeros(1, 1, 4))
    section = SimpleNamespace(dit_max_audio_frames=6, dit_timestep_sampling="logit_normal", dit_continuation_prob=1.)
    silence = torch.arange(3.).view(-1, 1).expand(-1, 128)
    monkeypatch.setattr(torch, "randn_like", lambda x, **kw: torch.full_like(x, 6.))

    def predict(value, source, mask, codes, t, prompt, lyric):
        assert mask.tolist() == [0, 1, 1, 1, 1, 0]
        assert codes.tolist() == [0, 1, 2, 3, 4, 4]
        torch.testing.assert_close(source[1:], silence.repeat(2, 1)[1:])
        torch.testing.assert_close(source[0], sample["latents"][0])
        torch.testing.assert_close(value[0], sample["latents"][0])
        torch.testing.assert_close(value[-1], source[-1])
        torch.testing.assert_close(value[1:-1], (2 + 4 * t).expand(4, 128))
        pred = torch.ones_like(value)
        pred[0] = pred[-1] = 100
        return pred

    assert flow_loss(predict, silence, sample, section).item() == 9.


@pytest.mark.parametrize("error", ["bias", "missing", "rank"])
def test_dit_rejects_bad_merge(tmp_path, error):
    import safetensors.torch as st
    import torch

    from arrietty.training.acemusic_flash_dit import merge_acemusic_flash_dit_adapter

    directory = tmp_path / "dit"
    directory.mkdir()
    st.save_file({"model.prompt_proj.weight": torch.ones(3, 4)}, directory / "weights.safetensors")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    name = "unknown" if error == "missing" else "prompt_proj"
    state = {name + ".lora_A": torch.ones(2, 4), name + ".lora_B": torch.ones(3, 2)}
    if error == "bias":
        state[name + ".base_bias"] = torch.ones(3)
    st.save_file(state, adapter / "adapter_model.safetensors")
    with pytest.raises(ConfigError, match="DiT"):
        merge_acemusic_flash_dit_adapter(directory, adapter, tmp_path / "out",
                                          {"rank": 3 if error == "rank" else 2, "alpha": 2})


def test_dit_bundle_training_dispatch(tmp_path, monkeypatch):
    from arrietty.training import acemusic_flash as flash
    from arrietty.training import acemusic_flash_dit as dit

    config = _config(tmp_path)
    _write_assets(config)
    config.acemusic_flash.training_target = "both"
    config.acemusic_flash.lm_use_loop = False
    seen = []

    def train(child, *, run_dir, adapter_dir, **kwargs):
        name = child.acemusic_flash.training_target
        seen.append((name, child.trainer.resume_from))
        assert run_dir.name == name and adapter_dir.name == name + "_adapter"
        adapter_dir.mkdir(parents=True)
        meta = flash._metadata(child, epoch=1, step=1, target_modules=["q_proj"])
        meta["target"] = name
        (adapter_dir / "metadata.json").write_text(json.dumps(meta))

    monkeypatch.setattr(dit, "train_acemusic_flash_dit", train)
    monkeypatch.setattr(flash, "_train_lm", train)
    for folder in ("first", "second"):
        run = tmp_path / folder
        flash.train_acemusic_flash(config, run_dir=run, log_event=lambda *a: None, update_metrics=lambda *a: None)
        config.trainer.resume_from = run / "final_adapter"
        assert flash.validate_acemusic_flash_adapter(config, config.trainer.resume_from)["target"] == "both"
    bundle = tmp_path / "first" / "final_adapter"
    assert seen == [("dit", None), ("lm", None), ("dit", bundle / "dit_adapter"), ("lm", bundle / "lm_adapter")]


@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_dit_load_precision(tiny_dit, precision):
    import torch

    from arrietty.training.acemusic_flash_dit import load_dit

    dtype = getattr(torch, precision)
    model, silence = load_dit(tiny_dit.acemusic_flash.dit_dir, "cpu", dtype)
    assert silence.dtype == dtype
    assert all(p.dtype == dtype and not p.requires_grad for p in model.parameters())
    assert model.transformer.layers[0].refiner_scale.dtype == torch.float32
    inputs = list(_dit_inputs())
    inputs[-1] = inputs[-1].to(dtype)
    inputs[-2] = inputs[-2].to(dtype)
    assert torch.isfinite(model(*inputs)).all()


def _tiny_loop_lm(directory):
    import torch
    from safetensors.torch import save_file

    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(29)
    spec = Qwen3_5TextConfig(
        vocab_size=130, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=["linear_attention", "full_attention", "full_attention"],
        rope_parameters=dict(type="default", rope_theta=10000000., partial_rotary_factor=0.25),
        use_cache=False,
    )
    model = Qwen3_5ForCausalLM(spec)
    model.save_pretrained(directory)
    loop = directory / "loop"
    loop.mkdir()
    (loop / "config.json").write_text(json.dumps(dict(layout=[1, 1, 1], depth=2, injection="orthoinj", ortho_eps=1e-6)))
    weights = {"projection.weight": torch.randn(16, 16) / 4, "log_a": torch.randn(16), "dt_bias": torch.randn(16)}
    save_file(weights, loop / "weights.safetensors")
    return model, weights


@pytest.mark.parametrize("checkpointing", [False, True])
def test_loop_matches_unrolled_boundaries_and_shared_gradients(tmp_path, checkpointing):
    from copy import deepcopy

    import torch

    from arrietty.training import acemusic_flash as flash
    from arrietty.training.lora_utils import apply_lora_adapters, freeze_module, lora_state_dict

    model, weights = _tiny_loop_lm(tmp_path)
    freeze_module(model)
    apply_lora_adapters(model, target_modules=["gate_proj"], rank=2, alpha=2, dropout=0, bias_mode="none")
    model.train()
    reference = deepcopy(model)
    flash._install_lm_loop(model, tmp_path / "loop", 32, checkpointing)
    assert {name.split(".")[2] for name in lora_state_dict(model)} == {"0", "1", "2"}
    step = torch.nn.functional.softplus(weights["dt_bias"])
    decay = torch.exp(-step * weights["log_a"].exp())
    table = torch.randn(32, 16, generator=torch.Generator().manual_seed(42)) / 4
    writes = []

    class Boundary(torch.nn.Module):
        def __init__(self, layer, first):
            super().__init__()
            self.layer = layer
            self.first = first

        def forward(self, hidden_states, **kwargs):
            if self.first:
                writes.append(hidden_states @ weights["projection.weight"].T * step)
                start = int(kwargs["position_ids"][0, 0])
                hidden_states = table[start:start + hidden_states.shape[1]]
            write = writes[-1]
            retained = hidden_states * decay
            ratio = (retained * write).sum(-1, keepdim=True) / (write.square().sum(-1, keepdim=True) + 1e-6)
            return self.layer(retained - ratio * write + write, **kwargs)

    prefix, core, suffix = reference.model.layers
    second = deepcopy(core)
    reference.model.layers = torch.nn.ModuleList([prefix, Boundary(core, True), Boundary(second, False), suffix])
    reference.config.num_hidden_layers = 4
    reference.config.layer_types = ["linear_attention"] + ["full_attention"] * 3
    ids = torch.tensor([[2, 4, 7, 9], [6, 8, 3, 0]])
    batch = dict(input_ids=ids, attention_mask=ids.ne(0).long(), position_ids=torch.arange(3, 7).expand(2, -1),
                 labels=ids.masked_fill(ids == 0, -100), use_cache=False)
    with torch.no_grad():
        torch.testing.assert_close(model(**batch).logits, reference(**batch).logits, atol=1e-5, rtol=0)
        # B starts at zero, so A can only receive gradients after B changes.
        shared = model.model.layers[1].mlp.gate_proj
        shared.lora_B.normal_(std=0.05)
        for visit in (core, second):
            visit.mlp.gate_proj.lora_B.copy_(shared.lora_B)
    hidden = model.model(**{k: v for k, v in batch.items() if k != "labels"}).last_hidden_state
    flash._chunked_causal_loss(hidden, batch["labels"], model.lm_head, chunk_size=2).backward()
    reference(**batch).loss.backward()
    for name in ("lora_A", "lora_B"):
        gradients = [getattr(layer.mlp.gate_proj, name).grad for layer in (core, second)]
        assert all(g.abs().sum() > 0 for g in gradients)
        torch.testing.assert_close(getattr(shared, name).grad, sum(gradients), atol=1e-7, rtol=1e-4)


@pytest.fixture
def joint_training(tiny_dit, small_encoder, tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    import torch
    import transformers

    config = tiny_dit
    section = config.acemusic_flash
    root = resolved_acemusic_flash_assets(config)["root"]
    _tiny_loop_lm(root / "lm")
    section.training_target = "both"
    section.max_seq_length = 512
    section.spec_encoder_path = tmp_path / "encoder.safetensors"
    small_encoder.save_weights(section.spec_encoder_path)
    section.use_closed_loop_encoder = False
    sf.write(tmp_path / "song.wav", np.linspace(-0.2, 0.2, 1920 * 5), 48000)
    np.save(tmp_path / "tokens.npy", np.arange(6, dtype=np.int32))
    config.dataset.manifest_csv.write_text("caption,lyrics,audio_path,music_tokens_path\npop,[Instrumental],song.wav,tokens.npy\n")

    def tokenizer(path, **kwargs):
        if Path(path).name == "lm":
            return _TinyTokenizer()
        return lambda *a, **kw: SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]))

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    config.trainer.device = "cpu"
    config.trainer.precision = "fp32"
    config.trainer.epochs = config.trainer.save_every = 1
    config.trainer.gradient_checkpointing = True
    config.trainer.warmup_steps = 0
    config.trainer.scheduler_type = "constant"
    config.trainer.learning_rate = 0.002
    config.lora.dropout = 0.0
    config.lora.target_modules = ["gate_proj", "q_proj", "v_proj"]
    return config


def test_both_trains_and_merges_physical_lm_and_dit(joint_training, tmp_path, monkeypatch):
    import safetensors.torch as st
    import torch

    from arrietty.training import acemusic_flash as flash

    config = joint_training
    root = resolved_acemusic_flash_assets(config)["root"]
    events = []
    run = tmp_path / "train"
    flash.train_acemusic_flash(config, run_dir=run, log_event=lambda *a: events.append(a[1]), update_metrics=lambda *a: None)
    assert not {"text_only_fallback", "loop_unavailable"}.intersection(events)
    bundle = run / "final_adapter"
    metadata = flash.validate_acemusic_flash_adapter(config, bundle)
    assert metadata["target"] == "both"
    for name in ("lm", "dit"):
        assert metadata[name + "_adapter"] == name + "_adapter"
        assert (bundle / metadata[name + "_adapter"] / "adapter_model.safetensors").is_file()
    adapter = st.load_file(bundle / "lm_adapter" / "adapter_model.safetensors")
    assert {key.split(".")[2] for key in adapter} == {"0", "1", "2"}

    def check_workers(args):
        assert (args.target / "loop" / "weights.safetensors").is_file()
        for base, merged, filename in ((root / "lm", args.target, "model.safetensors"),
                                       (root / "dit", args.dit, "weights.safetensors")):
            before, after = st.load_file(base / filename), st.load_file(merged / filename)
            assert before.keys() == after.keys()
            assert any(not torch.equal(before[key], after[key]) for key in before)

    config.run_mode = "generate"
    config.eval.adapter_path = bundle
    config.eval.audio_output = tmp_path / "audio-out"
    _check_generation(config, tmp_path, monkeypatch, "both", root, check_workers)


def test_joint_resume_uses_latest_lm_checkpoint(joint_training, tmp_path, monkeypatch):
    from arrietty.training import acemusic_flash as flash
    from arrietty.training import acemusic_flash_dit as dit

    config = joint_training
    config.trainer.epochs = 2
    config.trainer.scheduler_type = "cosine"
    config.trainer.log_every = 1
    first = tmp_path / "first"
    loss = flash._lm_training_loss
    checkpoint = first / "lm" / "checkpoints" / "step-000001"

    def interrupt(*args, **kwargs):
        if (checkpoint / "trainer_state.pt").is_file():
            raise RuntimeError("interrupted after LM checkpoint")
        return loss(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(flash, "_lm_training_loss", interrupt)
        with pytest.raises(RuntimeError, match="interrupted after LM checkpoint"):
            flash.train_acemusic_flash(config, run_dir=first, log_event=lambda *a: None, update_metrics=lambda *a: None)

    bundle = first / "final_adapter"
    assert flash.load_acemusic_flash_adapter_metadata(bundle)["phases_done"] == ["dit"]
    # A newer, unfinished save must not hide the last complete checkpoint.
    incomplete = checkpoint.with_name("step-000002")
    incomplete.mkdir()
    meta = flash.load_acemusic_flash_adapter_metadata(checkpoint)
    (incomplete / "metadata.json").write_text(json.dumps({**meta, "step": 2, "epoch": 2}))
    (incomplete / "lora.pt").write_bytes((checkpoint / "lora.pt").read_bytes())
    (incomplete / "trainer_state.pt").write_bytes(b"")
    monkeypatch.setattr(dit, "train_acemusic_flash_dit", lambda *a, **kw: pytest.fail("DiT restarted"))
    for source in (bundle, first, checkpoint):
        config.trainer.resume_from = source
        events, metrics = [], []
        flash.train_acemusic_flash(
            config, run_dir=tmp_path / f"resumed-{source.name}",
            log_event=lambda level, event, msg, data: events.append((event, data)),
            update_metrics=lambda e, s, data: metrics.append((s, data)),
        )
        resumed, = [data for event, data in events if event == "resume" and "state" in data]
        assert (Path(resumed["path"]), resumed["step"], resumed["state"]) == (checkpoint, 1, "optimizer/scheduler state")
        assert [(s, m["phase_step"]) for s, m in metrics if "loss" in m] == [(4, 2)]

    # The last epoch can also be saved immediately before bundle finalization fails.
    completed = tmp_path / "resumed-final_adapter"
    for name in ("trainer_state.pt", "lora.pt", "metadata.json"):
        (incomplete / name).write_bytes((completed / "lm" / "checkpoints" / incomplete.name / name).read_bytes())
    config.trainer.resume_from = first
    monkeypatch.setattr(flash, "_lm_training_loss", lambda *a, **kw: pytest.fail("LM repeated the last epoch"))
    output = tmp_path / "finalized"
    flash.train_acemusic_flash(config, run_dir=output, log_event=lambda *a: None, update_metrics=lambda *a: None)
    assert flash.load_acemusic_flash_adapter_metadata(output / "final_adapter")["phases_done"] == ["dit", "lm"]
    weights = Path("final_adapter/lm_adapter/adapter_model.safetensors")
    assert (output / weights).read_bytes() == (completed / weights).read_bytes()


def test_cosine_extension_updates_both_adapters_on_first_step(joint_training, tmp_path, monkeypatch):
    import safetensors.torch as st
    import torch

    from arrietty.training import acemusic_flash as flash

    config = joint_training
    config.trainer.scheduler_type = "cosine"
    callbacks = dict(log_event=lambda *a: None, update_metrics=lambda *a: None)
    flash.train_acemusic_flash(config, run_dir=tmp_path / "first", **callbacks)
    bundle = tmp_path / "first" / "final_adapter"
    config.trainer.resume_from = bundle
    config.trainer.epochs = 2
    rates = {}
    make_optimizer = flash._optimizer

    def track_optimizer(torch, child, parameters):
        optimizer = make_optimizer(torch, child, parameters)
        phase = child.acemusic_flash.training_target
        optimizer.register_step_pre_hook(lambda opt, *args: rates.setdefault(phase, []).append(opt.param_groups[0]["lr"]))
        return optimizer

    monkeypatch.setattr(flash, "_optimizer", track_optimizer)
    flash.train_acemusic_flash(config, run_dir=tmp_path / "second", **callbacks)
    for phase in ("lm", "dit"):
        assert rates[phase] == pytest.approx([config.trainer.learning_rate / 2])
        relative = Path(f"{phase}_adapter") / "adapter_model.safetensors"
        before = st.load_file(bundle / relative)
        after = st.load_file(tmp_path / "second" / "final_adapter" / relative)
        assert any(not torch.allclose(before[k], after[k]) for k in before)


def test_lm_audio_tokenizer_lifetime_and_mixed_rows(tmp_path, monkeypatch):
    import weakref

    import numpy as np
    import torch

    from arrietty import acemusic_flash_tokenizer
    from arrietty.training import acemusic_flash as flash

    config = _config(tmp_path)
    config.acemusic_flash.audio_tokenizer_path = tmp_path / "audio.safetensors"
    config.acemusic_flash.audio_tokenizer_path.write_bytes(b"fixture")
    instances = []

    class Tokenizer:
        def __init__(self, path, *, device):
            assert path == config.acemusic_flash.audio_tokenizer_path and device == "cpu"
            instances.append(weakref.ref(self))

        def tokenize_file(self, path, *, max_seconds):
            assert max_seconds == 30
            return np.arange(3)

    monkeypatch.setattr(acemusic_flash_tokenizer, "AceMusicFlashAudioTokenizer", Tokenizer)
    row = flash.AceMusicFlashRow("pop", "", tmp_path / "song.wav")
    rows = [row, row]
    tokens = flash._resolve_lm_tokens(config, rows, torch, torch.device("cpu"), lambda *a: None)
    assert len(instances) == 1 and instances[0]() is None
    assert all(value.dtype == np.int32 for value in tokens)
    with pytest.raises(ConfigError, match="Missing music tokens"):
        flash._resolve_lm_tokens(config, [row, flash.AceMusicFlashRow("jazz", "", None)],
                                 torch, torch.device("cpu"), lambda *a: None)
    with pytest.raises(ConfigError, match="max_seq_length"):
        flash._encode_rows(_TinyTokenizer(), rows, tokens, 8)
    examples = flash._encode_rows(_TinyTokenizer(), rows, tokens, 512)
    batch = flash._collate(torch, _TinyTokenizer(), examples, "cpu", mask_prompt_loss=False)
    assert torch.equal(batch["labels"], batch["input_ids"])


def test_lm_audio_without_tokenizer_is_not_text_only(tmp_path):
    from arrietty.training import acemusic_flash as flash

    config = _config(tmp_path)
    root = _write_assets(config)
    config.trainer.device = "cpu"
    config.acemusic_flash.lm_use_loop = False
    (tmp_path / "song.wav").touch()
    config.dataset.manifest_csv.write_text("caption,lyrics,audio_path\npop,,song.wav\n")
    options = dict(run_dir=tmp_path / "run", log_event=lambda *a: pytest.fail(str(a)), update_metrics=lambda *a: None)
    with pytest.raises(ConfigError, match="music_tokens_path.*audio_tokenizer_path.*auto_download.*allow_non_commercial"):
        flash.train_acemusic_flash(config, **options)
    config.dataset.manifest_csv.write_text("caption,lyrics,audio_path,split\npop,,,train\njazz,,song.wav,validation\n")
    with pytest.raises(ConfigError, match="music_tokens_path"):
        flash.train_acemusic_flash(config, **options)
    config.dataset.manifest_csv.write_text("caption,lyrics\npop,\n")
    config.acemusic_flash.lm_use_loop = True
    (root / "lm" / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 24}}))
    with pytest.raises(ConfigError, match="lm_use_loop.*weights.safetensors"):
        flash.train_acemusic_flash(config, **options)


def test_lm_duration_truncation_and_minimum_music_budget():
    import numpy as np
    import torch

    from arrietty.training import acemusic_flash as flash

    tokenizer = _TinyTokenizer()
    row = flash.AceMusicFlashRow("pop", "", None, Path("song.npy"))
    codes = np.zeros(250, dtype=np.int32)
    prompt = tokenizer(flash.build_lm_training_prompt("pop", ""))["input_ids"]
    full = tokenizer("<think>\nduration: 10\n</think>\n\n" + "<|00000|>" * 250 + "<|im_end|>")["input_ids"]
    result, = flash._encode_rows(tokenizer, [row], [codes], len(prompt) + len(full))
    assert result.ids == prompt + full
    events = []
    for count, duration in [(1, "0.04"), (18, "0.72"), (25, "1"), (250, "10")]:
        target = tokenizer(f"<think>\nduration: {duration}\n</think>\n\n" + "<|00000|>" * count)["input_ids"]
        example, = flash._encode_rows(tokenizer, [row], [codes], len(prompt) + len(target), lambda *a: events.append(a))
        assert example.ids == prompt + target
        assert example.ids[-1] != tokenizer.eos_token_id
        labels = flash._collate(torch, tokenizer, [example], "cpu")["labels"]
        assert (labels == tokenizer.special["<|00000|>"]).sum().item() == count
        assert events[-1][3] == {"truncated": 1, "examples": 1, "fraction": 1.0}
    # At one second the shorter duration string makes room for one more code.
    budget = len(prompt) + len(tokenizer("<think>\nduration: 0.96\n</think>\n\n")["input_ids"]) + 24
    example, = flash._encode_rows(tokenizer, [row], [codes], budget)
    assert example.ids == prompt + tokenizer("<think>\nduration: 1\n</think>\n\n" + "<|00000|>" * 25)["input_ids"]
    wrapper = tokenizer("<think>\nduration: 0.04\n</think>\n\n")["input_ids"]
    with pytest.raises(ConfigError, match="Increase max_seq_length"):
        flash._encode_rows(tokenizer, [row], [codes], len(prompt) + len(wrapper))


@pytest.mark.parametrize("broken", ["</think>", "<|00000|>", "<|16384|>", "<|32767|>", "gap", "tiny"])
def test_lm_rejects_broken_special_token_vocabulary(broken):
    import numpy as np

    from arrietty.training import acemusic_flash as flash

    class Tokenizer(_TinyTokenizer):
        vocab_size = 130 if broken == "tiny" else 40000
        special = {**_TinyTokenizer.special, **{f"<|{i:05d}|>": 200 + i for i in (0, 1, 17, 1024, 16384, 32767)}}

        def __call__(self, text, **kwargs):
            if text == broken or (broken == "tiny" and text == "<|00003|>"):
                return [5, 6]
            return super().__call__(text, **kwargs)

    if broken == "gap":
        Tokenizer.special["<|32767|>"] += 1
    with pytest.raises(ConfigError, match="one exact|contiguous"):
        flash._music_vocab(Tokenizer(), [np.array([3])])


def test_chunked_causal_loss_and_gradients_match_full_ce():
    import torch
    from torch.nn import functional as F

    from arrietty.training.acemusic_flash import _chunked_causal_loss

    torch.manual_seed(42)
    hidden = torch.randn(3, 19, 8, requires_grad=True)
    head = torch.nn.Linear(8, 23)
    labels = torch.randint(0, 23, (3, 19))
    labels[0, :12] = labels[1, 15:] = labels[2, :] = -100
    params = (hidden, *head.parameters())
    reference = F.cross_entropy(head(hidden)[:, :-1].reshape(-1, 23), labels[:, 1:].reshape(-1))
    expected = torch.autograd.grad(reference, params)
    chunks = []
    with head.register_forward_pre_hook(lambda module, args: chunks.append(len(args[0]))):
        loss = _chunked_causal_loss(hidden, labels, head, chunk_size=4)
    assert max(chunks) <= 4 and sum(chunks) == (labels[:, 1:] != -100).sum().item()
    torch.testing.assert_close(loss, reference, atol=1e-5, rtol=0)
    for actual, wanted in zip(torch.autograd.grad(loss, params), expected, strict=True):
        torch.testing.assert_close(actual, wanted, atol=1e-5, rtol=0)


@pytest.mark.parametrize("target", ["lm", "dit"])
def test_merge_preserves_all_untouched_bytes_and_rejects_invalid_edits(tmp_path, target):
    import safetensors.torch as st
    import torch

    from arrietty.training import acemusic_flash as flash
    from arrietty.training.acemusic_flash_dit import merge_acemusic_flash_dit_adapter

    merge = merge_acemusic_flash_adapter if target == "lm" else merge_acemusic_flash_dit_adapter
    source, adapter, destination = (tmp_path / name for name in (target, "adapter", "merged"))
    source.mkdir()
    adapter.mkdir()
    shard = source / ("model.safetensors" if target == "lm" else "weights.safetensors")
    values = {"model.proj.weight": torch.ones(3, 2, dtype=torch.float16), "model.proj.bias": torch.zeros(3),
              "model.other.weight": torch.randn(7), "other": torch.arange(5), "model.other.bias": torch.randn(7)}
    st.save_file(values, shard, metadata={"fixture": "preserve", "format": "pt"})
    original = shard.read_bytes()
    prefix = "base_model.model.model.proj."
    state = {prefix + "lora_A": torch.ones(1, 2), prefix + "lora_B": torch.ones(3, 1),
             prefix + "base_bias": torch.arange(3.)}
    meta = {"rank": 1, "alpha": 2}
    weights = adapter / "adapter_model.safetensors"
    st.save_file(state, weights)
    destination.mkdir()
    merge(source, weights, destination, meta)
    result = destination / shard.name
    patched = result.read_bytes()
    offset, header = flash._header(shard)
    assert original[:offset] == patched[:offset] and b"__metadata__" in original[:offset]
    for key, entry in header.items():
        if not key.startswith("model.proj."):
            start, end = entry["data_offsets"]
            assert original[offset+start:offset+end] == patched[offset+start:offset+end]
    assert torch.equal(st.load_file(result)["model.proj.bias"], torch.arange(3.))
    assert torch.equal(st.load_file(result)["model.proj.weight"], torch.full((3, 2), 3.))
    for path in (source, tmp_path, source / "nested", adapter, adapter / "nested", destination):
        with pytest.raises(ConfigError, match="overlap|empty"):
            merge(source, adapter, path, meta)
    assert shard.read_bytes() == original and result.read_bytes() == patched
    with pytest.raises(ConfigError, match="does not exist"):
        flash._adapter_root(adapter / "typo.safetensors")
    for kind, change, override in (
        ("rank", {}, {"rank": 2}), ("Non-finite", {}, {"alpha": 1e6}),
        ("Duplicate", {"model.proj.base_bias": torch.ones(3)}, {}),
        ("Unknown", {"model.proj.extra": torch.ones(3)}, {}),
    ):
        st.save_file({**state, **change}, weights)
        with pytest.raises(ConfigError, match=kind):
            merge(source, adapter, tmp_path / kind, {**meta, **override})
    del values["model.proj.bias"]
    st.save_file(values, shard)
    st.save_file(state, weights)
    with pytest.raises(ConfigError, match="bias"):
        merge(source, adapter, tmp_path / "missing", meta)


def test_refiner_reuses_dropout_projection_and_checkpoints_first_layer(tiny_dit, monkeypatch):
    import torch

    from arrietty.training import acemusic_flash_dit as dit

    model, _ = dit.load_dit(tiny_dit.acemusic_flash.dit_dir, "cpu", torch.float32)
    dit.apply_lora_adapters(model, target_modules=["q_proj", "in_proj_qkv"],
                            rank=2, alpha=4, dropout=0.2, bias_mode="none")
    model.train()
    tower = model.transformer
    x = torch.randn(1, 6, 16)
    positions = tower.positions(6, x.dtype)
    attn = tower.layers[0].self_attn
    gdn = tower.layers[1].linear_attn
    for module in (attn.q_proj, gdn.in_proj_qkv):
        captured = []
        with torch.no_grad():
            module.lora_B.normal_()
        with module.register_forward_hook(lambda m, args, out: captured.append(out)):
            if module is attn.q_proj:
                _, query = dit._attention_with_query(attn, x, positions, None)
                projected, = captured
                q = projected.view(1, 6, -1, 2 * attn.head_dim).chunk(2, dim=-1)[0]
                q = attn.q_norm(q).transpose(1, 2)
                expected = dit._qwen().apply_rotary_pos_emb(q, q, *positions)[0].transpose(1, 2)
            else:
                _, query = dit._gdn_with_query(gdn, x)
                projected, = captured
                conv = gdn.conv1d(projected.transpose(1, 2))
                expected = torch.nn.functional.silu(conv[:, :gdn.key_dim, :6]).transpose(1, 2).reshape_as(query)
        torch.testing.assert_close(query, expected, atol=0, rtol=0)
        query.square().sum().backward()
        assert module.lora_B.grad.abs().sum() > 0
    checks = []
    checkpoint = dit.checkpoint

    def track(fn, hidden, *args, **kwargs):
        checks.append((hidden.requires_grad, kwargs["use_reentrant"]))
        return checkpoint(fn, hidden, *args, **kwargs)

    monkeypatch.setattr(dit, "checkpoint", track)
    tower.gradient_checkpointing = True
    model(*_dit_inputs()).sum().backward()
    assert checks == [(False, False), (True, False)]


def test_token_duration_and_encoder_fallback(tmp_path, small_encoder, monkeypatch):
    import numpy as np
    import torch

    from arrietty.acemusic_flash_encoder import encode_audio_to_acemusic_latents, load_audio_48k_stereo
    from arrietty.acemusic_flash_tokenizer import resolve_row_music_tokens

    path = tmp_path / "tokens.npy"
    np.save(path, np.arange(10))
    tok = SimpleNamespace(tokenize_file=lambda *a, **kw: np.arange(10))
    for source in (path, None):
        result = resolve_row_music_tokens(music_tokens_path=source, audio_path=path, tokenizer=tok, max_seconds=0.11)
        assert result.tolist() == [0, 1, 2]

    class BadShape(torch.nn.Module):
        def forward(self, z):
            wrong = z.new_zeros(len(z), 2, z.shape[-1], 2048)
            return wrong, wrong

    wave = torch.zeros(2, 1920)
    base = encode_audio_to_acemusic_latents(small_encoder, wave)
    for decoder in (BadShape(), torch.nn.Identity()):
        with pytest.warns(RuntimeWarning, match="Disabling closed-loop"):
            output, used = encode_audio_to_acemusic_latents(
                small_encoder, wave, spec_decoder=decoder, return_closed_loop_used=True,
            )
        assert used is False
        torch.testing.assert_close(output, base)

    def resample(audio, rate, target):
        assert audio.shape == (1, 2205) and (rate, target) == (44100, 48000)
        return torch.zeros(1, 2400)

    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=lambda *a, **kw: (np.zeros((44100, 1)), 44100)))
    monkeypatch.setitem(sys.modules, "torchaudio.functional", SimpleNamespace(resample=resample))
    assert load_audio_48k_stereo(path, max_seconds=0.05).shape == (2, 2400)


def test_interrupted_joint_resume_skips_dit(tmp_path, monkeypatch):
    from arrietty.training import acemusic_flash as flash
    from arrietty.training import acemusic_flash_dit as dit

    config = _config(tmp_path)
    _write_assets(config)
    config.acemusic_flash.training_target = "both"
    config.acemusic_flash.lm_use_loop = False
    config.trainer.device = "cpu"
    calls, metrics = [], []

    def train(child, *, adapter_dir, update_metrics, **kwargs):
        phase = child.acemusic_flash.training_target
        assert child.trainer.resume_from is None
        calls.append(phase)
        if calls == ["dit", "lm"]:
            raise RuntimeError("interrupted")
        update_metrics(1, 1, {"loss": 0.1})
        adapter_dir.mkdir(parents=True)
        meta = flash._metadata(child, epoch=1, step=1, target_modules=["q_proj"])
        meta["target"] = phase
        (adapter_dir / "metadata.json").write_text(json.dumps(meta))
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"fixture")

    monkeypatch.setattr(dit, "train_acemusic_flash_dit", train)
    monkeypatch.setattr(flash, "_train_lm", train)
    callbacks = dict(log_event=lambda *a: None, update_metrics=lambda e, s, p: metrics.append((s, p["phase"])))
    with pytest.raises(RuntimeError, match="interrupted"):
        flash.train_acemusic_flash(config, run_dir=tmp_path / "first", **callbacks)
    config.trainer.resume_from = tmp_path / "first" / "final_adapter"
    config.eval.adapter_path = config.trainer.resume_from
    with pytest.raises(ConfigError, match="Incomplete"):
        flash.resolve_generation_adapters(config)
    config.eval.adapter_path = None
    assert flash.load_acemusic_flash_adapter_metadata(config.trainer.resume_from)["phases_done"] == ["dit"]
    flash.train_acemusic_flash(config, run_dir=tmp_path / "second", **callbacks)
    bundle = tmp_path / "second" / "final_adapter"
    assert flash.load_acemusic_flash_adapter_metadata(bundle)["phases_done"] == ["dit", "lm"]
    assert (bundle / "dit_adapter" / "adapter_model.safetensors").read_bytes() == b"fixture"
    assert calls == ["dit", "lm", "lm"]
    assert metrics == [(1, "dit"), (2, "lm"), (2, "lm")]


def test_audio_training_download_preflight(tmp_path, monkeypatch, small_encoder):
    from arrietty import acemusic_flash_assets as assets
    from arrietty.training.acemusic_flash import AceMusicFlashRow

    config = _config(tmp_path)
    calls = []

    def fake_download(*, repo_id, filename, local_dir):
        calls.append(filename)
        result = Path(local_dir) / filename
        result.write_bytes(b"fixture")
        return str(result)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=fake_download, snapshot_download=lambda **kw: calls.append("snapshot"),
    ))
    row = AceMusicFlashRow("pop", "", tmp_path / "song")
    precomputed = AceMusicFlashRow("pop", "", row.audio_path, tmp_path / "codes")
    for auto, consent, offline in [(False, True, False), (True, False, False), (True, True, True)]:
        config.trainer.auto_download_checkpoints = auto
        config.acemusic_flash.allow_non_commercial_tokenizer_download = consent
        config.trainer.asset_offline_mode = offline
        with pytest.raises(ConfigError, match="music_tokens_path"):
            assets.ensure_training_audio_assets(config, [row])
    assert not calls
    config.trainer.asset_offline_mode = False
    config.acemusic_flash.training_target = "dit"
    paths = assets.ensure_training_audio_assets(config, [precomputed])
    assert calls == [paths["spec encoder"].name]
    assets.ensure_training_audio_assets(config, [row, precomputed])
    assets.ensure_training_audio_assets(config, [row])
    assert calls == [paths["spec encoder"].name, paths["audio tokenizer"].name]
    options = dict(checkpoints_dir=tmp_path / "new", model_variant=config.trainer.model_variant,
                   training_target="both", allow_non_commercial_tokenizer_download=True)
    calls.clear()
    assert not assets.download_acemusic_flash_assets(**options, rows=[row], auto_download=False)
    assert not calls
    assets.download_acemusic_flash_assets(**options, rows=[precomputed])
    assert calls == ["snapshot", paths["spec encoder"].name]
    assets.download_acemusic_flash_assets(**options, rows=[row])
    assert calls[-2:] == ["snapshot", paths["audio tokenizer"].name]


def test_graph_audio_defaults_and_managed_paths(tmp_path):
    from arrietty.model_backends.acemusic_flash import extend_compile_payload, relocate_checkpoint_params

    config = _config(tmp_path, run_mode="generate")
    paths = resolved_acemusic_flash_assets(config)
    params = dict(checkpoints_dir=str(config.trainer.checkpoints_dir), spec_encoder_path=str(paths["spec encoder"]),
                  audio_tokenizer_path=str(paths["audio tokenizer"]))
    custom = str(tmp_path / "custom" / paths["audio tokenizer"].name)
    new = tmp_path / "new"
    for explicit in (False, True):
        node = {**params, **({"audio_tokenizer_path": custom} if explicit else {})}
        relocate_checkpoint_params(node, new)
        assert node["audio_tokenizer_path"] == (custom if explicit else str(new / paths["audio tokenizer"].name))
        assert node["spec_encoder_path"] == str(new / paths["spec encoder"].name)
    node = {**params, "checkpoints_dir": str(new), "audio_tokenizer_path": ""}
    relocate_checkpoint_params(node, new)
    assert node["audio_tokenizer_path"] == str(new / paths["audio tokenizer"].name)
    assert node["spec_encoder_path"] == str(new / paths["spec encoder"].name)
    payload = {}
    extend_compile_payload(payload, model_node={"params": params}, output_dir=tmp_path, optional_inputs={
        "acemusic_policy": {"params": {"music_tokens_column": "", "dit_max_audio_frames": 750.0}},
    })
    assert payload["acemusic_flash"]["music_tokens_column"] == "music_tokens_path"
    parsed = RunConfig.from_dict({**config.to_dict(), **payload})
    assert type(parsed.acemusic_flash.dit_max_audio_frames) is int
    parsed.acemusic_flash.dit_adapter_path = tmp_path / "missing"
    with pytest.raises(ConfigError, match="dit_adapter_path"):
        validate_acemusic_flash_config(parsed)


def test_dit_warmup_checkpoint_before_first_update(tiny_dit, tmp_path, monkeypatch):
    import safetensors.torch as st
    import torch

    from arrietty.training import acemusic_flash_dit as dit

    config = tiny_dit
    trainer = config.trainer
    trainer.device = "cpu"
    trainer.precision = "fp32"
    trainer.epochs = 2
    trainer.save_every = 1
    trainer.scheduler_type = "linear"
    trainer.warmup_steps = 100
    trainer.learning_rate = 0.01
    config.acemusic_flash.dit_dir = None
    events = []
    options = dict(log_event=lambda *a: events.append(a[1]), update_metrics=lambda *a: None)
    with pytest.raises(ConfigError, match="spec_encoder_path"):
        dit.train_acemusic_flash_dit(config, run_dir=tmp_path, **options)
    paths = resolved_acemusic_flash_assets(config)
    paths["spec encoder"].write_bytes(b"fixture")
    sample = tmp_path / "sample.safetensors"
    st.save_file(dict(latents=torch.rand(4, 128), music_tokens=torch.arange(4),
                      prompt_h=torch.zeros(1, 2, 16), lyric_h=torch.zeros(1, 1, 16)), sample)
    monkeypatch.setattr(dit, "prepare_dit_cache", lambda *args: [sample])
    monkeypatch.setattr(dit._qwen(), "is_fast_path_available", False, raising=False)
    dit.train_acemusic_flash_dit(config, run_dir=tmp_path, **options)
    assert "slow_gdn" in events
    checkpoint = tmp_path / "checkpoints" / "step-000001"

    def updated(folder):
        weights = st.load_file(folder / "adapter_model.safetensors")
        return any(v.any() for k, v in weights.items() if k.endswith(".lora_B"))

    assert not updated(checkpoint)
    assert updated(tmp_path / "final_adapter")
    trainer.resume_from = checkpoint
    dit.train_acemusic_flash_dit(config, run_dir=tmp_path / "resumed", **options)
    resumed = st.load_file(tmp_path / "resumed" / "final_adapter" / "adapter_model.safetensors")
    for k, v in st.load_file(tmp_path / "final_adapter" / "adapter_model.safetensors").items():
        assert torch.equal(v, resumed[k])


def test_dit_cache_reuses_incompatible_decoder_fallback(tiny_dit, small_encoder, tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    import torch

    from arrietty.training import acemusic_flash_dit as dit
    from arrietty.training.acemusic_flash import AceMusicFlashRow

    row = AceMusicFlashRow("pop", "", tmp_path / "song.wav", tmp_path / "tokens.npy")
    sf.write(row.audio_path, np.linspace(-0.2, 0.2, 1920 * 4), 48000)
    np.save(row.music_tokens_path, np.arange(4))
    decoder = SimpleNamespace(AceMusicFlashAudioDecoder=lambda *a: SimpleNamespace(model=torch.nn.Identity()))
    monkeypatch.setitem(sys.modules, "acemusic.backend.pytorch.audio_decoder", decoder)
    monkeypatch.setattr(dit, "load_ace_spec_encoder_v2", lambda *a, **kw: small_encoder)
    monkeypatch.setattr(dit, "_load_text", lambda *a: lambda *b: [torch.zeros(1, 1, 16, dtype=torch.bfloat16) for _ in range(2)])

    def prepare():
        return dit.prepare_dit_cache(tiny_dit, [row], tmp_path, torch.device("cpu"), torch.float32, lambda *a: None)[0]

    with pytest.warns(RuntimeWarning, match="Disabling closed-loop"):
        fallback = prepare()

    def assert_hit(expected):
        with monkeypatch.context() as patch:
            patch.setattr(dit, "load_ace_spec_encoder_v2", lambda *a, **kw: pytest.fail("encoder reloaded"))
            patch.setattr(dit, "encode_audio_to_acemusic_latents", lambda *a, **kw: pytest.fail("audio re-encoded"))
            assert prepare() == expected

    assert_hit(fallback)

    def unavailable(*args):
        raise OSError("decoder unavailable")

    decoder.AceMusicFlashAudioDecoder = unavailable
    unavailable_path = prepare()
    assert_hit(unavailable_path)

    class ValidDecoder(torch.nn.Module):
        def forward(self, z):
            spectrum = z.new_zeros(len(z), 2, z.shape[-1] * 4, 2048)
            return spectrum, spectrum

    decoder.AceMusicFlashAudioDecoder = lambda *a: SimpleNamespace(model=ValidDecoder())
    refined = prepare()
    assert refined not in (fallback, unavailable_path)
    tiny_dit.acemusic_flash.use_closed_loop_encoder = False
    assert prepare() not in (fallback, unavailable_path, refined)


def test_dit_cache_separates_actual_decoder_modes(tiny_dit, tmp_path, monkeypatch):
    import numpy as np
    import torch

    from arrietty.training import acemusic_flash_dit as dit
    from arrietty.training.acemusic_flash import AceMusicFlashRow

    row = AceMusicFlashRow("pop", "", tmp_path / "song", tmp_path / "tokens.npy")
    row.audio_path.touch()
    np.save(row.music_tokens_path, np.arange(4))
    used = False
    decoder = SimpleNamespace(AceMusicFlashAudioDecoder=lambda *a: SimpleNamespace(model=object()))
    monkeypatch.setitem(sys.modules, "acemusic.backend.pytorch.audio_decoder", decoder)
    monkeypatch.setattr(dit, "load_ace_spec_encoder_v2", lambda *a, **kw: object())
    monkeypatch.setattr(dit, "encode_audio_to_acemusic_latents", lambda *a, **kw: (torch.ones(4, 128), used))
    monkeypatch.setattr(dit, "_load_text", lambda *a: lambda *b: [torch.zeros(1, 1, 16, dtype=torch.bfloat16) for _ in range(2)])

    def prepare():
        return dit.prepare_dit_cache(tiny_dit, [row], tmp_path, torch.device("cpu"), torch.float32, lambda *a: None)[0]

    fallback = prepare()
    used = True
    refined = prepare()
    assert fallback != refined and fallback.is_file() and refined.is_file()
    assert dit.CACHE_SCHEMA == "v3"
    monkeypatch.setattr(dit, "CACHE_SCHEMA", "future")
    assert prepare() != refined


def test_trainer_rng_roundtrip_on_selected_device():
    from arrietty.training import acemusic_flash as flash

    restored = []
    device = SimpleNamespace(type="cuda", index=1)
    api = SimpleNamespace(
        get_rng_state=lambda: "cpu-state",
        set_rng_state=restored.append,
        cuda=SimpleNamespace(
            get_rng_state=lambda dev: f"cuda-state-{dev.index}",
            set_rng_state=lambda state, dev: restored.append((state, dev.index)),
        ),
    )
    component = SimpleNamespace(state_dict=dict)
    state = flash._trainer_state_payload(api, component, component, epoch=1, step=2, device=device)
    flash._restore_rng(api, state, device)
    assert restored == ["cpu-state", ("cuda-state-1", 1)]
    restored.clear()
    flash._restore_rng(api, state, SimpleNamespace(type="cpu"))
    assert restored == ["cpu-state"]


def test_joint_resume_preserves_lm_provenance_after_lm_interruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty.training import acemusic_flash as flash
    from arrietty.training import acemusic_flash_dit as dit

    config = _config(tmp_path)
    config.acemusic_flash.training_target = "both"
    config.acemusic_flash.lm_use_loop = False
    root = _write_assets(config)
    (root / "lm" / "model.safetensors").write_bytes(b"lm")
    (config.trainer.checkpoints_dir / "ace_spec_encoder_v2.safetensors").write_bytes(b"enc")

    def write_adapter(directory: Path, target: str, step: int) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "adapter_model.safetensors").write_bytes(b"ok")
        (directory / "metadata.json").write_text(
            json.dumps({"backend": "acemusic_flash", "target": target, "model_variant": "acemusic_flash_bf16", "step": step}),
            encoding="utf-8",
        )

    bundle_v1 = tmp_path / "run_v1" / "final_adapter"
    write_adapter(bundle_v1 / "dit_adapter", "dit", 2)
    write_adapter(bundle_v1 / "lm_adapter", "lm", 2)
    (bundle_v1 / "metadata.json").write_text(
        json.dumps({
            "backend": "acemusic_flash", "target": "both", "model_variant": "acemusic_flash_bf16",
            "dit_adapter": "dit_adapter", "lm_adapter": "lm_adapter", "phases_done": ["dit", "lm"],
        }),
        encoding="utf-8",
    )

    lm_resumes: list[Path | None] = []
    dit_calls = 0
    fail_lm_once = True

    def fake_dit(cfg, *, run_dir, log_event, update_metrics, adapter_dir):
        nonlocal dit_calls
        dit_calls += 1
        assert cfg.trainer.resume_from == bundle_v1 / "dit_adapter"
        write_adapter(adapter_dir, "dit", 4)

    def fake_lm(cfg, *, run_dir, log_event, update_metrics, adapter_dir):
        nonlocal fail_lm_once
        lm_resumes.append(cfg.trainer.resume_from)
        if fail_lm_once:
            fail_lm_once = False
            raise RuntimeError("simulated LM interruption")
        write_adapter(adapter_dir, "lm", 4)

    monkeypatch.setattr(dit, "train_acemusic_flash_dit", fake_dit)
    monkeypatch.setattr(flash, "_train_lm", fake_lm)

    # First attempt: extending bundle_v1 fails during LM phase
    config.trainer.resume_from = bundle_v1
    run_v2 = tmp_path / "run_v2"
    with pytest.raises(RuntimeError, match="simulated LM interruption"):
        flash.train_acemusic_flash(config, run_dir=run_v2, log_event=lambda *a: None, update_metrics=lambda *a: None)
    mid_meta = json.loads((run_v2 / "final_adapter" / "metadata.json").read_text(encoding="utf-8"))
    assert mid_meta["phases_done"] == ["dit"]
    assert Path(mid_meta["lm_resume_from"]) == (bundle_v1 / "lm_adapter").resolve()
    assert dit_calls == 1

    # Second attempt: resuming interrupted run_v2 reuses DiT and resumes LM from bundle_v1/lm_adapter
    config.trainer.resume_from = run_v2 / "final_adapter"
    run_v3 = tmp_path / "run_v3"
    flash.train_acemusic_flash(config, run_dir=run_v3, log_event=lambda *a: None, update_metrics=lambda *a: None)
    assert dit_calls == 1
    assert lm_resumes == [bundle_v1 / "lm_adapter", (bundle_v1 / "lm_adapter").resolve()]
    final_meta = json.loads((run_v3 / "final_adapter" / "metadata.json").read_text(encoding="utf-8"))
    assert final_meta["phases_done"] == ["dit", "lm"]
    assert "lm_resume_from" not in final_meta


def test_merge_adapter_is_atomic_on_late_overflow(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from arrietty.training import acemusic_flash as flash

    source = tmp_path / "source_lm"
    source.mkdir()
    save_file(
        {
            "model.layers.0.q_proj.weight": torch.zeros((2, 2), dtype=torch.float16),
            "model.layers.1.q_proj.weight": torch.full((2, 2), 60000.0, dtype=torch.float16),
        },
        str(source / "model.safetensors"),
    )
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    save_file(
        {
            "model.layers.0.q_proj.lora_A": torch.ones((1, 2), dtype=torch.float32),
            "model.layers.0.q_proj.lora_B": torch.ones((2, 1), dtype=torch.float32),
            "model.layers.1.q_proj.lora_A": torch.full((1, 2), 1000.0, dtype=torch.float32),
            "model.layers.1.q_proj.lora_B": torch.full((2, 1), 1000.0, dtype=torch.float32),
        },
        str(adapter / "adapter_model.safetensors"),
    )
    meta = {"rank": 1, "alpha": 1.0, "bias": "none"}
    dest = tmp_path / "merged_out"
    with pytest.raises(ConfigError, match="Non-finite merged LM tensor"):
        flash.merge_acemusic_flash_adapter(source, adapter, dest, meta)
    assert not dest.exists()
    assert not list(tmp_path.glob(".merged_out.partial-*"))


def test_load_adapter_parameters_rejects_broadcast_shape_and_missing_bias(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from arrietty.training import acemusic_flash as flash
    from arrietty.training.lora_utils import LoRALinear, apply_lora_adapters

    def make_model(bias_mode: str = "none"):
        class TinyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(4, 3, bias=True)

        model = TinyModule()
        apply_lora_adapters(model, target_modules=["q_proj"], rank=2, alpha=4, dropout=0.0, bias_mode=bias_mode)
        return model

    # 1. Broadcastable rank-1 tensors into rank-2 module must fail without mutating model
    model = make_model("none")
    orig_a = model.q_proj.lora_A.detach().clone()
    bad_shape = tmp_path / "bad_shape"
    bad_shape.mkdir()
    save_file(
        {
            "q_proj.lora_A": torch.ones((1, 4), dtype=torch.float32),
            "q_proj.lora_B": torch.ones((3, 1), dtype=torch.float32),
        },
        str(bad_shape / "adapter_model.safetensors"),
    )
    (bad_shape / "metadata.json").write_text(json.dumps({"backend": "acemusic_flash", "target": "lm"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="shape mismatch"):
        flash._load_adapter_parameters(torch, __import__("safetensors.torch", fromlist=["load_file"]), model, bad_shape, lora_linear_type=LoRALinear)
    torch.testing.assert_close(model.q_proj.lora_A, orig_a)

    # 2. Missing trained bias when bias_mode='lora_only' must fail
    model_bias = make_model("lora_only")
    no_bias = tmp_path / "no_bias"
    no_bias.mkdir()
    save_file(
        {
            "q_proj.lora_A": torch.ones((2, 4), dtype=torch.float32),
            "q_proj.lora_B": torch.ones((3, 2), dtype=torch.float32),
        },
        str(no_bias / "adapter_model.safetensors"),
    )
    (no_bias / "metadata.json").write_text(json.dumps({"backend": "acemusic_flash", "target": "lm"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="missing trained bias"):
        flash._load_adapter_parameters(torch, __import__("safetensors.torch", fromlist=["load_file"]), model_bias, no_bias, lora_linear_type=LoRALinear)


def test_duration_clipping_propagates_truncation_and_suppresses_im_end(tmp_path: Path) -> None:
    import numpy as np

    from arrietty.acemusic_flash_tokenizer import resolve_row_music_tokens
    from arrietty.training import acemusic_flash as flash

    npy_path = tmp_path / "two_sec.npy"
    np.save(npy_path, (np.arange(50, dtype=np.int32) % 8))
    ids, clipped = resolve_row_music_tokens(
        music_tokens_path=npy_path, audio_path=None, max_seconds=1.0, return_truncated=True
    )
    assert len(ids) == 25 and clipped is True

    # Also verify audio-tokenizer return_truncated propagation
    class FakeAudioTok:
        def tokenize_file(self, audio_path, *, max_seconds=None, return_truncated=False):
            out = np.arange(25, dtype=np.int32) % 8
            return (out, True) if return_truncated else out

    ids2, clipped2 = resolve_row_music_tokens(
        music_tokens_path=None, audio_path=tmp_path / "song.wav", tokenizer=FakeAudioTok(), max_seconds=1.0, return_truncated=True
    )
    assert len(ids2) == 25 and clipped2 is True

    tokenizer = _TinyTokenizer()
    row = flash.AceMusicFlashRow("pop", "[Instrumental]", None, npy_path)
    events = []
    example, = flash._encode_rows(
        tokenizer, [row], [ids], max_seq_length=512, log_event=lambda *a: events.append(a), source_truncated=[clipped]
    )
    end_id = tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"][0]
    assert example.ids[-1] != end_id
    assert any(ev[1] == "lm_truncation" for ev in events)


def test_t4_sm75_precision_fallback_and_encoder_default_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from arrietty import acemusic_flash_encoder as enc
    from arrietty.training import acemusic_flash as flash

    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")

    # Simulate Tesla T4 (sm_75) where PyTorch supports BF16 via software emulation (is_bf16_supported() == True).
    fake_t4 = SimpleNamespace(
        float16=torch.float16,
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            get_device_capability=lambda *_a: (7, 5),
        ),
    )
    assert flash._cuda_supports_native_bf16(fake_t4, cuda_dev) is False
    assert flash._cuda_supports_bf16(fake_t4, cuda_dev) is True
    assert flash._dtype(fake_t4, "bf16", device=cuda_dev) is torch.bfloat16
    assert flash._dtype(fake_t4, "fp16", device=cuda_dev) is torch.float16
    assert flash._dtype(fake_t4, "fp32", device=cuda_dev) is torch.float32
    assert flash._dtype(fake_t4, "bf16", device=cpu_dev) is torch.bfloat16

    # Simulate legacy CUDA without BF16 support (is_bf16_supported() == False): falls back to FP16.
    fake_legacy = SimpleNamespace(
        float16=torch.float16,
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: False,
            get_device_capability=lambda *_a: (7, 5),
        ),
    )
    assert flash._cuda_supports_bf16(fake_legacy, cuda_dev) is False
    assert flash._dtype(fake_legacy, "bf16", device=cuda_dev) is torch.float16

    fake_a100 = SimpleNamespace(
        float16=torch.float16,
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            get_device_capability=lambda *_a: (8, 0),
        ),
    )
    assert flash._cuda_supports_native_bf16(fake_a100, cuda_dev) is True
    assert flash._dtype(fake_a100, "bf16", device=cuda_dev) is torch.bfloat16

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (7, 5))
    assert enc._default_encoder_dtype(cuda_dev) is torch.float16
    assert enc._default_encoder_dtype(cpu_dev) is torch.float32

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (8, 9))
    assert enc._default_encoder_dtype(cuda_dev) is torch.bfloat16


@pytest.mark.parametrize("variant,lm_backend,expect_fp16,expect_sdpa", [
    ("acemusic_flash_bf16", "transformers", True, False),
    ("acemusic_flash_bf16", "nanovllm", True, True),
    ("acemusic_flash_int4", "nanovllm", False, True),
    ("acemusic_flash_int8", "nanovllm", False, True),
])
def test_t4_sm75_generation_passes_fp16_and_sdpa_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    lm_backend: str,
    expect_fp16: bool,
    expect_sdpa: bool,
) -> None:
    import os

    import numpy as np
    import torch

    from arrietty.training import acemusic_flash as flash

    config = _config(tmp_path, run_mode="generate", variant=variant)
    config.trainer.device = "cuda"
    config.acemusic_flash.lm_backend = lm_backend
    _write_assets(config)
    config.eval.audio_output = tmp_path / "audio-out"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (7, 5))
    monkeypatch.delenv("ACEMUSIC_NANOVLLM_DECODE_ATTN", raising=False)

    seen: dict[str, object] = {}

    class Session:
        def __init__(self, session_root, options):
            self.directory = Path(session_root) / "session"
            self.directory.mkdir(parents=True)
            self.options = options
            self.events = []
            self.status = "created"
            self.pcm = self.directory / "audio.f32"
            np.ones((4800, 2), dtype="<f4").tofile(self.pcm)

    class Pipeline:
        def __init__(self, commands, logs, *, staged, quiet):
            seen["commands"] = commands
            seen["env_in_init"] = os.environ.get("ACEMUSIC_NANOVLLM_DECODE_ATTN")

        def run(self, session):
            seen["env_in_run"] = os.environ.get("ACEMUSIC_NANOVLLM_DECODE_ATTN")
            session.status = "complete"

        def close(self):
            pass

    def write_wav(audio, output):
        import wave
        with wave.open(str(output), "wb") as handle:
            handle.setparams((2, 2, 48000, len(audio), "NONE", "not compressed"))
            handle.writeframes((audio * 1000).astype("<i2").tobytes())

    monkeypatch.setattr(
        "arrietty.training.acemusic_flash._require_acemusic_runtime",
        lambda: (
            lambda path: np.memmap(path, dtype="<f4", mode="r", shape=(4800, 2)),
            write_wav,
            lambda args: {"lm": ["python", "-m", "worker"], "audio": ["audio"]},
            lambda values: {**values, "seed": 7},
            Pipeline,
            Session,
        ),
    )
    monkeypatch.setattr(
        "arrietty.audio_quality.inspect_audio",
        lambda path, **kwargs: {"sample_rate": 48000, "channels": 2, "duration_seconds": 0.1, "ok": True, "issues": []},
    )
    flash.generate_acemusic_flash(config, run_dir=tmp_path / "run", log_event=lambda *a: None, update_metrics=lambda *a: None)

    if expect_fp16:
        assert seen["commands"]["lm"][-2:] == ["--dtype", "float16"]
    else:
        assert "--dtype" not in seen["commands"]["lm"]
    if expect_sdpa:
        assert seen["env_in_run"] == "sdpa"
    else:
        assert seen["env_in_run"] is None
    assert "ACEMUSIC_NANOVLLM_DECODE_ATTN" not in os.environ


def test_fp16_grad_scaler_helper_and_trainer_state(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from arrietty.training import acemusic_flash as flash

    cpu_scaler = flash._grad_scaler(torch, torch.device("cpu"), torch.float16)
    assert flash._scaler_enabled(cpu_scaler) is False
    bf16_scaler = flash._grad_scaler(torch, torch.device("cuda"), torch.bfloat16)
    assert flash._scaler_enabled(bf16_scaler) is False

    class FakeScaler:
        def __init__(self, enabled=True):
            self._enabled = enabled

        def is_enabled(self):
            return self._enabled

        def state_dict(self):
            return {"scale": 1024.0}

    param = torch.nn.Parameter(torch.ones(2, 2))
    opt = torch.optim.SGD([param], lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _step: 1.0)
    payload_on = flash._trainer_state_payload(
        torch, opt, sched, epoch=1, step=2, device=torch.device("cpu"), scaler=FakeScaler(True)
    )
    assert payload_on["scaler"] == {"scale": 1024.0}
    payload_off = flash._trainer_state_payload(
        torch, opt, sched, epoch=1, step=2, device=torch.device("cpu"), scaler=FakeScaler(False)
    )
    assert "scaler" not in payload_off


def test_dit_text_encoder_uses_fp32_compute_when_fp16_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("transformers")
    import torch

    from arrietty.training import acemusic_flash_dit as dit_mod

    seen_dtypes: list[torch.dtype] = []

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, *_a, **_kw):
            return cls()

        def __call__(self, *_a, **_kw):
            return SimpleNamespace(input_ids=torch.tensor([[0, 1]], dtype=torch.long))

    class FakeTower(torch.nn.Module):
        def positions(self, length, dtype):
            seen_dtypes.append(dtype)
            return torch.zeros((1, length, 4), dtype=dtype)

        def forward(self, x, pos):
            seen_dtypes.append(x.dtype)
            return x + pos

    monkeypatch.setattr("transformers.AutoTokenizer", FakeTokenizer)
    monkeypatch.setattr(dit_mod, "_spec", lambda _d: {"text_tower": {"hidden_size": 4}})
    monkeypatch.setattr(
        dit_mod,
        "map_tensors",
        lambda *_a, **_kw: {
            "prompt_encoder.embed_tokens.weight": torch.ones((4, 4), dtype=torch.bfloat16),
            "lyrics_encoder.embed_tokens.weight": torch.ones((4, 4), dtype=torch.bfloat16),
        },
    )
    monkeypatch.setattr(dit_mod, "_tower", lambda _t, _n, _s, _d, dt: (seen_dtypes.append(dt) or FakeTower()))

    encode = dit_mod._load_text(tmp_path, torch.device("cpu"), torch.float16)
    prompt, lyric = encode("warm indie pop", "[Instrumental]", 4.0)
    assert seen_dtypes == [torch.float32] * 6
    assert prompt.dtype == torch.float16
    assert lyric.dtype == torch.float16


def test_fp16_grad_scaler_init_scale_and_fp32_master_params() -> None:
    import torch
    from torch import nn

    from arrietty.training import acemusic_flash as flash
    from arrietty.training.lora_utils import LoRALinear, apply_lora_adapters, iter_trainable_parameters

    captured: dict[str, object] = {}

    class FakeGradScaler:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            self._enabled = bool(kwargs.get("enabled", True))

        def is_enabled(self):
            return self._enabled

    fake_torch = SimpleNamespace(
        float16=torch.float16,
        float32=torch.float32,
        amp=SimpleNamespace(GradScaler=FakeGradScaler),
    )
    scaler = flash._grad_scaler(fake_torch, torch.device("cuda"), torch.float16)
    assert flash._scaler_enabled(scaler) is True
    assert float(captured["kwargs"]["init_scale"]) <= 256.0
    assert int(captured["kwargs"]["growth_interval"]) == 200

    # LoRALinear keeps FP32 master params on an FP16 base; _ensure_fp32_master_params_for_fp16
    # also rescues LoRA weights if someone cast the module to FP16 after injection.
    model = nn.Sequential(nn.Linear(4, 4, bias=False).to(torch.float16))
    apply_lora_adapters(model, target_modules=["0"], rank=2, alpha=4, dropout=0.0, bias_mode="none")
    lora_mod = model[0]
    assert isinstance(lora_mod, LoRALinear)
    assert lora_mod.lora_A.dtype == torch.float32 and lora_mod.lora_B.dtype == torch.float32
    lora_mod.lora_A.data = lora_mod.lora_A.data.to(torch.float16)
    lora_mod.lora_B.data = lora_mod.lora_B.data.to(torch.float16)
    params = list(iter_trainable_parameters(model))
    flash._ensure_fp32_master_params_for_fp16(torch, model, params, lora_linear_type=LoRALinear)
    assert all(p.dtype == torch.float32 for p in params)

    # Non-LoRA FP16 trainable params (e.g. trainable bias on an FP16 Linear) must fail loudly.
    biased = nn.Sequential(nn.Linear(4, 4, bias=True).to(torch.float16))
    apply_lora_adapters(biased, target_modules=["0"], rank=2, alpha=4, dropout=0.0, bias_mode="all")
    with pytest.raises(ConfigError, match="FP32 trainable parameters"):
        flash._ensure_fp32_master_params_for_fp16(
            torch, biased, list(iter_trainable_parameters(biased)), lora_linear_type=LoRALinear
        )


def test_t4_sm75_generation_quantization_config_device_and_env_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    import numpy as np
    import torch

    from arrietty.training import acemusic_flash as flash

    config = _config(tmp_path, run_mode="generate", variant="acemusic_flash_bf16")
    config.trainer.device = "cuda:1"
    config.acemusic_flash.lm_backend = "nanovllm"
    _write_assets(config)
    # Mark checkpoint as packed-quantized via config.json quantization_config even under bf16 variant.
    lm_cfg = config.acemusic_flash.lm_dir / "config.json"
    lm_cfg.write_text(json.dumps({"model_type": "qwen3", "quantization_config": {"format": "pack-quantized"}}), encoding="utf-8")
    config.eval.audio_output = tmp_path / "audio-out"

    seen_cap_devices: list[object] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda dev=None: (seen_cap_devices.append(dev) or (7, 5)),
    )
    monkeypatch.delenv("ACEMUSIC_NANOVLLM_DECODE_ATTN", raising=False)

    seen: dict[str, object] = {}

    class Session:
        def __init__(self, session_root, options):
            self.directory = Path(session_root) / "session"
            self.directory.mkdir(parents=True)
            self.options = options
            self.events = []
            self.status = "created"
            self.pcm = self.directory / "audio.f32"
            np.ones((4800, 2), dtype="<f4").tofile(self.pcm)

    class FailingInitPipeline:
        def __init__(self, commands, logs, *, staged, quiet):
            seen["commands"] = commands
            seen["env_in_init"] = os.environ.get("ACEMUSIC_NANOVLLM_DECODE_ATTN")
            raise RuntimeError("boom in Pipeline.__init__")

    monkeypatch.setattr(
        "arrietty.training.acemusic_flash._require_acemusic_runtime",
        lambda: (
            lambda path: np.memmap(path, dtype="<f4", mode="r", shape=(4800, 2)),
            lambda audio, out: None,
            lambda args: {"lm": ["python", "-m", "worker"], "audio": ["audio"]},
            lambda values: {**values, "seed": 7},
            FailingInitPipeline,
            Session,
        ),
    )

    with pytest.raises(RuntimeError, match="boom in Pipeline.__init__"):
        flash.generate_acemusic_flash(
            config, run_dir=tmp_path / "run", log_event=lambda *a: None, update_metrics=lambda *a: None
        )

    assert seen_cap_devices == [torch.device("cuda:1")]
    assert "--dtype" not in seen["commands"]["lm"]
    assert seen["env_in_init"] == "sdpa"
    assert "ACEMUSIC_NANOVLLM_DECODE_ATTN" not in os.environ


@pytest.mark.parametrize("overflow_pattern,expect_error", [
    ([True, False], False),
    ([True, True], True),
])
def test_dit_fp16_scaler_skipped_steps_and_zero_updates_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overflow_pattern: list[bool],
    expect_error: bool,
) -> None:
    import safetensors.torch as st
    import torch
    from torch import nn

    from arrietty.training import acemusic_flash as flash
    from arrietty.training import acemusic_flash_dit as dit_mod

    config = _config(tmp_path, run_mode="train", variant="acemusic_flash_int4")
    config.trainer.device = "cpu"
    config.trainer.precision = "fp32"
    config.trainer.epochs = 1
    config.trainer.batch_size = 1
    config.trainer.gradient_accumulation = 1
    config.trainer.log_every = 1
    config.trainer.save_every = 0
    config.trainer.warmup_steps = 0
    config.trainer.learning_rate = 1e-2
    config.lora.target_modules = ["q_proj"]
    config.lora.rank = 2
    config.lora.alpha = 4
    config.lora.dropout = 0.0
    config.lora.bias = "none"

    cache_files = []
    for idx in range(len(overflow_pattern)):
        p = tmp_path / f"sample_{idx}.safetensors"
        st.save_file({"latents": torch.zeros((4, 4))}, str(p))
        cache_files.append(p)

    class TinyDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4, bias=False)
            self.transformer = SimpleNamespace(gradient_checkpointing=False)

        def forward(self, x):
            return self.q_proj(x)

    class ScriptedScaler:
        def __init__(self, pattern):
            self._pattern = list(pattern)
            self._scale = 256.0
            self._last_overflow = False

        def is_enabled(self):
            return True

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            pass

        def get_scale(self):
            return self._scale

        def step(self, optimizer):
            overflow = self._pattern.pop(0) if self._pattern else False
            self._last_overflow = overflow
            if not overflow:
                optimizer.step()

        def update(self):
            if self._last_overflow:
                self._scale *= 0.5

        def state_dict(self):
            return {"scale": self._scale}

    events: list[tuple[object, ...]] = []
    metrics_calls: list[tuple[object, ...]] = []

    monkeypatch.setattr(flash, "read_acemusic_flash_rows", lambda _c: [])
    monkeypatch.setattr(dit_mod, "ensure_training_audio_assets", lambda _c, _r: {"DiT": tmp_path})
    monkeypatch.setattr(dit_mod, "_qwen", lambda: SimpleNamespace(is_fast_path_available=lambda: True))
    monkeypatch.setattr(dit_mod, "prepare_dit_cache", lambda *_a, **_kw: cache_files)
    monkeypatch.setattr(dit_mod, "load_dit", lambda *_a, **_kw: (TinyDiT(), torch.zeros((4, 4))))
    monkeypatch.setattr(flash, "_grad_scaler", lambda *_a, **_kw: ScriptedScaler(overflow_pattern))
    monkeypatch.setattr(
        dit_mod,
        "flow_loss",
        lambda model, _sil, _sample, _sec: (model(torch.ones((1, 4))) - 1.0).pow(2).mean(),
    )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    if expect_error:
        with pytest.raises(ConfigError, match="zero optimizer updates"):
            dit_mod.train_acemusic_flash_dit(
                config,
                run_dir=run_dir,
                log_event=lambda *a: events.append(a),
                update_metrics=lambda *a: metrics_calls.append(a),
            )
        assert sum(1 for ev in events if ev[1] == "grad_overflow") == 2
        assert not any(ev[1] == "train_step" for ev in events)
    else:
        dit_mod.train_acemusic_flash_dit(
            config,
            run_dir=run_dir,
            log_event=lambda *a: events.append(a),
            update_metrics=lambda *a: metrics_calls.append(a),
        )
        assert sum(1 for ev in events if ev[1] == "grad_overflow") == 1
        assert [ev[3]["step"] for ev in events if ev[1] == "train_step"] == [1]
        meta = json.loads((run_dir / "final_adapter" / "metadata.json").read_text(encoding="utf-8"))
        assert meta["step"] == 1


def test_dit_fp16_int8_upgrades_to_bf16_and_clamps_warmup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext

    import safetensors.torch as st
    import torch
    from torch import nn

    from arrietty.config_run import RunConfig
    from arrietty.training import acemusic_flash as flash
    from arrietty.training import acemusic_flash_dit as dit_mod
    from arrietty.training import frozen_quantization

    config = RunConfig(project_name="dit-bf16-int8", output_dir=tmp_path)
    config.trainer.backend = "acemusic_flash"
    config.trainer.device = "cpu"
    config.trainer.precision = "fp16"
    config.trainer.quantization_mode = "int8"
    config.trainer.epochs = 1
    config.trainer.batch_size = 1
    config.trainer.gradient_accumulation = 1
    config.trainer.log_every = 1
    config.trainer.save_every = 0
    config.trainer.warmup_steps = 100
    config.trainer.learning_rate = 1e-2
    config.acemusic_flash.training_target = "dit"
    config.lora.target_modules = ["q_proj"]
    config.lora.rank = 2
    config.lora.alpha = 4
    config.lora.dropout = 0.0
    config.lora.bias = "none"

    sample_path = tmp_path / "sample_0.safetensors"
    st.save_file({"latents": torch.zeros((4, 4))}, str(sample_path))

    class TinyDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4, bias=False)
            self.transformer = SimpleNamespace(gradient_checkpointing=False)

        def forward(self, x):
            return self.q_proj(x)

    captured_dtypes: list[torch.dtype] = []
    applied_lrs: list[float] = []
    events: list[tuple[object, ...]] = []
    metrics_calls: list[tuple[object, ...]] = []

    make_optimizer = flash._optimizer

    def _track_optimizer(torch_mod, child_cfg, params):
        opt = make_optimizer(torch_mod, child_cfg, params)
        opt.register_step_pre_hook(lambda o, *_args: applied_lrs.append(float(o.param_groups[0]["lr"])))
        return opt

    monkeypatch.setattr(flash, "_optimizer", _track_optimizer)

    import arrietty.transformers_compat  # noqa: F401  # import before patching torch.device for PEP 604 annotations

    fake_cuda = SimpleNamespace(type="cuda")
    real_device = torch.device
    monkeypatch.setattr(dit_mod.torch, "device", lambda arg: fake_cuda if arg == "cuda" else real_device(arg))
    config.trainer.device = "cuda"

    monkeypatch.setattr(flash, "_cuda_supports_bf16", lambda *_a, **_kw: True)
    monkeypatch.setattr(flash, "read_acemusic_flash_rows", lambda _c: [])
    monkeypatch.setattr(dit_mod, "ensure_training_audio_assets", lambda _c, _r: {"DiT": tmp_path})
    monkeypatch.setattr(dit_mod, "_qwen", lambda: SimpleNamespace(is_fast_path_available=lambda: True))
    monkeypatch.setattr(
        dit_mod,
        "prepare_dit_cache",
        lambda _cfg, _rows, _run, _dev, dt, _log: (captured_dtypes.append(dt) or [sample_path]),
    )
    monkeypatch.setattr(
        dit_mod,
        "load_dit",
        lambda _dir, _dev, dt: (captured_dtypes.append(dt), (TinyDiT(), torch.zeros((4, 4))))[1],
    )
    monkeypatch.setattr(frozen_quantization, "quantize_frozen_linears_with_policy", lambda *_a, **_kw: 1)
    monkeypatch.setattr(dit_mod.peft, "place_model", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(
        dit_mod,
        "flow_loss",
        lambda model, _sil, _sample, _sec: (model(torch.ones((1, 4))) - 1.0).pow(2).mean(),
    )

    orig_to = torch.Tensor.to

    def _cpu_to(self, *args, **kwargs):
        if args and args[0] is fake_cuda:
            args = (real_device("cpu"), *args[1:])
        if kwargs.get("device") is fake_cuda:
            kwargs = {**kwargs, "device": real_device("cpu")}
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _cpu_to)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *_a, **_kw: torch.zeros(1, dtype=torch.uint8))

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    dit_mod.train_acemusic_flash_dit(
        config,
        run_dir=run_dir,
        log_event=lambda *a: events.append(a),
        update_metrics=lambda *a: metrics_calls.append(a),
    )

    assert captured_dtypes == [torch.bfloat16, torch.bfloat16]
    assert any(ev[1] == "precision_upgrade" for ev in events)
    assert applied_lrs == [pytest.approx(1e-2)]
    step_events = [ev[3] for ev in events if ev[1] == "train_step"]
    assert len(step_events) == 1
    assert (run_dir / "final_adapter" / "metadata.json").is_file()
    adapter_weights = st.load_file(run_dir / "final_adapter" / "adapter_model.safetensors")
    assert any(torch.count_nonzero(tensor).item() > 0 for key, tensor in adapter_weights.items() if key.endswith("lora_B"))
