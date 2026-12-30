"""Every backend's starter template must compile to a valid training RunConfig.

For each registered backend we build the default template graph, compile
it, and assert the resulting RunConfig is a training run wired to that backend.
"""
from __future__ import annotations

from pathlib import Path

import pytest


def _backend_names() -> list[str]:
    from arrietty.model_backends.registry import iter_backend_modules

    return [str(module.BACKEND) for module in iter_backend_modules()]


BACKENDS = _backend_names()
TRAINING_BACKENDS = [
    backend for backend in BACKENDS
    if bool(getattr(__import__(f"arrietty.model_backends.{backend}", fromlist=["BACKEND"]), "TRAINING_SUPPORTED", True))
]


REQUIRED_INFERENCE_INPUT_ERRORS = {
    "lada_band": r"generation requires exactly one of vocal_path and vocal_tokens_path",
    "vidmuse": r"requires vidmuse\.video_path",
    "yingmusic_singer": r"needs yingmusic_singer\.melody_path and target_text",
    "yingmusic_singer_v1": r"needs yingmusic_singer_v1\.melody_path and target_text",
}


def test_all_backends_registered() -> None:
    # Guard the backend identifiers used by distributed and saved workflows.
    assert BACKENDS and len(BACKENDS) == len(set(BACKENDS)), BACKENDS
    assert set(BACKENDS) == {
        "acemusic_flash",
        "acestep",
        "openbeats1",
        "groovamusic",
        "qwen3_tts",
        "voxcpm2",
        "audioldm",
        "audioldm2",
        "diffrhythm2",
        "diffrhythm",
        "funmusic",
        "audiox",
        "lumina_t2music",
        "musegran",
            "heartlib",
            "mulacover",
        "jasco",
        "magnet",
        "midi_llm",
        "mupt",
        "musemorphose",
        "riffusion",
        "pop2piano",
        "anticipatory",
        "dance_diffusion",
        "spectrogram_diffusion",
        "vampnet",
        "coconet",
        "seedvc",
        "textune",
        "tunesformer",
        "themetransformer",
        "melodyt5",
        "text2score",
        "sonicmaster",
        "orpheus",
        "giantmusic",
        "chatmusician",
        "llambada",
        "songcomposer",
        "songecho",
        "tangoflux",
        "mlp_singer",
        "ddsp_svc",
        "composers_assistant",
        "stylesinger",
        "anyaccomp",
        "lada_band",
        "musicon_gen",
        "yingmusic_singer",
        "yingmusic_singer_v1",
        "ddsp_timbre",
        "midi_ddsp",
        "ddsp_piano",
        "prompt_singer",
        "musecoco",
        "m2ugen",
        "rave",
        "rift_svc",
        "hq_svc",
        "samoye_svc",
        "freesvc",
        "fish_diffusion",
        "rvc",
        "nnsvs",
        "magenta_rnn",
        "magenta_rt",
            "notochord",
                "midigpt",
                "tria",
        "aria",
        "moonbeam",
        "phraseldm",
        "diffsinger",
            "folkrnn",
            "deepafx_st",
            "ultimate_drums",
        "ezaudio",
        "rule_guided_music",
            "music_transformer",
            "gansynth",
                "nsynth",
                "jukebox",
            "musika",
        "arranger",
        "musicvae",
        "ming_omni_tts",
        "tcsinger",
        "espnet_svs",
        "shao",
        "muse",
        "musecontrollite",
        "musicgen",
            "musicgen_style",
            "audiogen",
                "musicldm",
                "vidmuse",
                "notagen",
        "songgen",
        "openmusic",
        "mustango",
        "fluxmusic",
        "minimax_music3",
        "songbloom",
        "songgeneration",
        "stable_audio3",
        "stable_audio_open",
        "tango",
            "tango2",
            "versband",
                "yue",
                "yue2",
        "acestep_captioner",
        "apollo",
        "auffusion",
        "basic_pitch",
        "blap",
        "bs_roformer",
        "clamp3",
        "demucs",
        "fluidsynth",
        "futga",
        "humaneness_sv",
        "hunyuanvideo_foley",
        "jam_0_5",
        "laion_music_whisper",
        "lp_music_caps",
        "make_an_audio_2",
        "melodyflow",
        "mert_v2",
        "mmaudio",
        "mmt",
        "moss_music",
        "mt3",
        "mufun",
        "muq",
        "muscriptor",
        "music_flamingo",
        "musilingo",
        "sam_audio",
        "sheetsage2",
        "so_vits_svc",
        "songformer",
        "songprep",
        "sonicverse",
        "soulx_singer",
        "tempo_rl_music",
        "text2midi",
        "thinksound",
        "vocalrender",
        "clearervoice",
        "controlfoley",
        "flashsr",
        "foleyworld",
        "kimi_audio",
        "mimi",
        "mimo_audio",
        "moss_soundeffect_v2",
        "omniaudio_360",
        "scnet",
        "step_audio_editx",
        "vevo_1_5",
        "yourmt3_plus",
        "deformer",
        "xcodec2",
        "stable_audio_open_small",
        "audio_flamingo_3",
        "qwen3_omni_30b",
        "prismaudio",
        "audio_omni",
        "open_qwen_music",
        "musicgen_stem",
        "stage",
    }


def test_catalog_templates_have_unique_canvas_positions(project_root: Path) -> None:
    from arrietty.graph_templates import _graph_templates

    for template in _graph_templates(project_root):
        nodes = template["graph"]["nodes"]
        positions = [(node["position"]["x"], node["position"]["y"]) for node in nodes]
        assert len(positions) == len(set(positions)), template["name"]


def test_template_layout_preserves_catalog_canvas_positions(project_root: Path) -> None:
    from arrietty.graph_templates import _template_graph

    nodes = {node["id"]: node for node in _template_graph(project_root, "acestep")["nodes"]}
    assert nodes["training-monitor"]["position"] == {"x": 2620.0, "y": 260.0}
    assert nodes["training-preflight"]["position"] == {"x": 2350.0, "y": 1080.0}


@pytest.mark.parametrize("backend", TRAINING_BACKENDS)
def test_template_graph_compiles_to_run_config(project_root: Path, backend: str, bind_lada_codec) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, backend)
    if backend == "lada_band":
        bind_lada_codec(graph)
    assert isinstance(graph, dict)
    assert graph.get("nodes"), f"{backend} template produced no nodes"

    compiled = compile_graph_spec(graph, project_root=project_root)
    config = compiled.config

    assert config is not None
    assert config.trainer.backend == backend
    assert config.run_mode == "train"


def _download_default(backend):
    from arrietty.checkpoints import auto_download_supported

    if backend == "tangoflux":
        # TangoFlux supports downloads but its asset node leaves downloads off by default.
        assert auto_download_supported(backend)
        return False
    return auto_download_supported(backend)


@pytest.mark.parametrize("backend", TRAINING_BACKENDS)
def test_every_template_has_automatic_model_assets(project_root: Path, backend: str, bind_lada_codec) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph, _template_graph

    for graph, sink_id in (
        (_template_graph(project_root, backend), "trainer"),
        (_inference_template_graph(project_root, backend), "inference"),
    ):
        if backend == "lada_band":
            bind_lada_codec(graph)
        assets = next(node for node in graph["nodes"] if node["id"] == "model-assets")
        assert assets["type"] == f"assets_{backend}"
        assert assets["params"] == {
            "download_checkpoints": _download_default(backend),
            "offline_mode": False,
        }
        assert any(
            edge["source"] == "model-assets"
            and edge["source_port"] == "assets"
            and edge["target"] == sink_id
            and edge["target_port"] == "assets"
            for edge in graph["edges"]
        )
        if sink_id == "trainer":
            config = compile_graph_spec(graph, project_root=project_root).config
            assert config.trainer.auto_download_checkpoints is _download_default(backend)
            assert config.trainer.asset_offline_mode is False
            assert not hasattr(config.trainer, "auto_download_vendor")


@pytest.mark.parametrize("backend", TRAINING_BACKENDS)
def test_every_training_template_wires_sample_output(project_root: Path, backend: str) -> None:
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, backend)
    nodes = {node["id"]: node for node in graph["nodes"]}

    assert "sample-output" in nodes
    assert any(
        edge["source"] == "trainer"
        and edge["source_port"] == "samples"
        and edge["target"] == "sample-output"
        for edge in graph["edges"]
    )
    params = nodes["sample-output"].get("params", {})
    assert int(params.get("sample_every_n_epochs", 0)) > 0


@pytest.mark.parametrize("backend", TRAINING_BACKENDS)
def test_every_training_template_exposes_optimization_nodes(project_root: Path, backend: str, bind_lada_codec) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, backend)
    if backend == "lada_band":
        bind_lada_codec(graph)
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert nodes["model-optimization"]["type"] == "model_optimization"
    assert nodes["precompute-cache"]["type"] == "precompute_cache"
    assert any(edge["source"] == "model-optimization" and edge["target_port"] == "optimization"
               for edge in graph["edges"])
    assert any(edge["source"] == "precompute-cache" and edge["target_port"] == "precompute_cache"
               for edge in graph["edges"])

    config = compile_graph_spec(graph, project_root=project_root).config
    if backend in {"songbloom", "songgeneration"}:
        assert config.trainer.quantization_mode == "int8"
    if backend == "songgeneration":
        assert config.songgeneration.use_flash_attn is False
    if backend in {"songbloom", "songgeneration"}:
        assert config.trainer.precompute_vae_latents is True
        assert config.trainer.offload_after_precompute is True
        assert config.trainer.precompute_conditioning_embeddings is (backend == "songbloom")
    else:
        assert config.trainer.precompute_vae_latents is False
        assert config.trainer.precompute_conditioning_embeddings is False
    assert config.trainer.phase_offload_mode == "none"
    if backend not in {"songbloom", "songgeneration"}:
        assert config.trainer.quantization_mode == "none"


@pytest.mark.parametrize("backend", TRAINING_BACKENDS)
def test_training_template_exposes_workflow_bound_review_nodes(project_root: Path, backend: str, bind_lada_codec) -> None:
    from arrietty.config_music_captioning import MODELS as CAPTION_MODELS
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, backend)
    if backend == "lada_band":
        bind_lada_codec(graph)
    nodes = {node["id"]: node for node in graph["nodes"]}
    non_audio_review = {
        "midigpt",
        "tria",
        "folkrnn",
        "deepafx_st",
        "diffsinger",
        "rule_guided_music",
        "ultimate_drums",
        *CAPTION_MODELS,
    }

    assert nodes["checkpoint-stack"]["type"] == "checkpoint_index"
    assert nodes["adapter-quality"]["type"] == "adapter_quality_gate"
    assert nodes["inference-adapter-quality"]["type"] == "adapter_quality_gate"
    if backend not in non_audio_review:
        assert nodes["checkpoint-audio-evaluator"]["type"] == "evaluation_matrix"
    assert nodes["sample-stack"]["type"] == ("folkrnn_abc_review" if backend == "folkrnn" else "epoch_sample_stack")
    assert nodes["training-monitor"]["type"] == "training_monitor"
    assert nodes["checkpoint-stack"]["params"]["workflow_name"] == graph["name"]
    assert nodes['sample-stack']['params']['workflow_name'] == graph['name']
    assert nodes['training-monitor']['params']['workflow_name'] == graph['name']
    from arrietty.model_backends.registry import get_backend_module
    assert graph['name'] == f'{get_backend_module(backend).GRAPH_NAME} Training'
    assert any(edge["source"] == "trainer" and edge["source_port"] == "metrics"
               and edge["target"] == "training-monitor" for edge in graph["edges"])
    if backend in non_audio_review:
        assert {"checkpoint-audio-evaluator", "audio-quality"}.isdisjoint(nodes)
        assert any(edge["source"] == "sample-output" and edge["target"] == "sample-stack"
                   for edge in graph["edges"])
    else:
        assert any(edge["source"] == "checkpoint-stack"
                   and edge["target"] == "checkpoint-audio-evaluator" for edge in graph["edges"])
        assert nodes["audio-quality"]["type"] == "audio_quality_gate"
        assert any(edge["source"] == "checkpoint-audio-evaluator"
                   and edge["target"] == "audio-quality" for edge in graph["edges"])
        assert any(edge["source"] == "audio-quality"
                   and edge["target"] == "sample-stack" for edge in graph["edges"])

    from arrietty.graph_compile import compile_graph_spec
    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.eval.evaluate_saved_checkpoints is (backend not in non_audio_review)
    assert config.eval.compare_base is (backend not in non_audio_review)
    assert config.eval.compare_base_once is True
    assert config.eval.seeds_per_prompt == 1
    audio_output_without_checkpoint_review = {"tria", "diffsinger", "rule_guided_music"}
    assert config.quality.audio_fail_run is (
        backend not in non_audio_review or backend in audio_output_without_checkpoint_review
    )
    assert config.quality.adapter_fail_run is True


@pytest.mark.parametrize('review', [False, True], ids=['simple', 'review'])
@pytest.mark.parametrize("backend", BACKENDS)
def test_inference_template_compiles_for_each_backend(
    project_root: Path, tmp_path: Path, backend: str, review: bool,
) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import (
        INFERENCE_MANIFEST_BACKENDS,
        _inference_template_graph,
        _template_graph,
    )

    graph = _inference_template_graph(project_root, backend, review=review)
    if backend == "themetransformer":
        next(node for node in graph["nodes"] if node["id"] == "model")["params"]["checkpoints_dir"] = str(
            tmp_path / "checkpoints" / backend
        )
    if backend in INFERENCE_MANIFEST_BACKENDS:
        source = next(node for node in graph["nodes"] if node["id"] == "dataset-source")
        source["params"]["manifest_csv"] = "datasets/inference.csv"
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"].update(
        {
            "selected_checkpoint_path": str(project_root / "output" / "checkpoint"),
            "selected_checkpoint_step": 10,
        }
    )
    if backend == "deepafx_st":
        pair = next(node for node in graph["nodes"] if node["id"] == "audio-pair")
        pair["params"].update(source_wav_path=str(project_root / "dry.wav"),
                              reference_wav_path=str(project_root / "style.wav"))
    if backend == "versband":
        stems = next(node for node in graph["nodes"] if node["type"] == "versband_stems")
        stems["params"]["reference_audio_path"] = str(
            project_root / "vendor" / "ArriettyExamples" / "synthetic_phrase.wav"
        )

    required_input_error = REQUIRED_INFERENCE_INPUT_ERRORS.get(backend)
    if required_input_error is not None:
        with pytest.raises(ConfigError, match=required_input_error):
            compile_graph_spec(graph, project_root=project_root)
        return

    config = compile_graph_spec(graph, project_root=project_root).config
    training_config = (
        compile_graph_spec(_template_graph(project_root, backend), project_root=project_root).config
        if backend in TRAINING_BACKENDS else None
    )

    assert config.run_mode == "generate"
    assert config.trainer.backend == backend
    if backend in TRAINING_BACKENDS:
        assert config.eval.adapter_path == project_root / "output" / "checkpoint"
    else:
        assert config.eval.adapter_path is None
    if backend in TRAINING_BACKENDS:
        assert config.eval.compare_base is review
    elif not review:
        assert config.eval.compare_base is False
    assert config.trainer.auto_download_checkpoints is _download_default(backend)
    if backend == "tangoflux":
        assets = next(node for node in graph["nodes"] if node["id"] == "model-assets")
        assert assets["params"]["download_checkpoints"] is False
        assets["params"]["download_checkpoints"] = True
        assert compile_graph_spec(graph, project_root=project_root).config.trainer.auto_download_checkpoints is True
    if training_config is not None:
        assert config.lora.rank == training_config.lora.rank
        assert config.lora.alpha == training_config.lora.alpha
    if training_config is not None and backend != "minimax_music3":
        assert config.lora.target_modules == training_config.lora.target_modules
    if backend == "acestep":
        assert all(node["type"] != "acestep_dataloader" for node in graph["nodes"])


@pytest.mark.parametrize("backend", [
    "anticipatory", "coconet", "jukebox", "musemorphose", "musicon_gen", "pop2piano",
    "seedvc", "spectrogram_diffusion", "vampnet",
])
def test_manifest_inference_template_binds_dataset_source(project_root: Path, backend: str) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(project_root, backend)
    source = next(node for node in graph["nodes"] if node["id"] == "dataset-source")
    source["params"]["manifest_csv"] = "datasets/inference.csv"
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"].update(
        selected_checkpoint_path=str(project_root / "output" / "checkpoint"),
        selected_checkpoint_step=10,
    )

    assert any(
        edge["source"] == "dataset-source"
        and edge["target"] == "inference"
        and edge["target_port"] == "dataset_source"
        for edge in graph["edges"]
    )
    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.dataset.manifest_csv == project_root / "datasets" / "inference.csv"


@pytest.mark.parametrize(("backend", "later_error"), [
    ("sonicmaster", r"needs audio to work on"),
])
def test_input_conditioned_inference_reports_missing_task_control(
    project_root: Path, backend: str, later_error: str,
) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(project_root, backend)
    assert all(node["id"] != "dataset-source" for node in graph["nodes"])
    next(node for node in graph["nodes"] if node["id"] == "instruction")["params"]["source_audio"] = ""
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"].update(
        selected_checkpoint_path=str(project_root / "output" / "checkpoint"),
        selected_checkpoint_step=10,
    )

    with pytest.raises(ConfigError, match=later_error) as exc_info:
        compile_graph_spec(graph, project_root=project_root)
    assert "manifest_csv" not in str(exc_info.value)


@pytest.mark.parametrize(("backend", "node_id"), [
    ("melodyt5", "score"),
    ("sonicmaster", "instruction"),
    ("text2score", "plan"),
    ("textune", "description"),
    ("themetransformer", "theme"),
])
@pytest.mark.parametrize('review', [False, True], ids=['simple', 'review'])
def test_inference_template_compiles_after_binding_task_controls(
    tmp_path: Path, project_root: Path, backend: str, node_id: str, review: bool,
) -> None:
    import wave

    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    audio = tmp_path / "source.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(b"\0\0" * 1_600)
    midi = tmp_path / "theme.mid"
    midi.write_bytes(
        b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x00\x60"
        b"MTrk\x00\x00\x00\x04\x00\xff\x2f\x00"
    )

    graph = _inference_template_graph(project_root, backend, review=review)
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert "dataset-source" not in nodes
    nodes["checkpoint-stack"]["params"].update(
        selected_checkpoint_path=str(project_root / "output" / "checkpoint"),
        selected_checkpoint_step=10,
    )
    bindings = {
        "melodyt5": {"input_abc": "L:1/8\nM:6/8\nK:D\n|: AFD DFA :|"},
        "sonicmaster": {"source_audio": str(audio)},
        "text2score": {"plan": "Total Measures: 1\n\nMeasure: 1\n  Tempo: 120 BPM"},
        "textune": {"prompt": "A short bright folk melody"},
        "themetransformer": {"theme_midi": str(midi)},
    }
    nodes[node_id]["params"].update(bindings[backend])
    if backend == "themetransformer":
        # This case exercises the legacy MIDI-path alternative, not the
        # inline-score default, which intentionally takes precedence.
        nodes[node_id]["params"]["score"] = ""

    config = compile_graph_spec(graph, project_root=project_root).config

    assert config.run_mode == "generate"
    assert config.trainer.backend == backend


def test_prompt_only_inference_template_has_no_dataset_source(project_root: Path) -> None:
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(project_root, "acestep")
    assert all(node["id"] != "dataset-source" for node in graph["nodes"])
    assert all(edge["target_port"] != "dataset_source" for edge in graph["edges"])


def test_blank_bound_inference_manifest_keeps_backend_validation(project_root: Path) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(project_root, "anticipatory")
    source = next(node for node in graph["nodes"] if node["id"] == "dataset-source")
    assert source["params"]["manifest_csv"] == ""
    # Anticipatory ships a verified example score so its inference starter is
    # runnable. Unbind that independent direct source to exercise the blank
    # manifest path specifically.
    next(node for node in graph["nodes"] if node["id"] == "infill")["params"]["source_midi_path"] = ""
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"]["selected_checkpoint_path"] = str(project_root / "output" / "checkpoint")

    with pytest.raises(ConfigError, match=r"requires dataset\.manifest_csv"):
        compile_graph_spec(graph, project_root=project_root)


@pytest.mark.parametrize(("backend", "node_id", "field"), [
    ("anticipatory", "infill", "score"),
    ("coconet", "completion", "midi_source"),
    ("seedvc", "conversion", "source_audio"),
    ("spectrogram_diffusion", "sampling", "midi_source"),
    ("vampnet", "sampling", "variation_source"),
])
def test_explicit_inference_source_needs_no_manifest(
    tmp_path: Path, backend: str, node_id: str, field: str,
) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(tmp_path, backend)
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert nodes["dataset-source"]["params"]["manifest_csv"] == ""
    source = tmp_path / ("source.wav" if backend in {"seedvc", "vampnet"} else "source.mid")
    source.write_bytes(b"test source for config binding")
    if backend == "anticipatory":
        from arrietty.score_model import Note, Score, Track, serialize_score

        nodes[node_id]["params"][field] = serialize_score(
            Score(tracks=(Track("Lead", notes=(Note(60, 0, 480),)),))
        )
    else:
        nodes[node_id]["params"][field] = str(source)
    if backend == "seedvc":
        nodes[node_id]["params"]["reference_audio"] = str(source)
    nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")

    config = compile_graph_spec(graph, project_root=tmp_path).config

    assert config.run_mode == "generate"
    assert config.dataset.manifest_csv is None
    assert config.trainer.backend == backend


def test_training_template_embeds_runnable_minimax_comparison(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_sink_select import select_graph_sink
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, "minimax_music3")
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"]["selected_checkpoint_path"] = str(project_root / "output" / "adapter.safetensors")

    selected = select_graph_sink(graph, "inference")
    node_types = {node["type"] for node in selected["nodes"]}
    assert node_types >= {"inference_minimax_music3", "checkpoint_index", "model_minimax_music3"}
    assert "output_target" not in node_types
    assert compile_graph_spec(selected, project_root=project_root).config.run_mode == "generate"


def test_catalog_exposes_model_specific_inference_nodes(project_root: Path) -> None:
    from arrietty.backend_model_cards import backend_comparison_title
    from arrietty.config_music_captioning import MODELS as CAPTION_MODELS
    from arrietty.graph_catalog import _node_type_map
    from arrietty.model_backends.registry import get_backend_module

    catalog = _node_type_map(project_root)
    inference = [definition for definition in catalog.values() if definition["type"].startswith("inference_")]

    assert len(inference) == len(BACKENDS)
    assert {definition["backend"] for definition in inference} == set(BACKENDS)
    for definition in inference:
        module = get_backend_module(definition["backend"])
        expected_outputs = {"samples", "metrics"}
        backend = definition["backend"]
        if backend in {"basic_pitch", "mmt", "mt3", "muscriptor", "sheetsage2", "text2midi", "yourmt3_plus"}:
            expected_outputs.add("midi")
        elif backend in CAPTION_MODELS:
            expected_outputs.add("annotation")
        elif not getattr(module, "SYMBOLIC_DATA_ONLY", False) and backend not in {"clamp3", "mert_v2", "muq"}:
            expected_outputs.add("audio")
        if backend in {"bs_roformer", "demucs", "scnet"}:
            expected_outputs.update({"vocals", "other"})
        if backend in {"bs_roformer", "demucs", "scnet"}:
            expected_outputs.update({"drums", "bass"})
        if backend in {"bs_roformer", "demucs"}:
            expected_outputs.update({"guitar", "piano"})
        if backend == "deformer":
            expected_outputs.update({
                "drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
                "wind", "pitched_perc", "keys", "sitar", "sfx", "strings",
            })
        assert {port["key"] for port in definition["outputs"]} == expected_outputs, backend
    assert all(definition.get("capabilities") for definition in inference)
    assert all(any(field["key"] == "compare_base" for field in definition["fields"]) for definition in inference)
    comparison_titles = {
        definition["backend"]: backend_comparison_title(definition["backend"])
        for definition in inference
    }
    assert len(comparison_titles) == 173
    assert set(comparison_titles.values()) == {"Base vs LoRA", "Base vs Fine-tuned", "Base vs Conditioning Preset"}
    for definition in inference:
        comparison_title = comparison_titles[definition["backend"]]
        assert f"{comparison_title} Comparison" in definition["title"]
        compare_base = next(
            field for field in definition["fields"] if field["key"] == "compare_base"
        )
        assert compare_base["label"] == f"Compare {comparison_title}"
        comparison_model = {
            "Base vs LoRA": "trained-LoRA",
            "Base vs Fine-tuned": "fine-tuned model",
            "Base vs Conditioning Preset": "conditioning preset",
        }[comparison_title]
        assert comparison_model in definition["description"]
        assert comparison_model in compare_base["help"]
        if comparison_title == "Base vs Fine-tuned":
            assert "LoRA" not in compare_base["help"]

    stable_audio3 = next(
        definition for definition in inference if definition["backend"] == "stable_audio3"
    )
    lora_strength = next(
        field for field in stable_audio3["fields"] if field["key"] == "lora_strength"
    )
    assert lora_strength["label"] == "LoRA Strength"
    assert lora_strength["default"] == 1.0

    assets = [definition for definition in catalog.values() if definition["type"].startswith("assets_")]
    assert len(assets) == len(BACKENDS)
    assert {definition["backend"] for definition in assets} == set(BACKENDS)
    assert all(definition["role"] == "asset_provisioner" for definition in assets)


def test_inference_templates_hide_unsupported_prompt_controls(project_root: Path) -> None:
    from arrietty.graph_templates import _inference_template_graph

    expected_hidden = {
        "funmusic": {"lyrics", "style_prompt", "seed", "steps", "cfg_strength"},
        "muse": {"lyrics", "style_prompt", "duration_seconds", "steps", "cfg_strength"},
        "musicgen": {"lyrics", "duration_seconds", "steps", "cfg_strength"},
        "shao": {"lyrics", "steps", "cfg_strength"},
        "stable_audio3": {"lyrics"},
    }
    for backend, hidden in expected_hidden.items():
        graph = _inference_template_graph(project_root, backend)
        prompt = next(node for node in graph["nodes"] if node["id"] == "generation-prompt")
        assert set(prompt.get("hidden_fields", [])) == hidden | {"reference_audio"}

    musicgen = _inference_template_graph(project_root, "musicgen")
    assert all(node["type"] != "musicgen_conditioning" for node in musicgen["nodes"])


@pytest.mark.parametrize("backend", TRAINING_BACKENDS)
def test_every_training_template_contains_preflight_and_checkpoint_review(project_root: Path, backend: str) -> None:
    from arrietty.config_music_captioning import MODELS as CAPTION_MODELS
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, backend)
    nodes = {node["id"]: node["type"] for node in graph["nodes"]}

    assert nodes["training-preflight"] == "training_preflight"
    assert nodes["sample-stack"] == ("folkrnn_abc_review" if backend == "folkrnn" else "epoch_sample_stack")
    if backend in {
        "midigpt",
        "tria",
        "folkrnn",
        "deepafx_st",
        "diffsinger",
        "rule_guided_music",
        "ultimate_drums",
        *CAPTION_MODELS,
    }:
        assert "checkpoint-audio-evaluator" not in nodes
    else:
        assert nodes["checkpoint-audio-evaluator"] == "evaluation_matrix"


def test_stable_audio3_template_preserves_adapter_target_names(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    compiled = compile_graph_spec(_template_graph(project_root, "stable_audio3"), project_root=project_root)

    assert compiled.config.lora.target_modules == ["to_q", "to_kv", "to_qkv", "to_out"]


def test_acestep_template_exposes_loop_and_memory_fields(project_root: Path) -> None:
    from arrietty.graph_catalog import _node_type_map

    runtime = _node_type_map(project_root)["runtime_acestep"]
    keys = {field["key"] for field in runtime["fields"]}

    assert {"batch_size", "gradient_accumulation", "epochs", "num_workers"} <= keys
    assert {"gradient_checkpointing", "offload_encoder"} <= keys
    assert "cfg_ratio" not in keys
    guidance = _node_type_map(project_root)["acestep_guidance"]
    assert {field["key"] for field in guidance["fields"]} == {"cfg_ratio"}


def test_graph_cycle_is_rejected() -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_validate import _validate_acyclic

    with pytest.raises(ConfigError, match="cycle involving: adapter, optimizer"):
        _validate_acyclic({"adapter": {"optimizer"}, "optimizer": {"adapter"}})


def test_sample_plan_configures_training_review_generation(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, "diffrhythm2")
    plan = next(node for node in graph["nodes"] if node["id"] == "sample-plan")
    plan["params"].update(
        {"lyrics": "test", "seed": 77, "duration_seconds": 8, "steps": 4, "cfg_strength": 1.5}
    )

    config = compile_graph_spec(graph, project_root=project_root).config

    assert config.eval.seed == 77
    assert config.eval.duration_seconds == 8
    assert config.eval.lyrics == "test"


def test_musicgen_default_checkpoint_cadence_is_reachable(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    config = compile_graph_spec(_template_graph(project_root, "musicgen"), project_root=project_root).config

    assert config.trainer.save_every == 1
    assert config.trainer.epochs >= 2


def test_muse_template_hides_generic_dataset_fields(project_root: Path) -> None:
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, "muse")
    source = next(node for node in graph["nodes"] if node["id"] == "dataset-source")

    assert set(source["hidden_fields"]) == {"manifest_csv", "dataset_json", "yue_jsonl", "audio_dir"}


@pytest.mark.parametrize("backend", ["funmusic", "muse"])
def test_distributed_runtime_is_compositional_and_training_only(project_root: Path, backend: str) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph, _template_graph

    training_graph = _template_graph(project_root, backend)
    distributed = next(node for node in training_graph["nodes"] if node["id"] == "distributed-runtime")
    distributed["params"]["num_processes"] = 3

    config = compile_graph_spec(training_graph, project_root=project_root).config

    assert getattr(config, backend).num_processes == 3
    assert all(node["id"] != "distributed-runtime" for node in _inference_template_graph(project_root, backend)["nodes"])
    data_node = next(node for node in training_graph["nodes"] if node["id"] == f"{backend}-data")
    assert "num_processes" not in data_node["params"]


def test_old_training_run_graph_version_is_rejected(project_root: Path) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_normalize import normalize_graph_spec

    graph = {
        "version": 7,
        "name": "Old run",
        "nodes": [{"id": "sink", "type": "training_run", "params": {}}],
        "edges": [],
    }
    with pytest.raises(ConfigError, match="Unsupported graph version 7"):
        normalize_graph_spec(graph, project_root)


def test_musicon_generation_graph_requires_control_manifest(project_root: Path) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(project_root, "musicon_gen")
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"]["selected_checkpoint_path"] = str(project_root / "final_adapter")
    with pytest.raises(ConfigError, match=r"MusiConGen requires dataset\.manifest_csv"):
        compile_graph_spec(graph, project_root=project_root)


def test_shipped_musicon_inference_exposes_control_manifest(project_root: Path) -> None:
    import json
    from arrietty.graph_shared import GRAPH_VERSION
    from arrietty.graph_templates import _inference_template_graph

    shipped = json.loads((Path(__file__).resolve().parents[1] / "configs/musicon_gen/workflow-inference.json").read_text())
    generated = _inference_template_graph(project_root, "musicon_gen")
    for graph in (shipped, generated):
        assert graph["version"] == GRAPH_VERSION
        node = next(n for n in graph["nodes"] if n["id"] == "dataset-source")
        assert node["type"] == "dataset_source"
        assert {"source": "dataset-source", "source_port": "dataset_source",
                "target": "inference", "target_port": "dataset_source"} in graph["edges"]


@pytest.mark.parametrize(
    ("backend", "expected", "forbidden"),
    [
        ("acestep", (("guidance", "guidance"), ("timestep", "timestep")), (("dataloader", "dataloader"),)),
        ("audiox", (("prompt", "prompt"), ("sampling", "sampler")), (("data", "data"),)),
        ("lada_band", (("condition", "prompt"), ("data", "data"), ("sampling", "sampler")), ()),
    ],
)
def test_embedded_inference_uses_mode_specific_controls(
    project_root: Path, tmp_path: Path, backend: str, expected, forbidden, bind_lada_codec,
) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_sink_select import select_graph_sink
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, backend)
    nodes = {node["id"]: node for node in graph["nodes"]}
    edges = {(edge["source"], edge["target_port"]) for edge in graph["edges"] if edge["target"] == "inference"}
    assert set(expected) <= edges
    assert not (set(forbidden) & edges)
    assert all(source in nodes for source, _ in expected)
    nodes["checkpoint-stack"]["params"].update(
        selected_checkpoint_path=str(tmp_path / "adapter"), selected_checkpoint_step=1,
    )
    if backend == "lada_band":
        bind_lada_codec(graph)
        vocal = tmp_path / "vocal.npy"
        vocal.write_bytes(b"compile-only token input")
        nodes["condition"]["params"]["vocal_tokens_path"] = str(vocal)
    config = compile_graph_spec(select_graph_sink(graph, "inference"), project_root=project_root).config
    assert config.trainer.backend == backend and config.run_mode == "generate"
    if backend == "audiox":
        assert config.audiox.prompt == nodes["prompt"]["params"]["prompt"]
    if backend == "lada_band":
        assert config.lada_band.vocal_tokens_path == vocal


def test_embedded_inference_rejects_unsupported_ports(project_root: Path) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_sink_select import select_graph_sink
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, "acestep")
    graph["edges"].append({"source": "dataloader", "source_port": "dataloader", "target": "inference", "target_port": "dataloader"})
    with pytest.raises(ConfigError, match="no input port 'dataloader'"):
        compile_graph_spec(select_graph_sink(graph, "inference"), project_root=project_root)
