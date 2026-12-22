from __future__ import annotations

import math
import struct
import wave
from copy import deepcopy
from pathlib import Path

from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.backend_model_cards import backend_model_card, backend_model_card_ids
from arrietty.backend_summary import backend_summaries
from arrietty.graph_catalog import _node_type_map
import arrietty.graph_templates as graph_templates
from arrietty.model_backends.registry import iter_backend_modules
from scripts.validate_workflows import validate_inference_draft


def _error_message(response):
    body = response.json()
    assert set(body) == {"code", "message", "hint"}
    assert body["code"] == "invalid_request" and body["hint"] is None
    assert isinstance(body["message"], str) and body["message"]
    return body["message"]


PRESET_TEMPLATE_NAMES = {
    "DiffRhythm Projected Guidance and Preference Training",
    "TangoFlux Flow-DPO Training",
    "YuE2 Joint Training with SimPO",
    "MusicGen ORPO Training",
    "ACE Music V1 Flash Colab T4 Low-VRAM",
    "ACE Music V1 Flash DoRA+DOP Training",
    "ACE Music V1 Flash LoKR Fast Style",
    "ACE-Step 1.5 Base — Preset Inference",
    "ACE-Step 1.5 Base — Preset Training",
    "Magenta Melody RNN Basic — Preset Inference",
    "Magenta Melody RNN Basic — Preset Training",
    "SongGeneration Base — Preset Inference",
    "SongGeneration Base — Preset Training",
}


SPECIALIZED_TRAINING_VARIANTS = {
    "ACE-Step 1.5 Base — Preset Training": ("acestep", "base"),
    "ACE-Step sft Training": ("acestep", "sft"),
    "ACE-Step turbo Training": ("acestep", "turbo"),
    "ACE-Step xl_sft Training": ("acestep", "xl_sft"),
    "ACE-Step xl_turbo Training": ("acestep", "xl_turbo"),
    "SongBloom songbloom_full_150s_dpo Training": ("songbloom", "songbloom_full_150s_dpo"),
    "SongBloom songbloom_full_240s Training": ("songbloom", "songbloom_full_240s"),
    "YuE en_cot Training": ("yue", "en_cot"),
    "YuE en_icl Training": ("yue", "en_icl"),
    "YuE jp_kr_cot Training": ("yue", "jp_kr_cot"),
    "YuE jp_kr_icl Training": ("yue", "jp_kr_icl"),
    "YuE zh_cot Training": ("yue", "zh_cot"),
    "YuE zh_icl Training": ("yue", "zh_icl"),
}

SPECIALIZED_POLICY_PORTS = {
    "acestep": [
        ("guidance", "acestep_guidance", "guidance", True),
        ("timestep", "acestep_timestep", "timestep", True),
        ("dataloader", "acestep_dataloader", "dataloader", False),
    ],
    "songbloom": [
        ("prompt", "songbloom_prompt", "prompt", True),
        ("lyrics", "songbloom_lyrics", "lyrics", True),
        ("sketch", "songbloom_sketch", "sketch", True),
        ("loss", "songbloom_loss", "loss", True),
        ("condition-dropout", "songbloom_condition_dropout", "condition_dropout", True),
        ("timestep", "songbloom_timestep", "timestep", True),
        ("attribute-dropout", "songbloom_attribute_dropout", "attribute_dropout", True),
    ],
    "yue": [
        ("schema", "yue_manifest_schema", "schema", True),
        ("preprocess", "yue_mmap_prep", "preprocess", True),
        ("data", "yue_data_settings", "data", True),
        ("tracking", "yue_tracking", "tracking", True),
    ],
}


def _assert_specialized_training_recipe(
    client: TestClient,
    name: str,
    backend: str,
    variant: str,
    mode: str,
    graph: dict,
    config: dict,
    tmp_path: Path,
) -> None:
    assert (backend, variant, mode) == (*SPECIALIZED_TRAINING_VARIANTS[name], "training"), name
    assert config["run_mode"] == "train", name
    assert config["trainer"]["model_variant"] == variant, name
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert nodes["trainer"]["type"] == f"trainer_{backend}", name
    recipes = [node for node in graph["nodes"] if node["type"] == f"{backend}_recipe"]
    assert len(recipes) == 1, name
    recipe = recipes[0]
    assert recipe["id"] == "recipe", name
    assert {
        "source": "recipe", "source_port": "recipe", "target": "trainer", "target_port": "recipe"
    } in graph["edges"], name
    for node_id, node_type, port, shared_inference in SPECIALIZED_POLICY_PORTS[backend]:
        assert node_id in nodes and nodes[node_id]["type"] == node_type, (name, node_id)
        for target in (("trainer", "inference") if shared_inference else ("trainer",)):
            edge = {"source": node_id, "source_port": port, "target": target, "target_port": port}
            assert edge in graph["edges"], (name, edge)

    if backend == "acestep":
        assert nodes["clip-window"]["params"]["max_duration"] == 240, name
        assert nodes["model"]["params"]["base_model"] == ("base" if variant == "base" else "xl_base"), name
        assert config["trainer"]["cfg_ratio"] == 0.15, name
        section = "acestep"
        expected_fields = {
            "shift": 3.0,
            "num_inference_steps": 8,
            "pin_memory": True,
            "prefetch_factor": 2,
            "persistent_workers": True,
        }
        probe_section = "trainer"
        probes = [("guidance", "cfg_ratio", 0.375)]
    elif backend == "songbloom":
        expected_duration = 150 if variant == "songbloom_full_150s_dpo" else 240
        assert nodes["clip-window"]["params"]["max_duration"] == expected_duration, name
        section = probe_section = "songbloom"
        expected_fields = {
            "prompt_seconds": 10.0,
            "random_crop": True,
            "lyric_processor": "checkpoint_default",
            "caption_fallback": True,
            "metadata_fallback": True,
            "sketch_method": "latent_hash",
            "sketch_seed": 17,
            "ar_loss_weight": 1.0,
            "nar_loss_weight": 1.0,
            "cfg_dropout": 0.0,
            "h_dropout": 0.0,
            "timestep_sampler": "uniform",
            "lyrics_dropout": 0.0,
            "prompt_wav_dropout": 0.0,
        }
        probes = [
            ("prompt", "prompt_seconds", 7.0),
            ("lyrics", "lyric_processor", "raw"),
            ("sketch", "sketch_seed", 19),
            ("loss", "ar_loss_weight", 0.5),
            ("condition-dropout", "cfg_dropout", 0.25),
            ("attribute-dropout", "lyrics_dropout", 0.2),
        ]
    else:
        assert backend == "yue", (name, backend)
        assert nodes["clip-window"]["params"]["max_duration"] == 150, name
        icl = variant.endswith("_icl")
        section = probe_section = "yue"
        expected_fields = {
            "preprocess_mode": "icl_cot" if icl else "cot",
            "audio_prompt_modes": ["mixture"] if icl else ["dual", "inst", "vocal", "mixture"],
            "audio_prompt_len": 30,
            "min_icl_song_duration_sec": 40.0,
            "data_split": "900,50,50",
            "sequence_length": 8192,
            "train_iters": 150,
            "id_columns": ["id"],
            "codec_columns": ["yue_codec_path", "codec_path"],
            "use_wandb": False,
            "wandb_project": "YuE-finetune",
        }
        probes = [
            ("preprocess", "audio_prompt_len", 20),
            ("data", "sequence_length", 4096),
            ("data", "train_iters", 42),
            ("tracking", "model_cache_dir", str(tmp_path / "override-yue-model-cache")),
        ]
    for key, expected in expected_fields.items():
        assert config[section][key] == expected, (name, key, config[section][key])

    # Give each connected policy a value distinct from its recipe fallback.
    altered = deepcopy(graph)
    altered_nodes = {node["id"]: node for node in altered["nodes"]}
    for policy_id, key, value in probes:
        assert key in recipe["params"] and recipe["params"][key] != value, (name, key)
        altered_nodes[policy_id]["params"][key] = value
    override_response = client.post("/api/graphs/compile", json={"graph": altered})
    assert override_response.status_code == 200, (name, override_response.text)
    override_config = override_response.json()["config"]
    assert override_config["trainer"]["model_variant"] == variant, name
    for policy_id, key, value in probes:
        actual = override_config[probe_section][key]
        assert actual == value, (name, policy_id, key, actual, value)


def test_catalog_has_compact_card_summaries_and_no_graph_bodies(tmp_path: Path) -> None:
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    with TestClient(create_app(tmp_path, trusted_test_client=True), base_url="http://127.0.0.1") as client:
        response = client.get("/api/graphs/catalog")
        assert response.status_code == 200, response.text
        catalog = response.json()
        summaries = catalog["backend_summary"]
        ids = backend_model_card_ids()
        assert len(ids) == len(summaries) == 172
        assert set(summaries) == set(ids)
        assert {
            backend for backend, summary in summaries.items()
            if summary["task"]["group"] == "Analysis & Transcription"
            and summary["task"]["subtask"] == "Captioning & Audio LLMs"
        } == {
            "acestep_captioner", "audio_omni", "kimi_audio", "mimo_audio", "moss_music", "mufun",
            "music_flamingo", "audio_flamingo_3", "qwen3_omni_30b", "laion_music_whisper", "tempo_rl_music",
            "sonicverse", "futga", "blap", "lp_music_caps",
            "musilingo", "songprep", "songformer",
        }
        assert len(catalog["templates"]) == 926
        assert all("graph" not in template for template in catalog["templates"])
        assert all(template["backend"] in summaries for template in catalog["templates"])
        for backend in ids:
            card = backend_model_card(backend)
            summary = summaries[backend]
            assert set(summary) == {
                "display_name", "task", "upstream_search", "training", "license_status",
                "license_note", "non_commercial", "gated", "vram_label", "platforms",
            }
            assert summary["display_name"] == card["display_name"]
            assert summary["task"] == {key: card["task"][key] for key in ("group", "subtask", "label")}
            assert summary["upstream_search"] == [
                value for upstream in card["source"]["upstreams"]
                for value in (upstream["label"], upstream["url"])
            ]
            assert summary["training"] == [
                {key: item[key] for key in ("kind", "status", "label")}
                for item in card["training_kinds"]
            ]
            for key in ("license_status", "license_note", "non_commercial", "gated"):
                assert summary[key] == card["readiness"][key]
            assert summary["vram_label"] == card["vram"]["ui_label"]
            assert summary["platforms"] == {
                name: {key: capability[key] for key in ("status", "note")}
                for name, capability in card["platforms"].items()
            }
        assert summaries["ddsp_svc"]["license_status"] == "conditional"
        assert summaries["ddsp_svc"]["non_commercial"] is True
        assert summaries["lada_band"]["non_commercial"] is True
        assert summaries["lada_band"]["gated"] is True
        assert summaries["midi_llm"]["non_commercial"] is False
        assert summaries["musegran"]["vram_label"] == "Measured on RTX 5090 (listed smoke cases only)"

        # Saving a deliberately requested detail must not put its graph into
        # the subsequent metadata-only catalog.
        first = catalog["templates"][0]
        detail = client.get(f"/api/graphs/templates/{first['id']}")
        assert detail.status_code == 200, detail.text
        assert detail.json()["id"] == first["id"]
        saved = client.post("/api/graphs/workflows", json={
            "name": "Catalog check", "graph": detail.json()["graph"],
        })
        assert saved.status_code in (200, 201), saved.text
        refreshed = client.get("/api/graphs/catalog")
        assert refreshed.status_code == 200, refreshed.text
        saved_descriptors = refreshed.json()["saved_workflows"]
        assert any(item["name"] == "Catalog check" for item in saved_descriptors)
        assert all(set(item) == {"name", "slug"} for item in saved_descriptors)
        assert all("graph" not in item for item in refreshed.json()["templates"])

    # Callers cannot mutate the cached projection used by later requests.
    changed = backend_summaries()
    changed["ddsp_svc"]["task"]["label"] = "changed"
    assert backend_summaries()["ddsp_svc"]["task"]["label"] != "changed"


def test_every_catalog_template_compiles_through_studio_api_in_another_project(tmp_path: Path, bind_lada_codec, monkeypatch) -> None:
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    inference_manifest = tmp_path / "inference.csv"
    inference_manifest.write_text("audio_path,caption\n", encoding="utf-8")
    lada_tokens = tmp_path / "lada-tokens.pt"
    lada_tokens.write_bytes(b"compile-only placeholder")
    vidmuse_video = tmp_path / "vidmuse-input.mp4"
    vidmuse_video.write_bytes(b"compile-only placeholder")
    ying_melody = tmp_path / "ying-melody.mid"
    ying_melody.write_bytes(b"compile-only MIDI placeholder")
    ying_reference = tmp_path / "ying-reference.wav"
    ying_reference.write_bytes(b"compile-only audio placeholder")
    yue_reference = tmp_path / "yue-reference.wav"
    yue_reference.write_bytes(b"compile-only audio placeholder")
    versband_reference = tmp_path / "versband-reference.wav"
    sample_rate = 16_000
    reference_samples = bytearray()
    for index in range(2 * sample_rate):
        t = index / sample_rate
        envelope = min(1.0, t * 10.0, (2.0 - t) * 10.0)
        sample = sum(
            weight * math.sin(2.0 * math.pi * harmonic * 180.0 * t)
            for harmonic, weight in ((1, 1.0), (2, 0.5), (3, 0.25), (4, 0.12))
        )
        reference_samples.extend(struct.pack("<h", int(8_000 * envelope * sample)))
    with wave.open(str(versband_reference), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(bytes(reference_samples))
    ezaudio_init = tmp_path / "ezaudio-init.wav"
    with wave.open(str(ezaudio_init), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24_000)
        audio.writeframes(bytes(2 * 24_000))
    inference_input_overrides = {
        "versband": {"reference_audio_path": str(versband_reference)},
        "lada_band": {"vocal_tokens_path": str(lada_tokens)},
        "vidmuse": {"video_path": str(vidmuse_video)},
        "yingmusic_singer": {
            "melody_path": str(ying_melody),
            "target_text": "Compile-only target lyrics",
            "reference_text": "Compile-only reference lyrics",
        },
        "yingmusic_singer_v1": {
            "melody_path": str(ying_melody),
            "target_text": "Compile-only target lyrics",
            "reference_path": str(ying_reference),
            "reference_text": "Compile-only reference lyrics",
        },
    }
    modules = iter_backend_modules()
    definitions = _node_type_map(tmp_path)
    full_templates = graph_templates._graph_templates(tmp_path, definitions)
    # Reuse the same definitions during the many individual detail requests.
    monkeypatch.setattr(graph_templates, '_node_type_map', lambda _root: definitions)
    model_types = {str(module.MODEL_NODE_TYPE): str(module.BACKEND) for module in modules}
    required_variants = set()
    for module in modules:
        model_definition = definitions[str(module.MODEL_NODE_TYPE)]
        variant_field = next(field for field in model_definition["fields"] if field["key"] == "model_variant")
        variants = variant_field.get("options") or [variant_field["default"]]
        required_variants.update((str(module.BACKEND), str(variant)) for variant in variants)
    assert len(required_variants) == 294
    with TestClient(create_app(tmp_path, trusted_test_client=True), base_url="http://127.0.0.1") as client:
        catalog_response = client.get("/api/graphs/catalog")
        assert catalog_response.status_code == 200
        templates = catalog_response.json()["templates"]
        # Every registered model variant has training, simple inference, and review coverage.
        template_names = {entry["name"] for entry in templates}
        assert len(templates) == 926
        assert template_names >= PRESET_TEMPLATE_NAMES
        assert template_names >= set(SPECIALIZED_TRAINING_VARIANTS)
        assert {"EzAudio S3 Inpainting Inference", "EzAudio S3 Inference"} <= template_names
        covered_variant_modes = set()
        compile_failures = []
        for descriptor, internal in zip(templates, full_templates, strict=True):
            assert "graph" not in descriptor
            detail = client.get(f"/api/graphs/templates/{descriptor['id']}")
            assert detail.status_code == 200, detail.text
            entry = detail.json()
            assert {key: value for key, value in entry.items() if key != "graph"} == descriptor
            assert entry["name"] == internal["name"]
            assert entry["graph"] == internal["graph"]
            graph = entry["graph"]
            is_cross_backend_chain = (
                "->" in entry["name"]
                or entry["name"].startswith("60-Second Quickstart:")
                or entry["name"] in {
                    "12-Stem DeFormer Live Mix + Master Export",
                    "Batch Folder Stem Separation",
                }
            ) and any(
                node["type"] in {
                    "audio_stem_mixer",
                    "audio_slicer",
                    "audio_inspector",
                    "audio_dataset_manifest",
                    "parameter_sweep",
                    "graph_batch_map",
                    "audio_export_bundle",
                }
                for node in graph["nodes"]
            )
            if is_cross_backend_chain:
                sample_video = tmp_path / "chain-sample.mp4"
                if not sample_video.exists():
                    sample_video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
                for node in graph["nodes"]:
                    if node["type"] == "audio_source" and not node["params"].get("path"):
                        node["params"]["path"] = str(ezaudio_init)
                    elif node["type"] == "video_source" and not node["params"].get("path"):
                        node["params"]["path"] = str(sample_video)
                response = client.post("/api/graphs/compile", json={"graph": graph})
                if response.status_code != 200:
                    compile_failures.append((entry["name"], response.text))
                continue
            model_nodes = [node for node in graph["nodes"] if node["type"] in model_types]
            assert len(model_nodes) == 1, entry["name"]
            model_node = model_nodes[0]
            backend = model_types[model_node["type"]]
            if backend == "lada_band":
                bind_lada_codec(graph)
            variant = str(model_node["params"]["model_variant"])
            mode = "training" if any(node["id"] == "trainer" for node in graph["nodes"]) else "inference"
            form = "inference_review" if entry["name"].endswith(" Inference + Review") else mode
            covered_variant_modes.add((backend, variant, form))
            if backend == "yue" and mode == "training" and variant.endswith("_icl"):
                preprocess = next(node for node in graph["nodes"] if node["id"] == "preprocess")
                if not preprocess["params"].get("audio_prompt_path"):
                    preprocess["params"]["audio_prompt_path"] = str(yue_reference)
            if mode == "inference":
                stack = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
                stack["params"]["selected_checkpoint_path"] = str(tmp_path / "output" / "adapter")
                stack["params"]["selected_checkpoint_step"] = 1
                if backend == "acemusic_flash" and variant != "acemusic_flash_bf16":
                    quantized_adapter = client.post("/api/graphs/compile", json={"graph": graph})
                    assert quantized_adapter.status_code == 400, quantized_adapter.text
                    assert "merged only into the BF16 language model" in _error_message(quantized_adapter)
                    stack["params"]["selected_checkpoint_path"] = ""
                    stack["params"]["selected_checkpoint_step"] = None
                dataset = next((node for node in graph["nodes"] if node["id"] == "dataset-source"), None)
                if dataset is not None and not dataset["params"].get("manifest_csv"):
                    dataset["params"]["manifest_csv"] = str(inference_manifest)
                if entry["name"] == "VersBand Inference":
                    missing_reference = client.post("/api/graphs/compile", json={"graph": graph})
                    assert missing_reference.status_code == 400, missing_reference.text
                    assert _error_message(missing_reference) == (
                        "VersBand generation requires an existing Reference Vocal Audio path "
                        "(eval.reference_audio or versband.reference_audio_path): None"
                    ), missing_reference.text
                if entry["name"] in {"EzAudio S3 Inpainting Inference", "EzAudio S3 Inpainting Inference + Review"}:
                    assert backend == "ezaudio"
                    prompt = next(node for node in graph["nodes"] if node["type"] == "ezaudio_prompt")
                    assert prompt["params"]["init_audio"] == ""
                    assert (prompt["params"]["edit_start"], prompt["params"]["edit_end"]) == (0.25, 0.75)
                    missing_audio = client.post("/api/graphs/compile", json={"graph": graph})
                    assert missing_audio.status_code == 400, missing_audio.text
                    status, draft_compiled, required_input = validate_inference_draft(
                        graph, backend=backend, project_root=tmp_path
                    )
                    assert status == "requires_input"
                    assert draft_compiled is None
                    assert required_input == _error_message(missing_audio) == (
                        "EzAudio inpainting requires init_audio, edit_start and edit_end together"
                    )
                    assert prompt["params"]["init_audio"] == ""
                    prompt["params"]["init_audio"] = str(ezaudio_init)
                pending = dict(inference_input_overrides.get(backend, {}))
                if backend == "music_transformer" and variant == "piano-transformer-melody":
                    pending["melody_midi"] = str(ying_melody)
                for node in graph["nodes"]:
                    for parameter in set(node["params"]) & set(pending):
                        node["params"][parameter] = pending.pop(parameter)
                assert not pending, (entry["name"], sorted(pending))
            response = client.post("/api/graphs/compile", json={"graph": graph})
            if backend == "fluxmusic" and variant == "biggiant":
                # Registration remains visible while matching upstream weights are unavailable.
                assert response.status_code == 400, response.text
                assert "biggiant is unavailable" in _error_message(response)
                continue
            if response.status_code != 200:
                compile_failures.append((entry["name"], response.text))
                continue
            config = response.json()["config"]
            assert Path(config["output_dir"]).is_relative_to(tmp_path), entry["name"]
            if entry["name"] in {"EzAudio S3 Inpainting Inference", "EzAudio S3 Inpainting Inference + Review"}:
                assert config["run_mode"] == "generate"
                assert config["ezaudio"]["init_audio"] == str(ezaudio_init)
                assert config["ezaudio"]["seconds"] == 1
                assert config["ezaudio"]["edit_start"] == 0.25
                assert config["ezaudio"]["edit_end"] == 0.75
            if entry["name"] == "EzAudio S3 Inference":
                assert config["run_mode"] == "generate"
                assert config["ezaudio"]["init_audio"] is None
                assert config["ezaudio"]["edit_start"] is None
                assert config["ezaudio"]["edit_end"] is None
            if entry["name"] == "VersBand Inference":
                compiled_reference = (config.get("eval") or {}).get("reference_audio") or (
                    config.get("versband") or {}
                ).get("reference_audio_path")
                assert compiled_reference and Path(compiled_reference) == versband_reference, (
                    entry["name"], compiled_reference
                )
            if entry["name"] in SPECIALIZED_TRAINING_VARIANTS:
                _assert_specialized_training_recipe(
                    client, entry["name"], backend, variant, mode, graph, config, tmp_path
                )
            if entry["name"] == "MuLaCover Low-Memory Training":
                assert config["trainer"]["quantization_mode"] == "convrot8"
                assert config["trainer"]["block_swap_count"] == 31
                assert config["mulacover"]["token_source"] == "heartcodec_encoder"
                assert config["mulacover"]["codec_device"] == "cpu"
                assert config["mulacover"]["qwen_device"] == "cpu"
            if entry["name"].startswith("FunMusic InspireMusic-"):
                variant = entry["name"].removeprefix("FunMusic ")
                variant = variant.removesuffix(" Inference + Review").removesuffix(" Inference").removesuffix(" Training")
                assert config["trainer"]["model_variant"] == variant
                assert config["run_mode"] == ("generate" if mode == "inference" else "train")
            if entry["name"] == "MuLaCover Low-Memory Inference":
                assert config["run_mode"] == "generate"
                assert config["trainer"]["quantization_mode"] == "convrot8"
                assert config["trainer"]["block_swap_count"] == 31
                assert config["mulacover"]["cfg_scale"] == 1.0
                assert config["mulacover"]["max_audio_length_ms"] == 8000
                assert config["mulacover"]["codec_device"] == "cpu"
                assert config["mulacover"]["qwen_device"] == "cpu"
        assert compile_failures == []
        assert {
            (backend, variant, mode)
            for backend, variant in required_variants
            for mode in ("training", "inference", "inference_review")
        } <= covered_variant_modes
