from pathlib import Path

from arrietty.config_audiox import ADAPTER_TARGETS, CONDITION_SECONDS, SAMPLE_RATE, SAMPLE_SIZE, SAMPLERS
from arrietty.model_backends import audiox


def _defs(tmp_path: Path) -> dict:
    return audiox.build_node_definitions(tmp_path, {})


def test_audiox_base_surface_and_readiness(tmp_path: Path) -> None:
    defs = _defs(tmp_path)
    assert (SAMPLE_RATE, SAMPLE_SIZE, SAMPLE_SIZE / SAMPLE_RATE) == (44_100, 485_100, 11.0)
    assert tuple(ADAPTER_TARGETS) == ("self_attn.to_qkv",)
    assert audiox.CLIP_WINDOW_OVERRIDES == {"max_duration": 11.0}
    assert audiox.READINESS["support"] == "implemented"
    assert audiox.READINESS["non_commercial"] is True
    assert {"model_audiox", "runtime_audiox", "trainer_audiox", "audiox_data", "audiox_prompt", "audiox_sampling"} <= set(defs)


def test_manifest_multimodal_prompt_and_sampler_fields(tmp_path: Path) -> None:
    defs = _defs(tmp_path)
    data = {field["key"]: field["default"] for field in defs["audiox_data"]["fields"]}
    prompt = {field["key"]: field["default"] for field in defs["audiox_prompt"]["fields"]}
    sampler = {field["key"]: field["default"] for field in defs["audiox_sampling"]["fields"]}
    assert data == {"target_audio_column": "audio_path", "caption_column": "caption", "video_column": "video_path", "audio_condition_column": "audio_condition_path"}
    assert prompt["conditioning_seconds"] == CONDITION_SECONDS
    assert {"video_path", "audio_condition_path"} <= set(prompt)
    assert sampler["sampler_type"] in SAMPLERS
    assert {"init_audio_path", "mask_cropfrom", "mask_pastefrom", "mask_pasteto"} <= set(sampler)


def test_compile_extension_preserves_flexible_inputs(tmp_path: Path) -> None:
    payload = {"trainer": {}, "lora": {}}
    audiox.extend_compile_payload(payload, model_node={"params": {"vendor_repo": "vendor/AudioX"}}, optional_inputs={
        "data": {"params": {"target_audio_column": "wave", "caption_column": "text", "video_column": "clip", "audio_condition_column": "reference"}},
        "prompt": {"params": {"prompt": "foley", "video_path": "video.mp4", "audio_condition_path": "guide.wav"}},
        "sampler": {"params": {"steps": 64, "sampler_type": "k-heun", "seed": 7}},
    }, output_dir=tmp_path)
    assert payload["lora"]["target_modules"] == "self_attn.to_qkv"
    assert payload["audiox"]["target_audio_column"] == "wave"
    assert payload["audiox"]["video_path"] == "video.mp4"
    assert payload["audiox"]["steps"] == 64
    assert payload["audiox"]["conditioning_seconds"] == 10.0


def test_native_runtime_contract_and_graph_hooks(tmp_path: Path) -> None:
    assert audiox.RUNTIME_CONTRACT == {"train": ("native", "arrietty.training.audiox", "train_audiox_lora"), "generate": ("native", "arrietty.training.audiox", "generate_audiox")}
    defs = _defs(tmp_path)
    assert [node["id"] for node in audiox.build_template_extra_nodes(defs, tmp_path)] == ["data", "sampling"]
    assert [node["id"] for node in audiox.build_inference_extra_nodes(defs, tmp_path)] == ["prompt", "sampling"]

