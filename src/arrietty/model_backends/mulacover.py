"""Arrietty surface for MuLaCover generation and reconstructed LoRA training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.mulacover import ADAPTER_TARGETS as TARGETS, MODEL_VARIANT, validate_mulacover_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


BACKEND, GRAPH_NAME = "mulacover", "MuLaCover"
TRAINING_SUPPORTED = True
ASSET_DOWNLOAD_DEFAULT = False
NO_GENERATION_PROMPT = True
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.mulacover", "train_mulacover_lora"),
    "generate": ("native", "arrietty.training.mulacover", "generate_mulacover"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_mulacover", "runtime_mulacover", "trainer_mulacover"
OUTPUT_SUFFIX = "node-mulacover"
ADAPTER_TARGETS = ", ".join(TARGETS)
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.1, "target_modules": ADAPTER_TARGETS, "bias": "none"}
OPTIMIZER_OVERRIDES = {"optimizer_type": "adamw"}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
CLIP_WINDOW_OVERRIDES = {"max_duration": 41}
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "mulacover_source",
    "mulacover_prompt",
    "mulacover_sampling",
    "mulacover_token_source",
    "mulacover_training_conditioning",
    TRAINER_NODE_TYPE,
]
READINESS = {
    "support": "implemented",
    "note": (
        "Supports pinned generation and teacher-forced LoRA over exact HeartCodec targets or the separately "
        "released official encoder. ConvRot8 and block-swap training are available; block swapping uses CPU "
        "preprocessing to limit accelerator residency. Long-song fit, perceptual quality, and throughput depend "
        "on hardware and configuration."
    ),
    "terms": (
        "Apache-2.0 source; official weights are CC BY-NC 4.0 plus MODEL_LICENSE terms, and "
        "outputs made with those weights are restricted to noncommercial use without written authorization."
    ),
    "non_commercial": True,
}
RUNTIME_FLAGS = {
    "gradient_checkpointing": True,
    "num_workers": False,
    "offload_encoder": False,
}
OPTIMIZATION_CAPABILITIES: dict[str, Any] = {
    "frozen_int8": True,
    "frozen_nf4": True,
    "frozen_quantization_modes": ("train", "generate"),
    "gradient_checkpointing": True,
    "transformer_block_swap_modes": ("train", "generate"),
    "precompute_conditioning_embeddings": True,
}


def _inference_ports() -> list[dict[str, Any]]:
    return [
        {
            "key": "token_source", "label": "training token targets", "kind": "token_source_policy",
            "required": False, "allowed_source_roles": ["token_source_policy"],
            "allowed_source_backends": [BACKEND],
        },
        {
            "key": "conditioning", "label": "training conditioning", "kind": "mulacover_training_conditioning",
            "required": False, "allowed_source_roles": ["conditioning_policy"],
            "allowed_source_backends": [BACKEND],
        },
        {
            "key": "source",
            "label": "cover source",
            "kind": "mulacover_source",
            "required": True,
            "allowed_source_roles": ["conditioning_policy"],
            "allowed_source_backends": [BACKEND],
        },
        {
            "key": "prompt",
            "label": "lyrics and style",
            "kind": "mulacover_prompt",
            "required": True,
            "allowed_source_roles": ["prompt_policy"],
            "allowed_source_backends": [BACKEND],
        },
        {
            "key": "sampler",
            "label": "decoder settings",
            "kind": "sampler",
            "required": False,
            "allowed_source_roles": ["sampler_policy"],
            "allowed_source_backends": [BACKEND],
        },
        {
            "key": "optimization",
            "label": "model optimization",
            "kind": "optimization",
            "required": False,
            "allowed_source_roles": ["optimization_policy"],
        },
    ]


def build_inference_input_ports() -> list[dict[str, Any]]:
    """Inputs used by the catalog without inventing a training sink."""
    return _inference_ports()


def build_node_definitions(root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    checkpoint_root = defaults["mulacover_checkpoints"]
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="MuLaCover Model",
            description=(
                "Official 4B cover/remix model with one fixed checkpoint-root layout. "
                "Source and weights are caller-provisioned; nothing is downloaded automatically."
            ),
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Variant",
                    "kind": "select",
                    "section": "Model",
                    "default": MODEL_VARIANT,
                    "options": [MODEL_VARIANT],
                },
                {
                    # The generic inference compiler reads checkpoints_dir. It is the same
                    # fixed-layout parent that the MuLaCover config calls checkpoint_root.
                    "key": "checkpoints_dir",
                    "label": "Checkpoint Root",
                    "kind": "path",
                    "section": "Local assets",
                    "default": checkpoint_root,
                    "help": (
                        "Parent containing MuLaCover, HeartCodec-oss and Qwen3-Embedding-0.6B; "
                        "reference-audio mode also requires SymbolicTranscriptor."
                    ),
                },
                {
                    "key": "source_dir",
                    "label": "Pinned Source Checkout",
                    "kind": "path",
                    "section": "Local assets",
                    "default": str(root / "vendor" / "MuLaCover"),
                    "help": "Clean HeartMuLa/MuLaCover checkout containing src/mulacover.",
                },
                {
                    "key": "heartcodec_source_dir", "label": "HeartCodec Encoder Source", "kind": "path",
                    "section": "Local assets", "default": str(root / "vendor" / "heartlib"),
                    "help": "Caller-provisioned heartlib checkout at ba0a7869 or newer; the bundled older snapshot has no encoder API.",
                },
                {
                    "key": "heartcodec_encoder_dir", "label": "HeartCodec Encoder Checkpoint", "kind": "path",
                    "section": "Local assets", "default": str(root / "checkpoints" / "mulacover" / "HeartCodec-oss-encoder"),
                    "help": "Official HeartCodec-oss-encoder checkpoint; used only by heartcodec_encoder token source.",
                },
                {
                    "key": "verify_checksums",
                    "label": "Verify Official Checksums",
                    "kind": "boolean",
                    "section": "Local assets",
                    "default": True,
                    "help": "Validate the official SHA256SUMS inventory before loading weights.",
                },
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="MuLaCover Runtime",
            description=(
                "CUDA inference profile. Lazy loading releases the style encoder, generator, codec, "
                "and transcription models between phases to reduce peak VRAM."
            ),
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=[
                *runtime_profile_fields(
                    epochs_default=3, batch_size_default=1, grad_accum_default=8,
                    include_memory=False, auto_download_default=False,
                ),
                *[
                    {
                        "key": key,
                        "label": label,
                        "kind": "text",
                        "section": "Component placement",
                        "default": "",
                        "help": "Optional torch device override, for example cpu or cuda:0.",
                    }
                    for key, label in (
                        ("model_device", "Generator Device"),
                        ("codec_device", "HeartCodec Device"),
                        ("qwen_device", "Qwen Style Encoder Device"),
                        ("transcriptor_device", "Audio Transcriber Device"),
                    )
                ],
            ],
        ),
        "mulacover_source": policy(
            node_type="mulacover_source",
            title="MuLaCover Source",
            description=(
                "Choose one exclusive control path: a reference recording, or melody and chord MIDI "
                "with optional drums. BPM applies only to reference-audio transcription."
            ),
            role="conditioning_policy",
            canvas_key="mulacover_source",
            output_key="source",
            output_label="cover source",
            output_kind="mulacover_source",
            summary_fields=["conditioning_mode", "ref_audio", "melody_midi"],
            fields=[
                {
                    "key": "conditioning_mode",
                    "label": "Conditioning Mode",
                    "kind": "select",
                    "section": "Mode",
                    "default": "midi",
                    "options": ["reference_audio", "midi"],
                },
                {
                    "key": "ref_audio",
                    "label": "Reference Audio",
                    "kind": "path",
                    "section": "Reference audio",
                    "default": "",
                },
                {
                    "key": "bpm",
                    "label": "BPM Override (optional)",
                    "kind": "number",
                    "section": "Reference audio",
                    "default": None,
                    "min": 1,
                },
                {
                    "key": "melody_midi",
                    "label": "Melody MIDI",
                    "kind": "path",
                    "section": "MIDI",
                    "default": str(root / "datasets" / BACKEND / "melody.mid"),
                },
                {
                    "key": "chord_midi",
                    "label": "Chord MIDI",
                    "kind": "path",
                    "section": "MIDI",
                    "default": str(root / "datasets" / BACKEND / "chords.mid"),
                },
                {
                    "key": "drum_midi",
                    "label": "Drum MIDI (optional)",
                    "kind": "path",
                    "section": "MIDI",
                    "default": "",
                },
                {
                    "key": "symbolic_save_dir",
                    "label": "Extracted MIDI Directory (optional)",
                    "kind": "path",
                    "section": "Reference audio",
                    "default": "",
                    "help": "Reference-audio mode can save the transcribed melody, harmony and drums here.",
                },
            ],
        ),
        "mulacover_prompt": policy(
            node_type="mulacover_prompt",
            title="MuLaCover Lyrics & Style",
            description=(
                "Section-marked lyrics and the named-field style line. Values may be literal UTF-8 "
                "text or paths to UTF-8 files."
            ),
            role="prompt_policy",
            canvas_key="mulacover_prompt",
            output_key="prompt",
            output_label="lyrics and style",
            output_kind="mulacover_prompt",
            summary_fields=["lyrics", "tags"],
            fields=[
                {
                    "key": "lyrics",
                    "label": "Lyrics or UTF-8 File",
                    "kind": "multiline",
                    "section": "Lyrics",
                    "default": "[Verse]\nWrite one lyric line per line.\n\n[Chorus]\nPreserve section breaks.",
                    "help": "Supported markers include Intro, Verse, Chorus, Interlude, Bridge and Outro.",
                },
                {
                    "key": "tags",
                    "label": "Style Tags or UTF-8 File",
                    "kind": "multiline",
                    "section": "Style",
                    "default": "topic:[Longing]; genre:[country]; instrument:[Strings,acoustic guitar]; mood:[hopeful]",
                    "help": "Use one line with topic, genre, instrument and mood named fields.",
                },
            ],
        ),
        "mulacover_sampling": policy(
            node_type="mulacover_sampling",
            title="MuLaCover Decode",
            description="Autoregressive cover generation, lazy phase loading and HeartCodec rendering controls.",
            role="sampler_policy",
            canvas_key="mulacover_sampling",
            output_key="sampler",
            output_label="decoder settings",
            output_kind="sampler",
            summary_fields=["max_audio_length_ms", "temperature", "topk", "cfg_scale"],
            fields=[
                {
                    "key": "max_audio_length_ms",
                    "label": "Maximum Audio Length (ms)",
                    "kind": "integer",
                    "section": "Length",
                    "default": 300000,
                    "min": 80,
                    "step": 80,
                },
                {
                    "key": "temperature",
                    "label": "Temperature",
                    "kind": "number",
                    "section": "Sampling",
                    "default": 1.0,
                    "min": 0.01,
                    "step": 0.05,
                },
                {
                    "key": "topk",
                    "label": "Top K",
                    "kind": "integer",
                    "section": "Sampling",
                    "default": 250,
                    "min": 1,
                    "max": 8197,
                },
                {
                    "key": "cfg_scale",
                    "label": "CFG Scale",
                    "kind": "number",
                    "section": "Sampling",
                    "default": 1.5,
                    "min": 0.01,
                    "step": 0.1,
                },
                {
                    "key": "seed",
                    "label": "Seed",
                    "kind": "integer",
                    "section": "Reproducibility",
                    "default": 42,
                },
                {
                    "key": "lazy_load",
                    "label": "Lazy Phase Loading",
                    "kind": "boolean",
                    "section": "Memory",
                    "default": True,
                    "help": "Load and release the style encoder, generator, codec and transcriber by phase.",
                },
                {
                    "key": "output_audio",
                    "label": "Output WAV",
                    "kind": "path",
                    "section": "Output",
                    "default": str(root / "output" / "mulacover.wav"),
                },
            ],
        ),
        "mulacover_token_source": policy(
            node_type="mulacover_token_source", title="MuLaCover Token Targets",
            description="Use exact HeartCodec token files or encode manifest audio with the official released encoder.",
            role="token_source_policy", canvas_key="mulacover_token_source",
            output_key="token_source", output_label="token targets", output_kind="token_source_policy",
            summary_fields=["token_source", "audio_tokens_column", "audio_column"], fields=[
                {"key": "token_source", "label": "Token Source", "kind": "select", "section": "Targets", "default": "exact", "options": ["exact", "heartcodec_encoder"]},
                {"key": "audio_tokens_column", "label": "Exact Token Path Column", "kind": "string", "section": "Manifest", "default": "audio_tokens_path"},
                {"key": "audio_column", "label": "Audio Path Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "max_training_frames", "label": "Maximum Target Frames", "kind": "integer", "section": "Length", "default": 512, "min": 2},
            ],
        ),
        "mulacover_training_conditioning": policy(
            node_type="mulacover_training_conditioning", title="MuLaCover Training Conditioning",
            description="Manifest mappings for lyrics/style plus either MIDI control or a reference recording.",
            role="conditioning_policy", canvas_key="mulacover_training_conditioning",
            output_key="conditioning", output_label="training conditioning", output_kind="mulacover_training_conditioning",
            summary_fields=["conditioning_source", "lyrics_column", "tags_column"], fields=[
                {"key": "conditioning_source", "label": "Conditioning Source", "kind": "select", "section": "Mode", "default": "midi", "options": ["midi", "reference_audio"]},
                {"key": "lyrics_column", "label": "Lyrics Column", "kind": "string", "section": "Text", "default": "lyrics"},
                {"key": "tags_column", "label": "Tags Column", "kind": "string", "section": "Text", "default": "tags"},
                {"key": "melody_midi_column", "label": "Melody MIDI Column", "kind": "string", "section": "MIDI", "default": "melody_midi"},
                {"key": "chord_midi_column", "label": "Chord MIDI Column", "kind": "string", "section": "MIDI", "default": "chord_midi"},
                {"key": "drum_midi_column", "label": "Drum MIDI Column (optional)", "kind": "string", "section": "MIDI", "default": ""},
                {"key": "reference_audio_column", "label": "Reference Audio Column", "kind": "string", "section": "Reference", "default": "reference_audio"},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="MuLaCover LoRA Trainer",
            description="Teacher-forced next-frame loss on exact eight-codebook HeartCodec targets; writes the fixed Arrietty MuLaCover LoRA package.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "source", "label": "cover source", "kind": "mulacover_source", "required": False, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "lyrics and style", "kind": "mulacover_prompt", "required": False, "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "token_source", "label": "token targets", "kind": "token_source_policy", "required": False, "allowed_source_roles": ["token_source_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "conditioning", "label": "conditioning", "kind": "mulacover_training_conditioning", "required": False, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "review decoder", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["mulacover_source"], "source"),
        node_payload(definitions["mulacover_prompt"], "prompt"),
        node_payload(definitions["mulacover_sampling"], "sampling"),
    ]


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["mulacover_token_source"], "token-source"),
        node_payload(definitions["mulacover_training_conditioning"], "conditioning"),
        node_payload(definitions["mulacover_sampling"], "sampling"),
    ]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "source", "source_port": "source", "target": "inference", "target_port": "source"},
        {"source": "prompt", "source_port": "prompt", "target": "inference", "target_port": "prompt"},
        {"source": "sampling", "source_port": "sampler", "target": "inference", "target_port": "sampler"},
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "token-source", "source_port": "token_source", "target": "trainer", "target_port": "token_source"},
        {"source": "conditioning", "source_port": "conditioning", "target": "trainer", "target_port": "conditioning"},
        {"source": "sampling", "source_port": "sampler", "target": "trainer", "target_port": "sampler"},
    ]


def extend_compile_payload(
    payload: dict[str, Any],
    *,
    model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None],
    output_dir: Path,
) -> None:
    model = params(model_node)
    source = params(optional_inputs.get("source"))
    prompt = params(optional_inputs.get("prompt"))
    tokens = params(optional_inputs.get("token_source"))
    conditioning = params(optional_inputs.get("conditioning"))
    sampler = params(optional_inputs.get("sampler"))
    runtime = params(optional_inputs.get("runtime"))
    seed = int(sampler.get("seed", 42))
    eval_updates = {
        "audio_output": str(sampler.get("output_audio") or output_dir / "mulacover.wav"),
    }
    if payload.get("run_mode") == "generate":
        eval_updates["seed"] = seed
    payload.setdefault("eval", {}).update(eval_updates)
    payload.setdefault("trainer", {}).update(
        {
            "auto_download_checkpoints": False,
            "checkpoints_dir": str(model.get("checkpoints_dir", "")),
            "model_variant": MODEL_VARIANT,
        }
    )
    # MuLaCover uses torchtune's output_proj name rather than the common o_proj.
    payload.setdefault("lora", {})["target_modules"] = list(TARGETS)
    payload["mulacover"] = {
        "source_dir": str(model.get("source_dir", "")),
        "checkpoint_root": str(model.get("checkpoints_dir", "")),
        "heartcodec_source_dir": str(model.get("heartcodec_source_dir", "")),
        "heartcodec_encoder_dir": str(model.get("heartcodec_encoder_dir", "")),
        "verify_checksums": bool(model.get("verify_checksums", True)),
        "token_source": str(tokens.get("token_source", "exact")),
        "audio_column": str(tokens.get("audio_column", "audio_path")),
        "audio_tokens_column": str(tokens.get("audio_tokens_column", "audio_tokens_path")),
        "max_training_frames": int(tokens.get("max_training_frames", 512)),
        "conditioning_source": str(conditioning.get("conditioning_source", "midi")),
        "lyrics_column": str(conditioning.get("lyrics_column", "lyrics")),
        "tags_column": str(conditioning.get("tags_column", "tags")),
        "melody_midi_column": str(conditioning.get("melody_midi_column", "melody_midi")),
        "chord_midi_column": str(conditioning.get("chord_midi_column", "chord_midi")),
        "drum_midi_column": str(conditioning.get("drum_midi_column", "")),
        "reference_audio_column": str(conditioning.get("reference_audio_column", "reference_audio")),
        "model_device": str(runtime.get("model_device", "")),
        "codec_device": str(runtime.get("codec_device", "")),
        "qwen_device": str(runtime.get("qwen_device", "")),
        "transcriptor_device": str(runtime.get("transcriptor_device", "")),
        "conditioning_mode": str(source.get("conditioning_mode", "midi")),
        "ref_audio": str(source.get("ref_audio", "")),
        "melody_midi": str(source.get("melody_midi", "")),
        "chord_midi": str(source.get("chord_midi", "")),
        "drum_midi": str(source.get("drum_midi", "")),
        "bpm": source.get("bpm"),
        "lyrics": str(prompt.get("lyrics", "")),
        "tags": str(prompt.get("tags", "")),
        "symbolic_save_dir": str(source.get("symbolic_save_dir", "")),
        "output_audio": str(sampler.get("output_audio") or output_dir / "mulacover.wav"),
        "max_audio_length_ms": int(sampler.get("max_audio_length_ms", 300000)),
        "temperature": float(sampler.get("temperature", 1.0)),
        "topk": int(sampler.get("topk", 250)),
        "cfg_scale": float(sampler.get("cfg_scale", 1.5)),
        "seed": seed,
        "lazy_load": bool(sampler.get("lazy_load", True)),
    }
