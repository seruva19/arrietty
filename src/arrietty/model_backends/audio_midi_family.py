from arrietty.backend_licenses import BACKEND_LICENSES
from arrietty.backend_manifest import BACKEND_MANIFESTS
from arrietty.configs.audio_midi import (
    AUDIO_INPUT, FOLEY_SVC_VARIANTS, MIDI_INPUT, MUSIC_VARIANTS, OPEN_GENERATION_VARIANTS, VARIANTS, VIDEO_INPUT,
    VOCAL_VARIANTS, validate_audio_midi,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


def backend_exports(backend, title):
    model, runtime, trainer, condition = (
        f"model_{backend}", f"runtime_{backend}", f"trainer_{backend}", f"{backend}_condition"
    )
    music = backend in MUSIC_VARIANTS
    foley_svc = backend in FOLEY_SVC_VARIANTS
    vocal = backend in VOCAL_VARIANTS
    open_generation = backend in OPEN_GENERATION_VARIANTS or vocal
    targets = "music_projection" if music else "waveform_projection" if foley_svc else "output_calibration"
    if open_generation:
        targets = "pitch_projection" if backend == "mmt" else "waveform_projection"
    lora = {"target_modules": targets}
    if music or foley_svc or open_generation:
        lora.update(rank=4, alpha=4, dropout=0.0)
    runtime_module = "arrietty.training.music_analysis" if music else "arrietty.training.audio_midi"
    if foley_svc:
        runtime_module = "arrietty.training.foley_svc"
    runtime_entry = "music" if music else "foley_svc" if foley_svc else "audio_midi"
    if open_generation:
        runtime_module, runtime_entry = "arrietty.training.open_generation", "open_generation"
    if vocal:
        runtime_module, runtime_entry = 'arrietty.training.vocal', 'vocal'
    variants = VARIANTS[backend]
    fields = [{"key": "engine", "label": "Engine", "kind": "select", "section": "Runtime",
               "default": "native", "options": ["native"]}]
    for key, label, kind, needed in (
        ("source_audio", "Source WAV", "path", backend in AUDIO_INPUT),
        ("source_video", "Source video", "path", backend in VIDEO_INPUT),
        ("native_runner", "Local native runner (Python)", "path", (foley_svc or open_generation) and not vocal),
        ("native_runner", "Local SoulX training runner (Python)", "path", backend == "soulx_singer"),
        ("midi_path", "Source MIDI", "path", backend in MIDI_INPUT),
        ("soundfont", "SoundFont", "path", backend == "fluidsynth"),
        ("upstream_source", "Upstream source directory", "path", vocal or backend in {
            "apollo", "text2midi", "mt3", "clamp3", "yourmt3_plus", "clearervoice", "flashsr", "scnet", "deformer",
            "foleyworld", "controlfoley", "omniaudio_360", "prismaudio", "vevo_1_5", "step_audio_editx",
            "mimo_audio", "kimi_audio", "moss_soundeffect_v2", "stable_audio_open_small",
            "audio_omni", "open_qwen_music", "openbeats1", "groovamusic", "musicgen_stem", "stage", "qwen3_tts", "voxcpm2",
        }),
        ("native_checkpoint", "Local model checkpoint", "path",
         backend in {
             "apollo", "basic_pitch", "bs_roformer", "text2midi", "clearervoice", "flashsr", "scnet", "deformer",
             "mimi", "xcodec2",
         }
         or music or foley_svc or open_generation),
        ("prompt", "Text prompt", "string", open_generation or backend in VIDEO_INPUT
         or backend in {"text2midi", "sam_audio", "clamp3", "muq", "vevo_1_5", "step_audio_editx"}),
        ("lyrics", "Lyrics", "string", vocal or backend in {"jam_0_5", "vevo_1_5", "step_audio_editx", "open_qwen_music", "openbeats1", "groovamusic", "qwen3_tts", "voxcpm2"}),
        ("reference_audio", "Timbre reference WAV", "path", vocal or backend in {"controlfoley", "vevo_1_5", "qwen3_tts", "voxcpm2"}),
        ("score_path", "Upstream aligned score", "path", backend in {"soulx_singer", "vocalrender"}),
        ("reference_score", "Reference alignment JSON", "path", backend == "soulx_singer"),
        ("codec_path", "Local MOSS Audio Tokenizer", "path", backend == "humaneness_sv"),
        ("native_training_input", "Prepared native training input", "path", backend in {"vocalrender", "humaneness_sv"}),
    ):
        if needed:
            fields.append({"key": key, "label": label, "kind": kind, "section": "Input", "default": ""})
    for field in fields:
        if vocal and field["key"] == "prompt":
            field["default"] = "One solo singer, softly and clearly"
        elif open_generation and field["key"] == "prompt":
            field["default"] = "Soft piano and strings" if backend in {"melodyflow", "jam_0_5", "mmt"} else "Rain on leaves"
        if field["key"] == "lyrics":
            field["default"] = "Dawn is breaking"
    condition_port = {"key": "prompt", "label": "settings", "kind": "prompt", "required": False,
                      "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [backend]}

    def definitions(_root, _defaults):
        return {
            model: model_node_spec(
                node_type=model, title=f"{title} Model", backend=backend, canvas_key=model,
                description=f"Select the {title} variant.", summary_fields=["model_variant"],
                fields=[
                    {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                     "default": variants[0], "options": list(variants)},
                    {"key": "checkpoints_dir", "label": "Local assets", "kind": "path", "section": "Paths",
                     "default": f"checkpoints/{backend}"},
                ],
            ),
            runtime: runtime_node_spec(
                node_type=runtime, title=f"{title} Runtime", backend=backend, canvas_key=runtime,
                description="Configure local execution.",
                fields=runtime_profile_fields(epochs_default=4 if open_generation else 1,
                                              batch_size_default=1, grad_accum_default=1,
                                              auto_download_default=False),
            ),
            condition: policy_node_spec(
                backend=backend, node_type=condition, title=f"{title} Settings",
                description="Set the input and execution engine.", role="prompt_policy", canvas_key=condition,
                output_key="prompt", output_label="settings", output_kind="prompt",
                summary_fields=["engine"], fields=fields,
            ),
            trainer: trainer_node_spec(
                node_type=trainer, title=f"{title} Fit", backend=backend, canvas_key=trainer,
                description="Fit and save a reusable local adapter.",
                runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[condition_port],
            ),
        }

    def extra_nodes(defs, _root):
        return [node_payload(defs[condition], "condition")]

    def edge(target):
        return [{"source": "condition", "source_port": "prompt", "target": target, "target_port": "prompt"}]

    def compile_payload(payload, *, model_node, optional_inputs, output_dir):
        payload["audio_midi"] = params(optional_inputs.get("prompt"))

    return {
        "BACKEND": backend, "GRAPH_NAME": title, "MODEL_NODE_TYPE": model, "RUNTIME_NODE_TYPE": runtime,
        "TRAINER_NODE_TYPE": trainer, "OUTPUT_SUFFIX": f"node-{backend}",
        "NODE_TYPE_ORDER": [model, runtime, condition, trainer],
        "NO_GENERATION_PROMPT": True, "ASSET_DOWNLOAD_DEFAULT": False,
        "ADAPTER_TARGETS": targets, "LORA_OVERRIDES": lora,
        "OPTIMIZER_OVERRIDES": {"learning_rate": 0.03} if open_generation else {},
        "SAMPLE_OVERRIDES": {"sample_every_n_epochs": 1},
        "RUNTIME_FLAGS": {"gradient_checkpointing": False, "num_workers": False},
        "RUNTIME_OVERRIDES": {"device": "cpu", "precision": "fp32"},
        "READINESS": {
            "support": "limited", "gated": BACKEND_LICENSES[backend].gated,
            "non_commercial": BACKEND_LICENSES[backend].non_commercial,
            "note": (
                BACKEND_MANIFESTS[backend].readiness.note
                if backend in BACKEND_MANIFESTS and BACKEND_MANIFESTS[backend].readiness is not None
                else ("Trainable output projection with native engines." if music else
                      "Trainable waveform projection over local native renders." if foley_svc else
                      "Trainable output projection over local native renders." if open_generation else
                      "Native inference and reusable adapter fitting with local assets.")
            ),
            "terms": (
                BACKEND_MANIFESTS[backend].readiness.terms
                if backend in BACKEND_MANIFESTS and BACKEND_MANIFESTS[backend].readiness is not None
                else "See the upstream license and asset access requirements in the model card."
            ),
        },
        "RUNTIME_CONTRACT": {
            "train": ("native", runtime_module, f"train_{runtime_entry}"),
            "generate": ("native", runtime_module, f"generate_{runtime_entry}"),
        },
        "CONFIG_VALIDATOR": validate_audio_midi, "build_node_definitions": definitions,
        "build_template_extra_nodes": extra_nodes, "build_inference_extra_nodes": extra_nodes,
        "build_template_extra_edges": lambda: edge("trainer"),
        "build_inference_extra_edges": lambda: edge("inference"),
        "extend_compile_payload": compile_payload,
    }
