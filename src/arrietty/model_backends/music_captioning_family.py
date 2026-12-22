from arrietty.backend_manifest import BACKEND_MANIFESTS
from arrietty.configs.music_captioning import (
    MODELS, PRECISIONS, STRUCTURE_ANNOTATORS, validate_music_captioning, window_defaults,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


def backend_exports(backend, title):
    model, runtime, trainer, condition = (f"model_{backend}", f"runtime_{backend}",
                                          f"trainer_{backend}", f"{backend}_condition")
    variants = list(MODELS[backend])
    window = window_defaults(backend)
    fields = [
        {"key": "engine", "label": "Engine", "kind": "select", "default": "cpu", "options": ["cpu", "native"]},
        {"key": "source_audio", "label": "Audio file or folder", "kind": "path", "default": ""},
        {"key": "native_checkpoint", "label": "Local model directory", "kind": "path", "default": ""},
    ]
    if backend != "songformer":
        fields.append({"key": "precision", "label": "Native precision", "kind": "select", "default": "bf16",
                       "options": list(PRECISIONS)})
    if backend not in STRUCTURE_ANNOTATORS:
        fields.extend([
            {"key": "window_sec", "label": "Window (seconds)", "kind": "number", "default": window["window_sec"]},
            {"key": "hop_sec", "label": "Hop (seconds)", "kind": "number", "default": window["hop_sec"]},
            {"key": "full_song_mode", "label": "Full song", "kind": "boolean", "default": window["full_song_mode"]},
        ])
    if backend == "musilingo":
        fields.append({"key": "question", "label": "Music question (optional)", "kind": "text", "default": ""})
    condition_port = {"key": "prompt", "label": "settings", "kind": "prompt", "required": False,
                      "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [backend]}

    def definitions(_root, _defaults):
        return {
            model: model_node_spec(
                node_type=model, title=f"{title} Model", backend=backend, canvas_key=model,
                description=f"Select the {title} checkpoint.", summary_fields=["model_variant"],
                fields=[
                    {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                     "default": variants[0], "options": variants},
                    {"key": "checkpoints_dir", "label": "Local assets", "kind": "path", "section": "Paths",
                     "default": f"checkpoints/{backend}"},
                ],
            ),
            runtime: runtime_node_spec(
                node_type=runtime, title=f"{title} Runtime", backend=backend, canvas_key=runtime,
                description="Configure captioning and adapter training.",
                fields=runtime_profile_fields(epochs_default=4, batch_size_default=1, grad_accum_default=1,
                                              auto_download_default=False),
            ),
            condition: {**policy_node_spec(
                backend=backend, node_type=condition, title=f"{title} Settings", canvas_key=condition,
                description="Choose the audio source, precision and windowing.", role="prompt_policy",
                output_key="prompt", output_label="settings", output_kind="prompt",
                summary_fields=["engine", "source_audio"], fields=fields,
            ), "setup_fields": [field["key"] for field in fields[3:]]},
            trainer: trainer_node_spec(
                node_type=trainer, title=f"{title} Fit", backend=backend, canvas_key=trainer,
                description="Fit and save a music captioning adapter.",
                runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[condition_port],
            ),
        }

    def extra_nodes(defs, _root):
        return [node_payload(defs[condition], "condition")]

    def edge(target):
        return [{"source": "condition", "source_port": "prompt", "target": target, "target_port": "prompt"}]

    def compile_payload(payload, *, model_node, optional_inputs, output_dir):
        payload["music_captioning"] = params(optional_inputs.get("prompt"))
        payload.setdefault("quality", {})["audio_fail_run"] = False

    module = "arrietty.training.music_captioning"
    return {
        "BACKEND": backend, "GRAPH_NAME": title, "MODEL_NODE_TYPE": model, "RUNTIME_NODE_TYPE": runtime,
        "TRAINER_NODE_TYPE": trainer, "OUTPUT_SUFFIX": f"node-{backend}",
        "NODE_TYPE_ORDER": [model, runtime, condition, trainer],
        "NO_GENERATION_PROMPT": True, "SYMBOLIC_DATA_ONLY": True, "DATASET_MANIFEST_INPUT": True,
        "ASSET_DOWNLOAD_DEFAULT": False,
        "ADAPTER_TARGETS": "q_proj,k_proj,v_proj,o_proj",
        "LORA_OVERRIDES": {"rank": 4, "alpha": 4, "dropout": 0.0},
        "OPTIMIZER_OVERRIDES": {"learning_rate": 0.02},
        "OPTIMIZATION_CAPABILITIES": {"frozen_int8": True, "frozen_nf4": True,
                                      "frozen_quantization_modes": ("train", "generate"),
                                      "gradient_checkpointing": backend != "songformer",
                                      "transformer_block_swap_modes": ("train", "generate")},
        "SAMPLE_OVERRIDES": {"sample_every_n_epochs": 1},
        "RUNTIME_FLAGS": {"gradient_checkpointing": False, "num_workers": False},
        "RUNTIME_OVERRIDES": {"device": "cpu", "precision": "fp32"},
        "READINESS": {
            "support": "limited", "gated": backend == "music_flamingo",
            "non_commercial": backend in {
                "music_flamingo", "audio_flamingo_3", "tempo_rl_music", "sonicverse", "musilingo", "songprep",
            },
            "note": (
                BACKEND_MANIFESTS[backend].readiness.note
                if backend in BACKEND_MANIFESTS and BACKEND_MANIFESTS[backend].readiness is not None
                else ("CPU projection and local native structure annotation with trainable heads."
                      if backend == "songformer" else "CPU projection and local native music annotation with PEFT adapters.")
            ),
            "terms": {
                "acestep_captioner": "MIT model terms; component and training-data terms apply separately.",
                "moss_music": "Apache-2.0 model terms; component and training-data terms apply separately.",
                "mufun": "Apache-2.0 model terms; the required Whisper component and training data have separate terms.",
                "music_flamingo": "NVIDIA OneWay Noncommercial model terms; Qwen Research License applies to portions of dataset generation.",
                "audio_flamingo_3": "NVIDIA OneWay Noncommercial model terms (ungated Hugging Face release).",
                "qwen3_omni_30b": "Apache-2.0 model weights and code (Qwen3-Omni-30B-A3B-Captioner, ungated).",
                "laion_music_whisper": "Apache-2.0 for Music-Whisper and CC-BY-4.0 for Vocal Music Whisper.",
                "sonicverse": 'Apache-2.0 SonicVerse release; required MERT-v1-95M weights are CC-BY-NC 4.0.',
                "futga": 'Apache-2.0 FUTGA release; the required Vicuna 7B v1.5 base uses the Llama 2 Community License.',
                "blap": 'MIT upstream BLAP license; CLAP and Flan-T5 component terms apply separately.',
                "lp_music_caps": 'MIT model weights; original upstream code is CC-BY-NC 4.0.',
                "musilingo": 'CC-BY-4.0 MusiLingo release. Its MERT-v1-330M encoder is CC-BY-NC-4.0. '
                             'The Vicuna-7B v0 decoder and its LLaMA base carry separate terms.',
                "songprep": 'Custom Tencent SongPrep license permits academic use only and excludes commercial and production use.',
                "songformer": 'CC-BY-4.0 SongFormer release.',
                "tempo_rl_music": "NVIDIA research-only terms for non-commercial academic research.",
            }[backend],
        },
        "RUNTIME_CONTRACT": {
            "train": ("native", module, "train_music_captioning"),
            "generate": ("native", module, "generate_music_captioning"),
        },
        "CONFIG_VALIDATOR": validate_music_captioning, "build_node_definitions": definitions,
        "build_template_extra_nodes": extra_nodes, "build_inference_extra_nodes": extra_nodes,
        "build_template_extra_edges": lambda: edge("trainer"),
        "build_inference_extra_edges": lambda: edge("inference"),
        "extend_compile_payload": compile_payload,
    }
