"""Drive the GUI dispatch chain headlessly for one backend.

Generates the backend's DEFAULT template graph (the exact scaffold the GUI shows),
patches only what a user would edit in the GUI (dataset manifest, checkpoint root,
output dir, run length), then compiles and materializes it into a RunConfig YAML —
ready for `python -m arrietty train --config <yaml>`. Faithful to the GUI path:
template -> compile_graph_spec -> materialize_graph_run; no hand-written configs.

Usage:
  PYTHONPATH=src python scripts/run_graph_backend.py <backend>
      [--dataset CSV] [--ckpt-root DIR] [--output-dir DIR]
      [--epochs N] [--max-duration SECS] [--sample-epochs N] [--no-materialize]

Prints the materialized YAML path on the last line (RUN_CONFIG=<path>).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def patch_params(graph: dict[str, Any], args: argparse.Namespace) -> None:
    relocate = None
    if args.ckpt_root:
        from arrietty.model_backends.registry import get_backend_module

        relocate = getattr(get_backend_module(args.backend), "relocate_checkpoint_params", None)
    for node in graph.get("nodes", []):
        params = node.get("params")
        if not isinstance(params, dict):
            continue
        if args.dataset and "manifest_csv" in params:
            params["manifest_csv"] = args.dataset
        if args.ckpt_root and "checkpoints_dir" in params:
            params["checkpoints_dir"] = args.ckpt_root
            # heartlib's bridge default is derived from the project-root checkpoints dir at
            # template-build time; keep it consistent with a relocated checkpoint root.
            if "bridge_path" in params:
                params["bridge_path"] = str(Path(args.ckpt_root) / "bridge_conv" / "bridge.pt")
        if args.variant and "model_variant" in params:
            params["model_variant"] = args.variant
        if relocate is not None:
            relocate(params, Path(args.ckpt_root))
        if args.output_dir and "output_dir" in params:
            params["output_dir"] = args.output_dir
        if args.epochs is not None and "epochs" in params:
            params["epochs"] = args.epochs
        if args.max_duration is not None and "max_duration" in params:
            params["max_duration"] = args.max_duration
        if args.max_duration is not None and "max_secs" in params:
            params["max_secs"] = args.max_duration
        if args.sample_epochs is not None and "sample_every_n_epochs" in params:
            params["sample_every_n_epochs"] = args.sample_epochs
        if args.adapter and node.get("type") == "checkpoint_index":
            params["selected_checkpoint_path"] = args.adapter
        if args.audio_output and "audio_output" in params:
            params["audio_output"] = args.audio_output
        if args.prompt and "style_prompt" in params:
            params["style_prompt"] = args.prompt
        if args.reference_audio and "reference_audio_path" in params:
            params["reference_audio_path"] = args.reference_audio
        if args.duration is not None and "duration_seconds" in params:
            params["duration_seconds"] = args.duration
        if args.frozen_int8 and node.get("type") == "frozen_model_quantization":
            params["mode"] = "int8"
        if args.precompute and node.get("type") == "precompute_cache":
            params["vae_latents"] = True
            params["conditioning_embeddings"] = True
        for argument, key in ((args.ae_checkpoint, "ae_checkpoint_path"), (args.base_checkpoint, "base_checkpoint_path"), (args.vocoder, "vocoder_path")):
            if argument and key in params:
                params[key] = argument
        if args.steps is not None:
            if "steps" in params:
                params["steps"] = args.steps
            if "inference_steps" in params:
                params["inference_steps"] = args.steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend")
    parser.add_argument("--mode", choices=("train", "generate"), default="train")
    parser.add_argument("--dataset")
    parser.add_argument("--ckpt-root")
    parser.add_argument("--variant", help="Override the model node's selectable checkpoint variant.")
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-duration", type=float)
    parser.add_argument("--sample-epochs", type=int)
    parser.add_argument("--adapter")
    parser.add_argument("--audio-output")
    parser.add_argument("--prompt")
    parser.add_argument("--reference-audio")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--frozen-int8", action="store_true")
    parser.add_argument("--precompute", action="store_true")
    parser.add_argument("--ae-checkpoint")
    parser.add_argument("--base-checkpoint")
    parser.add_argument("--vocoder")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--no-materialize", action="store_true")
    args = parser.parse_args()

    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_storage import materialize_graph_run
    from arrietty.graph_templates import _inference_template_graph, _template_graph

    root = Path(__file__).resolve().parent.parent
    graph = _template_graph(root, args.backend) if args.mode == "train" else _inference_template_graph(root, args.backend)
    patch_params(graph, args)
    compiled = compile_graph_spec(graph, root)
    trainer = compiled.config.trainer
    print(f"backend={trainer.backend} variant={trainer.model_variant}")
    print(f"checkpoints_dir={trainer.checkpoints_dir}")
    print(f"vendor_repo={trainer.vendor_repo}")
    if args.no_materialize:
        print("RUN_CONFIG=<not materialized>")
        return
    config_path, graph_path = materialize_graph_run(compiled, root)
    print(f"graph_snapshot={graph_path}")
    print(f"RUN_CONFIG={config_path}")


if __name__ == "__main__":
    main()
