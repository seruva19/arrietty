"""Arrietty first-party YuE inference wrapper.

Optionally loads a PEFT LoRA adapter on top of the YuE Stage-1 base model, merges and
unloads the adapter weights so the result is a plain AutoModelForCausalLM, then
delegates the full stage-1 → stage-2 → xcodec decode → vocoder pipeline to
vendor/YuE/inference/infer.py by monkey-patching its argparse args namespace
and executing it in the same process.

Running as a subprocess keeps GPU memory scoped to a single child process,
matching the pattern used for YuE training (arrietty.training.yue_train).
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Arrietty YuE inference wrapper")
    parser.add_argument("--vendor-repo", required=True, help="Path to the vendor/YuE directory.")
    parser.add_argument("--stage1-model", required=True, help="HF repo id or local path for Stage-1 model.")
    parser.add_argument("--stage2-model", default="m-a-p/YuE-s2-1B-general", help="HF repo id for Stage-2 model.")
    parser.add_argument("--model-variant")
    parser.add_argument("--multilora-stack")
    parser.add_argument("--adapter-path", help="Path to the trained PEFT LoRA adapter directory.")
    parser.add_argument("--cache-dir", default=None, help="HuggingFace cache directory.")
    parser.add_argument("--lyrics-txt", required=True, help="Path to a text file containing the lyrics.")
    parser.add_argument("--genre-txt", required=True, help="Path to a text file containing genre tags.")
    parser.add_argument("--output-dir", required=True, help="Directory where generated audio will be saved.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda-idx", type=int, default=0)
    parser.add_argument("--run-n-segments", type=int, default=2, help="Number of lyric segments to generate.")
    parser.add_argument("--stage2-batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=3000)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--conditioning-mode", choices=("cot", "icl"), required=True)
    parser.add_argument("--audio-prompt-path", default=None, help="Mixed reference audio for YuE ICL.")
    parser.add_argument("--prompt-start-time", type=float, default=0.0)
    parser.add_argument("--prompt-end-time", type=float, default=30.0)
    parser.add_argument("--phase-offload-mode", choices=("none", "cpu"), default="none")
    return parser


def _merge_adapter(stage1_model: str, adapter_path: str | None, cache_dir: str | None, stack=None, variant=None):
    """Load the base Stage-1 model, overlay the PEFT adapter, merge and return."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    # Try to determine if flash-attn is available; fall back gracefully to SDPA.
    attn_impl = "sdpa"
    try:
        import flash_attn  # noqa: F401
        attn_impl = "flash_attention_2"
    except ImportError:
        pass

    base = AutoModelForCausalLM.from_pretrained(
        stage1_model,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        cache_dir=cache_dir or None,
    )
    from arrietty.training import music_ar

    if music_ar.native_file(adapter_path):
        music_ar.merge_one(base, "yue", adapter_path, variant=variant)
    elif adapter_path:
        base = PeftModel.from_pretrained(base, adapter_path).merge_and_unload()
    return music_ar.merge(base, "yue", stack, variant) if stack else base


def _bootstrap_vendor(vendor_repo: Path) -> None:
    """Add vendor/YuE/inference and its xcodec sub-path to sys.path."""
    infer_dir = vendor_repo / "inference"
    xcodec_dir = infer_dir / "xcodec_mini_infer"
    xcodec_dac_dir = xcodec_dir / "descriptaudiocodec"
    for p in (str(infer_dir), str(xcodec_dir), str(xcodec_dac_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _validate_audio_prompt(path: Path, start: float, end: float) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"YuE reference audio does not exist: {path}")
    if not (math.isfinite(start) and math.isfinite(end * 50) and 0 <= start < end and int(start * 50) < int(end * 50)):
        raise ValueError("YuE reference window must be finite, non-negative, and contain at least one codec frame")

    import torchaudio

    waveform, sample_rate = torchaudio.load(str(path))
    if sample_rate <= 0 or end > waveform.shape[-1] / sample_rate:
        raise ValueError(f"YuE reference end time {end} exceeds the audio duration for {path}")


def _reference_vendor_args(path: str, start: float, end: float) -> list[str]:
    return [
        "--use_audio_prompt", "--audio_prompt_path", str(Path(path).resolve()),
        "--prompt_start_time", str(start), "--prompt_end_time", str(end),
    ]


def _portable_vendor_source(source: str, *, phase_offload_mode: str = "cpu") -> str:
    """Apply narrowly scoped compatibility fixes to the upstream script."""
    marker = 'attn_implementation="flash_attention_2"'
    if marker not in source:
        raise RuntimeError("YuE inference source no longer contains the expected attention setting.")
    # Use PyTorch's fused SDPA kernels without an additional attention package.
    source = source.replace(marker, 'attn_implementation="sdpa"')
    # Keep both stages eager as the teacher-forcing prompt changes between calls.
    for compiled, plain in (("model = torch.compile(model)", "model = model"),
                            ("model_stage2 = torch.compile(model_stage2)", "model_stage2 = model_stage2")):
        if compiled not in source:
            raise RuntimeError("YuE inference source no longer contains the expected torch.compile call.")
        source = source.replace(compiled, plain)
    # Release unused allocator blocks between Stage-2 generation calls to bound
    # reserved memory as the teacher-forcing prompt grows.
    loop_tail = "        prompt_ids = stage2_output"
    if source.count(loop_tail) != 1:
        raise RuntimeError("YuE inference source no longer contains the expected Stage-2 loop tail.")
    source = source.replace(
        loop_tail,
        loop_tail + "\n        del stage2_output\n        torch.cuda.empty_cache()",
    )
    if phase_offload_mode == "cpu":
        # Force a GC pass before releasing cached segments so tensors held by
        # reference cycles are collected first.
        offload_block = "    model.cpu()\n    del model\n    torch.cuda.empty_cache()"
        if offload_block not in source:
            raise RuntimeError("YuE inference source no longer contains the expected Stage-1 offload block.")
        source = source.replace(
            offload_block,
            "    model.cpu()\n    del model\n    import gc\n    gc.collect()\n    torch.cuda.empty_cache()",
        )
        # Release Stage-2 (and its allocator residue) before the codec decode.
        stage2_done = "print('Stage 2 DONE.\\n')"
        if stage2_done not in source:
            raise RuntimeError("YuE inference source no longer contains the expected Stage-2 completion marker.")
        source = source.replace(
            stage2_done,
            stage2_done + "\ndel model_stage2\nimport gc\ngc.collect()\ntorch.cuda.empty_cache()",
        )
    segment_bound = "run_n_segments = min(args.run_n_segments+1, len(lyrics))"
    if segment_bound not in source:
        raise RuntimeError("YuE inference source no longer contains the expected segment bound.")
    source = source.replace(
        segment_bound,
        "run_n_segments = min(args.run_n_segments + 1, len(prompt_texts))",
    )
    duration_floor = "output_duration = prompt.shape[-1] // 50 // 6 * 6"
    if duration_floor not in source:
        raise RuntimeError("YuE inference source no longer contains the expected Stage-2 duration calculation.")
    # A short Stage-1 sample can contain fewer than six seconds of valid codec
    # frames. The upstream floor then produces a zero-sized Stage-2 prompt.
    source = source.replace(duration_floor, "output_duration = max(6, prompt.shape[-1] // 50 // 6 * 6)")
    ending_check = "if output_duration*50 != prompt.shape[-1]:"
    if ending_check not in source:
        raise RuntimeError("YuE inference source no longer contains the expected Stage-2 ending check.")
    # For the short-input case output_duration is deliberately rounded above
    # the available frames, so there is no remainder to decode.
    return source.replace(ending_check, "if output_duration * 50 < prompt.shape[-1]:")


def _checked_reference_source(source: str) -> str:
    marker = "                audio_prompt_codec = code_ids[int(args.prompt_start_time *50): int(args.prompt_end_time *50)] # 50 is tps of xcodec"
    if source.count(marker) != 1:
        raise RuntimeError("YuE inference source no longer contains the expected mixed-reference slice.")
    return source.replace(
        marker,
        marker + "\n                expected_prompt_frames = int(args.prompt_end_time * 50) - int(args.prompt_start_time * 50)"
        + "\n                if len(audio_prompt_codec) != expected_prompt_frames:"
        + "\n                    raise ValueError('YuE reference window exceeds the encoded audio frames')",
    )


def main() -> None:
    args = build_parser().parse_args()

    if args.conditioning_mode == "icl" and not args.audio_prompt_path:
        raise ValueError("YuE ICL generation requires --audio-prompt-path")
    if args.conditioning_mode == "cot" and args.audio_prompt_path:
        raise ValueError("YuE reference audio requires --conditioning-mode icl")
    if args.audio_prompt_path:
        _validate_audio_prompt(Path(args.audio_prompt_path), args.prompt_start_time, args.prompt_end_time)

    vendor_repo = Path(args.vendor_repo).resolve()
    if not vendor_repo.exists():
        raise FileNotFoundError(f"YuE vendor repo does not exist: {vendor_repo}")

    infer_script = vendor_repo / "inference" / "infer.py"
    if not infer_script.exists():
        raise FileNotFoundError(
            f"YuE inference script not found at {infer_script}. "
            "Ensure vendor/YuE/inference/infer.py is present."
        )

    xcodec_dir = vendor_repo / "inference" / "xcodec_mini_infer"
    if not xcodec_dir.exists():
        raise FileNotFoundError(
            f"xcodec_mini_infer directory not found at {xcodec_dir}. "
            "Download it with: python scripts/fetch_vendor_assets.py --only xcodec"
        )

    stack = None
    if args.multilora_stack:
        import json
        from arrietty.configs.music_policies import music_policies

        stack = music_policies({"multilora_stack": json.loads(args.multilora_stack)}, Path.cwd())["multilora_stack"]
    adapter_path = Path(args.adapter_path).resolve() if args.adapter_path else None
    if adapter_path and not adapter_path.exists():
        raise FileNotFoundError(f"PEFT adapter directory does not exist: {adapter_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    merged_dir = None
    if adapter_path or stack:
        # Merge the LoRA adapter into the base model.
        merged_model = _merge_adapter(
            stage1_model=args.stage1_model,
            adapter_path=str(adapter_path) if adapter_path else None,
            **({"stack": stack, "variant": args.model_variant} if stack else {}),
            cache_dir=args.cache_dir,
        )

        # Materialize the merged Stage-1 model for infer.py's local-path input.
        # Use the configured temporary storage independently of the output directory.
        merged_dir = Path(tempfile.mkdtemp(prefix="yue-merged-stage1-"))
        merged_model.save_pretrained(str(merged_dir))
        del merged_model

        import torch
        torch.cuda.empty_cache()

    # Now run the vendor infer.py via exec, overriding sys.argv so it picks
    # up the merged model and our inference parameters.
    _bootstrap_vendor(vendor_repo)

    # xcodec default paths (relative to xcodec_mini_infer, which is in sys.path).
    basic_model_config = str(xcodec_dir / "final_ckpt" / "config.yaml")
    resume_path = str(xcodec_dir / "final_ckpt" / "ckpt_00360000.pth")
    config_path = str(xcodec_dir / "decoders" / "config.yaml")
    vocal_decoder_path = str(xcodec_dir / "decoders" / "decoder_131000.pth")
    inst_decoder_path = str(xcodec_dir / "decoders" / "decoder_151000.pth")

    # Replace sys.argv so infer.py's top-level argparse call gets our args.
    sys.argv = [
        str(infer_script),
        "--stage1_model", str(merged_dir) if merged_dir else args.stage1_model,
        "--stage2_model", args.stage2_model,
        "--genre_txt", args.genre_txt,
        "--lyrics_txt", args.lyrics_txt,
        "--output_dir", str(output_dir),
        "--seed", str(args.seed),
        "--cuda_idx", str(args.cuda_idx),
        "--run_n_segments", str(args.run_n_segments),
        "--stage2_batch_size", str(args.stage2_batch_size),
        "--max_new_tokens", str(args.max_new_tokens),
        "--repetition_penalty", str(args.repetition_penalty),
        "--basic_model_config", basic_model_config,
        "--resume_path", resume_path,
        "--config_path", config_path,
        "--vocal_decoder_path", vocal_decoder_path,
        "--inst_decoder_path", inst_decoder_path,
    ]
    if args.audio_prompt_path:
        sys.argv.extend(_reference_vendor_args(args.audio_prompt_path, args.prompt_start_time, args.prompt_end_time))

    previous_cwd = os.getcwd()
    os.chdir(str(vendor_repo / "inference"))
    try:
        with open(str(infer_script), "r", encoding="utf-8") as fh:
            source = _portable_vendor_source(fh.read(), phase_offload_mode=args.phase_offload_mode)
        if args.phase_offload_mode == "cpu":
            print("[optimization] YuE phase CPU offload active (Stage-1 -> CPU/GC -> Stage-2 -> GC -> Codec).", flush=True)
        if args.audio_prompt_path:
            source = _checked_reference_source(source)
        exec(compile(source, str(infer_script), "exec"), {"__name__": "__main__", "__file__": str(infer_script)})  # noqa: S102
    finally:
        os.chdir(previous_cwd)
        if merged_dir is not None:
            shutil.rmtree(merged_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
