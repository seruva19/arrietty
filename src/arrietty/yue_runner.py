from __future__ import annotations

from pathlib import Path
import re

from arrietty.checkpoints import expected_variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.configs.music import validate_yue_reference
from arrietty.runtime_entry import runtime_entry_path
from arrietty.runtime_python import python_executable


def default_yue_jsonl_path(run_dir: Path) -> Path:
    return run_dir / "yue" / "jsonl" / "dataset.jsonl"


def default_yue_model_cache_dir(checkpoints_dir: Path) -> Path:
    return checkpoints_dir / ".hf-cache"


# Maps trainer.model_variant to the HuggingFace Stage-1 model identifier.
# Stage-2 is always the general upsampler.
_STAGE1_MODEL_IDS: dict[str, str] = {
    "en_cot": "m-a-p/YuE-s1-7B-anneal-en-cot",
    "en_icl": "m-a-p/YuE-s1-7B-anneal-en-icl",
    "jp_kr_cot": "m-a-p/YuE-s1-7B-anneal-jp-kr-cot",
    "jp_kr_icl": "m-a-p/YuE-s1-7B-anneal-jp-kr-icl",
    "zh_cot": "m-a-p/YuE-s1-7B-anneal-zh-cot",
    "zh_icl": "m-a-p/YuE-s1-7B-anneal-zh-icl",
    # Legacy aliases accepted by _validate_yue; fall back to the English CoT base.
    "yue_base": "m-a-p/YuE-s1-7B-anneal-en-cot",
    "yue_large": "m-a-p/YuE-s1-7B-anneal-en-cot",
}
_STAGE2_MODEL_ID = "m-a-p/YuE-s2-1B-general"
_STAGE2_VARIANT_DIR = "YuE-s2-1B-general"


def build_yue_generate_commands(config: RunConfig, *, run_dir: Path) -> list[list[str]]:
    """Return the subprocess argv list(s) that run YuE generation with an optional LoRA adapter.

    vendor/YuE/inference/infer.py has no built-in LoRA/PEFT loading support
    (it calls AutoModelForCausalLM.from_pretrained directly with no adapter merging).
    Generation is therefore delegated to the first-party arrietty.training.yue_infer
    module, which loads the PEFT adapter on top of the base model before running
    the same stage-1 → stage-2 → xcodec decode → vocoder pipeline.

    Raises ConfigError if required eval inputs are not set.
    """
    stack = getattr(config, "multilora_stack", None)
    if not config.eval.lyrics.strip():
        raise ConfigError("eval.lyrics must not be empty for YuE generation")
    if not re.search(r"(?m)^\[(verse|chorus|intro|outro|bridge|inst)\]\s*$", config.eval.lyrics, re.IGNORECASE):
        raise ConfigError("YuE lyrics must contain section headers such as [verse] or [chorus].")
    if config.trainer.vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for YuE generation")
    use_reference = config.trainer.model_variant.endswith("_icl") or config.yue.preprocess_mode == "icl_cot"
    if use_reference:
        validate_yue_reference(config.yue)

    output_dir = run_dir / (str(config.eval.audio_output) if config.eval.audio_output else "eval")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write lyrics and genre to files in the output dir so infer.py / yue_infer
    # can read them.  These paths are passed as CLI args.
    lyrics_file = output_dir / "lyrics.txt"
    genre_file = output_dir / "genre.txt"
    lyrics_file.write_text(config.eval.lyrics, encoding="utf-8")
    genre_file.write_text(config.eval.style_prompt or "", encoding="utf-8")

    local_stage1 = expected_variant_dir(
        config.trainer.checkpoints_dir,
        config.trainer.model_variant,
        backend="yue",
    )
    stage1_model = (
        str(local_stage1)
        if (local_stage1 / "config.json").is_file()
        else config.trainer.base_model
        or _STAGE1_MODEL_IDS.get(config.trainer.model_variant, _STAGE1_MODEL_IDS["en_cot"])
    )
    local_stage2 = Path(config.trainer.checkpoints_dir) / _STAGE2_VARIANT_DIR
    stage2_model = str(local_stage2) if (local_stage2 / "config.json").is_file() else _STAGE2_MODEL_ID
    cache_dir = str(config.yue.model_cache_dir or default_yue_model_cache_dir(config.trainer.checkpoints_dir))

    # Derive cuda_idx from the device string ("cuda:0" → 0, "cuda" → 0, "cpu" → 0).
    device = config.trainer.device or "cuda"
    cuda_idx = 0
    if ":" in device:
        try:
            cuda_idx = int(device.split(":", 1)[1])
        except ValueError:
            cuda_idx = 0

    # Map duration to the nearest approximate 30-second lyric segment, with a minimum of one,
    # and bound Stage-1 generation tokens proportionally (50fps x 2 tracks = 100 tokens/sec,
    # floored at 600 tokens = 6s to match Stage-2's 6-second floor).
    run_n_segments = max(1, round(config.eval.duration_seconds / 30.0))
    max_new_tokens = max(600, min(3000, int(round(config.eval.duration_seconds * 100.0))))

    command = [
        python_executable(),
        str(runtime_entry_path()),
        "yue-infer",
        "--vendor-repo",
        str(config.trainer.vendor_repo),
        "--stage1-model",
        stage1_model,
        "--stage2-model",
        stage2_model,
        *(["--adapter-path", str(config.eval.adapter_path)] if config.eval.adapter_path else []),
        "--cache-dir",
        cache_dir,
        "--lyrics-txt",
        str(lyrics_file),
        "--genre-txt",
        str(genre_file),
        "--output-dir",
        str(output_dir),
        "--seed",
        str(config.eval.seed),
        "--cuda-idx",
        str(cuda_idx),
        "--run-n-segments",
        str(run_n_segments),
        "--max-new-tokens",
        str(max_new_tokens),
        "--conditioning-mode",
        "icl" if use_reference else "cot",
    ]
    if stack and stack.multilora_slots:
        from dataclasses import asdict
        import json

        command.extend(["--model-variant", config.trainer.model_variant, "--multilora-stack", json.dumps(asdict(stack), default=str)])
    if getattr(config.trainer, "phase_offload_mode", "none") != "none":
        command.extend(["--phase-offload-mode", str(config.trainer.phase_offload_mode)])
    if use_reference:
        command.extend([
            "--audio-prompt-path", str(config.yue.audio_prompt_path.resolve()),
            "--prompt-start-time", str(config.yue.prompt_start_time),
            "--prompt-end-time", str(config.yue.prompt_end_time),
        ])
    return [command]
