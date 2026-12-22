"""YuE2 base or adapter-backed generation using the released planner and decoder."""
from __future__ import annotations

import json
import math
from pathlib import Path

from arrietty.training import music_ar
from arrietty.config import ConfigError
from arrietty.training.yue2_runtime import (
    adapter_branch, adapter_metadata, adapter_path, import_runtime, model_paths, realaudio_assets,
    resolve_adapter_components, runtime_identity, verify_adapter_identities,
)


def _text_latents(pipe, plan, frames, seed, steps):
    import torch
    from yue2.nar import CachedNAR, Chunk, _offload_ar

    model = pipe._load_model(for_nar=True)
    size = model.config.max_position_embeddings - len(plan.prefix) - 2
    if size < 1:
        raise ConfigError("YuE2 text/score prefix leaves no acoustic context")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((frames, 64), generator=generator)
    chunks = []
    for start in range(0, frames, size):
        chunk = Chunk(plan.prefix, noise[start:start + size], nar_cond_end=len(plan.prefix))
        engine = CachedNAR(model, chunk)
        try:
            with _offload_ar(model, getattr(pipe, "offload_ar", False)):
                chunks.append(engine.solve(steps=steps))
        finally:
            engine.close()
    return torch.cat(chunks).numpy()


def resolve_companion(config, metadata):
    """Decide whether generation merges the NAR companion, checking the adapter's record."""
    choice = str(getattr(config.yue2, "nar_companion", "none") or "none")
    saved = metadata.get("nar_companion") or None
    trained_with = bool(saved and saved.get("applied_in_training"))
    if trained_with and choice == "none":
        required = saved.get("name", "mothersuperior-v4")
        raise ConfigError(f"This YuE2 adapter was trained on top of the NAR companion; set yue2.nar_companion: {required}")
    if choice == "none":
        return None
    from arrietty.training.yue2_companion import companion_identity

    path = realaudio_assets(config, ["companion"])["companion"]
    identity = companion_identity(path, applied_in_training=trained_with, name=choice)
    if trained_with and saved.get("sha256") != identity["sha256"]:
        raise ConfigError("The provisioned YuE2 NAR companion differs from the one this adapter was trained with")
    return path, identity


def _generation_components(config):
    """Resolve bundle, legacy, and explicit per-branch generation paths."""
    legacy = config.eval.adapter_path
    explicit = {
        "ar": getattr(config.eval, "ar_adapter_path", None),
        "nar": getattr(config.eval, "nar_adapter_path", None),
    }
    components = []
    root_metadata = None
    if legacy is not None:
        root_metadata = adapter_metadata(legacy)
        if root_metadata.get("adapter_kind") == "paired":
            components = resolve_adapter_components(legacy)
        else:
            components = [(
                adapter_branch(root_metadata), adapter_path(legacy), root_metadata,
            )]
    for branch in ("ar", "nar"):
        path = explicit[branch]
        if path is None:
            continue
        resolved = adapter_path(path)
        metadata = adapter_metadata(resolved)
        if adapter_branch(metadata) != branch:
            raise ConfigError(f"YuE2 {branch.upper()} adapter path targets the wrong branch")
        if any(item[0] == "joint" for item in components):
            raise ConfigError("YuE2 legacy joint adapters cannot be combined with branch overrides")
        components = [item for item in components if item[0] != branch]
        components.append((branch, resolved, metadata))
    if not components and not music_ar.has_stack(config):
        raise ConfigError("YuE2 adapter generation requires an adapter path")
    order = {"ar": 0, "nar": 1, "joint": 2}
    components.sort(key=lambda item: order[item[0]])
    return components, root_metadata


def _merge_scaled_adapter(base, path, scale, variant=None):
    """Merge one PEFT adapter at an independent multiplier."""
    if not math.isfinite(scale) or scale < 0:
        raise ConfigError("YuE2 adapter scales must be finite and non-negative")
    if scale == 0:
        return base
    if music_ar.native_file(path):
        return music_ar.merge_one(base, "yue2", path, scale, variant).eval()
    if (Path(path) / "lora.safetensors").is_file():
        from arrietty.training.yue2_runtime import apply_flat_adapter

        merged, _count = apply_flat_adapter(base, path, scale)
        return merged.eval()
    adapter_config = Path(path) / "adapter_config.json"
    if scale != 1 and adapter_config.is_file():
        try:
            saved_config = json.loads(adapter_config.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise ConfigError("Invalid YuE2 PEFT adapter_config.json") from exc
        if saved_config.get("modules_to_save"):
            raise ConfigError(
                "Legacy YuE2 adapters with full saved projection modules only support scale 0 or 1"
            )
    from peft import PeftModel

    adapted = PeftModel.from_pretrained(base, str(path))
    if scale != 1:
        scaled = 0
        for module in adapted.modules():
            scale_layer = getattr(module, "scale_layer", None)
            if callable(scale_layer):
                scale_layer(scale)
                scaled += 1
        if scaled == 0:
            raise ConfigError("Installed PEFT runtime cannot scale YuE2 LoRA adapters")
    return adapted.merge_and_unload().eval()


def generate(config, *, run_dir: Path, log_event, update_metrics):
    generation_mode = str(getattr(config.yue2, "generation_mode", "adapter") or "adapter")
    if generation_mode not in {"adapter", "base"}:
        raise ConfigError("yue2.generation_mode must be adapter or base")
    explicit_paths = (
        getattr(config.eval, "ar_adapter_path", None),
        getattr(config.eval, "nar_adapter_path", None),
    )
    if generation_mode == "base":
        if config.eval.adapter_path is not None or any(explicit_paths) or music_ar.has_stack(config):
            raise ConfigError(
                "YuE2 base generation must not set eval.adapter_path or branch adapter paths"
            )
        if str(getattr(config.yue2, "nar_companion", "none") or "none") != "none":
            raise ConfigError("YuE2 base generation requires yue2.nar_companion=none")
    elif config.eval.adapter_path is None and not any(explicit_paths) and not music_ar.has_stack(config):
        raise ConfigError("YuE2 adapter generation requires an adapter path")

    import numpy as np
    import soundfile as sf
    import torch
    from arrietty.training.model_optimization import apply_model_optimization, phase_cpu_offload_enabled

    import_runtime(config)
    from yue2 import YuE2Pipeline
    from yue2.protocol import GenerationConfig

    stacked = []
    if generation_mode == "base":
        components = []
        metadata = None
        # Released YuE2 samples semantic codec tokens before acoustic synthesis.
        # Text-conditioned NAR is available only to adapters that declare it in metadata.
        conditioning = "semantic"
        companion = None
        runtime_sha256 = None
    else:
        components, metadata = _generation_components(config)
        if music_ar.has_stack(config):
            for slot in config.multilora_stack.multilora_slots:
                path = adapter_path(slot.adapter_path)
                info = adapter_metadata(path)
                stacked.append((adapter_branch(info), path, info))
        checked = components + stacked
        runtime_sha256 = runtime_identity(config)
        conditionings = {component[2].get("conditioning") for component in checked}
        if not conditionings <= {"text", "semantic"} or len(conditionings) != 1:
            raise ConfigError("YuE2 adapters have incompatible conditioning metadata")
        conditioning = conditionings.pop()
        companion_metadata = next(
            (item[2] for item in checked if item[0] in {"nar", "joint"}),
            checked[0][2],
        )
        companion = resolve_companion(config, companion_metadata)
    model_dir, vae_dir = model_paths(config)
    output = config.eval.audio_output or (run_dir / "yue2.wav")
    if not output.suffix:
        output /= "yue2.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    duration_tokens = max(1, math.ceil(config.eval.duration_seconds * 25))
    max_tokens = min(config.yue2.max_new_tokens, duration_tokens)
    min_tokens = min(config.yue2.min_new_tokens, max_tokens)
    sampling = {"max_tokens": max_tokens, "min_tokens": min_tokens,
                "temperature": config.yue2.temperature, "top_p": config.yue2.top_p,
                "top_k": config.yue2.top_k, "repetition_penalty": config.yue2.repetition_penalty}
    torch.manual_seed(config.eval.seed)
    # Eager torch keeps the merged adapter in both autoregressive and acoustic paths.
    with YuE2Pipeline(model_dir, vae_dir, device=config.trainer.device, backend="torch-eager",
                      generation_config=GenerationConfig(ode_steps=config.yue2.ode_steps),
                      offload_ar=phase_cpu_offload_enabled(config),
                      progress=False) as pipe:
        base = pipe._load_model()
        if generation_mode == "adapter":
            assert runtime_sha256 is not None
            for _branch, _path, component_metadata in checked:
                if component_metadata.get("dialect") == "yue2-flat-lora-v1":
                    configured_base = str(
                        getattr(config.trainer, "base_model", None) or "m-a-p/YuE2-3B"
                    )
                    if component_metadata.get("base_model") != configured_base:
                        raise ConfigError("YuE2 flat adapter base-model identity differs")
                verify_adapter_identities(component_metadata, pipe.weights, runtime_sha256)
        if companion is not None:
            from arrietty.training.yue2_companion import apply_companion

            merged = apply_companion(base, companion[0])
            log_event("info", "model", "Merged the YuE2 NAR companion.", {"linears": merged})
        if generation_mode == "adapter":
            merged = base
            for branch, path, _component_metadata in components:
                scale = 1.0 if branch == "joint" else float(
                    getattr(config.yue2, f"{branch}_scale", 1.0)
                )
                merged = _merge_scaled_adapter(merged, path, scale, **(
                    {"variant": config.trainer.model_variant} if music_ar.native_file(path) else {}
                ))
                log_event("info", "model", f"Merged the YuE2 {branch.upper()} adapter.", {
                    "path": str(path), "scale": scale,
                })
            if stacked:
                from dataclasses import replace

                stack = config.multilora_stack
                slots = tuple(replace(slot, adapter_path=path)
                              for slot, (_, path, _) in zip(stack.multilora_slots, stacked, strict=True))
                music_ar.merge(merged, "yue2", replace(stack, multilora_slots=slots), config.trainer.model_variant)
            pipe._model = merged
        apply_model_optimization(
            pipe._model,
            config,
            device=torch.device(config.trainer.device),
            log_event=log_event,
        )
        request = dict(style=config.eval.style_prompt or "instrumental music",
                       lyrics=config.eval.lyrics or "", cot=config.yue2.cot,
                       seed=config.eval.seed, abc=config.yue2.abc or None,
                       cfg_scale=config.yue2.guidance_scale)
        plan = pipe.plan(**request)
        if conditioning == "text":
            vae_config = json.loads((vae_dir / "config.json").read_text(encoding="utf-8"))
            ratio = int(vae_config.get("downsampling_ratio", 1920))
            rate = int(vae_config.get("sample_rate", 48_000))
            frames = max(1, math.ceil(config.eval.duration_seconds * rate / ratio))
            latents = _text_latents(pipe, plan, frames, config.eval.seed, config.yue2.ode_steps)
            semantic_tokens = None
            truncated = plan.truncated
        else:
            semantic = pipe.generate_semantic(plan, sampling=sampling)
            latents = pipe.synthesize(semantic)
            semantic_tokens = semantic.tokens
            truncated = plan.truncated or semantic.truncated
        audio = pipe.decode(latents)
    if not np.isfinite(audio).all() or len(audio) == 0:
        raise FloatingPointError("YuE2 decoded invalid audio")
    # FLAC keeps 24-bit depth; WAV is written PCM16 so standard readers can open it.
    subtype = "PCM_24" if output.suffix.lower() == ".flac" else "PCM_16"
    sf.write(output, audio, 48_000, subtype=subtype)
    artifacts = output.parent / f"{output.stem}-artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    plan.save(artifacts / "plan")
    np.save(artifacts / "latent.npy", latents, allow_pickle=False)
    if semantic_tokens is not None:
        np.save(artifacts / "semantic_tokens.npy", np.asarray(semantic_tokens, dtype=np.int64), allow_pickle=False)
    (artifacts / "generation.json").write_text(json.dumps({
        "backend": "yue2", "generation_mode": generation_mode,
        "conditioning": conditioning, "adapter": metadata,
        "adapters": [{
            "branch": branch, "path": str(path),
            "scale": 1.0 if branch == "joint" else float(
                getattr(config.yue2, f"{branch}_scale", 1.0)
            ),
            "metadata": component_metadata,
        } for branch, path, component_metadata in components],
        **({"stack": {
            "method": config.multilora_stack.multilora_merge_method,
            "slots": [{"path": str(path), "scale": slot.lm_scale, "metadata": info}
                      for slot, (_, path, info) in zip(config.multilora_stack.multilora_slots, stacked, strict=True)],
        }} if stacked else {}),
        "nar_companion": companion[1] if companion is not None else None,
        "optimization": {
            "quantization_mode": config.trainer.quantization_mode,
            "phase_offload_mode": getattr(config.trainer, "phase_offload_mode", "none"),
        },
        "seed": config.eval.seed, "truncated": truncated, "ode_steps": config.yue2.ode_steps,
        "semantic_sampling": sampling, "audio_subtype": subtype,
        "samples": len(audio), "sample_rate": 48_000,
    }, indent=2) + "\n", encoding="utf-8")
    source = "base-model" if generation_mode == "base" else "adapter-backed"
    log_event("info", "sample", f"YuE2 {source} audio generated.", {"path": str(output), "truncated": truncated})
    update_metrics(1, 1, {"duration_seconds": len(audio) / 48_000})
