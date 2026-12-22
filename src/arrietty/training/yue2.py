"""YuE2 LoRA training with explicit acoustic, semantic, and joint objectives."""
from __future__ import annotations

import gc
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

from arrietty.training import music_ar
from arrietty.config import ConfigError
from arrietty.training.yue2_runtime import (
    adapter_metadata, adapter_path, attach_adapter, checkpoint_identities, import_runtime,
    lora_projections, model_paths, realaudio_assets, runtime_identity, save_adapter,
    save_paired_bundle, verify_adapter_identities,
)

TRAIN_PROBE_EXAMPLES = 4


def _setting(config, name, default):
    return getattr(config.yue2, name, default)


def _encode_semantics(config, records, log_event, realaudio):
    """Approximate semantic tokens for audio rows that have none (community encoder)."""
    from arrietty.training.yue2_encoder import SemanticEncoder
    from arrietty.assets.yue2_realaudio import realaudio_dir

    pending = [record for record in records if record.get("needs_encoder")]
    if not pending:
        return
    assets = realaudio_assets(config, ["encoder"])
    cache = realaudio_dir(config.trainer.checkpoints_dir) / "semantic-cache"
    encoder = SemanticEncoder(assets, cache, config.trainer.device, name=config.yue2.semantic_encoder)
    try:
        for index, record in enumerate(pending):
            record["semantic_tokens"] = encoder.encode(record["audio_path"])
            log_event("info", "preprocess", f"Encoded approximate YuE2 semantic tokens {index + 1}/{len(pending)}.")
    finally:
        encoder.close()
    realaudio["semantic_encoder"] = {**encoder.identity, "rows": len(pending)}


YUE2_CACHE_SCHEMA_VERSION = 3
_WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".ckpt"})


def _hash_file_into(digest: Any, path: Path) -> None:
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)


def _path_identity(path: Path | None) -> str:
    import hashlib

    if path is None:
        return ""
    p = Path(path)
    if p.is_file():
        digest = hashlib.sha256()
        _hash_file_into(digest, p)
        return digest.hexdigest()
    if p.is_dir():
        digest = hashlib.sha256()
        meta_names = ("config.json", "qwen.tiktoken", "tokenizer_config.json", "model.safetensors.index.json")
        for name in meta_names:
            candidate = p / name
            if candidate.is_file():
                digest.update(b"meta:")
                digest.update(name.encode("utf-8"))
                digest.update(b"\0")
                _hash_file_into(digest, candidate)
        weight_files = sorted(
            (child for child in p.iterdir() if child.is_file() and child.suffix.lower() in _WEIGHT_SUFFIXES),
            key=lambda child: child.name,
        )
        for wf in weight_files:
            digest.update(b"weight:")
            digest.update(wf.name.encode("utf-8"))
            digest.update(b"\0")
            _hash_file_into(digest, wf)
        digest.update(str(p.resolve()).encode("utf-8"))
        return digest.hexdigest()
    return str(p)


def _precompute_cache_key(
    record: dict[str, Any],
    config: Any,
    *,
    model_dir: Path | None = None,
    vae_dir: Path | None = None,
    semantic_encoder_id: str = "",
    vae_identity: str | None = None,
    tok_identity: str | None = None,
) -> str:
    import hashlib

    audio_id = str(record.get("audio_sha256") or "")
    if not audio_id and record.get("audio_path") is not None:
        audio_id = _path_identity(record.get("audio_path"))
    sem_path = record.get("semantic_tokens_path")
    sem_id = _path_identity(sem_path) if sem_path is not None else f"enc:{semantic_encoder_id}:{getattr(config.yue2, 'semantic_encoder', '')}"
    lat_path = record.get("latents_path")
    if lat_path is not None:
        lat_id = _path_identity(lat_path)
    else:
        resolved_vae_id = vae_identity if vae_identity is not None else _path_identity(vae_dir)
        lat_id = f"vae:{resolved_vae_id}"
    resolved_tok_id = (
        tok_identity
        if tok_identity is not None
        else _path_identity((Path(model_dir) / "qwen.tiktoken") if model_dir is not None else None)
    )
    parts = [
        f"v{YUE2_CACHE_SCHEMA_VERSION}",
        audio_id,
        sem_id,
        lat_id,
        resolved_tok_id,
        str(record.get("caption") or ""),
        str(record.get("lyrics") or ""),
        str(record.get("abc") or ""),
        str(getattr(config.yue2, "objective", "")),
        str(getattr(config.yue2, "cot", "")),
        str(bool(getattr(config.yue2, "train_on_score", False))),
        str(getattr(config.yue2, "max_length", "")),
        str(getattr(config.yue2, "acoustic_window_frames", "")),
    ]
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:32]


def _serialize_yue2_cache_payload(item: dict[str, Any], cache_key: str) -> dict[str, Any]:
    import torch

    latents = item.get("latents")
    abc_span = item.get("abc_span")
    payload: dict[str, Any] = {
        "schema_version": YUE2_CACHE_SCHEMA_VERSION,
        "cache_key": str(cache_key),
        "prefix_ids": [int(v) for v in item["prefix_ids"]],
        "semantic_tokens": (
            [int(v) for v in item["semantic_tokens"]]
            if item.get("semantic_tokens") is not None
            else None
        ),
        "latents": latents.detach().cpu() if torch.is_tensor(latents) else None,
        "semantic_source": str(item.get("semantic_source") or ""),
        "frames_trimmed": int(item.get("frames_trimmed", 0)),
        "abc_span": [int(abc_span[0]), int(abc_span[1])] if abc_span is not None else None,
    }
    if "score_dropout_prefix_ids" in item and item["score_dropout_prefix_ids"] is not None:
        payload["score_dropout_prefix_ids"] = [int(v) for v in item["score_dropout_prefix_ids"]]
    return payload


def _load_yue2_cache_payload(
    cache_file: Path,
    expected_key: str,
    record: dict[str, Any],
    *,
    config: Any | None = None,
) -> dict[str, Any] | None:
    import torch
    from arrietty.training.yue2_data import build_supervised_sequences

    try:
        raw = torch.load(cache_file, map_location="cpu", weights_only=True)
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("schema_version") != YUE2_CACHE_SCHEMA_VERSION or raw.get("cache_key") != expected_key:
        return None
    prefix = raw.get("prefix_ids")
    semantic = raw.get("semantic_tokens")
    latents = raw.get("latents")
    raw_abc_span = raw.get("abc_span")
    if not isinstance(prefix, list) or not all(type(v) is int for v in prefix):
        return None
    if semantic is not None and (not isinstance(semantic, list) or not all(type(v) is int for v in semantic)):
        return None
    if latents is not None and not torch.is_tensor(latents):
        return None
    abc_span: tuple[int, int] | None = None
    if raw_abc_span is not None:
        if (
            not isinstance(raw_abc_span, list)
            or len(raw_abc_span) != 2
            or not all(type(v) is int for v in raw_abc_span)
            or raw_abc_span[0] < 0
            or raw_abc_span[1] < raw_abc_span[0]
            or raw_abc_span[1] >= len(prefix)
        ):
            return None
        abc_span = (raw_abc_span[0], raw_abc_span[1])
    score_dropout_prefix_ids: list[int] | None = None
    if "score_dropout_prefix_ids" in raw and raw["score_dropout_prefix_ids"] is not None:
        sd = raw["score_dropout_prefix_ids"]
        if not isinstance(sd, list) or not all(type(v) is int for v in sd):
            return None
        score_dropout_prefix_ids = list(sd)
    if abc_span is not None and score_dropout_prefix_ids is None:
        return None
    rebuilt: dict[str, Any] = {
        "prefix_ids": list(prefix),
        "semantic_tokens": list(semantic) if semantic is not None else None,
        "latents": latents,
        "input_ids": None,
        "labels": None,
        "abc_span": abc_span,
        "semantic_source": str(raw.get("semantic_source") or ""),
        "frames_trimmed": int(raw.get("frames_trimmed", 0)),
        # Always reconstruct row-specific manifest metadata from the current manifest row.
        "source_group": record.get("source_group"),
        "source_group_explicit": record.get("source_group_explicit", False),
        "split": record.get("split"),
        "row_number": record.get("row_number"),
        "audio_path": record.get("audio_path"),
        "audio_sha256": record.get("audio_sha256"),
        "semantic_tokens_path": record.get("semantic_tokens_path"),
        "latents_path": record.get("latents_path"),
        "caption": record.get("caption"),
        "lyrics": record.get("lyrics"),
        "abc": record.get("abc"),
    }
    if score_dropout_prefix_ids is not None:
        rebuilt["score_dropout_prefix_ids"] = score_dropout_prefix_ids
    section = getattr(config, "yue2", None) if config is not None else None
    objective = str(getattr(section, "objective", "semantic" if semantic is not None else "acoustic"))
    train_on_score = bool(getattr(section, "train_on_score", False))
    if objective in {"semantic", "joint", "paired"} and semantic is None:
        return None
    rebuilt.update(
        build_supervised_sequences(
            rebuilt["prefix_ids"],
            rebuilt["semantic_tokens"],
            objective=objective,
            train_on_score=train_on_score,
            abc_span=abc_span,
            score_dropout_prefix_ids=score_dropout_prefix_ids,
        )
    )
    return rebuilt


def _prepare(config, model_dir, vae_dir, log_event, realaudio=None, *, run_dir: Path | None = None):
    import json as _json
    import torch
    from yue2.modeling_vae import YuE2VAE
    from yue2.tokenization_yue2 import YuE2TextTokenizer
    from arrietty.training.yue2_data import load_records, prepare_example

    realaudio = {} if realaudio is None else realaudio
    records = load_records(config)
    use_disk_cache = bool(
        run_dir is not None
        and (
            getattr(config.trainer, "precompute_vae_latents", False)
            or getattr(config.trainer, "precompute_conditioning_embeddings", False)
        )
    )
    cache_dir = (Path(run_dir) / "yue2_precompute") if use_disk_cache else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    _encode_semantics(config, records, log_event, realaudio)
    sem_enc_id = _json.dumps(realaudio.get("semantic_encoder") or {}, sort_keys=True, default=str)
    tokenizer = YuE2TextTokenizer(model_dir / "qwen.tiktoken")
    vae_identity = _path_identity(vae_dir)
    tok_identity = _path_identity((Path(model_dir) / "qwen.tiktoken") if model_dir is not None else None)
    cache_keys: list[str] = [
        _precompute_cache_key(
            record,
            config,
            model_dir=model_dir,
            vae_dir=vae_dir,
            semantic_encoder_id=sem_enc_id,
            vae_identity=vae_identity,
            tok_identity=tok_identity,
        )
        for record in records
    ]
    cached_items: dict[int, dict] = {}
    if cache_dir is not None:
        for index, record in enumerate(records):
            key = cache_keys[index]
            cache_file = cache_dir / f"{key}.pt"
            if cache_file.is_file():
                loaded = _load_yue2_cache_payload(cache_file, key, record, config=config)
                if loaded is not None:
                    cached_items[index] = loaded
    needs_vae = (
        config.yue2.objective != "semantic"
        and any(r["latents_path"] is None and i not in cached_items for i, r in enumerate(records))
    )
    vae = YuE2VAE.from_pretrained(vae_dir, local_files_only=True, device=config.trainer.device) if needs_vae else None
    if vae is not None:
        vae.requires_grad_(False).eval()
    try:
        examples = []
        for index, record in enumerate(records):
            if index in cached_items:
                examples.append(cached_items[index])
                log_event("info", "preprocess", f"Loaded cached YuE2 example {index + 1}/{len(records)}.")
                continue
            item = prepare_example(record, config, tokenizer, vae)
            if cache_dir is not None:
                key = cache_keys[index]
                cache_file = cache_dir / f"{key}.pt"
                tmp_file = cache_file.with_suffix(".pt.tmp")
                torch.save(_serialize_yue2_cache_payload(item, key), tmp_file)
                tmp_file.replace(cache_file)
            examples.append(item)
            log_event("info", "preprocess", f"Prepared YuE2 example {index + 1}/{len(records)}.")
    finally:
        del vae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    trimmed = [item.get("frames_trimmed", 0) for item in examples if item.get("semantic_source") == "encoder"]
    if trimmed and "semantic_encoder" in realaudio:
        realaudio["semantic_encoder"]["frames_trimmed"] = {"max": max(trimmed), "total": sum(trimmed)}
        log_event("info", "preprocess", "Trimmed encoder tokens and VAE latents to their common 25 Hz length.",
                  {"rows": len(trimmed), "max_frames_trimmed": max(trimmed), "total_frames_trimmed": sum(trimmed)})
    if any(item["semantic_tokens"] is None for item in examples):
        raise ConfigError("Native YuE2 training requires semantic tokens for every row")
    return examples, "semantic"


def _loss(model, item, config, *, kv_cache=None):
    import torch
    from arrietty.training.yue2_objective import (
        acoustic_loss, joint_semantic_loss, resolved_timestep_sampler, semantic_loss,
    )

    objective = config.yue2.objective
    checkpointing = config.yue2.gradient_checkpointing
    ar_weight = float(_setting(config, "ar_loss_weight", 1.0))
    nar_weight = float(_setting(config, "nar_loss_weight", 1.0))
    dropout = float(_setting(config, "score_dropout", 0.0))
    use_dropout = (model.training and dropout > 0 and "score_dropout_prefix_ids" in item
                   and bool(torch.rand((), device="cpu") < dropout))
    prefix_ids = item["score_dropout_prefix_ids"] if use_dropout else item.get("prefix_ids")
    input_ids = item["score_dropout_input_ids"] if use_dropout else item.get("input_ids")
    labels = item["score_dropout_labels"] if use_dropout else item.get("labels")
    if item.get("regularizer"):
        # Pack songs carry true semantic tokens and no audio.
        return ar_weight * semantic_loss(model, torch.tensor([input_ids]), torch.tensor([labels]), checkpointing)
    losses = []
    if objective in {"acoustic", "joint"}:
        configured_window = int(_setting(config, "acoustic_window_frames", 0))
        window = configured_window or (1500 if objective == "joint" else 512)
        sampler = resolved_timestep_sampler(
            objective, str(_setting(config, "nar_timestep_sampler", "auto"))
        )
        losses.append(nar_weight * acoustic_loss(
            model, prefix_ids, item["latents"], item["semantic_tokens"], checkpointing,
            timestep_sampler=sampler, window_frames=window, kv_cache=kv_cache,
        ))
    if objective in {"semantic", "joint"}:
        ids, targets = torch.tensor([input_ids]), torch.tensor([labels])
        if objective == "joint" and float(_setting(config, "ar_kl_weight", 0.2)) > 0:
            ce, kl = joint_semantic_loss(model, ids, targets, checkpointing)
            losses.append(ar_weight * ce + float(_setting(config, "ar_kl_weight", 0.2)) * kl)
        else:
            losses.append(ar_weight * semantic_loss(model, ids, targets, checkpointing))
    return sum(losses)


def _review_loss(model, item, config, preferences):
    import torch
    from arrietty.training.yue2_objective import semantic_loss

    def predict(example):
        return semantic_loss(model, torch.tensor([example["input_ids"]]), torch.tensor([example["labels"]]),
                             config.yue2.gradient_checkpointing, tokens=True)

    record, examples = item
    loss = preferences.example(item, predict)
    if config.yue2.objective == "joint" and getattr(record, "is_desirable", True):
        loss = loss + _loss(model, examples[0], config)
    return loss


def _rng_devices(config):
    device = str(config.trainer.device)
    if not device.startswith("cuda"):
        return []
    import torch

    return [torch.device(device).index or 0]


def _evaluate(model, base, sets, config, step, log_event, history, run_dir):
    """Fixed-example losses in eval mode with fixed noise and timesteps; global RNG untouched."""
    import torch

    results = {}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for label, items in sets.items():
                if not items:
                    continue
                total = 0.0
                for index, item in enumerate(items):
                    with torch.random.fork_rng(devices=_rng_devices(config)):
                        torch.manual_seed(int(config.eval.seed) + 1000 + index)
                        total += float(_loss(model, item, config))
                results[f"{label}_loss"] = total / len(items)
    finally:
        if was_training:
            model.train()
    if results:
        history.append({"step": step, **results})
        log_event("info", "validation", f"YuE2 fixed-example losses at step {step}.", results)
        if run_dir is not None:
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            (Path(run_dir) / "validation.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return results


def _resume(model, optimizer, scheduler, config, conditioning, log_event, weights, runtime_sha256,
            realaudio=None, fingerprints=None):
    import torch
    from peft import load_peft_weights, set_peft_model_state_dict

    path = adapter_path(config.trainer.resume_from)
    metadata = adapter_metadata(path)
    verify_adapter_identities(metadata, weights, runtime_sha256)
    for key, expected, default in (("objective", config.yue2.objective, None), ("conditioning", conditioning, None),
                          ("cot", config.yue2.cot, None), ("train_on_score", config.yue2.train_on_score, None),
                          ("ar_loss_weight", float(_setting(config, "ar_loss_weight", 1.0)), 1.0),
                          ("nar_loss_weight", float(_setting(config, "nar_loss_weight", 1.0)), 1.0),
                          ("score_dropout", float(_setting(config, "score_dropout", 0.0)), 0.0)):
        if metadata.get(key, default) != expected:
            raise ConfigError(f"YuE2 resume {key} differs from this training run")
    if metadata.get("format_version", 2) >= 3:
        realaudio = realaudio or {}
        if metadata.get("lora_targets") != lora_projections(config):
            raise ConfigError("YuE2 resume lora_targets differs from this training run")
        for key, field in (("nar_companion", "sha256"), ("semantic_encoder", "head_sha256")):
            if (metadata.get(key) or {}).get(field) != (realaudio.get(key) or {}).get(field):
                raise ConfigError(f"YuE2 resume {key} differs from this training run")
    if metadata.get("format_version", 2) >= 4:
        from arrietty.training.yue2_integrity import validate_resume_fingerprints
        validate_resume_fingerprints(metadata, **(fingerprints or {}))
    state_file = path / "trainer_state.pt"
    if not state_file.is_file():
        raise ConfigError("YuE2 resume requires an epoch checkpoint with trainer_state.pt")
    if hasattr(model, "_music_adapter"):
        music_ar.resume(model, path)
    else:
        set_peft_model_state_dict(model, load_peft_weights(str(path), device="cpu"))
    state = torch.load(state_file, map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"])
    if state.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda_rng"], config.trainer.device)
    log_event("info", "resume", f"Resuming YuE2 after epoch {state['epoch']}.")
    return state["epoch"], state["step"]


def _save(model, path, optimizer, scheduler, config, conditioning, epoch, step, weights,
          runtime_sha256, realaudio=None, fingerprints=None):
    import torch

    if hasattr(optimizer, "_music_average"):
        optimizer._music_average.checkpoint(path, final=path.name in {"final_adapter", "ar_adapter", "nar_adapter"})
    save_adapter(model, path, config, conditioning=conditioning, step=step, epoch=epoch,
                 weights=weights, runtime_sha256=runtime_sha256, realaudio=realaudio,
                 fingerprints=fingerprints)
    state = {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "epoch": epoch, "step": step, "rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state(config.trainer.device) if str(config.trainer.device).startswith("cuda") else None}
    state_path = path / "trainer_state.pt"
    temporary = path / "trainer_state.pt.tmp"
    torch.save(state, temporary)
    temporary.replace(state_path)


def _companion(config, base, log_event, realaudio):
    from arrietty.training.yue2_companion import apply_companion, companion_identity

    if _setting(config, "nar_companion", "none") == "none":
        return
    assets = realaudio_assets(config, ["companion"])
    # The companion changes only the acoustic branch, which the semantic objective never runs.
    applied = config.yue2.objective != "semantic"
    if applied:
        merged = apply_companion(base, assets["companion"])
        log_event("info", "model", "Merged the YuE2 NAR companion into the frozen base.", {"linears": merged})
    realaudio["nar_companion"] = companion_identity(
        assets["companion"], applied_in_training=applied, name=config.yue2.nar_companion,
    )


def _regularizer(config, model_dir, log_event, realaudio):
    fraction = float(_setting(config, "regularizer_fraction", 0.0))
    if fraction <= 0:
        return None
    from yue2.tokenization_yue2 import YuE2TextTokenizer
    from arrietty.training.yue2_regularizer import RegularizerPool

    assets = realaudio_assets(config, ["regularizer"])
    pool = RegularizerPool(assets["regularizer"], YuE2TextTokenizer(model_dir / "qwen.tiktoken"), config.yue2.max_length)
    realaudio["regularizer"] = {**pool.identity, "fraction": fraction}
    log_event("info", "preprocess", "Loaded the minted regularizer.", {"train_songs": len(pool.train),
              "validation_songs": len(pool.validation), "fraction": fraction})
    return pool


def _optimized_adapter(base, config, torch_module, log_event):
    """Attach LoRA first, then compress only the base weights left frozen by PEFT."""
    from arrietty.training.model_optimization import apply_model_optimization

    model = attach_adapter(base, config)
    apply_model_optimization(
        model,
        config,
        device=torch_module.device(config.trainer.device),
        log_event=log_event,
    )
    model = model.to(config.trainer.device).train()
    from arrietty.training.block_swap import block_swap_requested, install_transformer_block_swap

    if block_swap_requested(config):
        layers = getattr(getattr(base, "model", None), "layers", None)
        if layers is None:
            raise ConfigError("YuE2 transformer block swapping requires model.layers")
        install_transformer_block_swap(
            model,
            layers,
            config,
            device=torch_module.device(config.trainer.device),
            log_event=log_event,
        )
    return model


def _paired_stage_config(config, branch):
    """Create an isolated single-branch config from the paired node contract."""
    stage = deepcopy(config)
    stage.yue2.objective = {"ar": "semantic", "nar": "acoustic"}[branch]
    if branch == "ar":
        stage.yue2.nar_disk_kv_cache = False
    stage.lora.rank = int(getattr(config.yue2, f"{branch}_rank"))
    stage.lora.alpha = int(getattr(config.yue2, f"{branch}_alpha"))
    stage.trainer.learning_rate = float(getattr(config.yue2, f"{branch}_learning_rate"))
    stage.yue2.max_train_steps = int(getattr(config.yue2, f"{branch}_steps"))
    stage.lora.target_modules = list(getattr(config.yue2, f"{branch}_target_modules"))
    manifest = getattr(config.yue2, f"{branch}_manifest_csv", None)
    if manifest is not None:
        stage.dataset.manifest_csv = manifest
    stage.trainer.resume_from = None
    if branch == "nar":
        # Minted regularization is an AR loss and must never leak into the NAR stage.
        stage.yue2.regularizer_fraction = 0.0
        if getattr(stage, "preference_rl", None):
            stage.preference_rl = None
    return stage


def _train_paired(config, *, run_dir, log_event, update_metrics):
    if config.trainer.resume_from is not None:
        raise ConfigError(
            "YuE2 paired training resumes individual AR/NAR checkpoints; "
            "set objective to semantic or acoustic for the resumed stage"
        )
    bundle = Path(run_dir) / "final_adapter"
    bundle.mkdir(parents=True, exist_ok=True)
    total = sum(int(getattr(config.yue2, f"{branch}_steps")) for branch in ("ar", "nar"))
    offset = 0
    for branch in ("ar", "nar"):
        stage = _paired_stage_config(config, branch)
        stage_steps = int(getattr(config.yue2, f"{branch}_steps"))
        log_event("info", "stage", f"Starting YuE2 paired {branch.upper()} training stage.", {
            "branch": branch, "rank": stage.lora.rank, "alpha": stage.lora.alpha,
            "learning_rate": stage.trainer.learning_rate, "steps": stage_steps,
        })

        def stage_metrics(step, _stage_total, metrics, *, _offset=offset):
            update_metrics(_offset + step, total or _offset + _stage_total, {
                **metrics, "stage": branch,
            })

        train_yue2_lora(
            stage,
            run_dir=Path(run_dir) / "paired_stages" / branch,
            log_event=log_event,
            update_metrics=stage_metrics,
            _final_path=bundle / f"{branch}_adapter",
            _emit_done=False,
        )
        offset += stage_steps
    ar_metadata = adapter_metadata(bundle / "ar_adapter")
    weights = ar_metadata["weights"]
    runtime_sha256 = ar_metadata["runtime_sha256"]
    metadata = save_paired_bundle(
        bundle, config, weights=weights, runtime_sha256=runtime_sha256,
    )
    log_event("info", "done", "YuE2 paired AR/NAR adapters saved.", {
        "path": str(bundle),
        "ar_adapter_path": str(bundle / "ar_adapter"),
        "nar_adapter_path": str(bundle / "nar_adapter"),
        "settings": metadata["settings"],
    })


def train_yue2_lora(config, *, run_dir: Path, log_event, update_metrics,
                    _final_path: Path | None = None, _emit_done: bool = True):
    import torch
    from arrietty.training.lr_schedule import build_lr_scheduler
    from arrietty.training.yue2_regularizer import regularizer_count

    if config.yue2.objective == "paired" and _final_path is None:
        return _train_paired(
            config, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics,
        )

    import_runtime(config)
    from yue2.modeling_yue2 import YuE2ForCausalLM

    if config.trainer.precision not in {"bf16", "fp32"}:
        raise ConfigError("YuE2 training supports bf16 or fp32 precision")
    if config.trainer.optimizer_type not in {"adamw", "adam", "muon", "came"}:
        raise ConfigError("YuE2 training supports adamw, adam, muon or came optimizers")
    torch.manual_seed(config.eval.seed)
    model_dir, vae_dir = model_paths(config)
    weights = checkpoint_identities(model_dir, vae_dir)
    runtime_sha256 = runtime_identity(config)
    realaudio: dict = {}
    all_examples, conditioning = _prepare(config, model_dir, vae_dir, log_event, realaudio, run_dir=run_dir)
    from arrietty.training.yue2_integrity import (
        dataset_fingerprint, split_fingerprint, split_records, training_fingerprint,
    )
    partition = split_records(
        all_examples,
        validation_rows=int(_setting(config, "validation_rows", 0)),
        validation_fraction=float(_setting(config, "validation_fraction", 0.0)),
        seed=int(config.eval.seed),
    )
    examples, validation = partition.train, partition.validation
    dataset_sha256 = dataset_fingerprint(all_examples)
    split_sha256 = split_fingerprint(partition)
    fingerprints = {
        "dataset_sha256": dataset_sha256,
        "split_sha256": split_sha256,
        "training_sha256": training_fingerprint(
            config, dataset_sha256=dataset_sha256, split_sha256=split_sha256,
        ),
    }
    reviews = music_ar.records(config)
    groups = examples
    if reviews:
        if config.yue2.objective not in {"semantic", "joint"}:
            raise ConfigError("YuE2 LM preferences require an AR branch")
        from dataclasses import asdict
        from arrietty.training.yue2_integrity import canonical_fingerprint

        groups = music_ar.grouped(reviews, music_ar.from_manifest(reviews, examples, lambda x: x["audio_path"]))
        fingerprints["training_sha256"] = canonical_fingerprint(
            [fingerprints["training_sha256"], asdict(config.preference_rl), [asdict(r) for r in reviews]],
            namespace="yue2-preferences",
        )
    dtype = torch.bfloat16 if config.trainer.precision == "bf16" else torch.float32
    base = YuE2ForCausalLM.from_pretrained(model_dir, local_files_only=True, torch_dtype=dtype)
    _companion(config, base, log_event, realaudio)
    pool = _regularizer(config, model_dir, log_event, realaudio)
    fraction = float(_setting(config, "regularizer_fraction", 0.0)) if pool is not None else 0.0
    model = _optimized_adapter(base, config, torch, log_event)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer_cls = torch.optim.AdamW if config.trainer.optimizer_type == "adamw" else torch.optim.Adam
    projection_ids = {
        id(parameter) for name, parameter in model.named_parameters()
        if parameter.requires_grad and ".modules_to_save." in name
    }
    lora_parameters = [parameter for parameter in trainable if id(parameter) not in projection_ids]
    projection_parameters = [parameter for parameter in trainable if id(parameter) in projection_ids]
    optimizer_parameters = trainable
    if projection_parameters:
        optimizer_parameters = [{"params": lora_parameters, "lr": config.trainer.learning_rate}, {
            "params": projection_parameters,
            "lr": float(_setting(config, "projection_learning_rate", 2e-5)),
        }]
    preferences = music_ar.Preferences(config, model)
    if music_ar.enabled(config):
        optimizer = music_ar.optimizer(model, config)
        resume_path = adapter_path(config.trainer.resume_from) if config.trainer.resume_from else None
        optimizer._music_average = music_ar.Average(model, config, optimizer, resume_path, preferences=preferences)
    else:
        optimizer = optimizer_cls(optimizer_parameters, lr=config.trainer.learning_rate,
                                  weight_decay=config.trainer.weight_decay)
    batch_size, accumulation = config.trainer.batch_size, config.trainer.gradient_accumulation
    batches = math.ceil(len(groups) / batch_size)
    steps_per_epoch = math.ceil(batches / accumulation)
    requested_steps = int(_setting(config, "max_train_steps", 0))
    total_steps = requested_steps or config.trainer.epochs * steps_per_epoch
    training_epochs = math.ceil(total_steps / steps_per_epoch) if requested_steps else config.trainer.epochs
    scheduler = build_lr_scheduler(optimizer, total_steps=total_steps, warmup_steps=config.trainer.warmup_steps,
                                   scheduler_type=config.trainer.scheduler_type)
    start_epoch, step = 0, 0
    if config.trainer.resume_from is not None:
        start_epoch, step = _resume(model, optimizer, scheduler, config, conditioning, log_event,
                                    weights, runtime_sha256, realaudio, fingerprints)
        if step >= total_steps:
            raise ConfigError("YuE2 resume checkpoint already reached max_train_steps")
        if start_epoch >= training_epochs:
            raise ConfigError("YuE2 resume requires trainer.epochs greater than the saved epoch")
    kv_cache = None
    if bool(_setting(config, "nar_disk_kv_cache", False)):
        if config.yue2.objective != "acoustic":
            raise ConfigError("YuE2 disk AR KV cache requires NAR-only acoustic training")
        from arrietty.training.yue2_kv_cache import YuE2ARCache
        kv_cache = YuE2ARCache(run_dir / "ar_kv_cache", identity={
            "base_weights": weights,
            "runtime_sha256": runtime_sha256,
            "dataset_sha256": dataset_sha256,
            "split_sha256": split_sha256,
            "training_sha256": fingerprints["training_sha256"],
            "nar_companion": realaudio.get("nar_companion"),
            "semantic_encoder": realaudio.get("semantic_encoder"),
        })
    log_event("info", "model", "Initialized YuE2 LoRA training.", {
        "objective": config.yue2.objective, "conditioning": conditioning, "examples": len(examples),
        "validation_rows": len(validation), "trainable_parameters": sum(p.numel() for p in trainable),
        "lora_targets": lora_projections(config) if hasattr(config, "lora") else None,
        "semantic_encoder": realaudio.get("semantic_encoder"), "nar_companion": realaudio.get("nar_companion"),
        "regularizer_fraction": fraction,
        "validation_groups": list(partition.validation_groups),
        "fingerprints": fingerprints,
        "projection_parameters": sum(p.numel() for p in projection_parameters),
    })
    sets = {"train_probe": examples[:TRAIN_PROBE_EXAMPLES], "validation": validation,
            "minted_val": pool.validation if pool is not None else []}
    history: list[dict] = []
    evaluated = {step}
    initial_metrics = _evaluate(model, base, sets, config, step, log_event, history, run_dir)
    best_loss = float(initial_metrics.get("validation_loss", "inf"))
    best_step = step if math.isfinite(best_loss) else None
    if best_step is not None:
        _save(model, run_dir / "best_adapter", optimizer, scheduler, config, conditioning,
              start_epoch, step, weights, runtime_sha256, realaudio, fingerprints)
    for epoch in range(start_epoch, training_epochs):
        order = torch.randperm(len(groups)).tolist()
        epoch_loss = 0.0
        for group_start in range(0, batches, accumulation):
            if step >= total_steps:
                break
            # Weight every example equally, including partial final batches/groups.
            group = order[group_start * batch_size:min((group_start + accumulation) * batch_size, len(groups))]
            # Regularizer draws depend only on the step, so resumed runs draw the same songs.
            generator = torch.Generator().manual_seed(int(config.eval.seed) * 1_000_003 + step)
            extra = regularizer_count(len(group), fraction, generator) if pool is not None else 0
            items = [groups[index] for index in group] + [pool.draw(generator) for _ in range(extra)]
            optimizer.zero_grad(set_to_none=True)
            group_loss, regularizer_loss = 0.0, 0.0
            for item in items:
                if reviews and isinstance(item, tuple):
                    loss = _review_loss(model, item, config, preferences)
                else:
                    loss = _loss(model, item, config, kv_cache=kv_cache) if kv_cache is not None else _loss(model, item, config)
                if not torch.isfinite(loss):
                    raise FloatingPointError("YuE2 training produced a non-finite loss")
                (loss / len(items)).backward()
                if isinstance(item, dict) and item.get("regularizer"):
                    regularizer_loss += float(loss.detach())
                else:
                    group_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            epoch_loss += group_loss
            metrics = {"loss": group_loss / len(group), "epoch": epoch + 1,
                       "learning_rate": scheduler.get_last_lr()[0]}
            if extra:
                metrics.update(regularizer_items=extra, regularizer_loss=regularizer_loss / extra)
            update_metrics(step, total_steps, metrics)
            if step == 1 or step % max(config.trainer.log_every, 1) == 0:
                log_event("info", "step", f"YuE2 step {step}: loss={metrics['loss']:.6f}", metrics)
            step_interval = int(_setting(config, "save_every_steps", 0))
            if step_interval and step % step_interval == 0:
                path = run_dir / "checkpoints" / f"step-{step:08d}"
                _save(model, path, optimizer, scheduler, config, conditioning, epoch + 1, step,
                      weights, runtime_sha256, realaudio, fingerprints)
                evaluated.add(step)
                result = _evaluate(model, base, sets, config, step, log_event, history, run_dir)
                value = float(result.get("validation_loss", "inf"))
                if value < best_loss:
                    best_loss, best_step = value, step
                    _save(model, run_dir / "best_adapter", optimizer, scheduler, config, conditioning,
                          epoch + 1, step, weights, runtime_sha256, realaudio, fingerprints)
        if config.trainer.save_every > 0 and (epoch + 1) % config.trainer.save_every == 0:
            path = run_dir / "checkpoints" / f"epoch-{epoch + 1:04d}"
            _save(model, path, optimizer, scheduler, config, conditioning, epoch + 1, step,
                  weights, runtime_sha256, realaudio, fingerprints)
            log_event("info", "checkpoint", "Saved YuE2 epoch checkpoint.", {"path": str(path)})
            if step not in evaluated:
                evaluated.add(step)
                result = _evaluate(model, base, sets, config, step, log_event, history, run_dir)
                value = float(result.get("validation_loss", "inf"))
                if value < best_loss:
                    best_loss, best_step = value, step
                    _save(model, run_dir / "best_adapter", optimizer, scheduler, config, conditioning,
                          epoch + 1, step, weights, runtime_sha256, realaudio, fingerprints)
        log_event("info", "epoch", f"YuE2 epoch {epoch + 1} completed.", {"loss": epoch_loss / len(groups)})
    if step not in evaluated:
        result = _evaluate(model, base, sets, config, step, log_event, history, run_dir)
        value = float(result.get("validation_loss", "inf"))
        if value < best_loss:
            best_loss, best_step = value, step
            _save(model, run_dir / "best_adapter", optimizer, scheduler, config, conditioning,
                  training_epochs, step, weights, runtime_sha256, realaudio, fingerprints)
    final = Path(_final_path) if _final_path is not None else run_dir / "final_adapter"
    _save(model, final, optimizer, scheduler, config, conditioning, training_epochs, step,
          weights, runtime_sha256, realaudio, fingerprints)
    from arrietty.training.block_swap import remove_transformer_block_swap
    remove_transformer_block_swap(model)
    payload = {"path": str(final), "best_step": best_step, "best_validation_loss": best_loss if math.isfinite(best_loss) else None}
    if torch.cuda.is_available() and str(config.trainer.device).startswith("cuda"):
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if _emit_done:
        log_event("info", "done", "YuE2 LoRA adapter saved.", payload)
    return payload


def generate_yue2(config, *, run_dir: Path, log_event, update_metrics):
    from arrietty.training.yue2_generate import generate

    return generate(config, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics)
