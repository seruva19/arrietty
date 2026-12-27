"""Preference data, reference-free token objectives and rectified-flow alignment."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from arrietty.config_base import ConfigError
from arrietty.training import acemusic_flash as flash
from arrietty.training.acemusic_flash_peft import adapters_disabled
from arrietty.training.preference_io import (
    BinaryFeedbackRecord as BinaryFeedbackRecord,
    PreferencePair as PreferencePair,
    _project_resolver as _project_resolver,
    _number as _number,
    _record_errors as _record_errors,
    _records as _records,
    _validate_fields as _validate_fields,
    _review_pairs as _review_pairs,
    _studio as _studio,
    export_review_decisions_to_preference_jsonl as export_review_decisions_to_preference_jsonl,
    media_path as media_path,
    review_media as review_media,
    build_auto_preference_pairs as build_auto_preference_pairs,
    load_preference_dataset as load_preference_dataset,
)
from arrietty.training.preference_losses import (
    _means as _means,
    simpo_loss as simpo_loss,
    orpo_loss as orpo_loss,
    _KTOBaseline as _KTOBaseline,
    _normalized_token_mask as _normalized_token_mask,
    kto_loss as kto_loss,
    _mse as _mse,
    crpo_flow_dpo_loss as crpo_flow_dpo_loss,
    spo_flow_loss as spo_flow_loss,
    group_advantages as group_advantages,
    clipped_policy_loss as clipped_policy_loss,
)
from arrietty.training.acemusic_flash_rewards import CompositeRewardScorer
from arrietty.training.acemusic_flash_sampler import sample_dit_flow


def flow_grpo_step(
    model,
    velocity,
    initial,
    decoder,
    scorer,
    *,
    prompt="",
    lyrics="",
    group_size=4,
    max_seconds=15.0,
    steps=15,
    clip=0.2,
    kl_weight=0.1,
    mode="legacy_single_step",
    sde_window_size=4,
    ode_solver="euler",
    diversity_penalty_weight=0.0,
    target_kl=None,
    return_metrics=False,
    generator=None,
):
    """Sample an on-policy group and replay stochastic transitions per clip.

    Preserves legacy single-step replay by default; pass ``mode="mix_grpo"`` to run hybrid
    sliding-window SDE + ODE rollouts via ``sample_dit_flow(solver="mix_sde")``.
    """
    from arrietty.training.flow_grpo import generalized_flow_grpo_step

    if mode == "tempflow_grpo":
        raise ConfigError("ACEMusic Flash does not support tempflow_grpo")
    if not 0 < max_seconds <= 15:
        raise ConfigError("Flow GRPO requires <=15s, group size >=2 and at least two steps")
    return generalized_flow_grpo_step(
        model,
        velocity,
        initial,
        decoder,
        scorer,
        sampler=sample_dit_flow,
        prompt=prompt,
        lyrics=lyrics,
        group_size=group_size,
        max_seconds=max_seconds,
        steps=steps,
        clip=clip,
        kl_weight=kl_weight,
        mode=mode,
        sde_window_size=sde_window_size,
        ode_solver=ode_solver,
        diversity_penalty_weight=diversity_penalty_weight,
        target_kl=target_kl,
        return_metrics=return_metrics,
        generator=generator,
        sample_rate=48000,
        latent_fps=25.0,
        disable_adapters_fn=adapters_disabled,
        clipped_policy_loss_fn=clipped_policy_loss,
    )


def _token_logps(model, tokenizer, sequence, device):
    batch = flash._collate(torch, tokenizer, [sequence], device, mask_prompt_loss=True)
    labels = batch.pop("labels")[0, 1:]
    hidden = model.model(**batch, use_cache=False).last_hidden_state[0, :-1]
    active = labels != -100

    def project(h, y):
        return -F.cross_entropy(model.lm_head(h).float(), y, reduction="none")

    return torch.cat(
        [
            checkpoint(project, h, y, use_reentrant=False)
            for h, y in zip(hidden[active].split(128), labels[active].split(128))
        ]
    )


class _PreferenceBatches:
    """Keep the offsets of each decision intact through tokenization, caching and shuffling."""

    def __init__(self, records, manifest, scorer, *, grpo=False, cache_dir=None):
        self.records, self.scorer = records, scorer
        self.kto_baseline = _KTOBaseline()
        self._lm_ref_cache: dict[str, torch.Tensor] = {}
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self._cache_dir is not None and (self._cache_dir / "acemusic_lm_ref.pt").is_file():
            self._lm_ref_cache = dict(
                torch.load(self._cache_dir / "acemusic_lm_ref.pt", map_location="cpu", weights_only=True)
            )
        by_path = {r.audio_path: r for r in manifest}
        self.rows, self.spans = [], []
        for record in records:
            start = len(self.rows)
            paths = (
                [record.audio]
                if isinstance(record, BinaryFeedbackRecord)
                else [record.chosen_audio, record.rejected_audio]
            )
            for path in paths[:1] if grpo else paths:
                if not path.is_file():
                    raise ConfigError(f"Missing preference audio {path}")
                row = by_path.get(path, flash.AceMusicFlashRow(record.prompt, record.lyrics, path))
                self.rows.append(replace(row, caption=record.prompt, lyrics=record.lyrics))
            self.spans.append(slice(start, len(self.rows)))

    def group(self, encoded):
        if len(encoded) != len(self.rows):
            raise ConfigError("Preference encoding dropped a candidate")
        return [(record, encoded[span]) for record, span in zip(self.records, self.spans)]

    def _cached_token_logps(self, model, tokenizer, seq, device, section, key: str):
        use_cache = bool(getattr(section, "cache_reference_predictions", False))
        if use_cache and key in self._lm_ref_cache:
            return self._lm_ref_cache[key].to(device)
        with torch.no_grad(), adapters_disabled(model):
            ref = _token_logps(model, tokenizer, seq, device).detach()
        if use_cache:
            self._lm_ref_cache[key] = ref.cpu()
            if self._cache_dir is not None:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                torch.save(self._lm_ref_cache, self._cache_dir / "acemusic_lm_ref.pt")
        return ref

    def lm_loss(self, model, tokenizer, batch, device, section):
        algo = section.lm_preference_algo
        terms, ratios, lengths, desirable, weights = [], [], [], [], []
        for rec_idx, (record, sequences) in enumerate(batch):
            rec_tag = f"{getattr(record, 'chosen_audio', '')}|{getattr(record, 'rejected_audio', '')}|{getattr(record, 'audio', '')}|{rec_idx}"
            if algo == "dpo":
                from arrietty.training.iterative_dpo import ar_preference_loss

                rw, rl = [
                    self._cached_token_logps(model, tokenizer, seq, device, section, f"{rec_tag}#{slot}")
                    for slot, seq in enumerate(sequences)
                ]
                w, l = [_token_logps(model, tokenizer, seq, device) for seq in sequences]
                loss = ar_preference_loss(
                    w.sum(),
                    l.sum(),
                    ref_chosen_logps=rw.sum(),
                    ref_rejected_logps=rl.sum(),
                    chosen_lengths=len(w),
                    rejected_lengths=len(l),
                    algo="dpo",
                    beta=section.dpo_beta,
                    kl_anchor_weight=section.kl_anchor_weight,
                )
                terms.append(record.weight * loss)
                continue
            if algo in ("simpo", "orpo"):
                w, l = [_token_logps(model, tokenizer, seq, device) for seq in sequences]
                args = w.sum(), l.sum(), len(w), len(l)
                loss = (
                    simpo_loss(*args, beta=section.simpo_beta, gamma=section.simpo_gamma)
                    if algo == "simpo"
                    else orpo_loss(*args, lam=section.orpo_lambda)
                )
                terms.append(record.weight * loss)
                continue
            for i, seq in enumerate(sequences):
                base = self._cached_token_logps(model, tokenizer, seq, device, section, f"{rec_tag}#kto{i}")
                ratio = _token_logps(model, tokenizer, seq, device) - base
                if algo == "tkto" and record.token_mask is not None:
                    with _record_errors(record.source_location or "TKTO record"):
                        mask = _normalized_token_mask(record.token_mask, ratio)
                    ratios.append((ratio.float() * mask).sum())
                    lengths.append(1)
                else:
                    ratios.append(ratio.float().sum())
                    lengths.append(len(ratio))
                desirable.append(record.is_desirable if isinstance(record, BinaryFeedbackRecord) else i == 0)
                weights.append(record.weight)
        if terms:
            return torch.stack(terms).mean()
        return kto_loss(
            torch.stack(ratios),
            lengths,
            desirable,
            beta=section.kto_beta,
            sample_weights=ratios[0].new_tensor(weights),
            running_baseline=self.kto_baseline,
        )

    def dit_loss(self, model, silence, batch, section, decoder, metrics, load, *, index):
        from arrietty.training.acemusic_flash_losses import sample_timestep

        grpo = section.dit_preference_algo == "flow_grpo"
        if grpo and getattr(section, "grpo_mode", None) == "tempflow_grpo":
            raise ConfigError("ACEMusic Flash does not support tempflow_grpo")
        record, paths = batch
        samples = [load(p) for p in paths]
        device = silence.device
        frames = min(
            section.dit_max_audio_frames, *(int(s.get("valid_frames", len(s["latents"]))) for s in samples)
        )
        if grpo:
            frames = min(frames, int(section.flow_grpo_max_seconds * 25))
        frames -= frames % 2
        if frames < 2:
            raise ConfigError("Preference training requires at least two valid frames")
        source = silence.repeat(math.ceil(frames / len(silence)), 1)[:frames]
        noise = torch.randn(source.shape, device=device)
        t = None if grpo else sample_timestep(section, device, index=index)
        args, masks = [], []
        for sample in samples:
            x = sample["latents"][:frames].to(device, torch.float32)
            codes = sample["music_tokens"][:frames].to(device, torch.long)
            mask = sample.get("frame_mask", torch.ones(frames))[:frames].to(device, torch.bool)
            prompt, lyric = (sample[k].to(silence) for k in ("prompt_h", "lyric_h"))
            if grpo:

                def velocity(value, time):
                    return model(value, source, mask.long(), codes, value.new_tensor([time]), prompt, lyric)

                return record.weight * flow_grpo_step(
                    model,
                    velocity,
                    noise,
                    decoder,
                    self.scorer,
                    prompt=record.prompt,
                    lyrics=record.lyrics,
                    group_size=section.flow_grpo_group_size,
                    max_seconds=section.flow_grpo_max_seconds,
                    steps=section.dit_steps,
                    kl_weight=section.anchor_alpha,
                )
            inputs = (
                torch.where(mask[:, None], x.lerp(noise, t), source),
                source,
                mask.long(),
                codes,
                t,
                prompt,
                lyric,
            )
            with torch.no_grad(), adapters_disabled(model):
                v_ref = model(*inputs).detach()
            pred = model(*inputs)
            args.extend((pred, v_ref, noise - x))
            masks.append(mask)
            metrics.add(t, _mse(pred, noise - x, mask).mean())
        options = dict(
            beta=section.crpo_beta,
            sft_weight=section.crpo_sft_weight,
            anchor_alpha=section.anchor_alpha,
            mask_w=masks[0],
            mask_l=masks[1],
        )
        if section.dit_preference_algo in ("flow_dpo", "mr_flow_dpo"):
            from arrietty.training.iterative_dpo import flow_dpo_loss, mr_flow_dpo_loss

            pred_w, ref_w, targ_w, pred_l, ref_l, targ_l = args
            kl_w = section.kl_anchor_weight if section.kl_anchor_weight else section.anchor_alpha
            min_margin = float(getattr(section, "iterative_dpo_min_margin", 0.0) or 0.0)
            if section.dit_preference_algo == "mr_flow_dpo":
                meta = getattr(record, "metadata", None) or {}
                raw_cw = meta.get("chosen_rewards")
                raw_rw = meta.get("rejected_rewards")
                if isinstance(raw_cw, dict) and isinstance(raw_rw, dict) and raw_cw and raw_cw.keys() == raw_rw.keys():
                    chosen_rw = {str(k): [float(v)] for k, v in raw_cw.items()}
                    rejected_rw = {str(k): [float(v)] for k, v in raw_rw.items()}
                elif getattr(record, "chosen_score", None) is not None and getattr(record, "rejected_score", None) is not None:
                    chosen_rw = [float(record.chosen_score)]
                    rejected_rw = [float(record.rejected_score)]
                else:
                    chosen_rw = None
                    rejected_rw = None
                return record.weight * mr_flow_dpo_loss(
                    pred_w,
                    pred_l,
                    targ_w,
                    targ_l,
                    v_ref_chosen=ref_w,
                    v_ref_rejected=ref_l,
                    chosen_rewards=chosen_rw,
                    rejected_rewards=rejected_rw,
                    min_reward_gap=min_margin,
                    margin=min_margin,
                    commercial_profile=bool(getattr(section, "commercial_profile", True)),
                    allow_non_commercial_rewards=bool(getattr(section, "allow_non_commercial_rewards", False)),
                    mask_chosen=masks[0],
                    mask_rejected=masks[1],
                    beta=section.crpo_beta,
                    sft_weight=section.crpo_sft_weight,
                    kl_anchor_weight=kl_w,
                )
            return record.weight * flow_dpo_loss(
                pred_w,
                pred_l,
                targ_w,
                targ_l,
                v_ref_chosen=ref_w,
                v_ref_rejected=ref_l,
                mask_chosen=masks[0],
                mask_rejected=masks[1],
                beta=section.crpo_beta,
                margin=min_margin,
                sft_weight=section.crpo_sft_weight,
                kl_anchor_weight=kl_w,
            )
        if section.dit_preference_algo == "spo":
            return record.weight * spo_flow_loss(*args, t=t, **options)
        return record.weight * crpo_flow_dpo_loss(*args, **options)


def _dataset(config, hooks=None):
    section = config.acemusic_flash
    scorer = CompositeRewardScorer(section, hooks=hooks)
    manifest = (
        flash.read_acemusic_flash_rows(config)
        if config.dataset.manifest_csv and config.dataset.manifest_csv.is_file()
        else []
    )
    records = load_preference_dataset(
        section.preference_dataset_path,
        reviews_dir=section.reviews_dir,
        project_root=section._project_root,
        manifest_root=(section._source_manifest or config.dataset.manifest_csv).parent if manifest else None,
        preference_source=section.preference_source,
        human_pair_weight=section.human_pair_weight,
        scorer=scorer,
        auto_candidates_per_prompt=section.auto_candidates_per_prompt,
        preference_min_margin=section.preference_min_margin,
        require_prompt=section.training_target != "dit",
    )
    if not section.preference_dataset_path and section.preference_source != "reviews":
        groups = {}
        for row in manifest:
            if row.audio_path:
                groups.setdefault((row.caption, row.lyrics), []).append(row.audio_path)
        n = section.auto_candidates_per_prompt
        for (caption, lyrics), candidates in groups.items():
            if section.training_target == "dit" and section.dit_preference_algo == "flow_grpo":
                records.append(BinaryFeedbackRecord(caption, lyrics, candidates[0], True, source="auto"))
            else:
                for start in range(0, len(candidates) - n + 1, n):
                    records.extend(
                        build_auto_preference_pairs(
                            candidates[start : start + n],
                            scorer=scorer,
                            prompt=caption,
                            lyrics=lyrics,
                            preference_min_margin=section.preference_min_margin,
                        )
                    )
    if not records:
        raise ConfigError(
            "No preference records. Supply selected reviews, preference JSONL or candidate groups above the margin."
        )
    if any(isinstance(r, BinaryFeedbackRecord) for r in records):
        if (section.training_target != "dit" and section.lm_preference_algo not in ("kto", "tkto")) or (
            section.training_target != "lm" and section.dit_preference_algo != "flow_grpo"
        ):
            raise ConfigError("Binary feedback requires KTO, TKTO or Flow GRPO conditioning")
    return records, manifest, scorer


def train_acemusic_flash_preference_lm(config, *, dataset=None, **kwargs):
    cache_dir = getattr(getattr(config, "trainer", None), "iterative_dpo_cache_dir", None)
    return flash._train_lm(
        config,
        preference=_PreferenceBatches(*(dataset or _dataset(config)), cache_dir=cache_dir),
        **kwargs,
    )


def train_acemusic_flash_preference_dit(config, *, dataset=None, **kwargs):
    from arrietty.training.acemusic_flash_dit import train_acemusic_flash_dit

    cache_dir = getattr(getattr(config, "trainer", None), "iterative_dpo_cache_dir", None)
    batches = _PreferenceBatches(
        *(dataset or _dataset(config)),
        grpo=config.acemusic_flash.dit_preference_algo == "flow_grpo",
        cache_dir=cache_dir,
    )
    return train_acemusic_flash_dit(config, preference=batches, **kwargs)


def _run_iterative_acemusic_flash_rounds(
    config,
    *,
    run_dir: Path,
    log_event,
    update_metrics,
    sample_callback,
    teacher_callback,
    decoder,
    hooks,
    rollout_callback=None,
):
    import json
    from functools import partial
    from arrietty.training.iterative_dpo import IterativeDpoConfig, IterativeDpoEngine

    section = config.acemusic_flash
    phase_isolation = bool(getattr(getattr(config, "trainer", None), "iterative_dpo_phase_isolation", True))
    manifest = (
        flash.read_acemusic_flash_rows(config)
        if config.dataset.manifest_csv and config.dataset.manifest_csv.is_file()
        else []
    )
    engine_cfg = IterativeDpoConfig(
        train_scorers=tuple(section.reward_components),
        eval_scorers=tuple(getattr(section, "eval_reward_components", ()) or ()),
        candidates_per_prompt=int(section.iterative_dpo_candidates_per_prompt),
        min_margin=float(section.iterative_dpo_min_margin),
        commercial_profile=bool(getattr(section, "commercial_profile", True)),
        allow_non_commercial_rewards=bool(getattr(section, "allow_non_commercial_rewards", False)),
        allow_circular_eval=bool(getattr(section, "allow_circular_eval", False)),
        strict_phase_isolation=phase_isolation,
        cache_reference_predictions=bool(getattr(section, "cache_reference_predictions", True)),
        reward_clip_value=float(getattr(section, "reward_clip_value", 3.0)),
    )
    engine = IterativeDpoEngine(engine_cfg)

    groups: dict[tuple[str, str], list[Path]] = {}
    for row in manifest:
        if row.audio_path:
            groups.setdefault((row.caption, row.lyrics), []).append(row.audio_path)

    if rollout_callback is None and not groups:
        # Fallback when pre-built preference JSONL/reviews are supplied with rounds == 1:
        if int(section.iterative_dpo_rounds) > 1:
            raise ConfigError(
                "acemusic_flash iterative_dpo_rounds > 1 requires candidate groups in dataset.manifest_csv "
                "or an explicit rollout_callback"
            )
        records, manifest_rows, scorer = _dataset(config, hooks)
        if phase_isolation and section.dit_preference_algo != "flow_grpo":
            del scorer
            scorer = None
        data = (records, manifest_rows, scorer)
        return flash._train_targets(
            config,
            run_dir,
            log_event,
            update_metrics,
            sample_callback,
            teacher_callback,
            decoder,
            partial(train_acemusic_flash_preference_lm, dataset=data),
            partial(train_acemusic_flash_preference_dit, dataset=data),
        )

    prompts = [
        {"prompt_id": f"prompt_{idx}", "prompt": caption, "lyrics": lyrics}
        for idx, (caption, lyrics) in enumerate(groups.keys())
    ] or [{"prompt_id": "prompt_0", "prompt": "", "lyrics": ""}]

    total_rounds = int(section.iterative_dpo_rounds)
    round_summaries = []
    last_result = None

    for round_idx in range(total_rounds):
        def _rollout(prompt_text: str, lyrics_text: str, k: int, _r: int = round_idx):
            if rollout_callback is not None:
                return rollout_callback(prompt_text, lyrics_text, k, _r)
            pool = groups.get((prompt_text, lyrics_text), [])
            if len(pool) < 2:
                raise ConfigError(
                    f"Prompt {prompt_text!r} has fewer than 2 candidate audio files for iterative DPO rollout"
                )
            start = (_r * k) % len(pool)
            ordered = (pool[start:] + pool[:start])
            chosen_pool = [ordered[i % len(ordered)] for i in range(k)]
            return [{"audio": path, "audio_path": str(path)} for path in chosen_pool]

        def _make_scorer():
            return CompositeRewardScorer(section, hooks=hooks)

        def _dpo_update(scored_pairs):
            pref_records = [
                PreferencePair(
                    prompt=sp.prompt,
                    lyrics=sp.lyrics,
                    chosen_audio=Path(sp.chosen.payload["audio"]),
                    rejected_audio=Path(sp.rejected.payload["audio"]),
                    weight=1.0,
                    source=f"iterative_dpo_r{round_idx + 1}",
                    chosen_score=sp.chosen_score,
                    rejected_score=sp.rejected_score,
                    metadata={
                        "chosen_rewards": dict(sp.chosen_breakdown),
                        "rejected_rewards": dict(sp.rejected_breakdown),
                        "reward_gap": sp.reward_gap,
                    },
                )
                for sp in scored_pairs
            ]
            # Phase 3 runs with scorer=None so no reward model shares VRAM with generator update.
            round_data = (pref_records, manifest, None)
            round_dir = run_dir if total_rounds == 1 else (run_dir / f"round_{round_idx + 1}")
            round_dir.mkdir(parents=True, exist_ok=True)
            return flash._train_targets(
                config,
                round_dir,
                log_event,
                update_metrics,
                sample_callback if round_idx == total_rounds - 1 else None,
                teacher_callback,
                decoder,
                partial(train_acemusic_flash_preference_lm, dataset=round_data),
                partial(train_acemusic_flash_preference_dit, dataset=round_data),
            )

        pairs, last_result = engine.run_round(
            prompts,
            rollout_fn=_rollout,
            scorer_factory=_make_scorer,
            update_fn=_dpo_update,
        )
        round_summaries.append({"round": round_idx + 1, "pairs": len(pairs)})
        log_event(
            "info",
            "iterative_dpo",
            f"Completed iterative DPO round {round_idx + 1}/{total_rounds}.",
            {"round": round_idx + 1, "pairs": len(pairs)},
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "iterative_dpo_rounds.json").write_text(
        json.dumps(
            {
                "rounds_completed": engine.round_index,
                "phase_trace": list(engine.phase_trace),
                "rounds": round_summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return last_result


def train_acemusic_flash_preference(
    config,
    *,
    run_dir,
    log_event,
    update_metrics,
    sample_callback=None,
    teacher_callback=None,
    decoder=None,
    hooks=None,
    rollout_callback=None,
):
    from copy import deepcopy
    from functools import partial
    from arrietty.configs.acemusic_flash import _validate_options

    config = deepcopy(config)
    section = config.acemusic_flash
    _validate_options(section, getattr(config, "preference_rl", None))
    if section.training_target == "both":
        if section.lm_preference_algo == "none":
            section.training_target = "dit"
        elif section.dit_preference_algo == "none":
            section.training_target = "lm"
    if getattr(section, "iterative_dpo_enabled", False) and section.dit_preference_algo != "flow_grpo":
        return _run_iterative_acemusic_flash_rounds(
            config,
            run_dir=Path(run_dir),
            log_event=log_event,
            update_metrics=update_metrics,
            sample_callback=sample_callback,
            teacher_callback=teacher_callback,
            decoder=decoder,
            hooks=hooks,
            rollout_callback=rollout_callback,
        )
    data = _dataset(config, hooks)
    log_event("info", "preferences", "Loaded preference dataset.", {"records": len(data[0])})
    return flash._train_targets(
        config,
        Path(run_dir),
        log_event,
        update_metrics,
        sample_callback,
        teacher_callback,
        decoder,
        partial(train_acemusic_flash_preference_lm, dataset=data),
        partial(train_acemusic_flash_preference_dit, dataset=data),
    )
