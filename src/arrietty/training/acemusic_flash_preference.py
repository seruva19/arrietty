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

    def __init__(self, records, manifest, scorer, *, grpo=False):
        self.records, self.scorer = records, scorer
        self.kto_baseline = _KTOBaseline()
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

    def lm_loss(self, model, tokenizer, batch, device, section):
        algo = section.lm_preference_algo
        terms, ratios, lengths, desirable, weights = [], [], [], [], []
        for record, sequences in batch:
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
                with torch.no_grad(), adapters_disabled(model):
                    base = _token_logps(model, tokenizer, seq, device).detach()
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

        record, paths = batch
        samples = [load(p) for p in paths]
        device = silence.device
        frames = min(
            section.dit_max_audio_frames, *(int(s.get("valid_frames", len(s["latents"]))) for s in samples)
        )
        grpo = section.dit_preference_algo == "flow_grpo"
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
    return flash._train_lm(config, preference=_PreferenceBatches(*(dataset or _dataset(config))), **kwargs)


def train_acemusic_flash_preference_dit(config, *, dataset=None, **kwargs):
    from arrietty.training.acemusic_flash_dit import train_acemusic_flash_dit

    batches = _PreferenceBatches(
        *(dataset or _dataset(config)), grpo=config.acemusic_flash.dit_preference_algo == "flow_grpo"
    )
    return train_acemusic_flash_dit(config, preference=batches, **kwargs)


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
):
    from copy import deepcopy
    from functools import partial
    from arrietty.configs.acemusic_flash import _validate_options

    config = deepcopy(config)
    section = config.acemusic_flash
    _validate_options(section)
    if section.training_target == "both":
        if section.lm_preference_algo == "none":
            section.training_target = "dit"
        elif section.dit_preference_algo == "none":
            section.training_target = "lm"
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
