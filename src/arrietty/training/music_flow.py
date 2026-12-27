"""Shared opt-in adapter and paired prediction lifecycle for music denoisers."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import FlowOptions, preference_training


def pairs_for(config):
    if not preference_training(config):
        return []
    from arrietty.training.preference_io import PreferencePair

    policy = config.preference_rl
    if policy.dit_preference_algo == "flow_grpo":
        raise ConfigError(
            "Flow-GRPO is on-policy and does not use paired preference datasets; use FlowTraining.grpo_step()."
        )
    if policy.dit_preference_algo not in ("crpo", "flow_dpo", "mr_flow_dpo"):
        raise ConfigError(
            "Music diffusion preferences require dit_preference_algo in ('crpo', 'flow_dpo', 'mr_flow_dpo', 'flow_grpo')"
        )
    reward = getattr(config, "reward_scorer", None)
    pairs = policy.dataset(scorer=reward.scorer() if reward else None)
    if not pairs or not all(isinstance(p, PreferencePair) for p in pairs):
        raise ConfigError("Expected chosen and rejected audio pairs for preference training")
    return pairs


def pair_items(pairs, make):
    """Keep the two halves aligned even when shuffling or accumulating batches."""
    return [make(getattr(pair, side), pair) for side in ("chosen_audio", "rejected_audio") for pair in pairs]


def native_requested(config):
    lora = config.lora
    return (bool(getattr(lora, "adapter_options", lambda: {})())
            or getattr(lora, "lora_pro_enabled", False)
            or getattr(lora, "loraplus_lr_ratio", 1) != 1
            or getattr(lora, "loraplus_lr_embedding", 0) > 0
            or getattr(lora, "ema_mode", "none") in ("power", "exp")
            or getattr(lora, "dop_enabled", False) or bool(getattr(lora, "anchor_alpha", 0))
            or preference_training(config))


@dataclass
class NativeAdapter:
    metadata: dict

    def save(self, model, directory):
        import torch
        from arrietty.training.lora_utils import lora_state_dict

        directory.mkdir(parents=True, exist_ok=True)
        torch.save(lora_state_dict(model), directory / "lora.pt")
        (directory / "adapter_config.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")
        return directory


def inject_native(config, model, targets=None, **calibration):
    from arrietty.training import lora_utils

    lora = config.lora
    model.requires_grad_(False)
    options = lora_utils.adapter_options(config)
    matched = lora_utils.apply_lora_adapters(
        model, target_modules=list(targets or lora.target_modules), rank=lora.rank, alpha=lora.alpha,
        dropout=lora.dropout, bias_mode=lora.bias, **options, **calibration,
    )
    if not matched:
        raise ConfigError("No matching native adapter projections")
    if options.get("fisher_ppx_enabled"):
        options["rank_map"] = model.fisher_rank_map
    return NativeAdapter(dict(format="arrietty-native-v1", backend=config.trainer.backend,
                              base_model=config.trainer.model_variant, rank=lora.rank, alpha=lora.alpha,
                              bias=lora.bias, target_modules=matched, adapter_options=options))


def load_native(model, directory, backend, variant=None):
    """Recognize only explicitly marked checkpoints, leaving old loaders intact."""
    from arrietty.training import lora_utils

    path = Path(directory) / "adapter_config.json"
    if not path.is_file() or not (path.parent / "lora.pt").is_file():
        return False
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("format") != "arrietty-native-v1":
        return False
    if meta["backend"] != backend or (variant and meta["base_model"] != variant):
        raise ConfigError("Native adapter base model mismatch")
    model.requires_grad_(False)
    lora_utils.apply_lora_adapters(
        model, target_modules=meta["target_modules"], rank=meta["rank"], alpha=meta["alpha"],
        dropout=0, bias_mode=meta["bias"], **meta["adapter_options"],
    )
    lora_utils.load_lora_state(model, path.parent)
    model.requires_grad_(False)
    return True


def has_stack(config):
    policy = getattr(config, "multilora_stack", None)
    return bool(policy and policy.multilora_slots)


def stack(model, config):
    from arrietty.training.lora_utils import inference_stack

    return inference_stack(model, config, "dit")


def optimizer(model, config):
    from arrietty.training.lora_utils import configured_optimizer

    return configured_optimizer(model, config)


class FlowTraining:
    """One instance per run. Pair losses always use matched time, noise and frozen predictions."""

    def __init__(self, config, model, section):
        from arrietty.training import flow_losses

        self.model = model
        self.options = FlowOptions(**{f.name: getattr(section, f.name, f.default) for f in fields(FlowOptions)})
        self.policy = config.preference_rl if preference_training(config) else None
        self.allow_non_commercial_rewards = bool(
            getattr(getattr(config, "reward_scorer", None), "allow_non_commercial_rewards", False)
            or getattr(self.policy, "allow_non_commercial_rewards", False)
        )
        lora = getattr(config, "lora", None)
        self.anchor = getattr(lora, "anchor_alpha", 0) or float(getattr(lora, "dop_enabled", False))
        if (self.anchor or self.policy) and lora.bias != "none":
            raise ConfigError("Use lora.bias=none for a frozen preservation or preference reference")
        self.metrics = flow_losses.TimestepMetrics() if self.options.timestep_metrics else None
        mode = getattr(lora, "ema_mode", "none")
        self.ema = flow_losses.PowerEMA(model, lora.ema_power, mode=mode) if mode in ("power", "exp") else None
        self.custom_time = (
            self.options.timestep_sampling != "uniform"
            or self.options.timestep_mode != "continuous"
            or self.options.num_timestep_buckets > 0
            or self.options.flow_shift != 1
        )
        self.repa_schedule = None
        self.midi_repa_schedule = None
        self.custom_loss = bool(self.options.repa_weight or self.custom_time or self.policy or self.metrics or self.anchor
                                or self.options.midi_repa_weight or self.options.self_flow_weight
                                or self.options.min_snr_gamma
                                or self.options.dispersive_weight or self.options.contrastive_fm_weight)

    def set_total_steps(self, total_steps):
        from arrietty.training.flow_losses import RepaSchedule

        o = self.options
        self.repa_schedule = RepaSchedule(total_steps, mode=o.repa_schedule_mode, max_weight=o.repa_weight,
                                          stop_fraction=o.repa_stop_fraction, min_weight=o.repa_min_weight)
        if o.midi_repa_weight:
            self.midi_repa_schedule = RepaSchedule(
                total_steps, mode=o.repa_schedule_mode, max_weight=o.midi_repa_weight,
                stop_fraction=o.repa_stop_fraction, min_weight=o.repa_min_weight,
            )

    def repa_weight_at(self, step):
        if self.repa_schedule is None:
            if step and self.options.repa_weight and self.options.repa_schedule_mode != "constant":
                raise ConfigError("Call set_total_steps before using a nonconstant REPA schedule")
            return self.options.repa_weight
        return self.repa_schedule.weight_at(step)

    def is_repa_active(self, step):
        return self.repa_weight_at(step) > 0

    def draw(self, clean, *, bins=None, default=None, clamp=False):
        import torch
        from arrietty.training import flow_losses

        n = len(clean) // 2 if self.policy else len(clean)
        noise = torch.randn_like(clean[:n])
        if not self.custom_time and default is not None:
            t = default(n)
        elif not self.custom_time and bins:
            t = torch.randint(0, bins, (n,), device=clean.device)
        else:
            cursor = getattr(self, "_sample_index", 0)
            t = torch.cat([
                flow_losses.sample_timestep(self.options, clean.device, index=cursor + i)
                for i in range(n)
            ])
            self._sample_index = cursor + n
            if clamp and not self.custom_time:
                t = t.clamp(0.05, 0.95)
            if bins:
                t = (t * bins).long().clamp_max(bins - 1)
        if self.policy:
            t, noise = t.repeat(2), torch.cat([noise, noise])
        return t, noise

    def loss(self, predict, target, time, *, weights=None, mask=None, loss_fn=None, noise_to_clean=False,
             step=None, repa_loss_fn=None, reward_pairs=None, hidden=None, midi_targets=None,
             midi_projector=None, midi_mask=None, clean=None, noise=None, self_flow_predict_fn=None,
             self_flow_projector=None):
        """predict() may return (prediction, mask) for stochastic masked denoisers."""
        if self.policy and getattr(self.policy, "dit_preference_algo", None) == "flow_grpo":
            raise ConfigError("Flow-GRPO is on-policy; call FlowTraining.grpo_step() instead of loss().")
        import torch
        from arrietty.training import flow_losses, peft_native, preference_losses

        repa_weight = 0 if self.policy else self.repa_weight_at(step or 0)
        if repa_weight and repa_loss_fn is None:
            raise ConfigError("repa_weight > 0 requires an alignment source (repa_loss_fn) on this backend")
        if self.options.midi_repa_weight:
            if hidden is None or midi_targets is None or not callable(midi_projector):
                raise ConfigError("MIDI-REPA requires hidden, midi_targets and midi_projector")
            if self.midi_repa_schedule is None and self.options.repa_schedule_mode != "constant" and step:
                raise ConfigError("Call set_total_steps before using a nonconstant MIDI-REPA schedule")
        original_predict = None
        if self.options.self_flow_weight:
            if not callable(self_flow_predict_fn) or not torch.is_tensor(clean) or not torch.is_tensor(noise):
                raise ConfigError("Self-Flow requires clean, noise and self_flow_predict_fn")
            noise_t = 1.0 - time if noise_to_clean else time
            high_noise, low_noise = flow_losses.sample_self_flow_timestep_pair(
                noise_t, t_gap=self.options.self_flow_t_gap,
            )
            student_t = 1.0 - high_noise if noise_to_clean else high_noise
            teacher_t = 1.0 - low_noise if noise_to_clean else low_noise
            if (clean.shape != noise.shape or clean.ndim < 2 or clean.device != noise.device
                    or len(clean) != len(target) or student_t.shape != (len(clean),)
                    or not torch.isfinite(clean).all() or not torch.isfinite(noise).all()):
                raise ConfigError("Expected matching finite clean and noise tensors and one timestep per sample")
            start, end = (noise, clean) if noise_to_clean else (clean, noise)

            def paired_prediction(t):
                fraction = t.to(clean).reshape(len(clean), *([1] * (clean.ndim - 1)))
                return self_flow_predict_fn(start + fraction * (end - start), t)

            # A closure built for the original time cannot predict at a clamped endpoint.
            if not torch.equal(student_t, time):
                original_predict = predict
                time = student_t

                def predict():
                    return paired_prediction(student_t)

        reference = None
        if self.policy or self.anchor:
            # Replay stochastic masking with the same draw without advancing the training RNG twice.
            devices = [target.device.index] if target.is_cuda else []
            with torch.no_grad(), torch.random.fork_rng(devices=devices), peft_native.adapters_disabled(self.model):
                reference = predict()
                if isinstance(reference, tuple):
                    reference = reference[0]
                reference = reference.detach()
        prediction = predict()
        if isinstance(prediction, tuple):
            prediction, mask = prediction
        elif original_predict is not None and mask is None:
            # Only the original closure may know which frames were masked.
            devices = [target.device.index] if target.is_cuda else []
            with torch.no_grad(), torch.random.fork_rng(devices=devices):
                original = original_predict()
                if isinstance(original, tuple):
                    mask = original[1]
        if prediction.shape != target.shape:
            raise ConfigError("Denoiser prediction and target shapes differ")
        pred, truth = prediction.float(), target.float()
        if mask is not None:
            active = mask.expand_as(pred).bool()
            if not active.flatten(1).any(1).all():
                raise ConfigError("No active prediction frames")
        else:
            active = None

        def valid(value, i):
            return value[i][active[i]] if active is not None else value[i]

        if self.metrics:
            for i, t in enumerate(time):
                self.metrics.add(t, (valid(pred, i) - valid(truth, i)).square().mean())
        if self.policy:
            n = len(pred) // 2
            if len(pred) != 2 * n or len(weights) != n:
                raise ConfigError("Expected matched preference halves")
            terms = []
            algo = getattr(self.policy, "dit_preference_algo", "crpo")
            for i, weight in enumerate(weights):
                if algo in ("flow_dpo", "mr_flow_dpo"):
                    from arrietty.training.iterative_dpo import flow_dpo_loss, mr_flow_dpo_loss

                    pw = valid(pred, i).reshape(1, -1)
                    pl = valid(pred, i + n).reshape(1, -1)
                    rw = valid(reference, i).reshape(1, -1)
                    rl = valid(reference, i + n).reshape(1, -1)
                    tw = valid(truth, i).reshape(1, -1)
                    tl = valid(truth, i + n).reshape(1, -1)
                    min_margin = float(getattr(self.policy, "iterative_dpo_min_margin", 0.0) or 0.0)
                    kl_w = self.anchor or getattr(self.policy, "kl_anchor_weight", 0.1)
                    if algo == "mr_flow_dpo":
                        pair_item = reward_pairs[i] if reward_pairs is not None and i < len(reward_pairs) else None
                        meta = getattr(pair_item, "metadata", None) or (pair_item if isinstance(pair_item, dict) else {})
                        raw_cw = getattr(pair_item, "chosen_breakdown", None) or meta.get("chosen_rewards")
                        raw_rw = getattr(pair_item, "rejected_breakdown", None) or meta.get("rejected_rewards")
                        if isinstance(raw_cw, dict) and isinstance(raw_rw, dict) and raw_cw and raw_cw.keys() == raw_rw.keys():
                            chosen_rw = {str(k): [float(v)] for k, v in raw_cw.items()}
                            rejected_rw = {str(k): [float(v)] for k, v in raw_rw.items()}
                        elif getattr(pair_item, "chosen_score", None) is not None and getattr(pair_item, "rejected_score", None) is not None:
                            chosen_rw = [float(pair_item.chosen_score)]
                            rejected_rw = [float(pair_item.rejected_score)]
                        else:
                            chosen_rw = None
                            rejected_rw = None
                        terms.append(float(weight) * mr_flow_dpo_loss(
                            pw, pl, tw, tl, v_ref_chosen=rw, v_ref_rejected=rl,
                            chosen_rewards=chosen_rw, rejected_rewards=rejected_rw,
                            min_reward_gap=min_margin, margin=min_margin,
                            commercial_profile=bool(getattr(self.policy, "commercial_profile", True)),
                            allow_non_commercial_rewards=self.allow_non_commercial_rewards,
                            beta=self.policy.crpo_beta, sft_weight=self.policy.crpo_sft_weight,
                            kl_anchor_weight=kl_w,
                        ))
                    else:
                        terms.append(float(weight) * flow_dpo_loss(
                            pw, pl, tw, tl, v_ref_chosen=rw, v_ref_rejected=rl,
                            beta=self.policy.crpo_beta, margin=min_margin,
                            sft_weight=self.policy.crpo_sft_weight, kl_anchor_weight=kl_w,
                        ))
                else:
                    args = [valid(value, j).reshape(1, -1) for j in (i, i + n) for value in (pred, reference, truth)]
                    terms.append(float(weight) * preference_losses.crpo_flow_dpo_loss(
                        *args, beta=self.policy.crpo_beta, sft_weight=self.policy.crpo_sft_weight,
                        anchor_alpha=self.anchor or 0.1,
                    ))
            loss = torch.stack(terms).mean()
        else:
            if loss_fn:
                loss = loss_fn(prediction, target, mask)
            elif self.options.min_snr_gamma:
                snr_time = (1.0 - time) if noise_to_clean else time
                per_item = torch.stack([
                    flow_losses.apply_min_snr_weight(
                        (valid(pred, i) - valid(truth, i)).square().mean(),
                        snr_time[i],
                        self.options.min_snr_gamma,
                    )
                    for i in range(len(pred))
                ])
                loss = per_item.mean()
            elif active is not None:
                loss = (pred[active] - truth[active]).square().mean()
            else:
                loss = torch.nn.functional.mse_loss(pred, truth)
            if loss_fn and self.options.min_snr_gamma:
                snr_time = (1.0 - time) if noise_to_clean else time
                loss = flow_losses.apply_min_snr_weight(loss, snr_time, self.options.min_snr_gamma)
            if self.anchor:
                error = (pred - reference.float()).square()
                loss = loss + self.anchor * (error[active] if active is not None else error).mean()
        if self.options.dispersive_weight:
            features = pred if active is None else pred.masked_fill(~active, 0)
            loss = loss + self.options.dispersive_weight * flow_losses.dispersive_loss(features.flatten(1))
        if self.options.contrastive_fm_weight:
            loss = loss + self.options.contrastive_fm_weight * flow_losses.contrastive_fm_loss(pred, truth, active)
        if repa_weight:
            loss = loss + repa_weight * repa_loss_fn()
        if self.options.midi_repa_weight:
            alignment = flow_losses.midi_repa_loss(
                midi_projector, hidden, midi_targets, mask=midi_mask, schedule=self.midi_repa_schedule, step=step or 0,
            )
            loss = loss + (self.options.midi_repa_weight if self.midi_repa_schedule is None else 1.0) * alignment
        if self.options.self_flow_weight:
            with torch.no_grad():
                teacher = paired_prediction(teacher_t)
                if isinstance(teacher, tuple):
                    teacher = teacher[0]
            loss = loss + self.options.self_flow_weight * flow_losses.self_flow_consistency_loss(
                prediction, teacher, t_high=high_noise, t_low=low_noise, mask=active,
                mode=self.options.self_flow_loss_mode,
                projector=self_flow_projector,
            )
        return loss

    def grpo_step(self, velocity, initial, decoder, scorer, *, sampler, prompt="", lyrics="",
                  steps=15, max_seconds=15.0, sample_rate=48000, latent_fps=25.0, generator=None):
        """Run one generalized on-policy Flow-GRPO step using policy hyperparameters."""
        if not self.policy or self.policy.dit_preference_algo != "flow_grpo":
            raise ConfigError("FlowTraining.grpo_step requires preference_rl.dit_preference_algo=flow_grpo")
        return self.policy.objective("dit")(
            self.model,
            velocity,
            initial,
            decoder,
            scorer,
            sampler=sampler,
            prompt=prompt,
            lyrics=lyrics,
            max_seconds=max_seconds,
            steps=steps,
            generator=generator,
            sample_rate=sample_rate,
            latent_fps=latent_fps,
        )

    def step(self):
        if self.ema:
            self.ema.update()
        return self.metrics.values() if self.metrics else {}

    def finalize(self):
        """Install the average only for final export. Periodic checkpoints retain live weights."""
        if self.ema:
            import torch

            with torch.no_grad():
                for key, value in self.ema.shadow.items():
                    self.ema.params[key].copy_(value)


def rhythm_loss(flow, examples, predict, *, weights=None, clamp=False):
    """Use one text/cache context per song. Only pad for paired noise and loss reduction."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    clean = pad_sequence([x["target"][0] for x in examples], batch_first=True)
    t, noise = flow.draw(clean, clamp=clamp)
    noisy = torch.lerp(noise, clean, t[:, None, None].to(clean))
    lengths = torch.as_tensor([int(x.get("latent_length", x["target"].shape[1])) for x in examples],
                              device=clean.device)
    mask = torch.arange(clean.shape[1], device=clean.device)[None, :] < lengths[:, None]

    def forward():
        results = [predict(row, noisy[i:i+1, :row["target"].shape[1]], t[i:i+1])[0]
                   for i, row in enumerate(examples)]
        return pad_sequence(results, batch_first=True)

    return flow.loss(forward, clean - noise, t, weights=weights, mask=mask.unsqueeze(-1), noise_to_clean=True)
