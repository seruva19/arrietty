"""Shared native adapters and review objectives for music token models."""

from __future__ import annotations

import json
import random
from contextlib import contextmanager
from pathlib import Path

from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import AR_BACKENDS, RewardPolicy, preference_training
from arrietty.training.music_flow import has_stack as has_stack, inject_native, load_native, native_requested


def enabled(config):
    return getattr(config.trainer, "backend", None) in AR_BACKENDS and (
        native_requested(config) or getattr(config.trainer, "optimizer_type", "") in ("muon", "came", "prodigy")
    )


def inject(model, config, targets=None):
    """Keep the original module hierarchy for custom forward methods and caches."""
    adapter = inject_native(config, model, targets)
    model._music_adapter = adapter
    return adapter


def save(model, path, **kwargs):
    adapter = getattr(model, "_music_adapter", None)
    if adapter is not None:
        return adapter.save(model, Path(path))
    return model.save_pretrained(str(path), **kwargs)


def resume(model, path):
    from arrietty.training.lora_utils import json_ready, load_lora_state

    meta = json.loads((Path(path) / "adapter_config.json").read_text(encoding="utf-8"))
    def recipe(data):
        return json_ready({k: v for k, v in data.items() if k not in {"step", "epoch", "loss", "base_sha256"}})

    if not isinstance(meta, dict) or recipe(meta) != recipe(model._music_adapter.metadata):
        raise ConfigError("Native adapter recipe differs from the saved checkpoint")
    load_lora_state(model, Path(path))


def native_file(path):
    return path is not None and (Path(path) / "lora.pt").is_file()


def load(model, config, path):
    if not native_file(path):
        return False
    if not load_native(model, path, config.trainer.backend, config.trainer.model_variant):
        raise ConfigError(f"Invalid native adapter at {path}")
    return True


def stack(model, config):
    from arrietty.training.lora_utils import inference_stack

    return inference_stack(model, config, "lm")


def adamw(model, config, parameters):
    """Preserve the original AdamW group and order on the legacy path."""
    import torch

    if enabled(config):
        return optimizer(model, config)
    return torch.optim.AdamW(parameters, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay)


def optimizer(model, config):
    from arrietty.training.lora_utils import configured_optimizer

    return configured_optimizer(model, config)


class Average:
    """Track only successful optimizer steps, including when AMP skips a step."""

    def __init__(self, model, config, optimizer, resume_dir=None, *, preferences=None):
        import torch

        if getattr(config.trainer, "resume_mode", None) == "weights":
            resume_dir = None
        self.baseline = getattr(preferences, "baseline", None)
        if resume_dir is not None:
            root = Path(resume_dir)
            root = root if root.is_dir() else root.parent
            if self.baseline is not None and (root / "kto_baseline.pt").is_file():
                value = torch.load(root / "kto_baseline.pt", map_location="cpu", weights_only=True)
                if not isinstance(value, torch.Tensor) or value.ndim or not value.isfinite():
                    raise ConfigError("Invalid KTO baseline")
                self.baseline.value = value.detach().float()
        self.ema = None
        if getattr(getattr(config, "lora", None), "ema_mode", None) not in ("power", "exp"):
            return
        from arrietty.training.flow_losses import PowerEMA

        self.ema = PowerEMA(model, config.lora.ema_power, mode=config.lora.ema_mode)
        if not self.ema.params:
            raise ConfigError("PowerEMA requires trainable native adapter parameters")
        if resume_dir is not None:
            path = root / "power_ema.pt"
            if path.exists():
                state = torch.load(path, map_location="cpu", weights_only=True)
                self.ema.load_state_dict(state)
                with torch.no_grad():
                    for key, value in state.get("live", {}).items():
                        self.ema.params[key].copy_(value)
        optimizer.register_step_post_hook(lambda *_: self.ema.update())

    def checkpoint(self, path, *, final=False):
        import torch

        if self.baseline is not None and self.baseline.value is not None:
            Path(path).mkdir(parents=True, exist_ok=True)
            torch.save(self.baseline.value.detach().cpu(), Path(path) / "kto_baseline.pt")
        if self.ema is None or not self.ema.step:
            return

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        state = self.ema.state_dict()
        if final:
            state["live"] = {k: v.detach().cpu().clone() for k, v in self.ema.params.items()}
            with torch.no_grad():
                for key, value in self.ema.shadow.items():
                    self.ema.params[key].copy_(value)
        torch.save(state, path / "power_ema.pt")


def token_logps(logits, targets, mask=None):
    import torch

    if mask is None:
        mask = targets != -100
    return -torch.nn.functional.cross_entropy(logits[mask].float(), targets[mask].long(), reduction="none")


def records(config):
    if not preference_training(config):
        return []
    policy = config.preference_rl
    if policy.lm_preference_algo == "none":
        raise ConfigError("Select an LM preference objective")
    if config.lora.bias != "none":
        raise ConfigError("LM preferences require a frozen base with lora.bias=none")
    scorer = (getattr(config, "reward_scorer", None) or RewardPolicy()).scorer()
    try:
        reviews = policy.dataset(scorer=scorer)
    finally:
        del scorer
        if getattr(getattr(config, "trainer", None), "iterative_dpo_phase_isolation", True):
            import gc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
    if not reviews:
        raise ConfigError("No matching LM preference records")
    if policy.lm_preference_algo in ("dpo", "simpo", "orpo") and any(hasattr(r, "audio") for r in reviews):
        raise ConfigError("DPO, SimPO and ORPO require chosen and rejected audio")
    return reviews


def paths(record):
    return (record.audio,) if hasattr(record, "audio") else (record.chosen_audio, record.rejected_audio)


def candidates(reviews, make):
    return [make(path, rec, str(i) + "-" + str(j))
            for i, rec in enumerate(reviews) for j, path in enumerate(paths(rec))]


def from_manifest(reviews, rows, audio_path):
    """Resolve conditioned examples without fabricating reference audio or codec tokens."""
    index = {}
    for row in rows:
        path = audio_path(row)
        if not path:
            continue
        key = Path(path).resolve()
        if key in index:
            raise ConfigError(f"Ambiguous reviewed audio in training manifest: {path}")
        index[key] = row
    try:
        return candidates(reviews, lambda path, *_: index[path.resolve()])
    except KeyError as exc:
        raise ConfigError(f"Reviewed audio must appear in the training split: {exc}") from exc


def grouped(reviews, rows):
    if not reviews:
        return rows
    result = []
    offset = 0
    for rec in reviews:
        end = offset + len(paths(rec))
        result.append((rec, rows[offset:end]))
        offset = end
    if offset != len(rows):
        raise ConfigError("Missing or extra preference examples")
    return result


class ReviewDataset:
    def __init__(self, dataset, reviews):
        self.dataset = dataset
        self.groups = grouped(reviews, list(range(len(dataset))))

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        record, indices = self.groups[index]
        return record, [self.dataset[i] for i in indices]


def collate(groups, *, collator):
    return [r for r, _ in groups], collator([row for _, rows in groups for row in rows])


@contextmanager
def _reference(model):
    import torch
    from arrietty.training.peft_native import adapters_disabled

    device = next(model.parameters()).device
    state = random.getstate()
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []), adapters_disabled(model):
            yield
    finally:
        random.setstate(state)


class Preferences:
    """Reduce only supervised tokens. Replay stochastic masks for the frozen KTO reference."""

    def __init__(self, config, model):
        self.model = model
        self.policy = config.preference_rl if preference_training(config) else None
        self._ref_cache: dict[str, object] = {}
        scheduled_sampling_active = (
            getattr(getattr(config, "trainer", None), "backend", None) == "heartlib"
            and float(getattr(getattr(config, "heartlib", None), "scheduled_sampling_max_probability", 0.0) or 0.0) > 0.0
        )
        self._cache_enabled = bool(
            self.policy
            and getattr(self.policy, "cache_reference_predictions", False)
            and not scheduled_sampling_active
        )
        self._cache_dir = getattr(getattr(config, "trainer", None), "iterative_dpo_cache_dir", None)
        if self._cache_enabled and self._cache_dir is not None:
            import torch
            cache_file = Path(self._cache_dir) / "ar_reference_logps.pt"
            if cache_file.is_file():
                self._ref_cache = dict(torch.load(cache_file, map_location="cpu", weights_only=True))
        if self.policy:
            from arrietty.training.preference_losses import _KTOBaseline

            self.objective = self.policy.objective("lm")
            if self.policy.lm_preference_algo in ("kto", "tkto"):
                self.baseline = _KTOBaseline()

    def _row_cache_key(self, record, slot_idx: int) -> str:
        rec_key = (
            str(getattr(record, "audio", ""))
            or f"{getattr(record, 'chosen_audio', '')}|{getattr(record, 'rejected_audio', '')}"
            or repr(id(record))
        )
        return f"{rec_key}#{slot_idx}"

    def _persist_ref_cache(self) -> None:
        if self._cache_enabled and self._cache_dir is not None:
            import torch
            cache_dir = Path(self._cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self._ref_cache, cache_dir / "ar_reference_logps.pt")

    def example(self, item, predict):
        if not self.policy:
            return predict(item)
        record, rows = item
        if self.policy.lm_preference_algo in ("dpo", "kto", "tkto"):
            # Replay a single candidate at a time. Adapter dropout changes the next RNG position.
            reference, scores = [], []
            cache_dirty = False
            for slot_idx, row in enumerate(rows):
                key = self._row_cache_key(record, slot_idx)
                if self._cache_enabled and key in self._ref_cache:
                    cached_ref = self._ref_cache[key]
                else:
                    with _reference(self.model):
                        cached_ref = predict(row).detach().flatten()
                    if self._cache_enabled:
                        self._ref_cache[key] = cached_ref.cpu()
                        cache_dirty = True
                scores_val = predict(row)
                reference.append(cached_ref.to(scores_val.device))
                scores.append(scores_val)
            if cache_dirty:
                self._persist_ref_cache()
            return self.batch([record], lambda: scores, reference=reference)
        return self.batch([record], lambda: [predict(row) for row in rows])

    def batch(self, reviews, predict, *, reference=None):
        import torch

        algo = self.policy.lm_preference_algo
        binary = algo in ("kto", "tkto")
        needs_ref = binary or algo == "dpo"
        if needs_ref and reference is None:
            with _reference(self.model):
                reference = [x.detach().flatten() for x in predict()]
        scores = [x.float().flatten() for x in predict()]
        if any(not x.numel() for x in scores):
            raise ConfigError("No supervised completion tokens")
        if needs_ref:
            if [x.shape for x in scores] != [x.shape for x in reference]:
                raise ConfigError("Frozen reference token counts differ")
        if binary:
            scores = [x - y for x, y in zip(scores, reference)]
        terms = []
        ref_groups = grouped(reviews, reference) if algo == "dpo" else None
        for idx, (record, values) in enumerate(grouped(reviews, scores)):
            if binary:
                flags = [record.is_desirable] if hasattr(record, "audio") else [True, False]
                lengths = [x.numel() for x in values]
                mask = None
                if algo == "tkto":
                    weights = record.token_mask
                    if weights is not None and any(len(weights) != n for n in lengths):
                        raise ConfigError("TKTO token_mask must match each supervised completion")
                    mask = torch.nn.utils.rnn.pad_sequence([
                        torch.tensor(weights if weights is not None else [1.] * n, device=values[0].device, dtype=torch.float64)
                        for n in lengths
                    ], batch_first=True)
                loss = self.objective(torch.nn.utils.rnn.pad_sequence(values, batch_first=True),
                                      lengths, flags, token_mask=mask, running_baseline=self.baseline)
            elif algo == "dpo":
                assert ref_groups is not None
                win, lose = values
                ref_win, ref_lose = ref_groups[idx][1]
                loss = self.objective(
                    win.sum(),
                    lose.sum(),
                    ref_chosen_logps=ref_win.sum(),
                    ref_rejected_logps=ref_lose.sum(),
                    chosen_lengths=win.numel(),
                    rejected_lengths=lose.numel(),
                )
            else:
                win, lose = values
                loss = self.objective(win.sum(), lose.sum(), win.numel(), lose.numel())
            terms.append(record.weight * loss)
        return torch.stack(terms).mean()


def merge(model, backend, policy, variant=None):
    """Materialize static deltas for pipelines that serialize or offload their base."""
    import torch
    from arrietty.training.multilora import export_single_file_safetensors

    controller = policy.controller()
    controller.validate_export({})
    deltas = {}
    with controller.attach(model, "lm", controller.native_entries(backend, variant), export=deltas):
        pass
    if not deltas:
        raise ConfigError("No active LM adapters")
    if policy.multilora_export_path:
        export_single_file_safetensors(
            policy.multilora_export_path,
            deltas,
            {"backend": backend},
            export_format=getattr(policy, "multilora_export_format", "arrietty"),
        )
    with torch.no_grad():
        for key, delta in deltas.items():
            name = key.removeprefix("lm.")
            layer = model.get_submodule(name.removesuffix(".bias"))
            param = layer.bias if name.endswith(".bias") else layer.weight
            param.add_(delta.to(param))
    return model


def merge_one(model, backend, path, scale=1.0, variant=None):
    from arrietty.configs.music_policies import MultiLoraSlot, MultiLoraStack

    return merge(model, backend, MultiLoraStack((MultiLoraSlot(Path(path), lm_scale=scale),)), variant)
