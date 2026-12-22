from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from arrietty.config import RunConfig
from arrietty.training.precompute_store import PrecomputeStore, precompute_requested, source_signature


LatentFn = Callable[[RunConfig, Any, list[str], Any], Any]


def build_tango_batches(config: RunConfig, bundle: Any, dataset: Any, device: Any, latent_fn: LatentFn) -> list[dict[str, Any]] | None:
    if not precompute_requested(config):
        return None
    import torch

    loader = torch.utils.data.DataLoader(dataset, batch_size=config.trainer.batch_size, shuffle=False)
    store = PrecomputeStore(config, f"{config.trainer.backend}_encoded")
    model_root = config.trainer.checkpoints_dir / config.trainer.model_variant
    model_identity = [source_signature(path) for path in sorted(model_root.iterdir()) if path.is_file()]
    output: list[dict[str, Any]] = []
    for index, batch in enumerate(loader):
        captions = list(batch["caption"])
        identity = {
            "format": 2, "model": model_identity,
            "duration": config.audio_diffusion.duration_seconds,
            "precision": config.trainer.precision, "objective": config.audio_diffusion.objective,
            "batch": index, "captions": captions,
            "audio": [source_signature(Path(path)) for path in batch.get("audio_path", [])],
            "chosen": [source_signature(Path(path)) for path in batch.get("chosen_audio_path", [])],
            "rejected": [source_signature(Path(path)) for path in batch.get("rejected_audio_path", [])],
            "vae": config.trainer.precompute_vae_latents,
            "conditioning": config.trainer.precompute_conditioning_embeddings,
        }

        def build(batch=batch, captions=captions) -> dict[str, Any]:
            payload: dict[str, Any] = {"caption": captions}
            if config.trainer.precompute_vae_latents:
                if config.audio_diffusion.objective == "dpo":
                    payload["chosen_latents"] = latent_fn(config, bundle, list(batch["chosen_audio_path"]), device).cpu()
                    payload["rejected_latents"] = latent_fn(config, bundle, list(batch["rejected_audio_path"]), device).cpu()
                else:
                    payload["latents"] = latent_fn(config, bundle, list(batch["audio_path"]), device).cpu()
            else:
                for key in ("audio_path", "chosen_audio_path", "rejected_audio_path"):
                    if key in batch: payload[key] = list(batch[key])
            if config.trainer.precompute_conditioning_embeddings:
                with torch.no_grad():
                    embeds, mask = bundle.model.encode_text(captions)
                payload.update(embeds=embeds.cpu(), mask=mask.cpu())
            return payload

        cached, _ = store.get(identity, build)
        output.append(cached)
    return output


def tango_loss(model: Any, latents: Any, embeds: Any, mask: Any, *, flow=None, weights=None) -> Any:
    import torch

    device = latents.device
    scheduler = model.noise_scheduler
    scheduler.set_timesteps(scheduler.num_train_timesteps, device=device)
    if model.uncondition and weights is None:
        selected = torch.rand(latents.shape[0], device=device) < 0.1
        embeds = embeds.clone(); embeds[selected] = 0
    if flow:
        timesteps, noise = flow.draw(latents, bins=scheduler.num_train_timesteps)
    else:
        timesteps = torch.randint(0, scheduler.num_train_timesteps, (latents.shape[0],), device=device).long()
        noise = torch.randn_like(latents)
    noisy = scheduler.add_noise(latents, noise, timesteps)
    target = scheduler.get_velocity(latents, noise, timesteps) if scheduler.config.prediction_type == "v_prediction" else noise

    def predict():
        return _tango_prediction(model, noisy, timesteps, embeds, mask)

    if flow:
        return flow.loss(predict, target, timesteps / scheduler.num_train_timesteps, weights=weights,
                         loss_fn=lambda pred, truth, _: _snr_loss(model, timesteps, pred, truth))
    return _snr_loss(model, timesteps, predict(), target)


def _snr_loss(model, timesteps, prediction, target):
    import torch

    if model.snr_gamma is None:
        return torch.nn.functional.mse_loss(prediction.float(), target.float())
    snr = model.compute_snr(timesteps)
    weights = torch.stack([snr, model.snr_gamma * torch.ones_like(timesteps)], 1).min(1)[0] / snr
    loss = torch.nn.functional.mse_loss(prediction.float(), target.float(), reduction="none")
    return (loss.mean(dim=list(range(1, loss.ndim))) * weights).mean()


def tango_dpo_loss(model: Any, chosen: Any, rejected: Any, embeds: Any, mask: Any, beta: float, *, metrics=None) -> Any:
    """TANGO2 DPO loss using a paired diffusion draw and the adapter-free base as reference."""
    import torch

    if chosen.shape != rejected.shape:
        raise ValueError("TANGO2 DPO chosen and rejected latent batches must have identical shapes")
    if chosen.shape[0] != embeds.shape[0] or chosen.shape[0] != mask.shape[0]:
        raise ValueError("TANGO2 DPO conditioning batch size does not match the latent batch size")

    scheduler = model.noise_scheduler
    scheduler.set_timesteps(scheduler.num_train_timesteps, device=chosen.device)
    batch_size = chosen.shape[0]
    base_timesteps = torch.randint(
        0, scheduler.num_train_timesteps, (batch_size,), device=chosen.device
    ).long()
    timesteps = torch.cat((base_timesteps, base_timesteps), dim=0)
    base_noise = torch.randn_like(chosen)
    noise = torch.cat((base_noise, base_noise), dim=0)
    latents = torch.cat((chosen, rejected), dim=0)
    paired_embeds = torch.cat((embeds, embeds), dim=0)
    paired_mask = torch.cat((mask, mask), dim=0)
    if model.uncondition:
        selected = torch.rand(batch_size, device=chosen.device) < 0.1
        selected = torch.cat((selected, selected), dim=0)
        paired_embeds = paired_embeds.clone()
        paired_embeds[selected] = 0

    noisy = scheduler.add_noise(latents, noise, timesteps)
    target = (
        scheduler.get_velocity(latents, noise, timesteps)
        if scheduler.config.prediction_type == "v_prediction" else noise
    )
    policy = _tango_prediction(model, noisy, timesteps, paired_embeds, paired_mask)
    policy_losses = _per_example_mse(policy, target)
    if metrics:
        for t, loss in zip(timesteps, policy_losses):
            metrics.add(t / scheduler.num_train_timesteps, loss)

    with _adapter_free_reference(model.unet), torch.no_grad():
        reference = _tango_prediction(model, noisy, timesteps, paired_embeds, paired_mask)
        reference_losses = _per_example_mse(reference, target)

    policy_chosen, policy_rejected = policy_losses.chunk(2)
    ref_chosen, ref_rejected = reference_losses.chunk(2)
    inside = -0.5 * beta * (
        (policy_chosen - policy_rejected) - (ref_chosen - ref_rejected)
    )
    return -torch.nn.functional.logsigmoid(inside).mean()


def _tango_prediction(model: Any, noisy: Any, timesteps: Any, embeds: Any, mask: Any) -> Any:
    model_input = noisy
    if model.set_from == "pre-trained":
        model_input = model.group_in(noisy.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()
    prediction = model.unet(model_input, timesteps, embeds, encoder_attention_mask=mask).sample
    if model.set_from == "pre-trained":
        prediction = model.group_out(prediction.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()
    return prediction


def _per_example_mse(prediction: Any, target: Any) -> Any:
    import torch

    loss = torch.nn.functional.mse_loss(prediction.float(), target.float(), reduction="none")
    return loss.mean(dim=tuple(range(1, loss.ndim)))


@contextmanager
def _adapter_free_reference(unet: Any):
    from arrietty.training.peft_native import ADAPTER_TYPES, adapters_disabled

    modules = list(unet.modules())
    if any(isinstance(module, ADAPTER_TYPES) for module in modules):
        with adapters_disabled(unet):
            yield
        return
    training = [module.training for module in modules]
    adapter_layers: list[tuple[Any, bool]] = []
    for module in modules:
        enable = getattr(module, "enable_adapters", None)
        disabled = getattr(module, "disable_adapters", None)
        if callable(enable) and isinstance(disabled, bool):
            adapter_layers.append((module, disabled))
    if not adapter_layers:
        raise RuntimeError(
            "TANGO2 DPO reference requires injected PEFT adapter layers, but none were found in the UNet"
        )
    try:
        unet.eval()
        for module, _disabled in adapter_layers:
            module.enable_adapters(False)
        yield
    finally:
        for module, was_disabled in adapter_layers:
            module.enable_adapters(not was_disabled)
        for module, was_training in zip(modules, training):
            module.training = was_training


def offload_tango_components(config: RunConfig, bundle: Any) -> None:
    if not config.trainer.offload_after_precompute:
        return
    if config.trainer.precompute_vae_latents:
        bundle.vae.to("cpu"); bundle.stft.to("cpu")
    if config.trainer.precompute_conditioning_embeddings:
        bundle.model.text_encoder.to("cpu")
    if str(config.trainer.device).startswith("cuda"):
        import torch

        torch.cuda.empty_cache()
