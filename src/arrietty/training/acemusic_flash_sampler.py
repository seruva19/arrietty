"""Native rectified-flow integration and composable ACE Music adapters."""

from __future__ import annotations

import json
import math
from importlib import import_module
from pathlib import Path

import torch

from arrietty.configs.acemusic_flash import MultiLoraSlot
from arrietty.config_base import ConfigError
from arrietty.training import multilora
from arrietty.training.multilora import (
    flow_schedule as flow_schedule,
    projected_guidance as projected_guidance,
    _adams_bashforth as _adams_bashforth,
    sample_dit_flow as sample_dit_flow,
    merge_multiple_adapters as merge_multiple_adapters,
)



def detect_optimal_runtime_backend(capability=None, available=None, *, device=None):
    if capability is None:
        if not torch.cuda.is_available():
            return "pytorch"
        capability = torch.cuda.get_device_capability(device)

    def installed(package):
        try:
            import_module(package)
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError):
            return False
        return True

    available = available or installed
    if capability >= (8, 9) and all(available(name) for name in (
        "vllm", "vllm.model_executor.models.qwen3_5", "acemusic.backend.pytorch.lm",
    )):
        return "vllm"
    if capability >= (8, 0) and all(available(name) for name in (
        "triton", "acemusic.backend.pytorch.nanovllm", "acemusic.backend.pytorch.lm_nanovllm",
    )):
        return "nanovllm"
    return "pytorch"


def export_single_file_safetensors(path, deltas, metadata=None):
    return multilora.export_single_file_safetensors(path, deltas, {"backend": "acemusic_flash", **(metadata or {})})


def _projection_names(model, layout):
    """Translate expanded LM visits back to the physical names recorded during training."""
    for name, layer in model.named_modules():
        if not isinstance(layer, torch.nn.Linear):
            continue
        if layout and name.startswith("model.layers.") and name.count(".") >= 3:
            _, _, logical, suffix = name.split(".", 3)
            if not logical.isdecimal() or int(logical) >= len(layout):
                raise ConfigError(f"Unknown logical LM layer in {name}")
            index = int(logical)
            if hasattr(model.model.layers[index], "loop"):
                suffix = suffix.removeprefix("layer.")
            name = f"model.layers.{layout[index]}.{suffix}"
        yield name


class MultiLoraController(multilora.MultiLoraController):
    def _projections(self, model, target, root, meta, layout, scaled, index):
        from safetensors import torch as st
        from arrietty.training import acemusic_flash as flash

        state = flash._load_adapter_state(torch, st, Path(root))
        gates = state.pop("model.loop.visit_gates", None)
        core = range(0)
        if target == "lm" and (meta.get("loop_pass_aware") or meta.get("loop_residual_scaling")
                               or gates is not None or "loop_layout" in meta):
            sizes, depth = meta.get("loop_layout"), meta.get("loop_depth")
            if (not isinstance(sizes, (tuple, list)) or len(sizes) != 3
                    or any(type(n) is not int or n < 0 for n in sizes) or not sizes[1]
                    or type(depth) is not int or depth < 1 or not layout
                    or sizes[0] + sizes[1] * depth + sizes[2] != len(layout)):
                raise ConfigError("Missing or invalid LM adapter loop layout or depth")
            prefix, width, suffix = sizes
            core = range(prefix, prefix + width)
            expected = list(range(prefix)) + list(core) * depth + list(range(core.stop, core.stop + suffix))
            if expected != list(layout):
                raise ConfigError("LM adapter loop layout does not match the runtime")
            if meta.get("loop_residual_scaling"):
                scaled.add(index)
            if ((gates is not None) != bool(meta.get("loop_pass_aware"))
                    or gates is not None and gates.shape != (depth,)):
                raise ConfigError("LM adapter visit gates do not match runtime depth")
        available = _projection_names(model, layout)
        for name, parts in flash._adapter_modules(state, target, meta, available=available).items():
            local = flash.module_metadata(meta, name)
            destinations = [(name, 1.0)]
            if layout and name.startswith("model.layers."):
                _, _, physical, suffix = name.split(".", 3)
                destinations = []
                for logical, layer in enumerate(layout):
                    if layer == int(physical):
                        boundary = "layer." if hasattr(model.model.layers[logical], "loop") else ""
                        gate = float(gates[len(destinations)]) if gates is not None and layer in core else 1.0
                        destinations.append((f"model.layers.{logical}.{boundary}{suffix}", gate))
            if not destinations:
                raise ConfigError(f"Unknown LM projection {name}")
            for key, gate in destinations:
                yield key, gate, parts, local

    def _scale_inputs(self, model, target, layout, scaled, handles):
        if scaled:
            for layer in model.model.layers:
                if hasattr(layer, "loop"):
                    def scale_input(module, args, loop=layer.loop):
                        if not any(self.scales(target)[i] for i in scaled):
                            return args
                        write = loop.write
                        return (write + (args[0] - write) / math.sqrt(len(layout)), *args[1:])
                    handles.append(layer.layer.register_forward_pre_hook(scale_input))


def resolve_stack(config, adapters):
    from arrietty.training import acemusic_flash as flash

    section = config.acemusic_flash
    slots = list(section.multilora_slots)
    if len(slots) + bool(adapters) > 16:
        raise ConfigError("At most 16 adapters including the selected checkpoint are supported")
    stack = {"lm": {}, "dit": {}}
    for i, slot in enumerate(slots):
        path = flash._adapter_root(Path(slot.adapter_path))
        meta = flash.validate_acemusic_flash_adapter(config, path)
        if meta.get("phases_done") == ["dit"]:
            raise ConfigError("Incomplete ACE Music Flash bundle")
        for target in stack:
            if not getattr(slot, target + "_scale"):
                continue
            if meta["target"] == "both":
                child = path / (target + "_adapter")
                child_meta = flash.validate_acemusic_flash_adapter(config, child)
                if child_meta["target"] != target:
                    raise ConfigError("Invalid Multi-LoRA bundle")
                stack[target][i] = (child, child_meta)
            elif meta["target"] == target:
                stack[target][i] = (path, meta)
    if adapters:
        for target, adapter in adapters.items():
            stack[target][len(slots)] = adapter
        slots.append(MultiLoraSlot(next(iter(adapters.values()))[0]))
    controller = MultiLoraController(slots, section.multilora_merge_method)
    if section.multilora_export_path:
        controller.validate_export(stack["lm"], section.lora_skip_early_steps)
    return controller, stack


def filter_probabilities(probs, min_p, typical_p):
    probs = probs.masked_fill(probs < min_p * probs.max(), 0)
    probs = probs / probs.sum()
    if typical_p < 1:
        surprise = -probs.clamp_min(1e-30).log()
        order = (surprise - (probs * surprise).sum()).abs().argsort()
        ordered = probs[order]
        probs[order[ordered.cumsum(0) - ordered >= typical_p]] = 0
    return probs / probs.sum()


def _lm_worker():
    """Run the pinned Transformers stage protocol with adapter hooks and music token filters."""
    import argparse
    from contextlib import ExitStack
    from acemusic.backend.pytorch import lm_transformers as runtime

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--settings", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    controller = MultiLoraController([MultiLoraSlot(**item) for item in settings["slots"]], settings["method"])

    class MusicLM(runtime.AceMusicFlashTransformersLM):
        def sample(self, state, **kwargs):
            self.limit = max(1, kwargs["limit"])
            controller.set_step(len(state["ids"]), self.limit)
            return super().sample(state, **kwargs)

        def pick(self, logits, stage, recipe, history, generator):
            controller.set_step(len(history) + 1, self.limit)
            if stage != "music" or (not settings["min_p"] and settings["typical_p"] == 1):
                return super().pick(logits, stage, recipe, history, generator)
            logits = logits.masked_fill(self.mask(stage), -torch.inf)
            logits = runtime.penalize(logits, history, recipe["penalty"], recipe["window"])
            probs = runtime.truncate((logits / recipe["temperature"]).softmax(-1),
                                     top_k=recipe["top_k"], top_p=recipe["top_p"])
            probs = filter_probabilities(probs, settings["min_p"], settings["typical_p"])
            return torch.multinomial(probs, 1, generator=generator).item()

    with ExitStack() as context:
        def load():
            lm = MusicLM(args.checkpoint, device=args.device, dtype=args.dtype)
            entries = {int(i): pair for i, pair in settings["adapters"].items()}
            export = {} if settings["export"] else None
            context.enter_context(controller.attach(lm.model, "lm", entries,
                                                    layout=runtime.logical_layout(lm.loop_depth), export=export))
            if export:
                from safetensors.torch import save_file
                save_file(export, settings["export"])
            return lm

        runtime.serve(load, args.checkpoint, backend="transformers")


def run_acemusic_flash_with_steering(model, fn, slots=None, *, orthogonalize: bool = True):
    """Run an ACE-Music Flash DiT forward/sampling callable with optional MusicRFM steering."""
    from arrietty.training.activation_steering import steering_session_or_noop

    with steering_session_or_noop(model, slots, backend_id="acemusic_flash", orthogonalize=orthogonalize):
        return fn()


@torch.inference_mode()
def render_native(config, paths, session, controller, entries, lm_export, edit=None, *, steering_slots=None):
    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
    from acemusic.lm.conditions import Condition, format_condition
    from arrietty.training import acemusic_flash as flash
    from arrietty.training import acemusic_flash_dit as dit

    section = config.acemusic_flash
    device = torch.device(config.trainer.device)
    dtype = flash._dtype(torch, config.trainer.precision, device=device)
    tokens = session.state["music_tokens"]
    # Allow up to two 25 Hz frames for duration rounding, before even-length DiT padding.
    if edit is not None and (not len(tokens) or abs(len(tokens) - edit.frames) > 2):
        raise ConfigError(f"LM returned {len(tokens)} music tokens for {edit.frames} edit latent frames")
    condition = Condition(**session.state["condition"])
    encode = dit._load_text(paths["DiT"], device, dtype)
    prompt, lyrics = encode(condition.caption, condition.lyrics, condition.duration_seconds,
                            texts=format_condition(condition))
    del encode
    dit._release(device)
    if edit is not None:
        from arrietty.training.acemusic_flash_edit import encode_reference
        reference = encode_reference(edit, device, paths["spec encoder"])
        dit._release(device)
    model, silence = dit.load_dit(paths["DiT"], device, dtype)
    codes = torch.tensor(tokens, device=device, dtype=torch.long)
    if edit is not None:
        codes = codes[torch.arange(edit.frames, device=device).clamp_max(len(codes) - 1)]
    frames = len(codes)
    size = frames + frames % 2
    source = silence.repeat(math.ceil(size / len(silence)), 1)[:size]
    codes = torch.cat((codes, codes[-1:].expand(size - frames)))
    mask = (torch.arange(size, device=device) < frames).long()
    prompt, lyrics = prompt.to(device, dtype), lyrics.to(device, dtype)
    rng = torch.Generator(device=device).manual_seed(session.options["seed"])
    noise = torch.randn((1, size, 128), generator=rng, device=device)
    export = {} if section.multilora_export_path else None

    def velocity(x, t, drop=False):
        value = torch.where(mask[:, None].bool(), x[0], source)
        return model(value, source, mask, codes, torch.tensor([t], device=device, dtype=torch.float32),
                     torch.zeros_like(prompt) if drop else prompt, torch.zeros_like(lyrics) if drop else lyrics,
                     drop_audio=drop).unsqueeze(0)

    from arrietty.training.activation_steering import steering_session_or_noop

    active_steering = steering_slots if steering_slots is not None else getattr(section, "steering_slots", None)
    with controller.attach(model, "dit", entries, export=export), \
            steering_session_or_noop(model, active_steering, backend_id="acemusic_flash"):
        latent = sample_dit_flow(
            velocity, **(edit.conditioning(noise, reference) if edit is not None else {"initial": noise}),
            steps=section.dit_steps, solver=section.sampler_solver,
            sampler_flow_shift=section.sampler_flow_shift, unconditional=lambda x, t: velocity(x, t, True),
            cfg_scale=section.cfg_scale, apg_enabled=section.apg_enabled, apg_momentum=section.apg_momentum,
            apg_norm_threshold=section.apg_norm_threshold, apg_eta=section.apg_eta,
            guidance_interval_start=section.guidance_interval_start, guidance_interval_end=section.guidance_interval_end,
            lora_skip_early_steps=section.lora_skip_early_steps, controller=controller, generator=rng,
        )[0, :frames]
    model = None
    dit._release(device)
    if export is not None:
        if lm_export.is_file():
            from safetensors.torch import load_file
            export.update(load_file(lm_export))
        if not export:
            raise ConfigError("No active adapters to export")
        export_single_file_safetensors(section.multilora_export_path, export, {"method": controller.method})
    audio = AceMusicFlashAudioDecoder(paths["audio decoder"], device).decode(latent).cpu().numpy()
    if edit is not None:
        edit.rendered = edit.stitch(audio)
    session.timeline.latent = latent.cpu().numpy()
    session.timeline.validate_latent()
    session.append(0, audio)
    session.timeline.committed = len(audio)


def native_pipeline(Pipeline, commands, config, paths, session, adapters, edit=None, *, steering_slots=None):
    from dataclasses import asdict

    section = config.acemusic_flash
    controller, stack = resolve_stack(config, adapters)
    command = list(commands["lm"])
    lm_export = session.directory / "lm_deltas.safetensors"
    if stack["lm"] or section.lm_min_p or section.lm_typical_p != 1:
        module = "acemusic.backend.pytorch.lm_transformers"
        if module not in command:
            raise ConfigError("LM adapter stacking, min-p and typical-p require the Transformers backend")
        settings = session.directory / "lm_settings.json"
        settings.write_text(json.dumps({
            "slots": [asdict(slot) for slot in controller.slots], "method": controller.method,
            "adapters": stack["lm"], "min_p": section.lm_min_p, "typical_p": section.lm_typical_p,
            "export": str(lm_export) if section.multilora_export_path else None,
        }, default=str), encoding="utf-8")
        command[command.index(module)] = "arrietty.training.acemusic_flash_sampler"
        command.extend(["--settings", str(settings)])

    class NativePipeline(Pipeline):
        def render_whole(self, session, collect_condition=None):
            render_native(
                config, paths, session, controller, stack["dit"], lm_export, edit, steering_slots=steering_slots
            )

    return NativePipeline({"lm": command}, session.directory / "logs", staged=True, quiet=True)


if __name__ == "__main__":
    _lm_worker()
