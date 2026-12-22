"""Native Text2midi inference and output-projection LoRA."""
from __future__ import annotations

import pickle
import sys

from arrietty.config import ConfigError
from arrietty.training.model_optimization import optimize_loaded_model

ADAPTER_FILE = "text2midi-projection.pt"


def _load(config):
    import torch
    from transformers import T5Tokenizer

    settings = config.audio_midi
    source = settings.upstream_source
    checkpoint = settings.native_checkpoint
    if source is None or not (source / "model" / "transformer_model.py").is_file():
        raise ConfigError("Provide the upstream Text2midi source directory.")
    if checkpoint is None or not checkpoint.is_file():
        raise ConfigError("Provide the local Text2midi checkpoint.")
    vocab = checkpoint.with_name("vocab_remi.pkl")
    if not vocab.is_file():
        raise ConfigError("Place the upstream vocab_remi.pkl next to the Text2midi checkpoint.")

    sys.path.insert(0, str(source))
    try:
        from model.transformer_model import Transformer

        # Upstream distributes the tokenizer as a pickle alongside its weights.
        with vocab.open("rb") as stream:
            remi = pickle.load(stream)
        cfg = getattr(remi, "config", None)
        if cfg is not None:
            try:
                from miditok import REMI, TokenizerConfig
                for attr, val in vars(TokenizerConfig()).items():
                    if not hasattr(cfg, attr):
                        setattr(cfg, attr, val)
                for attr, val in vars(REMI(cfg)).items():
                    if not hasattr(remi, attr):
                        setattr(remi, attr, val)
            except Exception:
                pass
        device = torch.device(config.trainer.device)
        model = Transformer(len(remi), 768, 8, 2048, 18, 1024, False, 8, device=device)
    finally:
        sys.path.pop(0)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval(), T5Tokenizer.from_pretrained("google/flan-t5-base"), remi, device


def fit(config, rows, manifest, directory, update_metrics):
    from torch import nn
    from torch.nn.utils import parametrize

    model, tokenizer, remi, device = _load(config)
    model.requires_grad_(False)
    weight = model.projection.weight
    rank = config.lora.rank
    if not 0 < rank <= min(weight.shape):
        raise ConfigError("Text2midi projection LoRA rank exceeds the projection dimensions.")

    class LowRankUpdate(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = nn.Parameter(weight.new_empty(rank, weight.shape[1]))
            self.up = nn.Parameter(weight.new_zeros(weight.shape[0], rank))
            nn.init.kaiming_uniform_(self.down)

        def forward(self, original):
            return original + (self.up @ self.down) * (config.lora.alpha / rank)

    adapter = LowRankUpdate()
    parametrize.register_parametrization(model.projection, "weight", adapter)
    # Text2midi fits its output projection with the base model in eval mode.
    with optimize_loaded_model(model, config, device=device, mode="infer"):
        _fit_loaded(config, rows, manifest, directory, update_metrics, model, tokenizer, remi, device, adapter)


def _fit_loaded(config, rows, manifest, directory, update_metrics, model, tokenizer, remi, device, adapter):
    import torch
    from torch.nn import functional as F

    rank = config.lora.rank
    from arrietty.training.lora_utils import configured_optimizer

    roles = {"down": "slow", "up": "fast"}
    optimizer = configured_optimizer(adapter, config, weight_decay=0.01, role_overrides=roles)
    examples = []
    for row in rows:
        caption, name = (row.get("caption") or "").strip(), (row.get("midi_path") or "").strip()
        if not caption or not name or not (manifest.parent / name).is_file():
            raise ConfigError("Text2midi training requires caption and midi_path for every row.")
        sequence = remi.encode(manifest.parent / name)
        if isinstance(sequence, list) or not sequence.ids:
            raise ConfigError("Text2midi training requires a nonempty single-stream REMI sequence.")
        ids = torch.tensor([[1, *sequence.ids[:2046], 2]], device=device, dtype=torch.long)
        examples.append((caption, ids))

    total = config.trainer.epochs * len(examples)
    step = 0
    for epoch in range(config.trainer.epochs):
        for caption, ids in examples:
            inputs = tokenizer(caption, return_tensors="pt", truncation=True).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs.input_ids, inputs.attention_mask, ids[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
            if not torch.isfinite(loss):
                raise ConfigError("Non-finite Text2midi training loss.")
            loss.backward()
            optimizer.step()
            step += 1
            update_metrics(step, total, {"global_step": step, "epoch": epoch + 1, "loss": loss.item()})
    torch.save({
        "up": (adapter.up.detach().cpu() * (config.lora.alpha / rank)),
        "down": adapter.down.detach().cpu(),
    }, directory / ADAPTER_FILE)


def generate(config, output, preset):
    import torch

    prompt = config.audio_midi.prompt.strip()
    if not prompt:
        raise ConfigError("Provide a text prompt for Text2midi.")
    model, tokenizer, remi, device = _load(config)
    with torch.inference_mode():
        if preset.get("projection_lora"):
            path = config.eval.adapter_path
            directory = path if path.is_dir() else path.parent
            state = torch.load(directory / ADAPTER_FILE, map_location=device, weights_only=True)
            model.projection.weight.add_(state["up"] @ state["down"])
        model.requires_grad_(False)
        with optimize_loaded_model(model, config, device=device, mode="infer"):
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
            tokens = model.generate(inputs.input_ids, inputs.attention_mask, max_len=2000, temperature=1.0)
    remi.decode(tokens[0].tolist()).dump_midi(str(output))
