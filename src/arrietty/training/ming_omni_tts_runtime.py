"""Model runtime for Ming-omni-tts-0.5B: the dense BailingMM model rebuilt from upstream's own modules.

`modeling_bailingmm.BailingMMNativeForConditionalGeneration` cannot be imported as shipped on Arrietty's stack: it imports
the MoE model file at module scope (`modeling_bailing_moe.py`, which needs `transformers.utils.import_utils.
is_torch_fx_available`, removed in Transformers 5), and the audio tokenizer imports `audio_encoder.py`, which raises
unless flash-attn is installed although the released config never builds it (`semantic_module_kwargs: null`). So the
container is restated here with the same attribute names - `model`, `audio`, `linear_proj_audio`, `flowloss`,
`stop_head`, `spk_head` - so the released `model.safetensors` loads by name, strictly; the heavy modules (the flow-matching
DiT head, the patch aggregator, the 12.5 Hz audio VAE with its ISTFT head) are the vendored files, imported unmodified
under a private package name with `audio_encoder` replaced by a stub.

Deliberate differences from upstream are documented in the notice:

* Attention is PyTorch SDPA, not flash-attn 2 (not installed on the target stack). The VAE's Qwen2 backbones keep their
  64-frame causal sliding window, which Transformers applies in its SDPA masks.
* Audio is decoded in one pass (`use_cache=False`), upstream's own commented "non-streaming decode" alternative, instead
  of chunk-by-chunk streaming.
* Modules are built on the target device with real initialisation and then overwritten by the checkpoint, never on the
  meta device, so non-persistent buffers (rotary tables, the ISTFT window) hold real values.
"""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any

VENDOR_PACKAGE = "_ming_omni_tts_vendor"
SAMPLE_RATE = 44_100
FRAME_HOP = 882  # VAE input frame, 50 Hz
VAE_PATCH = 4  # frames per latent: 12.5 Hz latents
LLM_PATCH = 4  # latents per LLM step: 3.125 Hz
HISTORY = 32  # latents of history the flow head sees
LATENT_DIM = 64
WAVE_ALIGN = FRAME_HOP * VAE_PATCH * LLM_PATCH  # 14,112 samples = one LLM step; upstream's pad_waveform
TIED = ("model.lm_head.weight",)  # Qwen2.5-0.5B ties the output head to the input embedding

PROMPTS = {
    "music": "Please generate music based on the following description.\n",
    "sound": "Please generate audio events based on given text.\n",
}
BGM_KEYS = ("Genre", "Mood", "Instrument", "Theme", "Duration")
LORA_SCOPES = ("model", "flowloss", "linear_proj_audio")  # the VAE (`audio`) is never adapted


def import_vendor(vendor_dir: Path) -> types.SimpleNamespace:
    """Import the vendored modules as `_ming_omni_tts_vendor.*`, with the flash-attn-only `audio_encoder` stubbed."""
    vendor_dir = Path(vendor_dir).resolve()
    if not (vendor_dir / "fm" / "flowloss.py").is_file():
        raise FileNotFoundError(f"Ming-omni-tts vendored source not found under {vendor_dir}")
    package = sys.modules.get(VENDOR_PACKAGE)
    if package is None or list(getattr(package, "__path__", [])) != [str(vendor_dir)]:
        for name in [n for n in sys.modules if n == VENDOR_PACKAGE or n.startswith(VENDOR_PACKAGE + ".")]:
            del sys.modules[name]
        package = types.ModuleType(VENDOR_PACKAGE)
        package.__path__ = [str(vendor_dir)]
        sys.modules[VENDOR_PACKAGE] = package
    importlib.import_module(f"{VENDOR_PACKAGE}.audio_tokenizer")
    stub_name = f"{VENDOR_PACKAGE}.audio_tokenizer.audio_encoder"
    if stub_name not in sys.modules:
        stub = types.ModuleType(stub_name)

        class WhisperAudioEncoder:  # the released config sets semantic_module_kwargs to null, so this is never built
            @classmethod
            def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("Ming-omni-tts: the semantic audio encoder is not part of the released 0.5B model")

        stub.WhisperAudioEncoder = WhisperAudioEncoder
        sys.modules[stub_name] = stub
    flowloss = importlib.import_module(f"{VENDOR_PACKAGE}.fm.flowloss")
    dit = importlib.import_module(f"{VENDOR_PACKAGE}.fm.dit")
    vae = importlib.import_module(f"{VENDOR_PACKAGE}.audio_tokenizer.modeling_audio_vae")
    vae_config = importlib.import_module(f"{VENDOR_PACKAGE}.audio_tokenizer.configuration_audio_vae")
    return types.SimpleNamespace(FlowLoss=flowloss.FlowLoss, Aggregator=dit.Aggregator, AudioVAE=vae.AudioVAE,
                                 AudioVAEconfig=vae_config.AudioVAEconfig)


def _sdpa(backbone: dict[str, Any]) -> dict[str, Any]:
    patched = dict(backbone)
    patched["_attn_implementation"] = "sdpa"
    patched["attn_implementation"] = "sdpa"
    return patched


def build_model(checkpoint_dir: Path, vendor_dir: Path, device: Any) -> Any:
    """The container on `device`, weights loaded strictly (only the tied output head may be absent), in bfloat16."""
    import torch
    from safetensors.torch import load_file
    from torch import nn
    from transformers import Qwen2Config, Qwen2ForCausalLM

    vendor = import_vendor(vendor_dir)
    config = json.loads((Path(checkpoint_dir) / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "dense":
        raise ValueError("Only the dense Ming-omni-tts-0.5B checkpoint is supported")
    llm_config = Qwen2Config(**{k: v for k, v in config["llm_config"].items() if k not in ("architectures", "_name_or_path")})
    llm_config._attn_implementation = "sdpa"
    audio_config = dict(config["audio_tokenizer_config"])
    audio_config["enc_kwargs"] = {**audio_config["enc_kwargs"], "backbone": _sdpa(audio_config["enc_kwargs"]["backbone"])}
    audio_config["dec_kwargs"] = {**audio_config["dec_kwargs"], "backbone": _sdpa(audio_config["dec_kwargs"]["backbone"])}

    class MingOmniTTS(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = Qwen2ForCausalLM(llm_config)
            self.audio = vendor.AudioVAE(vendor.AudioVAEconfig(**audio_config))
            hidden = llm_config.hidden_size
            self.linear_proj_audio = vendor.Aggregator(in_channels=LATENT_DIM, llm_input_dim=hidden, **config["aggregator_config"])
            self.flowloss = vendor.FlowLoss(z_channels=LATENT_DIM, llm_cond_dim=hidden, **config["ditar_config"])
            self.stop_head = nn.Linear(hidden, 2, bias=True)
            self.spk_head = nn.Linear(192, hidden, bias=True)

    with torch.device(device):
        model = MingOmniTTS()
    state = load_file(str(Path(checkpoint_dir) / "model.safetensors"), device=str(device))
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [name for name in missing if name not in TIED]
    if missing or unexpected:
        raise ValueError(f"Ming-omni-tts weights do not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    model.model.lm_head.weight = model.model.model.embed_tokens.weight
    model.load_report = {"checkpoint_tensors": len(state), "model_tensors": len(model.state_dict()),
                         "tied_absent": [name for name in TIED if name not in state]}
    model.to(torch.bfloat16)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval()


def load_tokenizer(checkpoint_dir: Path) -> Any:
    # The class named in tokenizer_config.json. AutoTokenizer would read config.json's `auto_map` (upstream's remote
    # config class) and stop to ask whether to run remote code.
    from transformers import Qwen2Tokenizer

    return Qwen2Tokenizer.from_pretrained(str(checkpoint_dir))


def caption_text(genre: str = "", mood: str = "", instrument: str = "", theme: str = "", seconds: float | None = None) -> str:
    """Upstream's BGM description (`cookbooks/test.py`): ' Genre: x. Mood: x. Instrument: x. Theme: x. Duration: 30s.'"""
    values = {"Genre": genre, "Mood": mood, "Instrument": instrument, "Theme": theme,
              "Duration": f"{int(round(seconds))}s" if seconds is not None else ""}
    parts = []
    for key in BGM_KEYS:
        value = str(values[key]).strip()
        if value and not value.endswith("."):
            value += "."
        parts.append(f"{key}: {value}")
    return " " + " ".join(parts)


def prompt_ids(tokenizer: Any, prompt: str, text: str) -> list[int]:
    """`prepare_input_embed` for the dense model with no speaker, instruction or audio prompt; pieces encoded separately."""
    encode = tokenizer.encode
    prefix = [] if all(f"{key}: " in text for key in BGM_KEYS) else encode(" Text input:\n")
    return (encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n") + encode("<|im_start|>user\n") + encode(prompt)
            + prefix + encode(text) + encode("<|im_end|>\n") + encode("<|im_start|>assistant\n") + encode("<audio>"))


def pad_wave(wave: Any) -> Any:
    """Right-pad a (1, T) waveform to a whole number of LLM steps (upstream's `pad_waveform`)."""
    import torch.nn.functional as F

    remainder = wave.shape[-1] % WAVE_ALIGN
    return F.pad(wave, (0, WAVE_ALIGN - remainder)) if remainder else wave


def encode_moments(model: Any, wave: Any) -> Any:
    """The VAE encoder's output (B, L, 128): the Oobleck posterior's mean and scale, before sampling (`encode_latent`)."""
    import torch

    with torch.no_grad(), torch.autocast(device_type=wave.device.type, dtype=torch.bfloat16, enabled=wave.device.type == "cuda"):
        moments, _ = model.audio.encoder(pad_wave(wave))
    return moments.float()


def sample_latent(moments: Any, generator: Any = None) -> Any:
    """`OobleckDiagonalGaussianDistribution.sample`: mean + (softplus(scale) + 1e-4) * noise, (B, L, 64)."""
    import torch
    import torch.nn.functional as F

    mean, scale = moments.chunk(2, dim=-1)
    std = F.softplus(scale) + 1e-4
    noise = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
    return mean + std * noise


def histories(latent: Any) -> Any:
    """For each LLM step's target patch, the previous HISTORY latents, zero-padded at the start as `sample` initialises."""
    import torch

    padded = torch.cat([latent.new_zeros(HISTORY, latent.shape[-1]), latent], dim=0)
    return padded[:-LLM_PATCH].unfold(0, HISTORY, LLM_PATCH).permute(0, 2, 1).contiguous()


def sequence_loss(model: Any, ids: list[int], latent: Any, *, stop_weight: float = 1.0) -> dict[str, Any]:
    """Teacher-forced objective for one clip.

    The prompt ends with `<audio>`; each later input is the aggregator's embedding of one 4-latent patch. The hidden state
    that produced patch i in `sample` (the `<audio>` position for patch 0, patch i-1's embedding otherwise) conditions
    upstream's flow-matching loss (`CFM.forward`: uniform t, x_t = (1-t) noise + t x1, MSE to x1 - noise, CFG dropout 0.1
    inside the DiT) on patch i with its 32-latent history; the stop head is trained with cross-entropy to fire on the
    hidden state that emits the final patch, which is where `sample` reads it.
    """
    import torch
    import torch.nn.functional as F

    device = latent.device
    frames = latent.shape[0] - latent.shape[0] % LLM_PATCH
    if frames < 2 * LLM_PATCH:
        raise ValueError("Ming-omni-tts needs at least two LLM steps (1.28 s) of audio per clip")
    latent = latent[:frames]
    patches = latent.view(-1, LLM_PATCH, latent.shape[-1])
    steps = patches.shape[0]
    token_ids = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        text = model.model.get_input_embeddings()(token_ids)
        audio = model.linear_proj_audio(patches[:-1]).reshape(1, steps - 1, -1)
        hidden = model.model.model(inputs_embeds=torch.cat([text, audio.to(text.dtype)], dim=1), use_cache=False).last_hidden_state
        cond = hidden[0, len(ids) - 1:len(ids) - 1 + steps]
        flow = model.flowloss(cond=cond.unsqueeze(1), target=patches, latent_history=histories(latent),
                              mask=torch.ones(steps, LLM_PATCH, device=device), patch_size=LLM_PATCH)
        logits = model.stop_head(cond).float()
    labels = torch.zeros(steps, dtype=torch.long, device=device)
    labels[-1] = 1
    stop = F.cross_entropy(logits, labels)
    return {"loss": flow.float() + stop_weight * stop, "flow": flow.float(), "stop": stop, "steps": steps}


def sample_latents(model: Any, ids: list[int], *, max_steps: int, cfg: float, sigma: float, temperature: float) -> tuple[Any, bool]:
    """`BailingMMNativeForConditionalGeneration.sample` for the dense model: KV-cached LLM steps, each followed by the
    flow head's 10-step stochastic Euler solve with classifier-free guidance; stops when the stop head's probability
    exceeds 0.5 after step 3 (that step's patch is kept). Returns (1, L, 64) latents and whether the stop head fired."""
    import torch

    device = next(model.parameters()).device
    token_ids = torch.tensor([ids], dtype=torch.long, device=device)
    latents, stopped = [], False
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        embeds = model.model.get_input_embeddings()(token_ids)
        positions = torch.arange(len(ids), device=device)[None]
        history = torch.zeros(1, HISTORY, LATENT_DIM, device=device)
        past = None
        for step in range(max_steps):
            out = model.model.model(inputs_embeds=embeds, position_ids=positions, past_key_values=past, use_cache=True)
            past = out.past_key_values
            z = out.last_hidden_state[:, -1:, :]
            latent, _ = model.flowloss.sample(z, history, cfg, LLM_PATCH, sigma=sigma, temperature=temperature)
            latents.append(latent.float())
            if model.stop_head(z)[0][0].softmax(dim=-1)[1] > 0.5 and step > 3:
                stopped = True
                break
            embeds = model.linear_proj_audio(latent)
            positions = positions[:, -1:] + 1
            history = torch.cat([history[:, LLM_PATCH:], latent.float()], dim=1)
    return torch.cat(latents, dim=1), stopped


def decode(model: Any, latents: Any) -> Any:
    """Latents (1, L, 64) to a mono 44.1 kHz waveform (numpy float32), in one pass."""
    import torch

    device = latents.device
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        wave, _, _ = model.audio.decode(latents, use_cache=False)
    return wave.float().reshape(-1).cpu().numpy()


def lora_pattern(targets: Any) -> str:
    items = targets if isinstance(targets, (list, tuple)) else str(targets).split(",")
    names = [str(name).strip() for name in items if str(name).strip()]
    if not names:
        raise ValueError("lora.target_modules is empty")
    escaped = "|".join(name.replace(".", r"\.") for name in names)
    return rf"^(?:{'|'.join(LORA_SCOPES)})\..*\.(?:{escaped})$"


def inject_lora(model: Any, rank: int, alpha: float, dropout: float, targets: str) -> list[Any]:
    """PEFT LoRA on the named linears of the LLM, the flow head and the aggregator; returns the trainable parameters."""
    from peft import LoraConfig, inject_adapter_in_model

    config = LoraConfig(r=int(rank), lora_alpha=float(alpha), lora_dropout=float(dropout), target_modules=lora_pattern(targets))
    inject_adapter_in_model(config, model)
    trainable = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("lora_" in name)
        if "lora_" in name:
            parameter.data = parameter.data.float()
            trainable.append(parameter)
    if not trainable:
        raise ValueError(f"lora.target_modules {targets!r} matched no linear layer of the LLM, flow head or aggregator")
    return trainable


def adapter_state(model: Any) -> dict[str, Any]:
    return {name: tensor.detach().float().cpu().contiguous() for name, tensor in model.state_dict().items() if "lora_" in name}


def load_adapter_state(model: Any, state: dict[str, Any]) -> None:
    expected = {name for name in model.state_dict() if "lora_" in name}
    if set(state) != expected:
        raise ValueError(f"Ming-omni-tts adapter does not match: {len(set(state) - expected)} unexpected, {len(expected - set(state))} missing tensors")
    model.load_state_dict(state, strict=False)
