"""Importing the vendored Prompt-Singer and running what it reads.

The vendored files require these import and runtime adaptations:

* `research/PromptSinger/model/acoustic_lm.py` imports four names from fairseq (a model base class, two registration
  decorators, a dataclass base, `safe_getattr` and softmax helpers), none of which the model's forward or sampling uses.
  fairseq is not a dependency: stand-in modules answer those imports while the file executes under a private module
  name, and are removed afterwards.
* The BigVGAN unit vocoder imports its siblings as the top-level modules `models`, `activations`, `utils` and
  `alias_free_torch` - names any checkout may already use. They are imported once and removed from `sys.modules`; the
  classes keep their own references, and nothing imports lazily.
* The codec is upstream's 16 kHz SoundStream encoder and residual quantiser rebuilt from the MIT `encodec` package, whose
  SEANet and quantiser encode path are line-for-line the modules AcademiCodec copied (AcademiCodec itself has no licence).
* Upstream's sampler `generate_bias` casts the prompt features to float16 and re-runs the whole local model over every
  patch at every step. `sample_units` restates it for any precision and runs the local model on the new patch only; with
  the model in float16 and the same seed it follows the vendored sampling distribution.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.prompt_singer import CODEC_RATE, FRAME_RATE, MAX_FRAMES, VOCODER_RATE
from arrietty.assets.prompt_singer import (
    CODEC_CONFIG, CODEC_SAFETENSORS, LM_SAFETENSORS, TEXT_ENCODER_DIR, VOCODER_CONFIG, VOCODER_SAFETENSORS, variant_dir,
)

MARKER = Path("research/PromptSinger/model/acoustic_lm.py")
DICTIONARY = Path("data/dict_uni.txt")
WORDS, SENTENCES = Path("data/English_word.pkl"), Path("data/English_sen.pkl")
VOCODER_PACKAGES = ("models", "activations", "utils", "alias_free_torch")
PATCH = 3  # tokens per global patch: one per codebook
PROMPT_LENGTH = 77
TEXT_DIM = 1024
CODEBOOK = 1024
# `architecture_global300M_noprefix` and the training command (`--n-ctx 15000`); dropout is the config dataclass default
LM_ARGS = dict(n_ctx=15000, n_state=1152, n_head=16, n_layer=20, prefix_lm=False, na_repeat=PATCH, dropout=0.1,
               prompt_latent_length=PROMPT_LENGTH, text_enc_dim=TEXT_DIM)
SPECIAL = ("text_to_acoustic_sing", "continuous_token", "text_start", "text_end", "prompt_start", "prompt_end", "acoustic_start",
           "acoustic_end", "f0_rescale_start", "f0_rescale_end", "f0_bias_start", "f0_bias_end")
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / MARKER).is_file():
        raise ConfigError("Prompt-Singer's vendored source is missing: vendor/PromptSinger")
    return Path(vendor)


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / LM_SAFETENSORS).is_file():
        raise ConfigError(f"Prompt-Singer checkpoints are missing under {root}")
    return root


# ------------------------------------------------------------------------------------------------------------ vendored code


def _fairseq_stand_in() -> dict[str, types.ModuleType]:
    import torch.nn as nn
    import torch.nn.functional as F

    def decorator(*_args: Any, **_kwargs: Any) -> Any:
        return lambda target: target

    root = types.ModuleType("fairseq")
    utils = types.ModuleType("fairseq.utils")
    utils.safe_getattr = lambda obj, key, default=None: getattr(obj, key, default)
    utils.log_softmax = lambda x, dim, onnx_trace=False: F.log_softmax(x.float(), dim=dim)
    utils.softmax = lambda x, dim, onnx_trace=False: F.softmax(x.float(), dim=dim)
    dataclass = types.ModuleType("fairseq.dataclass")
    dataclass.FairseqDataclass = type("FairseqDataclass", (), {})
    models = types.ModuleType("fairseq.models")
    models.BaseFairseqModel = type("BaseFairseqModel", (nn.Module,), {})
    models.register_model = decorator
    models.register_model_architecture = decorator
    root.utils, root.dataclass, root.models = utils, dataclass, models
    return {"fairseq": root, "fairseq.utils": utils, "fairseq.dataclass": dataclass, "fairseq.models": models}


def _exec_file(name: str, path: Path) -> types.ModuleType:
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _vocoder_modules(vendor: Path) -> types.ModuleType:
    import importlib

    wave = str(vendor / "wave_generation")
    ours = lambda name: name.split(".")[0] in VOCODER_PACKAGES  # noqa: E731
    saved = {name: module for name, module in sys.modules.items() if ours(name)}
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, wave)
    try:
        return importlib.import_module("models")
    finally:
        sys.path.remove(wave)
        for name in [name for name in sys.modules if ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)


def load_vendor(vendor: Path) -> SimpleNamespace:
    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    stand_in = _fairseq_stand_in()
    saved = {name: sys.modules[name] for name in stand_in if name in sys.modules}
    sys.modules.update(stand_in)
    try:
        acoustic_lm = _exec_file("arrietty_prompt_singer_acoustic_lm", Path(key) / MARKER)
    finally:
        for name in stand_in:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    upstream = SimpleNamespace(path=key, acoustic_lm=acoustic_lm, AcousticLM=acoustic_lm.AcousticLMT5Configured,
                               CodeBigVGAN=_vocoder_modules(Path(key)).CodeBigVGAN)
    _LOADED[key] = upstream
    return upstream


# ------------------------------------------------------------------------------------------------------------- dictionary


class Dictionary:
    """fairseq's `Dictionary.load` on `dict_uni.txt`: <s>=0, <pad>=1, </s>=2, <unk>=3, then the file's symbols in order."""

    def __init__(self, path: Path):
        self.symbols = ["<s>", "<pad>", "</s>", "<unk>"]
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                self.symbols.append(line.rsplit(" ", 1)[0].strip())
        self.index_of = {symbol: index for index, symbol in enumerate(self.symbols)}
        self.bos, self.pad, self.eos, self.unk = 0, 1, 2, 3
        self.special = {name: self.index_of[f"<{name}>"] for name in SPECIAL}
        self.aco0 = self.index_of["aco_0"]
        self.f0_first = self.index_of["f0_0"] if "f0_0" in self.index_of else self.index_of["f0_1"]
        self.f0_end = self.index_of["AP"]  # upstream samples the average pitch among the symbols [f0_first, AP)
        self.f0_values = {int(s[3:]): i for s, i in self.index_of.items() if s.startswith("f0_")}

    def __len__(self) -> int:
        return len(self.symbols)

    def index(self, symbol: str) -> int:
        return self.index_of.get(symbol, self.unk)

    def f0_token(self, value: int) -> int:
        """`encode_line("f0_<value>")`: a value the dictionary lacks becomes <unk>, as upstream's manifests encode it."""
        return self.index_of.get(f"f0_{int(value)}", self.unk)

    def nearest_f0_token(self, hz: float) -> int:
        """The sampled range's symbol whose value is closest to `hz` (for writing the average pitch from a score)."""
        candidates = [(abs(value - hz), index) for value, index in self.f0_values.items() if self.f0_first <= index < self.f0_end]
        return min(candidates)[1]

    def phone_values(self) -> set[str]:
        return {s for i, s in enumerate(self.symbols) if i >= 4 and not s.startswith(("aco_", "f0_", "<"))}


def prompt_templates(vendor: Path) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """The keyword and sentence-template pickles, read with no globals allowed (they hold only dicts, lists and strings)."""
    import io
    import pickle

    class Plain(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            raise ConfigError(f"Prompt-Singer's template pickle references {module}.{name}; only plain containers are expected")

    load = lambda path: Plain(io.BytesIO((Path(vendor) / path).read_bytes())).load()  # noqa: E731
    return load(WORDS), load(SENTENCES)


# ---------------------------------------------------------------------------------------------------------------- runtime


def build_runtime(config: Any, device: Any, *, vocoder: bool = True, codec: bool = True) -> SimpleNamespace:
    import json

    import torch
    from safetensors.torch import load_file

    vendor = vendor_root(config)
    upstream = load_vendor(vendor)
    root = assets_root(config)
    dictionary = Dictionary(vendor / DICTIONARY)
    lm = upstream.AcousticLM(SimpleNamespace(n_vocab=len(dictionary), **LM_ARGS))
    lm.load_state_dict(load_file(str(root / LM_SAFETENSORS)), strict=True)
    lm.to(device).eval()
    for parameter in lm.parameters():
        parameter.requires_grad_(False)
    text = build_text_encoder(root / TEXT_ENCODER_DIR, device)
    words, sentences = prompt_templates(vendor)
    runtime = SimpleNamespace(upstream=upstream, vendor=vendor, dictionary=dictionary, lm=lm, text=text, words=words,
                              sentences=sentences, device=device, codec=None, vocoder=None, prompt_cache={})
    if codec:
        runtime.codec = build_codec(root, device)
    if vocoder:
        settings = json.loads((root / VOCODER_CONFIG).read_text(encoding="utf-8"))
        if int(settings["sampling_rate"]) != VOCODER_RATE or int(settings["unit_hop_size"]) * FRAME_RATE != VOCODER_RATE:
            raise ConfigError(f"Prompt-Singer's vocoder is {settings['sampling_rate']} Hz hop {settings['unit_hop_size']}")
        generator = upstream.CodeBigVGAN(_AttrDict(settings))
        generator.load_state_dict(load_file(str(root / VOCODER_SAFETENSORS)), strict=True)
        generator.remove_weight_norm()
        runtime.vocoder = generator.to(device).eval()
    torch.set_grad_enabled(True)
    return runtime


class _AttrDict(dict):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def build_text_encoder(directory: Path, device: Any) -> SimpleNamespace:
    """The fine-tuned FLAN-T5-large encoder, frozen. Prompts are sentencepiece ids + </s>, padded with 0 to 77 tokens and
    encoded without an attention mask, as `FrozenT5Embedder` calls the encoder."""
    import sentencepiece
    from transformers import T5EncoderModel

    model = T5EncoderModel.from_pretrained(str(directory), dtype="float32").to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return SimpleNamespace(model=model, spm=sentencepiece.SentencePieceProcessor(model_file=str(directory / "spiece.model")))


def prompt_ids(text: Any, sentence: str) -> list[int]:
    ids = list(text.spm.encode(sentence))[: PROMPT_LENGTH - 1] + [1]
    return ids + [0] * (PROMPT_LENGTH - len(ids))


def encode_prompt(runtime: Any, sentence: str) -> Any:
    """[77, 1024] float32 on the device, cached per sentence."""
    import torch

    cached = runtime.prompt_cache.get(sentence)
    if cached is None:
        ids = torch.tensor([prompt_ids(runtime.text, sentence)], device=runtime.device)
        with torch.no_grad():
            cached = runtime.text.model(input_ids=ids).last_hidden_state[0].float()
        if len(runtime.prompt_cache) < 4096:
            runtime.prompt_cache[sentence] = cached
    return cached


def build_codec(root: Path, device: Any) -> Any:
    """SEANet encoder + residual quantiser of upstream's `SoundStream(n_filters=32, D=256, ratios=[8, 5, 4, 2])`."""
    import math

    import torch
    import yaml
    from encodec.modules import SEANetEncoder
    from encodec.quantization import ResidualVectorQuantizer
    from safetensors.torch import load_file

    settings = yaml.safe_load((root / CODEC_CONFIG).read_text(encoding="utf-8"))["generator"]["config"]
    ratios = list(settings["ratios"])
    hop = int(math.prod(ratios))
    if int(settings["sample_rate"]) != CODEC_RATE or CODEC_RATE // hop != FRAME_RATE:
        raise ConfigError(f"Prompt-Singer's codec is {settings['sample_rate']} Hz hop {hop}")
    frame_rate = math.ceil(CODEC_RATE / hop)
    n_q = int(1000 * settings["target_bandwidths"][-1] // (frame_rate * 10))

    class Codec(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = SEANetEncoder(n_filters=settings["n_filters"], dimension=settings["D"], ratios=ratios, causal=False)
            self.quantizer = ResidualVectorQuantizer(dimension=settings["D"], n_q=n_q, bins=settings["bins"])

        @torch.no_grad()
        def forward(self, wav: Any) -> Any:
            """[B, samples] at 16 kHz -> [B, frames, 3] codes; bandwidth 1.5 kbps keeps three codebooks, as `AudioTokenizer`."""
            codes = self.quantizer.encode(self.encoder(wav[:, None]), frame_rate, 1.5)
            return codes.permute(1, 2, 0)

    codec = Codec()
    codec.load_state_dict(load_file(str(root / CODEC_SAFETENSORS)), strict=True)
    for parameter in codec.parameters():
        parameter.requires_grad_(False)
    return codec.to(device).eval()


# ------------------------------------------------------------------------------------------------------ sequence and loss


def build_sequence(dictionary: Dictionary, phones: Any, f0: Any, f0_bias: int, codes: Any | None) -> tuple[Any, Any, int]:
    """`T2ASingT5Dataset.collator_token` for one clip: every frame-level stream repeated per codebook, the prompt as 77
    continuous-token patches. Returns the token sequence, the loss mask (from the average-pitch opening tag to the end)
    and the prefix length (through that tag) that generation starts from."""
    import torch

    special = lambda name, count=1: torch.full((PATCH * count,), dictionary.special[name], dtype=torch.long)  # noqa: E731
    per_patch = lambda values: values.repeat_interleave(PATCH)  # noqa: E731
    frames = int(phones.shape[0])
    parts = [special("text_to_acoustic_sing"), special("prompt_start"), special("continuous_token", PROMPT_LENGTH), special("prompt_end"),
             special("f0_rescale_start"), per_patch(f0), special("f0_rescale_end"), special("text_start"), per_patch(phones),
             special("text_end"), special("f0_bias_start")]
    prefix = int(sum(p.shape[0] for p in parts))
    parts += [torch.full((PATCH,), f0_bias, dtype=torch.long), special("f0_bias_end"), special("acoustic_start")]
    if codes is not None:
        offsets = torch.arange(PATCH) * CODEBOOK + dictionary.aco0
        parts.append((codes.long().cpu() + offsets).reshape(-1))
        parts += [special("acoustic_end"), torch.full((PATCH,), dictionary.eos, dtype=torch.long)]
    sequence = torch.cat(parts)
    mask = torch.zeros_like(sequence, dtype=torch.bool)
    mask[PROMPT_LENGTH * PATCH + 2 * PATCH * frames + PATCH * 7:] = True
    if prefix != PROMPT_LENGTH * PATCH + 2 * PATCH * frames + PATCH * 8:
        raise AssertionError("Prompt-Singer sequence layout drifted from upstream's collater")
    return sequence, mask, prefix


def sequence_nll(runtime: Any, sequences: list[Any], masks: list[Any], prompts: list[Any], *, autocast_dtype: Any = None,
                 model: Any = None) -> dict[str, Any]:
    """`AcousticLanguageModelingCrossEntropyCriterion`: summed NLL over the masked targets. `loss` is that sum over the
    batch's token count (fairseq's sample size), which is how upstream's gradients are normalised; `nll` is the mean over
    masked targets, and `f0_nll` / `acoustic_nll` split it into the average-pitch token and the codec tokens."""
    import torch
    import torch.nn.functional as F

    model = model or runtime.lm
    device = runtime.device
    lengths = [int(s.shape[0]) for s in sequences]
    longest = max(lengths)
    tokens = torch.full((len(sequences), longest), runtime.dictionary.pad, dtype=torch.long)
    target_mask = torch.zeros((len(sequences), longest), dtype=torch.bool)
    for row, (sequence, mask) in enumerate(zip(sequences, masks)):
        tokens[row, : lengths[row]] = sequence
        target_mask[row, : lengths[row]] = mask
    tokens, target_mask = tokens.to(device), target_mask.to(device)
    features = torch.stack(prompts).to(device)
    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
        logits = model(tokens, target_acoustic_mask=target_mask, text_feature=features)[0]
    lprobs = F.log_softmax(logits.float(), dim=-1)
    picked = -lprobs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    picked = picked.masked_fill(tokens.eq(runtime.dictionary.pad), 0.0) * target_mask
    total = picked.sum()
    counted = target_mask & tokens.ne(runtime.dictionary.pad)
    aco = counted & tokens.ge(runtime.dictionary.aco0) & tokens.lt(runtime.dictionary.aco0 + PATCH * CODEBOOK)
    f0 = counted & tokens.ge(runtime.dictionary.f0_first) & tokens.lt(runtime.dictionary.f0_end)
    return {"loss": total / sum(lengths), "nll": total / counted.sum(), "acoustic_nll": (picked * aco).sum() / aco.sum().clamp(min=1),
            "f0_nll": (picked * f0).sum() / f0.sum().clamp(min=1), "targets": int(counted.sum())}


# --------------------------------------------------------------------------------------------------------------- sampling


def sample_units(runtime: Any, prefix: Any, prompt: Any, *, max_frames: int, temperature: float = 0.8, top_k: int = 0,
                 forced_f0: int | None = None, generator: Any = None, model: Any = None) -> tuple[Any, int]:
    """`AcousticLMT5Configured.generate_bias`, restated: the first new patch is the average-pitch token (sampled among the
    pitch symbols, or `forced_f0`), then `<f0_bias_end>` and `<acoustic_start>` are written, then each frame's three codes
    are drawn codebook by codebook from that codebook's 1,024 symbols; from the fourth patch on, the first codebook may draw
    `<acoustic_end>` instead, which stops. Returns [frames, 3] codes (0-1023) and the average-pitch token."""
    import torch
    import torch.nn.functional as F
    from einops import rearrange

    model = model or runtime.lm
    d = runtime.dictionary
    dtype = next(model.parameters()).dtype
    device = runtime.device
    idx = prefix.to(device)[None].clone()
    text = model.ln(prompt.to(device=device, dtype=dtype)[None])
    stop = d.special["acoustic_end"]
    codes: list[list[int]] = []
    f0_token = -1
    for step in range(max_frames + 3):
        padded = torch.cat([idx.new_full((1, PATCH), 0), idx], dim=1)
        embedded = rearrange(model.global_model.transformer.wte(padded), "b (t p) e -> b t (p e)", p=PATCH)
        embedded[:, 3:3 + PROMPT_LENGTH] = text
        embedded = embedded + model.global_model.transformer.wpe(torch.arange(embedded.shape[1], device=device))[None]
        hidden = model.linear_map(rearrange(model.global_model(embedded)[:, -1:], "b t (p e) -> (b t) p e", p=PATCH))
        patch: list[int] = []
        for j in range(PATCH):
            if step < 3 and j > 0:
                patch.append(patch[0])
                continue
            if step == 1:
                patch.append(d.special["f0_bias_end"])
                continue
            if step == 2:
                patch.append(d.special["acoustic_start"])
                continue
            if step == 0 and forced_f0 is not None:
                patch.append(int(forced_f0))
                continue
            local_in = torch.tensor([[0] + patch], device=device)
            local = model.local_model(model.local_model.get_embeding(local_in) + hidden[:, : len(patch) + 1])
            logits = model.lm_head(local[:, -1]).float() / temperature
            low, high = (d.f0_first, d.f0_end) if step == 0 else (d.aco0 + j * CODEBOOK, d.aco0 + (j + 1) * CODEBOOK)
            relevant = logits[:, low:high]
            if step > 2 and j == 0:
                relevant = torch.cat([relevant, logits[:, stop:stop + 1]], dim=1)
            if top_k:
                kth = torch.topk(relevant, min(top_k, relevant.shape[-1])).values[:, [-1]]
                relevant = relevant.masked_fill(relevant < kth, -float("inf"))
            choice = int(torch.multinomial(F.softmax(relevant, dim=-1), 1, generator=generator)[0, 0])
            if step > 2 and j == 0 and choice >= CODEBOOK:
                return torch.tensor(codes, dtype=torch.long).reshape(-1, PATCH), f0_token
            patch.append(choice + low)
        if step == 0:
            f0_token = patch[0]
        if step > 2:
            codes.append([token - d.aco0 - j * CODEBOOK for j, token in enumerate(patch)])
        idx = torch.cat([idx, torch.tensor([patch], device=device)], dim=1)
    return torch.tensor(codes, dtype=torch.long).reshape(-1, PATCH), f0_token


def vocode(runtime: Any, codes: Any) -> Any:
    """`wave_generation/infer.py`: [frames, 3] codes -> 24 kHz waveform (float32 numpy, -1..1)."""
    import torch

    with torch.no_grad():
        audio = runtime.vocoder(codes.T[None].to(runtime.device))
    return audio.squeeze().float().cpu().numpy()


def inject_lora(runtime: Any, lora: Any) -> Any:
    from peft import LoraConfig, inject_adapter_in_model

    targets = lora.target_modules if isinstance(lora.target_modules, list) else [t.strip() for t in str(lora.target_modules).split(",") if t.strip()]
    peft = LoraConfig(r=lora.rank, lora_alpha=lora.alpha, lora_dropout=lora.dropout, bias="none", target_modules=targets)
    inject_adapter_in_model(peft, runtime.lm)
    runtime.lm.to(runtime.device)
    return peft


ADAPTER_FILE, ADAPTER_CONFIG = "adapter_model.safetensors", "adapter_config.json"


def save_adapter(runtime: Any, peft: Any, directory: Path, metadata: dict[str, Any]) -> int:
    import json

    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    from arrietty.training.lora_utils import json_ready

    directory.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu().contiguous() for k, v in get_peft_model_state_dict(runtime.lm).items()}
    save_file(state, str(directory / ADAPTER_FILE), metadata={"format": "arrietty-prompt-singer-lora-v1"})
    (directory / ADAPTER_CONFIG).write_text(json.dumps({**metadata, "peft": json_ready(peft.to_dict())}, indent=2), encoding="utf-8")
    return len(state)


def adapter_dir(path: Path) -> Path:
    path = Path(path)
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No Prompt-Singer LoRA ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def load_adapter(runtime: Any, directory: Path) -> int:
    import json

    from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    payload = json.loads((directory / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if payload.get("backend") != "prompt_singer":
        raise ConfigError(f"{directory} is not a Prompt-Singer adapter")
    peft = dict(payload["peft"])
    inject_adapter_in_model(LoraConfig(**{k: v for k, v in peft.items() if k in LoraConfig.__dataclass_fields__}), runtime.lm)
    state = load_file(str(directory / ADAPTER_FILE))
    result = set_peft_model_state_dict(runtime.lm, state)
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise ConfigError(f"{directory}: {len(unexpected)} adapter tensors match nothing in the model (e.g. {unexpected[:2]})")
    runtime.lm.to(runtime.device).eval()
    return len(state)


__all__ = ["CODEC_RATE", "MAX_FRAMES", "Dictionary", "adapter_dir", "build_runtime", "build_sequence", "encode_prompt", "inject_lora",
           "load_adapter", "load_vendor", "prompt_ids", "prompt_templates", "sample_units", "save_adapter", "sequence_nll", "vocode"]
